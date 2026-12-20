"""Exemplar encoder: any texture image -> the code that makes the generator produce that texture.

The generator is conditioned on a code, a vector that is constant over space (it scales and shifts
every channel of every convolution).  So where the code comes from does not affect any of the
guarantees: seamlessness, determinism and random access hold for any code.  The encoder runs once
per texture, on the exemplar, and its result is stored; it never runs during generation, so it is
free to look at the whole exemplar (global pooling is fine here).

Design: a frozen VGG-19 (the one the training loss uses) reads the exemplar; for each of five layers
the per-channel mean and standard deviation over the image are taken (the "style statistics" of
Gatys et al.); a small trainable network maps that vector to the code.  VGG already encodes texture
well, which is why a few hundred textures are enough to train the small network.

The VGG weights are not stored in checkpoints (they are 80 MB and public): the encoder reloads them
from torchvision, the same way training does (`python scripts/fetch_vgg.py`).
"""
import torch
import torch.nn as nn

VGG_CHANNELS = (64, 128, 256, 512, 512)          # relu1_1 .. relu5_1


class ExemplarEncoder(nn.Module):
    def __init__(self, embed_dim=64, hidden=512):
        super().__init__()
        self.embed_dim, self.hidden = embed_dim, hidden
        d = 2 * sum(VGG_CHANNELS)
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, embed_dim))
        self._vgg = []               # a plain list: the frozen backbone is not part of this module's state

    def attach(self, vgg_loss):
        """Use the feature extractor of a `VGGSlicedLoss` (shared with the loss, so it is loaded once)."""
        self._vgg = [vgg_loss]
        return self

    def _backbone(self):
        if not self._vgg:
            from .loss import VGGSlicedLoss
            self._vgg = [VGGSlicedLoss()]
        vgg = self._vgg[0]
        p = next(self.net.parameters())
        if vgg.mean.device != p.device:
            vgg.to(p.device)
        return vgg

    def stats(self, x):
        """x: (N, 3, H, W) in [0, 1] -> (N, 2 * 1472) per-channel mean and std of the VGG features."""
        vgg = self._backbone()
        with torch.no_grad():
            feats = vgg._feats(x)
        out = []
        for f in feats:
            out += [f.mean(dim=(2, 3)), f.std(dim=(2, 3))]
        return torch.cat(out, dim=1)

    def forward(self, x):
        return self.net(self.stats(x))

    @torch.no_grad()
    def encode(self, img, crops=8, size=256, seed=0):
        """Code for a whole exemplar `img` (3, H, W) in [0, 1]: mean of the codes of random wrap-around
        crops (the texture is assumed to tile, as the training exemplars do).  Deterministic."""
        g = torch.Generator().manual_seed(seed)
        _, H, W = img.shape
        size = min(size, H, W)
        xs = []
        for _ in range(crops):
            dy, dx = int(torch.randint(H, (1,), generator=g)), int(torch.randint(W, (1,), generator=g))
            xs.append(torch.roll(img, (-dy, -dx), (1, 2))[:, :size, :size])
        dev = next(self.net.parameters()).device
        return self(torch.stack(xs).to(dev)).mean(0)
