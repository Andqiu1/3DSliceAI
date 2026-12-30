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
from torchvision, the same way training does (`python scripts/train/fetch_vgg.py`).
"""
import torch
import torch.nn as nn

from .loss import autocorr_profiles

VGG_CHANNELS = (64, 128, 256, 512, 512)          # relu1_1 .. relu5_1


class ExemplarEncoder(nn.Module):
    def __init__(self, embed_dim=64, hidden=512, ac_lags=0, crop=256):
        """ac_lags > 0 adds the autocorrelation profiles of the exemplar (along x and y, of luminance and of
        edge energy, lags 1..ac_lags) to the VGG statistics.  VGG's mean/std are blind to how far apart things
        sit, so without them the encoder cannot tell a brick wall with 60 px bricks from one with 120 px bricks.
        `crop` is the exemplar crop size `encode` uses (at least 2 x ac_lags + 2 when ac_lags is set)."""
        super().__init__()
        self.embed_dim, self.hidden, self.ac_lags, self.crop = embed_dim, hidden, ac_lags, crop
        d = 2 * sum(VGG_CHANNELS)
        self.ln_vgg = nn.LayerNorm(d)
        d_in = d
        if ac_lags:
            self.ln_ac = nn.LayerNorm(4 * ac_lags)
            d_in += 4 * ac_lags
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, embed_dim))
        self._vgg = []               # a plain list: the frozen backbone is not part of this module's state

    def parameters_(self):
        """Everything trainable (the VGG backbone is not part of the module)."""
        return list(self.ln_vgg.parameters()) + (list(self.ln_ac.parameters()) if self.ac_lags else []) + list(self.net.parameters())

    def state(self):
        """Weights to store in a checkpoint (the backbone is public and reloaded from torchvision)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}

    def attach(self, vgg_loss):
        """Use the feature extractor of a `VGGSlicedLoss` (shared with the loss, so it is loaded once)."""
        self._vgg = [vgg_loss]
        return self

    def _backbone(self):
        if not self._vgg:
            from .loss import VGGSlicedLoss
            self._vgg = [VGGSlicedLoss()]
        vgg = self._vgg[0]
        p = self.ln_vgg.weight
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
        v = self.ln_vgg(self.stats(x))
        if self.ac_lags:
            with torch.no_grad():
                a = autocorr_profiles(x, self.ac_lags)
            v = torch.cat([v, self.ln_ac(a)], dim=1)
        return self.net(v)

    @torch.no_grad()
    def encode(self, img, crops=8, size=None, seed=0):
        """Code for a whole exemplar `img` (3, H, W) in [0, 1]: mean of the codes of random wrap-around
        crops (the texture is assumed to tile, as the training exemplars do).  Deterministic."""
        g = torch.Generator().manual_seed(seed)
        _, H, W = img.shape
        size = min(size or self.crop, H, W)
        xs = []
        for _ in range(crops):
            dy, dx = int(torch.randint(H, (1,), generator=g)), int(torch.randint(W, (1,), generator=g))
            xs.append(torch.roll(img, (-dy, -dx), (1, 2))[:, :size, :size])
        dev = self.ln_vgg.weight.device
        return self(torch.stack(xs).to(dev)).mean(0)
