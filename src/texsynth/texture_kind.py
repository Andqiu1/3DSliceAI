"""Regular or irregular: which extender a photo goes to.

Regular and semi-regular textures (tiles, bricks, planks, pavers, cobblestones in courses) go to the exemplar patches
and their clean-up network (texsynth.refine), which copy real pieces of the photo along its lattice. Irregular ones
(rock, soil, bark, marble, sand) go to the universal generator.

The detector is a logistic regression on two kinds of features of the photo shrunk to 512 px: the means and spreads
of VGG feature maps (what the texture is made of), and the patch method's own layout finder (whether a lattice or
long lines were found). It is fitted by scripts/train/fit_texture_kind.py on the labels in assets/labels/texture_kind.json.
"""
import numpy as np
import torch
from PIL import Image

from .patches import layout_for

SIZE = 512


def features(rgb, vgg, device="cpu"):
    """rgb (H, W, 3) float in [0, 1] -> 1-D feature tensor (cpu). `vgg` is a loss.VGGSlicedLoss on `device`."""
    u8 = (np.clip(np.asarray(rgb, np.float32), 0, 1) * 255 + 0.5).astype(np.uint8)
    small = np.asarray(Image.fromarray(u8).resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255
    x = torch.from_numpy(small).permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        fs = vgg.feats(x)
    v = torch.cat([torch.cat([f.mean((2, 3)), f.std((2, 3))], 1)[0].float().cpu() for f in fs])
    lat, lines = layout_for(small)
    lay = torch.tensor([float(len(lat) > 0), float(len(lat)), float(any(lines))])
    return torch.cat([torch.log1p(v.clamp(min=0)), 3 * lay])


def fit(X, y, lam=0.01, iters=200):
    """Logistic regression with an L2 penalty: X (n, d) features, y (n,) 1 = regular. Returns a detector dict."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, y) + lam * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return {"w": w.detach(), "b": b.detach(), "mu": mu, "sd": sd}


def regular_probability(det, feats):
    """Probability that a texture with these `features` is regular."""
    return torch.sigmoid(((feats - det["mu"]) / det["sd"]) @ det["w"] + det["b"]).item()
