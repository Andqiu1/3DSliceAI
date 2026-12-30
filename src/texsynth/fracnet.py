"""A network that breaks stone: it predicts the fracture surface through a slab from the slab's toughness.

The fracture model in ``texsynth.fracture`` finds the surface of least energy
through a slab by about a thousand solver steps over a 3D grid.  That is too
slow to run when an object is struck.  ``FractureNet`` learns to do the same
job in one pass: it reads the toughness of the slab around a cut
(``texsynth.toughness``), with the slab's layers as its input channels, and
writes the height of the break at every pixel.

It is trained on the physics in two ways.  It is shown breaks the solver
computed and learns to reproduce them, and its own answers are scored by
``surface_cost``, the fracture energy of the surface it proposes, which it
learns to lower.  The second needs no solved examples.

The network decides where the break runs, which is the part that needs the
whole slab.  Its surface is a little too smooth, so ``lower_cost`` then
slides it downhill in the same energy for a few steps, which settles it into
the weak layers next to it and restores the sharp edges.  Descent alone,
from a flat start, does not find a good break; with the network's start it
ends below the solver's own surface.

Breaks of the fracture model, and so the network's, are about three times as
steep as six scanned breaks of real stone (``scripts/measure/compare_breaks.py``),
while the mix of large and small bumps is right.  An object therefore keeps
only ``RELIEF`` of the height.  That number is measured, not learned.

The network is fully convolutional with no normalization layers, so it works
on a face of any size whose sides are multiples of ``STRIDE``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .toughness import stone_toughness

STRIDE = 4                       # the network halves its grid twice
RELIEF = 1.0 / 3.0               # how much of its height a break keeps: real stone is about three times less steep


class FractureNet(nn.Module):
    """Toughness of a slab, (B, D, H, W) as logarithms -> height of the break in voxels, (B, H, W)."""

    def __init__(self, depth: int = 32, widths=(48, 64, 96), dilations=(1, 2, 4, 8, 4, 1)):
        super().__init__()
        self.depth, self.widths, self.dilations = int(depth), tuple(widths), tuple(dilations)
        a, b, c = self.widths
        self.inp = nn.Conv2d(self.depth, a, 3, padding=1)
        self.down1 = nn.Conv2d(a, b, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(b, b, 3, padding=1)
        self.down2 = nn.Conv2d(b, c, 3, stride=2, padding=1)
        self.body = nn.ModuleList(nn.Conv2d(c, c, 3, padding=d, dilation=d) for d in self.dilations)
        self.up1 = nn.Conv2d(c + b, b, 3, padding=1)
        self.up2 = nn.Conv2d(b + a, a, 3, padding=1)
        self.out = nn.Conv2d(a, 1, 3, padding=1)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.weight.mul_(0.1)                # start close to a flat break through the middle

    def config(self) -> dict:
        return {"depth": self.depth, "widths": list(self.widths), "dilations": list(self.dilations)}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, log_toughness: torch.Tensor) -> torch.Tensor:
        if log_toughness.shape[-1] % STRIDE or log_toughness.shape[-2] % STRIDE:
            raise ValueError(f"the sides of the slab must be multiples of {STRIDE}")
        act = F.silu
        fine = act(self.inp(log_toughness))
        half = act(self.mid(act(self.down1(fine))))
        x = act(self.down2(half))
        for conv in self.body:
            x = x + act(conv(x))
        x = act(self.up1(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), half], 1)))
        x = act(self.up2(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), fine], 1)))
        return self.depth / 2.0 + self.out(x)[:, 0]


def surface_cost(height: torch.Tensor, toughness: torch.Tensor, anisotropy=(1.0, 1.0, 1.0)) -> torch.Tensor:
    """Fracture energy per pixel of the surfaces z = ``height`` (B, H, W) through ``toughness`` (B, D, H, W).

    Each pixel's piece of surface has area sqrt(1 + slope^2) and pays the
    toughness at its height, read between layers.  It can be differentiated
    with respect to the height, so it serves as a training loss.  Slopes are
    differences between neighbouring pixels, as in the solver, so a surface
    cannot hide roughness between them.  The last row and column are left
    out, because their slopes are not known.  Returns (B,).
    """
    ax, ay, az = anisotropy
    depth = toughness.shape[1]
    index = (height - 0.5).clamp(0.0, depth - 1.0)                # a break between layers k and k+1 pays layer k
    below = index.detach().floor().long().clamp(max=depth - 2)
    t = index - below
    at_surface = (torch.gather(toughness, 1, below[:, None])[:, 0] * (1.0 - t)
                  + torch.gather(toughness, 1, below[:, None] + 1)[:, 0] * t)
    slope_x = height[:, :-1, 1:] - height[:, :-1, :-1]
    slope_y = height[:, 1:, :-1] - height[:, :-1, :-1]
    area = torch.sqrt(az * az + (ax * slope_x) ** 2 + (ay * slope_y) ** 2)
    return (at_surface[:, :-1, :-1] * area).mean(dim=(1, 2))


def lower_cost(height: torch.Tensor, toughness: torch.Tensor, steps: int = 50, rate: float = 0.15,
               anisotropy=(1.0, 1.0, 1.0)) -> torch.Tensor:
    """Slide surfaces (B, H, W) downhill in ``surface_cost`` for ``steps`` steps and return them.

    This is a local polish: every point moves into the weak material next to
    it, and the slopes between neighbours keep the surface in one piece.
    """
    depth = toughness.shape[1]
    with torch.enable_grad():
        surface = height.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([surface], lr=rate)
        for _ in range(steps):
            cost = surface_cost(surface.clamp(0.5, depth - 0.5), toughness, anisotropy).sum()
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
    return surface.detach().clamp(0.5, depth - 0.5)


class Fracture:
    """A trained fracture network, with the recipe that turns a cut face into the slab it breaks.

    ``meta`` is the checkpoint: besides the weights it holds the brightness
    range of every material the network was trained on, which the toughness
    recipe needs.
    """

    def __init__(self, net: FractureNet, meta: dict, device: str = "cpu"):
        self.net = net.to(device).eval()
        self.meta = meta
        self.device = device
        self.depth = net.depth

    @classmethod
    def load(cls, path, device: str = "cpu") -> "Fracture":
        meta = torch.load(path, map_location="cpu", weights_only=False)
        if meta.get("kind") != "fracture":
            raise ValueError(f"{path} is not a fracture network checkpoint")
        net = FractureNet(**meta["cfg"])
        net.load_state_dict(meta["state"])
        return cls(net, meta, device)

    def handles(self, material: str) -> bool:
        """Whether the toughness recipe covers this material."""
        return material in self.meta["luminance"]

    def slab(self, color, material: str, seed: int, u0: int, v0: int, strikes=()) -> torch.Tensor:
        """Toughness (D, H, W) around a face whose colors are ``color``, uint8 (H, W, 3), at lattice (u0, v0)."""
        if not self.handles(material):
            raise ValueError(f"the fracture network has no toughness recipe for {material!r}")
        face = torch.as_tensor(color).to(self.device).permute(2, 0, 1).float() / 255.0
        return stone_toughness(face, seed, u0, v0, self.depth, self.meta["luminance"][material],
                               self.meta.get("disorder", 0.6), strikes, self.device)

    @torch.no_grad()
    def predict(self, slab: torch.Tensor, polish: int | None = None) -> torch.Tensor:
        """The break through a slab (D, H, W): height above the cutting plane in voxels, (H, W).

        The network's surface is polished by ``polish`` steps of
        ``lower_cost`` (the checkpoint's number by default, 0 for the network alone).
        """
        depth, height, width = slab.shape
        padded = F.pad(slab.log()[None], (0, -width % STRIDE, 0, -height % STRIDE), mode="replicate")
        surface = self.net(padded)[:, :height, :width].clamp(0.5, depth - 0.5)
        steps = self.meta.get("polish", 50) if polish is None else polish
        if steps:
            surface = lower_cost(surface, slab[None], steps)
        return surface[0] - depth / 2.0
