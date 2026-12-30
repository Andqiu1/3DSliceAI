"""The network that says how a blow breaks a wall, a roof or a floor, learned from the simulation in ``texsynth.panel``.

It reads a patch of 64 x 64 cells of 4 cm around the blow: how strong the material is across each cell's borders (the
mortar joints, the gaps between planks and the grain show up there), what is solid, what is held, the tool's push and
the thickness.  It answers with the chance of a crack along each cell's right and lower border and the speed each cell
flies off with.  The game then cuts the pieces along those cracks (unreal/Village).  The simulation needs 700 small
steps on a grid twice as fine; the network is one pass of about 1 % of that work.

Weights are plain convolutions, so scripts/unreal/export_unreal_village.py writes them as ONNX for Unreal.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_IN, N_OUT = 7, 3
PATCH = 64
WIDTHS = (24, 48, 72, 96)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = nn.Conv2d(a, b, 3, padding=1), nn.Conv2d(b, b, 3, padding=1)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return F.silu(self.b(F.silu(self.a(x))) + self.skip(x))


class PanelNet(nn.Module):
    def __init__(self, widths=WIDTHS):
        super().__init__()
        self.widths = tuple(widths)
        self.first = Block(N_IN, widths[0])
        self.down = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(widths, widths[1:]))
        self.deep = nn.ModuleList(Block(b, b) for b in widths[1:])
        self.up = nn.ModuleList(nn.Conv2d(b, a, 1) for a, b in zip(widths, widths[1:]))
        self.back = nn.ModuleList(Block(a, a) for a in widths[:-1])
        self.out = nn.Conv2d(widths[0], N_OUT, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        """x (N, 7, 64, 64) from ``panel.features``.  Returns (N, 3, 64, 64): the logits of a crack along the right and
        the lower border of each cell, and its speed."""
        kept = [self.first(x)]
        for d, b in zip(self.down, self.deep):
            kept.append(b(F.silu(d(kept[-1]))))
        y = kept.pop()
        for u, b in zip(reversed(self.up), reversed(self.back)):
            y = b(F.interpolate(u(y), scale_factor=2.0, mode="nearest") + kept.pop())
        return self.out(y)


def save(path, net, **more):
    torch.save({"widths": net.widths, "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **more}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = PanelNet(ck["widths"]); net.load_state_dict(ck["state"])
    return net.to(device).eval()
