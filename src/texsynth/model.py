"""Fully convolutional generator with exact receptive-field bookkeeping.

The network maps a window of hashed noise (one cell per `stride` output pixels)
to texture maps.  It uses only 3x3 *valid* convolutions, nearest-neighbour
upsampling and pointwise ops: no normalisation, attention or global pooling, no
padding.  Every output pixel therefore depends on a fixed, bounded neighbourhood
of noise cells, and a region can be generated from "region + halo" with no edge
artefacts.  `in_range` / `out_range` compute that halo exactly, in absolute
coordinates, so region origins need not be aligned to the stride by the caller.
"""
from dataclasses import dataclass, field, asdict
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GenConfig:
    noise_ch: int = 16
    out_ch: int = 3                      # Day 1: diffuse RGB.  Day 2: + displacement.
    widths: Tuple[int, ...] = (128, 96, 64)
    # Dilations of the 3x3 convs in each stage; stages are separated by a x2 upsample.
    dilations: Tuple[Tuple[int, ...], ...] = ((1, 2, 4, 1), (1, 2, 1), (1, 1))

    @property
    def stride(self):
        return 2 ** (len(self.widths) - 1)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d["widths"] = tuple(d["widths"])
        d["dilations"] = tuple(tuple(x) for x in d["dilations"])
        return GenConfig(**d)


class Generator(nn.Module):
    def __init__(self, cfg: GenConfig = GenConfig()):
        super().__init__()
        assert len(cfg.widths) == len(cfg.dilations)
        self.cfg = cfg
        self.stride = cfg.stride
        self.ops = []                    # ("conv", dilation) | ("up", 2), in forward order
        layers, cin = [], cfg.noise_ch
        for s, (width, dils) in enumerate(zip(cfg.widths, cfg.dilations)):
            if s > 0:
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                self.ops.append(("up", 2))
            for d in dils:
                layers.append(nn.Conv2d(cin, width, 3, dilation=d, padding=0))
                layers.append(nn.SiLU())
                self.ops.append(("conv", d))
                cin = width
        layers.append(nn.Conv2d(cin, cfg.out_ch, 1))
        self.net = nn.Sequential(*layers)
        # No normalisation layers, so use variance-preserving init or the signal dies with depth.
        for m in self.net:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, z):
        """z: (N, noise_ch, h, w) noise window -> (N, out_ch, H, W) in [0, 1]."""
        return torch.sigmoid(self.net(z))

    # --- exact geometry along one axis, in absolute coordinates -------------------
    def in_range(self, a, b):
        """Noise-lattice range [a', b') needed to produce output pixels [a, b)."""
        for kind, p in reversed(self.ops):
            if kind == "conv":
                a, b = a - p, b + p      # 3x3 conv with dilation p reaches p either side
            else:
                a, b = a // 2, -(-b // 2)
        return a, b

    def out_range(self, a, b):
        """Output pixel range actually produced from noise-lattice range [a, b)."""
        for kind, p in self.ops:
            if kind == "conv":
                a, b = a + p, b - p
            else:
                a, b = a * 2, b * 2
        return a, b

    def receptive_field(self):
        """Output-pixel receptive field (diameter) of one output pixel."""
        a, b = self.in_range(0, 1)
        return (b - a) * self.stride

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
