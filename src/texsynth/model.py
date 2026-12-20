"""Fully convolutional generator with exact receptive-field bookkeeping.

The network maps a window of hashed noise (one cell per `stride` output pixels)
to texture maps.  It uses only 3x3 *valid* convolutions, nearest-neighbour
upsampling and pointwise ops: no normalisation, attention or global pooling, no
padding.  Every output pixel therefore depends on a fixed, bounded neighbourhood
of noise cells, and a region can be generated from "region + halo" with no edge
artefacts.  `in_range` / `out_range` compute that halo exactly, in absolute
coordinates, so region origins need not be aligned to the stride by the caller.

One network covers many textures.  A texture is a learned code vector; each conv is
modulated per channel by a linear function of the code (FiLM: scale and shift).  The
modulation is constant over space, so it adds no spatial dependence and the locality and
seam guarantees are unchanged.  A new texture needs only a new code (generator frozen).
"""
from dataclasses import dataclass, field, asdict
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GenConfig:
    noise_ch: int = 16
    # Coarse hashed lattices: (cell width in stage-0 cells, channels).  Cells are 4x16 = 16 px and 16x4 = 64 px.
    coarse: Tuple[Tuple[int, int], ...] = ((4, 8), (16, 8))
    out_ch: int = 3                      # diffuse RGB (displacement is the next step)
    n_textures: int = 1                  # rows in the learned code table
    embed_dim: int = 64                  # size of a texture code
    widths: Tuple[int, ...] = (160, 112, 80)
    # Dilations of the 3x3 convs in each stage; stages are separated by a x2 upsample.
    dilations: Tuple[Tuple[int, ...], ...] = ((1, 2, 4, 1), (1, 2, 1), (1, 1))

    @property
    def in_ch(self):
        return self.noise_ch + sum(ch for _, ch in self.coarse)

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
        d["coarse"] = tuple(tuple(x) for x in d.get("coarse", ()))     # older checkpoints: none
        return GenConfig(**d)


class Binomial(nn.Module):
    """Fixed depthwise 3x3 binomial blur ([1,2,1] x [1,2,1] / 16), valid (no padding).

    Nearest-neighbour x2 upsampling followed by this blur is exactly bilinear x2 upsampling, so it
    removes the 2 px blockiness of plain nearest upsampling while staying a local 3x3 op."""
    def __init__(self):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        self.register_buffer("k", (k[:, None] * k[None, :] / 16.0)[None, None], persistent=False)

    def forward(self, x):
        c = x.shape[1]
        return F.conv2d(x, self.k.expand(c, 1, 3, 3).contiguous(), groups=c)


class Generator(nn.Module):
    def __init__(self, cfg: GenConfig = GenConfig()):
        super().__init__()
        assert len(cfg.widths) == len(cfg.dilations)
        self.cfg = cfg
        self.stride = cfg.stride
        self.ops = []                    # ("conv", dilation) | ("up", 2), in forward order
        self.body = nn.ModuleList()      # Conv2d and Upsample, in forward order
        self.film = nn.ModuleList()      # one code -> (scale, shift) map per conv
        cin = cfg.in_ch
        for s, (width, dils) in enumerate(zip(cfg.widths, cfg.dilations)):
            if s > 0:
                self.body.append(nn.Upsample(scale_factor=2, mode="nearest"))
                self.ops.append(("up", 2))
                self.body.append(Binomial())          # nearest + blur = bilinear upsampling
                self.ops.append(("conv", 1))
            for d in dils:
                self.body.append(nn.Conv2d(cin, width, 3, dilation=d, padding=0))
                self.film.append(nn.Linear(cfg.embed_dim, 2 * width))
                self.ops.append(("conv", d))
                cin = width
        self.out = nn.Conv2d(cin, cfg.out_ch, 1)
        self.embed = nn.Embedding(cfg.n_textures, cfg.embed_dim)
        # No normalisation layers, so use variance-preserving init or the signal dies with depth.
        for m in list(self.body) + [self.out]:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        for f in self.film:
            nn.init.normal_(f.weight, std=0.02)
            nn.init.zeros_(f.bias)
        nn.init.normal_(self.embed.weight, std=1.0)

    def forward(self, z, code=None):
        """z: (N, in_ch, h, w) input from `build_input`; code: (N, embed_dim) texture codes
        (None = all zeros).  Returns (N, out_ch, H, W) in [0, 1]."""
        if code is None:
            code = z.new_zeros(z.shape[0], self.cfg.embed_dim)
        x, k = z, 0
        for m in self.body:
            x = m(x)
            if isinstance(m, nn.Conv2d):
                g, b = self.film[k](code).chunk(2, dim=1)
                x = F.silu(x * (1 + g[:, :, None, None]) + b[:, :, None, None])
                k += 1
        return torch.sigmoid(self.out(x))

    def texture_code(self, index):
        """Learned code(s) for texture index/indices (int or LongTensor)."""
        return self.embed(torch.as_tensor(index, device=self.embed.weight.device))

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
