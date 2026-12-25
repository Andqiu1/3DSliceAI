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
from __future__ import annotations   # "GenConfig | None" on Python 3.9 too

from dataclasses import dataclass, asdict
from typing import Tuple

from .noise import N_CELL_FULL, N_CELL_STAGE, N_LATTICE, N_PL, N_STREAK
from .flow import N_FLOW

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
    # Add the hard-edged cell/stripe channels of `noise.lattice_field` (bricks, planks, tiles); a learned
    # gate on the input channels, driven by the code, then selects the pitches a texture uses.
    lattice: bool = False
    # Parametric lattice: the N_PL channels of `noise.param_lattice_field`, built from a few numbers that say where
    # THIS texture's joints are (pitch along x and y, bond, strength).  Replaces the bank above for new models.
    plattice: bool = False
    # Also feed the N_PL parametric-lattice channels to every later stage at that stage's own resolution (2 px,
    # then 1 px cells), so joints and row boundaries are exact to the pixel where the fine detail is drawn.
    # At 4 px cells alone a 21-26 px brick course is only 5-6 cells tall and neighbouring courses' joints bleed in.
    plattice_stages: bool = False
    # Channels of hashed white noise fed to every later stage at that stage's own resolution (2 px, then 1 px
    # cells).  The stage-0 noise has 4 px cells, so on its own the network has nothing to draw 1-2 px detail from
    # (the dots of a weave, sand grains).  0 = off.
    noise_stages: int = 0
    # Layout network: a second, coarse network on hashed noise with one cell per LAYOUT_CELL stage-0 cells (16 px).
    # Its dilated 3x3 convolutions reach about 700 px, far beyond the renderer's 96 px, so it can coordinate
    # large structure (courses of bricks, stone blocks, plank runs).  Its `layout_ch` output channels are
    # upsampled bilinearly and added to the renderer's input.  0 = off.
    layout_ch: int = 0
    # Stone cells (`noise.cell_field`): Voronoi cells of these sizes in px, one random value per cell, with the
    # distance to the cell's border, at stage 0 and (value and border only) at every later stage.  () = off.
    cells: Tuple[int, ...] = ()
    # Streaks (`noise.streak_field`): values constant along 8 directions, at every later stage.  For grain, twill,
    # brushed surfaces, seams and lines.
    streaks: bool = False
    # Per-texture shape inputs (`flow.py`), set by each texture's flow params: `flow_dir` stretches the coarse noise
    # along the texture's direction; `flow` adds smooth line and contour-band channels at stage 0 and every later stage.
    flow_dir: bool = False
    flow: bool = False
    # Joint mask: the output layer draws two layers, the pieces (bricks, tiles) and the joints (mortar, grout), plus
    # a joint half-width, and `composite` puts them together with a mask from the lattice's own joint distance
    # (`noise.joint_distance`), sharp to a 1 px ramp.  So a joint's edge is sharp by construction instead of
    # something the network has to learn, and colour cannot bleed across it.  Needs plattice.
    joint_mask: bool = False
    layout_noise: int = 8
    layout_width: int = 64
    layout_dil: Tuple[int, ...] = (1, 2, 4, 8, 4, 2, 1)

    @property
    def in_ch(self):
        return (self.noise_ch + sum(ch for _, ch in self.coarse) + (N_LATTICE if self.lattice else 0) + (N_PL if self.plattice else 0)
                + N_CELL_FULL * len(self.cells) + self.layout_ch + (N_FLOW if self.flow else 0))

    @property
    def stage_ch(self):
        """Extra channels appended at every later stage."""
        return ((N_PL if self.plattice_stages else 0) + self.noise_stages + N_CELL_STAGE * len(self.cells)
                + (N_STREAK if self.streaks else 0) + (N_FLOW if self.flow else 0))

    @property
    def layout_margin(self):
        """Layout cells the layout network loses on each side (sum of its dilations)."""
        return sum(self.layout_dil)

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
        d["cells"] = tuple(d.get("cells", ()))
        if "layout_dil" in d:
            d["layout_dil"] = tuple(d["layout_dil"])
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


LAYOUT_CELL = 4                       # stage-0 cells per layout cell (16 px)
_UP_FRACTIONS = (0.125, 0.375, 0.625, 0.875)


def _up4(x, dim):
    """Linear x4 upsampling along `dim` between consecutive samples: n samples -> 4 * (n - 1) values.

    Layout cell j sits at stage-0 cell 4 j + 1.5; the four stage-0 cells 4 j + 2 .. 4 j + 5 lie between
    layout cells j and j + 1 at fractions 1/8, 3/8, 5/8, 7/8.  Every value is a function of the two layout
    cells around it, so the result is a crop-exact function of absolute coordinates."""
    n = x.shape[dim]
    a, b = x.narrow(dim, 0, n - 1).unsqueeze(dim + 1), x.narrow(dim, 1, n - 1).unsqueeze(dim + 1)
    f = x.new_tensor(_UP_FRACTIONS).view([4 if i == dim + 1 else 1 for i in range(x.dim() + 1)])
    return (a * (1 - f) + b * f).flatten(dim, dim + 1)


class LayoutNet(nn.Module):
    """Valid dilated 3x3 convolutions on hashed noise at layout resolution; output: layout_ch channels."""
    def __init__(self, cfg):
        super().__init__()
        self.convs, self.film = nn.ModuleList(), nn.ModuleList()
        cin = cfg.layout_noise
        for d in cfg.layout_dil:
            self.convs.append(nn.Conv2d(cin, cfg.layout_width, 3, dilation=d, padding=0))
            self.film.append(nn.Linear(cfg.embed_dim, 2 * cfg.layout_width))
            cin = cfg.layout_width
        self.out = nn.Conv2d(cin, cfg.layout_ch, 1)
        for m in list(self.convs) + [self.out]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu"); nn.init.zeros_(m.bias)
        for f in self.film:
            nn.init.normal_(f.weight, std=0.02); nn.init.zeros_(f.bias)

    def forward(self, zl, code):
        x = zl
        for conv, film in zip(self.convs, self.film):
            g, b = film(code).chunk(2, dim=1)
            x = F.silu(conv(x) * (1 + g[:, :, None, None]) + b[:, :, None, None])
        return self.out(x)


def composite(lay, dist, out_ch):
    """Pieces and joints layers (`Generator.forward(..., layers=True)`, cropped to the pixels wanted) put together
    by the joint distance `dist` (N, 1, H, W) of those pixels in px (`noise.joint_distance`).  The joint half-width
    the network draws is -1 to 6 px (-1: no joints at all), and the mask goes from joint to piece over 1 px, so
    the edge is sharp wherever the network puts it.  Pointwise, so seams and determinism are unchanged."""
    a, b = lay[:, :out_ch], lay[:, out_ch:2 * out_ch]
    half = 7.0 * torch.sigmoid(lay[:, 2 * out_ch:2 * out_ch + 1]) - 1.0
    m = (dist - half + 0.5).clamp(0.0, 1.0)
    return m * a + (1.0 - m) * b


class Generator(nn.Module):
    def __init__(self, cfg: GenConfig | None = None):
        super().__init__()
        cfg = cfg or GenConfig()          # a new one each time, not one shared by every model
        assert len(cfg.widths) == len(cfg.dilations)
        self.cfg = cfg
        self.stride = cfg.stride
        self.ops = []                    # ("conv", dilation) | ("up", 2), in forward order
        self.body = nn.ModuleList()      # Conv2d and Upsample, in forward order
        self.film = nn.ModuleList()      # one code -> (scale, shift) map per conv
        assert not cfg.plattice_stages or cfg.plattice, "plattice_stages needs plattice"
        self.inject = set()              # body indices after which the stage's extra channels are appended
        extra = cfg.stage_ch
        cin = cfg.in_ch
        for s, (width, dils) in enumerate(zip(cfg.widths, cfg.dilations)):
            if s > 0:
                self.body.append(nn.Upsample(scale_factor=2, mode="nearest"))
                self.ops.append(("up", 2))
                self.body.append(Binomial())          # nearest + blur = bilinear upsampling
                self.ops.append(("conv", 1))
                if extra:
                    self.inject.add(len(self.body) - 1)
                    cin += extra
            for d in dils:
                self.body.append(nn.Conv2d(cin, width, 3, dilation=d, padding=0))
                self.film.append(nn.Linear(cfg.embed_dim, 2 * width))
                self.ops.append(("conv", d))
                cin = width
        self.out = nn.Conv2d(cin, 2 * cfg.out_ch + 1 if cfg.joint_mask else cfg.out_ch, 1)
        self.embed = nn.Embedding(cfg.n_textures, cfg.embed_dim)
        if cfg.layout_ch:
            self.layout = LayoutNet(cfg)
        if cfg.lattice:
            self.gate = nn.Linear(cfg.embed_dim, cfg.in_ch)          # per-input-channel gate from the code
            nn.init.normal_(self.gate.weight, std=0.02); nn.init.zeros_(self.gate.bias)
        # No normalisation layers, so use variance-preserving init or the signal dies with depth.
        for m in list(self.body) + [self.out]:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        for f in self.film:
            nn.init.normal_(f.weight, std=0.02)
            nn.init.zeros_(f.bias)
        nn.init.normal_(self.embed.weight, std=1.0)

    def forward(self, z, code=None, zl=None, lay=None, stages=None, layers=False):
        """z: (N, in_ch - layout_ch, h, w) input from `build_input`; code: (N, embed_dim) texture codes
        (None = all zeros).  With a layout network, `zl` is its noise window (N, layout_noise, hl, wl) and
        `lay` = (sx, sy) is where z starts inside the upsampled layout, both from `layout_range`.
        With `cfg.plattice_stages` or `cfg.noise_stages`, `stages` is the list of per-stage inputs, one
        (N, extra, h_s, w_s) tensor per later stage over the windows `stage_windows` gives (`region.stage_inputs`).
        Returns (N, out_ch, H, W) in [0, 1].  With `cfg.joint_mask`: the pieces layer alone, or with `layers` all
        2 out_ch + 1 channels for `composite` (pieces, joints, then the joint half-width before its squashing)."""
        if code is None:
            code = z.new_zeros(z.shape[0], self.cfg.embed_dim)
        if self.inject and (stages is None or len(stages) != len(self.inject)):
            raise ValueError("this model takes extra inputs at every stage: pass stages (region.stage_inputs)")
        stages = list(stages) if self.inject else []
        if self.cfg.layout_ch:
            if zl is None or lay is None:
                raise ValueError("this model has a layout network: pass its noise window zl and the offset lay")
            u = _up4(_up4(self.layout(zl, code), 2), 3)
            sx, sy = lay
            z = torch.cat([z, u[:, :, sy:sy + z.shape[2], sx:sx + z.shape[3]]], dim=1)
        x, k = z, 0
        if self.cfg.lattice:                       # spatially constant, so locality is unchanged
            x = x * (2.0 * torch.sigmoid(self.gate(code)))[:, :, None, None]
        for i, m in enumerate(self.body):
            x = m(x)
            if i in self.inject:
                p = stages.pop(0).to(x)
                assert p.shape[2:] == x.shape[2:], (p.shape, x.shape)
                x = torch.cat([x, p], dim=1)
            if isinstance(m, nn.Conv2d):
                g, b = self.film[k](code).chunk(2, dim=1)
                x = F.silu(x * (1 + g[:, :, None, None]) + b[:, :, None, None])
                k += 1
        y = self.out(x)
        if not self.cfg.joint_mask:
            return torch.sigmoid(y)
        oc = self.cfg.out_ch
        if layers:
            return torch.cat([torch.sigmoid(y[:, :2 * oc]), y[:, 2 * oc:]], dim=1)
        return torch.sigmoid(y[:, :oc])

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

    def stage_windows(self, a, b):
        """For a stage-0 input window [a, b) along one axis: the window [lo, hi) of each later stage's activation
        where its lattice channels are appended, in that stage's cells (stride / 2**s pixels each)."""
        out = []
        for i, (kind, p) in enumerate(self.ops):
            if kind == "conv":
                a, b = a + p, b - p
            else:
                a, b = a * 2, b * 2
            if i > 0 and self.ops[i - 1][0] == "up":
                out.append((a, b))
        return out

    def layout_range(self, a, b):
        """For a stage-0 input window [a, b) along one axis: (lo, hi, s) where [lo, hi) is the range of
        layout noise cells to hash and s is the offset of the window inside the upsampled layout."""
        m = self.cfg.layout_margin
        lo = (a - 2) // LAYOUT_CELL - m
        hi = -((2 - b) // LAYOUT_CELL) + 1 + m            # ceil((b - 2) / 4) + 1 + m
        return lo, hi, a - (LAYOUT_CELL * (lo + m) + 2)

    def receptive_field(self):
        """Output-pixel receptive field (diameter) of one output pixel."""
        a, b = self.in_range(0, 1)
        return (b - a) * self.stride

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
