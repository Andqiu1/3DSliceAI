"""Textures that repeat after a while, from the same generator that makes endless ones.

The noise is hashed per lattice cell, so a texture repeats after ``PERIOD`` pixels as soon as the cells' numbers do:
cell 256 of a 1024 px period (cells of 4 px) takes the hash of cell 0.  The same holds for the coarse levels, and for the
lattice of joints if a whole number of units and rows fits.  The network never notices: it sees only its neighbourhood,
so the repeat has no seam.  A game can then keep one small tile per material and draw it on every wall
(unreal/Village); the world's seed goes into the hashes, so each seed has bricks of its own.

The joints stay where they are for every seed (``SHIFT``): the breaking of a wall follows them.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .noise import N_PL, _base, _hash_vals, _to_unit, noise_field
from .region import STAGE_NOISE_LEVEL

PERIOD = 1024
SHIFT = (0.37, 0.61)                 # of the units along a row and of the rows, in units and rows

# Per material: units along a row and rows in one tile, how far each row is shifted, and whether the rows run up and
# down.  They are the lattices the model learned (scripts/train/train_village.py) rounded to whole numbers, with rows * bond
# whole too.  unreal/Village/Source/Village/Private/VillageBreak.cpp breaks along the same numbers.
UNITS = {
    "random_bricks_thick": (7, 14, 0.5, 0), "castle_brick_broken_06": (20, 36, 15 / 36, 0), "seaworn_sandstone_brick": (4, 8, 0.5, 0),
    "clay_roof_tiles_02": (13, 23, 11 / 23, 1), "red_slate_roof_tiles_01": (12, 24, 11 / 24, 0), "cobblestone_floor_08": (9, 10, 0.5, 0),
    "wooden_floor_01": (4, 28, 0.0, 0), "distressed_painted_planks": (14, 0, 0.0, 0), "pine": (0, 4, 0.0, 0),
    "mossy_stone": (7, 14, 0.5, 0), "mossy_ashlar": (4, 8, 0.5, 0), "field_stone": (9, 10, 0.5, 0), "grey_stone": (7, 14, 0.5, 0),
    "mossy_slate": (12, 24, 11 / 24, 0), "white_brick": (9, 28, 0.5, 0),
    # The stuffs of the other kinds of places (TOWN in scripts/train/train_village.py, models/village/town.pt).
    "floor_pavement": (20, 20, 0.0, 0), "dirty_carpet": (4, 4, 0.0, 0), "old_linoleum_flooring_01": (12, 12, 0.0, 0),
    "terrazzo_tiles": (8, 8, 0.0, 0), "floor_tiles_08": (5, 5, 0.0, 0), "laminate_floor_02": (0, 8, 0.0, 0), "corrugated_iron_02": (6, 0, 0.0, 0),
}
# Of these, the ones whose units are a pattern printed on one sheet, woven into it or pressed into it.  The network needs the
# lattice to draw the pattern, but no unit is a thing of its own: none has a tone of its own on the wall, and nothing breaks along them.
PRINTS = {"dirty_carpet", "old_linoleum_flooring_01", "corrugated_iron_02"}


def _hash(seed, level, *keys):
    """texsynth.noise's hash of integer keys, as numbers of unit variance."""
    return torch.from_numpy(_to_unit(_hash_vals(_base(seed, level), *(k.numpy() for k in keys))))


def _white(seed, x0, y0, w, h, ch, level, cells):
    """noise_field with cells that repeat after `cells`."""
    full = noise_field(seed, 0, 0, cells, cells, ch, level)
    ix, iy = (torch.arange(w) + x0) % cells, (torch.arange(h) + y0) % cells
    return full[:, iy][:, :, ix]


def _coarse(seed, x0, y0, w, h, f, ch, level, cells):
    ix, iy = torch.arange(w) + x0, torch.arange(h) + y0
    cx, cy = torch.div(ix, f, rounding_mode="floor"), torch.div(iy, f, rounding_mode="floor")

    def smooth(i, c):
        t = (i - c * f).double() / f
        return (t * t * (3 - 2 * t)).float()
    sx, sy = smooth(ix, cx)[None, None], smooth(iy, cy)[None, :, None]
    g = noise_field(seed, 0, 0, cells, cells, ch, level)
    at = lambda b, a: g[:, (cy + b) % cells][:, :, (cx + a) % cells]
    v = (1 - sy) * ((1 - sx) * at(0, 0) + sx * at(0, 1)) + sy * ((1 - sx) * at(1, 0) + sx * at(1, 1))
    return v / torch.sqrt(((1 - sx) ** 2 + sx ** 2) * ((1 - sy) ** 2 + sy ** 2))


def _lattice(seed, units, strength, x0, y0, w, h, stride):
    """texsynth.noise.param_lattice_field for a lattice of whole units per tile."""
    W, H = w * stride, h * stride
    out = torch.zeros(N_PL, H, W)
    if units is None:
        return out[:, :h, :w]
    (across, down, bond, up), (sx, sy) = units, strength
    X = (x0 * stride + torch.arange(W)).double()[None, :].expand(H, W) / PERIOD
    Y = (y0 * stride + torch.arange(H)).double()[:, None].expand(H, W) / PERIOD
    along, over = (Y, X) if up else (X, Y)
    rv = over * down + SHIFT[1]
    row = torch.floor(rv) if down else torch.zeros_like(rv)
    ru = along * across + SHIFT[0] + torch.remainder(row * bond, 1.0)
    unit = torch.floor(ru) if across else torch.zeros_like(ru)
    kr, ku = torch.remainder(row, max(down, 1)).long(), torch.remainder(unit, max(across, 1)).long()
    out[0] = _hash(seed, 903, kr, ku) * max(sx, sy)
    if down:
        out[1] = _hash(seed, 904, kr) * max(sx, sy)

    def features(r, count):
        t = r - torch.floor(r)
        near = torch.minimum(t, 1 - t)
        return 2 * near, (near * PERIOD / count).clamp(max=12.0) / 12.0, torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)
    fu, fv = features(ru, across) if across else None, features(rv, down) if down else None
    fx, fy = (fv, fu) if up else (fu, fv)
    for f, s, channels in ((fx, sx, (2, 4, 6, 7)), (fy, sy, (3, 5, 8, 9))):
        if f is not None:
            for c, v in zip(channels, f):
                out[c] = v.float() * s
    return out if stride == 1 else F.avg_pool2d(out[None], stride)[0]


def inputs(model, seed, units, strength, x0, y0, size):
    """The network's inputs for pixels [x0, x0 + size) x [y0, y0 + size) of the tile: z, one more per later stage, and
    where the wanted pixels begin in the output.  x0 and y0 are multiples of the model's stride."""
    cfg, S = model.cfg, model.stride
    (a0, a1), (b0, b1) = model.in_range(x0, x0 + size), model.in_range(y0, y0 + size)
    w, h, cells = a1 - a0, b1 - b0, PERIOD // S
    parts = [_white(seed, a0, b0, w, h, cfg.noise_ch, 0, cells)]
    for level, (f, ch) in enumerate(cfg.coarse, start=1):
        parts.append(_coarse(seed, a0, b0, w, h, f, ch, level, cells // f))
    parts.append(_lattice(seed, units, strength, a0, b0, w, h, S))
    stages = []
    for s, ((c0, c1), (d0, d1)) in enumerate(zip(model.stage_windows(a0, a1), model.stage_windows(b0, b1)), start=1):
        t = S >> s
        stages.append(torch.cat([_lattice(seed, units, strength, c0, d0, c1 - c0, d1 - d0, t),
                                 _white(seed, c0, d0, c1 - c0, d1 - d0, cfg.noise_stages, STAGE_NOISE_LEVEL + s, PERIOD // t)]))
    return torch.cat(parts), stages, (x0 - model.out_range(a0, a1)[0], y0 - model.out_range(b0, b1)[0])


@torch.no_grad()
def make(model, code, seed, units, strength, x0=0, y0=0, size=PERIOD, device="cpu"):
    """Colour and height (4, size, size) in [0, 1] of a part of the repeating tile."""
    z, stages, (ox, oy) = inputs(model, seed, units, strength, x0, y0, size)
    y = model(z[None].to(device), code.to(device).reshape(1, -1), stages=[s[None].to(device) for s in stages])[0]
    return y[:, oy:oy + size, ox:ox + size].float().clamp(0, 1).cpu()
