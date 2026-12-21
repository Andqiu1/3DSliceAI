"""How hard each point under a cut plane is to break: the input of the fracture model.

A break is computed through a slab of material that lies around the cutting
plane, ``depth`` voxels thick, one voxel per pixel of the plane's lattice.
This module builds the toughness of that slab for any window of the plane.
It is made of what the cut face shows plus hashed structure for what a
picture cannot show:

  seams     Dark veins and cracks in the color of the face are weak, and
            that pattern is carried straight through the slab.
  grains    Stone is made of grains and is weakest where grains meet.  The
            slab is filled with hashed grains at three sizes whose boundaries
            are weak (Worley noise).
  flaws     Smooth hashed variation at three scales.
  a strike  Where a tool hits, the stone is shattered into small weak cells
            inside a radius that grows with the energy of the blow, and a
            notch at the point of impact makes the break pass through it.

Everything hashed is a function of the lattice position, so a window is the
exact crop of any larger window at any distance from the origin, like the
noise of the generators.  The strike is a model of damage, not a simulation
of the blow: there is no stress wave and no crack speed.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .solid import noise_volume

LEVEL = 3000                     # hashed-noise levels used here, clear of the generators' and of the stored maps'
STRIKE_RADIUS = 28.0             # pixels of shattered stone around a blow of energy 1
NOTCH_RADIUS = 5.0               # pixels of the notch at the point of impact
_SQRT3 = math.sqrt(3.0)


def smoothstep(x, low, high):
    t = ((x - low) / (high - low)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _cells(start: int, count: int, spacing: int):
    """For lattice positions start .. start+count-1: the cell each lies in, and how far into it (0 to 1)."""
    index = torch.arange(start, start + count, dtype=torch.int64)
    cell = torch.div(index, spacing, rounding_mode="floor")
    return cell, (index - cell * spacing).to(torch.float32) / spacing


def grain_gap(seed, level, u0, v0, shape, spacing, device="cpu", chunk=8):
    """How far each voxel is from the nearest grain boundary, (D, H, W): 0 on a boundary.

    Grains are the cells around hashed points, one per lattice cell of
    ``spacing`` = (z, y, x) voxels.  The value is the gap between the
    distances to the nearest and the second nearest point, in cell sizes.
    The voxels are columns u0.., rows v0.. and layers 0.. of the lattice.
    """
    depth, height, width = shape
    cells = [_cells(start, count, s) for start, count, s in zip((0, v0, u0), shape, spacing)]
    low = [int(cell.min()) - 1 for cell, _ in cells]
    count = [int(cell.max()) - lo + 2 for (cell, _), lo in zip(cells, low)]
    points = noise_volume(seed, low[2], low[1], low[0], count[2], count[1], count[0], 3, level)
    points = (points / (2.0 * _SQRT3) + 0.5).to(device)                       # (3, nz, ny, nx), each in [0, 1)
    (iz, fz), (iy, fy), (ix, fx) = [((cell - lo).to(device), (inside + 0.5 / s).to(device))
                                    for (cell, inside), lo, s in zip(cells, low, spacing)]
    out = torch.empty(shape, device=device)
    for z0 in range(0, depth, chunk):
        layers = slice(z0, min(z0 + chunk, depth))
        nearest = torch.full((layers.stop - z0, height, width), 1e9, device=device)
        second = nearest.clone()
        for oz in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    point = points[:, iz[layers] + oz][:, :, iy + oy][:, :, :, ix + ox]      # (3, d, H, W)
                    gap = (point[2] + oz - fz[layers].view(-1, 1, 1)) ** 2
                    gap = gap + (point[1] + oy - fy.view(1, -1, 1)) ** 2
                    gap = gap + (point[0] + ox - fx.view(1, 1, -1)) ** 2
                    second = torch.minimum(second, torch.maximum(nearest, gap))
                    nearest = torch.minimum(nearest, gap)
        out[layers] = second.sqrt() - nearest.sqrt()
    return out


def smooth_noise(seed, level, u0, v0, shape, spacing, device="cpu"):
    """Smooth hashed noise in about [-1, 1], (D, H, W), on a lattice of ``spacing`` = (z, y, x) voxels."""
    cells = [_cells(start, count, s) for start, count, s in zip((0, v0, u0), shape, spacing)]
    low = [int(cell.min()) for cell, _ in cells]
    count = [int(cell.max()) - lo + 2 for (cell, _), lo in zip(cells, low)]
    lattice = noise_volume(seed, low[2], low[1], low[0], count[2], count[1], count[0], 1, level)[0].to(device)
    (iz, fz), (iy, fy), (ix, fx) = [((cell - lo).to(device), inside.to(device)) for (cell, inside), lo in zip(cells, low)]
    a = lattice[:, :, ix] * (1.0 - fx) + lattice[:, :, ix + 1] * fx
    a = a[:, iy] * (1.0 - fy).view(1, -1, 1) + a[:, iy + 1] * fy.view(1, -1, 1)
    a = a[iz] * (1.0 - fz).view(-1, 1, 1) + a[iz + 1] * fz.view(-1, 1, 1)
    return a / _SQRT3


def boundaries(gap, width, floor):
    """Toughness factor from ``grain_gap``: ``floor`` on a grain boundary, rising to 1 over ``width`` cell sizes."""
    return floor + (1.0 - floor) * smoothstep(gap, 0.0, width)


def luminance_range(color: torch.Tensor) -> tuple[float, float]:
    """The 2% and 98% levels of a material's brightness, from its exemplar (3, H, W)."""
    luminance = (color * torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(0)
    low, high = torch.quantile(luminance.flatten()[::7], torch.tensor([0.02, 0.98]))
    return float(low), float(high)


FLAW_SCALES = (4, 16, 64)
_FLAW_DEVIATION = math.sqrt(len(FLAW_SCALES) * (1.0 / 3.0) * (2.0 / 3.0) ** 3)   # of the flaws' sum, about


def _seams(color, luminance, device):
    """Toughness factor (H, W) of a face from its color: dark veins and cracks are weak."""
    low, high = luminance
    brightness = (color * torch.tensor([0.299, 0.587, 0.114], device=device).view(3, 1, 1)).sum(0)
    dark = 1.0 - ((brightness - low) / (high - low)).clamp(0.0, 1.0)
    dark = F.avg_pool2d(F.pad(dark[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
    return 1.0 - 0.8 * smoothstep(dark, 0.4, 0.8)


def _hashed_stone(seed, u0, v0, shape, device):
    """The stone that is hashed, not read from a color: the toughness factors of its slabs, blocks and crystals,
    and the sum of its flaws.  ``stone_toughness`` and ``block_toughness`` both start here, so they are one stone."""
    grains = [boundaries(grain_gap(seed, LEVEL + 1 + k, u0, v0, shape, (size, size, size), device), width, floor)
              for k, (size, width, floor) in enumerate(((64, 0.06, 0.4), (32, 0.12, 0.3), (8, 0.3, 0.5)))]
    flaws = sum(smooth_noise(seed, LEVEL + 4 + k, u0, v0, shape, (s, s, s), device) for k, s in enumerate(FLAW_SCALES))
    return grains, flaws


def _shards(seed, u0, v0, shape, device):
    """Boundaries of the small cells a blow shatters the stone into."""
    return boundaries(grain_gap(seed, LEVEL + 8, u0, v0, shape, (5, 5, 5), device), 0.35, 0.15)


def stone_toughness(color, seed, u0, v0, depth, luminance, disorder=0.6, strikes=(), device="cpu"):
    """Toughness (D, H, W) of the stone around a cut face, positive everywhere.

    ``color`` is the face, (3, H, W) in [0, 1], whose top left pixel is the
    lattice point (u0, v0).  ``luminance`` is the material's brightness range
    from ``luminance_range``.  ``strikes`` lists blows as (u, v, energy) with
    the point of impact in lattice pixels.  The cutting plane lies in the
    middle of the slab, between layers depth/2 - 1 and depth/2.
    """
    color = color.to(device)
    _, height, width = color.shape
    shape = (depth, height, width)
    seams = _seams(color, luminance, device)
    (slabs, blocks, crystals), flaws = _hashed_stone(seed, u0, v0, shape, device)
    flaws = flaws / _FLAW_DEVIATION                                           # about unit variance
    toughness = seams[None] * slabs * blocks * crystals * torch.exp(disorder * flaws)

    strikes = list(strikes)
    if strikes:
        shards = _shards(seed, u0, v0, shape, device)
        u = torch.arange(u0, u0 + width, dtype=torch.float64).view(1, 1, -1)
        v = torch.arange(v0, v0 + height, dtype=torch.float64).view(1, -1, 1)
        z = (torch.arange(depth, dtype=torch.float32, device=device) - (depth - 1) / 2.0).view(-1, 1, 1)
        for su, sv, energy in strikes:
            r2 = ((u - su) ** 2 + (v - sv) ** 2).to(torch.float32).to(device)         # exact far from the origin
            zone = torch.exp(-r2 / (STRIKE_RADIUS ** 2 * float(energy)))
            toughness = toughness * ((1.0 - zone) + zone * 0.7 * shards)              # shattered around the blow
            toughness = toughness * (1.0 - 0.9 * torch.exp(-(r2 + z * z) / NOTCH_RADIUS ** 2))
    return toughness


def block_toughness(seed, shape, disorder=0.6, device="cpu"):
    """The toughness of a whole block before a face's seams and blows, as the Unreal plugin keeps it.

    At every lattice point (z, y, x) of ``shape``, counted from the origin:
    ``base``, the log of the grains' toughness plus ``disorder`` times the
    flaws (the hashed part of ``stone_toughness``), and ``shards``, the
    boundaries of the small cells a blow shatters, rounded to 8 bits as the
    plugin stores them.  A break reads its slab from these with
    ``slab_from_block`` instead of hashing the noise again for each slab, so the
    stone is the same stone wherever it is cut.  Returns (base, shards).
    """
    (slabs, blocks, crystals), flaws = _hashed_stone(seed, 0, 0, shape, device)
    base = slabs.log()
    base += blocks.log()
    base += crystals.log()
    base += disorder * flaws / _FLAW_DEVIATION
    shards = _shards(seed, 0, 0, shape, device)
    shards = 0.15 + torch.round((shards - 0.15) * (255.0 / 0.85)) * (0.85 / 255.0)
    return base, shards


def slab_from_block(base, shards, color, luminance, at, u, v, n, depth, lift=None, strikes=()):
    """Toughness (D, H, W) of a slab read from ``block_toughness``, as the Unreal plugin reads it.

    Pixel (x, y) and layer z of the slab lie at ``at + u x + v y + n (lift[y, x]
    + z - (depth - 1) / 2)`` in lattice units, given in (x, y, z) order, and
    are read between lattice points, mirrored past the block's sides.
    ``color`` and ``luminance`` are as for ``stone_toughness``; ``strikes`` are
    (x, y, energy) in the slab's own pixels.
    """
    device = base.device
    color = color.to(device)
    _, height, width = color.shape
    seams = _seams(color, luminance, device)

    x = torch.arange(width, dtype=torch.float32, device=device).view(1, 1, -1, 1)
    y = torch.arange(height, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    z = (torch.arange(depth, dtype=torch.float32, device=device) - (depth - 1) / 2.0).view(-1, 1, 1)
    off = z + (lift.to(device)[None] if lift is not None else 0.0)
    vec = lambda w: torch.as_tensor(w, dtype=torch.float32, device=device).view(1, 1, 1, 3)
    pos = vec(at) + vec(u) * x + vec(v) * y + vec(n) * off[..., None]          # (D, H, W, 3) as x, y, z
    size = torch.tensor([base.shape[2], base.shape[1], base.shape[0]], dtype=torch.float32, device=device)
    grid = pos / (size - 1) * 2.0 - 1.0
    read = F.grid_sample(torch.stack([base, shards])[None], grid[None], mode="bilinear",
                         padding_mode="reflection", align_corners=True)[0]
    log_t = seams.log()[None] + read[0]
    xs, ys = x[..., 0], y[..., 0]
    for su, sv, energy in strikes:
        r2 = (xs - su) ** 2 + (ys - sv) ** 2
        zone = torch.exp(-r2 / (STRIKE_RADIUS ** 2 * float(energy)))
        log_t = log_t + torch.log((1.0 - zone) + zone * 0.7 * read[1])
        log_t = log_t + torch.log(1.0 - 0.9 * torch.exp(-(r2 + z * z) / NOTCH_RADIUS ** 2))
    return log_t.exp()

