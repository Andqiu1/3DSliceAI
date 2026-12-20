"""3D solid textures: a color and a height at every point of space.

The 2D design lifted to three dimensions (roadmap.md, "3D solid textures").
Hashed noise on a 3D lattice feeds a network of valid 3D convolutions, so
each output voxel depends only on a bounded neighborhood of noise and any box
of the unbounded volume can be generated on its own.  A cut through an object
then reads one field: the pattern on the cut face continues the pattern on
the outer faces, two cuts that cross agree along their shared line, and both
halves of a cut get the same surface.

Axes are x, y, z.  Tensors are laid out (channels, z, y, x), and coordinates
are in voxels.  The network works on a lattice of ``stride`` voxels per cell.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .noise import _CX, _CY, _GOLDEN, _SQRT3, _U, _mix

_CZ = _U(0xE7037ED1A0B428DB)
HEIGHT_MAX = 65535               # height is stored as uint16


def noise_volume(seed, x0, y0, z0, w, h, d, channels, level=0):
    """The noise box [x0, x0+w) x [y0, y0+h) x [z0, z0+d) as float32 (channels, d, h, w).

    The 3D counterpart of ``noise.noise_field``: each lattice cell's values
    depend only on (x, y, z, seed, level, channel), through 64-bit integer
    arithmetic, so any box is the exact crop of any larger box at any distance
    from the origin.  Values are uniform on [-sqrt(3), sqrt(3)).
    """
    with np.errstate(over="ignore"):
        base = _mix(_U(int(seed) & 0xFFFFFFFFFFFFFFFF) + _GOLDEN * _U(int(level) + 1))
        xs = np.arange(x0, x0 + w, dtype=np.int64).astype(_U)        # negatives wrap mod 2**64
        ys = np.arange(y0, y0 + h, dtype=np.int64).astype(_U)
        zs = np.arange(z0, z0 + d, dtype=np.int64).astype(_U)
        hx = _mix(base ^ _mix(xs * _GOLDEN + _CX))
        hy = _mix(base + _mix(ys * _GOLDEN + _CY))
        hz = _mix(base ^ _mix(zs * _GOLDEN + _CZ))
        plane = _mix(hy[:, None] ^ (hx[None, :] * _CX))               # (h, w)
        cell = _mix(plane[None] + hz[:, None, None] * _CY)            # (d, h, w)
        ch = (np.arange(channels, dtype=np.int64) + 1).astype(_U)
        hc = _mix(cell[None] + ch[:, None, None, None] * _GOLDEN)     # (c, d, h, w)
    u = (hc >> _U(40)).astype(np.int64).astype(np.float32) / np.float32(1 << 24)   # [0, 1), exact
    return torch.from_numpy((u * np.float32(2.0) - np.float32(1.0)) * _SQRT3)


@dataclass
class SolidConfig:
    noise_ch: int = 8
    # Coarse hashed lattices: (cell width in stage-0 cells, channels).  Cells are 16 and 64 voxels wide.
    coarse: Tuple[Tuple[int, int], ...] = ((4, 4), (16, 4))
    out_ch: int = 4                      # RGB color + height
    widths: Tuple[int, ...] = (96, 64, 48)
    # Dilations of the 3x3x3 convolutions in each stage; stages are separated by a x2 upsample.
    dilations: Tuple[Tuple[int, ...], ...] = ((1, 2, 1), (1, 1), (1, 1))
    # Coarse lattices are interpolated smoothly.  Hard-edged cells (False) print their grid into the texture.
    coarse_smooth: bool = True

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
        d["coarse"] = tuple(tuple(x) for x in d["coarse"])
        d.setdefault("coarse_smooth", False)             # checkpoints from before the option used hard cells
        return SolidConfig(**d)


def solid_input(cfg: SolidConfig, seed, x0, y0, z0, w, h, d):
    """Generator input for the stage-0 lattice box at (x0, y0, z0) of size (w, h, d): (in_ch, d, h, w).

    Fine noise has one cell per stage-0 cell.  Each coarse lattice has cells
    ``factor`` stage-0 cells wide and is interpolated between cell corners
    with smoothstep weights, rescaled to unit variance, as the 2D model does
    (``noise.build_input``).  Every value is a function of absolute cell
    indices alone, so a box is the exact crop of any larger box.
    """
    parts = [noise_volume(seed, x0, y0, z0, w, h, d, cfg.noise_ch, level=0)]
    for level, (factor, channels) in enumerate(cfg.coarse, start=1):
        cells, steps = [], []
        for start, size in ((x0, w), (y0, h), (z0, d)):
            index = np.arange(start, start + size, dtype=np.int64)
            cell = index // factor                                   # floors, also for negative coordinates
            t = (index - cell * factor).astype(np.float64) / factor
            cells.append(cell)
            steps.append(torch.from_numpy((t * t * (3.0 - 2.0 * t)).astype(np.float32)))
        first = [int(cell[0]) for cell in cells]
        ix, iy, iz = (torch.from_numpy(cell - cell[0]) for cell in cells)
        if not cfg.coarse_smooth:
            lattice = noise_volume(seed, *first, *(int(cell[-1] - cell[0]) + 1 for cell in cells), channels, level)
            parts.append(lattice[:, iz][:, :, iy][:, :, :, ix])
            continue
        lattice = noise_volume(seed, *first, *(int(cell[-1] - cell[0]) + 2 for cell in cells), channels, level)
        sx, sy, sz = steps[0].view(1, 1, 1, -1), steps[1].view(1, 1, -1, 1), steps[2].view(1, -1, 1, 1)

        def along_x(kz, jy):
            rows = lattice[:, kz][:, :, jy]
            return rows[:, :, :, ix] * (1 - sx) + rows[:, :, :, ix + 1] * sx

        near = along_x(iz, iy) * (1 - sy) + along_x(iz, iy + 1) * sy
        far = along_x(iz + 1, iy) * (1 - sy) + along_x(iz + 1, iy + 1) * sy
        spread = ((1 - sx) ** 2 + sx ** 2) * ((1 - sy) ** 2 + sy ** 2) * ((1 - sz) ** 2 + sz ** 2)
        parts.append((near * (1 - sz) + far * sz) / torch.sqrt(spread))
    return torch.cat(parts, 0)


class _Upsample(nn.Module):
    """Trilinear x2 upsampling that keeps only voxels with all their neighbors present.

    ``F.interpolate`` clamps at the edge of the tensor, which would make the
    outermost output voxel on each side depend on where the tensor ends.
    Dropping it leaves a result that depends only on absolute position.
    """

    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)[..., 1:-1, 1:-1, 1:-1]


class SolidGenerator(nn.Module):
    """Valid 3D convolutions and trilinear upsampling: no padding, normalization, attention or pooling."""

    def __init__(self, cfg: SolidConfig = SolidConfig()):
        super().__init__()
        assert len(cfg.widths) == len(cfg.dilations)
        self.cfg = cfg
        self.stride = cfg.stride
        self.ops = []                    # ("conv", dilation) | ("up", 2), in forward order
        layers, cin = [], cfg.in_ch
        for stage, (width, dilations) in enumerate(zip(cfg.widths, cfg.dilations)):
            if stage > 0:
                layers.append(_Upsample())
                self.ops.append(("up", 2))
            for dilation in dilations:
                layers.append(nn.Conv3d(cin, width, 3, dilation=dilation, padding=0))
                layers.append(nn.SiLU())
                self.ops.append(("conv", dilation))
                cin = width
        layers.append(nn.Conv3d(cin, cfg.out_ch, 1))
        self.net = nn.Sequential(*layers)
        for module in self.net:          # no normalization layers, so keep the variance through the depth
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, z):
        """z: (N, in_ch, d, h, w) from ``solid_input`` -> (N, out_ch, D, H, W) in [0, 1]."""
        return torch.sigmoid(self.net(z))

    # --- exact geometry along one axis, in absolute coordinates -------------------
    def in_range(self, a, b):
        """Noise-lattice range [a', b') needed to produce output voxels [a, b)."""
        for kind, p in reversed(self.ops):
            if kind == "conv":
                a, b = a - p, b + p
            else:                        # voxel 2i reads cells i-1 and i; voxel 2i+1 reads i and i+1
                a, b = (a - 1) // 2, b // 2 + 1
        return a, b

    def out_range(self, a, b):
        """Output voxel range produced from noise-lattice range [a, b)."""
        for kind, p in self.ops:
            if kind == "conv":
                a, b = a + p, b - p
            else:
                a, b = 2 * a + 1, 2 * b - 1
        return a, b

    def receptive_field(self):
        """Width in voxels of the noise one output voxel can depend on."""
        a, b = self.in_range(0, 1)
        return (b - a) * self.stride

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def load_solid(path):
    """A trained solid generator and its checkpoint, as saved by scripts/train_solid.py."""
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("kind") != "solid":
        raise ValueError(f"{path}: not a solid texture checkpoint (train one with scripts/train_solid.py)")
    model = SolidGenerator(SolidConfig.from_dict(checkpoint["cfg"]))
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint


@torch.no_grad()
def solid_region_float(model, seed, x0, y0, z0, w, h, d, device="cpu"):
    """Float output (out_ch, d, h, w) in [0, 1] for the voxel box at (x0, y0, z0) of size (w, h, d).

    Hashes the noise for the box plus the exact halo on all three axes, runs
    the network once, and crops.  A slice one voxel thick needs only a slab of
    noise as thick as the halo.
    """
    need = [model.in_range(start, start + size) for start, size in ((x0, w), (y0, h), (z0, d))]
    z = solid_input(model.cfg, seed, *(a for a, _ in need), *(b - a for a, b in need)).to(device)
    out = model(z[None])[0]
    ox, oy, oz = (model.out_range(a, b)[0] for a, b in need)
    assert out.shape[1] >= z0 - oz + d and out.shape[2] >= y0 - oy + h and out.shape[3] >= x0 - ox + w
    return out[:, z0 - oz:z0 - oz + d, y0 - oy:y0 - oy + h, x0 - ox:x0 - ox + w].cpu()


def solid_block(model, seed, x0, y0, z0, w, h, d, tile=64, device="cpu"):
    """Quantized box of the solid: ``(color, height)`` as uint8 (d, h, w, 3) and uint16 (d, h, w).

    Large boxes are produced in ``tile``-sized pieces.  Pieces are independent
    and exact, so the result does not depend on the tiling beyond float
    rounding (at most one step).  ``height`` is None for a color-only model.
    """
    model = model.to(device).eval()
    color = np.empty((d, h, w, 3), np.uint8)
    height = np.empty((d, h, w), np.uint16) if model.cfg.out_ch >= 4 else None
    for tz in range(0, d, tile):
        for ty in range(0, h, tile):
            for tx in range(0, w, tile):
                tw, th, td = min(tile, w - tx), min(tile, h - ty), min(tile, d - tz)
                f = solid_region_float(model, seed, x0 + tx, y0 + ty, z0 + tz, tw, th, td, device).clamp(0, 1)
                box = np.s_[tz:tz + td, ty:ty + th, tx:tx + tw]
                color[box] = (f[:3] * 255.0 + 0.5).floor().to(torch.uint8).permute(1, 2, 3, 0).numpy()
                if height is not None:
                    height[box] = (f[3] * HEIGHT_MAX + 0.5).floor().to(torch.int32).numpy()
    return color, height


def solid_face(model, seed, origin, u_axis, v_axis, w, h, tile=96, device="cpu"):
    """Color and height on any plane through the solid: uint8 (h, w, 3) and uint16 (h, w).

    Pixel (i, j) sits at ``origin + i * u_axis + j * v_axis`` in voxel
    coordinates.  The solid is generated for the boxes the plane passes
    through, quantized, and read with trilinear interpolation, so the result
    is a function of the sample positions alone.  An axis-aligned plane at
    whole-voxel positions returns the voxels themselves and costs one slab.
    A tilted plane costs more, because the boxes that bound it are thicker.
    """
    origin, u_axis, v_axis = (np.asarray(a, np.float64) for a in (origin, u_axis, v_axis))
    color = np.empty((h, w, 3), np.uint8)
    height = np.empty((h, w), np.uint16) if model.cfg.out_ch >= 4 else None
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            tw, th = min(tile, w - tx), min(tile, h - ty)
            jj, ii = np.meshgrid(np.arange(ty, ty + th), np.arange(tx, tx + tw), indexing="ij")
            points = origin + ii[..., None] * u_axis + jj[..., None] * v_axis          # (th, tw, 3) as x, y, z
            cell = np.floor(points).astype(np.int64)
            t = points - cell
            low = cell.reshape(-1, 3).min(0)
            # The far neighbor along an axis is read only where a sample sits between two voxels.
            di, dj, dk = (int((t[..., axis] > 0).any()) for axis in range(3))
            size = cell.reshape(-1, 3).max(0) - low + 1 + np.array([di, dj, dk])
            box_color, box_height = solid_block(model, seed, *(int(c) for c in low), *(int(s) for s in size),
                                                device=device)
            i, j, k = (cell[..., axis] - low[axis] for axis in range(3))
            tx_, ty_, tz_ = t[..., 0], t[..., 1], t[..., 2]

            def read(volume):
                """Trilinear read of (d, h, w, ...) at the sample points, in float64."""
                volume = volume.astype(np.float64)
                extra = (None,) * (volume.ndim - 3)
                fx, fy, fz = tx_[(...,) + extra], ty_[(...,) + extra], tz_[(...,) + extra]
                along_x = lambda kk, jj: volume[kk, jj, i] * (1.0 - fx) + volume[kk, jj, i + di] * fx
                near = along_x(k, j) * (1.0 - fy) + along_x(k, j + dj) * fy
                far = along_x(k + dk, j) * (1.0 - fy) + along_x(k + dk, j + dj) * fy
                return np.floor(near * (1.0 - fz) + far * fz + 0.5)

            color[ty:ty + th, tx:tx + tw] = read(box_color).astype(np.uint8)
            if height is not None:
                height[ty:ty + th, tx:tx + tw] = read(box_height).astype(np.uint16)
    return color, height
