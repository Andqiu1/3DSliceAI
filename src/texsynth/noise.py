"""Hashed lattice noise.

Every lattice cell (x, y) gets a random vector that depends only on
(x, y, seed, level, channel).  There is no stored state and no sequential RNG,
so any window of the infinite field can be produced independently and
neighbouring windows agree exactly.  Coordinates are 64-bit integers, so
results are exact at any distance from the origin, and the values are built
from integer arithmetic only (24-bit mantissa -> float32 is exact).
"""
import numpy as np
import torch

_U = np.uint64
_GOLDEN = _U(0x9E3779B97F4A7C15)
_CX = _U(0xD6E8FEB86659FD93)
_CY = _U(0xA0761D6478BD642F)
_SQRT3 = np.float32(np.sqrt(3.0))


def _mix(z):
    """SplitMix64 finalizer: a bijective 64-bit avalanche hash (wraps mod 2**64)."""
    z = (z ^ (z >> _U(30))) * _U(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> _U(27))) * _U(0x94D049BB133111EB)
    return z ^ (z >> _U(31))


def noise_field(seed, x0, y0, w, h, channels, level=0):
    """Return the noise window [x0, x0+w) x [y0, y0+h) as float32 (channels, h, w).

    Values are uniform on [-sqrt(3), sqrt(3)) (zero mean, unit variance).
    `x0`, `y0` are signed 64-bit lattice coordinates; `level` selects an
    independent field (used for multi-scale noise).
    """
    with np.errstate(over="ignore"):
        base = _mix(_U(int(seed) & 0xFFFFFFFFFFFFFFFF) + _GOLDEN * _U(int(level) + 1))
        xs = (np.arange(x0, x0 + w, dtype=np.int64)).astype(_U)  # negatives wrap mod 2**64
        ys = (np.arange(y0, y0 + h, dtype=np.int64)).astype(_U)
        hx = _mix(base ^ _mix(xs * _GOLDEN + _CX))               # (w,)
        hy = _mix(base + _mix(ys * _GOLDEN + _CY))               # (h,)
        cell = _mix(hy[:, None] ^ (hx[None, :] * _CX))           # (h, w)
        ch = (np.arange(channels, dtype=np.int64) + 1).astype(_U)
        hc = _mix(cell[None] + ch[:, None, None] * _GOLDEN)      # (c, h, w)
    u = (hc >> _U(40)).astype(np.int64).astype(np.float32) / np.float32(1 << 24)  # [0, 1), exact
    return torch.from_numpy((u * np.float32(2.0) - np.float32(1.0)) * _SQRT3)


def build_input(noise_ch, coarse, seed, x0, y0, w, h):
    """Generator input for the stage-0 lattice window [x0, x0+w) x [y0, y0+h): (in_ch, h, w).

    Level 0 is fine noise, one cell per stage-0 cell.  Each (factor, channels) in `coarse` adds an
    independent hashed lattice whose cells are `factor` stage-0 cells wide, smoothly interpolated
    (smoothstep-weighted bilinear value noise, rescaled to unit variance).  Hard-edged blocks would
    print a visible grid of that period into the texture.  Every value is a pure function of absolute
    cell indices, so any window is exactly the crop of any larger window.  Coarse levels give
    large-scale structure without enlarging the receptive field.
    """
    parts = [noise_field(seed, x0, y0, w, h, noise_ch, level=0)]
    for lv, (f, ch) in enumerate(coarse, start=1):
        def axis(a0, n):
            i = np.arange(a0, a0 + n, dtype=np.int64)
            c = i // f                                           # floor: correct for negatives
            t = ((i - c * f).astype(np.float64) / f)
            s_ = (t * t * (3.0 - 2.0 * t)).astype(np.float32)    # smoothstep
            return c, torch.from_numpy(s_)
        cx, sx = axis(x0, w)
        cy, sy = axis(y0, h)
        cx0, cy0 = int(cx[0]), int(cy[0])
        c = noise_field(seed, cx0, cy0, int(cx[-1]) - cx0 + 2, int(cy[-1]) - cy0 + 2, ch, level=lv)
        ix = torch.from_numpy(cx - cx0); iy = torch.from_numpy(cy - cy0)
        sx = sx[None, None, :]; sy = sy[None, :, None]
        c00 = c[:, iy][:, :, ix];     c01 = c[:, iy][:, :, ix + 1]
        c10 = c[:, iy + 1][:, :, ix]; c11 = c[:, iy + 1][:, :, ix + 1]
        top = (1 - sx) * c00 + sx * c01
        bot = (1 - sx) * c10 + sx * c11
        v = (1 - sy) * top + sy * bot
        norm = torch.sqrt(((1 - sx) ** 2 + sx ** 2) * ((1 - sy) ** 2 + sy ** 2))   # keep unit variance
        parts.append(v / norm)
    return torch.cat(parts, 0)
