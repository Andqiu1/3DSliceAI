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
