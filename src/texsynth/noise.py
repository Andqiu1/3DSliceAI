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


# --- lattice channels: hard-edged cells and stripes at a bank of pitches ---------------------------
# Hashed noise has no sense of position, so a network fed only that cannot place regularly spaced
# lines (mortar between bricks, gaps between planks or tiles).  These channels hand it the geometry:
# stripes along x and along y, and brick-like lattices (rows of height H, each row shifted by a
# random amount), at pitches from 19 to 205 px.  Each cell has a random value, and every channel set
# carries the phase inside the cell and the distance to the nearest border.  The generator picks, per
# texture, which pitches to use (a learned gate on the input channels, driven by the texture code).
# All of it is integer arithmetic on absolute coordinates, so it is exact at any distance and any
# window is the crop of any larger window, like the noise.
LAYOUT_LEVEL = 777                                  # noise level of the layout network's input


def layout_noise(seed, x0, y0, w, h, channels):
    """Hashed noise for the layout network: layout cells [x0, x0+w) x [y0, y0+h) (16 px each), (channels, h, w)."""
    return noise_field(seed, x0, y0, w, h, channels, level=LAYOUT_LEVEL)


LATTICE_PITCHES = (19, 23, 28, 33, 40, 48, 57, 69, 83, 99, 119, 143, 171, 205)
LATTICE_ASPECTS = (2.0, 3.5)                        # brick width : height
_N_STRIPE = 4                                       # value, sin, cos, border distance
_N_BRICK = 5                                        # value, border distance x, border distance y, sin, cos
N_LATTICE = len(LATTICE_PITCHES) * 2 * _N_STRIPE + len(LATTICE_PITCHES) * len(LATTICE_ASPECTS) * _N_BRICK
_DNORM = np.float32(16.0)                           # border distances are in units of 16 px, capped at 3


def _hash_vals(base, *keys):
    """Uniform values on [-sqrt3, sqrt3) (zero mean, unit variance) from a 64-bit base and integer keys."""
    with np.errstate(over="ignore"):
        h = base
        for k in keys:
            h = _mix(h ^ _mix(np.asarray(k).astype(np.int64).astype(_U) * _GOLDEN + _CX))
    return h


def _to_unit(h):
    u = (h >> _U(40)).astype(np.int64).astype(np.float32) / np.float32(1 << 24)
    return (u * np.float32(2.0) - np.float32(1.0)) * _SQRT3


def _base(seed, level):
    with np.errstate(over="ignore"):
        return _mix(_U(int(seed) & 0xFFFFFFFFFFFFFFFF) + _GOLDEN * _U(int(level) + 1))


def _floordiv_rem(t, p):
    c = np.floor_divide(t, p)
    return c, t - c * p


def _stripes(coord, p, base):
    """Channels (4, n) of 1-D cells of width p along one axis: value, sin, cos, border distance."""
    off = int(_hash_vals(base, 0) % _U(p))
    c, rem = _floordiv_rem(coord + off, p)
    ph = (rem.astype(np.float32) / np.float32(p)) * np.float32(2 * np.pi)
    d = np.minimum(np.minimum(rem, p - rem).astype(np.float32) / _DNORM, np.float32(3.0))
    return np.stack([_to_unit(_hash_vals(base, 1, c)), np.sin(ph), np.cos(ph), d]).astype(np.float32)


def lattice_field(seed, x0, y0, w, h, stride=4, device=None):
    """The N_LATTICE lattice channels for the stage-0 cells [x0, x0+w) x [y0, y0+h): (N_LATTICE, h, w).
    A stage-0 cell is `stride` px wide; its features are taken at its centre pixel."""
    dev = torch.device(device or "cpu")
    X = np.arange(x0, x0 + w, dtype=np.int64) * stride + stride // 2
    Y = np.arange(y0, y0 + h, dtype=np.int64) * stride + stride // 2
    out, lid = [], 0
    for p in LATTICE_PITCHES:
        fx = torch.from_numpy(_stripes(X, p, _base(seed, 100 + lid))).to(dev)       # (4, w)
        fy = torch.from_numpy(_stripes(Y, p, _base(seed, 200 + lid))).to(dev)       # (4, h)
        out += [fx[:, None, :].expand(-1, h, -1), fy[:, :, None].expand(-1, -1, w)]
        lid += 1
    for p in LATTICE_PITCHES:
        for a in LATTICE_ASPECTS:
            H = max(6, int(round(p / a)))
            base = _base(seed, 300 + lid)
            oy = int(_hash_vals(base, 0) % _U(H)); ox = int(_hash_vals(base, 1) % _U(p))
            ry, remy = _floordiv_rem(Y + oy, H)                                       # (h,)
            roff = (_hash_vals(base, 2, ry) % _U(p)).astype(np.int64)                 # one shift per row
            dy = np.minimum(np.minimum(remy, H - remy).astype(np.float32) / _DNORM, np.float32(3.0))
            cmin = int((X[0] + ox + roff.min()) // p); cmax = int((X[-1] + ox + roff.max()) // p)
            rmin, rmax = int(ry.min()), int(ry.max())
            rows = np.arange(rmin, rmax + 1, dtype=np.int64)[:, None]; cols = np.arange(cmin, cmax + 1, dtype=np.int64)[None, :]
            table = torch.from_numpy(_to_unit(_hash_vals(base, 3, rows, cols))).to(dev)   # value per brick
            t = torch.from_numpy(X + ox).to(dev)[None, :] + torch.from_numpy(roff).to(dev)[:, None]   # (h, w)
            cx = torch.div(t, p, rounding_mode="floor")
            rem = t - cx * p
            val = table[torch.from_numpy(ry - rmin).to(dev)[:, None], cx - cmin]
            dx = (torch.minimum(rem, p - rem).float() / float(_DNORM)).clamp(max=3.0)
            ph = rem.float() / float(p) * float(2 * np.pi)
            dyt = torch.from_numpy(dy).to(dev)[:, None].expand(-1, w)
            out += [torch.stack([val, dx, dyt, torch.sin(ph), torch.cos(ph)])]
            lid += 1
    return torch.cat([o if o.dim() == 3 else o[None] for o in out], 0).contiguous()


def build_input(noise_ch, coarse, seed, x0, y0, w, h, lattice=False, device=None):
    """Generator input for the stage-0 lattice window [x0, x0+w) x [y0, y0+h): (in_ch, h, w).

    Level 0 is fine noise, one cell per stage-0 cell.  Each (factor, channels) in `coarse` adds an
    independent hashed lattice whose cells are `factor` stage-0 cells wide, smoothly interpolated
    (smoothstep-weighted bilinear value noise, rescaled to unit variance).  Hard-edged blocks would
    print a visible grid of that period into the texture.  Every value is a pure function of absolute
    cell indices, so any window is exactly the crop of any larger window.  Coarse levels give
    large-scale structure without enlarging the receptive field.  With `lattice`, the cell and stripe
    channels of `lattice_field` are appended (computed on `device` if given).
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
    z = torch.cat(parts, 0)
    if lattice:
        lat = lattice_field(seed, x0, y0, w, h, device=device)
        return torch.cat([z.to(lat.device), lat], 0)
    return z if device is None else z.to(device)
