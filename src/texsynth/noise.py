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


# --- parametric lattice: the regular structure of ONE texture as a few numbers -----------------------------
# The bank above offers every pitch and leaves the generator to choose; nothing forced it to, and it chose
# about the same ones for every texture.  Here a texture states its own structure: params =
#   (px, py, bond, vert, sx, sy)
#   px, py   spacing (px) of the vertical lines (along x) and of the horizontal lines (along y); 0 = none
#   bond     shift of each row against the previous one, as a fraction of the cell width (0 = tiles and
#            planks stacked, 1/2 = running-bond brick, 1/3 = third bond)
#   vert     0: rows run along x (the usual brick wall); 1: rows run along y (the same wall turned 90 degrees)
#   sx, sy   strength of the x and y structure (0 = off, 0.5 = weak, 1 = clear); scales those channels
# One lattice, N_PL channels per stage-0 cell: random value of the cell, random value of the row, distance to
# the nearest border along x and along y (relative to the cell, and in px capped at 12), and the position
# inside the cell as sin/cos on each axis.  Every feature is the mean over the 4 x 4 pixels of the stage-0
# cell, not a sample at its centre, so a border that falls between pixels does not snap to the 4 px grid.
# Exactness at any distance: pitches are integers in units of 1/64 px (multiples of 12, so that bonds 1/4, 1/3
# and 1/2 are exact integers too), and cell, row and shift come from int64 floor division of absolute
# coordinates; floats only ever hold the small remainder inside a cell.
N_PL = 10
PL_UNIT = 64                                         # pitch resolution: 1/64 px
PL_STEP = 12                                         # pitches are multiples of 12 units
PL_BONDS = ((0.0, 0, 1), (0.25, 1, 4), (1 / 3, 1, 3), (0.5, 1, 2))
PL_MIN_PITCH = 8.0
NO_STRUCTURE = (0.0, 0.0, 0.0, 0, 0.0, 0.0)


def canon_params(params):
    """(Px, Py, bond_num, bond_den, vert, sx, sy): pitches as integer units, bond snapped to 0, 1/4, 1/3, 1/2."""
    px, py, bond, vert, sx, sy = params

    def q(p, s):
        if not p or p < PL_MIN_PITCH or s <= 0:
            return 0, 0.0
        return PL_STEP * max(1, int(round(PL_UNIT * float(p) / PL_STEP))), float(s)
    Px, sx = q(px, sx)
    Py, sy = q(py, sy)
    _, num, den = min(PL_BONDS, key=lambda c: abs(c[0] - min(abs(bond), 1.0 - abs(bond))))
    return Px, Py, num, den, int(bool(vert)), sx, sy


def transform_params(params, k=0, scale=1.0):
    """Parameters of the same texture turned by k * 90 degrees (flips change nothing) and resized by `scale`."""
    px, py, bond, vert, sx, sy = params
    px, py = px * scale, py * scale
    if k % 2:
        px, py, sx, sy, vert = py, px, sy, sx, 1 - int(bool(vert))
    return (px, py, bond, vert, sx, sy)


def param_lattice_field(seed, x0, y0, w, h, params, stride=4, device=None):
    """The N_PL parametric-lattice channels for the stage-0 cells [x0, x0+w) x [y0, y0+h): (N_PL, h, w)."""
    Px, Py, num, den, vert, sx, sy = canon_params(params)
    out = np.zeros((N_PL, h * stride, w * stride), np.float32)
    if Px or Py:
        X = np.arange(x0 * stride, (x0 + w) * stride, dtype=np.int64)
        Y = np.arange(y0 * stride, (y0 + h) * stride, dtype=np.int64)
        if vert == 0:
            Pu, Pv, U, V = Px, Py, X[None, :], Y[:, None]       # u along the rows, v across them
        else:
            Pu, Pv, U, V = Py, Px, Y[:, None], X[None, :]
        base = _base(seed, 900)
        off_u = int(_hash_vals(base, 1) % _U(Pu)) if Pu else 0
        off_v = int(_hash_vals(base, 2) % _U(Pv)) if Pv else 0
        shape = (h * stride, w * stride)
        if Pv:
            vq = PL_UNIT * V + off_v
            r = np.floor_divide(vq, Pv)
            remv = vq - r * Pv
        else:
            r, remv = np.zeros_like(V), None
        shift = ((r % Pu) * (Pu * num // den)) % Pu if (Pu and Pv and num) else 0
        if Pu:
            uq = PL_UNIT * U + off_u + shift
            c = np.floor_divide(uq, Pu)
            remu = uq - c * Pu
        else:
            c, remu = np.zeros(shape, np.int64), None
        r = np.broadcast_to(r, shape); c = np.broadcast_to(c, shape)
        rows = np.arange(int(r.min()), int(r.max()) + 1, dtype=np.int64)[:, None]
        cols = np.arange(int(c.min()), int(c.max()) + 1, dtype=np.int64)[None, :]
        table = _to_unit(_hash_vals(base, 3, rows, cols))                   # one value per cell (row, column)
        val = table[r - int(r.min()), c - int(c.min())]
        rowval = _to_unit(_hash_vals(base, 4, np.arange(int(r.min()), int(r.max()) + 1, dtype=np.int64)))[r - int(r.min())] if Pv else None

        def axis_feats(rem, P):
            if rem is None:
                return None
            frac = (rem.astype(np.float64) / P)
            ang = frac * (2 * np.pi)
            dpx = np.minimum(rem, P - rem).astype(np.float64) / PL_UNIT
            return [(2 * np.minimum(frac, 1 - frac)).astype(np.float32), (np.minimum(dpx, 12.0) / 12.0).astype(np.float32),
                    np.sin(ang).astype(np.float32), np.cos(ang).astype(np.float32)]
        fu, fv = axis_feats(remu, Pu), axis_feats(remv, Pv)
        fx, fy = (fu, fv) if vert == 0 else (fv, fu)
        sa = max(sx, sy)
        out[0] = val * np.float32(sa)
        if rowval is not None:
            out[1] = rowval * np.float32(sa)
        for feats, s_, idx in ((fx, sx, (2, 4, 6, 7)), (fy, sy, (3, 5, 8, 9))):
            if feats is not None:
                for ch, f in zip(idx, feats):
                    out[ch] = f * np.float32(s_)
    acc = 0
    for i in range(stride):                                  # fixed summation order: exact for any window
        for j in range(stride):
            acc = acc + out[:, i::stride, j::stride]
    t = torch.from_numpy(np.ascontiguousarray(acc / np.float32(stride * stride)))
    return t if device is None else t.to(device)


# ---- Stone cells and streaks ----------------------------------------------------------------------------------
# Stone cells: a Voronoi diagram of hashed points, one jittered point per square of `g` px, at each size g.  A
# pixel belongs to the nearest point's cell.  Channels per size: the cell's two random values (one colour per
# stone, paver or pebble), the distance to the cell's point and the distance to the cell's border (sharp joints
# between stones), the last two relative to g.  Later stages get the first value and the border distance only.
# Exactness at any distance: points are integers in half-pixel units, cell indices come from int64 floor
# division, and squared distances are exact int64; floats only hold the small final distances.
CELL_LEVEL = 1300
N_CELL_FULL, N_CELL_STAGE = 4, 2


def cell_field(seed, x0, y0, w, h, sizes, stride=4, full=True, min_stride=2):
    """Stone-cell channels for the cells [x0, x0+w) x [y0, y0+h) of a stage whose cells are `stride` px wide,
    sampled at each cell's centre: (N_CELL_FULL or N_CELL_STAGE) * len(sizes) channels, (C, h, w) float32.
    Stages finer than `min_stride` px take the `min_stride` px cells, each repeated (nearest), which is 4 times
    cheaper at 1 px and still a pure function of absolute coordinates."""
    if stride < min_stride:
        f = min_stride // stride
        X0, Y0 = x0 // f, y0 // f
        X1, Y1 = -(-(x0 + w) // f), -(-(y0 + h) // f)
        c = cell_field(seed, X0, Y0, X1 - X0, Y1 - Y0, sizes, stride=min_stride, full=full, min_stride=min_stride)
        c = c.repeat_interleave(f, 1).repeat_interleave(f, 2)
        return c[:, y0 - Y0 * f:y0 - Y0 * f + h, x0 - X0 * f:x0 - X0 * f + w].contiguous()
    out = []
    sx = 2 * stride * np.arange(x0, x0 + w, dtype=np.int64) + stride        # cell centres in half-pixel units
    sy = 2 * stride * np.arange(y0, y0 + h, dtype=np.int64) + stride
    for k, g in enumerate(sizes):
        G = 2 * int(g)                                                       # a point square, in half pixels
        base = _base(seed, CELL_LEVEL + k)
        ci, rx = _floordiv_rem(sx, G)
        cj, ry = _floordiv_rem(sy, G)
        i0, j0 = int(ci.min()) - 1, int(cj.min()) - 1
        cols = np.arange(i0, int(ci.max()) + 2, dtype=np.int64)[None, :]
        rows = np.arange(j0, int(cj.max()) + 2, dtype=np.int64)[:, None]
        jx = (_hash_vals(base, 1, rows, cols) % _U(G)).astype(np.int64)    # the point of each square
        jy = (_hash_vals(base, 2, rows, cols) % _U(G)).astype(np.int64)
        a, b = ci - i0, cj - j0
        D = np.empty((9, h, w), np.int64)
        for n, (dj, di) in enumerate((dj, di) for dj in (-1, 0, 1) for di in (-1, 0, 1)):
            R, C = (b + dj)[:, None], (a + di)[None, :]
            dx = rx[None, :] - (di * G + jx[R, C])
            dy = ry[:, None] - (dj * G + jy[R, C])
            D[n] = dx * dx + dy * dy                                         # exact int64
        near = np.argmin(D, axis=0)                                          # first of equals: deterministic
        two = np.partition(D, 1, axis=0)
        f1, f2 = np.sqrt(two[0].astype(np.float64)), np.sqrt(two[1].astype(np.float64))
        R, C = b[:, None] + (near // 3 - 1), a[None, :] + (near % 3 - 1)
        edge = np.minimum((f2 - f1) / G, 1.0).astype(np.float32)
        v1 = _to_unit(_hash_vals(base, 3, rows, cols))[R, C]
        if full:
            v2 = _to_unit(_hash_vals(base, 4, rows, cols))[R, C]
            out += [v1, v2, np.minimum(f1 / G, 1.5).astype(np.float32), edge]
        else:
            out += [v1, edge]
    return torch.from_numpy(np.stack(out).astype(np.float32)) if out else torch.zeros(0, h, w)


# Streaks: hashed values that stay constant along a direction (grain, twill, brushed or combed surfaces, seams and
# lines of one colour).  For each direction (a, b) the value at stage cell (i, j) depends on a*i + b*j (which line)
# and, for the second channel, also on which 16-cell segment of that line.  Pure integer keys: exact anywhere.
STREAK_LEVEL = 1400
STREAK_DIRS = ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2))
STREAK_SEG = 16
N_STREAK = 2 * len(STREAK_DIRS)


def streak_field(seed, x0, y0, w, h, level=0):
    """(N_STREAK, h, w) float32 streak channels for the stage cells [x0, x0+w) x [y0, y0+h)."""
    i = np.arange(x0, x0 + w, dtype=np.int64)[None, :]
    j = np.arange(y0, y0 + h, dtype=np.int64)[:, None]
    out = []
    for k, (a, b) in enumerate(STREAK_DIRS):
        base = _base(seed, STREAK_LEVEL + 16 * level + k)
        line = np.broadcast_to(a * i + b * j, (h, w))
        along = np.broadcast_to(np.floor_divide(-b * i + a * j, STREAK_SEG * (a * a + b * b)), (h, w))
        l0, a0 = int(line.min()), int(along.min())
        lines = np.arange(l0, int(line.max()) + 1, dtype=np.int64)
        alongs = np.arange(a0, int(along.max()) + 1, dtype=np.int64)
        out.append(_to_unit(_hash_vals(base, 1, lines))[line - l0])                       # hash each line once
        out.append(_to_unit(_hash_vals(base, 2, lines[:, None], alongs[None, :]))[line - l0, along - a0])
    return torch.from_numpy(np.stack(out).astype(np.float32))


def build_input(noise_ch, coarse, seed, x0, y0, w, h, lattice=False, device=None, plattice=None, cells=(), stride=4,
                flow=None, flow_dir=False, flow_ch=False):
    """Generator input for the stage-0 lattice window [x0, x0+w) x [y0, y0+h): (in_ch, h, w).

    Level 0 is fine noise, one cell per stage-0 cell.  Each (factor, channels) in `coarse` adds an
    independent hashed lattice whose cells are `factor` stage-0 cells wide, smoothly interpolated
    (smoothstep-weighted bilinear value noise, rescaled to unit variance).  Hard-edged blocks would
    print a visible grid of that period into the texture.  Every value is a pure function of absolute
    cell indices, so any window is exactly the crop of any larger window.  Coarse levels give
    large-scale structure without enlarging the receptive field.  With `lattice`, the cell and stripe
    channels of `lattice_field` are appended (computed on `device` if given).  With `plattice`, the
    parameters of one texture (see `param_lattice_field`), its N_PL parametric-lattice channels are appended.
    With `cells` (sizes in px), the stone-cell channels of `cell_field` for stage-0 cells `stride` px wide.
    `flow` = flow params of one texture (`flow.py`): with `flow_dir` the coarse levels are stretched along its
    direction (`flow.coarse_levels`), with `flow_ch` its N_FLOW line and band channels are appended.
    """
    parts = [noise_field(seed, x0, y0, w, h, noise_ch, level=0)]
    if flow_dir or flow_ch:
        assert flow is not None, "this input needs the texture's flow params (texsynth.flow)"
        from .flow import coarse_levels
    if flow_dir:
        parts += coarse_levels(seed, coarse, x0, y0, w, h, flow[0], flow[1])
    for lv, (f, ch) in enumerate(() if flow_dir else coarse, start=1):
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
        if device is not None:                                   # interpolate where the network runs: on a busy
            c, ix, iy, sx, sy = (t.to(device) for t in (c, ix, iy, sx, sy))   # CPU this step dominated region time
        sx = sx[None, None, :]; sy = sy[None, :, None]
        c00 = c[:, iy][:, :, ix];     c01 = c[:, iy][:, :, ix + 1]
        c10 = c[:, iy + 1][:, :, ix]; c11 = c[:, iy + 1][:, :, ix + 1]
        top = (1 - sx) * c00 + sx * c01
        bot = (1 - sx) * c10 + sx * c11
        v = (1 - sy) * top + sy * bot
        norm = torch.sqrt(((1 - sx) ** 2 + sx ** 2) * ((1 - sy) ** 2 + sy ** 2))   # keep unit variance
        parts.append(v / norm)
    if plattice is not None:
        parts.append(param_lattice_field(seed, x0, y0, w, h, plattice))
    if cells:
        parts.append(cell_field(seed, x0, y0, w, h, cells, stride=stride, full=True))
    if flow_ch:
        from .flow import flow_field
        parts.append(flow_field(seed, x0, y0, w, h, flow, step=stride))
    z = torch.cat(parts if device is None else [p.to(device) for p in parts], 0)
    if lattice:
        lat = lattice_field(seed, x0, y0, w, h, device=device)
        return torch.cat([z.to(lat.device), lat], 0)
    return z if device is None else z.to(device)
