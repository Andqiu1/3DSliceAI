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
    base = _base(seed, level)
    with np.errstate(over="ignore"):
        xs = (np.arange(x0, x0 + w, dtype=np.int64)).astype(_U)  # negatives wrap mod 2**64
        ys = (np.arange(y0, y0 + h, dtype=np.int64)).astype(_U)
        hx = _mix(base ^ _mix(xs * _GOLDEN + _CX))               # (w,)
        hy = _mix(base + _mix(ys * _GOLDEN + _CY))               # (h,)
        cell = _mix(hy[:, None] ^ (hx[None, :] * _CX))           # (h, w)
        ch = (np.arange(channels, dtype=np.int64) + 1).astype(_U)
        hc = _mix(cell[None] + ch[:, None, None] * _GOLDEN)      # (c, h, w)
    return torch.from_numpy(_to_unit(hc))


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
    """Hashes to float32 values uniform on [-sqrt(3), sqrt(3)): the top 24 bits, which a float32 holds exactly."""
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
# An optional 7th element, `layout` = kind + 4 * rot45 + 8 * mirror, draws other ways of laying bricks with the
# same channels (a 6-tuple is kind 0, unchanged bit for bit):
#   kind 0   the grid above;  kind 1   herringbone, bricks px long and py wide (any length over the width);
#            kind 2   basketweave, squares px wide, each holding px/py bricks (rounded to a whole number) that
#            alternate direction like a chequerboard
#            kind 3   chevron, columns px wide of planks py wide slanted at 45 degrees, whose joints meet on the
#            straight seams between columns (planks cut at 45 degrees, as in chevron parquet)
#   rot45    the layout turned 45 degrees (lengths measured along the turned axes)
#   corner   (8th element, grid only, square or at 45 degrees, no bond) the half-diagonal in px of a small square
#            turned 45 degrees at every corner of the grid, a piece of its own (octagon-and-square floors); the
#            row-value channel is then +1 on the small squares and -1 on the tiles
#   16       (layout bit) any periodic tiling: two repeat vectors and a map of the pieces of one repeat, in
#            params[7:13] (see texsynth.tiling)
#   mirror   grid: a chequerboard, whose row-value channel says which colour of tile the pixel is in (+1 or -1)
#            instead of a random value per row; herringbone: its zigzag runs along the other diagonal of its axes;
#            chevron: seams run along the first axis (horizontal) instead of the second
# For kinds 1 and 2 the x and y channels are along the layout's own axes, and the row-value channel says which
# way the brick under the pixel points (+1 along the first axis, -1 along the second).  For a chevron the x
# channels are along the plank (distance to the seams) and the y channels across it, and the row-value channel
# says which way the column slants.  Turned 45 degrees, the
# axes are the integer diagonals x + y and y - x, so the layout stays exact at any distance.
N_PL = 10
PL_UNIT = 64                                         # pitch resolution: 1/64 px
PL_STEP = 12                                         # pitches are multiples of 12 units
PL_BONDS = ((0.0, 0, 1), (0.25, 1, 4), (1 / 3, 1, 3), (0.5, 1, 2))
PL_MIN_PITCH = 8.0


def canon_params(params):
    """(Px, Py, bond_num, bond_den, vert, sx, sy): pitches as integer units, bond snapped to 0, 1/4, 1/3, 1/2.
    A layout (7th element) is ignored here: see `layout_of`."""
    px, py, bond, vert, sx, sy = params[:6]

    def q(p, s):
        if not p or p < PL_MIN_PITCH or s <= 0:
            return 0, 0.0
        return PL_STEP * max(1, int(round(PL_UNIT * float(p) / PL_STEP))), float(s)
    Px, sx = q(px, sx)
    Py, sy = q(py, sy)
    _, num, den = min(PL_BONDS, key=lambda c: abs(c[0] - min(abs(bond), 1.0 - abs(bond))))
    return Px, Py, num, den, int(bool(vert)), sx, sy


def layout_of(params):
    """(kind, rot45, mirror) of a parametric lattice's params (see `param_lattice_field`)."""
    lay = int(round(float(params[6]))) if len(params) > 6 else 0
    return lay & 3, (lay >> 2) & 1, (lay >> 3) & 1


def transform_params(params, k=0, scale=1.0, flip=False):
    """Parameters of the same texture turned by k * 90 degrees, then mirrored left to right if `flip`, and resized
    by `scale`.  A plain grid does not change when mirrored; a 45-degree grid swaps its axes; a herringbone swaps
    the diagonal its zigzag runs along, and so does a 45-degree chevron; a basketweave stays as it is.  A bond of
    1/3 or 1/4 shifts its rows to one side, and `canon_params` knows only that one: mirrored or turned by 90 degrees,
    such a wall keeps its old shift."""
    from .tiling import is_tiling, transform
    if is_tiling(params):
        return transform(params, k, scale, flip)
    px, py, bond, vert, sx, sy = params[:6]
    px, py = px * scale, py * scale
    kind, rot, mirror = layout_of(params)
    if kind == 0 and (k + (flip if rot else 0)) % 2:
        px, py, sx, sy, vert = py, px, sy, sx, 1 - int(bool(vert))
    if kind == 1:
        mirror ^= (k + (0 if rot else flip)) % 2
    if kind == 3:
        mirror ^= (k + (flip if rot else 0)) % 2         # a square chevron mirrored is the same, shifted; at 45 degrees its seams swap diagonals
    out = (px, py, bond, vert, sx, sy)
    if len(params) > 7:
        return out + (kind + 4 * rot + 8 * mirror, params[7] * scale)
    return out + (kind + 4 * rot + 8 * mirror,) if len(params) > 6 else out


def _axis_feats(rem, P, k2=1.0):
    """Border distance (relative, and in px capped at 12) and sin/cos of the position inside a cell of length P
    (scalar or per pixel), from the remainder `rem` (integer units)."""
    frac = rem.astype(np.float64) / P
    ang = frac * (2 * np.pi)
    dpx = np.minimum(rem, P - rem).astype(np.float64) / (PL_UNIT * k2)
    return [(2 * np.minimum(frac, 1 - frac)).astype(np.float32), (np.minimum(dpx, 12.0) / 12.0).astype(np.float32),
            np.sin(ang).astype(np.float32), np.cos(ang).astype(np.float32)]


def _pattern(out, seed, FA, FB, Pl, Pw, kind, mirror, sa, sb, k2, shape):
    """Herringbone (kind 1) or basketweave (kind 2) bricks Pl long and Pw wide (integer units) on the frame
    coordinates FA, FB (px, int64), written into `out` (N_PL, *shape).  Brick, band and square indices come from
    int64 floor division of absolute coordinates, as for the grid."""
    W = Pw
    L = max(Pl, Pw + PL_STEP) if kind == 1 else max(2, int(round(Pl / Pw))) * Pw   # basketweave: whole bricks per square
    base = _base(seed, 910 + kind)
    A = np.broadcast_to(PL_UNIT * FA, shape) * (-1 if (mirror and kind == 1) else 1)
    B = np.broadcast_to(PL_UNIT * FB, shape)
    if kind == 3:
        # Chevron: columns Pl wide; in each, planks slanted at 45 degrees, Pw wide across the grain, run from seam
        # to seam, and their joints meet the next column's on the seam (a zigzag v = b + triangle wave of a).
        if mirror:
            A, B = B, A                                  # seams along the first axis instead
        C = Pl
        P = PL_STEP * max(1, int(round(Pw * np.sqrt(2.0) / PL_STEP)))      # joint spacing along the seam
        A = A + int(_hash_vals(base, 1) % _U(2 * C)); B = B + int(_hash_vals(base, 2) % _U(P))
        col, ra = _floordiv_rem(A, C)
        up = col % 2 == 0
        v = B + np.where(up, ra, C - ra)
        row, rv = _floordiv_rem(v, P)
        val = _to_unit(_hash_vals(base, 3, col, row))
        s = max(sa, sb)
        out[0] = val * np.float32(s)
        out[1] = np.where(up, np.float32(1.0), np.float32(-1.0)) * np.float32(s)
        for rem, Pc, kk, s_, idx in ((ra, C, k2 / np.sqrt(2.0), sa, (2, 4, 6, 7)), (rv, P, k2 * np.sqrt(2.0), sb, (3, 5, 8, 9))):
            for ch, f in zip(idx, _axis_feats(rem, Pc, kk)):
                out[ch] = f * np.float32(s_)
        return
    if kind == 1:
        # Herringbone of any length-to-width ratio: one horizontal brick [0, L) x [0, W) and one vertical brick
        # [L, L+W) x [W-L, W) repeat on the lattice (W, W), (L, -L), which is rectangular in s = a + b, t = a - b
        # with periods 2W and 2L.  Work in doubled units (2a, 2b) so every test is on integers.
        S_ = A + B + int(_hash_vals(base, 1) % _U(2 * W)); T_ = A - B + int(_hash_vals(base, 2) % _U(2 * L))
        cs, s1 = _floordiv_rem(S_, 2 * W); ct, t1 = _floordiv_rem(T_, 2 * L)
        X2, Y2 = s1 + t1, s1 - t1                       # twice the position inside the cell's own frame
        along_a = np.zeros(shape, bool); found = np.zeros(shape, bool)
        along = np.zeros(shape, np.int64); across = np.zeros(shape, np.int64)
        bm = np.zeros(shape, np.int64); bk = np.zeros(shape, np.int64)
        for m in range(-(L // W) - 1, 1):              # the only translates that reach a cell
            for k in (0, 1):
                ox, oy = X2 - (2 * W * m + 2 * L * k), Y2 - (2 * W * m - 2 * L * k)
                h_ = (ox >= 0) & (ox < 2 * L) & (oy >= 0) & (oy < 2 * W)
                v_ = (ox >= 2 * L) & (ox < 2 * L + 2 * W) & (oy >= 2 * W - 2 * L) & (oy < 2 * W)
                for hit, is_a, al, ac in ((h_, True, ox, oy), (v_, False, oy - (2 * W - 2 * L), ox - 2 * L)):
                    along_a[hit] = is_a; found |= hit
                    along[hit] = al[hit]; across[hit] = ac[hit]; bm[hit] = m; bk[hit] = k
        assert found.all(), "herringbone cells must cover the plane"
        val = _to_unit(_hash_vals(base, 3, cs + bm, ct + bk, along_a))
        L, W, k2 = 2 * L, 2 * W, 2 * k2                 # remainders above are in doubled units
    else:
        # Basketweave: squares of n bricks, horizontal in the squares of one colour of a chequerboard
        S = L
        A = A + int(_hash_vals(base, 1) % _U(2 * S)); B = B + int(_hash_vals(base, 2) % _U(2 * S))
        p, ra = _floordiv_rem(A, S); q, rb = _floordiv_rem(B, S)
        along_a = (p + q) % 2 == 0
        cross = np.where(along_a, rb, ra)
        kk, across = _floordiv_rem(cross, W)
        along = np.where(along_a, ra, rb)
        val = _to_unit(_hash_vals(base, 3, p, q, kk))
    rem_a, P_a = np.where(along_a, along, across), np.where(along_a, L, W)
    rem_b, P_b = np.where(along_a, across, along), np.where(along_a, W, L)
    s = max(sa, sb)
    out[0] = val * np.float32(s)
    out[1] = np.where(along_a, np.float32(1.0), np.float32(-1.0)) * np.float32(s)
    for rem, P, s_, idx in ((rem_a, P_a, sa, (2, 4, 6, 7)), (rem_b, P_b, sb, (3, 5, 8, 9))):
        for ch, f in zip(idx, _axis_feats(rem, P, k2)):
            out[ch] = f * np.float32(s_)


def param_lattice_field(seed, x0, y0, w, h, params, stride=4, device=None):
    """The N_PL parametric-lattice channels for the stage-0 cells [x0, x0+w) x [y0, y0+h): (N_PL, h, w)."""
    kind, rot, mirror = layout_of(params)
    k2 = np.sqrt(2.0) if rot else 1.0                     # 45 degrees: a frame unit is 1/(64 sqrt 2) px
    cp = (params[0] * k2, params[1] * k2) + tuple(params[2:6])
    Px, Py, num, den, vert, sx, sy = canon_params(cp)
    out = np.zeros((N_PL, h * stride, w * stride), np.float32)
    X = np.arange(x0 * stride, (x0 + w) * stride, dtype=np.int64)
    Y = np.arange(y0 * stride, (y0 + h) * stride, dtype=np.int64)
    if rot:
        FA, FB = X[None, :] + Y[:, None], Y[:, None] - X[None, :]     # the integer diagonals
    else:
        FA, FB = X[None, :], Y[:, None]
    from .tiling import is_tiling, tiling_fill
    if is_tiling(params):
        tiling_fill(out, seed, X, Y, params, _hash_vals, _to_unit, _base)
    elif kind and Px and Py:
        _pattern(out, seed, FA, FB, Px, Py, kind, mirror, sx, sy, k2, (h * stride, w * stride))
    elif kind == 0 and (Px or Py):
        if vert == 0:
            Pu, Pv, U, V = Px, Py, FA, FB                       # u along the rows, v across them
        else:
            Pu, Pv, U, V = Py, Px, FB, FA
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
            return None if rem is None else _axis_feats(rem, P, k2)
        fu, fv = axis_feats(remu, Pu), axis_feats(remv, Pv)
        fx, fy = (fu, fv) if vert == 0 else (fv, fu)
        sa = max(sx, sy)
        corner = float(params[7]) if len(params) > 7 else 0.0
        if corner > 0 and Pu and Pv and not num:
            # small squares turned 45 degrees at the grid's corners: |du| + |dv| < q from the nearest corner
            du, dv = np.minimum(remu, Pu - remu), np.minimum(remv, Pv - remv)          # integer units
            Q = int(round(corner * PL_UNIT * k2))
            sdist = du + dv                                                            # exact int64
            inside = sdist < Q
            cr, cc = r + (2 * remv >= Pv), c + (2 * remu >= Pu)                         # the nearest corner
            cval = _to_unit(_hash_vals(base, 5, cr, cc))
            val = np.where(inside, cval, val)
            edge = np.abs(sdist - Q).astype(np.float64) / (PL_UNIT * k2 * np.sqrt(2.0))  # px to the small square's edge
            erel = (edge * PL_UNIT * k2 / (np.array([Pu, Pv], np.float64)[:, None, None] / 2))
            for feats, j in ((fu, 0), (fv, 1)):
                rel = np.minimum(np.where(inside, 1.0, feats[0]), erel[j]).astype(np.float32)
                px_ = np.minimum(np.where(inside, 1.0, feats[1]), np.minimum(edge, 12.0) / 12.0).astype(np.float32)
                feats[0], feats[1] = rel, px_
            rowval = np.where(inside, np.float32(1.0), np.float32(-1.0))
            mirror = 0
        out[0] = val * np.float32(sa)
        if mirror and Pu and Pv:                 # chequerboard: +1 on one colour of tiles, -1 on the other
            out[1] = np.where((r + c) % 2 == 0, np.float32(1.0), np.float32(-1.0)) * np.float32(sa)
        elif rowval is not None:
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


def cells_gain(flow):
    """Per-texture gain of the stone-cell channels: element 6 of the texture's flow params (train_universal.py
    --cells-only gives 1 to the textures that get stone cells and 0 to the rest); 1 without it."""
    return float(flow[6]) if flow is not None and len(flow) > 6 else 1.0


JOINT_CAP = 12.0                                    # px: joint_distance saturates here, as the px border channels do


def _joint_params(params):
    """The lattice params with every axis that has a lattice at full strength (scale 1): same geometry, unscaled
    border distances.  None if there is no lattice."""
    if params is None or len(params) < 6 or not (float(params[4]) > 0 or float(params[5]) > 0):
        return None
    p = list(params)
    p[4] = 1.0 if float(p[4]) > 0 else 0.0
    p[5] = 1.0 if float(p[5]) > 0 else 0.0
    return tuple(p)


_JOINT_AXES = {}


def _joint_axes(seed, p):
    """Which of the two px border channels (4, 5) the lattice `p` draws: decided on a fixed window, so it depends
    on the params alone and every region agrees."""
    key = (int(seed), p)
    if key not in _JOINT_AXES:
        f = np.asarray(param_lattice_field(seed, 0, 0, 128, 128, p, stride=1))
        _JOINT_AXES[key] = (bool(f[4].max() > 0), bool(f[5].max() > 0))
    return _JOINT_AXES[key]


def joint_distance(seed, x0, y0, w, h, params):
    """Distance in px from each pixel of [x0, x0+w) x [y0, y0+h) to the nearest joint of the parametric lattice
    (the borders between its pieces), capped at JOINT_CAP: float32 (h, w).  JOINT_CAP everywhere for a texture
    without a lattice.  Each axis counts at full strength, weak axes (scale under 1) included.  A function of the
    absolute pixel position and the params only (int64 arithmetic in `param_lattice_field`), so regions made
    independently agree exactly at any distance.  Used by the generator's joint mask (`GenConfig.joint_mask`)."""
    d = np.full((h, w), JOINT_CAP, np.float32)
    p = _joint_params(params)
    if p is None:
        return d
    ax = _joint_axes(seed, p)
    if not any(ax):
        return d
    f = np.asarray(param_lattice_field(seed, x0, y0, w, h, p, stride=1))
    for c, on in zip((4, 5), ax):
        if on:
            v = f[c] * np.float32(JOINT_CAP)
            if c == 4 and layout_of(p)[0] == 3:            # a chevron's seams are measured along the planks, at 45 degrees
                v = np.where(f[c] >= 1, np.float32(JOINT_CAP), v / np.float32(2 ** 0.5))
            d = np.minimum(d, v)
    return d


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
        parts.append(param_lattice_field(seed, x0, y0, w, h, plattice, stride=stride))
    if cells:
        cf = cell_field(seed, x0, y0, w, h, cells, stride=stride, full=True)
        parts.append(cf * cells_gain(flow) if cells_gain(flow) != 1.0 else cf)
    if flow_ch:
        from .flow import flow_field
        parts.append(flow_field(seed, x0, y0, w, h, flow, step=stride))
    z = torch.cat(parts if device is None else [p.to(device) for p in parts], 0)
    if lattice:
        lat = lattice_field(seed, x0, y0, w, h, stride=stride, device=device)
        return torch.cat([z.to(lat.device), lat], 0)
    return z if device is None else z.to(device)
