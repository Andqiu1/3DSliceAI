"""Any periodic tiling, as two repeat vectors and a map of the pieces inside one repeat.

Every periodic tiling (bricks in any bond, herringbone, basketweave, hexagons, octagons and squares, ...) repeats
along two vectors a and b.  One repeat (the parallelogram a, b) is described by an M x M map in its own
coordinates (u, v) in [0, 1): which piece each bin belongs to, and how far the bin is from the nearest joint.  A
piece may cross the parallelogram's edge; each bin then also says in which neighbouring repeat that piece has its
home, so a piece gets one value however many repeats it crosses.

`tiling_fill` draws it into the parametric-lattice channels (`noise.param_lattice_field` calls it for layout 16):

  0      the piece's random value (one per piece, hashed from its home repeat and its number)
  1      the piece's type value (one per piece of the map, the same in every repeat: tiles that alternate, small
         squares between octagons, the two orientations of a basketweave)
  2, 3   distance to the nearest joint relative to the piece's largest such distance
  4, 5   distance to the nearest joint in px, capped at 12, over 12
  6..9   sin and cos of 2 pi u and of 2 pi v

Exactness at any distance: the repeat vectors are integers in 1/64 px; a position is split as X = q |D| + r with
D = det(a, b), so the repeat index is exact int64 arithmetic and only the position inside the repeat is a float.

`detect_tiling(rgb)` measures a tiling from a photo: the repeat vectors from the edge map's autocorrelation, refined
so that the photo folded into one repeat is as sharp as possible; then the folded edge map is split into pieces.
"""
import base64

import numpy as np

TILING = 16             # layout bit (params[6]) for a general tiling
M_DEFAULT = 64
PL_UNIT = 64            # as noise.PL_UNIT: 1/64 px
N_OFF = 2               # home offsets of a piece: -N_OFF .. N_OFF repeats along each vector
_NO = 2 * N_OFF + 1


# ---- encoding -----------------------------------------------------------------------------------------------

def is_tiling(params):
    return len(params) > 7 and (int(round(float(params[6]))) & TILING) != 0


def encode(a, b, ids, off_u, off_v, dist, rel, sx=1.0):
    """Params for `param_lattice_field`: (|a|, |b|, 0, 0, sx, sx, 16, ax, ay, bx, by, M, map).  a, b in px; ids,
    off_u, off_v (home offsets), dist (px to the nearest joint over sqrt|det| px) and rel (dist over the piece's
    largest) are (M, M) arrays indexed [v, u]."""
    M = ids.shape[0]
    code = (ids.astype(np.int64) * _NO + (off_u + N_OFF)) * _NO + (off_v + N_OFF)
    assert code.max() < 65536
    d8 = np.clip(np.round(np.asarray(dist) / 0.5 * 255), 0, 255).astype(np.uint8)
    r8 = np.clip(np.round(np.asarray(rel) * 255), 0, 255).astype(np.uint8)
    blob = code.astype("<u2").tobytes() + d8.tobytes() + r8.tobytes()
    s = base64.b64encode(blob).decode("ascii")
    return (float(np.hypot(*a)), float(np.hypot(*b)), 0.0, 0, float(sx), float(sx), TILING,
            float(a[0]), float(a[1]), float(b[0]), float(b[1]), int(M), s)


def from_rects(a, b, rects, M=M_DEFAULT):
    """Params of a tiling drawn by hand: `rects` are the pieces of one repeat as (u0, u1, v0, v1), fractions of the
    repeat along a and b, together covering it once."""
    t = (np.arange(M) + 0.5) / M
    ids = -np.ones((M, M), np.int64)
    for i, (u0, u1, v0, v1) in enumerate(rects):
        ids[np.ix_((t >= v0) & (t < v1), (t >= u0) & (t < u1))] = i
    assert (ids >= 0).all(), "the rectangles must cover the repeat"
    a, b = np.asarray(a, float), np.asarray(b, float)
    zero = np.zeros((M, M), np.int64)
    return encode(a, b, ids, zero, zero, *_dist_rel(ids, zero, zero, a, b))


# a big square with four rectangles turning around it and a small square between each two (patterned_brick_floor_03),
# in quarters of the repeat: the big square is 2 x 2, the rectangles 2 x 1, the small squares 1 x 1
PINWHEEL = [(1, 3, 1, 3), (2, 4, 0, 1), (3, 4, 2, 4), (0, 2, 3, 4), (0, 1, 0, 2),
            (1, 2, 0, 1), (3, 4, 1, 2), (2, 3, 3, 4), (0, 1, 2, 3)]
PINWHEEL = [tuple(c / 4 for c in r) for r in PINWHEEL]


def pinwheel(unit, mirror=False):
    """The pinwheel square tiling with small squares `unit` px wide (the repeat is 4 units)."""
    rects = [(1 - u1, 1 - u0, v0, v1) for u0, u1, v0, v1 in PINWHEEL] if mirror else PINWHEEL
    return from_rects((4 * unit, 0.0), (0.0, 4 * unit), rects)


def decode(params):
    """(a, b in px, ids, off_u, off_v, dist, rel)."""
    ax, ay, bx, by, M, s = params[7:13]
    M = int(M)
    blob = base64.b64decode(s)
    code = np.frombuffer(blob[:2 * M * M], "<u2").reshape(M, M).astype(np.int64)
    d8 = np.frombuffer(blob[2 * M * M:3 * M * M], np.uint8).reshape(M, M)
    r8 = np.frombuffer(blob[3 * M * M:4 * M * M], np.uint8).reshape(M, M)
    ov = code % _NO - N_OFF
    ou = (code // _NO) % _NO - N_OFF
    ids = code // (_NO * _NO)
    return (ax, ay), (bx, by), ids, ou, ov, d8.astype(np.float32) / 255 * 0.5, r8.astype(np.float32) / 255


def transform(params, k=0, scale=1.0, flip=False):
    """The tiling of a photo turned by k quarter turns (torch.rot90 over (H, W)), then mirrored left to right, and
    resized: only the repeat vectors change; the map stays in the repeat's own coordinates."""
    ax, ay, bx, by = (float(v) for v in params[7:11])
    for _ in range(k % 4):
        ax, ay, bx, by = ay, -ax, by, -bx          # rot90: (x, y) -> (y, W - 1 - x)
    if flip:
        ax, bx = -ax, -bx
    ax, ay, bx, by = ax * scale, ay * scale, bx * scale, by * scale
    p = list(params)
    p[0], p[1] = float(np.hypot(ax, ay)), float(np.hypot(bx, by))
    p[7:11] = [ax, ay, bx, by]
    return tuple(p)


# ---- drawing ------------------------------------------------------------------------------------------------

def tiling_fill(out, seed, X, Y, params, hash_vals, to_unit, base_of):
    """Write the N_PL channels of the tiling `params` for pixels X (W,) x Y (H,) (int64 px) into `out`."""
    a, b, ids, ou, ov, dist, rel = decode(params)
    M = ids.shape[0]
    ax, ay, bx, by = (int(round(v * PL_UNIT)) for v in (*a, *b))
    D = ax * by - ay * bx
    assert D != 0, "the repeat vectors are parallel"
    s, Dp = (1 if D > 0 else -1), abs(D)
    base = base_of(seed, 960)
    off_x = int(hash_vals(base, 1) % np.uint64(Dp))
    off_y = int(hash_vals(base, 2) % np.uint64(Dp))
    XX = PL_UNIT * X.astype(np.int64)[None, :] + off_x
    YY = PL_UNIT * Y.astype(np.int64)[:, None] + off_y
    qx, rx = np.divmod(XX, Dp)
    qy, ry = np.divmod(YY, Dp)
    nu = s * (by * rx - bx * ry)                         # (u, v) * Dp of the remainders, exact
    nv = s * (-ay * rx + ax * ry)
    cu = s * (qx * by - qy * bx) + np.floor_divide(nu, Dp)
    cv = s * (-qx * ay + qy * ax) + np.floor_divide(nv, Dp)
    fu, fv = np.mod(nu, Dp), np.mod(nv, Dp)              # position inside the repeat, in 1/Dp
    iu, iv = (fu * M) // Dp, (fv * M) // Dp
    pid = ids[iv, iu]
    hu, hv = cu - ou[iv, iu], cv - ov[iv, iu]
    val = to_unit(hash_vals(base, 7, hu, hv, pid))
    typ = to_unit(hash_vals(base, 8, pid))
    # distance to the joints: bilinear over the map (torus), in px
    tu = (fu.astype(np.float64) * M / Dp) - 0.5
    tv = (fv.astype(np.float64) * M / Dp) - 0.5
    u0, v0 = np.floor(tu).astype(np.int64), np.floor(tv).astype(np.int64)
    wu, wv = (tu - u0).astype(np.float32), (tv - v0).astype(np.float32)
    u0, v0 = u0 % M, v0 % M
    u1, v1 = (u0 + 1) % M, (v0 + 1) % M

    def bil(m):
        return ((m[v0, u0] * (1 - wu) + m[v0, u1] * wu) * (1 - wv) + (m[v1, u0] * (1 - wu) + m[v1, u1] * wu) * wv)
    cell = np.float32(np.sqrt(Dp) / PL_UNIT)             # sqrt|det| in px
    dpx = bil(dist) * cell
    drel = np.clip(bil(rel), 0, 1)
    sa = np.float32(max(float(params[4]), float(params[5])))
    out[0] = val * sa
    out[1] = typ * sa
    out[2] = out[3] = drel * sa
    out[4] = out[5] = (np.minimum(dpx, 12.0) / 12.0).astype(np.float32) * sa
    au = fu.astype(np.float64) / Dp * 2 * np.pi
    av = fv.astype(np.float64) / Dp * 2 * np.pi
    out[6], out[7] = np.sin(au).astype(np.float32) * sa, np.cos(au).astype(np.float32) * sa
    out[8], out[9] = np.sin(av).astype(np.float32) * sa, np.cos(av).astype(np.float32) * sa


# ---- the map of one repeat from a joint mask ----------------------------------------------------------------

def _bin_xy(a, b, M):
    """px position of each bin centre of the map, (M, M, 2) indexed [v, u]."""
    t = (np.arange(M) + 0.5) / M
    U, V = np.meshgrid(t, t)
    return np.stack([U * a[0] + V * b[0], U * a[1] + V * b[1]], -1)


def _torus_dist(P, src, a, b, shifts=None):
    """px distance from every bin position P (M, M, 2) to the nearest of the positions src (n, 2), over the 3 x 3
    neighbouring repeats."""
    shifts = shifts or [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    cand = np.concatenate([src + i * np.asarray(a) + j * np.asarray(b) for i, j in shifts])
    flat = P.reshape(-1, 2)
    out = np.empty(len(flat))
    for s0 in range(0, len(flat), 512):
        d2 = ((flat[s0:s0 + 512, None, :] - cand[None]) ** 2).sum(-1)
        out[s0:s0 + 512] = np.sqrt(d2.min(1))
    return out.reshape(P.shape[:2])


def _dist_rel(lab, offu, offv, a, b):
    """(dist, rel) of a repeat's map: px to the nearest joint over sqrt|det(a, b)|, and that over the piece's largest."""
    M = lab.shape[0]
    P = _bin_xy(a, b, M)
    shifts = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    # borders: bins with a 4-neighbour of another piece (or of the same piece from another home)
    border = np.zeros((M, M), bool)
    for du, dv in ((1, 0), (0, 1)):
        nb_lab = np.roll(lab, (-dv, -du), (0, 1))
        nb_u = np.roll(offu, (-dv, -du), (0, 1)) - (du == 1) * (np.arange(M)[None, :] == M - 1)
        nb_v = np.roll(offv, (-dv, -du), (0, 1)) - (dv == 1) * (np.arange(M)[:, None] == M - 1)
        diff = (nb_lab != lab) | (nb_u != offu) | (nb_v != offv)
        border |= diff
        border |= np.roll(diff, (dv, du), (0, 1))
    # distance from every bin to the nearest border bin (3 x 3 repeats), px
    bp = P[border]
    bcand = np.concatenate([bp + i * np.asarray(a) + j * np.asarray(b) for i, j in shifts])
    flat = P.reshape(-1, 2)
    dist = np.empty(len(flat))
    for s0 in range(0, len(flat), 512):
        d2 = ((flat[s0:s0 + 512, None, :] - bcand[None]) ** 2).sum(-1)
        dist[s0:s0 + 512] = np.sqrt(d2.min(1))
    # the border bins' centres sit half a bin from the joint: take that off
    step = 0.5 * min(np.hypot(*a), np.hypot(*b)) / M
    dist = np.maximum(dist.reshape(M, M) - step, 0)
    rel = np.zeros((M, M))
    for i in range(lab.max() + 1):
        m = lab == i
        if m.any():
            rel[m] = dist[m] / max(dist[m].max(), 1e-6)
    cell = np.sqrt(abs(a[0] * b[1] - a[1] * b[0]))
    return dist / cell, rel


def pieces_from_joints(joint, a, b, min_bins=4, min_thick=3.0):
    """Split a repeat's map into pieces: (ids, off_u, off_v, dist, rel) from a boolean (M, M) joint mask.

    Pieces are the connected non-joint regions on the torus (a piece leaving the repeat on one side comes back on
    the other); joint bins then go to the nearest piece.  Each piece is unwrapped from its first bin, which gives
    every bin the offset of the repeat the piece has its home in.  Distances are in px over sqrt|det(a, b)|."""
    M = joint.shape[0]
    lab = -np.ones((M, M), np.int64)
    offu = np.zeros((M, M), np.int64)
    offv = np.zeros((M, M), np.int64)
    n = 0
    sizes = []
    through = []                   # pieces that join their own copy in another repeat (a continuous background)
    for v0 in range(M):
        for u0 in range(M):
            if joint[v0, u0] or lab[v0, u0] >= 0:
                continue
            stack = [(u0, v0, 0, 0)]
            lab[v0, u0] = n
            cnt = 0
            thru = False
            while stack:
                u, v, ou_, ov_ = stack.pop()
                cnt += 1
                for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    uu, vv = u + du, v + dv
                    wu_, wv_ = ou_ + (uu >= M) - (uu < 0), ov_ + (vv >= M) - (vv < 0)
                    uu, vv = uu % M, vv % M
                    if joint[vv, uu]:
                        continue
                    if lab[vv, uu] >= 0:
                        if lab[vv, uu] == n and (offu[vv, uu] != wu_ or offv[vv, uu] != wv_):
                            thru = True
                        continue
                    lab[vv, uu] = n
                    offu[vv, uu], offv[vv, uu] = wu_, wv_
                    stack.append((uu, vv, wu_, wv_))
            sizes.append(cnt)
            through.append(thru)
            n += 1
    if n == 0:
        return None
    # drop specks and slivers (the quiet middle of a wide joint, between its two edges): their bins become joints
    P = _bin_xy(a, b, M)
    if joint.any():
        dj = _torus_dist(P, P[joint], a, b)
        thick = [float(dj[lab == i].max()) if c else 0.0 for i, c in enumerate(sizes)]
    else:
        thick = [np.inf] * n
    for i, c in enumerate(sizes):
        if c < min_bins or thick[i] < min_thick:
            joint = joint | (lab == i)
    keep = [i for i, c in enumerate(sizes) if c >= min_bins and thick[i] >= min_thick]
    if not keep:
        return None
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(len(keep))
    lab = np.where(joint, -1, remap[np.maximum(lab, 0)])
    thru_new = np.array([through[i] for i in keep], bool)
    zero = (lab >= 0) & thru_new[np.maximum(lab, 0)]
    offu[zero] = 0
    offv[zero] = 0
    # joint bins: nearest labelled bin in px (over the 3 x 3 neighbouring repeats), with that bin's offset adjusted
    known = lab >= 0
    pk = P[known]
    lk, uk, vk = lab[known], offu[known], offv[known]
    shifts = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    cand = np.concatenate([pk + i * np.asarray(a) + j * np.asarray(b) for i, j in shifts])
    cl = np.tile(lk, 9)
    cu_ = np.concatenate([uk - i for i, j in shifts])
    cv_ = np.concatenate([vk - j for i, j in shifts])
    jv, ju = np.nonzero(~known)
    for s0 in range(0, len(jv), 512):
        q = P[jv[s0:s0 + 512], ju[s0:s0 + 512]]
        d2 = ((q[:, None, :] - cand[None]) ** 2).sum(-1)
        k = d2.argmin(1)
        lab[jv[s0:s0 + 512], ju[s0:s0 + 512]] = cl[k]
        offu[jv[s0:s0 + 512], ju[s0:s0 + 512]] = cu_[k]
        offv[jv[s0:s0 + 512], ju[s0:s0 + 512]] = cv_[k]
    zero = thru_new[lab]
    offu[zero] = 0
    offv[zero] = 0
    if np.abs(offu).max() > N_OFF or np.abs(offv).max() > N_OFF:
        return None
    return lab, offu, offv, *_dist_rel(lab, offu, offv, a, b)


# ---- measuring a tiling from a photo ------------------------------------------------------------------------

def _edges(rgb, n=768):
    from .pitch import luminance
    x = np.asarray(rgb, np.float64)
    s = min(x.shape[0], x.shape[1], n)
    lum = luminance(x[:s, :s])
    for _ in range(1):
        lum = (np.roll(lum, 1, 0) + lum + np.roll(lum, -1, 0) + np.roll(lum, 1, 1) + np.roll(lum, -1, 1)) / 5
    gy, gx = np.gradient(lum)
    e = np.hypot(gx, gy)
    return (e - e.mean()) / (e.std() + 1e-9)


STRIPS = 0.88           # strips explaining this share of what the 2-D repeat explains: no tiling, just rows
ALT_GAIN = 0.15         # share of the colours' variance a doubled repeat must explain beyond the single one


def _luminance_map(rgb, n=768):
    from .pitch import luminance
    x = np.asarray(rgb, np.float64)
    s = min(x.shape[0], x.shape[1], n)
    lum = luminance(x[:s, :s])
    return (lum - lum.mean()) / (lum.std() + 1e-9)


def autocorr(e):
    """Autocorrelation of a standardised map, linear (zero padded) and divided by the overlap, 1 at lag 0;
    indexed [dy, dx] with lags wrapped (negative lags at the end)."""
    H, W = e.shape
    f = np.fft.rfft2(e, s=(2 * H, 2 * W))
    ac = np.fft.irfft2(f * np.conj(f), s=(2 * H, 2 * W))
    one = np.fft.rfft2(np.ones_like(e), s=(2 * H, 2 * W))
    cnt = np.fft.irfft2(one * np.conj(one), s=(2 * H, 2 * W))
    ac = ac / np.maximum(cnt, 1.0)
    return ac / ac[0, 0]


def _peaks(ac, H, W, rmin=10, rmax=None, n=40):
    """Local maxima of the autocorrelation at lags rmin..rmax px (upper half plane), strongest first:
    [(value, dx, dy)] with sub-pixel positions."""
    rmax = rmax or 0.45 * min(H, W)
    L = int(rmax) + 2
    win = np.concatenate([ac[-L:], ac[:L + 1]], 0)
    win = np.concatenate([win[:, -L:], win[:, :L + 1]], 1)        # lags -L..L
    c = win[1:-1, 1:-1]
    is_max = np.ones_like(c, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= c >= win[1 + dy:win.shape[0] - 1 + dy, 1 + dx:win.shape[1] - 1 + dx]
    ys, xs = np.nonzero(is_max)
    out = []
    for y, x in zip(ys, xs):
        dy, dx = y - (L - 1), x - (L - 1)
        r = np.hypot(dx, dy)
        if r < rmin or r > rmax or dy < 0 or (dy == 0 and dx < 0):
            continue
        yy, xx = y + 1, x + 1
        # parabolic sub-pixel refinement
        def sub(m1, m0, p1):
            den = m1 - 2 * m0 + p1
            return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))
        ox = sub(win[yy, xx - 1], win[yy, xx], win[yy, xx + 1])
        oy = sub(win[yy - 1, xx], win[yy, xx], win[yy + 1, xx])
        out.append((float(win[yy, xx]), dx + ox, dy + oy))
    out.sort(key=lambda t: -t[0])
    return out[:n]


def _reduce(a, b):
    """Lagrange-Gauss reduction: the shortest basis of the lattice a, b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for _ in range(50):
        if a @ a > b @ b:
            a, b = b, a
        m = np.round((a @ b) / (a @ a))
        if m == 0:
            break
        b = b - m * a
    if a @ a > b @ b:
        a, b = b, a
    return a, b


def _ac_at(ac, v):
    """Autocorrelation at a (sub-pixel) lag v, bilinear."""
    H2, W2 = ac.shape
    x, y = v
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    g = lambda yy, xx: ac[yy % H2, xx % W2]
    return ((g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx) * (1 - fy) + (g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx) * fy)


def lattice_score(ac, a, b, H, W):
    """Mean autocorrelation over the lattice points within reach (up to |i|, |j| <= 3)."""
    vals = []
    lim = 0.6 * min(H, W)
    for i in range(-3, 4):
        for j in range(0, 4):
            if j == 0 and i <= 0:
                continue
            v = i * np.asarray(a) + j * np.asarray(b)
            if np.hypot(*v) <= lim:
                vals.append(_ac_at(ac, v))
    return float(np.mean(vals)) if vals else -1.0


def find_lattice(e, min_area=24 ** 2, rel=0.8):
    """The repeat vectors of a standardised edge map: (a, b, score) or None.  Candidates are pairs of strong
    autocorrelation peaks; the one kept is the smallest repeat scoring at least `rel` of the best (a lattice and its
    sub-lattices score alike, as for pitch.REL)."""
    H, W = e.shape
    ac = autocorr(e)
    pk = _peaks(ac, H, W)
    if len(pk) < 2:
        return None
    cands = []
    for i in range(len(pk)):
        for j in range(i + 1, len(pk)):
            a, b = np.array(pk[i][1:]), np.array(pk[j][1:])
            area = abs(a[0] * b[1] - a[1] * b[0])
            if area < min_area:
                continue
            a, b = _reduce(a, b)
            if max(np.hypot(*a), np.hypot(*b)) > 0.4 * min(H, W) or min(np.hypot(*a), np.hypot(*b)) < MIN_VEC:
                continue
            cands.append((lattice_score(ac, a, b, H, W), area, a, b))
    if not cands:
        return None
    best = max(c[0] for c in cands)
    if best <= 0:
        return None
    ok = [c for c in cands if c[0] >= rel * best]
    s, area, a, b = min(ok, key=lambda c: c[1])
    return a, b, s


def fold(e, a, b, M):
    """Mean of the map `e` over the repeat a, b, binned M x M in the repeat's coordinates, and the share of the
    map's variance that the repeat explains."""
    H, W = e.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    D = a[0] * b[1] - a[1] * b[0]
    u = (b[1] * x - b[0] * y) / D
    v = (-a[1] * x + a[0] * y) / D
    iu = (np.mod(u, 1.0) * M).astype(np.int64) % M
    iv = (np.mod(v, 1.0) * M).astype(np.int64) % M
    k = (iv * M + iu).ravel()
    cnt = np.bincount(k, minlength=M * M)
    s = np.bincount(k, weights=e.ravel(), minlength=M * M)
    m = s / np.maximum(cnt, 1)
    fit = m[k]
    r2 = 1 - ((e.ravel() - fit) ** 2).mean() / (e.var() + 1e-12)
    return m.reshape(M, M), float(r2)


def fold_strips(e, a, b, M=48):
    """Share of the map's variance explained by strips: the map folded across the lines along a, b, a + b or a - b
    only, the best of them.  A tiling whose second repeat adds little to this is just strips (planks running the
    whole length, corrugation)."""
    H, W = e.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    D = abs(a[0] * b[1] - a[1] * b[0])
    best = 0.0
    a, b = np.asarray(a, float), np.asarray(b, float)
    for v in (a, b, a + b, a - b):              # the courses of a running bond lie along a + b or a - b
        nrm = np.array([-v[1], v[0]]) / np.hypot(*v)
        w = D / np.hypot(*v)                                # spacing of the lines along v
        t = np.mod((x * nrm[0] + y * nrm[1]) / w, 1.0)
        k = (t * M).astype(np.int64).ravel() % M
        cnt = np.bincount(k, minlength=M)
        m = np.bincount(k, weights=e.ravel(), minlength=M) / np.maximum(cnt, 1)
        r2 = 1 - ((e.ravel() - m[k]) ** 2).mean() / (e.var() + 1e-12)
        best = max(best, float(r2))
    return best


def refine(e, a, b, M=48, steps=(1.0, 0.5, 0.25, 0.12)):
    """Adjust the repeat vectors so that the folded map explains the most (coordinate search)."""
    a, b = np.array(a, float), np.array(b, float)
    best = fold(e, a, b, M)[1]
    for st in steps:
        improved = True
        while improved:
            improved = False
            for which in range(4):
                for sg in (-1, 1):
                    a2, b2 = a.copy(), b.copy()
                    (a2 if which < 2 else b2)[which % 2] += sg * st
                    r = fold(e, a2, b2, M)[1]
                    if r > best + 1e-5:
                        a, b, best, improved = a2, b2, r, True
    return a, b, best


MIN_VEC = 14.0          # px: shorter repeats are grain, weave or speckle, not pieces
MIN_ASPECT = 0.2        # nor a repeat 5 times longer one way than the other: rows of planks plus a grain period
TILE_R2 = 0.15          # share of the edge map's variance one repeat must explain to count as a tiling


def detect_tiling(rgb, M=M_DEFAULT, joint_share=None):
    """A general tiling measured from a photo: (params or None, info)."""
    e = _edges(rgb)
    found = find_lattice(e)
    info = {}
    if found is None:
        info["reason"] = "no two repeat vectors"
        return None, info
    a, b, s = found
    a, b, r2 = refine(e, a, b)
    # also start from the bricks `pitch.lattice_params` measures (size and stagger): the autocorrelation's peaks can
    # lead the search to a lattice of the same area with the wrong stagger (slanted bricks)
    from .pitch import lattice_params
    px, py, bond, vert, sx, sy = lattice_params(np.asarray(rgb, np.float64))
    if px and py and sx and sy:
        pa, pb = ((np.array([px, 0.0]), np.array([bond * px, py])) if not vert
                  else (np.array([px, bond * py]), np.array([0.0, py])))
        a2, b2, r2b = refine(e, pa, pb)
        if r2b > r2:
            a, b, r2 = a2, b2, r2b
            info["seed"] = "pitch"
    a, b = _reduce(a, b)
    la, lb = sorted((np.hypot(*a), np.hypot(*b)))
    if la < MIN_VEC or la < MIN_ASPECT * lb:
        info["reason"] = "a repeat too short for a piece (grain or weave; rows are left to pitch.lattice_params)"
        return None, info
    # pieces that differ only in colour (a chequerboard, alternating bricks): the colours repeat over two of the
    # edges' repeats.  Keep a doubled repeat when it explains the colours clearly better.
    strips = fold_strips(e, a, b)
    info["strips"] = round(strips / max(fold(e, a, b, 48)[1], 1e-9), 2)
    if info["strips"] >= STRIPS:
        info["reason"] = "strips: the second repeat adds little (rows are left to pitch.lattice_params)"
        return None, info
    lum = _luminance_map(rgb)
    base_l = fold(lum, a, b, 48)[1]
    best = (base_l + ALT_GAIN, None)
    for sa, sb in ((a + b, a - b), (2 * a, b), (a, 2 * b)):
        if max(np.hypot(*sa), np.hypot(*sb)) <= 0.5 * e.shape[0]:
            r = fold(lum, sa, sb, 48)[1]
            if r > best[0]:
                best = (r, (sa, sb))
    if best[1] is not None:
        a, b = _reduce(*best[1])
        info["alternating"] = True
    if a[0] * b[1] - a[1] * b[0] < 0:
        b = -b
    m, r2 = fold(e, a, b, M)
    m = sum(np.roll(m, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9      # smooth on the torus
    info.update(a=[round(float(v), 2) for v in a], b=[round(float(v), 2) for v in b], r2=round(r2, 3),
                ac=round(s, 3))
    if r2 < TILE_R2:
        info["reason"] = f"one repeat explains too little ({r2:.2f})"
        return None, info
    # joints: the sharpest-edged part of the folded map (Otsu threshold on the bins)
    vals = np.sort(m.ravel())
    if joint_share is None:
        best, thr = -1, vals[len(vals) // 2]
        for t in np.quantile(vals, np.linspace(0.3, 0.92, 40)):
            lo, hi = vals[vals < t], vals[vals >= t]
            if len(lo) and len(hi):
                w = len(lo) * len(hi) * (lo.mean() - hi.mean()) ** 2
                if w > best:
                    best, thr = w, t
    else:
        thr = np.quantile(vals, 1 - joint_share)
    joint = m >= thr
    joint = joint | np.roll(joint, 1, 0) | np.roll(joint, -1, 0) | np.roll(joint, 1, 1) | np.roll(joint, -1, 1)
    res = pieces_from_joints(joint, a, b)
    if res is None:
        info["reason"] = "no pieces in the repeat"
        return None, info
    ids, ou, ov, dist, rel = res
    info["pieces"] = int(ids.max() + 1)
    info["reason"] = "tiling"
    return encode(a, b, ids, ou, ov, dist, rel), info
