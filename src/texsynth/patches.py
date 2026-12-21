"""Exemplar patches on a hashed grid: the "exemplar as memory" of docs/next-steps.md (section 11.9), without the
clean-up network.

The plane is cut into rows of height `size`. Each row is cut into cells of width `size`, shifted by a hashed amount
so that seams do not line up from row to row. Cell (i, j) copies the exemplar (colour and height together, so the
maps stay aligned) from a source position hashed from (i, j) and the seed. Neighbouring cells overlap by `margin`
on each side and cross-fade with smooth weights that sum to one.

For a texture with a lattice (`find_lattice`: bricks, pavers, tiles, planks, weaves, diagonal and basketweave
layouts included), the offset between a cell and its source is a whole lattice vector, so joints line up across
cells and every brick is a real brick. With one lattice vector (rows of planks, or lines) only the offset along it
is whole. Without one, sources are free, and the cells copy real stones, needles and leaves.

Each pixel depends only on its own position and on the hashed choices of at most four cells. So regions made
independently agree exactly at any distance, and the cost does not depend on the position.
"""
import numpy as np

from .noise import _U, _base, _hash_vals
from .pitch import luminance

PATCH_LEVEL = 1500
LATTICE_MIN_PEAK = 0.15     # normalised autocorrelation a lattice vector needs
LATTICE_REL_PEAK = 0.75     # ... and this fraction of the best lattice candidate's
LATTICE_VALLEY = 0.1        # halfway to it the autocorrelation must be this much lower (not a ridge)
LATTICE_DECAY = 0.25        # how much weaker the correlation at twice a lattice vector may be
LATTICE_SNAP_DEG = 6.0      # a lone lattice vector this close to an axis is put on it
LATTICE_BLUR = 2.0          # px: blur before the edges, so joints count and the grain inside a brick does not
LATTICE_MIN_REPEATS = 3.5   # it must fit this many times across the exemplar
LATTICE_MIN_LEN = 8.0
LATTICE_MIN_SIN = 0.35      # the second vector's angle to the first


def autocorr2d(e):
    """Linear 2-D autocorrelation of `e` with its mean removed, divided by the overlap and normalised to 1 at zero
    lag: a (2H-1, 2W-1) array whose [dy + H - 1, dx + W - 1] entry is the correlation at lag (dx, dy)."""
    H, W = e.shape
    x = e - e.mean()
    f = np.fft.rfft2(x, s=(2 * H, 2 * W))
    ac = np.fft.irfft2(f * np.conj(f), s=(2 * H, 2 * W))
    o = np.fft.rfft2(np.ones_like(x), s=(2 * H, 2 * W))
    cnt = np.fft.irfft2(o * np.conj(o), s=(2 * H, 2 * W))
    ac = np.fft.fftshift(ac / np.maximum(cnt, 1.0))[1:, 1:]
    return ac / ac[H - 1, W - 1]


def _reduce(u, v):
    """Lagrange-Gauss reduction: the shortest basis of the lattice spanned by u and v."""
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    for _ in range(64):
        if u @ u > v @ v:
            u, v = v, u
        mu = np.round((u @ v) / (u @ u))
        if mu == 0:
            break
        v = v - mu * u
    return u, v


def find_lattice(rgb, min_peak=LATTICE_MIN_PEAK):
    """Lattice vectors of a regular texture, from the 2-D autocorrelation of its edge energy: a tuple of up to two
    (dx, dy) float vectors, shortest first; () for an irregular texture.

    Candidates are local maxima of the autocorrelation that fit `LATTICE_MIN_REPEATS` times across the exemplar.
    The correlation must dip (`LATTICE_VALLEY`) a third, a half and two thirds of the way to a candidate, because
    along a ridge (stripes, grain, even slightly tilted) every lag correlates and none is a period. It must also come within `LATTICE_REL_PEAK` of the best candidate, because
    a partial match (one course to the next in a running bond, where only the bed joints line up) is weaker
    than a whole period."""
    lum = luminance(np.asarray(rgb, np.float64))
    fy = np.fft.fftfreq(lum.shape[0])[:, None]
    fx = np.fft.rfftfreq(lum.shape[1])[None, :]
    lum = np.fft.irfft2(np.fft.rfft2(lum) * np.exp(-2.0 * (np.pi * LATTICE_BLUR) ** 2 * (fx * fx + fy * fy)), s=lum.shape)
    gy, gx = np.gradient(lum)
    e = np.hypot(gx, gy)
    H, W = e.shape
    ac = autocorr2d(e)
    ry, rx = int(H / LATTICE_MIN_REPEATS), int(W / LATTICE_MIN_REPEATS)
    win = ac[H - 1 - ry:H + ry, W - 1 - rx:W + rx]
    pad = np.pad(win, 2, constant_values=-np.inf)
    is_max = np.ones(win.shape, bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy or dx:
                is_max &= win >= pad[2 + dy:2 + dy + win.shape[0], 2 + dx:2 + dx + win.shape[1]]
    ys, xs = np.nonzero(is_max & (win >= min_peak))
    cands = []
    for yy, xx in zip(ys, xs):
        ly, lx = yy - ry, xx - rx
        if not (ly > 0 or (ly == 0 and lx > 0)) or np.hypot(lx, ly) < LATTICE_MIN_LEN:
            continue
        if not (0 < yy < win.shape[0] - 1 and 0 < xx < win.shape[1] - 1):
            continue
        val = win[yy, xx]
        mid = max(win[int(round(ry + f * ly)), int(round(rx + f * lx))] for f in (1 / 3, 1 / 2, 2 / 3))
        if mid > val - LATTICE_VALLEY:
            continue
        # a period repeats: twice the vector must correlate too (a ripple on a ridge does not)
        y2, x2 = ry + 2 * ly, rx + 2 * lx
        if 0 <= y2 < win.shape[0] and 0 <= x2 < win.shape[1] and win[y2, x2] < val - LATTICE_DECAY:
            continue
        # sub-pixel peak: a parabola along each axis
        a, b, c = win[yy, xx - 1], val, win[yy, xx + 1]
        fx = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) < 0 else 0.0
        a, c = win[yy - 1, xx], win[yy + 1, xx]
        fy = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) < 0 else 0.0
        cands.append((float(val), np.array([lx + np.clip(fx, -0.5, 0.5), ly + np.clip(fy, -0.5, 0.5)])))
    if not cands:
        return ()
    best = max(v for v, _ in cands)
    keep = sorted((c for c in cands if c[0] >= LATTICE_REL_PEAK * best), key=lambda c: np.hypot(*c[1]))

    def is_period(v):
        """The tests a candidate passed, for a vector of a reduced basis: reduction can turn two good vectors into
        one on a ridge (rows of planks: (71, 173) - (0, 167) = (71, 6), along the grain)."""
        yy, xx = int(round(ry + v[1])), int(round(rx + v[0]))
        if not (0 <= yy < win.shape[0] and 0 <= xx < win.shape[1]):
            return False
        val = win[yy, xx]
        mid = max(win[int(round(ry + f * v[1])), int(round(rx + f * v[0]))] for f in (1 / 3, 1 / 2, 2 / 3))
        return val >= max(min_peak, LATTICE_REL_PEAK * best) and mid <= val - LATTICE_VALLEY

    v1 = keep[0][1]
    for _, v in keep[1:]:
        if abs(v1[0] * v[1] - v1[1] * v[0]) >= LATTICE_MIN_SIN * np.hypot(*v1) * np.hypot(*v):
            u, w = _reduce(v1, v)
            if is_period(u) and is_period(w):
                return tuple(tuple(map(float, t)) for t in (u, w))
    # One vector: copies are free along the rows and whole across them. The rows run square to the vector, so a
    # vector a degree or two off an axis would tilt them and shift distant copies by several px: rows of planks,
    # courses or cobbles are shot square to the photo, so a vector within LATTICE_SNAP_DEG of an axis is put on it.
    ang = np.degrees(np.arctan2(abs(v1[1]), abs(v1[0])))
    if ang < LATTICE_SNAP_DEG:
        v1 = np.array([v1[0], 0.0])
    elif ang > 90 - LATTICE_SNAP_DEG:
        v1 = np.array([0.0, v1[1]])
    return (tuple(map(float, v1)),)


def _blur(a, sigma):
    """Gaussian blur of a 2-D array, reflected at the borders."""
    pad = int(3 * sigma) + 1
    b = np.pad(a, pad, mode="reflect")
    fy = np.fft.fftfreq(b.shape[0])[:, None]
    fx = np.fft.rfftfreq(b.shape[1])[None, :]
    b = np.fft.irfft2(np.fft.rfft2(b) * np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy)), s=b.shape)
    return b[pad:-pad, pad:-pad]


def flatten_height(h, sigma):
    """The height with its slow swells (wavelengths well above `sigma` px) removed. Patches copied from different
    parts of a photo sit at different levels, and the normals turn every such step at a seam into a ridge."""
    h = np.asarray(h, np.float64)
    return (h - _blur(h, sigma) + h.mean()).astype(np.float32)


HEIGHT_BLEND = 0.04         # height (stretched to [0, 1]) over which a higher patch takes over in a cross-fade
FALLBACK_MIN_REPEATS = 5.0
HALF_BOND_SNAP = 0.08       # a measured stagger this close to half a brick is taken as exactly half  # a 1-D pitch used when no 2-D lattice is found must repeat this often


def lattice_for(rgb):
    """The lattice to copy along. A staggered bond measured by `pitch.lattice_params` gives (px, 0) and
    (bond * px, py). Otherwise `find_lattice`, or else the axis pitches of `pitch.lattice_params` (courses of
    irregular bricks, planks). Pitches must repeat at least FALLBACK_MIN_REPEATS times: a pitch of a quarter of the
    photo leaves only a few source positions, and a false one would then repeat the same few patches."""
    from .pitch import lattice_params
    px, py, bond, vert, sx, sy = lattice_params(np.asarray(rgb, np.float64))
    H, W = np.asarray(rgb).shape[:2]
    vx = (float(px), 0.0) if px > 0 and sx > 0 and W / px >= FALLBACK_MIN_REPEATS else None
    vy = (0.0, float(py)) if py > 0 and sy > 0 and H / py >= FALLBACK_MIN_REPEATS else None
    if vx and vy and bond > 0:
        # a staggered bond measured course by course: in the 2-D autocorrelation its stagger peak sits on the ridge
        # of the bed joints and drifts along it, so the measured shift is the better vector. Running bonds are nearly
        # always half bonds, and the measurement reads them a little low (0.45 to 0.49): an error of 0.01 moves a
        # copy taken ten courses away by a tenth of a brick.
        if abs(bond - 0.5) <= HALF_BOND_SNAP:
            bond = 0.5
        return (vx, (bond * px, float(py))) if not vert else ((float(px), bond * py), vy)
    lat = find_lattice(rgb)
    if lat:
        return lat
    # Without a measured stagger the pattern may still alternate from one cell to the next (a basketweave turns
    # every square): twice the pitches is a period either way, if it still repeats often enough.
    vx2 = (2 * vx[0], 0.0) if vx and W / (2 * vx[0]) >= FALLBACK_MIN_REPEATS else vx
    vy2 = (0.0, 2 * vy[1]) if vy and H / (2 * vy[1]) >= FALLBACK_MIN_REPEATS else vy
    return tuple(v for v in (vx2, vy2) if v)


def _ramp(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _weights(t, size, margin):
    """Weight of a cell at offset t (int64 array, position minus the cell's start): 1 inside, smooth fades over
    [-margin, margin] and [size - margin, size + margin]; neighbours' weights sum to one."""
    t = t.astype(np.float64)
    return _ramp((t + margin) / (2.0 * margin)) * _ramp((size + margin - t) / (2.0 * margin))


def _sources(base, i, j, ox, oy, shape, lattice, size, margin):
    """Source origins (sx, sy) in the exemplar for cells (i, j) whose world origins are (ox, oy) (int64 arrays)."""
    H, W = shape
    lo, hi_x, hi_y = margin, W - size - margin, H - size - margin
    vecs = [np.asarray(v, np.float64) for v in lattice]
    if len(vecs) == 2:
        slack = 0.5 * (np.abs(vecs[0]) + np.abs(vecs[1])) + 1.0
    elif len(vecs) == 1:
        slack = 0.5 * np.abs(vecs[0]) + 1.0
    else:
        slack = np.zeros(2)
    if hi_x - lo - 2 * slack[0] < 1 or hi_y - lo - 2 * slack[1] < 1:
        vecs, slack = [], np.zeros(2)          # the exemplar is too small to keep the lattice
    hs = _hash_vals(base, 1, i, j)
    ux = (hs >> _U(11)).astype(np.float64) / float(1 << 53)
    uy = (_hash_vals(hs, 2) >> _U(11)).astype(np.float64) / float(1 << 53)
    cx = lo + slack[0] + ux * (hi_x - lo - 2 * slack[0])
    cy = lo + slack[1] + uy * (hi_y - lo - 2 * slack[1])
    dx, dy = cx - ox.astype(np.float64), cy - oy.astype(np.float64)
    if len(vecs) == 2:
        (ax, ay), (bx, by) = vecs                          # d = p * v1 + q * v2, solved by hand (2 x 2)
        det = ax * by - bx * ay
        p_ = np.round((dx * by - dy * bx) / det)
        q_ = np.round((dy * ax - dx * ay) / det)
        dx, dy = p_ * ax + q_ * bx, p_ * ay + q_ * by
    elif len(vecs) == 1:
        v = vecs[0]
        k = (dx * v[0] + dy * v[1]) / (v @ v)
        dx, dy = dx - (k - np.round(k)) * v[0], dy - (k - np.round(k)) * v[1]
    sx = np.clip(np.round(ox.astype(np.float64) + dx), lo, hi_x).astype(np.int64)
    sy = np.clip(np.round(oy.astype(np.float64) + dy), lo, hi_y).astype(np.int64)
    return sx, sy


def patch_region(ex, seed, x0, y0, w, h, lattice=(), size=160, margin=24, preserve=1.0, height_blend=0.0,
                 level=PATCH_LEVEL):
    """(h, w, C) float32: the region [x0, x0 + w) x [y0, y0 + h) of the texture made of exemplar patches.

    `ex` is the exemplar, (H, W, C) float (colour and height stacked). `lattice` comes from `find_lattice`.
    Cells are `size` px, cross-faded over 2 * `margin` px. `preserve` 1 keeps the contrast in the cross-fades
    (Heitz and Neyret's variance-preserving blend: right for unrelated patches); 0 is a plain average (right for
    copies whose joints line up). With `height_blend` > 0 the last channel is taken as height, and in a cross-fade
    the higher surface wins: weights are multiplied by exp((height - highest) / height_blend), so a stone lies on top
    of its neighbour instead of the two showing through each other."""
    ex = np.asarray(ex, np.float32)
    H, W, C = ex.shape
    if 2 * margin > size or size + 2 * margin > min(H, W):
        raise ValueError("patch size and margin do not fit the exemplar")
    base = _base(seed, level)
    mean = ex.reshape(-1, C).mean(0)
    ys = np.int64(y0) + np.arange(h, dtype=np.int64)
    xs = np.int64(x0) + np.arange(w, dtype=np.int64)
    acc = np.zeros((h, w, C), np.float64)
    w2 = np.zeros((h, w), np.float64)
    parts = []
    j_lo = np.floor_divide(ys - margin, size)
    for dj in (0, 1):
        j = j_lo + dj                                          # (h,)
        wy = _weights(ys - j * size, size, margin)             # (h,)
        shift = (_hash_vals(base, 0, j) % _U(size)).astype(np.int64)
        i_lo = np.floor_divide(xs[None, :] - shift[:, None] - margin, size)   # (h, w)
        for di in (0, 1):
            i = i_lo + di
            ox = i * size + shift[:, None]
            wx = _weights(xs[None, :] - ox, size, margin)
            wt = wy[:, None] * wx
            if not wt.any():
                continue
            jj = np.broadcast_to(j[:, None], i.shape)
            oy = jj * size
            sx, sy = _sources(base, i, jj, ox, oy, (H, W), lattice, size, margin)
            px = sx + (xs[None, :] - ox)
            py = sy + (ys[:, None] - oy)
            vals = ex[np.clip(py, 0, H - 1), np.clip(px, 0, W - 1)]
            if height_blend > 0:
                parts.append((wt, vals))
                continue
            acc += wt[..., None] * (vals - mean)
            w2 += wt * wt
    if height_blend > 0:
        top = np.max([np.where(wt > 0, v[..., -1], -np.inf) for wt, v in parts], axis=0)
        num = np.zeros((h, w, C), np.float64)
        den = np.zeros((h, w), np.float64)
        for wt, v in parts:
            b = wt * np.exp(np.minimum(v[..., -1] - top, 0.0) / height_blend)
            num += b[..., None] * v
            den += b
        return np.clip(num / np.maximum(den, 1e-30)[..., None], 0.0, 1.0).astype(np.float32)
    out = mean + acc / np.power(np.maximum(w2, 1e-12), 0.5 * preserve)[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def cell_size(lattice, shape):
    """Cell size and margin: twice the longest lattice vector (128 to 256 px) for a regular texture, 192 px for an
    irregular one, at most two thirds of the photo; the margin is a sixth of the cell."""
    size = int(np.clip(2 * max(np.hypot(*v) for v in lattice), 128, 256)) if lattice else 192
    size = min(size, (min(shape) * 2) // 3)
    return size, size // 6


def extend(rgb, height, seed, x0, y0, w, h, lattice=None, size=0):
    """Colour and height, (h, w, 4) float32 in [0, 1], of the region [x0, x0 + w) x [y0, y0 + h) of the texture
    extended from a photo `rgb` (H, W, 3) float in [0, 1] and its height (H, W) in [0, 1], with this module's
    settings: copies along `lattice_for(rgb)` (or the given lattice) with a plain cross-fade, or free copies in which
    the higher surface wins; the height's slow swells removed (a quarter of a cell), and the colour's slowest ones
    (half a cell: uneven light)."""
    rgb = np.asarray(rgb, np.float32)
    lat = lattice_for(rgb) if lattice is None else lattice
    size, margin = (size, size // 6) if size else cell_size(lat, rgb.shape[:2])
    eh = flatten_height(height, size / 4)
    # uneven light across the photo: copies from its bright and dark parts would show as blocks
    rgb = np.stack([flatten_height(rgb[..., c], size / 2) for c in range(3)], axis=2).clip(0.0, 1.0)
    return patch_region(np.concatenate([rgb, eh[..., None]], axis=2), seed, x0, y0, w, h, lattice=lat, size=size,
                        margin=margin, preserve=0.0 if lat else 1.0, height_blend=0.0 if lat else HEIGHT_BLEND)
