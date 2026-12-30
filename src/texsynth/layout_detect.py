"""Pick a texture's parametric lattice from its photo, without a person: the layout, and whether to use one at all.

Two parts, both numpy only and both used before training or generation (they decide the input, not the weights):

1. `fit_layouts(rgb)` scores every layout `noise.param_lattice_field` can draw (grid, herringbone, basketweave,
   chevron; square or at 45 degrees; mirrored) over a range of sizes, by how well the lattice's borders line up with
   the photo's edges: the Pearson correlation of the two maps at the best shift (FFT cross-correlation, so the
   lattice's position does not matter).  A coarse search on a small copy of the photo, then a finer one around the
   best few of each kind.

2. `regularity(rgb, ...)` tells regular textures (every piece the same size: tiles, machine-made bricks) from
   semi-regular ones (stones and hand-made pieces of varying size, which a lattice would force into a grid): in a
   regular texture the edges keep repeating at 2 and 3 times the pitch, in a semi-regular one the varying sizes add
   up and the repeats fade.

`detect(rgb)` combines them with `pitch.lattice_params` and returns the params `param_lattice_field` takes, all
zeros for no lattice.
"""
import numpy as np

from .noise import param_lattice_field
from .pitch import axis_profile, edge_energy, estimate, lattice_params, luminance

COARSE = 256            # side of the photo copy the coarse search runs on (px)
FINE = 512              # and the fine one
MIN_W, MAX_W = 14.0, 310.0    # piece widths searched, in photo px (the short side of a brick, plank or tile)
# (kind, ratio of length to width) for the patterned layouts; a grid is measured by pitch.lattice_params instead,
# but also fitted here so that the scores compare
SHAPES = {0: (1.0, 1.5, 2.0, 3.0, 4.0), 1: (1.5, 2.0, 2.5, 3.0, 4.0, 5.0), 2: (2.0, 3.0), 3: (2.0, 2.5, 3.0, 4.0),
          4: (1.0,)}           # 4: square tiles with small squares at their corners (octagon and square), as a grid
CORNERS = (0.12, 0.17, 0.22, 0.28)     # half-diagonal of the corner squares, as a share of the tile


def _edges(rgb, n):
    """Edge strength of the photo's top-left square of at most 768 px, scaled to n x n and standardised."""
    from PIL import Image
    a = np.asarray(rgb, np.float64)
    s = min(a.shape[0], a.shape[1], 768)
    a = a[:s, :s]
    lum = luminance(a)
    lum = np.asarray(Image.fromarray((lum * 255).clip(0, 255).astype(np.uint8)).resize((n, n), Image.BILINEAR), np.float64)
    for _ in range(2):
        lum = (np.roll(lum, 1, 0) + lum + np.roll(lum, -1, 0) + np.roll(lum, 1, 1) + np.roll(lum, -1, 1)) / 5
    gy, gx = np.gradient(lum)
    e = np.hypot(gx, gy)
    return (e - e.mean()) / (e.std() + 1e-9), s / n


def border_map(params, n, scale, raw=False, seed=3):
    """Standardised map of the lattice's borders (n x n px), with the lattice's sizes divided by `scale`; with `raw`,
    the plain 0/1 map of border pixels as well."""
    from .tiling import is_tiling, transform
    if is_tiling(params):
        p = transform(params, scale=1.0 / scale)
    else:
        p = (params[0] / scale, params[1] / scale) + tuple(params[2:7]) + tuple(c / scale for c in params[7:])
    f = param_lattice_field(seed, 0, 0, n, n, p, stride=1).numpy()
    kind = int(round(float(params[6]))) % 4 if len(params) > 6 else 0
    fx = f[4] / (1.41 if kind == 3 else 1.0) if (params[0] and params[4]) or kind else np.inf
    fy = f[5] if (params[1] and params[5]) or kind else np.inf       # rows only: the missing axis has no joints
    b = (np.minimum(fx, fy) * 12 < 1.5).astype(np.float64)
    b0 = b
    b = (b + np.roll(b, 1, 0) + np.roll(b, -1, 0) + np.roll(b, 1, 1) + np.roll(b, -1, 1)) / 5
    b = (b - b.mean()) / (b.std() + 1e-9)
    return (b, b0 > 0) if raw else b


def _score(FE, params, n, scale, E=None):
    """Correlation of the lattice's borders with the photo's edges at the best shift; with `E`, also the contrast:
    the mean standardised edge strength on the borders minus that off them, at that shift.  The correlation grows
    with the share of real joints a lattice covers; the contrast drops when a lattice adds joints the photo lacks."""
    b, b0 = border_map(params, n, scale, raw=True)
    if not np.isfinite(b).all() or b.std() < 0.5 or b0.all() or not b0.any():
        return (-1.0, -1.0) if E is not None else -1.0
    c = np.fft.irfft2(np.fft.rfft2(b) * FE, s=(n, n))
    k = int(np.argmax(c))
    r = float(c.flat[k] / (n * n))
    if E is None:
        return r
    dy, dx = divmod(k, n)                        # c[s] = sum_x b[x + s] E[x]: the photo's x meets the lattice's x + s
    on = np.roll(b0, (-dy, -dx), (0, 1))
    return r, float(E[on].mean() - E[~on].mean())


def _candidates(kind, widths):
    for w in widths:
        for r in SHAPES[kind]:
            l = w * r
            for rot in (0, 1):
                if kind == 4:
                    for q in CORNERS:
                        yield (w, w, 0, 0, 1, 1, 4 * rot, q * w)
                    continue
                for mir in (0, 1):
                    if kind == 0:
                        if mir:                      # a grid's mirror bit is the chequerboard: same borders
                            continue
                        yield (l, w, 0, 0, 1, 1, 4 * rot)
                        if r != 1.0:
                            yield (w, l, 0, 0, 1, 1, 4 * rot)
                        for bond_v in (0, 1):        # half-bond rows along x, or columns along y
                            if r != 1.0:
                                yield ((l, w) if not bond_v else (w, l)) + (0.5, bond_v, 1, 1, 4 * rot)
                    elif kind == 2:
                        if not mir:
                            yield (l, w, 0, 0, 1, 1, 2 + 4 * rot)
                    else:
                        yield (l, w, 0, 0, 1, 1, kind + 4 * rot + 8 * mir)


def fit_layouts(rgb, keep=6, extra=()):
    """Best fit of each layout kind (4: tiles with corner squares), square and at 45 degrees:
    {(kind, rot45): (correlation, contrast, params)},
    params in photo px.  `extra`: more params to score in the fine search (the grid `pitch.lattice_params` found)."""
    E, sc = _edges(rgb, COARSE)
    FE = np.conj(np.fft.rfft2(E))
    widths = np.exp(np.arange(np.log(MIN_W), np.log(MAX_W), np.log(1.15)))
    best = {}
    for kind in SHAPES:
        res = {0: [], 1: []}
        for p in _candidates(kind, widths):
            if max(p[0], p[1]) * (1.42 if int(p[6]) & 4 else 1.0) > 768 / 2.2:     # must repeat a few times in the crop
                continue
            res[int(p[6]) // 4 % 2].append((_score(FE, p, COARSE, sc), p))
        for rot in (0, 1):
            res[rot].sort(key=lambda t: -t[0])
            best[(kind, rot)] = res[rot][:keep]
    for p in extra:
        p = tuple(float(v) for v in p) + (0.0,) * (7 - len(p))
        best[(int(p[6]) % 4, int(p[6]) // 4 % 2)].append((None, p))
    E2, sc2 = _edges(rgb, FINE)
    FE2 = np.conj(np.fft.rfft2(E2))
    out = {}
    for (kind, rot), res in best.items():
        top = (-1.0, -1.0, None)
        for c, p in res:
            for f in ((0.94, 0.97, 1.0, 1.03, 1.06) if c is not None else (1.0,)):
                for g in ((0.94, 1.0, 1.06) if c is not None else (1.0,)):
                    q = (p[0] * f, p[1] * f * g) + tuple(p[2:7]) + tuple(c * f for c in p[7:])
                    if kind == 4 and g != 1.0:
                        continue
                    if kind == 1 and q[0] <= q[1]:
                        continue
                    s = _score(FE2, q, FINE, sc2, E2)
                    if s[0] > top[0]:
                        top = s + (q,)
        out[(kind, rot)] = top
    return out


def repeat_decay(rgb, est=None):
    """For each axis with a pitch: how much of the edge autocorrelation's peak at the pitch survives at 2 and 3 times
    the pitch, {axis: ratio}; 1 for perfectly even pieces, towards 0 when the pieces vary in size."""
    a = np.asarray(rgb, np.float64)
    est = est or estimate(a)
    ex, ey = edge_energy(luminance(a))
    out = {}
    for name, e, axis in (("x", ex, 1), ("y", ey, 0)):
        p = est[name]["pitch"]
        if est[name]["kind"] == "none" or not p:
            continue
        n = e.shape[axis]
        if 3.3 * p >= 0.6 * n:
            out[name] = None
            continue
        ac = axis_profile(e, axis, int(0.6 * n))

        def peak(k):                       # the highest autocorrelation within 15% of k * p, above its trough
            lo, hi = int(k * p * 0.85), int(np.ceil(k * p * 1.15))
            t = ac[int(round((k - 0.5) * p))]
            return ac[lo:hi + 1].max() - t
        p1 = peak(1)
        out[name] = float((peak(2) + peak(3)) / (2 * p1)) if p1 > 1e-6 else 0.0
    return out


PATTERN_KEEP = 0.85     # a patterned layout or a 45-degree grid must keep this share of the square grid's correlation
PATTERN_GAIN = 1.10     # and have this much more contrast (its joints sit on stronger edges: none of them missing)
PATTERN_MIN = 0.15      # and reach this correlation: below it the photo's joints are too faint to tell layouts apart
SEMI_DECAY = 0.66       # an axis whose repeats fade below this by 2 and 3 pieces has pieces of varying size
CHEQUER_R2 = 0.5        # share of the variance of tile brightness that alternating tiles must explain


def contrast(rgb, params):
    """(correlation, contrast) of `params` against the photo, on the fine copy."""
    E, sc = _edges(rgb, FINE)
    return _score(np.conj(np.fft.rfft2(E)), tuple(params), FINE, sc, E)


def chequer_share(rgb, est, params):
    """Share of the variance of the tiles' mean brightness explained by a chequerboard (+1 / -1 on alternate tiles),
    on the square grid of `params` placed at the joints `est` found; 0 if there are too few tiles to tell."""
    px, py = params[0], params[1]
    ph_x, ph_y = est["x"].get("phase"), est["y"].get("phase")
    if not (px and py) or ph_x is None or ph_y is None or params[2]:
        return 0.0
    lum = luminance(np.asarray(rgb, np.float64))
    H, W = lum.shape
    fy, fx = (np.arange(H) - ph_y) / py, (np.arange(W) - ph_x) / px
    ry, rx = np.floor(fy).astype(int), np.floor(fx).astype(int)
    iy, ix = np.abs(fy - ry - 0.5) < 0.3, np.abs(fx - rx - 0.5) < 0.3          # the middle of each tile
    cells = {}
    for r in np.unique(ry[iy]):
        for c in np.unique(rx[ix]):
            m = lum[np.ix_(iy & (ry == r), ix & (rx == c))]
            if m.size > 0.2 * px * py * 0.36:                                    # a whole tile, not a sliver
                cells[(r, c)] = m.mean()
    if len(cells) < 6:
        return 0.0
    v = np.array(list(cells.values()))
    par = np.array([1.0 if (r + c) % 2 == 0 else -1.0 for r, c in cells])
    v = v - v.mean()
    return float((v @ par) ** 2 / (len(v) * (v @ v) + 1e-12))


def detect(rgb, fits=None):
    """The lattice for `param_lattice_field` from a photo, with the reasons: (params, info).

    1. `pitch.lattice_params` measures a square grid (or rows, or nothing).
    2. `fit_layouts` scores every layout; a patterned one (herringbone, basketweave, chevron) or a 45-degree grid
       replaces the square grid when it covers nearly as many of the photo's edges (PATTERN_KEEP of the correlation)
       with joints that are all there (PATTERN_GAIN more contrast).  The contrast is what tells a basketweave from
       the grid of half its size, whose joints include all of the basketweave's and also ones the photo lacks.
    3. A square grid whose repeats fade (`repeat_decay` below SEMI_DECAY on an axis) is semi-regular: no lattice.
    4. A square grid whose tiles alternate in brightness (`chequer_share` at least CHEQUER_R2) is a chequerboard.
    Params are all zeros for no lattice."""
    a = np.asarray(rgb, np.float64)
    est = estimate(a)
    grid = lattice_params(a, est)
    info = {"measured": grid}
    fits = fits if fits is not None else fit_layouts(a, extra=[grid] if (grid[0] or grid[1]) else ())
    info["fits"] = {f"{k}{'r' if r else ''}": (round(v[0], 3), round(v[1], 2)) for (k, r), v in fits.items()}
    r_sq, d_sq = fits[(0, 0)][0], fits[(0, 0)][1]
    ok = [v for (k, r), v in fits.items() if (k, r) != (0, 0) and v[2] is not None
          and v[0] >= PATTERN_MIN and v[0] >= PATTERN_KEEP * r_sq and v[1] >= PATTERN_GAIN * d_sq]
    if ok:
        alt = max(ok, key=lambda v: v[0])
        info["reason"] = "patterned layout"
        return tuple(float(v) for v in alt[2]), info
    if not (grid[4] or grid[5]):
        info["reason"] = "no lattice measured"
        return (0.0,) * 6, info
    decay = repeat_decay(a, est)
    info["decay"] = decay
    low = [k for k, v in decay.items() if v is not None and v < SEMI_DECAY]
    if low:
        info["reason"] = f"semi-regular (repeats fade along {','.join(low)})"
        return (0.0,) * 6, info
    share = chequer_share(a, est, grid)
    info["chequer"] = round(share, 2)
    if share >= CHEQUER_R2:
        info["reason"] = "chequerboard"
        return tuple(grid) + (8,), info
    info["reason"] = "grid"
    return tuple(grid), info


def place_lattice(rgb, params, seed, n=768):
    """The lattice `params` laid over the photo rgb (H, W, 3, values in [0, 1]) where its joints meet the photo's
    edges best: (N_PL, H, W) channels of `param_lattice_field`, so each photo pixel gets the piece (and piece type)
    the lattice puts there.  Photo px are taken as the params' px.  Fitted on the photo's 768 px crop at full size:
    the lattice's hashed phase would not scale with a resized photo."""
    H, W = rgb.shape[:2]
    E, sc = _edges(rgb, min(n, H, W))
    m = E.shape[0]
    b, b0 = border_map(params, m, sc, raw=True, seed=seed)
    c = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(E)), s=(m, m))
    dy, dx = divmod(int(np.argmax(c)), m)            # the photo's x meets the lattice's x + s
    dy, dx = int(round(dy * sc)), int(round(dx * sc))
    # the edge peak can sit a few px off the joint's middle: nudge the lattice to where its pieces are most even
    import torch
    from .loss import piece_color_stats
    k = min(512, H, W)
    x = torch.from_numpy(np.ascontiguousarray(rgb[:k, :k].transpose(2, 0, 1))).float()

    def spread(oy, ox):
        return piece_color_stats(x, param_lattice_field(seed, dx + ox, dy + oy, k, k, params, stride=1), min_px=50)[1]
    for axis in (0, 1, 0, 1):
        best = min(range(-4, 5), key=lambda o: spread(o, 0) if axis == 0 else spread(0, o))
        dy, dx = (dy + best, dx) if axis == 0 else (dy, dx + best)
    return param_lattice_field(seed, dx, dy, W, H, params, stride=1)


def piece_typed(params):
    """Whether the lattice's channel 1 tells piece types apart (chequerboard, corner squares, a general tiling)
    rather than giving each row its own value."""
    from .tiling import is_tiling
    if is_tiling(params):
        return True
    lay = int(round(float(params[6]))) if len(params) > 6 else 0
    if lay % 4 == 0 and len(params) > 7 and float(params[7]) > 0:
        return True
    return lay % 4 == 0 and bool(lay & 8)
