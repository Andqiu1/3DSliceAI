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


def _turn(a, t):
    """The array turned by t quarter turns (np.rot90) and, for t >= 4, then mirrored left to right: the eight
    symmetries of the square. A view, not a copy."""
    a = np.rot90(a, t % 4)
    return a[:, ::-1] if t >= 4 else a


def _turn_matrix(t):
    """2 x 2 matrix A with A @ (dx, dy) in the turned array = (dx, dy) in the original."""
    yy, xx = np.mgrid[0:5, 0:7]
    X, Y = _turn(xx, t), _turn(yy, t)
    return np.array([[X[0, 1] - X[0, 0], X[1, 0] - X[0, 0]], [Y[0, 1] - Y[0, 0], Y[1, 0] - Y[0, 0]]], np.float64)


def symmetries_for(rgb, height, lattice, lines=((), ())):
    """The ways copies of this photo may be turned or mirrored, ((t, dx, dy), ...) with (0, 0, 0) first: `_turn`'s t
    and, for a lattice, the shift (dx, dy) at which the turned photo lines up with the original (so its copies keep
    the lattice in step). A lattice texture is turned only where the turned photo matches itself about as well as at
    a lattice vector (tiles: every quarter turn; a running bond: the mirrors). Free copies are turned unless that
    would show: grain is kept along its direction, and light baked into the photo from one side keeps its side.
    Layouts with long lines are not turned."""
    if (lines[0] or lines[1]) or rgb is None:
        return ((0, 0, 0),)
    lum = luminance(np.asarray(rgb, np.float32)).astype(np.float64)
    L = lum - _blur(lum, SYM_HP)
    n = min(L.shape)
    L = L[:n, :n]
    out = [(0, 0, 0)]
    if lattice:
        F = np.fft.rfft2(L)
        auto = np.fft.irfft2(np.conj(F) * F, s=L.shape) / (L.size * L.var())
        ref = min(auto[int(round(v[1])) % n, int(round(v[0])) % n] for v in lattice)
        need = max(SYM_RATIO * ref, SYM_MIN)
        for t in range(1, 8):
            Lt = np.ascontiguousarray(_turn(L, t))
            C = np.fft.irfft2(np.conj(F) * np.fft.rfft2(Lt), s=L.shape) / (L.size * L.std() * Lt.std())
            oy, ox = np.unravel_index(int(np.argmax(C)), C.shape)
            if C[oy, ox] >= need:
                out.append((t, int((ox + n // 2) % n - n // 2), int((oy + n // 2) % n - n // 2)))
        return tuple(out)
    ly, lx = np.gradient(_blur(lum[:n, :n], 2.0))
    jxx, jxy, jyy = (lx * lx).mean(), (lx * ly).mean(), (ly * ly).mean()
    aniso = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy)
    axis = np.radians(0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy)))      # direction of the brightness changes
    light = None
    if height is not None:
        h = np.asarray(height, np.float64)[:n, :n]
        h = h - _blur(h, SYM_HP)
        gy, gx = np.gradient(_blur(h, 1.5))
        c = np.array([np.corrcoef(L.ravel(), gx.ravel())[0, 1], np.corrcoef(L.ravel(), gy.ravel())[0, 1]])
        if np.all(np.isfinite(c)) and np.hypot(*c) > LIGHT_MAX:
            light = c / np.hypot(*c)
    g = np.array([np.cos(axis), np.sin(axis)])
    for t in range(1, 8):
        Ai = np.linalg.inv(_turn_matrix(t))
        if aniso > ANISO_MAX and abs(abs(float(g @ (Ai @ g))) - 1.0) > 1.0 - np.cos(np.radians(AXIS_TOL)):
            continue
        if light is not None and float(light @ (Ai @ light)) < np.cos(np.radians(AXIS_TOL)):
            continue
        out.append((t, 0, 0))
    return tuple(out)


JOINT_TOL = 5.0            # px: lines this close to the lattice's spacing (folded) are one set of joints
JOINT_MARGIN = 6           # px: cells that meet on joints cross-fade over this either side of the joint
JOINT_INT = 0.12           # the lattice vectors are whole numbers of joints to within this
JOINT_STRETCH = 24         # px
JOINT_RUN = 0.75           # a joint stands out from the tile beside it along this share of its length (not a running
                           # bond's, whose joints line up only every other course)


def _joint_run(h, js, period, lines=False):
    """Share of its length along which each joint column of `h` (luminance, (rows, cols)) changes more sharply
    across than the tile a quarter of the spacing beside it; the mean over joints. With `lines`, a joint may instead
    be a grout line lighter (darker) than the tile on both sides over most stretches of its length (rough bricks,
    whose texture is as sharp as their joints; used for courses, whose joints are long)."""
    cols = h.shape[1]
    off = max(4, int(period / 4))
    gx = np.abs(np.diff(h, axis=1))                     # change across the joint direction
    out = []
    for x in js:
        if x - off - 3 < 0 or x + off + 3 >= cols - 1:
            continue
        at = gx[:, x - 3:x + 3].max(1)                  # a grout line or an edge between tiles, within 3 px
        beside = np.maximum(gx[:, x - off - 3:x - off + 3].max(1), gx[:, x + off - 3:x + off + 3].max(1))
        sharp = np.mean(at > beside)
        # or a grout line lighter (darker) than the tile on both sides, over stretches of JOINT_STRETCH px
        d = h[:, x - 1:x + 2].mean(1) - 0.5 * (h[:, x - off] + h[:, x + off])
        k = len(d) // JOINT_STRETCH
        d = d[:k * JOINT_STRETCH].reshape(k, JOINT_STRETCH).mean(1)
        out.append(max(sharp, float(np.mean(np.sign(d) == np.sign(d.mean())))) if lines else sharp)
    return float(np.mean(out)) if out else 0.0


def _joint_axis(pos, period, n):
    """Joint positions along one axis: the grid of `period` through the largest set of `pos` (lines) that falls on
    one phase of it, consecutive. None if fewer than two lines or than half the joints show."""
    pos = np.asarray(sorted(pos), np.float64)
    if len(pos) < 2:
        return None
    ph = np.mod(pos, period)
    best = max((np.abs((ph - p + period / 2) % period - period / 2) <= JOINT_TOL for p in ph), key=np.sum)
    pts = pos[best]
    if len(pts) < max(2, 0.5 * (n / period - 1)):
        return None
    g = pts[0] - period * np.floor(pts[0] / period)
    phase = np.mean((pts - g + period / 2) % period - period / 2) + g
    k = np.arange(int(np.ceil((0 - phase) / period)), int(np.floor((n - 1 - phase) / period)) + 1)
    return [int(round(x)) for x in phase + k * period]      # the fitted grid: the line finder lands on either
    # side of a grout line or an edge, the lattice's spacing is measured over the whole photo


def joints_for(rgb, lattice, lines=((), ()), target=256):
    """Cells that meet on the joints of a grid of tiles: when the photo's long straight lines (`find_lines`) fall
    on the lattice's spacing both across and down, dict(xs, ys) of joint positions in the photo, the cell's width and
    height in px and in joints, and the lattice in joints (whole numbers: a chequer is ((1, 1), (1, -1))). Else None.
    Copies then start on a joint, and which copies may meet is decided in whole joints, exactly at any distance."""
    if len(lattice) != 2 or lines[0] or lines[1]:
        return None
    H, W = np.asarray(rgb).shape[:2]
    vecs = [np.asarray(v, np.float64) for v in lattice]
    combos = vecs + [vecs[0] + vecs[1], vecs[0] - vecs[1]]
    found = find_lines(rgb)
    fine = _blur(np.asarray(rgb, np.float64).mean(-1), 1.0)
    axes = []
    for k, name, n in ((1, "horizontal", H), (0, "vertical", W)):
        comps = [abs(c[k]) for c in combos if abs(c[k]) > 16]
        if not comps:
            return None
        period = min(comps)
        js = _joint_axis(found[name], period, n)
        if js is None or _joint_run(fine if k == 0 else fine.T, js, period, lines=k == 1) < JOINT_RUN:
            js = None
        if js is None and k == 1:
            return None
        axes.append((period, js))
    (ty, ys), (tx, xs) = axes
    if xs is None:
        rows = _rows_for(vecs, ty, ys, H, target)
        if rows is not None:
            rows["stagger"] = _course_stagger(rgb, rows["ys"], rows["length"])
            bond = _bond_for(rgb, rows, target)
            if bond is not None and bond["K"] + 2 * rows["length"] + 2 * JOINT_MARGIN < W - 1:
                rows.update(bond)
        return rows
    lam = []
    for v in vecs:
        u = np.array([v[0] / tx, v[1] / ty])
        if np.abs(u - np.round(u)).max() > JOINT_INT:
            return None
        lam.append(tuple(int(c) for c in np.round(u)))
    if lam[0][0] * lam[1][1] - lam[1][0] * lam[0][1] == 0:
        return None
    kx, ky = max(1, int(round(target / tx))), max(1, int(round(target / ty)))
    j = dict(mode="grid", xs=tuple(xs), ys=tuple(ys), kx=kx, ky=ky, w=int(round(kx * tx)), h=int(round(ky * ty)),
             lam=tuple(lam), margin=JOINT_MARGIN)
    if _joint_starts(j, W, H) is None:
        return None
    return j


def _rows_for(vecs, ty, ys, H, target):
    """Courses (bricks, slates, planks laid in rows): the horizontal joints run unbroken but the vertical ones do
    not line up. Cell rows then meet on the courses' joints: a copy starts on a joint of the photo, and across it is
    put in step with the bond (each course shifted by `stagger` against the one above, along the repeat `length`).
    The cells keep their usual width and wide cross-fade across."""
    flat = [v for v in vecs + [vecs[0] + vecs[1], vecs[0] - vecs[1]] if abs(v[1]) < 1.0 and abs(v[0]) > 8]
    step = [v for v in vecs + [vecs[0] + vecs[1], vecs[0] - vecs[1]] if abs(abs(v[1]) - ty) < 1.0]
    if not flat or not step:
        return None
    length = min(abs(v[0]) for v in flat)
    v = min(step, key=lambda v: abs(v[0]))
    stagger = float(np.sign(v[1]) * v[0])
    ky = max(1, int(round(target / ty)))
    h = int(round(ky * ty))
    m = JOINT_MARGIN
    vs = [k for k, y in enumerate(ys) if y - m >= 0 and y + h + m <= H - 1]
    if not vs:
        return None
    return dict(mode="rows", ys=tuple(int(y) for y in ys), starts=tuple(vs), ky=ky, h=h, stagger=stagger,
                length=float(length), margin=m, ty=float(ty))


BOND_RUN = 0.85            # share of a bond's vertical joints (each course's) that stand out (by 0.3 of the best
                           # phase's mean contrast) where the bond puts them
BOND_GAIN = 0.15           # ... this much more often than at a typical phase
BOND_STRAIGHT = 0.97       # with no stagger the joints should line up from course to course; they must then stand
                           # out nearly everywhere (an irregular bond, brick_wall_04, has no regular stagger at all)
BOND_TOL = 4               # px a real wall's joint may wander from where the bond puts it


def _course_stagger(rgb, ys, L):
    """How far each course's vertical joints are shifted against the course above, measured (the cross-correlation
    of neighbouring courses' column profiles, folded on the bond's length): the lattice can miss it when the long
    horizontal joints dominate (brick_wall_04's lattice says 0, its courses are shifted by half a brick)."""
    g = np.asarray(rgb, np.float64).mean(-1)
    h = g - _blur(g, 6.0)
    W = h.shape[1]
    F = []
    for v in range(len(ys) - 1):
        a, b = ys[v] + 4, ys[v + 1] - 4
        if b - a < 4:
            F.append(None)
            continue
        p = h[a:b].mean(0)
        F.append(np.fft.rfft(np.r_[p - p.mean(), np.zeros(W)]))
    xc = np.zeros(2 * W)
    for f, q in zip(F[:-1], F[1:]):
        if f is not None and q is not None:
            xc += np.fft.irfft(q * np.conj(f), n=2 * W)
    lags = np.arange(2 * W)
    lags = np.where(lags < W, lags, lags - 2 * W)
    sel = np.abs(lags) < W // 2
    nb = int(round(L))
    acc = np.zeros(nb)
    np.add.at(acc, np.round(np.mod(lags[sel], L)).astype(np.int64) % nb, xc[sel])
    return float(np.argmax(acc)) * L / nb


def _bond_hits(h, ys, L, st, e0):
    """Signed contrast of each vertical joint the bond (phase e0) predicts, best within BOND_TOL px: (n, 2) of the
    lightest and darkest."""
    W = h.shape[1]
    off = max(4, int(L / 6))
    out = []
    for v in range(len(ys) - 1):
        a, b = ys[v] + 3, ys[v + 1] - 3
        if b - a < 4:
            continue
        p = h[a:b].mean(0)
        for x in np.arange(np.mod(e0 + st * v, L), W, L):
            x = int(round(x))
            if x - off - BOND_TOL >= 1 and x + off + BOND_TOL < W - 1:
                d = [p[x + t - 1:x + t + 2].mean() - 0.5 * (p[x + t - off] + p[x + t + off])
                     for t in range(-BOND_TOL, BOND_TOL + 1)]
                out.append((max(d), min(d)))
    return np.array(out).reshape(-1, 2)


def _bond_for(rgb, rows, target):
    """The vertical joints of a bond: when in every course they fall every `length` px, shifted by the stagger
    from course to course (to within BOND_TOL px), their phase e0 in the photo's first course and the cell width
    (whole bricks). Cells then cut along them as a staircase. None when no phase stands out."""
    g = np.asarray(rgb, np.float64).mean(-1)
    h = g - _blur(g, 6.0)
    ys, L, st = rows["ys"], rows["length"], rows["stagger"]
    cs = [(e0, _bond_hits(h, ys, L, st, e0)) for e0 in np.arange(0.0, L, 2.0)]
    if any(len(c) == 0 for _, c in cs):
        return None
    top = max(max(c[:, 0].mean(), -c[:, 1].mean()) for _, c in cs)     # the strongest phase's mean contrast
    if top <= 0:
        return None
    rates = [(max(np.mean(c[:, 0] > 0.3 * top), np.mean(-c[:, 1] > 0.3 * top)), e0) for e0, c in cs]
    means = {e0: max(c[:, 0].mean(), -c[:, 1].mean()) for e0, c in cs}
    hit, e0 = max(rates, key=lambda r: (round(r[0], 2), means[r[1]]))     # ties: the strongest joints
    typical = float(np.median([r for r, _ in rates]))
    straight = min(np.mod(st, L), L - np.mod(st, L)) < 4.0
    if hit < (BOND_STRAIGHT if straight else BOND_RUN) or hit - typical < BOND_GAIN:
        return None
    k = max(1, int(round(target / L)))
    return dict(e0=float(e0), K=float(k * L))


def _bond_sources(base, i, j, joints, W, margin):
    """Sources for the staircase cells of a bond: a start on a course joint v (by the cell's hash) and across on one
    of that course's vertical joints, e0 + stagger * v + n * length, chosen evenly where the copy fits. Each copy's
    joints then fall on its cell's borders in every course; no world coordinate enters."""
    hs = _hash_vals(base, 1, i, j)
    starts = np.asarray(joints["starts"], np.int64)
    v = starts[(_hash_vals(hs, 4) % _U(len(starts))).astype(np.int64)]
    sy = np.asarray(joints["ys"], np.int64)[v]
    L, st, K = joints["length"], joints["stagger"], joints["K"]
    lo, hi = L + margin + 1, W - 2 - K - L - margin
    e = np.mod(joints["e0"] + st * v.astype(np.float64), L)
    n_lo = np.ceil((lo - e) / L)
    n_hi = np.floor((hi - e) / L)
    count = np.maximum(n_hi - n_lo + 1, 1).astype(np.int64)
    n = n_lo + (_hash_vals(hs, 5) % count.astype(_U)).astype(np.float64)
    return np.floor(e + n * L + 0.5).astype(np.int64), sy


def _course_sources(base, i, j, ox, joints, W, sw, margin):
    """Sources for cells of course rows: a start on a course joint v of the photo (by the cell's hash), and across
    the position that keeps the bond in step: sx = ox + stagger * (v - j * ky), modulo the bond's length, chosen
    evenly within the photo. The world's large coordinates cancel between neighbouring cells."""
    unit = lambda hv: (hv >> _U(11)).astype(np.float64) / float(1 << 53)
    hs = _hash_vals(base, 1, i, j)
    starts = np.asarray(joints["starts"], np.int64)
    v = starts[(_hash_vals(hs, 4) % _U(len(starts))).astype(np.int64)]
    sy = np.asarray(joints["ys"], np.int64)[v]
    L, st = joints["length"], joints["stagger"]
    lo, hi = margin, W - sw - margin
    base_x = ox.astype(np.float64) + st * (v.astype(np.float64) - j.astype(np.float64) * joints["ky"])
    c = lo + unit(hs) * max(hi - lo, 0)
    sx = base_x + np.round((c - base_x) / L) * L
    sx = np.where(sx < lo, sx + L, np.where(sx > hi, sx - L, sx))
    return np.clip(np.round(sx), lo, hi).astype(np.int64), sy


def _joint_starts(j, W, H):
    """The joints a copy may start on: ((u, v) indices, (x, y) px) of every pair whose cell fits in the photo, or
    None if some class of the lattice (in joints) has no such pair."""
    m = j["margin"]
    us = [u for u, x in enumerate(j["xs"]) if x - m >= 0 and x + j["w"] + m <= W - 1]
    vs = [v for v, y in enumerate(j["ys"]) if y - m >= 0 and y + j["h"] + m <= H - 1]
    if not us or not vs:
        return None
    uv = np.array([(u, v) for v in vs for u in us], np.int64)
    (p1, q1), (p2, q2) = j["lam"]
    det = abs(p1 * q2 - p2 * q1)
    cls = set()
    for u, v in uv:
        cls.add(_joint_class(u, v, j["lam"]))
    if len(cls) < det:
        return None
    return uv, np.array([(j["xs"][u], j["ys"][v]) for u, v in uv], np.int64)


def _joint_class(u, v, lam):
    """Class of joint (u, v) modulo the lattice in joints: two cells may hold each other's copies when equal."""
    (p1, q1), (p2, q2) = lam
    det = p1 * q2 - p2 * q1
    m, n = u * q2 - v * p2, v * p1 - u * q1                     # det * coordinates in the lattice basis
    return (int(np.mod(m, abs(det))), int(np.mod(n, abs(det))))


def _joint_sources(base, i, j, joints, shape):
    """Sources (x, y) in the photo for cells (i, j) of a joint grid: a start on a joint whose class matches the
    cell's (i * kx, j * ky), chosen evenly by the cell's hash."""
    H, W = shape
    uv, pts = _joint_starts(joints, W, H)
    cls = np.array([_joint_class(u, v, joints["lam"]) for u, v in uv])
    cells, inv = np.unique(np.stack([i.ravel(), j.ravel()], 1), axis=0, return_inverse=True)
    sx = np.empty(len(cells), np.int64)
    sy = np.empty(len(cells), np.int64)
    for c, (ci, cj) in enumerate(cells):
        want = _joint_class(int(ci) * joints["kx"], int(cj) * joints["ky"], joints["lam"])
        ok = np.flatnonzero((cls[:, 0] == want[0]) & (cls[:, 1] == want[1]))
        k = int(_hash_vals(base, 1, np.int64(ci), np.int64(cj)) % _U(len(ok)))
        sx[c], sy[c] = pts[ok[k]]
    inv = inv.reshape(-1)
    return sx[inv].reshape(i.shape), sy[inv].reshape(i.shape)


def _warp(base, xs, ys, g, amp):
    """Smooth hashed displacements (dx, dy), each (h, w) float64 in [-amp, amp], on a lattice of g px: value noise
    of world position only, so every region agrees."""
    gx, gy = np.floor_divide(xs, g), np.floor_divide(ys, g)
    fx = _ramp((xs - gx * g) / float(g))[None, :]
    fy = _ramp((ys - gy * g) / float(g))[:, None]
    unit = lambda hv: (hv >> _U(11)).astype(np.float64) / float(1 << 53) * 2.0 - 1.0
    out = []
    for tag in (6, 7):
        c = [[unit(_hash_vals(base, tag, gx[None, :] + di, gy[:, None] + dj)) for di in (0, 1)] for dj in (0, 1)]
        top = c[0][0] + (c[0][1] - c[0][0]) * fx
        bot = c[1][0] + (c[1][1] - c[1][0]) * fx
        out.append(amp * (top + (bot - top) * fy))
    return out


def flatten_height(h, sigma):
    """The height with its slow swells (wavelengths well above `sigma` px) removed. Patches copied from different
    parts of a photo sit at different levels, and the normals turn every such step at a seam into a ridge."""
    h = np.asarray(h, np.float64)
    return (h - _blur(h, sigma) + h.mean()).astype(np.float32)


SYM_HP = 24.0              # px: the luminance's slower changes are left out when a photo is compared with its turns
SYM_RATIO = 0.85           # a turned or mirrored photo matches itself (at its best shift) this nearly as well as at a
SYM_MIN = 0.15             # lattice vector, and at least this well, for its copies to be turned that way
ANISO_MAX = 0.15           # free copies: a photo whose grain is stronger than this is only turned in ways that keep it
AXIS_TOL = 15.0            # degrees: grain this close to an axis is kept by the mirrors across it
LIGHT_MAX = 0.2            # free copies: light baked into the photo (its brightness follows the slope this strongly)
WARP = 0.6                 # free copies: their borders wander by this fraction of the cross-fade, on a lattice of half a cell
HEIGHT_BLEND = 0.04         # height (stretched to [0, 1]) over which a higher patch takes over in a cross-fade
FALLBACK_MIN_REPEATS = 5.0
HALF_BOND_SNAP = 0.08       # a measured stagger this close to half a brick is taken as exactly half
LINE_Z = 6.0                # a long line: its mean across the photo stands this many robust deviations out
LINE_PARTS = 4              # ... and it shows (at half that) in all but one of this many lengths of the photo
LINE_TOL = 4                # px a line may wander between those lengths
LINE_OFTEN = 1.5           # a long line comes this many times as often as in the photo (a window the photo's size
                           # should show its seam or crack)
LINE_MERGE = 18             # px: weaker lines this close to a found one are its blur's side lobes, or its twin
LINE_BORDER = 8             # px at the photo's edges where lines are not trusted  # a 1-D pitch used when no 2-D lattice is found must repeat this often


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
        return _chequer(rgb, lat)
    # Without a measured stagger the pattern may still alternate from one cell to the next (a basketweave turns
    # every square): twice the pitches is a period either way, if it still repeats often enough.
    vx2 = (2 * vx[0], 0.0) if vx and W / (2 * vx[0]) >= FALLBACK_MIN_REPEATS else vx
    vy2 = (0.0, 2 * vy[1]) if vy and H / (2 * vy[1]) >= FALLBACK_MIN_REPEATS else vy
    return tuple(v for v in (vx2, vy2) if v)


CHEQUER_NEG = -0.2       # colour autocorrelation at both lattice vectors at most this ...
CHEQUER_POS = 0.3        # ... and at their sum at least this: light and dark tiles alternate


def _chequer(rgb, lat):
    """For a chequerboard the edges repeat every tile but the colours every two: a copy one tile away swaps light
    and dark tiles. When the colour (luminance) autocorrelation is negative at both lattice vectors and positive at
    their sum, copy along the diagonals (a + b, a - b) instead."""
    if len(lat) != 2:
        return lat
    lum = luminance(np.asarray(rgb, np.float64))
    H, W = lum.shape
    ac = autocorr2d(lum)
    at = lambda v: ac[int(round(v[1])) + H - 1, int(round(v[0])) + W - 1] if abs(v[0]) < W - 1 and abs(v[1]) < H - 1 else 0.0
    a, b = np.asarray(lat[0], np.float64), np.asarray(lat[1], np.float64)
    if max(at(a), at(b)) <= CHEQUER_NEG and min(at(a + b), at(a - b)) >= CHEQUER_POS:
        return (tuple(a + b), tuple(a - b))
    return lat


def _robust_z(p):
    p = p - np.median(p)
    return p / (1.4826 * np.median(np.abs(p)) + 1e-9)


def find_lines(rgb):
    """Long straight lines across the whole photo (a seam, a crack, a formwork joint, a streak), axis-aligned:
    ({'vertical': [x, ...], 'horizontal': [y, ...]}). A line is a column (row) whose mean of the fine detail
    (luminance minus a blur of 6 px) stands LINE_Z robust deviations out, and which shows at half that in all
    but one of LINE_PARTS lengths of the photo, so a single spot does not count."""
    g = np.asarray(rgb, np.float64).mean(-1)
    h = g - _blur(g, 6.0)
    out = {}
    for name, hh in (("vertical", h), ("horizontal", h.T)):
        z = _robust_z(hh.mean(0))
        n = hh.shape[0] // LINE_PARTS
        zs = [_robust_z(hh[k * n:(k + 1) * n].mean(0)) for k in range(LINE_PARTS)]
        found = []
        for x in np.argsort(-np.abs(z)):
            if abs(z[x]) < LINE_Z:
                break
            if x < LINE_BORDER or x >= len(z) - LINE_BORDER or any(abs(x - f) < LINE_MERGE for f in found):
                continue
            lo, hi = x - LINE_TOL, x + LINE_TOL + 1
            if sum((np.sign(z[x]) * zk[lo:hi]).max() > LINE_Z / 2 for zk in zs) >= LINE_PARTS - 1:
                found.append(int(x))
        out[name] = sorted(found)
    return out


def lines_for(rgb, lattice):
    """The long lines to keep whole, (x of vertical lines, y of horizontal lines) in the photo: those the lattice
    does not already line up. With two lattice vectors there are none (joints of bricks and tiles already line up);
    with one vector along an axis, only lines along it can be new (rows of planks are its own lines)."""
    if len(lattice) >= 2:
        return (), ()
    lines = find_lines(rgb)
    vert, horiz = tuple(lines["vertical"]), tuple(lines["horizontal"])
    if len(lattice) == 1:
        vx, vy = (abs(c) for c in lattice[0])
        if vx < 1e-6 * max(vy, 1.0):          # rows across y: horizontal lines are the lattice's
            return vert, ()
        if vy < 1e-6 * max(vx, 1.0):
            return (), horiz
        return (), ()
    return vert, horiz


def line_period(pos, n):
    """The spacing of evenly spaced lines at positions `pos` across a photo `n` px wide, or 0: at least 3 lines,
    three quarters of them within max(3 px, 3% of the spacing) of a grid x0 + k * spacing."""
    pos = np.sort(np.asarray(pos, np.float64))
    if len(pos) < 3:
        return 0.0
    best = 0.0, 0
    for p in np.diff(pos):
        if p < 2 * LINE_MERGE:
            continue
        for x0 in pos:
            k = np.round((pos - x0) / p)
            fit = np.abs(pos - x0 - k * p) <= max(3.0, 0.03 * p)
            if fit.sum() >= 3 and fit.sum() > best[1]:
                kk, xx = k[fit], pos[fit]
                period = float(np.polyfit(kk, xx, 1)[0]) if len(np.unique(kk)) > 1 else p
                best = period, int(fit.sum())
    return best[0] if best[1] >= max(3, 0.75 * len(pos)) else 0.0


def layout_for(rgb):
    """The lattice and the long lines to keep whole, for `extend`. Evenly spaced lines that repeat at least
    FALLBACK_MIN_REPEATS times become a lattice vector across them (tile grout, a grid of formwork joints), so the
    copies keep their spacing; other long lines are kept whole with strips (`lines_for`)."""
    lat = lattice_for(rgb)
    if len(lat) < 2:
        H, W = np.asarray(rgb).shape[:2]
        lines = find_lines(rgb)
        add = []
        for name, n, along in (("vertical", W, 0), ("horizontal", H, 1)):
            if any(abs(v[along]) > 1e-6 and abs(v[1 - along]) < 1e-6 for v in lat):
                continue                          # the lattice already has a vector across these lines
            p = line_period(lines[name], n)
            if p and n / p >= FALLBACK_MIN_REPEATS:
                add.append((p, 0.0) if along == 0 else (0.0, p))
        if add and all(min(abs(v[0]), abs(v[1])) < 1e-6 for v in lat):     # a diagonal lattice is left alone
            lat = tuple(lat) + tuple(add[:2 - len(lat)])
    return lat, lines_for(rgb, lat)


def _line_free(a, b, lines, size, margin):
    """Starts and lengths of the intervals of [a, b] whose cells (their source spans [c - margin, c + size + margin])
    hold none of `lines`."""
    cuts = sorted((l - size - margin - LINE_MERGE, l + margin + LINE_MERGE) for l in lines)
    starts, lens, x = [], [], a
    for lo, hi in cuts:
        if lo > x:
            starts.append(x); lens.append(min(lo, b) - x)
        x = max(x, hi)
        if x >= b:
            break
    if x < b:
        starts.append(x); lens.append(b - x)
    keep = [k for k, l in enumerate(lens) if l > 0]
    return np.array([starts[k] for k in keep], np.float64), np.array([lens[k] for k in keep], np.float64)


def _line_hold(u_line, a, b, lines, size, margin):
    """Whether a strip with shared uniform `u_line` holds a line feature, and the start that puts it inside."""
    groups = []             # lines this close are one feature (a seam's two stitches, a painted line's two edges)
    for l in sorted(lines):
        if groups and l - groups[-1][1] <= 2 * LINE_MERGE:
            groups[-1][1] = l
        else:
            groups.append([l, l])
    inner = size - 2 * (margin + LINE_MERGE)            # where a feature lies clear of the cross-fades
    groups = [q for q in groups if q[1] - q[0] < inner and max(a, q[1] + margin + LINE_MERGE - size)
              <= min(b, q[0] - margin - LINE_MERGE)]    # only features a strip can hold inside it
    if not groups:
        groups = [[-1e9, -1e9]]
    p_hold = float(np.clip(LINE_OFTEN * len(groups) * size / max(b - a + size, 1.0), 0.0, 0.6))  # about as often
    # as in the photo
    t = u_line / max(p_hold, 1e-9) * len(groups)
    g = np.clip(np.floor(t).astype(np.int64), 0, len(groups) - 1)
    lo = np.array([q[0] for q in groups], np.float64)[g]
    hi = np.array([q[1] for q in groups], np.float64)[g]
    c_lo = np.maximum(a, hi + margin + LINE_MERGE - size)            # starts that hold the feature inside the strip,
    c_hi = np.minimum(b, lo - margin - LINE_MERGE)                    # clear of its fades, within the photo
    c_line = c_hi - (t - np.floor(t)) * np.maximum(c_hi - c_lo, 0.0)
    held = (u_line < p_hold) & (inner > hi - lo) & (c_line >= a) & (c_line <= b)
    for l in lines:         # ... and no other line in its fades
        span = (c_line - margin - LINE_MERGE <= l) & (l <= c_line + size + margin + LINE_MERGE)
        ins = (c_line + margin + LINE_MERGE <= l) & (l <= c_line + size - margin - LINE_MERGE)
        held &= ~span | ins
    return held, c_line


def _keep_lines(u_line, u_cell, a, b, lines, size, margin, u_prev=None):
    """Source starts along one axis that keep `lines` whole. `u_line` is the uniform shared by the cells of a strip
    (a row for horizontal lines), `u_cell` each cell's own, `u_prev` the previous strip's. A strip whose shared
    start holds a line feature copies from that start in every cell, so the line runs through it; any other cell
    picks its own start, among those holding no line, so no line is cut short. Features come about as often as in
    the photo, never in two strips side by side (the running track's lane lines are far apart)."""
    held, c_line = _line_hold(u_line, a, b, lines, size, margin)
    if u_prev is not None:
        held &= ~_line_hold(u_prev, a, b, lines, size, margin)[0]
    starts, lens = _line_free(a, b, lines, size, margin)
    if not len(lens):
        return np.where(held, c_line, a + u_cell * (b - a))      # lines everywhere: every strip carries some
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    t = u_cell * cum[-1]
    k = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(lens) - 1)
    return np.where(held, c_line, starts[k] + (t - cum[k]))


def _ramp(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _weights(t, size, margin):
    """Weight of a cell at offset t (int64 array, position minus the cell's start): 1 inside, smooth fades over
    [-margin, margin] and [size - margin, size + margin]; neighbours' weights sum to one."""
    t = t.astype(np.float64)
    return _ramp((t + margin) / (2.0 * margin)) * _ramp((size + margin - t) / (2.0 * margin))


def _sources(base, i, j, ox, oy, shape, lattice, size, margin, lines=((), ()), offset=(0, 0), size_y=None,
             margin_y=None):
    """Source origins (sx, sy) in the exemplar for cells (i, j) whose world origins are (ox, oy) (int64 arrays).
    `lines` are the exemplar's long lines (x of vertical ones, y of horizontal ones) to keep whole: columns i (rows j)
    share their source x (y) where it holds one (`_keep_lines`). With a two-vector lattice and no lines, a copy may
    start anywhere in the exemplar that keeps the lattice in step, `offset` being where the exemplar's lattice
    lies (`symmetries_for`)."""
    H, W = shape
    size_y = size if size_y is None else size_y
    margin_y = margin if margin_y is None else margin_y
    lo, ly, hi_x, hi_y = margin, margin_y, W - size - margin, H - size_y - margin_y
    vecs = [np.asarray(v, np.float64) for v in lattice]
    if len(vecs) == 2:
        slack = 0.5 * (np.abs(vecs[0]) + np.abs(vecs[1])) + 1.0
    elif len(vecs) == 1:
        slack = 0.5 * np.abs(vecs[0]) + 1.0
    else:
        slack = np.zeros(2)
    if hi_x - lo - 2 * slack[0] < 1 or hi_y - ly - 2 * slack[1] < 1:
        vecs, slack = [], np.zeros(2)          # the exemplar is too small to keep the lattice
    unit = lambda hv: (hv >> _U(11)).astype(np.float64) / float(1 << 53)
    hs = _hash_vals(base, 1, i, j)
    ux, uy = unit(hs), unit(_hash_vals(hs, 2))
    if len(lattice) == 2 and not (lines[0] or lines[1]) and hi_x > lo and hi_y > ly:
        (ax, ay), (bx, by) = [np.asarray(v, np.float64) for v in lattice]
        det = ax * by - bx * ay
        dx = lo + ux * (hi_x - lo) - ox.astype(np.float64) - offset[0]
        dy = ly + uy * (hi_y - ly) - oy.astype(np.float64) - offset[1]
        p0 = np.floor((dx * by - dy * bx) / det)
        q0 = np.floor((dy * ax - dx * ay) / det)
        cands, ok = [], []
        for dp in (-1, 0, 1, 2):
            for dq in (-1, 0, 1, 2):
                p_, q_ = p0 + dp, q0 + dq
                sx = np.round(ox.astype(np.float64) + offset[0] + p_ * ax + q_ * bx)
                sy = np.round(oy.astype(np.float64) + offset[1] + p_ * ay + q_ * by)
                cands.append((sx, sy)); ok.append((sx >= lo) & (sx <= hi_x) & (sy >= ly) & (sy <= hi_y))
        ok = np.stack(ok)
        count = ok.sum(0)                      # pick one of the copies that fit, evenly (each cell on its own)
        k = (_hash_vals(hs, 3) % np.maximum(count, 1).astype(_U)).astype(np.int64)
        sel = ok & (np.cumsum(ok, axis=0) - 1 == k)
        full = (sum(np.where(sel[n], c[0], 0.0) for n, c in enumerate(cands)).astype(np.int64),
                sum(np.where(sel[n], c[1], 0.0) for n, c in enumerate(cands)).astype(np.int64), count > 0)
    else:
        full = None
    ax, bx = lo + slack[0], hi_x - slack[0]
    ay, by = ly + slack[1], hi_y - slack[1]
    cx = _keep_lines(unit(_hash_vals(base, 3, i)), ux, ax, bx, lines[0], size, margin,
                     unit(_hash_vals(base, 3, i - 1))) if lines[0] else ax + ux * (bx - ax)
    cy = _keep_lines(unit(_hash_vals(base, 4, j)), uy, ay, by, lines[1], size_y, margin_y,
                     unit(_hash_vals(base, 4, j - 1))) if lines[1] else ay + uy * (by - ay)
    dx, dy = cx - ox.astype(np.float64) - offset[0], cy - oy.astype(np.float64) - offset[1]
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
    sx = np.clip(np.round(ox.astype(np.float64) + offset[0] + dx), lo, hi_x).astype(np.int64)
    sy = np.clip(np.round(oy.astype(np.float64) + offset[1] + dy), ly, hi_y).astype(np.int64)
    if full is not None:
        sx, sy = np.where(full[2], full[0], sx), np.where(full[2], full[1], sy)
    return sx, sy


def _shift_into(sx, sy, lattice, lo, hi_x, hi_y, lo_y=None):
    """Sources moved by the fewest lattice steps that bring them into [lo, hi_x] x [lo_y, hi_y] (clipped if none)."""
    lo_y = lo if lo_y is None else lo_y
    vecs = [np.asarray(v, np.float64) for v in lattice]
    steps = sorted(((m, n) for m in range(-4, 5) for n in range(-4, 5)), key=lambda t: (abs(t[0]) + abs(t[1]), t))
    ox, oy = sx.astype(np.float64), sy.astype(np.float64)
    rx, ry = np.full(sx.shape, np.nan), np.full(sy.shape, np.nan)
    for m, n in steps:
        cx = np.round(ox + m * vecs[0][0] + n * vecs[1][0])
        cy = np.round(oy + m * vecs[0][1] + n * vecs[1][1])
        ok = np.isnan(rx) & (cx >= lo) & (cx <= hi_x) & (cy >= lo_y) & (cy <= hi_y)
        rx[ok], ry[ok] = cx[ok], cy[ok]
    rx = np.where(np.isnan(rx), np.clip(ox, lo, hi_x), rx)
    ry = np.where(np.isnan(ry), np.clip(oy, lo_y, hi_y), ry)
    return rx.astype(np.int64), ry.astype(np.int64)


def patch_region(ex, seed, x0, y0, w, h, lattice=(), size=160, margin=24, preserve=1.0, height_blend=0.0,
                 level=PATCH_LEVEL, lines=((), ()), seam=False, parts=False, turns=((0, 0, 0),), warp=0.0,
                 joints=None, quilt=False, quilt_lattice=None):
    """(h, w, C) float32: the region [x0, x0 + w) x [y0, y0 + h) of the texture made of exemplar patches.

    `ex` is the exemplar, (H, W, C) float (colour and height stacked). `lattice` comes from `find_lattice`.
    Cells are `size` px, cross-faded over 2 * `margin` px. `preserve` 1 keeps the contrast in the cross-fades
    (Heitz and Neyret's variance-preserving blend: right for unrelated patches); 0 is a plain average (right for
    copies whose joints line up). With `height_blend` > 0 the last channel is taken as height, and in a cross-fade
    the higher surface wins: weights are multiplied by exp((height - highest) / height_blend), so a stone lies on top
    of its neighbour instead of the two showing through each other.

    `lines` keeps long lines of the exemplar whole: (x of vertical lines, y of horizontal lines). For horizontal
    lines, a row whose shared source height holds a line copies from that height in every cell, so the line crosses
    the row without a break; other cells avoid the heights that hold one (`_keep_lines`). Vertical lines are the
    same, transposed: columns of cells, shifted up and down instead of rows shifted sideways. For both, the cells
    form a plain grid.

    With `seam`, also returns (h, w) float32: 1 minus the largest cell weight at each pixel, 0 inside a cell and
    up to 0.75 where four cells cross-fade (where the copies show through each other).  With `parts` (implies
    `seam`), also the copies themselves: (4, h, w, C) float32, the values each of the (up to) four cells around a
    pixel would give it, in a fixed order that depends only on the pixel's world position, and (4, h, w) float32
    their weights in the blend (the height decides too, with `height_blend`), summing to one.

    `turns` (from `symmetries_for`) are the ways a cell's copy may be turned or mirrored; each cell picks one by its
    hash. `warp` > 0 (px) makes the cells' borders wander, so free copies do not meet along straight lines; the
    copies need that much more room in the exemplar.

    `joints` (from `joints_for`) makes the cells whole tiles of a grid: each copy starts on a joint of the photo and
    neighbouring copies meet on the grout (then `size` and `margin` come from it, and lines and warp are unused).

    `quilt` makes neighbouring copies of the plain layout (no `joints`, no warp, no height blend, no `parts`) meet
    along the path where they differ least, not a straight cross-fade (`_quilt_region`); `quilt_lattice` (from
    `second_vector`) keeps the copies that are not chosen to match in step in both directions."""
    seam = seam or parts
    lines = (tuple(lines[0]), tuple(lines[1]))
    if lines[0] and not lines[1]:
        tr = tuple((v[1], v[0]) for v in lattice)
        out = patch_region(np.swapaxes(np.asarray(ex), 0, 1), seed, y0, x0, h, w, tr, size, margin, preserve,
                           height_blend, level, lines=((), lines[0]), seam=seam, parts=parts, quilt=quilt,
                           quilt_lattice=None if quilt_lattice is None else tuple((v[1], v[0]) for v in quilt_lattice))
        if parts:
            return (np.ascontiguousarray(np.swapaxes(out[0], 0, 1)), np.ascontiguousarray(out[1].T),
                    np.ascontiguousarray(np.swapaxes(out[2], 1, 2)), np.ascontiguousarray(np.swapaxes(out[3], 1, 2)))
        if seam:
            return np.ascontiguousarray(np.swapaxes(out[0], 0, 1)), np.ascontiguousarray(out[1].T)
        return np.ascontiguousarray(np.swapaxes(out, 0, 1))
    grid = bool(lines[0]) and bool(lines[1])
    ex = np.asarray(ex, np.float32)
    H, W, C = ex.shape
    sw = sh = size
    rows = joints is not None and joints.get("mode") == "rows"
    turns = tuple(turns) or ((0, 0, 0),)
    gy = 0
    bond = rows and "K" in joints
    if rows:                    # cell rows on the courses' joints, narrow cross-fades there; across as usual
        sh, warp = joints["h"], 0.0
        turns = tuple(t for t in turns if t[0] == 0 or (t[0] == 4 and abs(t[2]) <= 3))  # left-right mirrors keep
        # the courses (when they line up with the photo's own)
        if bond:                # ... and across, borders on each course's vertical joints (a staircase)
            turns, grid, margin = ((0, 0, 0),), True, JOINT_MARGIN + BOND_TOL // 2
            sw = int(np.ceil(joints["K"]))
    elif joints is not None:
        sw, sh, margin, grid, warp, size = joints["w"], joints["h"], joints["margin"], True, 0.0, min(joints["w"], joints["h"])
        joints = joints if joints.get("mode", "grid") == "grid" else None
    my = joints["margin"] if rows else margin
    if 2 * margin > sw or 2 * my > sh or sw + 2 * margin > W or sh + 2 * my > H:
        raise ValueError("patch size and margin do not fit the exemplar")
    if lines[0] or lines[1]:
        turns, warp = ((0, 0, 0),), 0.0
    pad = int(np.ceil(warp))
    if max(sw, sh) + 2 * (margin + pad) > min(H, W):
        pad, warp = 0, 0.0
    views = [(_turn(ex, t), (dx_, dy_)) for t, dx_, dy_ in turns]
    base = _base(seed, level)
    if quilt and joints is None and not rows and warp <= 0 and not parts:
        wide = int(QUILT_BAND * min(sw, sh))
        if max(sw, sh) + 2 * (wide + pad) <= min(H, W) - 2:
            margin = my = max(margin, wide)
        out, wq = _quilt_region(views, base, lattice, lines, sw, sh, margin, my, grid, x0, y0, w, h, (H, W), pad, C,
                                quilt_lattice)
        return (out, (1.0 - wq).astype(np.float32)) if seam else out
    mean = ex.reshape(-1, C).mean(0)
    ys = np.int64(y0) + np.arange(h, dtype=np.int64)
    xs = np.int64(x0) + np.arange(w, dtype=np.int64)
    acc = np.zeros((h, w, C), np.float64)
    w2 = np.zeros((h, w), np.float64)
    wmax = np.zeros((h, w), np.float64)
    want_parts, parts = parts, []
    pv, pw = [], []
    if warp > 0:                                                # where the cells' borders are drawn
        wdx, wdy = _warp(base, xs, ys, max(size // 2, 1), warp)
        xw, yw = xs[None, :] + wdx, ys[:, None] + wdy
        j_lo = np.floor((yw - margin) / sh).astype(np.int64)
    else:
        xw, yw = xs[None, :], ys[:, None]
        j_lo = np.floor_divide(yw - gy - my, sh)
    if bond:
        L, st, K, e0, ky = joints["length"], joints["stagger"], joints["K"], joints["e0"], joints["ky"]
        jr = np.floor_divide(ys, sh)
        course = jr * ky + np.clip(np.floor((ys - jr * sh) / joints["ty"]).astype(np.int64), 0, ky - 1)
        shear = e0 + np.mod(st * course.astype(np.float64), L)            # (h,) where course's joints start
        xw = xs[None, :] - shear[:, None]
    for dj in (0, 1):
        j = j_lo + dj                                          # (h, 1), or (h, w) with warp
        wy = _weights(yw - gy - j * sh, sh, my)
        shift = np.zeros_like(j) if grid else (_hash_vals(base, 0, j) % _U(sw)).astype(np.int64)
        if bond:
            i_lo = np.floor((xw - margin) / K).astype(np.int64)
        else:
            i_lo = np.floor((xw - shift - margin) / sw).astype(np.int64) if warp > 0 else \
                np.floor_divide(xw - shift - margin, sw)      # (h, w)
        for di in (0, 1):
            i = i_lo + di
            if bond:
                wx = _weights(xw - i * K, K, margin)
                # the cell's border in its top course; the copy is one translation from there
                ox = np.floor(e0 + np.mod(st * (np.broadcast_to(j, i.shape) * ky).astype(np.float64), L)
                              + i * K + 0.5).astype(np.int64)
            else:
                ox = i * sw + shift
                wx = _weights(xw - ox, sw, margin)
            wt = wy * wx
            if not wt.any():
                if want_parts:
                    pv.append(np.zeros((h, w, C), np.float32)); pw.append(np.zeros((h, w), np.float64))
                continue
            np.maximum(wmax, wt, out=wmax)
            jj = np.broadcast_to(j, i.shape)
            oy = jj * sh + gy
            pick = (_hash_vals(base, 5, i, jj) % _U(len(views))).astype(np.int64) if len(views) > 1 else None
            vals = np.empty((h, w, C), np.float32)
            if bond:
                sx0, sy0 = _bond_sources(base, i, jj, joints, W, margin)
            elif rows:
                sx0, sy0 = _course_sources(base, i, jj, ox, joints, W, sw, margin)
            elif joints is not None:
                sx0, sy0 = _joint_sources(base, i, jj, joints, (H, W))
            else:
                sx0, sy0 = _sources(base, i, jj, ox, oy, (H, W), lattice, sw, margin + pad, lines, size_y=sh,
                                    margin_y=my + pad)
            for n, (exv, off) in enumerate(views):
                m = None if pick is None else pick == n
                if m is not None and not m.any():
                    continue
                Hv, Wv = exv.shape[:2]
                if n == 0:
                    sx, sy = sx0, sy0
                elif rows:              # mirrored left to right: same courses, the bond put in step by `off`
                    L, lo, hi = joints["length"], margin, Wv - sw - margin
                    sx = (sx0 + off[0]).astype(np.float64)
                    sx = np.where(sx < lo, sx + np.ceil((lo - sx) / L) * L, sx)
                    sx = np.where(sx > hi, sx - np.ceil((sx - hi) / L) * L, sx)
                    sx, sy = np.clip(np.round(sx), lo, hi).astype(np.int64), sy0
                elif joints is not None:
                    sx, sy = _shift_into(sx0 + off[0], sy0 + off[1], lattice, margin, Wv - sw - margin, Hv - sh - margin)
                else:   # the turned photo is the photo shifted by `off` (on the same lattice): stay in step with the
                    # unturned copy's source by a few lattice steps, so a lattice measured a little off cannot drift
                    sx, sy = _sources(base, i, jj, sx0, sy0, (Hv, Wv), lattice, sw, margin + pad, lines, off,
                                      size_y=sh, margin_y=my + pad)
                px = np.clip(sx + (xs[None, :] - ox), 0, Wv - 1)
                py = np.clip(sy + (ys[:, None] - oy), 0, Hv - 1)
                if m is None:
                    vals = exv[py, px]
                else:
                    vals[m] = exv[py[m], px[m]]
            if want_parts:
                pv.append(np.where(wt[..., None] > 0, vals, 0.0).astype(np.float32)); pw.append(wt)  # zero where unused:
                # whether a cell is used anywhere in the region must not change a pixel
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
        out = np.clip(num / np.maximum(den, 1e-30)[..., None], 0.0, 1.0).astype(np.float32)
        if want_parts:
            pw = [np.where(wt > 0, wt * np.exp(np.minimum(v[..., -1] - top, 0.0) / height_blend), 0.0) / np.maximum(den, 1e-30)
                  for wt, v in zip(pw, pv)]
    else:
        out = mean + acc / np.power(np.maximum(w2, 1e-12), 0.5 * preserve)[..., None]
        out = np.clip(out, 0.0, 1.0).astype(np.float32)
    if want_parts:
        return out, (1.0 - wmax).astype(np.float32), np.stack(pv).astype(np.float32), np.stack(pw).astype(np.float32)
    return (out, (1.0 - wmax).astype(np.float32)) if seam else out


QUILT_FEATHER = 2.0        # px either side of a min-cost seam over which the two copies cross-fade
QUILT_TOL = 0.1            # a quilted cell between fixed neighbours takes (by hash) one of the photo's positions whose
                           # overlap with them is within this of the best match ...
QUILT_STEP = 2.0           # px a matched copy may be out of step with a two-vector lattice
QUILT_AWAY = 24            # ... at least this far (px) from just continuing one of them (that would repeat the photo)
QUILT_BAND = 0.25          # quilted cells overlap by this fraction of their size either side (room to go round a stone)


def _cost(a, b):
    """Where two copies differ, smoothed over 5 px so a seam does not slip through a gap in a stone."""
    e = ((a - b) ** 2).sum(-1)
    return _blur(e, 1.5) if min(e.shape) > 8 else e


SECOND_REL = 0.75          # a second lattice vector for quilting: its correlation at least this fraction of the first's
SECOND_MIN = 0.3           # ... and at least this


def second_vector(rgb, v):
    """A second lattice vector beside the one `find_lattice` found, by a laxer test (only for copies that meet on
    min-cost seams, which choose them anyway): the strongest autocorrelation peak off the line of v, within a third
    of the photo and off v's line by half its length, as strong as SECOND_REL of v's own. Herringbone's diagonal repeat fails find_lattice's stricter
    tests; with it the copies stay in step in both directions. None if there is none."""
    g = luminance(np.asarray(rgb, np.float32)).astype(np.float64)
    e = _blur(g - _blur(g, 24.0), LATTICE_BLUR)
    H, W = e.shape
    ac = autocorr2d(e)
    v = np.asarray(v, np.float64)
    at = lambda d: ac[int(round(d[1])) + H - 1, int(round(d[0])) + W - 1]
    ref = float(at(v))
    dy, dx = np.mgrid[-(H - 1):H, -(W - 1):W]
    n = np.array([-v[1], v[0]]) / np.hypot(*v)
    perp = np.abs(dx * n[0] + dy * n[1])
    lim = min(H, W) / 3.0
    ok = (perp >= max(LATTICE_MIN_LEN, 0.5 * np.hypot(*v))) & (np.hypot(dx, dy) <= lim) \
        & ((dy > 0) | ((dy == 0) & (dx > 0)))      # off v's line by half its length: not the grain along it
    if not ok.any():
        return None
    k = np.argmax(np.where(ok, ac, -np.inf))
    best = float(ac.flat[k])
    if best < max(SECOND_MIN, SECOND_REL * ref):
        return None
    w = np.array([dx.flat[k], dy.flat[k]], np.float64)
    m = np.round(w @ v / (v @ v))                          # the shortest such vector
    return tuple(float(c) for c in (w - m * v))


QUILT_STEP_MAX = 16        # px a seam may move sideways between rows (paying for each px it runs along), so it
                           # can follow a joint that turns across it


def _dp_path(E, start=None, end=None, k=QUILT_STEP_MAX):
    """Index into each row of cost E (n, m) of the cheapest path from the first row to the last (optionally
    starting and ending at given columns). Between rows it may move up to k columns, paying the cost of the
    columns it runs along in the row it leaves. Ties go to the smaller move, then the lower index."""
    n, m = E.shape
    E = E.astype(np.float64)
    M = E[0].copy()
    if start is not None:
        M = np.where(np.arange(m) == start, M, np.inf)
    back = np.zeros((n, m), np.int64)
    cols = np.arange(m)
    k = max(1, min(int(k), m - 1))
    order = sorted(range(-k, k + 1), key=lambda d: (abs(d), d))
    for r in range(1, n):
        C = np.concatenate([[0.0], np.cumsum(E[r - 1])])        # C[x] = sum of E[r-1, :x]
        best = np.full(m, np.inf)
        arg = np.zeros(m, np.int64)
        for d in order:                    # from column x + d of the row above
            src = cols + d
            ok = (src >= 0) & (src < m)
            s_ = np.clip(src, 0, m - 1)
            lo, hi = np.minimum(s_, cols), np.maximum(s_, cols)
            run = C[hi + 1] - C[lo] - E[r - 1, s_]                # the columns run along, beyond the one left
            v = np.where(ok, M[s_] + run, np.inf)
            better = v < best
            best = np.where(better, v, best)
            arg = np.where(better, d, arg)
        back[r] = arg
        M = E[r] + best
    c = int(np.argmin(M)) if end is None else int(end)
    path = np.empty(n, np.int64)
    path[-1] = c
    for r in range(n - 1, 0, -1):
        c = c + back[r, c]
        path[r - 1] = c
    return path


def _quilt_region(views, base, lattice, lines, sw, sh, margin, my, grid, x0, y0, w, h, shape, pad, C, anchor=None):
    """The plain layout of `patch_region` (rows of cells, shifted per row), but neighbouring copies meet along the
    path where they differ least (image quilting's minimum-error cut) instead of a straight cross-fade, so a seam
    runs along a joint or through grout rather than through a brick or a tile.

    Each seam is found over its whole length, which depends only on the two copies, never on the region asked
    for: a vertical seam over its row's height, a horizontal one in pieces `sw` long whose ends sit at the
    cheapest point of the band there. So regions made apart still agree exactly. `anchor` (two lattice vectors)
    replaces `lattice` for the cells that keep their hashed source, so those stay in step in both directions."""
    H, W = shape
    match = not (lines[0] or lines[1]) and (anchor is not None or len(lattice) < 2)
    lattice = anchor if anchor is not None else lattice
    f = QUILT_FEATHER
    cf = int(np.ceil(f))
    one = lambda v: np.array([v], np.int64)
    shift = lambda j: 0 if grid else int(_hash_vals(base, 0, one(j))[0] % _U(sw))
    phase = lambda j: int(_hash_vals(base, 6, one(j))[0] % _U(sw))
    cache, vcache, ecache = {}, {}, {}

    def cand(i, j, k):          # the k-th source cell (i, j) may take (k = 0: the one the plain layout gives it)
        b = base if k == 0 else _hash_vals(base, 7, one(k))[0]
        ia, ja = one(i), one(j)
        ox, oy = i * sw + shift(j), j * sh
        sx, sy = _sources(b, ia, ja, one(ox), one(oy), (H, W), lattice, sw, margin + pad, lines, size_y=sh,
                          margin_y=my + pad)
        n = int(_hash_vals(b, 5, ia, ja)[0] % _U(len(views))) if len(views) > 1 else 0
        exv, off = views[n]
        if n:
            sx, sy = _sources(b, ia, ja, sx, sy, exv.shape[:2], lattice, sw, margin + pad, lines, off,
                              size_y=sh, margin_y=my + pad)
        return (exv, int(sx[0]), int(sy[0]), ox, oy)

    exs = views[0][0]
    spec = {}

    def spectra():              # the photo's channels and its sum of squares, in Fourier space (once)
        if not spec:
            e = exs.astype(np.float64)
            spec["c"] = [np.fft.rfft2(e[..., c]) for c in range(C)]
            spec["s2"] = np.fft.rfft2((e * e).sum(-1))
        return spec

    def src(i, j):
        """Cells of even rows and even columns keep their hashed source. The others, in a fixed order (odd columns
        of even rows, then odd rows), search the photo for where their overlap with the neighbours already fixed
        (left and right; for odd rows also the rows above and below) matches best, and take one of the near-best
        positions by hash. Each choice depends on a bounded set of cells, so regions made apart agree."""
        if (i, j) in cache:
            return cache[(i, j)]
        if (j % 2 == 0 and i % 2 == 0) or not match:     # long lines: each row (column) of cells shares its source
            # height (x) to keep them whole; a photo's own two-vector lattice already keeps every copy in step, and
            # matching would favour its plainest parts (climbing_wall's holds): only the seams are chosen
            cache[(i, j)] = cand(i, j, 0)
            return cache[(i, j)]
        ox, oy = i * sw + shift(j), j * sh
        X = np.arange(ox - margin, ox + sw + margin, dtype=np.int64)
        Y = np.arange(oy - my, oy + sh + my, dtype=np.int64)
        th, tw = len(Y), len(X)
        T = np.zeros((th, tw, C))
        M = np.zeros((th, tw))
        conts = []
        if i % 2:
            for nb, x in ((i - 1, ox), (i + 1, ox + sw)):
                cx = slice(x - margin - X[0], x + margin - X[0])
                T[:, cx] = vals(nb, j, X[cx], Y)
                M[:, cx] = 1.0
                c = src(nb, j)
                conts.append((c[1] - c[3], c[2] - c[4]))
        if j % 2:
            for nj, y in ((j - 1, oy), (j + 1, oy + sh)):
                cy = slice(y - my - Y[0], y + my - Y[0])
                T[cy] = row(nj, X, Y[cy])[0]
                M[cy] = 1.0
                s_ = shift(nj)
                for ii in range(int((X[0] - s_ - margin) // sw), int((X[-1] - s_ + margin) // sw) + 1):
                    c = src(ii, nj)
                    conts.append((c[1] - c[3], c[2] - c[4]))
        sp = spectra()
        Kp = np.zeros((H, W))
        Kp[:th, :tw] = M
        acc = sp["s2"] * np.conj(np.fft.rfft2(Kp))
        for c in range(C):
            Kp[:th, :tw] = M * T[..., c]
            acc -= 2.0 * sp["c"][c] * np.conj(np.fft.rfft2(Kp))
        ssd = np.fft.irfft2(acc, s=(H, W))[:H - th + 1, :W - tw + 1] + float((M[..., None] * T * T).sum())
        # the squared difference at each top-left corner in the photo
        ok = np.ones(ssd.shape, bool)
        if len(lattice) == 2:   # in step with the lattice, as the cells that keep their hashed source are
            (ax, ay), (bx, by) = [np.asarray(v, np.float64) for v in lattice]
            det = ax * by - bx * ay
            cy_, cx_ = np.mgrid[0:ssd.shape[0], 0:ssd.shape[1]]
            dx_ = (cx_ + margin - ox).astype(np.float64)
            dy_ = (cy_ + my - oy).astype(np.float64)
            p_, q_ = (dx_ * by - dy_ * bx) / det, (dy_ * ax - dx_ * ay) / det
            p_, q_ = p_ - np.round(p_), q_ - np.round(q_)
            ok = np.hypot(p_ * ax + q_ * bx, p_ * ay + q_ * by) <= QUILT_STEP
        for dx, dy in conts:    # the corner where this copy would just continue a neighbour's
            px, py = dx + ox - margin, dy + oy - my
            ok[max(0, py - QUILT_AWAY):max(0, py + QUILT_AWAY + 1), max(0, px - QUILT_AWAY):max(0, px + QUILT_AWAY + 1)] = False
        if not ok.any():
            ok[:] = True
        lo = ssd[ok].min()
        good = ok & (ssd <= lo + QUILT_TOL * max(lo, 0.0) + 1e-9)
        flat = np.flatnonzero(good)
        k = int(_hash_vals(base, 8, one(i), one(j))[0] % _U(len(flat)))
        py, px = divmod(int(flat[k]), ssd.shape[1])
        cache[(i, j)] = (exs, px + margin, py + my, ox, oy)
        return cache[(i, j)]

    def vals(i, j, X, Y):
        return sample(src(i, j), X, Y)

    def sample(c, X, Y):
        exv, sx, sy, ox, oy = c
        px = np.clip(sx + X - ox, 0, exv.shape[1] - 1)
        py = np.clip(sy + Y - oy, 0, exv.shape[0] - 1)
        return exv[py[:, None], px[None, :]].astype(np.float64)

    def vseam(i, j):            # x of the seam between cells i - 1 and i of row j, for y in [j sh - my, (j + 1) sh + my)
        if (i, j) not in vcache:
            ox = i * sw + shift(j)
            X = np.arange(ox - margin + cf, ox + margin - cf, dtype=np.int64)
            Y = np.arange(j * sh - my, (j + 1) * sh + my, dtype=np.int64)
            E = _cost(vals(i - 1, j, X, Y), vals(i, j, X, Y))
            vcache[(i, j)] = X[0] + _dp_path(E)
        return vcache[(i, j)]

    def row(j, X, Y):           # row j alone, its cells meeting on their seams; Y within its band
        s = shift(j)
        out = np.zeros((len(Y), len(X), C))
        yi = Y - (j * sh - my)
        top = np.zeros((len(Y), len(X)))
        for i in range(int((X.min() - s - margin) // sw), int((X.max() - s + margin) // sw) + 1):
            wl = _ramp((X[None, :] - vseam(i, j)[yi][:, None] + f) / (2 * f))
            wr = 1.0 - _ramp((X[None, :] - vseam(i + 1, j)[yi][:, None] + f) / (2 * f))
            wt = wl * wr
            if wt.any():
                out += wt[..., None] * vals(i, j, X, Y)
                np.maximum(top, wt, out=top)
        return out, top

    def band(j):
        return np.arange(j * sh - my + cf, j * sh + my - cf, dtype=np.int64)

    def hend(j, k):             # where the seam between rows j - 1 and j crosses x = phase + k sw
        if (j, k) not in ecache:
            x = phase(j) + k * sw
            X, Y = np.arange(x - 2, x + 3, dtype=np.int64), band(j)
            E = ((row(j - 1, X, Y)[0] - row(j, X, Y)[0]) ** 2).sum(-1).sum(1)
            ecache[(j, k)] = int(np.argmin(E))
        return ecache[(j, k)]

    def hseam(j, X):            # y of the seam between rows j - 1 and j, at each x of X
        Y, ph = band(j), phase(j)
        ys = np.empty(len(X), np.int64)
        for k in range(int((X.min() - ph) // sw), int((X.max() - ph) // sw) + 1):
            a = ph + k * sw
            Xs = np.arange(a, a + sw + 1, dtype=np.int64)
            E = _cost(row(j - 1, Xs, Y)[0], row(j, Xs, Y)[0])
            path = Y[0] + _dp_path(E.T, hend(j, k), hend(j, k + 1))
            sel = (X >= a) & (X <= a + sw)
            ys[sel] = path[X[sel] - a]
        return ys

    X = np.int64(x0) + np.arange(w, dtype=np.int64)
    Yr = np.int64(y0) + np.arange(h, dtype=np.int64)
    out = np.zeros((h, w, C))
    wmax = np.zeros((h, w))
    j_lo, j_hi = int((y0 - my) // sh), int((y0 + h - 1 + my) // sh)
    seams = {j: hseam(j, X) for j in range(j_lo, j_hi + 2)}
    for j in range(j_lo, j_hi + 1):
        sel = (Yr >= j * sh - my) & (Yr < (j + 1) * sh + my)
        if not sel.any():
            continue
        Y = Yr[sel]
        wt = _ramp((Y[:, None] - seams[j][None, :] + f) / (2 * f)) * \
            (1.0 - _ramp((Y[:, None] - seams[j + 1][None, :] + f) / (2 * f)))
        if not wt.any():
            continue
        v, top = row(j, X, Y)
        out[sel] += wt[..., None] * v
        wmax[sel] = np.maximum(wmax[sel], wt * top)
    return np.clip(out, 0.0, 1.0).astype(np.float32), wmax


def cell_size(lattice, shape):
    """Cell size and margin: twice the longest lattice vector (128 to 256 px) for a regular texture, 192 px for an
    irregular one, at most two thirds of the photo; the margin is a sixth of the cell."""
    size = int(np.clip(2 * max(np.hypot(*v) for v in lattice), 128, 256)) if lattice else 192
    size = min(size, (min(shape) * 2) // 3)
    return size, size // 6


def extend(rgb, height, seed, x0, y0, w, h, lattice=None, size=0, lines=None):
    """Colour and height, (h, w, 4) float32 in [0, 1], of the region [x0, x0 + w) x [y0, y0 + h) of the texture
    extended from a photo `rgb` (H, W, 3) float in [0, 1] and its height (H, W) in [0, 1], with this module's
    settings: copies along `lattice_for(rgb)` (or the given lattice) with a plain cross-fade, or free copies in which
    the higher surface wins; the height's slow swells removed (a quarter of a cell), and the colour's slowest ones
    (half a cell: uneven light). Long lines the lattice does not line up are kept whole (`layout_for`). Copies are
    turned or mirrored where the photo allows (`symmetries_for`), and free copies meet along wandering borders."""
    rgb = np.asarray(rgb, np.float32)
    if lattice is None and lines is None:
        lat, lines = layout_for(rgb)
    else:
        lat = lattice_for(rgb) if lattice is None else lattice
        lines = lines_for(rgb, lat) if lines is None else lines
    size, margin = (size, size // 6) if size else cell_size(lat, rgb.shape[:2])
    eh = flatten_height(height, size / 4)
    turns = symmetries_for(rgb, eh, lat, lines)
    joints = joints_for(rgb, lat, lines, target=size)
    # uneven light across the photo: copies from its bright and dark parts would show as blocks
    rgb = np.stack([flatten_height(rgb[..., c], size / 2) for c in range(3)], axis=2).clip(0.0, 1.0)
    return patch_region(np.concatenate([rgb, eh[..., None]], axis=2), seed, x0, y0, w, h, lattice=lat, size=size,
                        margin=margin, preserve=0.0 if lat else 1.0, height_blend=0.0 if lat else HEIGHT_BLEND,
                        lines=lines, turns=turns, warp=0.0 if (lat or lines[0] or lines[1]) else WARP * margin,
                        joints=joints)
