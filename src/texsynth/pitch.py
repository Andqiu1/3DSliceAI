"""Estimate the pitch (cell size) of regular structure in a texture: brick courses, tiles, planks, setts.

The method is the "comb" from docs/next-steps.md, section 1, with two additions found by testing it:

1. Edge energy (|d/dx| for vertical edges, |d/dy| for horizontal ones) is autocorrelated along each axis, line by
   line, and averaged over the other axis.  Per-line autocorrelation matters: for running bond the vertical joints
   of neighbouring courses are half a brick apart, but each course on its own repeats every brick.
2. For each candidate pitch p, comb(p) = mean(ac[p], ac[2p], ac[3p]) - mean(ac[p/2], ac[3p/2], ac[5p/2]).  A pitch
   and its multiples score almost the same (a perfect grid gives 0.97 at p, 2p, 3p ...), so the raw maximum often
   returns 3x or 5x the true pitch.  We take the SMALLEST local maximum within REL of the best score.
3. The pitch is refined from the positions of the first autocorrelation peaks (median of lag_k / k).
4. Reliability: the estimate is repeated on each half of the image; the pitch counts as found only if the two
   halves agree with the whole.
5. Brick length, course by course: when one axis has courses (rows of bricks, tiles, planks) but the other has no
   strong pitch, the edge profile along each course is averaged over the course's own rows first and only then
   autocorrelated (`course_pitch`).  Single pixel lines are too noisy for hand-made or speckled bricks
   (factory_brick, brick_wall_12, grey_roof_tiles), and without the brick length there is no stagger.
6. Joint contrast: a lattice means thin lines (joints) between flatter cells, so the edge energy folded with the
   pitch must peak well above its mean.  Fine weaves (denim, hessian) repeat every 3-7 px, below LO, and the comb
   then finds a multiple of that whose folded profile is nearly flat; such an axis is dropped (`joint_contrast`).

Numpy only.  Pitches from 12 px up to the image size / 3.5 can be found.
"""
import numpy as np

LO = 12                 # smallest pitch searched (px)
REL = 0.70              # accept the smallest local maximum scoring at least this fraction of the best
                        # (0.85 missed whitewashed_brick: its 37 px course height scored 0.78 of its 256 px multiple)
STRONG = 0.08           # comb score above which a consistent pitch is called strong
WEAK = 0.02             # below this a pitch is noise: on 152 exemplars nearly every score under 0.02 was spurious
MIN_REPEATS = 3.5       # a pitch must repeat at least this often across the image
AGREE = 0.08            # halves must agree with the whole within this log ratio (about 8%)
C_STRONG = 0.15         # course_pitch scores (higher than whole-image scores, the course average removes noise)
C_WEAK = 0.05
MIN_CONTRAST = 0.30     # joint contrast below this is a weave or grain, not joints: on 152 exemplars fabrics and
                        # veneers scored 0.02-0.21 (hessian 0.19-0.21), brick, tile, plank and roof joints 0.38-8


def luminance(rgb):
    """(H, W, 3) float array -> (H, W) luminance."""
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def edge_energy(lum):
    """(vertical-edge energy, horizontal-edge energy), each (H, W)."""
    gy, gx = np.gradient(lum.astype(np.float64))
    return np.abs(gx), np.abs(gy)


def axis_profile(e, axis, maxlag):
    """Autocorrelation along `axis` (lags 0..maxlag), per line, averaged over the other axis, normalised to 1 at 0.

    Linear (not circular) and divided by the overlap, so it does not depend on the image tiling."""
    x = e - e.mean(axis=axis, keepdims=True)
    n = x.shape[axis]
    f = np.fft.rfft(x, n=2 * n, axis=axis)
    ac = np.fft.irfft(f * np.conj(f), n=2 * n, axis=axis)
    ac = np.take(ac, np.arange(maxlag + 1), axis=axis).mean(axis=1 - axis)
    ac = ac / (n - np.arange(maxlag + 1))
    return ac / ac[0]


def comb_curve(ac, lo=LO, hi=None, need_peak=False):
    """Candidate pitches and their comb scores.  With `need_peak`, a pitch must also repeat at p itself."""
    m = len(ac) - 1
    hi = m // 2 if hi is None else hi
    ps = np.arange(lo, hi + 1)

    def at(k):
        i = np.rint(k).astype(int)
        return np.where(i <= m, ac[np.minimum(i, m)], np.nan)

    pos = np.nanmean(np.stack([at(ps), at(2 * ps), at(3 * ps)]), axis=0)
    neg = np.nanmean(np.stack([at(ps / 2), at(3 * ps / 2), at(5 * ps / 2)]), axis=0)
    sc = pos - neg
    if need_peak:
        # Half the true pitch also scores well, through its 2p term (factory_brick's 190 px bricks gave 95 px, and at
        # 95 px a half-brick stagger is a whole cell, so the bricks came out stacked).  Used course by course only:
        # over whole images the old rule is kept, the pitches it gives were checked on all exemplars.
        a1, a2 = at(ps), at(2 * ps)
        sc[~((a1 > 0) & ~(a1 < 0.5 * a2))] = np.nan
    return ps, sc


def pick(ps, sc, rel=REL):
    """Index of the smallest local maximum scoring at least rel * best, or None."""
    best = np.nanmax(sc)
    if not best > 0:
        return None
    for i in np.nonzero(sc >= rel * best)[0]:
        w = max(2, int(0.05 * ps[i]))
        if sc[i] >= np.nanmax(sc[max(0, i - w):i + w + 1]):
            return int(i)
    return None


def refine(ac, p, kmax=4):
    """Sub-pixel pitch from the first autocorrelation peaks near k * p."""
    m = len(ac) - 1
    est = []
    for k in range(1, kmax + 1):
        c = k * p
        if c + 0.1 * p > m:
            break
        r = max(2, int(0.08 * p))
        a, b = max(1, int(round(c)) - r), min(m, int(round(c)) + r)
        j = a + int(np.argmax(ac[a:b + 1]))
        est.append(j / k)
    return float(np.median(est)) if est else float(p)


def pitch_of(e, axis, maxlag):
    """(pitch or None, comb score) for edge energy `e` along `axis`."""
    ac = axis_profile(e, axis, maxlag)
    ps, sc = comb_curve(ac, hi=int(e.shape[axis] / MIN_REPEATS))
    i = pick(ps, sc)
    if i is None:
        return None, 0.0
    return refine(ac, float(ps[i])), float(sc[i])


def phase_of(profile, p):
    """Position (px, modulo p) where a 1D profile peaks when folded with period p."""
    nb = max(8, int(round(p)))
    i = np.arange(len(profile))
    b = (((i % p) / p) * nb).astype(int) % nb
    f = np.bincount(b, weights=profile, minlength=nb) / np.maximum(np.bincount(b, minlength=nb), 1)
    f = np.convolve(np.r_[f[-2:], f, f[:2]], np.ones(5) / 5, "valid")
    return float((np.argmax(f) + 0.5) * p / nb)


def band_profiles(e, pv, phase_v, lo=0.2, hi=0.8):
    """Mean of `e` over the middle rows (fraction lo..hi of the band) of each band of rows; bands repeat every `pv`
    px along axis 0 starting at `phase_v`.  Returns (bands, profiles along axis 1)."""
    rows = np.arange(e.shape[0])
    band = np.floor((rows - phase_v) / pv).astype(int)
    frac = ((rows - phase_v) % pv) / pv
    ks, out = [], []
    for k in np.unique(band):
        sel = (band == k) & (frac > lo) & (frac < hi)
        if sel.sum() >= 3:
            ks.append(int(k)); out.append(e[sel].mean(axis=0))
    return ks, np.array(out)


def _pitch_of_profiles(P):
    n = P.shape[1]
    ac = axis_profile(P, 1, int(0.6 * n))
    ps, sc = comb_curve(ac, hi=int(n / MIN_REPEATS), need_peak=True)
    if np.all(np.isnan(sc)):
        return None, 0.0
    i = pick(ps, sc)
    return (None, 0.0) if i is None else (refine(ac, float(ps[i])), float(sc[i]))


def course_edges(lum, pv, phase_v):
    """Edge profile along axis 1 of each band of rows: the band's luminance is averaged over its middle rows FIRST,
    then differentiated.  Averaging first cancels speckle on the bricks (brick_wall_12's bright grains swamp its
    thin head joints in |d/dx|) while the joints, straight across the band, stay.  Returns (bands, profiles)."""
    ks, L = band_profiles(lum, pv, phase_v)
    return ks, (np.abs(np.gradient(L, axis=1)) if len(L) else L)


def course_pitch(lum, pv, phase_v):
    """Pitch along axis 1 of the cells inside bands of rows (bands along axis 0, every `pv` px from `phase_v`).

    Each band's edge profile (`course_edges`) is autocorrelated; the autocorrelations are averaged.
    Returns (pitch or None, score, consistent): consistent if the first and second half of the bands agree."""
    _, P = course_edges(lum, pv, phase_v)
    if len(P) < 4:
        return None, 0.0, False
    p, s = _pitch_of_profiles(P)
    if p is None:
        return None, 0.0, False
    halves = [_pitch_of_profiles(P[: len(P) // 2])[0], _pitch_of_profiles(P[len(P) // 2:])[0]]
    ok = all(q is not None and abs(np.log(q / p)) < AGREE for q in halves)
    return p, s, bool(ok)


def joint_contrast(profile, p):
    """(max - min) / mean of a 1D edge profile folded with period p: how strongly the edges gather on the joints."""
    nb = max(8, int(round(p)))
    i = np.arange(len(profile))
    b = (((i % p) / p) * nb).astype(int) % nb
    f = np.bincount(b, weights=profile, minlength=nb) / np.maximum(np.bincount(b, minlength=nb), 1)
    return float((f.max() - f.min()) / max(f.mean(), 1e-12))


def estimate(rgb):
    """Pitch of regular structure along x and y in an (H, W, 3) float image in [0, 1].

    Returns {"x": {...}, "y": {...}}; each axis has
      pitch      px between repeats (None if no candidate), the spacing of vertical lines for x, horizontal for y
      score      comb score of the whole image
      consistent True if the two halves of the image give the same pitch
      kind       "strong" (consistent, score >= STRONG), "weak" (consistent, score >= WEAK), "none"
      phase      position of the lines modulo the pitch (for drawing), None if no pitch
      method     "image" (whole-image comb) or "course" (course by course, see `course_pitch`)
      contrast   joint contrast of the folded edge profile; below MIN_CONTRAST the axis is set to "none"
    """
    lum = luminance(rgb)
    ex, ey = edge_energy(lum)
    h, w = lum.shape
    out = {}
    for name, e, axis, n in (("x", ex, 1, w), ("y", ey, 0, h)):
        maxlag = int(0.6 * n)
        p, s = pitch_of(e, axis, maxlag)
        half = (slice(None, (h if axis == 1 else w) // 2), slice((h if axis == 1 else w) // 2, None))
        halves = [pitch_of(e[a] if axis == 1 else e[:, a], axis, maxlag)[0] for a in half]
        ok = p is not None and all(q is not None and abs(np.log(q / p)) < AGREE for q in halves)
        out[name] = dict(pitch=p, score=s, consistent=bool(ok), kind="none", phase=None, method="image", contrast=None)
        if p is not None and ok and s >= WEAK:
            out[name]["kind"] = "strong" if s >= STRONG else "weak"

    def profile_x():
        """Vertical-edge profile along x, from the middle of the courses if y has courses."""
        py = out["y"]
        if py["kind"] != "none" and py["phase"] is not None:
            f = ((np.arange(h) - py["phase"]) % py["pitch"]) / py["pitch"]
            return ex[(f > 0.25) & (f < 0.75)].mean(axis=0)
        return ex.mean(axis=0)

    def profile_y():
        px = out["x"]
        if px["kind"] != "none" and px["phase"] is not None:
            f = ((np.arange(w) - px["phase"]) % px["pitch"]) / px["pitch"]
            return ey[:, (f > 0.25) & (f < 0.75)].mean(axis=1)
        return ey.mean(axis=1)

    def phases():
        # along y over all columns; along x inside one course (between horizontal joints) if y is periodic
        for a in "xy":
            out[a]["phase"] = None
        if out["y"]["kind"] != "none":
            out["y"]["phase"] = phase_of(ey.mean(axis=1), out["y"]["pitch"])
        if out["x"]["kind"] != "none":
            out["x"]["phase"] = phase_of(profile_x(), out["x"]["pitch"])

    phases()
    # brick length course by course, where the whole-image comb found no strong pitch but the other axis has courses
    for u, v, l_ in (("x", "y", lum), ("y", "x", lum.T)):
        if out[u]["kind"] != "strong" and out[v]["kind"] != "none" and out[v]["phase"] is not None:
            p, s, ok = course_pitch(l_, out[v]["pitch"], out[v]["phase"])
            kind = "strong" if s >= C_STRONG else "weak" if s >= C_WEAK else "none"
            if p is not None and ok and kind != "none" and (out[u]["kind"] == "none" or kind == "strong"):
                out[u] = dict(pitch=p, score=s, consistent=True, kind=kind, phase=None, method="course", contrast=None)
    phases()
    # joint contrast: drop axes whose folded edge profile is nearly flat (weaves, grain).  Inside courses each
    # course is folded on its own (in running bond the courses' joints sit at different places), else the whole line.
    def contrast(u):
        v = "y" if u == "x" else "x"
        e = ex if u == "x" else ey.T
        if out[v]["kind"] != "none" and out[v]["phase"] is not None:
            _, P = band_profiles(e, out[v]["pitch"], out[v]["phase"])
            if len(P):
                return float(np.median([joint_contrast(b, out[u]["pitch"]) for b in P]))
        return joint_contrast(e.mean(axis=0), out[u]["pitch"])

    for _ in range(2):                       # again after a drop: the other axis is then folded over whole lines
        dropped = False
        for a in "xy":
            if out[a]["kind"] != "none":
                out[a]["contrast"] = contrast(a)
        for a in sorted((a for a in "xy" if out[a]["kind"] != "none"), key=lambda a: out[a]["contrast"]):
            if out[a]["contrast"] < MIN_CONTRAST:
                out[a]["kind"] = "none"; dropped = True
                break                         # drop the flattest first, then look again
        phases()
        if not dropped:
            break
    return out


# --- bond: how each row of bricks is shifted against the one before ------------------------------------------

def bond_of(e, pu, pv, phase_v, nbins=48):
    """Shift of each band against the previous one, as a fraction of the cell width `pu`, folded to [0, 0.5].

    `e` is the edge energy of the lines that end the cells (|d/dx| for rows running along x), with the cells' own
    axis u along axis 1 and the bands (rows) stacked along axis 0, repeating every `pv` px, joints at `phase_v`.
    The profile along u of each band (taken from its middle, away from the joints between bands) is
    cross-correlated with the next band's; the correlation is folded modulo `pu` and its peak is the shift.
    Returns (bond, peak), peak = normalised correlation there (about 1 for a clean wall, near 0 for noise)."""
    ks, P = band_profiles(e, pv, phase_v)
    return bond_from_profiles(ks, P, pu, nbins)


def bond_from_profiles(ks, P, pu, nbins=48):
    """`bond_of` on given band profiles (bands `ks`, profiles `P` along u): (bond folded to [0, 0.5], peak)."""
    if len(P) == 0:
        return 0.0, 0.0
    w = P.shape[1]
    profiles = {k: p - p.mean() for k, p in zip(ks, P)}
    nlag = int(round(2 * pu))
    acc, n = np.zeros(2 * nlag + 1), 0
    for k, a in profiles.items():
        b = profiles.get(k + 1)
        if b is None or a.std() < 1e-9 or b.std() < 1e-9:
            continue
        f = np.fft.rfft(a, 2 * w).conj() * np.fft.rfft(b, 2 * w)
        c = np.fft.irfft(f, 2 * w)
        lags = np.arange(-nlag, nlag + 1)
        corr = c[lags % (2 * w)] / (w - np.abs(lags)) / (a.std() * b.std())      # overlap-normalised, ~correlation
        acc += corr; n += 1
    if n == 0:
        return 0.0, 0.0
    acc /= n
    lags = np.arange(-nlag, nlag + 1)
    bins = (((lags % pu) / pu) * nbins).astype(int) % nbins
    fold = np.bincount(bins, weights=acc, minlength=nbins) / np.maximum(np.bincount(bins, minlength=nbins), 1)
    fold = np.convolve(np.r_[fold[-1:], fold, fold[:1]], np.ones(3) / 3, "valid")
    i = int(np.argmax(fold))
    s = (i + 0.5) / nbins
    s = 0.0 if s < 1.5 / nbins or s > 1 - 1.5 / nbins else s                      # the bin around lag 0
    return float(min(s, 1 - s)), float(fold[i])


BOND_MIN_PEAK = 0.09          # below this the shift is not trusted (clean walls give 0.2 to 0.4, but a weathered
                              # running bond such as whitewashed_brick only 0.13)
BOND_MIN_PEAK_LUM = 0.07      # the same for course-averaged luminance edges (`course_edges`): brick_wall_12 0.08,
                              # planks, tatami and irregular stone 0.05 or less


FEW_REPEATS = 5.0       # a pitch repeating fewer times than this across the photo ...
MIN_LUM_CORR = 0.15     # ... must also repeat in brightness: on 151 exemplars the pitches near a quarter of the photo
                        # with no brightness repeat (a carpet, a concrete wall, a denim, desert sand) were false and
                        # drew a large grid of invented blocks


def lum_corr_at(lum, axis, p):
    """Correlation of the luminance with itself shifted by p px along axis ("x" or "y")."""
    a = lum - lum.mean()
    k = int(round(p))
    if k <= 0 or k >= a.shape[1 if axis == "x" else 0]:
        return 0.0
    b, c = (a[:, k:], a[:, :-k]) if axis == "x" else (a[k:], a[:-k])
    return float((b * c).mean() / max(np.sqrt((b * b).mean() * (c * c).mean()), 1e-12))


def lattice_params(rgb, est=None):
    """Parameters for `noise.param_lattice_field` from an exemplar: (px, py, bond, vert, sx, sy).

    Pitches and strengths come from `estimate`; the bond from `bond_of` (edge energy) and from `course_edges`
    (course-averaged luminance), each tried for rows along x and for rows along y; the largest trusted shift wins.
    An axis found only course by course whose shift cannot be measured is dropped: without the stagger it would
    put the joints of every course in line (a running bond drawn as stack bond)."""
    est = est or estimate(rgb)
    on = {a: est[a]["kind"] != "none" for a in "xy"}
    strength = {a: {"strong": 1.0, "weak": 0.5, "none": 0.0}[est[a]["kind"]] for a in "xy"}
    lum_ = luminance(rgb)
    for a in "xy":                                   # few repeats and no visible repeat: a false pitch
        size = rgb.shape[1] if a == "x" else rgb.shape[0]
        if on[a] and size / est[a]["pitch"] < FEW_REPEATS and lum_corr_at(lum_, a, est[a]["pitch"]) < MIN_LUM_CORR:
            on[a], strength[a] = False, 0.0
    px = est["x"]["pitch"] if on["x"] else 0.0
    py = est["y"]["pitch"] if on["y"] else 0.0
    bond, vert = 0.0, 0
    if on["x"] and on["y"]:
        lum = luminance(rgb)
        ex, ey = edge_energy(lum)
        cand, trusted = [], False
        orient = ((ex, lum, px, py, est["y"]["phase"], 0), (ey.T, lum.T, py, px, est["x"]["phase"], 1))
        # An axis found course by course runs along the courses; the courses' own joints are continuous, so the
        # other orientation always reports shift 0 and says nothing about the stagger.
        if est["x"].get("method") == "course":
            orient = orient[:1]
        elif est["y"].get("method") == "course":
            orient = orient[1:]
        for e, l_, pu, pv, ph, v in orient:
            b1, k1 = bond_of(e, pu, pv, ph)
            b2, k2 = bond_from_profiles(*course_edges(l_, pv, ph), pu)
            for b, k, lim in ((b1, k1, BOND_MIN_PEAK), (b2, k2, BOND_MIN_PEAK_LUM)):
                if k >= lim:
                    cand.append((b, v)); trusted = True
        if cand:
            bond, vert = max(cand)
        if bond < 0.15:
            bond, vert = 0.0, 0
        if not trusted:
            for a in "xy":
                if est[a].get("method") == "course":
                    strength[a] = 0.0
                    px, py = (0.0, py) if a == "x" else (px, 0.0)
    return (float(px), float(py), float(bond), int(vert), strength["x"], strength["y"])
