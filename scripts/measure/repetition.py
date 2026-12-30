"""Repetition metric: autocorrelation of a large render (roadmap 'Repetition' row).

A texture with no periodic structure has an autocorrelation that falls off smoothly; periodic
tiling or lattice artefacts show up as isolated peaks at the repeat distance.
    python scripts/measure/repetition.py runs/shared/model.pt --texture soil
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth import checkpoint
from texsynth.flow import flow_params_for
from texsynth.region import generate_region


def autocorr(img):
    """Normalised 2-D autocorrelation of luminance (zero lag at the centre)."""
    g = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    g = g.astype(np.float64)
    g = (g - g.mean()) * np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None]   # window: no wrap-around
    f = np.fft.fft2(g)
    ac = np.fft.fftshift(np.fft.ifft2(f * np.conj(f)).real)
    return ac / ac.max()


def peaks(ac, min_lag=6, max_lag=300, top=6, prominence=0.04):
    """Strongest isolated local maxima of the autocorrelation away from zero lag, as (lag_y, lag_x, value),
    where a peak must rise `prominence` above the mean of the ring around it."""
    c = ac.shape[0] // 2
    max_lag = min(max_lag, c - 4)            # a small picture has no longer lags
    out = []
    for y in range(-max_lag, max_lag + 1):
        for x in range(0, max_lag + 1):
            r = (x * x + y * y) ** 0.5
            if r < min_lag or r > max_lag or (x == 0 and y < 0):
                continue
            v = ac[c + y, c + x]
            nb = ac[c + y - 3:c + y + 4, c + x - 3:c + x + 4]
            if v < nb.max() or v < 0.02:
                continue
            ring = np.concatenate([nb[0], nb[-1], nb[:, 0], nb[:, -1]]).mean()
            if v - ring > prominence * 0.25:
                out.append((y, x, float(v), float(v - ring)))
    return sorted(out, key=lambda t: -t[3])[:top]


def grid_score(img, periods=(4, 8, 16, 32, 64)):
    """Lattice-artefact score per period p: fold the mean |gradient| of every column (and row) by
    its index mod p; the score is max/mean of that profile.  1.0 means edges are spread evenly;
    values well above 1 mean edges pile up at fixed phases, i.e. a visible grid of period p."""
    g = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    g = g.astype(np.float64)
    out = {}
    for name, prof in (("x", np.abs(np.diff(g, axis=1)).mean(0)), ("y", np.abs(np.diff(g, axis=0)).mean(1))):
        for p in periods:
            n = len(prof) // p * p
            fold = prof[:n].reshape(-1, p).mean(0)
            out[(name, p)] = float(fold.max() / fold.mean())
    return out


def lattice_spike(img, periods=(4, 8)):
    """Spike in the row- (or column-) averaged power spectrum at a given spatial period, relative to the
    surrounding frequencies.  ~1 for natural textures; a lattice artefact (a faint regular weave at the
    noise lattice's 4 px cell) gives several times that.  Returns {(axis, period): ratio}."""
    g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float64)
    g = g - g.mean()
    out = {}
    for axis, name in ((1, "x"), (0, "y")):
        n = g.shape[axis]
        w = np.hanning(n)
        P = (np.abs(np.fft.rfft(g * (w[None, :] if axis == 1 else w[:, None]), axis=axis)) ** 2)
        P = P.mean(axis=0 if axis == 1 else 1)
        for per in periods:
            i = int(round(n / per))
            bg = np.mean([P[i + d] for d in range(-6, -2)] + [P[i + d] for d in range(3, 7)])
            out[(name, per)] = float(P[i - 1:i + 2].max() / bg)
    return out


def scale_profile(img, bands=((8, 16), (16, 32), (32, 64), (64, 128)), block=256):
    """How much structure there is at each size, and how much that varies from place to place.

    Per octave band of spatial period (px): band-pass the luminance in the Fourier domain, then return
    (energy share of the band, variation of the local energy).  The variation is the coefficient of variation
    of the band energy over `block` x `block` windows.  A real crack pattern mixes small and large cells:
    some windows are busy at one size, others at another, so the variation is high.  A generator that
    produces cracks of one size everywhere gives similar energy in every window (low variation).
    Returns {band: (share, variation)}."""
    g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float64)
    g = g - g.mean()
    H, W = g.shape
    F = np.fft.fft2(g)
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    r = np.hypot(fx, fy)
    total = float((np.abs(F) ** 2).sum())
    out = {}
    for lo, hi in bands:
        m = (r >= 1.0 / hi) & (r < 1.0 / lo)
        b = np.fft.ifft2(F * m).real
        e = b ** 2
        share = float((np.abs(F * m) ** 2).sum() / total)
        loc = [e[y:y + block, x:x + block].mean() for y in range(0, H - block + 1, block)
               for x in range(0, W - block + 1, block)]
        loc = np.array(loc)
        out[(lo, hi)] = (share, float(loc.std() / (loc.mean() + 1e-12)))
    return out


def orientation_score(img):
    """Edge-orientation artefact score.  Histogram of gradient directions (edge direction, 1 degree
    bins, weighted by gradient magnitude, after a light blur so the pixel grid does not dominate).
    Returns {angle: peak/background} for the grid-aligned directions 0, 45, 90, 135 degrees, where
    background is the mean of the bins 4..10 degrees to either side.  Natural textures stay near 1;
    network artefacts that draw perfectly straight strokes at fixed angles give values well above it."""
    g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float64)
    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    g = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, g)
    g = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, g)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)[3:-3, 3:-3].ravel()
    ang = (np.degrees(np.arctan2(gy, gx))[3:-3, 3:-3].ravel() + 90.0) % 180.0   # edge direction
    hist, _ = np.histogram(ang, bins=180, range=(0, 180), weights=mag)
    out = {}
    for a0 in (0, 45, 90, 135):
        peak = np.mean([hist[(a0 + d) % 180] for d in (-1, 0, 1)])
        bg = np.mean([hist[(a0 + d) % 180] for d in list(range(-10, -3)) + list(range(4, 11))])
        out[a0] = float(peak / bg)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--texture", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--x", type=int, default=0); ap.add_argument("--y", type=int, default=0)
    a = ap.parse_args()
    model, codes, seed = checkpoint.load(a.ckpt)
    img = generate_region(model, seed, a.x, a.y, a.size, a.size, code=codes[a.texture],
                          lattice_params=checkpoint.load_lattice_params(a.ckpt).get(a.texture) if model.cfg.plattice else None,
                          flow_params=flow_params_for(model, checkpoint.load_flow_params(a.ckpt), a.texture))[..., :3]
    ac = autocorr(img)
    print(f"{a.texture}: strongest off-centre autocorrelation peaks (lag_y, lag_x, value, rise over surroundings)")
    for y, x, v, p in peaks(ac):
        print(f"  ({y:4d},{x:4d})  r={v:.3f}  rise={p:.3f}")
    gs = grid_score(img)
    worst = max(gs.items(), key=lambda kv: kv[1])
    print("  grid score (1.00 = none): " + "  ".join(f"{n}{p}:{v:.2f}" for (n, p), v in gs.items()))
    print(f"  worst grid score {worst[1]:.2f} at period {worst[0][1]} along {worst[0][0]}")
    sp = scale_profile(img)
    print("  structure by size (share of energy / patchiness):  " +
          "   ".join(f"{lo}-{hi}px {sh * 100:.0f}%/{v:.2f}" for (lo, hi), (sh, v) in sp.items()))
    ls = lattice_spike(img)
    print("  lattice spike (1.0 = none): " + "  ".join(f"{n}{p}px:{v:.1f}" for (n, p), v in ls.items()))
    os_ = orientation_score(img)
    print("  orientation score (1.00 = none), edges at 0/45/90/135 deg: " + "  ".join(f"{a}:{v:.2f}" for a, v in os_.items()))
