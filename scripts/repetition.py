"""Repetition metric: autocorrelation of a large render (roadmap 'Repetition' row).

A texture with no periodic structure has an autocorrelation that falls off smoothly; periodic
tiling or lattice artefacts show up as isolated peaks at the repeat distance.
    python scripts/repetition.py runs/shared/model.pt --texture soil
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from texsynth import checkpoint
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--texture", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--x", type=int, default=0); ap.add_argument("--y", type=int, default=0)
    a = ap.parse_args()
    model, codes, seed = checkpoint.load(a.ckpt)
    img = generate_region(model, seed, a.x, a.y, a.size, a.size, code=codes[a.texture])
    ac = autocorr(img)
    print(f"{a.texture}: strongest off-centre autocorrelation peaks (lag_y, lag_x, value, rise over surroundings)")
    for y, x, v, p in peaks(ac):
        print(f"  ({y:4d},{x:4d})  r={v:.3f}  rise={p:.3f}")
    gs = grid_score(img)
    worst = max(gs.items(), key=lambda kv: kv[1])
    print("  grid score (1.00 = none): " + "  ".join(f"{n}{p}:{v:.2f}" for (n, p), v in gs.items()))
    print(f"  worst grid score {worst[1]:.2f} at period {worst[0][1]} along {worst[0][0]}")
