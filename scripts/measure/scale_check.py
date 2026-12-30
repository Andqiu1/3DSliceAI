"""Do generated textures have the same feature size as their exemplars?

    python scripts/measure/scale_check.py runs/universal/model.pt --out runs/universal/eval/scale.png

For every texture of the Poly Haven set (and the originals): encode the exemplar, generate 1024 px, and compare
the spatial scale of the two with two numbers computed from the luminance:
  L50  - the lag (px) where the radial autocorrelation first falls below 0.5 (the size of the grain)
  L10  - the lag where it first falls below 0.1 (the size of the larger structures)
and the share of the energy in each octave band of the power spectrum.  If generated features were all
the same size whatever the exemplar, the spread of log L over textures would be much smaller for the
generated images than for the exemplars, and the two would not correlate.
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth import checkpoint
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss
from texsynth.pitch import lattice_params
from texsynth.region import generate_region


def luminance(img_u8):
    a = img_u8.astype(np.float64) / 255.0
    return a @ np.array([0.299, 0.587, 0.114])


def radial_autocorr(lum):
    x = lum - lum.mean()
    f = np.fft.fft2(x)
    ac = np.fft.ifft2(np.abs(f) ** 2).real
    ac /= ac[0, 0] + 1e-12
    h, w = ac.shape
    yy, xx = np.meshgrid(np.minimum(np.arange(h), h - np.arange(h)), np.minimum(np.arange(w), w - np.arange(w)), indexing="ij")
    r = np.sqrt(yy ** 2 + xx ** 2).astype(int)
    keep = r < min(h, w) // 2
    prof = np.bincount(r[keep], weights=ac[keep]) / np.maximum(np.bincount(r[keep]), 1)
    return prof


def first_below(prof, thr):
    idx = np.nonzero(prof < thr)[0]
    return float(idx[0]) if len(idx) else float(len(prof))


def band_shares(lum, bands=((2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512))):
    n = lum.shape[0]
    win = np.hanning(n)[:, None] * np.hanning(lum.shape[1])[None]
    p = np.abs(np.fft.fft2((lum - lum.mean()) * win)) ** 2
    fy = np.fft.fftfreq(lum.shape[0])[:, None]; fx = np.fft.fftfreq(lum.shape[1])[None]
    per = 1.0 / np.maximum(np.sqrt(fy ** 2 + fx ** 2), 1e-9)                 # period in px
    tot = p[per <= 512].sum() + 1e-12
    return np.array([p[(per > lo) & (per <= hi)].sum() / tot for lo, hi in bands])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--originals", default="soil,pine,dark_rock,marble,osb,desert_sand,carved_layer_stack,trail")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    model, codes, seed = checkpoint.load(a.ckpt, dev)
    enc = checkpoint.load_encoder(a.ckpt, dev)
    enc._vgg = [VGGSlicedLoss().to(dev)]
    hold = set(json.load(open(os.path.join(os.path.dirname(a.ckpt), "holdout.json")))["holdout"])
    items = [(os.path.basename(p)[:-9], p) for p in sorted(glob.glob(os.path.join(a.data, "*_diff.png")))]
    items += [(n, os.path.join("assets", "materials", f"{n}_diff.png")) for n in a.originals.split(",") if n]
    if a.limit:
        items = items[::max(1, len(items) // a.limit)]
    torch.manual_seed(0)
    rows = []
    for n, p in items:
        ex = np.asarray(Image.open(p).convert("RGB"))
        exf = torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0
        code = enc.encode(exf).to(dev)
        lp = lattice_params(ex.astype(np.float64) / 255.0) if model.cfg.plattice else None
        g = generate_region(model, seed, 0, 0, a.size, a.size, device=dev, code=code, lattice_params=lp)[..., :3]
        lr, lg = luminance(ex[:a.size, :a.size]), luminance(g)
        pr, pg = radial_autocorr(lr), radial_autocorr(lg)
        rows.append((n, n in hold, first_below(pr, 0.5), first_below(pg, 0.5), first_below(pr, 0.1), first_below(pg, 0.1),
                     band_shares(lr), band_shares(lg)))
    print(f"{'texture':28s} {'':4s} {'L50 real':>8s} {'gen':>5s}  {'L10 real':>8s} {'gen':>5s}")
    for n, h, a5, b5, a1, b1, _, _ in rows:
        print(f"{n:28s} {'HOLD' if h else '':4s} {a5:8.0f} {b5:5.0f}  {a1:8.0f} {b1:5.0f}")
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    spearmanr = lambda x, y: (np.corrcoef(rank(x), rank(y))[0, 1],)
    for tag, i0 in (("L50", 2), ("L10", 4)):
        r = np.log([x[i0] + 1 for x in rows]); g = np.log([x[i0 + 1] + 1 for x in rows])
        rho = spearmanr(r, g)[0]
        print(f"{tag}: spread of log-size over textures  real {r.std():.2f}  generated {g.std():.2f}   rank correlation {rho:.2f}   "
              f"median real {np.exp(np.median(r)):.0f} px, generated {np.exp(np.median(g)):.0f} px")
    R = np.mean([x[6] for x in rows], 0); G = np.mean([x[7] for x in rows], 0)
    print("octave bands (px)      2-4   4-8   8-16  16-32 32-64 64-128 128-256 256-512")
    print("mean energy share real " + " ".join(f"{v:5.2f}" for v in R))
    print("                  gen  " + " ".join(f"{v:5.2f}" for v in G))
    sr = np.std([x[6] for x in rows], 0); sg = np.std([x[7] for x in rows], 0)
    print("spread over textures real " + " ".join(f"{v:5.2f}" for v in sr))
    print("                     gen  " + " ".join(f"{v:5.2f}" for v in sg))
    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        for k, (t, i0) in enumerate((("L50 (grain size, px)", 2), ("L10 (structure size, px)", 4))):
            x = np.array([r[i0] for r in rows]) + 1; y = np.array([r[i0 + 1] for r in rows]) + 1
            ax[k].scatter(x, y, s=10, c=["tab:red" if r[1] else "tab:blue" for r in rows])
            ax[k].plot([1, 600], [1, 600], "k--", lw=0.8); ax[k].set_xscale("log"); ax[k].set_yscale("log")
            ax[k].set_xlabel("exemplar"); ax[k].set_ylabel("generated"); ax[k].set_title(t)
        fig.tight_layout(); fig.savefig(a.out, dpi=110)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
