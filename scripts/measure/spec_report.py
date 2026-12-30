"""The measurements roadmap.md asks for, for a universal model, against a tiled-exemplar baseline.

    python scripts/measure/spec_report.py runs/proto_L/model.pt --names rock_04,whitewashed_brick --device gpu

For each texture (encoded from its photo, never trained on unless --names says otherwise):
  fidelity     VGG distance of a generated 512 px crop to the exemplar, over the floor (two crops of the exemplar
               itself).  The tiled exemplar is the exemplar, so its fidelity is the floor (1.0) by construction.
  repetition   the largest correlation of a 2048 px render with itself shifted by 600-1100 px along x or y (half the
               exemplar size and more, where a photo says nothing).  Tiling repeats exactly every 1024 px: 1.0.
               A texture with a regular lattice (bricks, tiles) is meant to correlate at multiples of its pitch, so
               structured and plain textures are reported apart.
And for the model: parameters and bytes against the photos it stands for, and the time to make a 1024 x 1024
region with all three maps (diffuse, displacement, normals) on the chosen device, best of 3 after a warm-up.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth import checkpoint
from texsynth.color import color_transform
from texsynth.data import map_path
from texsynth.device import pick_device, sync, use_exact_gpu_math
from texsynth.loss import VGGSlicedLoss
from texsynth.maps import generate_maps
from texsynth.pitch import estimate, lattice_params
from texsynth.region import generate_region


def lum(img):
    x = img.astype(np.float64)
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


def long_range_corr(img, lags=range(600, 1101, 8)):
    """Largest Pearson correlation of the image's luminance with itself shifted by any of `lags` along x or y."""
    g = lum(img)
    best = -1.0
    for d in lags:
        for a, b in ((g[:, d:], g[:, :-d]), (g[d:, :], g[:-d, :])):
            a = a - a.mean(); b = b - b.mean()
            best = max(best, float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean() + 1e-12)))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="assets/polyhaven")
    ap.add_argument("--names", default="", help="textures to measure (default: the checkpoint's held-out textures)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--timing-only", action="store_true")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    model, codes, seed = checkpoint.load(a.ckpt, dev)
    n_params = sum(p.numel() for p in model.parameters())
    enc = checkpoint.load_encoder(a.ckpt, dev)
    n_enc = sum(p.numel() for p in enc.parameters_()) if enc is not None else 0
    info = json.load(open(os.path.join(os.path.dirname(a.ckpt), "holdout.json")))
    photos = {n: [p if os.path.exists(p := os.path.join(a.data, f"{n}_{k}.png")) else str(map_path(n, k)) for k in ("diff", "disp")] for n in info["train"]}
    found = [n for n, ps in photos.items() if all(map(os.path.exists, ps))]
    photo_bytes = sum(os.path.getsize(p) for n in found for p in photos[n])
    print(f"model: generator {n_params:,} parameters ({n_params * 4 / 1e6:.1f} MB float32, {n_params * 2 / 1e6:.1f} MB float16), "
          f"encoder {n_enc:,} (plus the public VGG-19 backbone); the colour and height photos of the {len(found)} "
          f"training textures found here (of {len(info['train'])}) take {photo_bytes / 1e6:.0f} MB as PNG, and any other photo works too", flush=True)

    code = next(iter(codes.values())).to(dev)
    lp = next(iter(checkpoint.load_lattice_params(a.ckpt).values()), None) if model.cfg.plattice else None
    with torch.no_grad():
        maps = lambda x: generate_maps(model, seed, x, 5000, 1024, 1024, device=dev, code=code, lattice_params=lp)
        colour = lambda x: generate_region(model, seed, x, 5000, 1024, 1024, device=dev, code=code, lattice_params=lp)
        for name, f in (("diffuse + displacement + normals", maps), ("diffuse only", colour)):
            f(0); times = []
            for k in range(3):
                sync(dev); t = time.perf_counter(); f(10**6 * (k + 1)); sync(dev); times.append(time.perf_counter() - t)
            print(f"time for a 1024 x 1024 region, {name}, on {dev}: {min(times):.2f} s", flush=True)
    if a.timing_only:
        return

    vgg = VGGSlicedLoss().to(dev); enc.attach(vgg)
    names = a.names.split(",") if a.names else info["holdout"]
    rows = []
    for n in names:
        ex = np.asarray(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB"))
        exf = torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0
        structured = any(estimate(ex.astype(np.float64) / 255)[ax]["kind"] != "none" for ax in "xy")
        with torch.no_grad():
            c = enc.encode(exf).to(dev)
            lpn = lattice_params(ex.astype(np.float64) / 255) if model.cfg.plattice else None
            ct = color_transform(model, seed, ex, code=c, lattice_params=lpn, device=dev)
            g = generate_region(model, seed, 0, 0, 2048, 2048, device=dev, code=c, lattice_params=lpn, color=ct)[..., :3]
            gt = torch.from_numpy(g[:512, :512].copy()).permute(2, 0, 1).float()[None].to(dev) / 255.0
            ra = exf[None, :, :512, :512].to(dev)
            rb = torch.roll(exf, (300, 300), (1, 2))[None, :, :512, :512].to(dev)
            fid = vgg(gt, ra).item() / max(vgg(rb, ra).item(), 1e-9)
        tiled = np.tile(ex, (2, 2, 1))
        row = {"name": n, "structured": structured, "fidelity": fid, "repetition": long_range_corr(g),
               "repetition_tiled": long_range_corr(tiled)}
        rows.append(row)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()          # shapes vary per texture: without this the cache grows to tens of GB
        print(f"{n:30s} {'structured' if structured else 'plain':10s} fidelity (VGG/floor) {fid:6.1f} (tiled 1.0)   "
              f"repetition {row['repetition']:+.2f} (tiled {row['repetition_tiled']:+.2f})", flush=True)
    for kind in (True, False):
        r = [x for x in rows if x["structured"] == kind]
        if r:
            print(f"{'structured' if kind else 'plain'} ({len(r)}): fidelity median {np.median([x['fidelity'] for x in r]):.1f}, "
                  f"repetition median {np.median([x['repetition'] for x in r]):+.2f} (tiled {np.median([x['repetition_tiled'] for x in r]):+.2f})")
    json.dump(rows, open(os.path.join(os.path.dirname(a.ckpt), "spec_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
