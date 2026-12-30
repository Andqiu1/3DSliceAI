"""How noisy or bumpy renders are against their photo: the energy of the luminance in two detail bands.

fine: detail at about 1 px (luminance minus a Gaussian blur of sigma 1), the grain a viewer reads as "noisy";
mid:  detail at about 2-8 px (blur 1 minus blur 4), the bumps and dents.
Each is the generated render's standard deviation divided by the photo's, so 1 means as much detail as the photo,
above 1 noisier or bumpier, below 1 smoother.
lines: how line-like the detail is: the coherence of the local structure tensor (gradients at sigma 1, summed over
sigma 4), 0 for round blobs and dents, 1 for parallel lines (grain, strands, cracks, ripples), weighted by the
gradient energy; the render's value divided by the photo's, so below 1 means blobbier than the photo.  Renders are the same 1024 px window as scripts/measure/realism_check.py.

usage: python scripts/measure/bump_check.py CKPT... [--names a,b] [--data assets/materials]
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from texsynth.device import pick_device, use_exact_gpu_math  # noqa: E402
from realism_check import SEVEN, render  # noqa: E402


def blur(x, sigma):
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma * sigma)); k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def bands(img):
    """img: (3, H, W) in [0, 1] -> (fine, mid) standard deviations of the luminance detail."""
    lum = (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2])[None, None]
    b1, b4 = blur(lum, 1.0), blur(lum, 4.0)
    gx = (b1[..., :, 2:] - b1[..., :, :-2])[..., 1:-1, :] / 2
    gy = (b1[..., 2:, :] - b1[..., :-2, :])[..., :, 1:-1] / 2
    jxx, jyy, jxy = blur(gx * gx, 4.0), blur(gy * gy, 4.0), blur(gx * gy, 4.0)
    tr = jxx + jyy
    coh = torch.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / tr.clamp(min=1e-12)
    return float((lum - b1).std()), float((b1 - b4).std()), float((coh * tr).sum() / tr.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--names", default=SEVEN)
    ap.add_argument("--data", default="assets/materials")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    names = a.names.split(",")
    labels = [os.path.basename(os.path.dirname(c)) for c in a.ckpts]
    print("against the photo (1 = same): fine ~1 px grain / mid 2-8 px bumps / lines (below 1 = blobbier)")
    print(f"{'texture':20s}" + "".join(f"{c:>22s}" for c in labels))
    table = []
    for n in names:
        photo = torch.from_numpy(np.array(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB"))).permute(2, 0, 1).float() / 255
        pf, pm, pl = bands(photo)
        row = []
        for c in a.ckpts:
            gf, gm, gl = bands(render(c, n, dev))
            row.append((gf / pf, gm / pm, gl / pl))
        table.append(row)
        print(f"{n:20s}" + "".join(f"{f:8.2f} /{m:5.2f} /{l:5.2f}" for f, m, l in row) + f"   (photo lines {pl:.2f})", flush=True)
    t = np.array(table)
    print(f"{'mean':20s}" + "".join(f"{f:8.2f} /{m:5.2f} /{l:5.2f}" for f, m, l in t.mean(0)))


if __name__ == "__main__":
    main()
