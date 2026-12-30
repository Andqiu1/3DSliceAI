"""Render the pictures used in pages/presentation.html from a shared model checkpoint.

    python scripts/web/make_talk_images.py models/shared_7tex/model.pt

Writes into pages/assets/talk/: strip.jpg, noise.png, noise_out.jpg, seam.jpg, and the zoomed-out comparisons
tiled_<material>.jpg / ours_<material>.jpg.  The seam picture is made from two squares generated on their own;
the script checks that the part they share is identical and stops if it is not.
"""
import argparse, os, sys

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import checkpoint
from texsynth.data import load_exemplar, map_path
from texsynth.noise import build_input
from texsynth.region import generate_region


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "talk"))
    ap.add_argument("--zoom", type=int, default=4, help="how many times the far-away views are shrunk")
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    model, codes, seed = checkpoint.load(a.ckpt)
    gen = lambda x, y, w, h, n: generate_region(model, seed, x, y, w, h, code=codes[n])

    # the seven materials side by side
    strip = np.concatenate([gen(1_000_000, 0, 256, 256, n) for n in codes], axis=1)
    Image.fromarray(strip).save(os.path.join(a.out, "strip.jpg"), quality=88)

    # hashed noise and what the network makes of it (same place)
    x0, y0, S = 1_000_000, 0, 512
    z = build_input(model.cfg.noise_ch, model.cfg.coarse, seed, x0 // 4, y0 // 4, S // 4, S // 4)[:3].numpy().transpose(1, 2, 0)
    noise = (np.clip(z / np.sqrt(3.0) * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(np.kron(noise, np.ones((4, 4, 1), np.uint8))).save(os.path.join(a.out, "noise.png"))
    Image.fromarray(gen(x0, y0, S, S, "marble")).save(os.path.join(a.out, "noise_out.jpg"), quality=88)

    # two squares made separately, and the part they share
    S, X, Y, dx, dy = 384, 1_000_000, -2_000, 224, 128
    A = gen(X, Y, S, S, "marble"); B = gen(X + dx, Y + dy, S, S, "marble")
    shared_a, shared_b = A[dy:, dx:], B[:S - dy, :S - dx]
    diff = int(np.abs(shared_a.astype(int) - shared_b.astype(int)).max())
    print("two squares, largest difference in the shared part:", diff)
    assert diff == 0, "the squares disagree"
    canvas = np.full((S + dy, S + dx, 3), 255, np.uint8)
    canvas[:S, :S] = A; canvas[dy:, dx:] = B
    im = Image.fromarray(canvas); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, S - 1, S - 1], outline=(0, 90, 220), width=4)
    d.rectangle([dx, dy, dx + S - 1, dy + S - 1], outline=(220, 60, 20), width=4)
    im.save(os.path.join(a.out, "seam.jpg"), quality=90)

    # zoomed-out views: one exemplar repeated, and the same area from the network
    z4 = a.zoom
    W, H = 900, 720
    for mat in ("marble", "desert_sand"):
        ex = (load_exemplar(map_path(mat, "diff")).permute(1, 2, 0) * 255).round().byte().numpy()
        small = np.asarray(Image.fromarray(ex).reduce(z4))
        reps = (-(-H // small.shape[0]), -(-W // small.shape[1]), 1)
        Image.fromarray(np.tile(small, reps)[:H, :W]).save(os.path.join(a.out, f"tiled_{mat}.jpg"), quality=88)
        big = np.zeros((H * z4, W * z4, 3), np.uint8)
        T = 512
        for j in range(0, H * z4, T):
            for i in range(0, W * z4, T):
                w, h = min(T, W * z4 - i), min(T, H * z4 - j)
                big[j:j + h, i:i + w] = gen(1_000_000 + i, j, w, h, mat)
        Image.fromarray(big).reduce(z4).save(os.path.join(a.out, f"ours_{mat}.jpg"), quality=88)
        print("wrote", mat)


if __name__ == "__main__":
    main()
