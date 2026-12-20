"""Render the example images used in pages/slides.html from a shared model checkpoint.

    python scripts/make_slide_images.py models/shared_7tex/model.pt --out pages/assets/slides

Everything is produced by the model itself (generated regions, hashed-noise visualisations) or by plain
image maths on the exemplar maps (relit renders).  Also asserts that independently generated tiles equal a
single-shot render, so the "no seams" image is a real result.
"""
import argparse, os, sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import checkpoint
from texsynth.data import load_exemplar, map_path
from texsynth.noise import build_input
from texsynth.region import generate_region


def save(img, out, name, q=86):
    Image.fromarray(img).save(os.path.join(out, name), quality=q)
    print("wrote", name, img.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "slides"))
    ap.add_argument("--hero", default="desert_sand")
    ap.add_argument("--demo", default="marble", help="texture for the far-coordinate, tile and blend images")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    model, codes, seed = checkpoint.load(a.ckpt)
    gen = lambda x, y, w, h, code: generate_region(model, seed, x, y, w, h, code=code)
    names = list(codes)

    # 1. hero banner
    save(gen(1_000_000, 0, 1280, 720, codes[a.hero]), a.out, "hero.jpg", 84)

    # 2. the same texture at three far-apart coordinates
    for tag, x in (("0", 0), ("1e6", 1_000_000), ("2p40", 2 ** 40)):
        save(gen(x, 0, 384, 384, codes[a.demo]), a.out, f"far_{tag}.jpg")

    # 3. tile mosaic: 6 x 3 tiles of 128 px, each generated alone, checked against one shot
    T, nx, ny = 128, 6, 3
    x0, y0 = 1_000_000, -2_000
    mos = np.zeros((ny * T, nx * T, 3), np.uint8)
    for j in range(ny):
        for i in range(nx):
            mos[j * T:(j + 1) * T, i * T:(i + 1) * T] = gen(x0 + i * T, y0 + j * T, T, T, codes[a.demo])
    one = gen(x0, y0, nx * T, ny * T, codes[a.demo])
    diff = int(np.abs(mos.astype(int) - one.astype(int)).max())
    print("tile mosaic vs single shot: max difference", diff)
    assert diff == 0, "tiles do not match the single-shot render"
    save(mos, a.out, "mosaic.jpg")

    # 4. tiled exemplar vs generated, same area
    ex = (load_exemplar(map_path(a.demo, "diff"))[:, :, :].permute(1, 2, 0) * 255).round().byte().numpy()
    crop = ex[300:300 + 192, 0:192]
    tiled = np.tile(crop, (2, 3, 1))
    save(tiled, a.out, "tiled.jpg")
    save(gen(1_000_000, 0, 576, 384, codes[a.demo]), a.out, "unique.jpg")

    # 5. blend two texture codes, same noise
    A, B = "pine", "marble"
    for k, t in enumerate((0, 0.25, 0.5, 0.75, 1)):
        c = (1 - t) * codes[A] + t * codes[B]
        save(gen(1_000_000, 0, 256, 256, c), a.out, f"blend_{k}.jpg")

    # 6. hashed noise, shown as colour: three channels of each lattice
    def vis(z):
        v = z[:3].numpy().transpose(1, 2, 0) / np.sqrt(3.0) * 0.5 + 0.5
        return (np.clip(v, 0, 1) * 255).astype(np.uint8)
    W, H = 160, 90
    z = build_input(model.cfg.noise_ch, model.cfg.coarse, seed, 250_000, 0, W, H)
    ch0 = model.cfg.noise_ch
    for tag, start in (("fine", 0), ("mid", ch0), ("coarse", ch0 + model.cfg.coarse[0][1])):
        im = vis(z[start:start + 3])
        save(np.kron(im, np.ones((4, 4, 1), np.uint8)) if tag == "fine" else np.kron(im, np.ones((4, 4, 1), np.uint8)),
             a.out, f"noise_{tag}.jpg", 90)

    # 7. generated vs exemplar, per texture
    for n in names:
        save(gen(1_000_000, 0, 320, 320, codes[n]), a.out, f"gen_{n}.jpg")
        e = (load_exemplar(map_path(n, "diff"))[:, :320, :320].permute(1, 2, 0) * 255).round().byte().numpy()
        save(e, a.out, f"ex_{n}.jpg")

    # 8. relit exemplar (diffuse x normal map), two light directions
    for mat in ("trail", "dark_rock"):
        d = load_exemplar(map_path(mat, "diff")).permute(1, 2, 0).numpy()[:384, :384]
        n = load_exemplar(map_path(mat, "nor")).permute(1, 2, 0).numpy()[:384, :384] * 2 - 1
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-8
        for tag, (lx, ly) in (("a", (-0.8, -0.5)), ("b", (0.8, 0.5))):
            L = np.array([lx, -ly, 0.55]); L /= np.linalg.norm(L)
            s = np.clip((n * L).sum(2), 0, None)[..., None]
            save((np.clip(d * (0.18 + 1.05 * s), 0, 1) * 255).astype(np.uint8), a.out, f"lit_{mat}_{tag}.jpg")

    # 9. classic procedural noise (fractal value noise), the "cheap but generic" comparison
    rng = np.random.default_rng(3)
    f = np.zeros((384, 576))
    for o in range(6):
        n = 4 * 2 ** o
        g = rng.random((n + 2, int(n * 1.5) + 2))
        up = np.array(Image.fromarray(g.astype(np.float32)).resize((576 + 2 * 2 ** (6 - o), 384 + 2 * 2 ** (6 - o)), Image.BICUBIC))
        f += up[:384, :576] / 2 ** o
    f = (f - f.min()) / (f.max() - f.min())
    pal = np.array([[50, 40, 32], [112, 84, 58], [176, 140, 98], [226, 204, 160]], np.float32)
    idx = np.clip(f * 3, 0, 2.999); i0 = idx.astype(int); t = (idx - i0)[..., None]
    save((pal[i0] * (1 - t) + pal[i0 + 1] * t).astype(np.uint8), a.out, "procedural.jpg")


if __name__ == "__main__":
    main()
