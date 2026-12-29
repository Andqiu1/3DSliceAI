"""The pictures of the texture figures on the first page of the site (pages/assets/figures.js runs the figures).

    python scripts/make_figures_web.py pair                    the seven materials: photograph and generated surface
    python scripts/make_figures_web.py far --texture marble    one material from close and from further away
    python scripts/make_figures_web.py render --part 0 --parts 3 --cache DIR     one piece of each of the 135 materials (slow: about 10 s each)
    python scripts/make_figures_web.py sheet --cache DIR       puts the 135 together
    python scripts/make_figures_web.py first                   what the very first network made (out of the git history)
    python scripts/make_figures_web.py ground                  the ground in front of the brick wall

Everything goes to pages/assets/made.  The generated pictures come out of the networks as they are: nothing is picked out or touched up.
The surface in `pair` is the one the page's own network (pages/assets/model, the same weights) makes at the same place, so that it can go on
from the picture without a visible border.
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
SEVEN = ["soil", "pine", "dark_rock", "marble", "osb", "desert_sand", "carved_layer_stack"]
SMALL = os.path.join(ROOT, "models", "shared_7tex", "model.pt")
LARGE = os.path.join(ROOT, "models", "universal_height", "model.pt")
X0 = 1_000_000                                   # where the surface of `pair` begins, as in figures.js
FIRST = "factory_brick"


def photo(name):
    return Image.open(os.path.join(ROOT, "assets", name + "_diff.png")).convert("RGB")


def save(im, path, quality=86):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, quality=quality, optimize=True, progressive=True, subsampling=0 if quality > 88 else 2)
    print(os.path.relpath(path, ROOT), im.size, os.path.getsize(path) // 1000, "KB", flush=True)


def generator(path, threads):
    import torch
    from texsynth import checkpoint
    from texsynth.region import generate_region
    torch.set_num_threads(threads)
    model, codes, seed = checkpoint.load(path)
    lattice = checkpoint.load_lattice_params(path) if path == LARGE else {}

    def make(name, x, y, w, h):
        extra = {"lattice_params": lattice[name]} if lattice.get(name) is not None else {}
        return Image.fromarray(np.asarray(generate_region(model, seed, x, y, w, h, code=codes[name], **extra))[..., :3])
    return make


def pair(out, threads):
    make = generator(SMALL, threads)
    swatches = Image.new("RGB", (7 * 96, 96))
    for k, name in enumerate(SEVEN):
        im = make(name, X0 - 128, -64, 1280, 512)
        save(im, os.path.join(out, name + ".jpg"), 88)
        save(photo(name), os.path.join(out, name + "_photo.jpg"), 86)
        swatches.paste(im.crop((128, 64, 128 + 288, 64 + 288)).resize((96, 96), Image.LANCZOS), (k * 96, 0))
    save(swatches, os.path.join(out, "swatches.jpg"), 88)


def far(out, threads, name, wide=3264, high=2448):
    im = generator(SMALL, threads)(name, X0, 0, wide, high)
    tile = photo(name)
    save(tile, os.path.join(out, "far_photo.jpg"), 86)
    save(tile.resize((341, 341), Image.LANCZOS), os.path.join(out, "far_photo_small.jpg"), 88)
    w, h = wide // 3, high // 3
    tiled, small = Image.new("RGB", (w, h)), tile.resize((341, 341), Image.LANCZOS)          # for readers without scripts
    for j in range(-1, 4):
        for i in range(-1, 5):
            tiled.paste(small, (w // 2 - 853 + i * 341, h // 2 - 512 + j * 341))
    save(tiled, os.path.join(out, "far_tiled.jpg"), 84)
    save(im.crop((wide // 2 - w // 2, high // 2 - h // 2, wide // 2 - w // 2 + w, high // 2 - h // 2 + h)), os.path.join(out, "far_close.jpg"), 86)
    save(im.resize((w, h), Image.LANCZOS), os.path.join(out, "far_wide.jpg"), 88)


def names():
    return sorted(json.load(open(os.path.join(ROOT, "models", "universal_height", "holdout.json")))["train"])


def render(cache, part, parts, threads):
    make = generator(LARGE, threads)
    os.makedirs(cache, exist_ok=True)
    for k, name in list(enumerate(names()))[part::parts]:
        path = os.path.join(cache, name + ".png")
        if not os.path.exists(path):
            t = time.time()
            make(name, 1_000_000 + 4096 * k, 4096 * (k * 7 % 50), 384, 384).save(path)
            print(name, round(time.time() - t, 1), "s", flush=True)


def sheet(out, cache, across=15, size=96):
    all_names = names()
    down = -(-len(all_names) // across)
    im = Image.new("RGB", (across * size, down * size))
    for k, name in enumerate(all_names):
        one = Image.open(os.path.join(cache, name + ".png")).convert("RGB")
        save(one, os.path.join(out, "all", name + ".jpg"), 84)
        im.paste(one.crop((0, 0, 288, 288)).resize((size, size), Image.LANCZOS), (k % across * size, k // across * size))
    save(im, os.path.join(out, "all.jpg"), 84)
    with open(os.path.join(out, "all.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"across": across, "first": FIRST if FIRST in all_names else all_names[0], "names": all_names}, fh, separators=(",", ":"))


def first(out):
    """Commit 1ef7141, 2026-12-19 15:30: the photograph at the left, the first network's soil at the right, 512 px each."""
    old = subprocess.run(["git", "show", "1ef7141:docs/day1_soil_exemplar_vs_generated.png"], cwd=ROOT, capture_output=True, check=True).stdout
    save(Image.open(io.BytesIO(old)).convert("RGB").crop((512, 0, 1024, 512)), os.path.join(out, "soil_first.jpg"), 88)
    save(photo("soil").crop((0, 0, 512, 512)), os.path.join(out, "soil_photo_part.jpg"), 88)
    save(Image.open(os.path.join(out, "soil.jpg")).convert("RGB").crop((128, 0, 640, 512)), os.path.join(out, "soil_now.jpg"), 90)


def ground(threads):
    """Soil from the seven-material network, foreshortened: it lies flat and is looked at from the front."""
    im = generator(SMALL, threads)("soil", X0, 4096, 1440, 560)
    save(im.resize((1440, 148), Image.LANCZOS), os.path.join(ROOT, "pages", "assets", "wall", "ground.jpg"), 86)


def main():
    ap = argparse.ArgumentParser(description="The pictures of the texture figures on the first page of the site.")
    ap.add_argument("what", choices=["pair", "far", "render", "sheet", "first", "ground"])
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "made"))
    ap.add_argument("--texture", default="marble", choices=SEVEN)
    ap.add_argument("--cache", help="folder for the 135 pieces between render and sheet")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.what in ("render", "sheet") and not a.cache:
        ap.error("--cache is needed")
    if a.what == "pair":
        pair(a.out, a.threads)
    elif a.what == "far":
        far(a.out, a.threads, a.texture)
    elif a.what == "render":
        render(a.cache, a.part, a.parts, a.threads)
    elif a.what == "sheet":
        sheet(a.out, a.cache)
    elif a.what == "first":
        first(a.out)
    else:
        ground(a.threads)


if __name__ == "__main__":
    main()
