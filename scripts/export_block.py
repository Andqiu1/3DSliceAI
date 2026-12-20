"""Generate a block of a trained solid texture for the cutting demo on the page.

    python scripts/export_block.py runs/marble_solid/model.pt runs/pine_solid/model.pt

For each checkpoint from scripts/train_solid.py it generates one box of the
unbounded solid and writes it to pages/assets/cut/ as two image atlases of
its z slices: <texture>_color.jpg and <texture>_height.png (8-bit).  Slice k
sits at column k % cols, row k // cols.  index.json lists the blocks for
pages/assets/cut.js, which only slices them; it does not run the network.

"relief" in index.json is how many voxels of height a height value of 1
stands for, and "reliefSource" says where that number comes from.  "photo":
measured from the material's photographed normal map
(texsynth.normals.fit_normal_strength).  "fracture": the scale of the
simulated break the height was trained on (scripts/make_fracture_maps.py).
Neither is measured from the network.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth.data import load_color_and_height, load_exemplar, map_path
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.normals import angle_between, decode_normals, fit_normal_strength, normals_from_height
from texsynth.solid import load_solid, solid_block

LABELS = {"soil": "Soil", "pine": "Coated pine", "dark_rock": "Dark rock", "marble": "Marble cliff", "osb": "OSB",
          "desert_sand": "Desert sand", "carved_layer_stack": "Carved layers", "trail": "Trail"}
MAX_ATLAS = 4096                 # widest image every WebGL2 device is sure to accept


def measured_relief(texture):
    """Voxels of height per unit of height value, and the mean angle to the photographed normals."""
    stack, _ = load_color_and_height(texture)
    normal_map = load_exemplar(map_path(texture, "nor"))
    strength = fit_normal_strength(stack[3], normal_map)
    ours = normals_from_height(stack[3], strength)
    return strength, float(angle_between(ours, decode_normals(normal_map)[..., 1:-1, 1:-1]).mean())


def atlas_layout(w, h, d):
    """Columns and rows that hold d slices of w x h in the squarest image that fits MAX_ATLAS."""
    best = None
    for cols in range(1, d + 1):
        rows = math.ceil(d / cols)
        if cols * w <= MAX_ATLAS and rows * h <= MAX_ATLAS:
            score = max(cols * w, rows * h)
            if best is None or score < best[0]:
                best = (score, cols, rows)
    if best is None:
        raise SystemExit(f"a {w} x {h} x {d} block does not fit a {MAX_ATLAS} px atlas")
    return best[1], best[2]


def to_atlas(volume, cols, rows):
    """(d, h, w, ...) -> one image with slice k at column k % cols, row k // cols."""
    d, h, w = volume.shape[:3]
    atlas = np.zeros((rows * h, cols * w) + volume.shape[3:], volume.dtype)
    for k in range(d):
        row, col = divmod(k, cols)
        atlas[row * h:(row + 1) * h, col * w:(col + 1) * w] = volume[k]
    return atlas


def block_note(ck):
    """A sentence for the page about what this block's cut faces were trained on, where it needs saying."""
    axes = ck["axes"]
    missing = sorted(set("xyz") - set(axes))
    if ck.get("end_grain"):
        return ("The relief of the cut is learned from a simulated break, not a photographed one. There is no photo "
                "of the end grain either: cuts across the grain were trained on an end-grain face built from the "
                "colors of the photographed board, with growth rings drawn at 45 degrees.")
    if ck.get("relief") == "fracture" and not missing:
        return "The relief of the cut is learned from a simulated break of this material, not a photographed one."
    if not missing:
        return None
    if missing == ["x"]:
        return ("Only cuts that run along the grain (the long axis) were trained. There is no photo of the end grain, "
                "so a cut straight across the grain shows what the network made up.")
    return f"Slices normal to {' and '.join(missing)} were not trained, so cuts in those directions are untested."


def main():
    ap = argparse.ArgumentParser(description="Generate blocks of trained solid textures for the page's cutting demo.")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--size", type=int, nargs=3, default=(224, 160, 160), metavar=("W", "H", "D"),
                    help="block size in voxels")
    ap.add_argument("--origin", type=int, nargs=3, default=(1_000_000, 0, -500_000), metavar=("X", "Y", "Z"),
                    help="where in the unbounded solid the block is taken from")
    ap.add_argument("--quality", type=int, default=86, help="JPEG quality of the color atlas")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "cut"))
    a = ap.parse_args()
    device = pick_device(a.device)
    use_exact_gpu_math()
    os.makedirs(a.out, exist_ok=True)
    w, h, d = a.size
    cols, rows = atlas_layout(w, h, d)

    blocks = []
    for path in a.ckpts:
        model, ck = load_solid(path)
        texture = ck["texture"]
        start = time.time()
        color, height = solid_block(model, ck["seed"], *a.origin, w, h, d, device=device)
        seconds = time.time() - start
        Image.fromarray(to_atlas(color, cols, rows)).save(os.path.join(a.out, f"{texture}_color.jpg"),
                                                          quality=a.quality, optimize=True)
        height8 = ((height.astype(np.uint32) + 128) // 257).astype(np.uint8)          # 16 bits -> 8, rounded
        Image.fromarray(to_atlas(height8, cols, rows)).save(os.path.join(a.out, f"{texture}_height.png"), optimize=True)
        source = "fracture" if ck.get("relief") == "fracture" else "photo"
        if source == "fracture":
            relief, angle = float(ck["voxels_per_unit"]), None
        else:
            relief, angle = measured_relief(texture)
        block = {"name": texture, "label": LABELS.get(texture, texture.replace("_", " ").capitalize()),
                 "size": [w, h, d], "cols": cols, "rows": rows,
                 "color": f"{texture}_color.jpg", "height": f"{texture}_height.png",
                 "relief": round(relief, 2), "reliefSource": source,
                 "steps": int(ck["step"]), "params": model.n_params(), "axes": ck["axes"],
                 "receptiveField": model.receptive_field(), "seed": int(ck["seed"]), "origin": list(a.origin)}
        if angle is not None:
            block["normalAngleDeg"] = round(angle, 2)
        note = block_note(ck)
        if note:
            block["note"] = note
        blocks.append(block)
        megabytes = sum(os.path.getsize(os.path.join(a.out, block[k])) for k in ("color", "height")) / 1e6
        print(f"{texture}: {w} x {h} x {d} voxels in {seconds:.0f} s on {device}, step {block['steps']}, "
              f"{megabytes:.1f} MB, relief {relief:.1f} voxels ({source})", flush=True)

    with open(os.path.join(a.out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump({"blocks": blocks}, fh, indent=1)
    print("wrote", os.path.join(a.out, "index.json"))


if __name__ == "__main__":
    main()
