"""Extend a texture photo to any region by copying patches of it on a hashed grid (texsynth.patches).

    python scripts/render/extend_texture.py assets/polyhaven/brick_pavement_03_diff.png --x 1000000 --size 2048
    python scripts/render/extend_texture.py photo.png --height photo_disp.png      # copies the height along with the colour
    python scripts/render/extend_texture.py photo.png --normal photo_nor.png       # height recovered from the normal map

Writes diffuse.png, height.png (16-bit) and normal.png (OpenGL) to --out. Any region of the same seed matches its
neighbours exactly, at any distance. With a photo alone the height is the photo's brightness with its slow swells
removed, a rough stand-in: give --height or --normal when you have one.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth.maps import (estimate_strength, exemplar_height, height_from_normal, load_height,  # noqa: E402
                           normal_tilt, strength_for_tilt)
from texsynth.normals import encode_normals, normals_from_height  # noqa: E402
from texsynth.patches import cell_size, extend, layout_for  # noqa: E402
from texsynth.pitch import luminance  # noqa: E402


def stretch(h):
    lo, hi = np.percentile(h, (1, 99))
    return np.clip((h - lo) / max(hi - lo, 1e-9), 0.0, 1.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diffuse")
    ap.add_argument("--height", default="", help="a height map of the photo")
    ap.add_argument("--normal", default="", help="an OpenGL normal map of the photo (used when there is no --height)")
    ap.add_argument("--x", type=int, default=0)
    ap.add_argument("--y", type=int, default=0)
    ap.add_argument("--size", type=int, nargs="+", default=[1024], help="width [height] of the region")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--patch", type=int, default=0, help="cell size in px (default: from the lattice, else 192)")
    ap.add_argument("--out", default="runs/extended")
    a = ap.parse_args()
    w, h = a.size[0], a.size[-1]
    ex = np.asarray(Image.open(a.diffuse).convert("RGB"))
    rgb = ex.astype(np.float32) / 255.0
    if a.height:
        eh = exemplar_height(load_height(a.height)).numpy().astype(np.float32)
        src = "the height map"
    elif a.normal:
        nm_in = np.asarray(Image.open(a.normal).convert("RGB"))
        eh = stretch(height_from_normal(nm_in))
        src = "the normal map"
    else:
        eh = stretch(luminance(rgb.astype(np.float64)))
        src = "the photo's brightness (a rough stand-in)"
    if eh.shape != rgb.shape[:2]:
        eh = np.asarray(Image.fromarray(eh, mode="F").resize(rgb.shape[1::-1], Image.BILINEAR))
    t0 = time.time()
    lat, lines = layout_for(rgb)
    size = min(a.patch, (min(rgb.shape[:2]) * 2) // 3) if a.patch else cell_size(lat, rgb.shape[:2])[0]
    # with a normal map, lean the normals as much as it does on average; otherwise estimate it from the shading
    strength = strength_for_tilt(eh, normal_tilt(nm_in)) if (a.normal and not a.height) else estimate_strength(ex, eh)
    out = extend(rgb, eh, a.seed, a.x - 1, a.y - 1, w + 2, h + 2, lattice=lat, size=size, lines=lines)
    nm = encode_normals(normals_from_height(torch.from_numpy(out[..., 3].astype(np.float64)), strength))
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray((out[1:-1, 1:-1, :3] * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, "diffuse.png"))
    Image.fromarray((out[1:-1, 1:-1, 3] * 65535 + 0.5).astype(np.uint16)).save(os.path.join(a.out, "height.png"))
    Image.fromarray((nm.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, "normal.png"))
    lat_txt = ", ".join(f"({v[0]:.1f}, {v[1]:.1f})" for v in lat) or "none (free copies)"
    kept = "; ".join(f"{len(l)} {d} kept whole" for l, d in zip(lines, ("vertical lines", "horizontal lines")) if l)
    lat_txt += f"; {kept}" if kept else ""
    print(f"region ({a.x}, {a.y}) {w}x{h}: lattice {lat_txt}; cells {size} px; height from {src}; "
          f"normal strength {strength:.1f}; {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
