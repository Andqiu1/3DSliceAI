"""Compare our broken stone faces with 3D scans of real ones.

The scans are six tension fractures of rock by Kristofer Marsch, TU Berlin
(https://doi.org/10.14279/depositonce-9592.3, CC BY 4.0, 440 MB), which are
not part of this repository.  Our faces come from the fracture network, on
slices of the blocks in the page's demo.

    python scripts/compare_breaks.py --scans C:/Users/me/RockScans/tu-berlin --out outputs/real_breaks

The measure is the typical slope between two points of a face, for every
distance d between them: sqrt(mean (h(x + d) - h(x))^2) / d.  It has no unit,
so it does not matter that our voxels have no size in millimeters.  On rough
faces it falls with the distance like d^(H - 1), where H is the roughness
exponent.  Real stone has about 0.75 to 0.8 (granite) or 0.45 (sandstone).

Reading the scans needs scipy.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

ROCKS = {"B": "basalt", "G": "granite", "K": "limestone", "SF": "schist", "SI": "fine sandstone", "SS": "medium sandstone"}
STEP = 0.25                      # mm between the points of the grid a scan is read on; the scans have about 0.17


def read_points(path) -> np.ndarray:
    """The vertices (N, 3) of a PLY file written as text."""
    with open(path, "rb") as fh:
        count, line = 0, b""
        while line.strip() != b"end_header":
            line = fh.readline()
            if not line:
                raise ValueError(f"{path} has no PLY header")
            if line.startswith(b"format") and b"ascii" not in line:
                raise ValueError(f"{path} is not a text PLY file")
            if line.startswith(b"element vertex"):
                count = int(line.split()[2])
        return np.loadtxt(fh, dtype=np.float64, max_rows=count, usecols=(0, 1, 2))


def height_map(points, step=STEP) -> np.ndarray:
    """Heights over the mean plane of a scan on a regular grid, in mm, nan where there is no stone."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    points = points - points.mean(0)
    axes = np.linalg.svd(points[:: max(1, len(points) // 100000)], full_matrices=False)[2]
    p = points @ axes.T
    low, high = p[:, :2].min(0), p[:, :2].max(0)
    x, y = [np.arange(a, b, step) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(x, y), -1)
    far = cKDTree(p[:, :2]).query(grid.reshape(-1, 2))[0].reshape(grid.shape[:2]) > 2 * step
    height = LinearNDInterpolator(p[:, :2], p[:, 2])(grid)
    height[far] = np.nan
    return height


def inner_square(height) -> np.ndarray:
    """The largest square without a hole."""
    whole = np.isfinite(height)
    size = np.zeros(whole.shape, int)
    size[0], size[:, 0] = whole[0], whole[:, 0]
    for i in range(1, whole.shape[0]):
        for j in range(1, whole.shape[1]):
            if whole[i, j]:
                size[i, j] = 1 + min(size[i - 1, j], size[i, j - 1], size[i - 1, j - 1])
    i, j = np.unravel_index(size.argmax(), size.shape)
    n = size[i, j]
    return height[i - n + 1:i + 1, j - n + 1:j + 1]


def flatten(height) -> np.ndarray:
    """Without the plane that fits best."""
    n, m = height.shape
    v, u = np.mgrid[0:n, 0:m]
    a = np.stack([u.ravel(), v.ravel(), np.ones(n * m)], 1)
    return height - (a @ np.linalg.lstsq(a, height.ravel(), rcond=None)[0]).reshape(n, m)


def slopes(faces, distances, step=1.0) -> np.ndarray:
    """The typical slope between points ``distances`` pixels apart, over all faces and both directions.

    ``step`` is the size of a pixel in the unit of the heights.
    """
    out = []
    for d in distances:
        gaps = [((f[d:] - f[:-d]) ** 2).mean() for f in faces] + [((f[:, d:] - f[:, :-d]) ** 2).mean() for f in faces]
        out.append(np.sqrt(np.mean(gaps)) / (d * step))
    return np.array(out)


def exponent(distances, slope, low, high) -> float:
    """H, from a straight line through log slope against log distance between ``low`` and ``high``."""
    keep = (distances >= low) & (distances <= high)
    return float(1.0 + np.polyfit(np.log(distances[keep]), np.log(slope[keep]), 1)[0])


def our_faces(material, model, count, struck, relief=None) -> list[np.ndarray]:
    """Breaks of slices of the demo's block, in voxels.  ``relief`` is the share of their height that is kept."""
    import torch
    from texsynth.fracnet import RELIEF, Fracture
    folder = os.path.join(ROOT, "pages", "assets", "cut")
    with open(os.path.join(folder, "index.json"), encoding="utf-8") as fh:
        block = next(b for b in json.load(fh)["blocks"] if b["name"] == material)
    atlas, (w, h, d) = np.asarray(Image.open(os.path.join(folder, block["color"])).convert("RGB")), block["size"]
    fracture, faces = Fracture.load(model), []
    for k in range(count):
        z = (k + 1) * d // (count + 1)
        row, col = divmod(z, block["cols"])
        color = atlas[row * h:(row + 1) * h, col * w:(col + 1) * w]
        blow = [(1000 * k + w / 2, h / 2, 1.0)] if struck else []
        faces.append(fracture.predict(fracture.slab(color.copy(), material, 500 + k, 1000 * k, 0, blow)).numpy().astype(float)
                     * (RELIEF if relief is None else relief))
    return faces


def main():
    ap = argparse.ArgumentParser(description="Compare our broken stone faces with scans of real ones.")
    ap.add_argument("--scans", required=True, help="folder with sample_B.ply, sample_G.ply, ...")
    ap.add_argument("--fracture-model", default=os.path.join(ROOT, "models", "fracture_net", "model.pt"))
    ap.add_argument("--relief", type=float, help="share of our height that is kept (default: what objects use; 1 is the network itself)")
    ap.add_argument("--faces", type=int, default=12, help="faces per material of ours")
    ap.add_argument("--width", type=float, nargs="+", default=(100.0, 200.0), help="widths in mm a block could stand for")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "real_breaks"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    table = {}
    for key, rock in ROCKS.items():
        cache = os.path.join(a.out, f"{rock.replace(' ', '_')}.npy")
        if os.path.exists(cache):
            face = np.load(cache)
        else:
            face = flatten(inner_square(height_map(read_points(os.path.join(a.scans, f"sample_{key}.ply")))))
            np.save(cache, face.astype(np.float32))
        n = len(face)
        d = np.unique(np.geomspace(1, n // 4, 24).astype(int))
        s = slopes([face], d, STEP)
        table[rock] = {"kind": "real", "side_mm": n * STEP, "height_rms_mm": float(face.std()), "range_mm": float(np.ptp(face)),
                       "distance_mm": (d * STEP).tolist(), "slope": s.tolist(),
                       "slope_1mm": float(np.interp(1.0, d * STEP, s)), "H": exponent(d * STEP, s, 0.5, 10.0)}
        print(rock, {k: round(v, 3) for k, v in table[rock].items() if isinstance(v, float)}, flush=True)
    for material in ("marble", "dark_rock"):
        for struck in (False, True):
            faces = [flatten(f) for f in our_faces(material, a.fracture_model, a.faces, struck, a.relief)]
            d = np.unique(np.geomspace(1, min(faces[0].shape) // 4, 20).astype(int))
            s = slopes(faces, d)
            name = f"ours {material}{' struck' if struck else ''}"
            table[name] = {"kind": "ours", "height_rms_voxels": float(np.mean([f.std() for f in faces])), "distance_voxels": d.tolist(),
                           "slope": s.tolist(), "slope_1voxel": float(s[0]), "H": exponent(d, s, 2, 20)}
            print(name, {k: round(v, 3) for k, v in table[name].items() if isinstance(v, float)}, flush=True)
    # A block as wide as --width has voxels of a known size, and at that size ours and the real ones can be compared.
    for width in a.width:
        voxel = width / 224.0
        ours = np.mean([t["slope_1voxel"] for t in table.values() if t["kind"] == "ours"])
        real = {name: float(np.interp(voxel, t["distance_mm"], t["slope"])) for name, t in table.items() if t["kind"] == "real"}
        print(f"a block {width:.0f} mm wide: slope over one voxel {ours:.2f} for ours,", ", ".join(f"{k} {v:.2f}" for k, v in real.items()),
              f"-> ours is {ours / np.mean(list(real.values())):.1f} times as steep on average", flush=True)
    with open(os.path.join(a.out, "table.json"), "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=1)


if __name__ == "__main__":
    main()
