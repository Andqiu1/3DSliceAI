"""Generate a block of a trained solid texture for the cutting demo on the page.

    python scripts/web/export_block.py runs/marble_solid/model.pt runs/pine_solid/model.pt

For each checkpoint from scripts/train/train_solid.py it generates one box of the
unbounded solid and writes it to pages/assets/cut/ as two image atlases of
its z slices: <texture>_color.jpg and <texture>_height.png (8-bit).  Slice k
sits at column k % cols, row k // cols.  index.json lists the blocks for
pages/assets/cut.js, which only slices them; it does not run the network.

--solid-outside names the textures whose outside is the solid itself (default:
marble, dark_rock and pine).  They get no skin file and the entry says
"outside": "solid"; the page then shows the block's own voxels on the six
faces, one 3D texture, so every edge and corner agrees exactly and a vein on
the outside continues onto every cut (docs/marble-splits-and-cube-corners.md,
Idea A).  A 2D skin cannot do that at a cube corner.  No gutters are needed
because the page samples the volume, not an atlas;
texsynth.cube.padded_outer_faces makes them for a consumer that does use an
atlas.

The outside of any other texture is made the way the outside of a new object
is made with a 2D texture (texsynth.objects.Piece.outer_face): by the 2D
texture model, --texture-model, as six faces that depend on the block's seed.
They go to <texture>_skin.jpg, six cells of the same size, face k at column
k % 2, row k // 2, in the order -x, +x, -y, +y, -z, +z.  On the page that
outside comes from the texture model and only the faces a cut exposes come
from the solid, so lines do not continue from one to the other.
--skin-only remakes the outside and leaves the stored blocks as they are,
which takes seconds on a CPU.

"relief" in index.json is how many voxels of height a height value of 1
stands for, and "reliefSource" says where that number comes from.  "photo":
measured from the material's photographed normal map
(texsynth.normals.fit_normal_strength).  "fracture": the scale of the
simulated break the height was trained on (scripts/train/make_fracture_maps.py).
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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import checkpoint as shared
from texsynth.data import load_color_and_height, load_exemplar, map_path
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.normals import angle_between, decode_normals, fit_normal_strength, normals_from_height
from texsynth.objects import FaceSource, new_object
from texsynth.solid import load_solid, solid_block

LABELS = {"soil": "Soil", "pine": "Pine", "dark_rock": "Dark rock", "marble": "Marble", "osb": "Strand board",
          "desert_sand": "Sand", "carved_layer_stack": "Carved stone", "trail": "Trail"}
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


def skin_faces(texture, seed, w, h, d, texture_model, code, device):
    """The outside of a w x h x d block: six faces made by the 2D texture model, on the block's voxels.

    The block is an object record whose frame is the page's: the longest side spans -1 to 1, x runs with the
    columns, y against the rows and z with the slices.  Returns the faces in the order -x, +x, -y, +y, -z, +z,
    each (rows, cols, 3): the x faces are h rows by d columns, the y faces d by w, the z faces h by w.
    """
    ppu = max(w, h, d) / 2.0
    piece = new_object(texture, seed, (w / ppu, h / ppu, d / ppu), ppu, 0.0)
    skin = FaceSource.planar(texture_model, code=code, device=device)
    centre = {0: (np.arange(w) + 0.5 - w / 2) / ppu, 1: (h / 2 - np.arange(h) - 0.5) / ppu,
              2: (np.arange(d) + 0.5 - d / 2) / ppu}                      # where the voxels are, per axis
    across = {0: (2, 1), 1: (0, 2), 2: (0, 1)}                            # the axes along a face's columns and rows
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            face = piece.outer_face(axis, sign, skin)
            col_axis, row_axis = across[axis]
            points = np.zeros((len(centre[row_axis]), len(centre[col_axis]), 3))
            points[..., col_axis] = centre[col_axis][None, :]
            points[..., row_axis] = centre[row_axis][:, None]
            u_axis, v_axis = face.cut.plane.axes
            u = np.floor(points @ u_axis * ppu + 1e-6).astype(int) - face.u0
            v = np.floor(points @ v_axis * ppu + 1e-6).astype(int) - face.v0
            faces.append(face.color[v, u])
    return faces


def skin_atlas(faces):
    """Six cells of one size, face k at column k % 2, row k // 2.  A smaller face is padded by repeating its edge."""
    rows, cols = max(f.shape[0] for f in faces), max(f.shape[1] for f in faces)
    atlas = np.zeros((3 * rows, 2 * cols, 3), np.uint8)
    for k, face in enumerate(faces):
        cell = np.pad(face, ((0, rows - face.shape[0]), (0, cols - face.shape[1]), (0, 0)), mode="edge")
        atlas[(k // 2) * rows:(k // 2 + 1) * rows, (k % 2) * cols:(k % 2 + 1) * cols] = cell
    return atlas, cols, rows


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
    ap.add_argument("ckpts", nargs="*")
    ap.add_argument("--size", type=int, nargs=3, default=(224, 160, 160), metavar=("W", "H", "D"),
                    help="block size in voxels")
    ap.add_argument("--origin", type=int, nargs=3, default=(1_000_000, 0, -500_000), metavar=("X", "Y", "Z"),
                    help="where in the unbounded solid the block is taken from")
    ap.add_argument("--quality", type=int, default=86, help="JPEG quality of the color atlas")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=os.path.join(ROOT, "pages", "assets", "cut"))
    ap.add_argument("--texture-model", default=os.path.join(ROOT, "models", "shared_7tex", "model.pt"),
                    help="the 2D texture model that makes the outside of each block, or 'none' to leave the outside out")
    ap.add_argument("--solid-outside", nargs="*", default=["marble", "dark_rock", "pine"], metavar="TEXTURE",
                    help="textures whose outside is the solid itself, with no 2D skin (default: marble, dark_rock, pine; "
                         "pass the option with no names for none)")
    ap.add_argument("--skin-only", action="store_true",
                    help="remake only the outside of blocks already listed in index.json; the stored blocks stay as they are")
    a = ap.parse_args()
    device = pick_device(a.device)
    use_exact_gpu_math()
    os.makedirs(a.out, exist_ok=True)
    w, h, d = a.size
    cols, rows = atlas_layout(w, h, d)

    texture_model, codes = None, {}
    if a.texture_model != "none":
        texture_model, codes, _ = shared.load(a.texture_model)

    def add_skin(block):
        """Write the outside of a block and record it in its entry."""
        block.pop("skin", None)
        block.pop("outside", None)
        texture = block["name"]
        if texture in a.solid_outside:
            block["outside"] = "solid"
            stale = os.path.join(a.out, f"{texture}_skin.jpg")
            if os.path.exists(stale):
                os.remove(stale)
            print(f"{texture}: outside is the solid itself, so edges and corners agree")
            return
        if texture not in codes:
            if texture_model is not None:
                print(f"{texture}: the texture model has no such texture, so the block keeps the solid's outside")
            return
        start = time.time()
        atlas, cell_w, cell_h = skin_atlas(skin_faces(texture, block["seed"], *block["size"], texture_model,
                                                      codes[texture], device))
        Image.fromarray(atlas).save(os.path.join(a.out, f"{texture}_skin.jpg"), quality=a.quality, optimize=True)
        block["skin"] = {"file": f"{texture}_skin.jpg", "cell": [cell_w, cell_h],
                         "model": os.path.basename(os.path.dirname(os.path.abspath(a.texture_model))),
                         "params": sum(p.numel() for p in texture_model.parameters())}
        print(f"{texture}: outside from the texture model in {time.time() - start:.0f} s, "
              f"{os.path.getsize(os.path.join(a.out, block['skin']['file'])) / 1e6:.2f} MB", flush=True)

    index_path = os.path.join(a.out, "index.json")
    if a.skin_only:
        with open(index_path, encoding="utf-8") as fh:
            blocks = json.load(fh)["blocks"]
        for block in blocks:
            add_skin(block)
        with open(index_path, "w", encoding="utf-8") as fh:
            json.dump({"blocks": blocks}, fh, indent=1)
        print("wrote", index_path)
        return

    if not a.ckpts:
        ap.error("give at least one checkpoint, or --skin-only")
    # Blocks already in the index stay, in their order: a run replaces only the ones it makes again.
    blocks = []
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as fh:
            blocks = json.load(fh)["blocks"]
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
        place = next((i for i, b in enumerate(blocks) if b["name"] == texture), None)
        if place is None:
            blocks.append(block)
        else:
            blocks[place] = block
        add_skin(block)
        megabytes = sum(os.path.getsize(os.path.join(a.out, block[k])) for k in ("color", "height")) / 1e6
        print(f"{texture}: {w} x {h} x {d} voxels in {seconds:.0f} s on {device}, step {block['steps']}, "
              f"{megabytes:.1f} MB, relief {relief:.1f} voxels ({source})", flush=True)

    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump({"blocks": blocks}, fh, indent=1)
    print("wrote", index_path)


if __name__ == "__main__":
    main()
