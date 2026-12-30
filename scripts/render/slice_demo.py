"""Cut an object with a plane and export the exposed face for both halves.

    python scripts/render/slice_demo.py models/shared_7tex/model.pt --texture marble --normal 0.2 0.1 1 --out outputs/cut
    python scripts/render/slice_demo.py --solid runs/marble_solid/model.pt --normal 0.2 0.1 1 --out outputs/cut

Writes color.png, height.png (16-bit), normal.png and normal_above.png (the
normal map of the face as each half sees it), preview.png (a lit view of the
face), profile.png (a cross-section of the two halves apart and closed) and
one OBJ mesh per half.  Without a checkpoint it uses an untrained generator, which
shows the geometry but not a learned texture.  With --solid the face is read
from a 3D solid texture (scripts/train/train_solid.py) instead, so it continues the
pattern of every other face and cut of the same object.  With --rings it also
writes rings.png, a tinted view of the wood growth-ring field on the same face.
"""
import argparse, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.model import Generator, GenConfig
from texsynth.normals import flip_normals, normal_map_uint8
from texsynth.slicing import (HEIGHT_MAX, CutPlane, cap_mesh, cut_face, flip_faces, ring_field, solid_cut_face,
                              write_obj)
from texsynth.solid import load_solid


def load(path, texture=None):
    """A 2D generator and its texture code from a checkpoint.

    A shared model of many textures (texsynth.checkpoint) needs `texture`.  A single-texture
    model (scripts/train/train_maps.py) has no code."""
    ck = torch.load(path, map_location="cpu")
    model = Generator(GenConfig.from_dict(ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.eval()
    names = ck.get("names")
    if not names:
        return model, None
    codes = {name: model.embed.weight[i].detach().clone() for i, name in enumerate(names)}
    codes.update(ck.get("extra_codes", {}))
    if texture not in codes:
        raise SystemExit(f"{path} holds several textures; pass --texture with one of: {', '.join(codes)}")
    return model, codes[texture]


def lit_preview(color, normal_map, light=(-0.5, 0.6, 0.62)):
    """Shade the color with the normal map, lit from the upper left (+Y is up)."""
    normal = normal_map.astype(np.float32) / 255.0 * 2.0 - 1.0
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    direction = np.asarray(light, np.float32) / np.linalg.norm(light)
    shade = np.clip(normal @ direction, 0, 1)
    return np.clip(color.astype(np.float32) * (0.35 + 0.9 * shade[..., None]), 0, 255).astype(np.uint8)


def ring_preview(rings):
    """Tint the ring coordinate: each ring fades from pale early wood to a dark late-wood line."""
    phase = rings - np.floor(rings)
    late = np.clip((phase - 0.65) / 0.35, 0, 1) ** 2
    early, dark = np.array([214, 170, 110], np.float32), np.array([128, 80, 40], np.float32)
    return (early + (dark - early) * late[..., None]).astype(np.uint8)


def profile_image(height, amplitude_px, gap=40, margin=30):
    """Cross-section along the middle row: the halves pulled apart (left) and closed (right)."""
    row = height[height.shape[0] // 2].astype(np.float32) / HEIGHT_MAX * amplitude_px
    n, top = len(row), int(amplitude_px) + margin
    canvas = Image.new("RGB", (2 * n + 3 * margin, 2 * top + gap + 2 * margin), (18, 20, 22))
    draw = ImageDraw.Draw(canvas)
    for panel, opening in enumerate((gap, 0)):
        x0 = margin + panel * (n + margin)
        mid = canvas.height // 2
        lower = [(x0 + i, mid + opening / 2 + amplitude_px / 2 - row[i]) for i in range(n)]
        upper = [(x, y - opening) for x, y in lower]
        draw.polygon(lower + [(x0 + n - 1, canvas.height - margin), (x0, canvas.height - margin)], fill=(150, 142, 130))
        draw.polygon(upper + [(x0 + n - 1, margin), (x0, margin)], fill=(96, 104, 116))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="2D checkpoint: the shared model, or one from train_maps.py")
    ap.add_argument("--texture", help="which texture of a shared model to use")
    ap.add_argument("--height-ckpt", help="optional displacement-only checkpoint")
    ap.add_argument("--solid", help="3D solid texture checkpoint from train_solid.py; replaces the two above")
    ap.add_argument("--object-seed", type=int, default=7)
    ap.add_argument("--point", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="a point on the cut plane")
    ap.add_argument("--normal", type=float, nargs=3, default=(0.0, 0.0, 1.0))
    ap.add_argument("--size", type=int, default=512, help="face size in pixels")
    ap.add_argument("--ppu", type=float, default=256.0, help="pixels per object unit")
    ap.add_argument("--amplitude", type=float, default=0.12, help="relief depth in object units")
    ap.add_argument("--fracture", type=float, default=0.0,
                    help="0..1: share of hashed fracture noise mixed into a learned relief")
    ap.add_argument("--roughness", type=float, default=0.8)
    ap.add_argument("--stretch", type=int, nargs=2, default=(1, 1), help="elongate relief along u, v")
    ap.add_argument("--mesh-step", type=int, default=4, help="pixels per mesh vertex")
    ap.add_argument("--rings", action="store_true", help="also write rings.png, the wood growth-ring field")
    ap.add_argument("--ring-width", type=float, default=0.06, help="ring width in object units")
    ap.add_argument("--pith-axis", type=float, nargs=3, default=(0.0, 0.0, 1.0), help="trunk direction")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("-o", "--out", default=os.path.join("outputs", "cut"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = pick_device(a.device)
    use_exact_gpu_math()

    if a.solid and (a.ckpt or a.height_ckpt):
        ap.error("--solid replaces the 2D checkpoints; give one or the other")
    code = None
    if a.solid:
        solid_model = load_solid(a.solid)[0]
    elif a.ckpt:
        color_model, code = load(a.ckpt, a.texture)
    else:
        torch.manual_seed(0)
        color_model = Generator(GenConfig()).eval()
        print("no checkpoint given: using an untrained generator")
    height_model = load(a.height_ckpt)[0] if a.height_ckpt else None

    below = CutPlane.from_point_normal(a.point, a.normal, a.ppu)
    above = CutPlane.from_point_normal(a.point, [-c for c in a.normal], a.ppu)   # the other half's view
    half = a.size // 2
    kwargs = dict(roughness=a.roughness, stretch=tuple(a.stretch), device=device, fracture=a.fracture)
    if a.solid:
        face = lambda plane, u0, v0, n, tile: solid_cut_face(plane, a.object_seed, u0, v0, n, n, solid_model,
                                                             tile=tile, **kwargs)
        tiles = (96, 64)
    else:
        face = lambda plane, u0, v0, n, tile: cut_face(plane, a.object_seed, u0, v0, n, n, color_model,
                                                       height_model=height_model, tile=tile, code=code, **kwargs)
        tiles = (512, 192)
    # One pixel of margin all round: the normal map needs each pixel's neighbours.  The other half is
    # generated on its own, from its own description of the plane and with other tiles.
    color, height_wide = face(below, -half - 1, -half - 1, a.size + 2, tiles[0])
    color, height = color[1:-1, 1:-1], height_wide[1:-1, 1:-1]
    _, height_above = face(above, -half, -half, a.size, tiles[1])

    vertices, uvs, faces = cap_mesh(below, height, -half, -half, a.amplitude, a.mesh_step)
    vertices_above, _, faces_above = cap_mesh(above, height_above, -half, -half, a.amplitude, a.mesh_step)
    gap = float(np.abs(vertices - vertices_above).max())

    amplitude_px = a.amplitude * a.ppu
    normal = normal_map_uint8(height_wide, amplitude_px)
    Image.fromarray(color).save(os.path.join(a.out, "color.png"))
    Image.fromarray(height).save(os.path.join(a.out, "height.png"))
    Image.fromarray(normal).save(os.path.join(a.out, "normal.png"))
    Image.fromarray(flip_normals(normal)).save(os.path.join(a.out, "normal_above.png"))
    Image.fromarray(lit_preview(color, normal)).save(os.path.join(a.out, "preview.png"))
    profile_image(height, amplitude_px).save(os.path.join(a.out, "profile.png"))
    if a.rings:
        rings = ring_field(below, a.object_seed, -half, -half, a.size, a.size,
                           pith_axis=a.pith_axis, ring_width=a.ring_width)
        Image.fromarray(ring_preview(rings)).save(os.path.join(a.out, "rings.png"))
    write_obj(os.path.join(a.out, "half_below.obj"), vertices, uvs, faces)
    write_obj(os.path.join(a.out, "half_above.obj"), vertices_above, uvs, flip_faces(faces_above))
    print(f"plane normal {tuple(round(float(c), 4) for c in below.normal)}  offset {below.offset_px} px  seed {below.seed(a.object_seed)}")
    print(f"device {device}")
    print(f"face {a.size}x{a.size} px  mesh {len(vertices):,} vertices, {len(faces):,} triangles per half")
    print(f"largest gap between the two halves: {gap} object units")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
