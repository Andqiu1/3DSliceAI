"""Cut an object with a plane and export the exposed face for both halves.

    python scripts/slice_demo.py runs/marble/model.pt --normal 0.2 0.1 1 --out outputs/cut

Writes color.png, height.png (16-bit), preview.png (a lit view of the face),
profile.png (a cross-section of the two halves apart and closed) and one OBJ
mesh per half.  Without a checkpoint it uses an untrained generator, which
shows the geometry but not a learned texture.  With --rings it also writes
rings.png, a tinted view of the wood growth-ring field on the same face.
"""
import argparse, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.model import Generator, GenConfig
from texsynth.slicing import HEIGHT_MAX, CutPlane, cap_mesh, cut_face, flip_faces, ring_field, write_obj
from render import load


def lit_preview(color, height, amplitude_px, light=(-0.5, -0.6, 0.62)):
    """Shade the color by the relief, lit from the upper left."""
    z = height.astype(np.float32) / HEIGHT_MAX * amplitude_px
    normal = np.stack([-np.gradient(z, axis=1), -np.gradient(z, axis=0), np.ones_like(z)], -1)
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
    ap.add_argument("ckpt", nargs="?", help="color (or color + displacement) checkpoint from train.py")
    ap.add_argument("--height-ckpt", help="optional displacement-only checkpoint")
    ap.add_argument("--object-seed", type=int, default=7)
    ap.add_argument("--point", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="a point on the cut plane")
    ap.add_argument("--normal", type=float, nargs=3, default=(0.0, 0.0, 1.0))
    ap.add_argument("--size", type=int, default=512, help="face size in pixels")
    ap.add_argument("--ppu", type=float, default=256.0, help="pixels per object unit")
    ap.add_argument("--amplitude", type=float, default=0.12, help="relief depth in object units")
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

    if a.ckpt:
        color_model, _ = load(a.ckpt)
    else:
        torch.manual_seed(0)
        color_model = Generator(GenConfig()).eval()
        print("no checkpoint given: using an untrained generator")
    height_model = load(a.height_ckpt)[0] if a.height_ckpt else None

    below = CutPlane.from_point_normal(a.point, a.normal, a.ppu)
    above = CutPlane.from_point_normal(a.point, [-c for c in a.normal], a.ppu)   # the other half's view
    half = a.size // 2
    kwargs = dict(height_model=height_model, roughness=a.roughness, stretch=tuple(a.stretch), device=device)
    color, height = cut_face(below, a.object_seed, -half, -half, a.size, a.size, color_model, **kwargs)
    _, height_above = cut_face(above, a.object_seed, -half, -half, a.size, a.size, color_model, tile=192, **kwargs)

    vertices, uvs, faces = cap_mesh(below, height, -half, -half, a.amplitude, a.mesh_step)
    vertices_above, _, faces_above = cap_mesh(above, height_above, -half, -half, a.amplitude, a.mesh_step)
    gap = float(np.abs(vertices - vertices_above).max())

    amplitude_px = a.amplitude * a.ppu
    Image.fromarray(color).save(os.path.join(a.out, "color.png"))
    Image.fromarray(height).save(os.path.join(a.out, "height.png"))
    Image.fromarray(lit_preview(color, height, amplitude_px)).save(os.path.join(a.out, "preview.png"))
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
