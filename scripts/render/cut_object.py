"""Make an object, cut it several times with a saw or a hammer, and export every piece.

    python scripts/render/cut_object.py runs/marble_split/model.pt --out outputs/pieces
    python scripts/render/cut_object.py runs/pine_split/model.pt --size 0.8 0.5 0.5 \
        --cut hammer 0  0 0 0  0 0.2 1 --cut saw 1  0.1 0 0  1 0 0
    python scripts/render/cut_object.py runs/marble_split/model.pt --cut strike 0  0.05 0.02 0.25  0 0 -1 --energy 1.5

Each --cut is TOOL PIECE PX PY PZ NX NY NZ: the tool (saw or hammer), the number of the piece to cut,
a point on the plane and its normal, in the object's own units and frame.  Pieces are numbered from 0.
A cut leaves the part below the plane under the old number and gives the part above it the next free
number.  With no --cut it makes a break, a saw cut through one half and a second break through the other.

The tool strike needs no plane: PX PY PZ is the point that is hit and NX NY NZ the direction the blow goes
in.  With --crack-model the crack network (scripts/train/train_cracks.py) decides how many cracks leave that point
and which way they go, or that the piece holds.  Without it a simple rule does: cracks go where the material
is darkest, --energy below 0.8 makes two pieces, below 1.4 three, from there four, and pine hit across its
grain splits in two along it.

The split model (the checkpoint, a 3D solid texture from scripts/train/train_solid.py) makes every face a cut
exposes, and by default the outside too: the outer faces are the same 3D field, so a vein on the outside
goes on around every edge and corner and into every cut.  With --outside texture the texture model (the
shared 2D generator, --texture-model) makes the outside instead, once, when the object is made: six faces
that depend on the object's seed, whose lines do not continue onto the cut faces or around the edges.  A
saw cut is flat.  A hammer break has the relief the model learned, at the depth recorded in the checkpoint.

With --fracture-model a third network takes part: the fracture network (scripts/train/train_fracture.py).
Every hammer cut then records the blow, the point given for the cut and --energy, and the network
predicts the break from the colors of the struck face and the strike.  It works on the pixels of
the cut plane, one voxel per pixel, and the break is drawn at true scale.  It covers stone, not wood.

Writes pieces.json (the record of every piece: material, seed, size and cuts, which is all that has to be
stored), section.png (a slice through the object with the pieces together and pulled apart), the six
outer faces of the new object, and for every piece each of its faces: color, outline mask and an OBJ
mesh, plus 16-bit height and normal map for the cut faces.
"""
import argparse, json, os, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth import checkpoint as shared
from texsynth.cracks import Cracks
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.fracnet import RELIEF, Fracture
from texsynth.objects import HAMMER, SAW, TOOLS, FaceSource, break_depth_of, new_object
from texsynth.slicing import CutPlane, write_obj
from texsynth.solid import load_solid

DEFAULT_CUTS = [[HAMMER, 0, 0, 0, 0, 1, 0.2, 0.1], [SAW, 0, -0.1, 0.02, 0, 0.05, 1, 0.1], [HAMMER, 1, 0.1, -0.03, 0, 0.3, 1, 0.1]]
STRIKE = "strike"                 # a blow at a point, which finds its own cracks
BACKGROUND = (18, 20, 22)
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SIDE = {(axis, sign): "xyz"[axis] + ("p" if sign > 0 else "m") for axis in range(3) for sign in (-1, 1)}


def section_image(pieces, source, axis, spread=0.45, zoom=3):
    """A slice through the middle of the object: the pieces together (left) and pulled apart (right).

    The color is the material on that slice.  Dark lines on the left are the cuts.
    """
    whole = pieces[0]
    ppu, size = whole.pixels_per_unit, np.asarray(whole.size)
    right, up = [a for a in range(3) if a != axis]
    w, h = int(size[right] * ppu) // 2 * 2, int(size[up] * ppu) // 2 * 2
    ii, jj = np.meshgrid(np.arange(w) - w // 2, h // 2 - np.arange(h))
    points = np.zeros((h, w, 3))
    points[..., right], points[..., up] = ii / ppu, jj / ppu

    normal = np.eye(3)[axis]
    plane = CutPlane.from_point_normal((0, 0, 0), normal, ppu)
    u, v = plane.to_pixels(points)
    u0, v0 = int(u.min()), int(v.min())
    color = source.window(plane, whole.seed, u0, v0, int(u.max()) - u0 + 1, int(v.max()) - v0 + 1)[0][v - v0, u - u0]

    owner = np.full((h, w), -1)
    for number, piece in enumerate(pieces):
        owner[piece.inside(points, source)] = number
    together = color.copy()
    edge = np.zeros((h, w), bool)
    edge[:, 1:] |= owner[:, 1:] != owner[:, :-1]
    edge[1:, :] |= owner[1:, :] != owner[:-1, :]
    together[edge | (owner < 0)] = BACKGROUND

    centres = np.array([piece.centre() for piece in pieces])
    shift = np.rint((centres - centres.mean(0)) * ppu * spread).astype(int)
    pad = int(np.abs(shift[:, [right, up]]).max()) + 12
    apart = np.full((h + 2 * pad, w + 2 * pad, 3), BACKGROUND, np.uint8)
    for number in range(len(pieces)):
        rows, cols = np.nonzero(owner == number)
        apart[rows + pad - shift[number, up], cols + pad + shift[number, right]] = color[rows, cols]

    sheet = np.full((h + 2 * pad, w + 2 * pad + apart.shape[1], 3), BACKGROUND, np.uint8)
    sheet[pad:pad + h, pad:pad + w] = together
    sheet[:, w + 2 * pad:] = apart
    sheet = np.repeat(np.repeat(sheet, zoom, 0), zoom, 1)             # whole pixels, so the cut lines stay sharp
    return Image.fromarray(sheet), np.bincount(owner[owner >= 0], minlength=len(pieces)) / max((owner >= 0).sum(), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt", help="the split model: a 3D solid texture checkpoint from train_solid.py")
    ap.add_argument("--outside", choices=("solid", "texture", "none"), default="solid",
                    help="what makes the outside: the split model's solid (default), the 2D texture model, or nothing")
    ap.add_argument("--texture-model", default=os.path.join(ROOT, "models", "shared_7tex", "model.pt"),
                    help="with --outside texture: the texture model, the shared 2D generator")
    ap.add_argument("--texture", help="with --outside texture: its texture to use (default: the material of the split model)")
    ap.add_argument("--object-seed", type=int, default=7, help="another seed gives another object of the same material")
    ap.add_argument("--size", type=float, nargs=3, default=(0.7, 0.5, 0.5), help="the uncut box in object units")
    ap.add_argument("--ppu", type=float, default=256.0, help="pixels (voxels) per object unit")
    ap.add_argument("--break-depth", type=float, help="relief depth of a hammer break in object units "
                                                      "(default: what the checkpoint records)")
    ap.add_argument("--fracture-model", help="a fracture network from train_fracture.py: hammer cuts become strikes "
                                             "and the network predicts each break")
    ap.add_argument("--crack-model", help="a crack network from train_cracks.py: it decides where the cracks of a strike go")
    ap.add_argument("--energy", type=float, default=1.0, help="energy of every blow (a strike, or a hammer cut with --fracture-model); 1 is ordinary")
    ap.add_argument("--cut", nargs=8, action="append", metavar=("TOOL", "PIECE", "PX", "PY", "PZ", "NX", "NY", "NZ"),
                    help="one cut; repeat for more (see the top of this file)")
    ap.add_argument("--section", choices="xyz", default="z", help="axis the section picture looks along")
    ap.add_argument("--section-only", action="store_true", help="write pieces.json and section.png, not the faces")
    ap.add_argument("--mesh-step", type=int, default=2, help="pixels per mesh vertex")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("-o", "--out", default=os.path.join("outputs", "pieces"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = pick_device(a.device)
    use_exact_gpu_math()

    model, checkpoint = load_solid(a.ckpt)
    depth = a.break_depth if a.break_depth is not None else break_depth_of(checkpoint, a.ppu)
    material = checkpoint.get("texture", "unknown")
    source = FaceSource.solid(model, device=device)
    energy = None
    if a.fracture_model:
        fracture = Fracture.load(a.fracture_model, device)
        if fracture.handles(material):
            source, energy = FaceSource.broken(source, fracture, material), a.energy
            if a.break_depth is None:
                depth = RELIEF * fracture.depth / a.ppu  # as steep as breaks of real stone
            print(f"fracture network: {fracture.net.n_params():,} parameters, blows of energy {energy:g}")
        else:
            print(f"fracture network: no toughness recipe for {material}, so hammer cuts keep the learned relief")
    cracks = Cracks.load(a.crack_model) if a.crack_model else None
    pieces = [new_object(material, a.object_seed, a.size, a.ppu, depth)]
    skin = FaceSource.solid(model, device=device) if a.outside == "solid" else None
    if a.outside == "texture":
        texture_model, codes, _ = shared.load(a.texture_model)
        name = a.texture or material
        if name not in codes:
            ap.error(f"{a.texture_model} has no texture {name!r}; pass --texture with one of: {', '.join(codes)}")
        skin = FaceSource.planar(texture_model, code=codes[name], device=device)
    print(f"object: {material}, seed {a.object_seed}, {' x '.join(f'{s:g}' for s in a.size)} units at {a.ppu:g} px per unit, "
          f"break depth {depth:.3f} units ({depth * a.ppu:.0f} px), device {device}")

    for tool, number, *values in a.cut or DEFAULT_CUTS:
        if tool not in TOOLS + (STRIKE,):
            ap.error(f"tool must be one of {', '.join(TOOLS + (STRIKE,))}, not {tool}")
        number, values = int(number), [float(x) for x in values]
        if not 0 <= number < len(pieces):
            ap.error(f"there is no piece {number} yet: pieces are 0 to {len(pieces) - 1}")
        piece = pieces[number]
        try:
            if tool == STRIKE:
                parts = piece.strike(values[:3], values[3:], a.energy, source, cracks=cracks, skin=skin)
            else:
                parts = (piece.saw(values[:3], values[3:]) if tool == SAW
                         else piece.hammer(values[:3], values[3:], energy=energy))
        except ValueError as error:
            ap.error(f"cut {tool} on piece {number}: {error}")
        if len(parts) == 1:
            print(f"{tool}: piece {number} held")
            continue
        pieces[number] = parts[0]
        pieces.extend(parts[1:])
        print(f"{tool}: piece {number} -> pieces {', '.join(map(str, [number, *range(len(pieces) - len(parts) + 1, len(pieces))]))}")

    with open(os.path.join(a.out, "pieces.json"), "w", encoding="utf-8") as file:
        json.dump({"checkpoint": a.ckpt, "pieces": [piece.to_dict() for piece in pieces]}, file, indent=1)

    start = time.time()
    if skin is not None and not a.section_only:
        # The outside is made here, once, before any cut, and never again: pieces keep their part of it.
        for key, face in new_object(material, a.object_seed, a.size, a.ppu, depth).outer_faces(skin).items():
            rows, cols = np.nonzero(face.mask)
            Image.fromarray(face.color[rows.min():rows.max() + 1, cols.min():cols.max() + 1]).save(
                os.path.join(a.out, f"object_side_{SIDE[key]}_color.png"))
        print(f"outside: six faces from the {'solid' if a.outside == 'solid' else 'texture model'} in {time.time() - start:.0f} s")
    sheet, share = section_image(pieces, source, "xyz".index(a.section))
    sheet.save(os.path.join(a.out, "section.png"))
    print(f"section.png in {time.time() - start:.0f} s")

    for number, piece in enumerate(pieces):
        tools = ", ".join(f"{cut.tool} {'below' if side < 0 else 'above'}" for cut, side in piece.sides)
        print(f"piece {number}: {share[number]:.0%} of the section, bounded by {tools or 'no cuts'}")
        if a.section_only:
            continue
        for index, face in piece.faces(source).items():
            stem = os.path.join(a.out, f"piece{number}_cut{index}")
            Image.fromarray(face.color).save(stem + "_color.png")
            Image.fromarray(face.height).save(stem + "_height.png")
            Image.fromarray(face.normal_map()).save(stem + "_normal.png")
            Image.fromarray(face.mask.astype(np.uint8) * 255).save(stem + "_mask.png")
            vertices, uvs, triangles = face.mesh(a.mesh_step)
            write_obj(stem + ".obj", vertices, uvs, triangles)
            print(f"  cut {index} ({face.cut.tool}): face {face.mask.shape[1]}x{face.mask.shape[0]} px, "
                  f"{int(face.mask.sum()):,} px on this piece, {len(triangles):,} triangles")
        outside = piece.outer_faces(skin, source) if skin is not None else {}
        for key, face in outside.items():
            stem = os.path.join(a.out, f"piece{number}_side_{SIDE[key]}")
            Image.fromarray(face.color).save(stem + "_color.png")
            Image.fromarray(face.mask.astype(np.uint8) * 255).save(stem + "_mask.png")
            write_obj(stem + ".obj", *face.mesh(a.mesh_step))
        if outside:
            print(f"  outside: {', '.join(SIDE[key] for key in outside)} ({sum(int(f.mask.sum()) for f in outside.values()):,} px)")
    print(f"done in {time.time() - start:.0f} s, wrote {a.out}")


if __name__ == "__main__":
    main()
