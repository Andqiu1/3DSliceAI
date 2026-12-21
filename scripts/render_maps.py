"""Diffuse, displacement and normal maps of any region, for a trained texture or for ANY photo (encoded on the fly).

    python scripts/render_maps.py runs/proto_J/model.pt --texture brick_wall_006 --x 1000000 --w 1024 -o out/brick
    python scripts/render_maps.py runs/proto_J/model.pt --exemplar my_photo.png -o out/photo --lit

Writes <out>_diff.png (8-bit RGB), <out>_disp.png (16-bit greyscale height, the exemplar's 1-99 % height range
stretched to 0-65535) and <out>_nor.png (OpenGL normals computed from that height).  --lit also writes
<out>_lit.png: the diffuse lit through the normals from four light directions, for checking the maps by eye.
The model must have been trained with height (train_universal.py --height).  A new photo needs only its colour:
the encoder picks the texture, the lattice estimate and colour correction come from the photo too.
--strength is how many pixels of relief a full height range stands for (the normals' steepness); with --normal
(the exemplar's own normal map, plus --disp its height map) it is fitted so the normals match the real ones.
Without either it is estimated from the shading of the photo (or of the generated colour, for --texture), on a
fixed sample region, so every region of the same texture gets the same normals.
"""
import argparse, os, sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from texsynth import checkpoint
from texsynth.color import color_transform
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.maps import fit_strength, generate_maps, lit, load_height, texture_strength
from texsynth.pitch import lattice_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--texture", help="a texture stored in the checkpoint")
    ap.add_argument("--exemplar", help="any texture photo (RGB); encoded with the checkpoint's encoder")
    ap.add_argument("--x", type=int, default=0); ap.add_argument("--y", type=int, default=0)
    ap.add_argument("--w", type=int, default=1024); ap.add_argument("--h", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="default: the seed used in training")
    ap.add_argument("--strength", type=float, default=None, help="normal steepness (default: estimated from the photo's shading)")
    ap.add_argument("--normal", help="the exemplar's OpenGL normal map, to fit --strength (needs --disp)")
    ap.add_argument("--disp", help="the exemplar's height map, to fit --strength")
    ap.add_argument("--no-color-match", action="store_true", help="for --exemplar: skip the colour correction")
    ap.add_argument("--lit", action="store_true", help="also write <out>_lit.png")
    ap.add_argument("--device", default="auto")
    ap.add_argument("-o", "--out", default="maps")
    a = ap.parse_args()
    if bool(a.texture) == bool(a.exemplar):
        sys.exit("give exactly one of --texture and --exemplar")
    device = pick_device(a.device)
    use_exact_gpu_math()
    model, codes, seed = checkpoint.load(a.ckpt, device)
    seed = seed if a.seed is None else a.seed
    if model.cfg.out_ch < 4:
        sys.exit("this model has no height channel: train one with train_universal.py --height")
    color, ex = None, None
    if a.texture:
        if a.texture not in codes:
            sys.exit(f"unknown texture {a.texture!r}; available: {', '.join(sorted(codes))}")
        code = codes[a.texture].to(device)
        lp = checkpoint.load_lattice_params(a.ckpt).get(a.texture) if model.cfg.plattice else None
    else:
        ex = np.asarray(Image.open(a.exemplar).convert("RGB"))
        enc = checkpoint.load_encoder(a.ckpt, device)
        if enc is None:
            sys.exit("this checkpoint has no exemplar encoder")
        with torch.no_grad():
            code = enc.encode(torch.from_numpy(ex.copy()).permute(2, 0, 1).float() / 255.0).to(device)
        lp = lattice_params(ex.astype(np.float64) / 255.0) if model.cfg.plattice else None
        if not a.no_color_match:
            color = color_transform(model, seed, ex, code=code, lattice_params=lp, device=device)
    strength = a.strength
    if a.normal:
        if not a.disp:
            sys.exit("--normal needs --disp (the exemplar's height map) to fit the strength")
        strength = fit_strength(load_height(a.disp), np.asarray(Image.open(a.normal).convert("RGB")))
        print(f"fitted normal strength {strength:.2f}")
    with torch.no_grad():
        if strength is None:
            strength = texture_strength(model, seed, ex, device=device, code=code, lattice_params=lp, color=color)
            print(f"estimated normal strength {strength:.2f}")
        m = generate_maps(model, seed, a.x, a.y, a.w, a.h or a.w, device=device, code=code, lattice_params=lp,
                          color=color, normal_strength=strength)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    Image.fromarray(m["diffuse"]).save(a.out + "_diff.png")
    Image.fromarray(m["height"]).save(a.out + "_disp.png")               # uint16 -> 16-bit greyscale PNG
    Image.fromarray(m["normal"]).save(a.out + "_nor.png")
    if a.lit:
        views = [lit(m["diffuse"], m["normal"], light=L) for L in ((-1, 1, 0.8), (1, 1, 0.8), (1, -1, 0.8), (-1, -1, 0.8))]
        Image.fromarray(np.concatenate(views, axis=1)).save(a.out + "_lit.png")
    print("wrote", ", ".join(a.out + s for s in ("_diff.png", "_disp.png", "_nor.png") + (("_lit.png",) if a.lit else ())),
          f"({a.w}x{a.h or a.w} at {a.x},{a.y}, strength {strength:.2f}, on {device})")


if __name__ == "__main__":
    main()
