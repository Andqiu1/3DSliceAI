"""Extend any texture photo, choosing the extender by the kind of texture (texsynth.texture_kind):

- regular or semi-regular (tiles, bricks, planks, pavers, cobblestones): the exemplar patches with their clean-up
  network (texsynth.refine), which copy real pieces of the photo along its lattice and choose one copy where cells
  overlap;
- irregular (rock, soil, bark, marble, sand): the exemplar patches alone, free copies where the higher surface wins
  in a cross-fade (the clean-up network only adds square cuts there, and the universal generator looks less like the
  photo); `--irregular universal` uses the universal generator (scripts/render/render_maps.py) instead.

Writes <out>_diff.png (8-bit RGB), <out>_disp.png (16-bit) and <out>_nor.png (OpenGL), and prints the choice.

usage: python scripts/render/extend_auto.py photo_diff.png [--disp photo_disp.png] --x 1000000 --y 0 --w 1024 -o out/name
       [--kind auto|regular|irregular] [--refine models/refine/model.pt] [--universal models/universal_height/model.pt]
"""
import argparse, os, subprocess, sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from texsynth.device import pick_device                                          # noqa: E402
from texsynth.loss import VGGSlicedLoss                                           # noqa: E402
from texsynth.maps import estimate_strength, exemplar_height, load_height         # noqa: E402
from texsynth.normals import encode_normals, normals_from_height                   # noqa: E402
from texsynth.refine import Refiner, Selector, prepare, refine_region              # noqa: E402
from texsynth.texture_kind import features, regular_probability                    # noqa: E402


def load_refiner(path):
    ck = torch.load(path, map_location="cpu")
    c = ck["cfg"]
    m = (Selector(c["ch"], c["width"], tuple(c["dilations"])) if c.get("arch") == "selector"
         else Refiner(c["ch"], c["width"], tuple(c["dilations"]), c.get("extra", 0)))
    m.load_state_dict(ck["state"])
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--disp", help="the photo's height map, for the patches (default: <photo without _diff>_disp.png if it exists, else flat)")
    ap.add_argument("--x", type=int, default=0); ap.add_argument("--y", type=int, default=0)
    ap.add_argument("--w", type=int, default=1024); ap.add_argument("--h", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="default: 1234 for the patches, the training seed for the universal generator")
    ap.add_argument("--kind", default="auto", choices=["auto", "regular", "irregular"])
    ap.add_argument("--detector", default="models/texture_kind/texture_kind.pt")
    ap.add_argument("--refine", default="models/refine/model.pt", help="clean-up network; 'none' for the patches alone")
    ap.add_argument("--irregular", default="patches", choices=["patches", "universal"],
                    help="extender for irregular textures")
    ap.add_argument("--universal", default="models/universal_height/model.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("-o", "--out", default="maps")
    a = ap.parse_args()
    h = a.h or a.w
    dev = pick_device(a.device)
    rgb = np.asarray(Image.open(a.photo).convert("RGB"), np.float32) / 255
    kind = a.kind
    if kind == "auto":
        p = regular_probability(torch.load(a.detector), features(rgb, VGGSlicedLoss().to(dev).eval(), dev))
        kind = "regular" if p > 0.5 else "irregular"
        print(f"detector: {kind} (probability of regular {p:.2f})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if kind == "irregular" and a.irregular == "universal":
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_maps.py"), a.universal,
               "--exemplar", a.photo, "--x", str(a.x), "--y", str(a.y), "--w", str(a.w), "--h", str(h), "-o", a.out,
               "--device", a.device] + ([] if a.seed is None else ["--seed", str(a.seed)])
        print("universal generator:", " ".join(cmd[1:]))
        subprocess.run(cmd, check=True)
        return
    seed = 1234 if a.seed is None else a.seed
    disp = a.disp or (a.photo.replace("_diff.png", "_disp.png") if a.photo.endswith("_diff.png") else None)
    if disp and os.path.exists(disp):
        eh = exemplar_height(load_height(disp)).numpy().astype(np.float32)
        if eh.shape != rgb.shape[:2]:
            eh = np.asarray(Image.fromarray(eh, mode="F").resize(rgb.shape[1::-1], Image.BILINEAR))
    else:
        eh = np.full(rgb.shape[:2], 0.5, np.float32)
    prep = prepare(rgb, eh)
    # the clean-up network learned on copies along a lattice; free copies (no lattice) are left as the patches give them
    # min-cost seams (prep["quilt"]) already put one copy at each pixel, which is what the network would choose
    model = None if (a.refine == "none" or kind == "irregular" or not prep["lattice"] or prep.get("quilt")) \
        else load_refiner(a.refine).to(dev)
    out = refine_region(model, prep, seed, a.x, a.y, a.w, h, device=dev)
    # normals: the height with a 1 px border, as the rest of the project does, so tiles agree at their edges
    border = refine_region(model, prep, seed, a.x - 1, a.y - 1, a.w + 2, h + 2, device=dev)[..., 3]
    st = estimate_strength(rgb, eh)
    nm = encode_normals(normals_from_height(torch.from_numpy(border.astype(np.float64)), st))      # drops that border
    Image.fromarray((np.clip(out[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)).save(a.out + "_diff.png")
    Image.fromarray((np.clip(out[..., 3], 0, 1) * 65535 + 0.5).astype(np.uint16)).save(a.out + "_disp.png")
    Image.fromarray((nm.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(a.out + "_nor.png")
    print(f"patches{' + ' + os.path.basename(os.path.dirname(a.refine)) if model else ''}: wrote {a.out}_diff/_disp/_nor.png")


if __name__ == "__main__":
    main()
