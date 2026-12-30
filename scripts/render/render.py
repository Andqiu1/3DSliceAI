"""Render any region of the infinite texture from a trained model.

    python scripts/render/render.py runs/shared/model.pt --texture soil --x 1000000 --y -2000 -o out.png
"""
import argparse, os, sys
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth import checkpoint
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.flow import flow_params_for
from texsynth.region import generate_region

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--texture", required=True, help="a texture the model was trained on or fitted with")
    ap.add_argument("--x", type=int, default=0); ap.add_argument("--y", type=int, default=0)
    ap.add_argument("--w", type=int, default=1024); ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None, help="default: the seed used in training")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("-o", "--out", default="region.png")
    a = ap.parse_args()
    device = pick_device(a.device)
    use_exact_gpu_math()
    model, codes, seed = checkpoint.load(a.ckpt)
    if a.texture not in codes:
        sys.exit(f"unknown texture {a.texture!r}; available: {', '.join(codes)}")
    lattice = checkpoint.load_lattice_params(a.ckpt).get(a.texture) if model.cfg.plattice else None
    flow = flow_params_for(model, checkpoint.load_flow_params(a.ckpt), a.texture)
    img = generate_region(model, seed if a.seed is None else a.seed, a.x, a.y, a.w, a.h, code=codes[a.texture].to(device),
                          device=device, lattice_params=lattice, flow_params=flow)[..., :3]      # the color; render_maps.py writes the height too
    Image.fromarray(img).save(a.out)
    print("wrote", a.out, img.shape, "on", device)
