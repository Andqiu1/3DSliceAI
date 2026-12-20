"""Render any region of the infinite texture from a trained model.

    python scripts/render.py runs/soil/model.pt --x 1000000 --y -2000 --w 1024 --h 1024 -o out.png
"""
import argparse, os, sys
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from texsynth.device import pick_device, use_exact_gpu_math
from texsynth.model import Generator, GenConfig
from texsynth.region import generate_region


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = Generator(GenConfig.from_dict(ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m.eval(), ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--x", type=int, default=0); ap.add_argument("--y", type=int, default=0)
    ap.add_argument("--w", type=int, default=1024); ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None, help="default: the seed used in training")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("-o", "--out", default="region.png")
    a = ap.parse_args()
    device = pick_device(a.device)
    use_exact_gpu_math()
    model, ck = load(a.ckpt)
    img = generate_region(model, ck["seed"] if a.seed is None else a.seed, a.x, a.y, a.w, a.h, device=device)
    Image.fromarray(img).save(a.out)
    print("wrote", a.out, img.shape, "on", device)
