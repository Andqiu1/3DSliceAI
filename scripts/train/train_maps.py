"""Train color and height together on one material's real maps.

    python scripts/train/train_maps.py --texture marble --steps 3000

The generator gets a fourth output channel: channels 0 to 2 are color and
channel 3 is height.  A cut face made from this model (scripts/render/slice_demo.py)
then takes its relief from the network instead of from hashed fractal noise.

The loss is the sliced Wasserstein distance between patches of the generated
stack and patches of the exemplar stack, color and height together, which keeps
the two maps aligned.  It needs no paired data and no pretrained network.
--w-vgg adds the VGG feature loss of train.py on the color channels; that needs
torchvision and the weights from scripts/train/fetch_vgg.py (train.py balances the
two with --w-vgg 1 --w-patch 0.02).
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth.data import load_color_and_height
from texsynth.device import pick_device
from texsynth.loss import VGGSlicedLoss, fit_whiteners, multiscale_swd
from texsynth.model import GenConfig, Generator
from texsynth.region import generate_region
from train import exemplar_crop, noise_batch, random_align


def save_sample(model, seed, path, size=384):
    """Write one generated region as an image: color on the left, height on the right."""
    region = generate_region(model, seed, 0, 0, size, size)             # uint8 (size, size, 4)
    height = np.repeat(region[..., 3:4], 3, axis=2)
    Image.fromarray(np.concatenate([region[..., :3], height], axis=1)).save(path)


def main():
    ap = argparse.ArgumentParser(description="Train color and height together on one material's real maps.")
    ap.add_argument("--texture", default="marble")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--white-eps", type=float, default=1e-2, help="patch whitening strength (0 = off)")
    ap.add_argument("--w-patch", type=float, default=1.0, help="weight of the patch loss on color + height")
    ap.add_argument("--w-vgg", type=float, default=0.0, help="weight of the VGG feature loss on color (0 = off)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch's default)")
    ap.add_argument("--save-every", type=int, default=250, help="steps between checkpoints and sample images")
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=None, help="output folder (default runs/<texture>_maps)")
    a = ap.parse_args()
    device = pick_device(a.device)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    out = a.out or os.path.join("runs", f"{a.texture}_maps")
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(0)
    rng = random.Random(0)
    exemplar, height_range = load_color_and_height(a.texture)
    whiteners = fit_whiteners(exemplar, eps=a.white_eps) if a.white_eps > 0 else None
    vgg = VGGSlicedLoss().to(device) if a.w_vgg > 0 else None
    model = Generator(GenConfig(out_ch=4)).to(device)
    print(f"{a.texture}: color + height, height range {height_range[0]:.3f} to {height_range[1]:.3f} "
          f"stretched to 0..1  params {model.n_params():,}  device {device}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        z, c = noise_batch(model, a.seed, a.batch, a.patch, rng, device)
        gen = random_align(model(z)[..., c:c + a.patch, c:c + a.patch], rng)     # see train.py
        ref = torch.stack([exemplar_crop(exemplar, gen.shape[-1], rng) for _ in range(a.batch)]).to(device)
        l_patch = multiscale_swd(gen, ref, whiteners)
        l_vgg = vgg(gen[:, :3], ref[:, :3]) if vgg is not None else gen.new_zeros(())
        loss = a.w_patch * l_patch + a.w_vgg * l_vgg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step:5d}  loss {loss.item():.4f} (patch {l_patch.item():.4f} vgg {l_vgg.item():.4f})  "
                  f"height mean {gen[:, 3].mean().item():.3f} std {gen[:, 3].std().item():.3f}  "
                  f"{time.time() - t0:5.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                save_sample(model, a.seed, os.path.join(out, f"sample_{step:05d}.png"))   # moves the model to the CPU
            model.to(device).train()
            torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict(), "texture": a.texture,
                        "seed": a.seed, "maps": ["diff", "disp"], "height_range": list(height_range),
                        "step": step}, os.path.join(out, "model.pt"))


if __name__ == "__main__":
    main()
