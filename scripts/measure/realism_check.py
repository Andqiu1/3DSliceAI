"""How easily a small network tells a model's output from the photo: a check that shares nothing with the training loss.

The VGG sliced-Wasserstein distance scores a model with the same statistics it was trained to match, so a model can
score well and still look wrong (round flakes for long strands, smeared cracks). This check trains a small CNN from
scratch, per texture and per model, to tell crops of the photo from crops of the model's output. It trains on the top
half of both images and is tested on the bottom half. No flips, rotations or colour changes, so orientation, sharpness
and colour all count.

Detectability = 2 * (test accuracy - 0.5): 0 means the network cannot tell them apart, 1 means it always can.
Each texture also gets a control, the left half of the photo against its right half, which shows how much of the
score is the photo's own unevenness (lighting, a few large features).

    python scripts/measure/realism_check.py models/shared_7tex/model.pt models/universal_height/model.pt runs/proto_O2/model.pt
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from texsynth import checkpoint  # noqa: E402
from texsynth.device import pick_device, use_exact_gpu_math  # noqa: E402
from texsynth.region import generate_region  # noqa: E402
from texsynth.flow import flow_params_for  # noqa: E402

SEVEN = "osb,pine,dark_rock,marble,desert_sand,soil,carved_layer_stack"


class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [3, 32, 64, 128, 128]
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, stride=1 if i == 0 else 2, padding=1)
                                   for i, (a, b) in enumerate(zip(ch, ch[1:])))
        self.head = nn.Linear(2 * ch[-1], 1)

    def forward(self, x):
        x = x * 2 - 1
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.2)
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1))[:, 0]


def crops(img, n, size, rng):
    """n random size x size crops of img (3, H, W)."""
    H, W = img.shape[1:]
    ys, xs = rng.integers(0, H - size + 1, n), rng.integers(0, W - size + 1, n)
    return torch.stack([img[:, y:y + size, x:x + size] for y, x in zip(ys, xs)])


def detectability(real, fake, dev, size=64, scale=1, steps=600, batch=64, seed=0):
    """real, fake: (3, H, W) float tensors in [0, 1]. Trained on the top halves, tested on the bottom halves."""
    if scale > 1:
        real, fake = (F.avg_pool2d(t[None], scale)[0] for t in (real, fake))
    rt, rb = real[:, :real.shape[1] // 2], real[:, real.shape[1] // 2:]
    ft, fb = fake[:, :fake.shape[1] // 2], fake[:, fake.shape[1] // 2:]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d = Disc().to(dev)
    opt = torch.optim.Adam(d.parameters(), lr=1e-3, betas=(0.5, 0.99))
    y = torch.cat([torch.ones(batch), torch.zeros(batch)]).to(dev)
    for _ in range(steps):
        x = torch.cat([crops(rt, batch, size, rng), crops(ft, batch, size, rng)]).to(dev)
        loss = F.binary_cross_entropy_with_logits(d(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    d.eval(); rng = np.random.default_rng(seed + 99)
    with torch.no_grad():
        pr = d(crops(rb, 512, size, rng).to(dev)) > 0
        pf = d(crops(fb, 512, size, rng).to(dev)) > 0
    acc = (pr.float().mean() + (~pf).float().mean()).item() / 2
    return max(0.0, 2 * (acc - 0.5))


def render(path, name, dev, size=1024):
    model, codes, seed = checkpoint.load(path, dev)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lp = (ck.get("lattice_params") or {}).get(name) if model.cfg.plattice else None
    with torch.no_grad():
        g = generate_region(model, seed, 10**6, 3 * 10**6, size, size, code=codes[name].to(dev), lattice_params=lp, device=dev,
                            flow_params=flow_params_for(model, ck.get("flow_params"), name))
    return torch.from_numpy(np.ascontiguousarray(g[..., :3])).permute(2, 0, 1).float() / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--names", default=SEVEN)
    ap.add_argument("--data", default="assets/materials")
    ap.add_argument("--scales", default="1,4", help="downsampling factors; 64 px crops at each (4 = 256 px of texture)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device); use_exact_gpu_math()
    scales = [int(s) for s in a.scales.split(",")]
    cols = ["control"] + [os.path.basename(os.path.dirname(p)) or p for p in a.ckpts]
    print(f"detectability (0 = can't tell from the photo, 1 = always can), mean of scales {scales} and {a.seeds} seeds")
    print(f"{'texture':20s}" + "".join(f"{c:>20s}" for c in cols))
    table = []
    for n in a.names.split(","):
        ex = torch.from_numpy(np.asarray(Image.open(os.path.join(a.data, f"{n}_diff.png")).convert("RGB")).copy()).permute(2, 0, 1).float() / 255
        W = ex.shape[2]
        pairs = [(ex[:, :, :W // 2], ex[:, :, W // 2:])] + [(ex, render(p, n, dev)) for p in a.ckpts]
        row = [np.mean([detectability(r, f, dev, scale=s, seed=k) for s in scales for k in range(a.seeds)]) for r, f in pairs]
        table.append(row)
        print(f"{n:20s}" + "".join(f"{v:20.2f}" for v in row), flush=True)
    print(f"{'mean':20s}" + "".join(f"{v:20.2f}" for v in np.mean(table, 0)))


if __name__ == "__main__":
    main()
