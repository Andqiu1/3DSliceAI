"""Train the fracture network: a network that predicts how a slab of stone breaks.

    python scripts/train/train_fracture.py --materials marble dark_rock --device gpu --out runs/fracture_net

First it makes examples.  For each one it takes the photographed color of a
material, builds the toughness of a slab under it (texsynth.toughness: weak
seams where the photo is dark, hashed grains, and a few random blows) and
breaks the slab with the fracture model's solver (texsynth.fracture).  The
solver's answer is the height of the least-energy surface.

Then it trains texsynth.fracnet.FractureNet to give that height from the
toughness in one pass.  The loss has three parts: the distance to the
solver's surface, the distance between their slopes, and the fracture energy
of the network's own surface relative to the solver's.  The last part is the
physics itself and needs no solved example.

At the end it measures the network on slabs it never saw: how far its
surface is from the solver's, how its energy compares by the solver's own
measure, alone and after the short polish (texsynth.fracnet.lower_cost), and
how long each takes.  It writes model.pt, examples.pt (the solved slabs, so a second
run can skip the solver), log.json and a picture of solver and network side
by side.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth.data import load_color
from texsynth.device import pick_device, sync
from texsynth.fracnet import STRIDE, FractureNet, lower_cost, surface_cost
from texsynth.fracture import break_surface, break_surface_open, graph_field, surface_energy
from texsynth.toughness import luminance_range, stone_toughness

EDGE = 64                        # the solver wraps the sides of a slab; its answer is not used this close to them


def make_examples(materials, per_material, size, depth, iterations, rng, device):
    """Solved slabs: for each, the logarithm of its toughness (D, S, S), the break (S, S) and the color."""
    examples, luminance = [], {}
    for material in materials:
        color = load_color(material)
        luminance[material] = luminance_range(color)
        for k in range(per_material):
            start = time.time()
            shifted = torch.roll(color, (int(rng.integers(0, color.shape[1])), int(rng.integers(0, color.shape[2]))),
                                 (1, 2))[:, :size, :size]
            if rng.random() < 0.5:
                shifted = shifted.flip(2)
            u0, v0 = (int(c) for c in rng.integers(-(1 << 20), 1 << 20, 2))
            strikes = [(u0 + float(rng.uniform(EDGE, size - EDGE)), v0 + float(rng.uniform(EDGE, size - EDGE)),
                        float(rng.uniform(0.3, 2.0))) for _ in range(int(rng.integers(0, 7)))]
            disorder = float(rng.uniform(0.4, 0.8))
            slab = stone_toughness(shifted, int(rng.integers(0, 1 << 31)), u0, v0, depth, luminance[material],
                                   disorder, strikes, device)
            height = break_surface(slab, iterations=iterations)
            examples.append({"material": material, "log_toughness": slab.log().half(), "height": height.float(),
                             "color": (shifted * 255.0 + 0.5).to(torch.uint8), "strikes": strikes, "origin": (u0, v0)})
            print(f"example {len(examples)}: {material}, {len(strikes)} blows, break spans "
                  f"{float(height.max() - height.min()):.1f} voxels, {time.time() - start:.1f} s", flush=True)
    return examples, luminance


def batch_of(examples, batch, crop, size, rng, device):
    """Random crops of random slabs, turned and flipped: toughness logs (B, D, c, c) and breaks (B, c, c)."""
    xs, ys = [], []
    for _ in range(batch):
        ex = examples[int(rng.integers(0, len(examples)))]
        x0, y0 = (int(c) * STRIDE for c in rng.integers(EDGE // STRIDE, (size - EDGE - crop) // STRIDE + 1, 2))
        x = ex["log_toughness"][:, y0:y0 + crop, x0:x0 + crop].float()
        y = ex["height"][y0:y0 + crop, x0:x0 + crop]
        if rng.random() < 0.5:
            x, y = x.flip(2), y.flip(1)
        if rng.random() < 0.5:
            x, y = x.flip(1), y.flip(0)
        if rng.random() < 0.5:
            x, y = x.transpose(1, 2), y.transpose(0, 1)
        if rng.random() < 0.5:                       # the slab upside down breaks along the mirrored surface
            x, y = x.flip(0), x.shape[0] - y
        xs.append(x)
        ys.append(y)
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def slopes(height):
    return height[..., :, 1:] - height[..., :, :-1], height[..., 1:, :] - height[..., :-1, :]


def full_loss(net, x, y, w_slope, w_energy):
    """The loss of a network that reads whole slabs, on one batch, and its parts for the log: how far its surface
    is from the solver's, how far its slopes are, and its energy against the solver's."""
    guess = net(x)
    toughness = x.exp()
    distance = (guess - y).abs().mean()
    (gx, gy), (tx, ty) = slopes(guess), slopes(y)
    slope = (gx - tx).abs().mean() + (gy - ty).abs().mean()
    energy = (surface_cost(guess.clamp(0.5, net.depth - 0.5), toughness) / surface_cost(y, toughness)).mean()
    return (distance + w_slope * slope + w_energy * energy,
            {"distance": distance.item(), "slope": slope.item(), "energy": energy.item()})


def roughness(height):
    gx, gy = slopes(height)
    return float(torch.sqrt((gx ** 2).mean() + (gy ** 2).mean()))


@torch.no_grad()
def measure(net, held_out, size, iterations, device, polish=50):
    """The network against the solver on slabs kept out of training.

    Energies are by the solver's own measure, taken of each surface as a height field
    (texsynth.fracture.graph_field), and given relative to the solver's surface."""
    rows, lo, hi = [], size // 4, size // 4 + size // 2
    for ex in held_out:
        x = ex["log_toughness"][None, :, lo:hi, lo:hi].float()
        truth = ex["height"][lo:hi, lo:hi]
        toughness = x.exp()
        guess = net(x).clamp(0.5, net.depth - 0.5)
        polished = lower_cost(guess, toughness, polish)[0]
        guess = guess[0]
        energy = lambda height: surface_energy(graph_field(height, net.depth), toughness[0])
        solver = energy(truth)
        rows.append({"material": ex["material"], "blows": len(ex["strikes"]),
                     "error_voxels": float((guess - truth).abs().mean()),
                     "energy_vs_solver": energy(guess) / solver,
                     "polished_energy_vs_solver": energy(polished) / solver,
                     "flat_vs_solver": energy(torch.full_like(truth, net.depth / 2.0)) / solver,
                     "roughness_vs_solver": roughness(guess) / roughness(truth),
                     "polished_roughness_vs_solver": roughness(polished) / roughness(truth),
                     "polished_error_voxels": float((polished - truth).abs().mean())})
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("material", "blows")}
    # Time for one face of 256 x 256 pixels: the network's pass and the solver's steps.
    slab = held_out[0]["log_toughness"][:, lo:lo + 256, lo:lo + 256].float().exp()
    sync(device)
    start = time.time()
    for _ in range(5):
        net(slab.log()[None])
    sync(device)
    mean["network_seconds"] = (time.time() - start) / 5
    start = time.time()
    lower_cost(net(slab.log()[None]), slab[None], polish)
    sync(device)
    mean["network_and_polish_seconds"] = time.time() - start
    start = time.time()
    break_surface_open(slab, iterations=iterations)
    sync(device)
    mean["solver_seconds"] = time.time() - start
    return mean, rows


def lit(color, height):
    """The color (3, H, W) shaded by a height (H, W) in voxels."""
    gx = F.pad(height[:, 2:] - height[:, :-2], (1, 1)) * 0.5
    gy = F.pad(height[2:] - height[:-2], (0, 0, 1, 1)) * 0.5
    normal = F.normalize(torch.stack([-gx, gy, torch.ones_like(gx)]), dim=0)
    light = F.normalize(torch.tensor([-0.5, 0.6, 0.62], device=height.device), dim=0).view(3, 1, 1)
    return (color * (0.3 + 0.95 * (normal * light).sum(0).clamp(0.0, 1.0))).clamp(0.0, 1.0)


@torch.no_grad()
def picture(net, held_out, size, path, crop=384, polish=50):
    """Per slab one row: lit by the solver's break, by the network's, by the network's after the polish, then the three heights."""
    crop = min(crop, size // 2)
    rows, lo = [], (size - crop) // 2
    for ex in held_out:
        x = ex["log_toughness"][None, :, lo:lo + crop, lo:lo + crop].float()
        truth = ex["height"][lo:lo + crop, lo:lo + crop]
        guess = net(x).clamp(0.5, net.depth - 0.5)
        polished = lower_cost(guess, x.exp(), polish)[0]
        guess = guess[0]
        color = ex["color"][:, lo:lo + crop, lo:lo + crop].to(x.device).float() / 255.0
        grey = [(h / net.depth).clamp(0.0, 1.0)[None].expand(3, -1, -1) for h in (truth, guess, polished)]
        rows.append(torch.cat([lit(color, truth), lit(color, guess), lit(color, polished)] + grey, 2))
    sheet = torch.cat(rows, 1).permute(1, 2, 0).cpu().numpy()
    Image.fromarray((sheet * 255.0 + 0.5).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description="Train the network that predicts how a slab of stone breaks.")
    ap.add_argument("--materials", nargs="+", default=["marble", "dark_rock"])
    ap.add_argument("--slabs", type=int, default=24, help="solved slabs per material for training")
    ap.add_argument("--held-out", type=int, default=2, help="more solved slabs per material, kept for measuring")
    ap.add_argument("--size", type=int, default=1024, help="side of a solved slab in pixels")
    ap.add_argument("--depth", type=int, default=32, help="thickness of a slab in voxels")
    ap.add_argument("--iterations", type=int, nargs="+", default=(3200, 1600, 800),
                    help="solver steps per level, coarsest first")
    ap.add_argument("--widths", type=int, nargs=3, default=(48, 64, 96), help="channels at full, half and quarter size")
    ap.add_argument("--dilations", type=int, nargs="+", default=(1, 2, 4, 8, 4, 1),
                    help="dilations of the layers at quarter size")
    ap.add_argument("--examples", help="file of solved slabs to read or write (default: examples.pt in --out)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w-slope", type=float, default=4.0)
    ap.add_argument("--w-energy", type=float, default=1.0)
    ap.add_argument("--polish", type=int, default=50, help="descent steps on the energy after the network, when it is used")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto",
                    help="auto (GPU if there is one), cpu, gpu, or a torch device name such as cuda:1")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "fracture_net"))
    a = ap.parse_args()
    device = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    if device != "cpu":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    cache = a.examples or os.path.join(a.out, "examples.pt")
    settings = {"materials": list(a.materials), "slabs": a.slabs, "held_out": a.held_out, "size": a.size,
                "depth": a.depth, "iterations": list(a.iterations), "seed": a.seed}
    kept = torch.load(cache, map_location=device, weights_only=False) if os.path.exists(cache) else None
    if kept is not None and kept["settings"] == settings:
        examples, luminance = kept["examples"], kept["luminance"]
        print(f"read {len(examples)} solved slabs from {cache}", flush=True)
    else:
        start = time.time()
        examples, luminance = make_examples(a.materials, a.slabs + a.held_out, a.size, a.depth, tuple(a.iterations),
                                            rng, device)
        torch.save({"settings": settings, "examples": examples, "luminance": luminance}, cache)
        print(f"solved {len(examples)} slabs in {time.time() - start:.0f} s", flush=True)
    per = a.slabs + a.held_out
    held_out = [ex for i, ex in enumerate(examples) if i % per >= a.slabs]
    train = [ex for i, ex in enumerate(examples) if i % per < a.slabs]

    net = FractureNet(a.depth, a.widths, a.dilations).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    print(f"network: {net.n_params():,} parameters, {len(train)} slabs to learn from, {len(held_out)} held out", flush=True)
    log, start = [], time.time()
    summary = rows = None                    # the last step's measurement, kept for model.pt
    for step in range(1, a.steps + 1):
        for group in opt.param_groups:
            group["lr"] = a.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * step / a.steps)))
        x, y = batch_of(train, a.batch, a.crop, a.size, rng, device)
        loss, parts = full_loss(net, x, y, a.w_slope, a.w_energy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == a.steps:
            row = {"step": step, **parts, "seconds": time.time() - start}
            if step % 1000 == 0 or step == a.steps:
                net.eval()
                summary, rows = measure(net, held_out, a.size, tuple(a.iterations), device, a.polish)
                row["held_out"] = summary
                picture(net, held_out, a.size, os.path.join(a.out, f"samples_step{step}.png"), polish=a.polish)
                net.train()
            log.append(row)
            print(json.dumps(row), flush=True)

    net.eval()
    if summary is None:                      # no steps: measure the untrained network
        summary, rows = measure(net, held_out, a.size, tuple(a.iterations), device, a.polish)
    torch.save({"kind": "fracture", "cfg": net.config(), "state": {k: v.cpu() for k, v in net.state_dict().items()},
                "luminance": luminance, "disorder": 0.6, "polish": a.polish, "materials": list(a.materials), "step": a.steps,
                "params": net.n_params(), "solver_iterations": list(a.iterations), "held_out": summary},
               os.path.join(a.out, "model.pt"))
    with open(os.path.join(a.out, "log.json"), "w", encoding="utf-8") as fh:
        json.dump({"settings": settings, "summary": summary, "held_out": rows, "log": log}, fh, indent=1)
    print("held out:", json.dumps(summary), flush=True)
    print("wrote", os.path.join(a.out, "model.pt"), flush=True)


if __name__ == "__main__":
    main()
