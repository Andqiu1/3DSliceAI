"""Train small, fast fracture networks that copy a big one: one for whole faces, one for quick previews.

    python scripts/train_fracture_fast.py --teacher runs/fracture_net3/model.pt --device gpu --out runs/fracture_fast

The teacher is a trained fracture network (scripts/train_fracture.py) followed
by its polish (texsynth.fracnet.lower_cost), whose breaks have less energy than
the solver's own.  It labels as many slabs as wanted, so no solver runs here:
the script builds random slabs of stone (texsynth.toughness), breaks each with
the teacher, and trains the students on them.

Students:

- ``full_*``: the same kind of network with fewer channels, trained on the
  teacher's breaks with the same three-part loss as scripts/train_fracture.py
  (distance, slopes, and the energy of its own surface).  These replace the
  teacher where a whole face is worked out.
- ``preview``: a network for a quick first break.  Its input is the slab
  sampled at every 2nd or 4th pixel, the middle one of each 2 x 2 or 4 x 4
  block, so a game builds 4 or 16 times fewer voxels for it.  It learns the
  teacher's break averaged over the same blocks, so spread back over the face
  it lands near the full break.

It writes one model.pt per student (the checkpoint format of
scripts/train_fracture.py, so the export scripts read it) and log.json, which
compares each student with the teacher on slabs it never saw.  Both are written
again at every held-out measure, so a run that is stopped keeps its students.

--init starts students from an earlier run's checkpoints of the same widths.
--until (an ISO time, UTC) or --hours fits the run into the time left: after
200 steps the speed is measured and the step count (and the learning rate's
schedule) cut to what fits.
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

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth.data import load_color_and_height
from texsynth.device import pick_device
from texsynth.fracnet import Fracture, FractureNet, lower_cost, surface_cost
from texsynth.toughness import block_toughness, slab_from_block, stone_toughness
from datetime import datetime, timezone


BLOCK = (192, 224, 256)   # lattice points (z, y, x) of a block for slabs read from one, about the Unreal block's


def block_frame(size, rng):
    """A slab's place in a block: its corner, the two directions across it and the normal, in (x, y, z).  Most are
    turned any way, as hammer cracks are; some lie along the block's axes, as chips off its faces do."""
    if rng.random() < 0.3:
        axes = list(np.eye(3)[rng.permutation(3)] * rng.choice([-1.0, 1.0], 3)[:, None])
        u, v, n = axes[0], axes[1], np.cross(axes[0], axes[1])
    else:
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        u = np.cross(n, rng.normal(size=3))
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
    centre = np.array(BLOCK[::-1], dtype=float) * rng.uniform(0.3, 0.7, 3)
    return centre - u * size / 2 - v * size / 2, u, v, n


def crack_lift(size, rng):
    """How far a crack's path stands off its plane along each column: a slant and a slow wave, (S, S) voxels."""
    xs = torch.arange(size, dtype=torch.float32)
    path = float(rng.uniform(-0.4, 0.4)) * (xs - size / 2) \
        + float(rng.uniform(0, 6)) * torch.sin(2 * math.pi * xs / float(rng.uniform(64, 256)) + float(rng.uniform(0, 2 * math.pi)))
    return path.view(1, -1).expand(size, size)


def make_pool(teacher, materials, count, size, polish, rng, device, group=8, grid_share=0.0, per_block=64):
    """Slabs of random stone with the teacher's polished breaks: log toughness (N, D, S, S) half, breaks (N, S, S).

    A share of grid_share of them are read from a block's toughness, turned and bent as a crack's slab is in the
    Unreal plugin (toughness.slab_from_block); a new block every per_block of those."""
    depth = teacher.depth
    colors = {m: load_color_and_height(m)[0][:3].to(device) for m in materials}
    xs, ys = [], []
    block, used = None, 0
    while len(xs) < count:
        batch = []
        for _ in range(min(group, count - len(xs))):
            m = materials[int(rng.integers(0, len(materials)))]
            color = colors[m]
            x0 = int(rng.integers(0, color.shape[2] - size))
            y0 = int(rng.integers(0, color.shape[1] - size))
            crop = color[:, y0:y0 + size, x0:x0 + size]
            if rng.random() < 0.5:
                crop = crop.flip(2)
            spots = [(float(rng.uniform(16, size - 16)), float(rng.uniform(16, size - 16)), float(rng.uniform(0.3, 2.4)))
                     for _ in range(int(rng.integers(0, 5)))]
            if rng.random() < grid_share:
                if block is None or used >= per_block:
                    block = block_toughness(int(rng.integers(0, 1 << 31)), BLOCK, float(rng.uniform(0.4, 0.8)), device)
                    used = 0
                used += 1
                at, u, v, n = block_frame(size, rng)
                batch.append(slab_from_block(block[0], block[1], crop, teacher.meta["luminance"][m], at, u, v, n, depth,
                                             crack_lift(size, rng), spots))
                continue
            u0, v0 = (int(c) for c in rng.integers(-(1 << 20), 1 << 20, 2))
            strikes = [(u0 + a, v0 + b, e) for a, b, e in spots]
            disorder = float(rng.uniform(0.4, 0.8))
            batch.append(stone_toughness(crop, int(rng.integers(0, 1 << 31)), u0, v0, depth,
                                         teacher.meta["luminance"][m], disorder, strikes, device))
        slab = torch.stack(batch)
        with torch.no_grad():
            guess = teacher.net(slab.log()).clamp(0.5, depth - 0.5)
        target = lower_cost(guess, slab, polish)
        xs.extend(slab.log().half().cpu())
        ys.extend(target.float().cpu())
    return torch.stack(xs), torch.stack(ys)


def slopes(height):
    return height[..., :, 1:] - height[..., :, :-1], height[..., 1:, :] - height[..., :-1, :]


def sample(x, step):
    """The middle pixel of every step x step block (the lower right one of the middle four)."""
    return x[..., step // 2::step, step // 2::step]


PREVIEW_INPUT = "sample"   # what a preview network reads: "sample" (sample) or "mean" (each block's mean log toughness)


def coarse(x, step):
    """A preview network's input from a slab's log toughness (B, D, H, W)."""
    return F.avg_pool2d(x, step) if PREVIEW_INPUT == "mean" else sample(x, step)


def simulate_8bit(net, momentum=0.99):
    """Make ``net`` round as its 8-bit export does (scripts/export_unreal_fast.py) while it trains.

    Each layer's input is rounded to 256 levels over its running range (one range per tensor, always holding 0) and
    its weights to 255 levels per output channel; the last layer keeps 32-bit weights, as in the export.  The
    rounding passes gradients straight through, so the network learns breaks that survive it.  Ranges move only in
    training mode.  The state dict does not change, so checkpoints load as before.
    """
    convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
    for i, conv in enumerate(convs):
        conv.seen = None

        def forward(x, conv=conv, last=i == len(convs) - 1):
            if conv.training or conv.seen is None:
                now = torch.stack([x.detach().amin(), x.detach().amax()])
                conv.seen = now if conv.seen is None else momentum * conv.seen + (1 - momentum) * now
            lo, hi = conv.seen[0].clamp(max=0.0), conv.seen[1].clamp(min=0.0)
            scale = (hi - lo).clamp(min=1e-8) / 255.0
            zero = torch.round(-lo / scale)
            xq = (torch.clamp(torch.round(x / scale) + zero, 0, 255) - zero) * scale
            x = x + (xq - x).detach()
            w = conv.weight
            if not last:
                ws = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12) / 127.0
                w = w + (torch.clamp(torch.round(w / ws), -127, 127) * ws - w).detach()
            return conv._conv_forward(x, w, conv.bias)

        conv.forward = forward
    return net


def spread(height, step, shape):
    """Coarse heights (B, h, w) back over the face, linearly between pixel centres, as the game does."""
    return F.interpolate(height[:, None], scale_factor=step, mode="bilinear", align_corners=False)[:, 0, :shape[0], :shape[1]]


def augment(x, y, rng):
    if rng.random() < 0.5:
        x, y = x.flip(3), y.flip(2)
    if rng.random() < 0.5:
        x, y = x.flip(2), y.flip(1)
    if rng.random() < 0.5:
        x, y = x.transpose(2, 3), y.transpose(1, 2)
    if rng.random() < 0.5:                       # the slab upside down breaks along the mirrored surface
        x, y = x.flip(1), x.shape[1] - y
    return x, y


def full_loss(net, x, y, w_slope, w_energy):
    guess = net(x)
    toughness = x.exp()
    distance = (guess - y).abs().mean()
    (gx, gy), (tx, ty) = slopes(guess), slopes(y)
    slope = (gx - tx).abs().mean() + (gy - ty).abs().mean()
    energy = (surface_cost(guess.clamp(0.5, net.depth - 0.5), toughness) / surface_cost(y, toughness)).mean()
    return distance + w_slope * slope + w_energy * energy, {"distance": distance.item(), "energy": energy.item()}


def preview_loss(net, x, y, step, w_slope):
    guess = net(coarse(x, step))
    target = F.avg_pool2d(y[:, None], step)[:, 0]
    distance = (guess - target).abs().mean()
    (gx, gy), (tx, ty) = slopes(guess), slopes(target)
    slope = (gx - tx).abs().mean() + (gy - ty).abs().mean()
    return distance + w_slope * slope, {"distance": distance.item()}


@torch.no_grad()
def measure(teacher, students, xs, ys, device):
    """Each network against the teacher's polished breaks on held-out slabs, in voxels before the game's scaling."""
    depth = teacher.depth
    rows = {}
    def add(name, value):
        rows.setdefault(name, []).append(float(value))
    for x16, y in zip(xs, ys):
        x, y = x16[None].float().to(device), y[None].to(device)
        tough = x.exp()
        energy = lambda h: float(surface_cost(h.clamp(0.5, depth - 0.5), tough) / surface_cost(y, tough))
        err = lambda h: float((h - y).abs().mean())
        t = teacher.net(x).clamp(0.5, depth - 0.5)
        add("teacher alone: error", err(t))
        add("teacher alone: energy", energy(t))
        for step in (2, 4):
            for how, c in (("averaged", F.avg_pool2d(x, step)), ("sampled", sample(x, step))):
                g = lower_cost(teacher.net(c).clamp(0.5, depth - 0.5), c.exp(), 50)
                add(f"teacher, {how} 1/{step} + polish, spread: error", err(spread(g, step, y.shape[1:])))
        for name, net in students.items():
            if name.startswith("preview"):
                for step in (2, 4):
                    g = spread(net(coarse(x, step)).clamp(0.5, depth - 0.5), step, y.shape[1:])
                    add(f"{name} 1/{step}, spread: error", err(g))
                    add(f"{name} 1/{step}, spread: energy", energy(g))
                continue
            g = net(x).clamp(0.5, depth - 0.5)
            add(f"{name} alone: error", err(g))
            add(f"{name} alone: energy", energy(g))
            for steps in (20, 50):
                p = lower_cost(g, tough, steps)
                add(f"{name} + polish {steps}: error", err(p))
                add(f"{name} + polish {steps}: energy", energy(p))
    return {k: round(float(np.mean(v)), 4) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser(description="Train small fracture networks from a big one.")
    ap.add_argument("--teacher", required=True, help="model.pt of a trained fracture network")
    ap.add_argument("--materials", nargs="+", default=None, help="default: the teacher's")
    ap.add_argument("--pool", type=int, default=1600, help="labelled slabs to train on")
    ap.add_argument("--held-out", type=int, default=24)
    ap.add_argument("--grid-share", type=float, default=0.0,
                    help="share of slabs read from a block's toughness, as the Unreal plugin does (toughness.slab_from_block)")
    ap.add_argument("--size", type=int, default=256, help="side of a slab in pixels")
    ap.add_argument("--held-size", type=int, default=384)
    ap.add_argument("--teacher-polish", type=int, default=50)
    ap.add_argument("--full", nargs="*", default=["32,64,96", "24,48,64"], help="widths of the full students (none for none)")
    ap.add_argument("--preview", nargs="*", default=["32,64,96"], help="widths of the preview students (none for none); "
                    "the first is called preview, the others preview_<widths>")
    ap.add_argument("--preview-steps", type=int, nargs="+", default=[2, 4], choices=[2, 4],
                    help="the steps the preview networks learn (with both: a quarter 60%% of the time, half 40%%)")
    ap.add_argument("--preview-input", choices=["sample", "mean"], default="sample",
                    help="what a preview network reads of each step x step block: its middle pixel or its mean")
    ap.add_argument("--init", default=None, help="a run folder: start each student from its model.pt there if the widths match")
    ap.add_argument("--until", default=None, help="finish by this time, e.g. 2026-12-21T17:00Z")
    ap.add_argument("--hours", type=float, default=None, help="finish within this many hours of the start")
    ap.add_argument("--dilations", type=int, nargs="+", default=None, help="default: the teacher's")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--qat", action="store_true",
                    help="train with the 8-bit rounding of the Unreal export (simulate_8bit), so the 8-bit network stays close")
    ap.add_argument("--keep-best", action="store_true",
                    help="write a student only when its held-out error is the lowest so far (a run that diverges keeps its best)")
    ap.add_argument("--w-slope", type=float, default=4.0)
    ap.add_argument("--w-energy", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--device", default="auto", help="auto, cpu or gpu (texsynth.device.pick_device)")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "fracture_fast"))
    a = ap.parse_args()
    global PREVIEW_INPUT
    PREVIEW_INPUT = a.preview_input
    begun = time.time()
    end = None
    if a.hours:
        end = begun + 3600 * a.hours
    if a.until:
        t = datetime.fromisoformat(a.until.replace("Z", "+00:00")).timestamp()
        end = t if end is None else min(end, t)
    device = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    if device != "cpu":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    teacher = Fracture.load(a.teacher, device)
    for p in teacher.net.parameters():
        p.requires_grad_(False)
    materials = a.materials or list(teacher.meta.get("materials") or teacher.meta["luminance"])
    dilations = tuple(a.dilations or teacher.net.dilations)
    start = time.time()
    xs, ys = make_pool(teacher, materials, a.pool, a.size, a.teacher_polish, rng, device, grid_share=a.grid_share)
    hx, hy = make_pool(teacher, materials, a.held_out, a.held_size, a.teacher_polish, np.random.default_rng(a.seed + 1), device,
                       grid_share=a.grid_share)
    print(f"labelled {len(xs)} + {len(hx)} slabs in {time.time() - start:.0f} s", flush=True)

    students = {}
    for widths in a.full:
        w = tuple(int(v) for v in widths.split(","))
        students["full_" + "_".join(map(str, w))] = FractureNet(teacher.depth, w, dilations).to(device)
    for i, widths in enumerate(a.preview or []):
        w = tuple(int(v) for v in widths.split(","))
        students["preview" if i == 0 else "preview_" + "_".join(map(str, w))] = FractureNet(teacher.depth, w, dilations).to(device)
    for k, n in students.items():
        path = os.path.join(a.init, k, "model.pt") if a.init else None
        if path and os.path.exists(path):
            meta = torch.load(path, map_location=device, weights_only=False)
            if tuple(meta["cfg"]["widths"]) == tuple(n.config()["widths"]):
                n.load_state_dict(meta["state"])
                print(f"{k}: started from {path}", flush=True)
    if a.qat:
        for n in students.values():
            simulate_8bit(n)
    opts = {k: torch.optim.AdamW(n.parameters(), lr=a.lr, weight_decay=0.0) for k, n in students.items()}
    for k, n in students.items():
        print(f"{k}: {n.n_params():,} parameters", flush=True)

    def score(summary, k):
        """The held-out error a student is judged by: a preview's at the steps it trains for, a full network's after polish 20."""
        if k.startswith("preview"):
            names = [f"{k} 1/{s}, spread: error" for s in sorted(set(a.preview_steps))]
        else:
            names = [f"{k} + polish 20: error"]
        return float(np.mean([summary[n] for n in names if n in summary] or [math.inf]))

    best = {}

    def save(summary, steps, keep=None):
        for k, net in students.items():
            if keep is not None and k not in keep:
                continue
            meta = {"kind": "fracture", "cfg": net.config(), "state": {n: v.detach().cpu() for n, v in net.state_dict().items()},
                    "luminance": teacher.meta["luminance"], "disorder": teacher.meta.get("disorder", 0.6),
                    "polish": 0 if k.startswith("preview") else 20, "materials": materials, "step": steps, "params": net.n_params(),
                    "teacher": os.path.abspath(a.teacher),
                    "trained_with_8bit_rounding": bool(a.qat),
                    "held_out": {n: v for n, v in summary.items() if n.startswith(k + " ") or n.startswith(k + ",") or n.startswith("teacher")}}
            if k.startswith("preview"):
                meta["preview"] = {"steps": sorted(set(a.preview_steps)), "input": PREVIEW_INPUT,
                                   "sampling": "the mean log toughness of each block" if PREVIEW_INPUT == "mean"
                                   else "the middle pixel of each block (step // 2)"}
            os.makedirs(os.path.join(a.out, k), exist_ok=True)
            torch.save(meta, os.path.join(a.out, k, "model.pt"))
        with open(os.path.join(a.out, "log.json"), "w", encoding="utf-8") as fh:
            json.dump({"settings": vars(a), "summary": summary, "log": log}, fh, indent=1)

    log, start = [], time.time()
    total = a.steps
    step = 0
    while step < total:
        step += 1
        if step == 201 and end is not None:
            per = (time.time() - start) / 200
            fit = int((end - time.time() - 120) / (per * 1.06)) + 200   # room for the held-out measures and saving
            if fit < total:
                total = max(fit, 400)
                print(f"{per:.3f} s a step: {total} steps fit before the end", flush=True)
        lr = a.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(step, total) / total)))
        pick = torch.as_tensor(rng.integers(0, len(xs), a.batch))
        x, y = augment(xs[pick].to(device, non_blocking=True).float(), ys[pick].to(device, non_blocking=True), rng)
        row = {"step": step}
        for k, net in students.items():
            for group in opts[k].param_groups:
                group["lr"] = lr
            if k.startswith("preview"):
                ps = a.preview_steps
                loss, parts = preview_loss(net, x, y, (4 if rng.random() < 0.6 else 2) if len(set(ps)) == 2 else ps[0], a.w_slope)
            else:
                loss, parts = full_loss(net, x, y, a.w_slope, a.w_energy)
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            opts[k].step()
            row[k] = parts
        if step % 500 == 0 or step == total:
            row["seconds"] = round(time.time() - start)
            if step % 3000 == 0 or step == total:
                for n in students.values():
                    n.eval()
                row["held_out"] = measure(teacher, students, hx, hy, device)
                for n in students.values():
                    n.train()
            log.append(row)
            print(json.dumps(row), flush=True)
            if "held_out" in row:
                keep = None
                if a.keep_best:
                    keep = [k for k in students if score(row["held_out"], k) < best.get(k, math.inf)]
                    best.update({k: score(row["held_out"], k) for k in keep})
                    print(f"best so far: {json.dumps({k: round(v, 4) for k, v in best.items()})}; wrote {keep}", flush=True)
                save(row["held_out"], step, keep)

    summary = log[-1]["held_out"]
    print("held out:", json.dumps(summary, indent=1), flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
