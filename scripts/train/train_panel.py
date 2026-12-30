"""Train the network that breaks walls, roofs and floors (src/texsynth/panelnet.py) on simulated blows (panel.py).

    python scripts/train/train_panel.py --hours 2 --out runs/panel --device gpu

New blows are simulated all the time and go into a pool the network learns from, so it hardly ever sees one twice.
The joints of six in ten of the brick, stone, tile and wood panels (rotten wood too) are read from the height maps of the
village's own materials.  A fixed set of blows is kept out and scored every minute; the best weights are kept.
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texsynth import panel, panelnet
from texsynth.device import pick_device

HEIGHTS = {"brick": ("random_bricks_thick", "castle_brick_broken_06"), "stone": ("seaworn_sandstone_brick", "cobblestone_floor_08"),
           "tile": ("clay_roof_tiles_02", "red_slate_roof_tiles_01"), "wood": ("wooden_floor_01", "distressed_painted_planks", "pine"),
           "rotten": ("rough_pine_door", "wooden_floor_01")}


def material_heights(shared, device):
    from train_village import load_examples
    names = sorted({n for v in HEIGHTS.values() for n in v})
    ex, _ = load_examples(names, shared, device)
    return {k: [ex[n][3].float() for n in v] for k, v in HEIGHTS.items()}


def blows(n, device, gen, heights):
    p = panel.random_panels(n, device, gen, heights)
    broken, speed, _ = panel.strike(p["solid"], p["held"], p["strengths"], p["push"], p["thick"])
    return panel.features(p).half(), panel.targets(p, broken, speed).half(), p["kind"]


def borders(x):
    """1 where a cell and its right (lower) neighbour are both solid: the borders that can crack."""
    s = (x[:, 2] > 0.5).float()
    r = torch.zeros_like(s); r[:, :, :-1] = s[:, :, :-1] * s[:, :, 1:]
    d = torch.zeros_like(s); d[:, :-1] = s[:, :-1] * s[:, 1:]
    return torch.stack([r, d], 1)


def loss_of(y, t, x):
    on, crack = borders(x), t[:, :2]
    weight = on * (1 + 5 * crack)
    l_c = (F.binary_cross_entropy_with_logits(y[:, :2], crack, reduction="none") * weight).sum((1, 2, 3)) / on.sum((1, 2, 3)).clamp(min=1)
    solid = (x[:, 2] > 0.5).float()
    l_s = (F.smooth_l1_loss(y[:, 2], t[:, 2], reduction="none", beta=0.1) * solid * (1 + 10 * t[:, 2].abs())).sum((1, 2)) / solid.sum((1, 2)).clamp(min=1)
    return l_c, l_s


@torch.no_grad()
def score(net, X, T, kinds):
    y = torch.cat([net(X[i:i + 256].float()) for i in range(0, len(X), 256)])
    x, t = X.float(), T.float()
    l_c, l_s = loss_of(y, t, x)
    on = borders(x) > 0.5
    said, true = (y[:, :2] > 0) & on, (t[:, :2] > 0.5) & on
    f1 = lambda m: float(2 * (said[m] & true[m]).sum() / (said[m].sum() + true[m].sum()).clamp(min=1))
    # a crack one cell from the true one is as good for the game
    near = lambda a: F.max_pool2d(a.float(), 3, 1, 1) > 0.5
    f1n = lambda m: float(((said[m] & near(true[m])).sum() / said[m].sum().clamp(min=1) + (true[m] & near(said[m])).sum() / true[m].sum().clamp(min=1)) / 2)
    out = {k: (round(f1(kinds == i), 3), round(f1n(kinds == i), 3)) for i, k in enumerate(panel.KINDS)}
    return float(l_c.mean() + l_s.mean()), float(l_s.mean()), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", default=os.path.join(ROOT, "models", "universal_height", "model.pt"))
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--pool", type=int, default=40000)
    ap.add_argument("--first", type=int, default=12000, help="blows simulated before the training starts")
    ap.add_argument("--sim-batch", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--widths", default=",".join(str(w) for w in panelnet.WIDTHS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = pick_device(a.device); os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    gen = torch.Generator(device=dev); gen.manual_seed(77)
    heights = material_heights(a.shared, dev)
    t0 = time.time()
    Xh, Th, Kh = blows(1024, dev, gen, heights)
    print(f"held out: 1024 blows, simulated in {time.time() - t0:.1f}s; cracked borders {float((Th[:, :2] > 0.5).float().mean()):.3f}", flush=True)
    X = torch.empty((a.pool,) + Xh.shape[1:], dtype=torch.float16, device=dev); T = torch.empty((a.pool,) + Th.shape[1:], dtype=torch.float16, device=dev)
    made = 0

    def add():
        nonlocal made
        x, t, _ = blows(a.sim_batch, dev, gen, heights)
        i = torch.arange(made, made + len(x), device=dev) % a.pool
        X[i], T[i] = x, t; made += len(x)
    while made < a.first:
        add()
    print(f"{made} blows after {time.time() - t0:.0f}s", flush=True)
    torch.manual_seed(1)
    net = panelnet.PanelNet(tuple(int(w) for w in a.widths.split(","))).to(dev)
    ema = panelnet.PanelNet(net.widths).to(dev); ema.load_state_dict(net.state_dict())
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    start, step, best, log, told = time.time(), 0, 1e9, [], 0.0
    while True:
        done = (time.time() - start) / (a.hours * 3600)
        if done >= 1:
            break
        if step % 60 == 0 and done < 0.93:
            add()
        lr = a.lr * min(1, (step + 1) / 300) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        for g in opt.param_groups:
            g["lr"] = lr
        i = torch.randint(0, min(made, a.pool), (a.batch,), device=dev)
        x, t = X[i].float(), T[i].float()
        l_c, l_s = loss_of(net(x), t, x)
        loss = l_c.mean() + l_s.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        with torch.no_grad():
            k = min(0.999, step / (step + 50))
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - k)
        if time.time() - told > 60:
            told = time.time()
            l, ls, by = score(ema, Xh, Th, Kh)
            log.append({"step": step, "made": made, "seconds": time.time() - start, "loss": l, "speed_loss": ls, "f1": by})
            print(f"step {step:6d} {100 * done:5.1f}%  blows {made}  held-out loss {l:.4f} (speed {ls:.4f})  cracks right (exact, within a cell): {by}", flush=True)
            json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
            if l < best:
                best = l; panelnet.save(os.path.join(a.out, "model.pt"), ema, step=step, loss=l, f1=by)
    print(f"done: {step} steps, {made} blows, best held-out loss {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
