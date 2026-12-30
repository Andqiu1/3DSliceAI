"""The village game's two networks on the processor and on a graphics card: how long they take, and whether both give the same.

    python scripts/measure/time_village_networks.py --textures runs/village_s/model.pt --panel runs/panel/model.pt [--selftest VillageData/selftest.bin]

The game itself runs them through Unreal (Village.SelfTest and "Networks run on the graphics card" in its menu), on Windows.
This runs the same weights in PyTorch, so that a card in a server without a screen can be tried too.
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
PART = 512


def eight(x):
    return (x.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy().astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--selftest", default="")
    ap.add_argument("--runs", type=int, default=40)
    a = ap.parse_args()
    import torch
    from texsynth import checkpoint, panelnet, tile
    from texsynth.device import use_exact_gpu_math
    use_exact_gpu_math()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    model, codes, _ = checkpoint.load(a.textures)
    lattices = checkpoint.load_lattice_params(a.textures)
    names = list(codes)
    seed, which, x, y = 1, 0, PART, 0
    want = None
    if a.selftest:
        raw = open(a.selftest, "rb").read()
        seed, which, x, y = (int(v) for v in np.frombuffer(raw[:32], np.int64))
        want = np.frombuffer(raw[32:], np.uint8).reshape(PART, PART, 4).transpose(2, 0, 1).astype(int)
    lat = lattices.get(names[which], (0,) * 6)
    units = tile.UNITS.get(names[which])
    z, stages, crop = tile.inputs(model, seed, units, (lat[4], lat[5]), x, y, PART)
    grid = torch.randn(1, panelnet.N_IN, panelnet.PATCH, panelnet.PATCH, generator=torch.Generator().manual_seed(1))
    panel = panelnet.load(a.panel).eval()
    seen = {}
    for d in devices:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        wait = torch.cuda.synchronize if d == "cuda" else (lambda: None)
        g, p = model.to(d).eval(), panel.to(d)
        put = (z[None].to(d), codes[names[which]].reshape(1, -1).to(d), [s[None].to(d) for s in stages])
        there = grid.to(d)
        with torch.no_grad():
            for label, run, n in (("a quarter of a texture", lambda: g(put[0], put[1], stages=put[2])[0, :, crop[1]:crop[1] + PART, crop[0]:crop[0] + PART], a.runs if d == "cuda" else 3),
                                  ("a break", lambda: p(there)[0], a.runs if d == "cuda" else 20)):
                first = run()
                run(); wait()
                t = time.perf_counter()
                for _ in range(n):
                    out = run()
                wait()
                took = (time.perf_counter() - t) / n * 1000
                again = bool(torch.equal(first, out))
                name = f"{torch.get_num_threads()} processor threads" if d == "cpu" else torch.cuda.get_device_name()
                print(f"{name}: {label} {took:.2f} ms, the same every time: {again}", flush=True)
                seen[d, label] = out
        if want is not None:
            diff = np.abs(eight(seen[d, "a quarter of a texture"]) - want)
            print(f"  against the game's self-test: largest difference {diff.max()} of 255, {(diff > 1).sum()} numbers off by more than 1")
    if len(devices) > 1:
        c, k = eight(seen["cpu", "a quarter of a texture"]), eight(seen["cuda", "a quarter of a texture"])
        cut = (seen["cpu", "a break"][:2] > 0) != (seen["cuda", "a break"].cpu()[:2] > 0)
        print(f"processor against card: textures differ by {np.abs(c - k).max()} of 255 at most; {int(cut.sum())} of {cut.numel()} cracks differ")


if __name__ == "__main__":
    main()
