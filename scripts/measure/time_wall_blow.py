"""How long one hammer blow on a brick wall takes to simulate (src/texsynth/panel.py), and how long the network
needs for the same wall (panelnet.py).  These are the two times on the first page of the site.

    python scripts/measure/time_wall_blow.py --device cpu
"""
import argparse, os, statistics, sys, time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from texsynth import panel, panelnet
from texsynth.device import pick_device

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--blows", type=int, default=3)
    ap.add_argument("--panel", default=os.path.join(ROOT, "models", "village", "panel.pt"))
    a = ap.parse_args()
    device = torch.device(pick_device(a.device))
    net, gen = panelnet.load(a.panel, device), torch.Generator(device=device).manual_seed(1)
    if device.type == "cuda":                        # the first step on the graphics card compiles the simulation
        p = panel.random_panels(1, device, gen, kind="brick")
        panel.strike(p["solid"], p["held"], p["strengths"], p["push"], p["thick"])

    def timed(work, times=1):
        out = []
        for _ in range(times):
            start = time.perf_counter()
            r = work()
            (r[0][0] if isinstance(r, tuple) else r).sum().item()          # wait for the graphics card
            out.append(time.perf_counter() - start)
        return statistics.median(out)

    slow, fast = [], []
    with torch.no_grad():
        for _ in range(a.blows):
            p = panel.random_panels(1, device, gen, kind="brick")
            slow.append(timed(lambda: panel.strike(p["solid"], p["held"], p["strengths"], p["push"], p["thick"])))
            x = panel.features(p)
            fast.append(timed(lambda: net(x), 9))
    print(f"{device}, {torch.get_num_threads()} threads, {a.blows} blows on brick, medians: "
          f"simulated {statistics.median(slow):.2f} s, network {statistics.median(fast) * 1000:.0f} ms")
