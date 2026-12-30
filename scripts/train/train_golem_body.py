"""Train the golems' body network (texsynth.golem_body): what a mind wants in, the posture of the whole body out.

    python scripts/train/train_golem_body.py --out runs/golem_body --minutes 10 --device gpu

It learns from `perform`, movements written down as formulas, on made-up moments: blends of movements, any phase, any place to aim at,
every kind, golems and workers.  Writes body.pt, golembody.bin for the game, and how far it is off for every movement.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from texsynth import golem_body as B  # noqa: E402
from texsynth.device import pick_device  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--device", default="auto")
ap.add_argument("--batch", type=int, default=16384)
ap.add_argument("--lr", type=float, default=2e-3)
a = ap.parse_args()
dev = pick_device(a.device)
torch.manual_seed(2)
a.out.mkdir(parents=True, exist_ok=True)
net = B.Body().to(dev)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
began, it = time.time(), 0
while (share := (time.time() - began) / 60 / a.minutes) < 1:
    for g in opt.param_groups:
        g["lr"] = a.lr * max(0.01, 0.5 + 0.5 * torch.cos(torch.tensor(3.14159 * share)).item())
    m = B.moments(a.batch, dev)
    y = B.perform(**m)
    # Where a hand or a foot is wanted matters as far as it is wanted at all.
    k = torch.ones_like(y)
    for i in range(2):
        q = 13 + 5 * i
        k[:, q:q + 3] = 4 * (0.05 + y[:, q + 3:q + 4])
        q = 23 + 6 * i
        k[:, q:q + 3] = 3 * (0.05 + y[:, q + 3:q + 4])
    loss = (k * torch.nn.functional.smooth_l1_loss(net(B.senses(**m)), y, reduction="none", beta=0.1)).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    it += 1
    if it % 1000 == 0:
        print(it, round((time.time() - began) / 60, 1), f"{loss.item():.5f}", flush=True)
report = {}
with torch.no_grad():
    for w, name in enumerate(B.WORDS):
        m = B.moments(20000, dev)
        m["words"] = torch.nn.functional.one_hot(torch.full((20000,), w, device=dev), B.NW).float()
        if w == B.SWING:
            m["worker"] = torch.ones_like(m["worker"])
        y, p = B.perform(**m), net(B.senses(**m))
        hand = torch.cat([(p[:, q:q + 3] - y[:, q:q + 3]).norm(dim=-1)[y[:, q + 3] > 0.3] for q in (13, 18)]) * B.UNIT
        report[name] = dict(hand_cm=round(hand.mean().item(), 2) if len(hand) else 0, angle=round((p[:, 3:12] - y[:, 3:12]).abs().mean().item(), 4), hips_cm=round((p[:, :3] - y[:, :3]).norm(dim=-1).mean().item() * B.UNIT, 2))
torch.save(net.state_dict(), a.out / "body.pt")
B.write_body(net, a.out / "golembody.bin")
json.dump(report, open(a.out / "body.json", "w"), indent=1)
print(json.dumps(report))
