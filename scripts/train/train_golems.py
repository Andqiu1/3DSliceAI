"""Train the golems' minds: 132 networks at once, in thousands of small yards (texsynth.golems), by proximal policy optimization.

    python scripts/train/train_golem_body.py --out runs/golem_body --minutes 8 --device gpu        # first: how they move
    python scripts/train/train_golems.py --body runs/golem_body/body.pt --out runs/golems --minutes 60 --device gpu

First every network copies the lessons of texsynth.golem_guide in its own temperament (behaviour cloning, more and more on what follows from
its own decisions).  Then it is on its own and is paid only for what its golem enjoys; the lessons fade out.  Writes minds.pt, golems.bin for the game and report.json with how often each kind did what.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from texsynth import golem_guide as L  # noqa: E402
from texsynth import golems as G  # noqa: E402
from texsynth.device import pick_device  # noqa: E402
from texsynth.golem_body import EASE, Body  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--body", type=Path, required=True)
ap.add_argument("--minutes", type=float, default=60)
ap.add_argument("--device", default="auto")
ap.add_argument("--batch", type=int, default=180, help="golems per network")
ap.add_argument("--rollout", type=int, default=48)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--chunks", type=int, default=5)
ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--spread", type=float, default=0.2, help="how much they try out when the lessons are over")
ap.add_argument("--teach", type=float, default=12, help="minutes of lessons")
ap.add_argument("--lead", type=float, default=1.0, help="share of them that the guide moves at first; 0 to go on from --init")
ap.add_argument("--teach-steps", type=int, default=240, help="steps of learning after every round of lessons, on")
ap.add_argument("--keep", type=int, default=8, help="so many rounds")
ap.add_argument("--anchor", type=float, default=0.15, help="how much the lessons still count when they are over; it fades")
ap.add_argument("--anchor-end", type=float, default=0.01)
ap.add_argument("--init", type=Path)
ap.add_argument("--profile", type=int, default=0, help="stop after so many rounds")
a = ap.parse_args()
dev = pick_device(a.device)
torch.manual_seed(1)
torch.set_float32_matmul_precision("high")
a.out.mkdir(parents=True, exist_ok=True)

P, N = G.COUNT, 6
W = P * a.batch // N
body = Body().to(dev)
body.load_state_dict(torch.load(a.body, map_location=dev))
body.requires_grad_(False)
yard = G.Yard(W, N, device=dev, body=body)
T = G.traits(dev)
actor, critic = G.Minds(P).to(dev), G.Minds(P, 1, (128, 64), 1.0).to(dev)
spread = torch.nn.Parameter(torch.full((P, 1, G.ACTION), math.log(a.spread), device=dev))
with torch.no_grad():
    actor.b[-1][..., 2 + EASE] = 0.6
    actor.b[-1][..., -5] = -0.3                 # says nothing at first
if a.init:
    s = torch.load(a.init, map_location=dev)
    actor.load_state_dict(s["actor"]); critic.load_state_dict(s["critic"]); spread.data.copy_(s["spread"])
params = [*actor.parameters(), *critic.parameters(), spread]
opt = torch.optim.Adam(params, lr=a.lr, eps=1e-5)


def deal():
    """Which network plays which golem: every network the same number of golems, in yards of any mix."""
    who = torch.arange(P, device=dev).repeat_interleave(a.batch)[torch.randperm(W * N, device=dev)]
    seats = torch.argsort(who, stable=True).view(P, a.batch)
    who = who.view(W, N)
    yard.kind, yard.worker = G.kind_of(who)
    return who, seats


def chosen(mean, act):
    """How likely what it did was, and how much it wavers."""
    s = spread.clamp(-3.0, 0.3)
    return (-0.5 * ((act - mean) / s.exp()) ** 2 - s - 0.919).sum(-1), (s + 1.419).sum(-1)


shelf = []
who, seats = deal()
began, it, log, tally, steps = time.time(), 0, [], {}, 0
gamma, lam = 0.985, 0.95
while True:
    share = (time.time() - began) / 60 / a.minutes
    if share >= 1 or (a.profile and it >= a.profile):
        break
    if it % 40 == 0:
        who, seats = deal()                    # they meet others than before
        yard.reset(torch.ones(W, dtype=torch.bool, device=dev))
    t0 = time.time()
    keep, lessons = {k: [] for k in "xalvrd"}, []
    minutes = (time.time() - began) / 60
    teach = minutes < a.teach
    leads = a.lead * max(0.0, 1 - 1.6 * minutes / a.teach) if teach else 0.0          # how many of them the guide moves
    follows = torch.rand(P, a.batch, 1, device=dev) < leads
    free = max(0.0, (minutes - a.teach) / max(1e-6, a.minutes - a.teach))
    anchor = 1.0 if teach else a.anchor * max(0.0, 1 - 2 * free) + a.anchor_end
    traits = T[who]
    with torch.no_grad():
        for _ in range(a.rollout):
            x = yard.observe().view(W * N, -1)[seats]
            mean = actor(x)
            act = mean + (0.4 if teach else 1.0) * spread.clamp(-3.0, 0.3).exp() * torch.randn_like(mean)
            lp, _ = chosen(mean, act)
            told = L.lesson(yard, traits)
            lessons.append({k: v.flatten(0, 1)[seats] for k, v in told.items()})
            if teach:
                act = torch.where(follows, L.answer(told).flatten(0, 1)[seats] + 0.1 * torch.randn_like(act), act)
            back = torch.empty(W * N, G.ACTION, device=dev)
            back[seats.flatten()] = act.view(-1, G.ACTION)
            old = yard.age.clone()
            r, c = yard.step(back.view(W, N, -1), traits)
            done = (yard.age < old)[:, None].expand(W, N).reshape(-1)[seats]
            for k, v in zip("xalvrd", (x, act, lp, critic(x)[..., 0], r.view(-1)[seats], done)):
                keep[k].append(v)
            for k, v in c.items():
                tally[k] = tally.get(k, 0) + v.reshape(-1)[seats].sum(1)
            steps += 1
        last = critic(yard.observe().view(W * N, -1)[seats])[..., 0]
        R, D, V = torch.stack(keep["r"]), torch.stack(keep["d"]).float(), torch.stack(keep["v"])
        A, run = torch.zeros_like(R), torch.zeros_like(last)
        for t in reversed(range(a.rollout)):
            nxt = last if t == a.rollout - 1 else V[t + 1]
            run = R[t] + gamma * nxt * (1 - D[t]) - V[t] + gamma * lam * (1 - D[t]) * run
            A[t] = run
        flat = lambda t: t.transpose(0, 1).flatten(1, 2)
        X, Act, Lp, Adv, Ret = flat(torch.stack(keep["x"])), flat(torch.stack(keep["a"])), flat(torch.stack(keep["l"])), flat(A), flat(A + V)
        Told = {k: flat(torch.stack([l[k] for l in lessons])) for k in lessons[0]}
        Adv = (Adv - Adv.mean(1, True)) / (Adv.std(1, keepdim=True) + 1e-6)
        Adv = Adv.clamp(-6, 6)
    t1 = time.time()
    for g in opt.param_groups:
        g["lr"] = (2 if teach else 1) * a.lr * (max(0.15, 1 - minutes / a.teach) if teach else max(0.05, 1 - free))
    ent = 0.0025 * (1 - 0.8 * free)
    if teach:
        # What is seldom right counts for more, or talking and walking drown out an embrace.
        what = Told["option"]
        often = torch.nn.functional.one_hot(what, 32).float().mean(1)                       # network, option
        rare = (often.clamp(min=1e-4) ** -0.5).clamp(max=12).gather(1, what)
        Told["rare"] = rare / rare.mean(1, keepdim=True)
        shelf.append((X, Told, Ret))
        shelf = shelf[-a.keep:]
        size = X.shape[1] // a.chunks
        plan = [(shelf[torch.randint(len(shelf), ()).item()], torch.randint(X.shape[1], (size,), device=dev)) for _ in range(a.teach_steps)]
    else:
        shelf = []
        plan = [((X, Told, Ret), idx) for _ in range(a.epochs) for idx in torch.randperm(X.shape[1], device=dev).chunk(a.chunks)]
    for (X, Told, Ret), idx in plan:
        x = X[:, idx]
        mean = actor(x)
        if not teach:
            lp, H = chosen(mean, Act[:, idx])
            ratio = (lp - Lp[:, idx]).clamp(-10, 10).exp()
            adv = Adv[:, idx]
        lesson = {k: v[:, idx] for k, v in Told.items()}
        copy = L.loss(mean, lesson)
        copy = (copy * lesson["rare"] if "rare" in lesson else copy).mean(1)
        learn = 0 if teach else -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean(1) - ent * H.mean(1)
        loss = learn + anchor * copy + 0.25 * torch.nn.functional.smooth_l1_loss(critic(x)[..., 0], Ret[:, idx], reduction="none").mean(1)
        loss = loss + 0.002 * (mean.abs() - 2.5).clamp(min=0).pow(2).mean((1, 2))           # numbers that only grow say nothing more
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        for m in (list(actor.parameters()), list(critic.parameters()), *([] if teach else [[spread]])):          # each network's gradient is held in on its own
            size = sum(p.grad.flatten(1).pow(2).sum(1) for p in m).sqrt()
            k = (0.5 / (size + 1e-6)).clamp(max=1)
            for p in m:
                p.grad.mul_(k.view(-1, *[1] * (p.dim() - 1)))
        opt.step()
    it += 1
    if it % 10 == 0 or time.time() - began >= 60 * a.minutes or a.profile:
        per = {k: v / (a.batch * steps * G.STEP / 60) for k, v in tally.items()}
        n = len(G.KINDS) * G.EACH
        line = dict(it=it, minutes=round((time.time() - began) / 60, 1), leads=round(leads, 2), seconds=[round(t1 - t0, 1), round(time.time() - t1, 1)], copy=round(copy.mean().item(), 3), reward=round(R.mean().item(), 4), spread=round(spread.exp().mean().item(), 3), golem={k: round(v[:n].mean().item(), 2) for k, v in per.items()}, worker={k: round(v[n:].mean().item(), 2) for k, v in per.items()})
        print(json.dumps(line), flush=True)
        log.append(line)
        kinds = {k: {q: round(v[i * G.EACH:(i + 1) * G.EACH].mean().item(), 2) for q, v in per.items()} for i, k in enumerate(G.KINDS)}
        kinds.update({"worker_" + k: {q: round(v[n + i * G.EACH_WORKER:n + (i + 1) * G.EACH_WORKER].mean().item(), 2) for q, v in per.items()} for i, k in enumerate(G.KINDS)})
        json.dump(dict(log=log, kinds=kinds), open(a.out / "report.json", "w"), indent=1)
        tally, steps = {}, 0
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), spread=spread.data), a.out / "minds.pt")
        G.write_minds(actor, spread.data.clamp(-3.0, 0.3).exp()[:, 0], a.out / "golems.bin")
