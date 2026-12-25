"""The golems: the rules of their yard, and that the game's own C++ (compiled here) reads and does the same as texsynth.golems."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from texsynth import golem_body as M
from texsynth import golems as G
from texsynth import golem_guide as L
from texsynth.golem_body import read_body

REPO = Path(__file__).resolve().parent.parent
CODE = REPO / "unreal/Village/Source/Village"
MINDS = REPO / "models/village/golems.bin"
BODY = REPO / "models/village/golembody.bin"


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    compiler = next((c for c in ("g++", "clang++", "c++") if shutil.which(c)), None)
    if not compiler:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("golems")
    sources = [CODE / "Private" / f"{n}.cpp" for n in ("VillageGolemBody", "VillageGolemMind", "VillageGolemRig", "VillageBreak", "VillagePlan")] + [REPO / "unreal/Village/Tests/golem_test.cpp"]
    runs = [subprocess.Popen([compiler, "-std=c++17", "-O1", f"-I{CODE / 'Public'}", f"-I{CODE / 'Private'}", "-c", str(s), "-o", str(out / (s.stem + ".o"))]) for s in sources]
    assert not any(r.wait() for r in runs)
    path = out / "golem_test.exe"
    subprocess.run([compiler, *(str(out / (s.stem + ".o")) for s in sources), *(["-static"] if "g++" in compiler and shutil.which("cmd") else []), "-o", str(path)], check=True)
    return path


def state(y):
    """Everything about every yard that its golems can know, in the order golem_test.cpp reads it."""
    one = lambda t: t[..., None].float()
    me = torch.cat([y.p, y.mean, one(y.h), one(y.v), one(y.turn), y.need, one(y.joy), one(y.bored), y.words, y.asks, y.tones, y.tasks, one(y.beat), one(y.tempo), y.shift.flatten(2), y.palm.flatten(2), y.hand.flatten(2),
                    y.fast.flatten(2), y.idle, one(y.eye), y.others.float(), one(y.loud), one(y.fact), y.know.flatten(2), y.known, one(y.hold + 1), one(y.stun), one(y.fond_you), one(y.met_you), one(y.worker), one(y.kind),
                    y.rock, one(y.rock_high), y.feel()], -1)
    two = torch.stack([y.fond, y.met, y.asked, y.fived, y.bout, y.held, y.heard], -1)
    stones = torch.cat([y.stone, one(y.high), one(y.taken), one(y.owner.expand(y.W, -1))], -1)
    rest = torch.cat([y.heap, y.you, torch.stack([y.look, y.your_v, y.swing], -1), y.bad, y.bad_left[:, None], y.music[:, None]], -1)
    return torch.cat([t.flatten(1) for t in (me, two, stones, rest, torch.cat([y.post, one(y.wide)], -1))], 1).numpy().astype("<f4")


@pytest.mark.skipif(not BODY.exists(), reason="no body network")
def test_the_game_does_the_same(program, tmp_path):
    torch.manual_seed(3)
    minds = G.Minds(G.COUNT, last=1.0)
    for p in minds.parameters():                    # as the file keeps them
        p.data = p.data.half().float()
    G.write_minds(minds, torch.ones(G.COUNT, G.ACTION), tmp_path / "minds.bin")
    worlds, steps, N = 120, 40, 6
    y = G.Yard(worlds, N, half=1.5, posts=2, body=read_body(BODY))      # close together, so that much happens
    y.blur, y.live = 0.0, lambda: None
    y.whole[:] = 1e6                                # nothing breaks: where its pieces fall is chance
    who = torch.randint(G.COUNT, (worlds, N))
    who[:, 0] = torch.randint(len(G.KINDS) * G.EACH, G.COUNT, (worlds,))                    # a worker in each
    y.kind, y.worker = G.kind_of(who)
    y.rock = y.p + 0.6 * torch.stack([y.h.cos(), y.h.sin()], -1)
    often = torch.tensor([*range(20), *[M.TALK, M.HEED, M.GUARD, M.STRIKE, M.STRIKE, M.STOOP, M.BEAR, M.PALMS, M.HUG, M.DUCK, M.DUCK] * 2])
    answers = torch.tensor([[M.TALK, M.HEED], [M.TALK, M.HEED], [M.STRIKE, M.GUARD], [M.STRIKE, M.DUCK], [M.STRIKE, M.DUCK], [M.STRIKE, M.EASE], [M.PALMS, M.PALMS], [M.HUG, M.EASE], [M.BEAR, M.EASE]])
    y.known, y.know = torch.rand_like(y.known) * (torch.rand_like(y.known) < 0.5), 6 * torch.rand_like(y.know) - 3
    rows, seen = [], {}
    a = torch.zeros(worlds, N, G.ACTION)
    for t in range(steps):
        before, x = state(y), y.observe()
        with torch.no_grad():
            out = minds(x.reshape(1, -1, G.INPUTS).expand(G.COUNT, -1, -1))[who.flatten(), torch.arange(worlds * N)].view(worlds, N, -1)
        # Those of a yard do the same for a while, face to face, so that hands meet.
        fresh = torch.randn(worlds, N, G.ACTION) * 0.7
        pick = often[torch.randint(len(often), (worlds, 1))].expand(worlds, N)
        pick = torch.where(torch.rand(worlds, N) < 0.35, often[torch.randint(len(often), (worlds, N))], pick)
        pick[1::3] = answers[torch.randint(len(answers), (worlds // 3,))].repeat(1, N // 2)              # some do what goes together
        fresh[..., 2:22] = 1.2 * torch.nn.functional.one_hot(pick, 20)
        a = torch.where((torch.rand(worlds, 1, 1) < 0.1).expand_as(a) | (t == 0), fresh, a)
        j = y.others[..., 0]
        d = y.p.gather(1, j[..., None].expand(worlds, N, 2)) - y.p
        off = torch.remainder(torch.atan2(d[..., 1], d[..., 0]) - y.h + np.pi, 2 * np.pi) - np.pi
        a[..., 0], a[..., 1] = off, (d.norm(dim=-1) - 0.48).clamp(-1, 1)
        a[..., 33], a[..., 34:40] = 3.0, 0.0
        a[..., 40] = torch.where(a[..., 2 + M.TALK] > 1, 2.0, -2.0)
        a[::3] = L.answer(L.lesson(y, G.traits()[who]))[::3]             # every third yard lives by the guide
        _, c = y.step(a, torch.ones(worlds, N, 8))
        for k, v in c.items():
            seen[k] = seen.get(k, 0) + v.sum().item()
        after = state(y)
        for w in range(worlds):
            rows += [before[w], torch.cat([torch.cat([x[w, i], who[w, i, None].float(), out[w, i], a[w, i]]) for i in range(N)]).numpy().astype("<f4"), after[w]]
    np.concatenate([np.array([N, y.K, y.M, steps * worlds, y.half], "<f4"), *rows]).tofile(tmp_path / "trace.bin")
    assert not [f"{k} {seen[k]:.0f}" for k in ("greet", "told", "hit", "parry", "duck", "rude", "lift", "drop", "hurt", "blow") if seen[k] < 3]
    done = subprocess.run([str(program), "same", str(tmp_path / "minds.bin"), str(BODY), str(tmp_path / "trace.bin")], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:]


def test_every_stock_can_be_had(program):
    done = subprocess.run([str(program), "stocks"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:]


def test_bodies(program):
    done = subprocess.run([str(program), "bodies"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:]


@pytest.mark.skipif(not BODY.exists(), reason="no body network")
def test_movement(program):
    done = subprocess.run([str(program), "moves", str(BODY)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:]


def pair(first, then=None, apart=0.48, seconds=3.0):
    """Two that face each other and make these movements: what comes of it."""
    y = G.Yard(1, 4, stones=1, posts=1, body=read_body(BODY))        # and two that stand far off
    y.live = lambda: None
    y.p[0] = torch.tensor([[0.0, 0.0], [apart, 0.0], [-5.0, -5.0], [5.0, 5.0]]); y.h[0] = torch.tensor([0.0, 3.14159, 0.0, 0.0]); y.you[:] = 5.0; y.wide[:] = -9; y.taken[:] = True; y.met[:] = 0; y.met_you[:] = 0
    y.known[:] = 0; y.fond[:] = 0.5; y.need[..., :4] = 0.7
    y.beat[:] = 0.0                                 # in step: hands that clap by turns pass each other
    a = torch.zeros(1, 4, G.ACTION); a[..., 2] = 1.0
    a[0, :2, 2] = 0
    a[0, 0, 2 + first] = a[0, 1, 2 + (first if then is None else then)] = 1.5
    a[..., 1] = -1.0
    a[..., 33] = 2.0                                # attends to the other
    a[..., 40] = -2.0                               # says nothing
    total = {}
    for _ in range(int(seconds / G.STEP)):
        y.observe()
        for k, v in y.step(a, torch.ones(1, 4, 8))[1].items():
            total[k] = total.get(k, 0) + v[0]
        total["fright"] = torch.maximum(total.get("fright", torch.zeros(4)), y.need[0, :, 4])
    return y, total


needs_body = pytest.mark.skipif(not BODY.exists(), reason="no body network")


@needs_body
def test_what_hands_meet():
    """Nothing says that they spar, clap or embrace: it follows from where the hands are."""
    y, c = pair(M.HAIL, apart=1.5)
    assert c["greet"].sum() == 2 and (y.fond[0][[0, 1], [1, 0]] > 0.5).all()
    y, c = pair(M.STRIKE, M.STRIKE)
    assert c["hit"].sum() >= 1 and c["rude"].sum() == 0 and y.bout[0, 0, 1] > 0.05      # a hit pushes them out of each other's reach, and these do not walk
    y, c = pair(M.STRIKE, M.EASE)
    assert c["rude"][0] > 0 and y.fond[0, 1, 0] < 0.5 and c["fright"][1] > 0.2
    y, c = pair(M.STRIKE, M.GUARD)
    assert c["parry"][1] > 0
    y, c = pair(M.PALMS, apart=0.46)
    assert c["five"].sum() == 2
    y, c = pair(M.HUG, M.EASE, apart=0.46)
    assert c["hug"][0] == 1


@needs_body
def test_conversation_needs_a_listener():
    def told(second):
        y = G.Yard(1, 4, stones=1, posts=1, body=read_body(BODY))
        y.live, y.notice = lambda: None, lambda: None
        y.p[0] = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-5.0, -5.0], [5.0, 5.0]]); y.h[0] = torch.tensor([0.0, 3.14159, 0.0, 0.0]); y.known[:] = 0; y.known[0, 0, 0] = 1; y.know[0, 0, 0] = torch.tensor([3.0, 2.0])
        a = torch.zeros(1, 4, G.ACTION); a[..., 2] = 1.0
        a[0, :2, 2] = 0
        a[0, 0, 2 + M.TALK] = a[0, 1, 2 + second] = 1.5; a[..., 1] = -1; a[..., 33] = 2
        a[0, 0, 40], a[0, 1, 40] = 2.0, 2.0 if second == M.TALK else -2.0
        for _ in range(15):
            y.observe(); y.step(a, torch.ones(1, 4, 8))
        return y.known[0, 1, 0].item() > 0, (y.know[0, 1, 0] - torch.tensor([3.0, 2.0])).norm().item()
    ok, off = told(M.HEED)
    assert ok and off < 1.2
    assert not told(M.TALK)[0]                      # both talk: nobody hears a word


@pytest.mark.skipif(not (MINDS.exists() and BODY.exists()), reason="no trained golems")
def test_the_trained_ones_live_together(program):
    done = subprocess.run([str(program), "live", str(MINDS), str(BODY), "10"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
    total = dict(line.split()[:2] for line in done.stdout.split("ALL")[1].splitlines()[1:] if line.strip())
    total = {k: float(v) for k, v in total.items()}
    assert total["greeted"] > 5 and total["told"] > 5 and total["hit"] + total["parried"] + total["ducked"] > 5 and total["blow"] > 20, done.stdout
