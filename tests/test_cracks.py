"""The blow simulation, the crack network and the search that reads the cracks off its map."""
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from texsynth import cracks as C
from texsynth.blow import simulate_blow

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def slab(size=48, tough=1.0):
    solid = torch.zeros(1, size, size, dtype=torch.bool)
    solid[:, 4:-4, 4:-4] = True
    return torch.full((1, size, size), float(tough)), solid


def blow(pressure, grain=None, time=900.0, size=48):
    tough, solid = slab(size)
    at = torch.tensor([[size / 2 - 0.5, size / 2 + 0.5]])
    grain = None if grain is None else torch.tensor([grain])
    return simulate_blow(tough, solid, at, torch.tensor([pressure]), grain, time=time)[0], solid[0]


# --- the simulation ----------------------------------------------------------------------------------------

def test_a_weak_blow_leaves_the_piece_whole_and_a_hard_one_cracks_it_to_the_edge():
    weak, solid = blow(0.15)
    hard, _ = blow(1.2)
    rim = solid & ~torch.nn.functional.max_pool2d(1.0 - solid[None].float(), 3, 1, 1)[0].eq(0)
    assert float(weak[rim].max()) < 0.5
    assert float(hard[rim].max()) > 0.9
    assert 0.0 <= float(hard.min()) and float(hard.max()) <= 1.0
    assert not hard[~solid].gt(0.5).any()


def test_wood_splits_along_its_fibres():
    damage, solid = blow(0.8, (C.FIBRE, 0.0), time=1200.0, size=72)     # room for the crack beside the hammer
    broken = (damage > 0.8) & solid
    rows, cols = torch.nonzero(broken, as_tuple=True)
    assert len(rows) and float(cols.float().std()) > 1.8 * float(rows.float().std())


# --- the map around the blow ---------------------------------------------------------------------------------

def crossing(columns, width=1.2):
    """A map of chances with a ridge along each column path."""
    grid = np.arange(C.ANGLES)[None, :]
    chance = np.zeros((C.RINGS, C.ANGLES))
    for path in columns:
        gap = (grid - np.asarray(path)[:, None] + C.ANGLES / 2) % C.ANGLES - C.ANGLES / 2
        chance = np.maximum(chance, np.exp(-0.5 * (gap / width) ** 2))
    return chance


def test_trace_finds_the_ridges_and_their_bends():
    k = np.arange(C.RINGS)
    straight, bent = np.full(C.RINGS, 10.0), 70.0 + 12.0 * np.sin(k / 18.0)
    found = C.trace(crossing([straight, bent]), np.ones((C.RINGS, C.ANGLES)))
    assert len(found) == 2
    found.sort(key=lambda p: p[0] % C.ANGLES)
    for path, true in zip(found, (straight, bent)):
        assert np.abs((path - true + C.ANGLES / 2) % C.ANGLES - C.ANGLES / 2).max() < 1.0


def test_trace_drops_a_crack_that_stops_short_and_ends_at_the_outline():
    chance = crossing([np.full(C.RINGS, 10.0), np.full(C.RINGS, 70.0)])
    chance[30:, 50:90] = 0.0                                             # the second one stops half way
    area = np.ones((C.RINGS, C.ANGLES))
    area[45:] = 0.0
    found = C.trace(chance, area)
    assert len(found) == 1 and len(found[0]) == 45
    assert C.trace(np.full((C.RINGS, C.ANGLES), 0.01), area) == []


def test_two_cracks_with_only_a_splinter_between_them_count_as_one():
    area = np.ones((C.RINGS, C.ANGLES))
    near = [np.full(C.RINGS, a) for a in (10.0, 20.0, 70.0)]
    sound = area * C.weight()
    kept = C.thin(near, sound, 0.1 * sound.sum())
    assert [p[0] for p in kept] == [10.0, 70.0]                              # the surer one of the pair stays
    assert len(C.thin(near, sound, 0.05 * sound.sum())) == 3
    assert len(C.thin(near[:2], sound, 0.1 * sound.sum())) == 2              # two cracks may cut off a chip


def test_the_network_turns_with_the_piece():
    net = C.CrackNet((8, 16, 16)).eval()
    x = torch.randn(1, C.CHANNELS, C.RINGS, C.ANGLES, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.allclose(net(x.roll(24, 3)), net(x).roll(24, 2), atol=1e-5)


def test_features_know_the_outline_the_grain_and_the_energy():
    points = C.polar_points()
    inside = np.abs(points).max(-1) < 60
    x = C.features(np.full(inside.shape, 0.5), inside, 2.0, (0.0, 1.0))
    assert x.shape == (C.CHANNELS, C.RINGS, C.ANGLES)
    assert np.allclose(x[0][x[1] > 0.99], math.log(0.5)) and np.allclose(x[2], math.log(2.0))
    assert x[1][C.rings() < 50].min() == 1.0 and x[1][C.rings() > 100].max() == 0.0
    assert x[4][0].argmax() in (C.ANGLES // 4, 3 * C.ANGLES // 4)        # strongest along the fibres


def test_flaws_are_the_same_wherever_the_window_starts():
    u, v = np.meshgrid(np.arange(-40, 60, 7.0), np.arange(10, 90, 5.0))
    whole = C.flaws(5, u, v)
    assert np.allclose(whole[3:9, 2:8], C.flaws(5, u[3:9, 2:8], v[3:9, 2:8]))
    assert not np.allclose(whole, C.flaws(6, u, v)) and 0.5 < C.flaws(5, *np.meshgrid(np.arange(600.0), np.arange(600.0))).std() < 1.5


def test_a_blow_goes_in_as_it_came_until_the_hammer_slips():
    up = np.array([0.0, 0.0, 1.0])
    for tilt in (0.0, 0.5, 0.78):
        d = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
        way, share = C.drive(d, up)
        assert np.allclose(way, d) and share == 1.0
    way, share = C.drive((3.0, 4.0, -1.0), up)
    assert np.isclose(np.linalg.norm(way), 1.0) and np.isclose(-way @ up, math.cos(math.radians(C.STEEP)))
    assert np.isclose(way[1] / way[0], 4.0 / 3.0) and 0.0 < share < 0.5
    with pytest.raises(ValueError):
        C.drive((0.0, 1.0, 0.1), up)


def test_lines_through_a_piece_and_its_outline():
    box = [(s * np.eye(3)[a], size / 2) for a, size in enumerate((20.0, 12.0, 8.0)) for s in (-1.0, 1.0)]
    d = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)
    points = np.array([[0.0, 0.0, 4.0], [9.0, 0.0, 4.0], [0.0, 7.0, 0.0]])
    enter, leave, through = C.columns(box, points, d)
    assert np.allclose(enter[:2], 0.0) and np.allclose(leave[:2], (8 * math.sqrt(2), math.sqrt(2))) and (through[:2] == 5).all()
    assert leave[2] < enter[2]                                       # this line misses the box
    corners = np.array([[x, y] for x in (-3.0, 3.0) for y in (-2.0, 2.0)] + [[0.0, 0.0], [3.0, 1.0]])
    sides = C.outline(corners)
    assert len(sides) == 4
    inside = lambda p: all(n @ np.array(p) <= limit + 1e-9 for n, limit in sides)
    assert inside((2.9, -1.9)) and inside((3.0, 2.0)) and not inside((3.1, 0.0)) and not inside((0.0, -2.1))


def test_inset_keeps_the_hammer_head_on_the_piece():
    planes = [(np.array([1.0, 0.0]), 50.0), (np.array([-1.0, 0.0]), 50.0), (np.array([0.0, 1.0]), 30.0), (np.array([0.0, -1.0]), 30.0)]
    assert np.allclose(C.inset(planes, (3.0, 4.0)), (3.0, 4.0))
    assert np.allclose(C.inset(planes, (49.0, -29.0)), (50 - C.INSET, C.INSET - 30))


# --- the page --------------------------------------------------------------------------------------------------

JS = """
const fs = require("fs"), path = require("path"), [, , assets, dir] = process.argv;
global.window = global; global.performance = global.performance || { now: Date.now };
for (const f of ["fracture.js", "cracks.js"]) (0, eval)(fs.readFileSync(path.join(assets, f), "utf8"));
const man = JSON.parse(fs.readFileSync(path.join(dir, "model.json"), "utf8")), raw = fs.readFileSync(path.join(dir, "model.bin"));
const weights = FractureModel.floats16(new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)));
const model = new CrackModel(man, weights);
const x = model.features({ material: "pine", energy: 1.4, grain: [0.6, -0.5], seed: 77, at: [12.25, -30.5],
  inside: (u, v) => Math.abs(u) < 90 && Math.abs(v) < 70 && u + v < 100,
  color: (u, v, k) => [128 + 100 * Math.sin(u / 9 + k), 120 + 90 * Math.cos(v / 7), 60] });
const out = model.predict(x);
const blow = CrackModel.drive([0.48, 0.64, -0.6], [0, 0, 1]);
console.log(JSON.stringify({ x: Array.from(x), chance: Array.from(out.chance), columns: out.columns, blow }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_finds_the_same_cracks(tmp_path):
    torch.manual_seed(3)
    net = C.CrackNet((8, 12, 16))
    light = {"pine": (0.2, 0.7)}
    torch.save({"kind": "cracks", "cfg": net.config(), "state": net.state_dict(), "likely": 0.045, "luminance": light}, tmp_path / "net.pt")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "web", "export_cracks_web.py"), str(tmp_path / "net.pt"), "--out", str(tmp_path)], check=True)
    (tmp_path / "run.js").write_text(JS)
    page = json.loads(subprocess.run(["node", str(tmp_path / "run.js"), os.path.join(ROOT, "pages", "assets"), str(tmp_path)],
                                     check=True, capture_output=True, text=True).stdout)

    way, share = C.drive((0.48, 0.64, -0.6), (0, 0, 1))
    assert share < 1.0 and np.allclose(page["blow"]["d"], way) and np.isclose(page["blow"]["share"], share)

    p = C.polar_points() + (12.25, -30.5)
    u, v = p[..., 0], p[..., 1]
    color = lambda k: np.stack([128 + 100 * np.sin(u / 9 + k), 120 + 90 * np.cos(v / 7), np.full(u.shape, 60.0)], -1) / 255.0
    soft = lambda k: C.softness(color(k), light["pine"], "pine")
    tough = 0.5 * soft(-1) + 0.5 * sum(w * soft(k) for k, w in enumerate(C.depth_weights()))
    inside = (np.abs(u) < 90) & (np.abs(v) < 70) & (u + v < 100)
    x = C.features(tough * np.exp(C.DISORDER * C.flaws(77, u, v)), inside, 1.4, (0.6, -0.5))
    assert np.allclose(np.reshape(page["x"], x.shape), x, atol=1e-5)
    model = C.Cracks.load(tmp_path / "net.pt")
    assert np.allclose(np.reshape(page["chance"], x.shape[1:]), model.chance(x), atol=2e-4)
    chance = np.reshape(page["chance"], x.shape[1:])
    assert len(C.trace(chance, x[1], 0.045)) > len(C.read(chance, x[1], 0.045))        # so that thin has work to do
    ours = C.read(chance, x[1], 0.045)
    assert len(ours) == len(page["columns"]) > 0
    for a, b in zip(ours, page["columns"]):
        assert np.allclose(a, b, atol=1e-6)
