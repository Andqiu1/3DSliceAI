"""The brick wall on the first page of the site: its network in JavaScript answers like the one in PyTorch, and the wall breaks by the rules."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from texsynth import panelnet

ROOT = os.path.join(os.path.dirname(__file__), "..")
ASSETS = os.path.abspath(os.path.join(ROOT, "pages", "assets")).replace("\\", "/")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

START = f"""
const fs = require("fs"), A = {json.dumps(ASSETS)};
require(A + "/wall-net.js"); require(A + "/wall.js");
const file = (f) => {{ const b = fs.readFileSync(A + "/wall/" + f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }};
const net = new WallNet(JSON.parse(fs.readFileSync(A + "/wall/model.json")), file("model.bin"));
const data = JSON.parse(fs.readFileSync(A + "/wall/wall.json"));
const wall = new WallModel(data);
const blow = (x, y, power) => {{ const seen = wall.features(x, y, power); return {{ seen, ...wall.apply(x, y, power, seen, net.run(seen.input)) }}; }};
"""


def node(script, folder):
    path = os.path.join(folder, "run.js")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(START + script)
    return json.loads(subprocess.run(["node", path], capture_output=True, text=True, check=True).stdout)


@needs_node
def test_the_page_answers_like_the_game_network(tmp_path):
    """Half-precision weights and our own convolutions may cost a little, never a different crack where the network is sure."""
    seen = tmp_path / "in.f32"
    out = tmp_path / "out.f32"
    node(f"""
const s = wall.features(44.5, 22.5, WallModel.HAMMER.heavy), y = net.run(s.input), save = (f, a) => fs.writeFileSync(f, Buffer.from(a.buffer));
save({json.dumps(str(seen))}, s.input); save({json.dumps(str(out))}, y); console.log("0");
""", tmp_path)
    x = np.fromfile(seen, "float32").reshape(1, 7, 64, 64)
    y = np.fromfile(out, "float32").reshape(3, 64, 64)
    net = panelnet.load(os.path.join(ROOT, "models", "village", "panel.pt"))
    with torch.no_grad():
        want = net(torch.from_numpy(x))[0].numpy()
    assert np.abs(want).max() > 3                                    # the blow does something
    assert np.abs(y - want).max() < 0.05
    sure = np.abs(want[:2]) > 0.1
    assert ((y[:2] > 0) == (want[:2] > 0))[sure].all()


@needs_node
def test_blows_open_the_wall_where_they_land(tmp_path):
    """Bricks come off around the blow, a harder one takes more, the same blow on the same wall takes the same."""
    r = node("""
const middle = (cells) => { let x = 0, y = 0; for (const d of cells) { x += d % wall.w + 0.5; y += Math.floor(d / wall.w) + 0.5; } return [x / cells.length, y / cells.length]; };
const one = (x, y, p) => { wall.reset(); const r = blow(x, y, p); return [...r.pieces, ...r.late]; };
const out = [];
for (const [x, y] of [[20.5, 20.5], [70.5, 30.5]]) {
  const hard = one(x, y, WallModel.HAMMER.heavy), again = one(x, y, WallModel.HAMMER.heavy), soft = one(x, y, WallModel.HAMMER.light), n = (q) => q.reduce((s, c) => s + c.length, 0);
  const far = hard.map(middle).map(([a, b]) => Math.hypot(a - x, b - y));
  out.push({ hard: n(hard), soft: n(soft), same: JSON.stringify(hard) === JSON.stringify(again), near: Math.min(...far), far: Math.max(...far) });
}
console.log(JSON.stringify(out));
""", tmp_path)
    for one in r:
        assert one["same"]
        assert one["hard"] >= 12                                     # at least a brick (24 by 8 cm is 12 cells)
        assert one["hard"] >= one["soft"]
        assert one["near"] < 6 and one["far"] < 32                   # cells of 4 cm


@needs_node
def test_nothing_is_left_in_the_air(tmp_path):
    """After any row of blows every cell that still stands is joined to the ground or to an end of the wall, and no cell is taken twice."""
    r = node("""
const rnd = (k) => WallModel.hash(77, k, 5), bad = [];
for (let round = 0; round < 1; round++) {
  wall.reset(); const gone = new Set();
  for (let k = 0; k < 6; k++) {
    const x = 8 + 74 * rnd(round * 100 + k), y = 4 + 38 * rnd(round * 100 + k + 50), r = blow(x, y, k % 2 ? WallModel.HAMMER.heavy : WallModel.HAMMER.light);
    for (const q of [...r.pieces, ...r.late]) for (const d of q) { if (gone.has(d) || wall.solid[d]) bad.push(["twice", round, k, d]); gone.add(d); }
    const held = new Uint8Array(wall.solid.length), todo = [], W = wall.w, H = wall.h;
    for (let d = 0; d < W * H; d++) if (wall.solid[d] && (d >= W * (H - 1) || d % W === 0 || d % W === W - 1)) { held[d] = 1; todo.push(d); }
    while (todo.length) { const d = todo.pop(), i = d % W; for (const e of [i > 0 ? d - 1 : -1, i < W - 1 ? d + 1 : -1, d - W, d + W]) if (e >= 0 && e < W * H && wall.solid[e] && !held[e]) { held[e] = 1; todo.push(e); } }
    for (let d = 0; d < W * H; d++) if (wall.solid[d] && !held[d]) bad.push(["air", round, k, d]);
  }
}
console.log(JSON.stringify(bad.slice(0, 5)));
""", tmp_path)
    assert r == []


@needs_node
def test_the_first_blow_in_the_file_is_the_one_the_network_gives(tmp_path):
    """The page opens with a wall that has been hit once.  That blow is stored, and it must be the one a click there would give."""
    r = node("""
const f = data.first, same = (a, b) => JSON.stringify([...a].sort((x, y) => x - y)) === JSON.stringify([...b].sort((x, y) => x - y));
const got = blow(f.x, f.y, f.power), on = (a) => [...a].flatMap((v, d) => (v ? [d] : [])), gone = on(wall.solid.map((v) => 1 - v));
console.log(JSON.stringify([same(gone, f.gone), same(on(wall.right), f.right), same(on(wall.below), f.below), got.pieces.length + got.late.length === f.pieces.length]));
""", tmp_path)
    assert r == [True, True, True, True]
