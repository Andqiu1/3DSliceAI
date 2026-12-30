"""The page's JavaScript copies of noise.py, solid.py and fracnet.py give the numbers that Python gives.

cracks.js and wall-net.js have tests of their own (test_cracks.py, test_wall_web.py).  What the page computes in WebGL cannot run here.
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from texsynth.fracnet import lower_cost
from texsynth.noise import canon_params, noise_field, param_lattice_field
from texsynth.solid import noise_volume

ASSETS = Path(__file__).resolve().parent.parent / "pages" / "assets"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

RUN = """
const fs = require("fs"), [, , code, dir] = process.argv;
globalThis.window = globalThis; (0, eval)(fs.readFileSync(code, "utf8"));
const read = (f) => { const b = fs.readFileSync(dir + "/" + f); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const out = [], jobs = JSON.parse(fs.readFileSync(dir + "/jobs.json"));
const put = (a) => out.push(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
"""


def node(code, script, jobs, folder):
    """Everything the script puts, one after the other, as one float32 array."""
    (folder / "jobs.json").write_text(json.dumps(jobs))
    (folder / "run.js").write_text(RUN + script + '\nfs.writeFileSync(dir + "/out.f32", Buffer.concat(out));')
    subprocess.run(["node", str(folder / "run.js"), str(ASSETS / code), str(folder)], check=True, capture_output=True, text=True)
    return np.fromfile(folder / "out.f32", np.float32)


def same(ours, theirs, tolerance=0.0):
    theirs = np.split(theirs, np.cumsum([a.size for a in ours])[:-1])
    for k, (a, b) in enumerate(zip(ours, theirs)):
        assert np.abs(a.ravel() - b).max() <= tolerance, f"case {k}"


# Small, negative, around 2^31 and 2^32, and far out, where a coordinate no longer fits into 32 bits.
FAR = [0, -5, 10**6, 2**31 - 2, -2**31 - 3, 2**32 - 2, -2**32 - 2, 2**44 + 3, -2**44 - 5]


def test_texture_noise(tmp_path):
    jobs = [[seed, x, y, 6, 5, 3, level] for seed, level in ((7, 0), (2**40 + 3, 2), (123, 601)) for x, y in zip(FAR, FAR[::-1])]
    page = node("universal.js", "for (const j of jobs) put(UniversalNoise.noiseField(...j));", jobs, tmp_path)
    same([noise_field(*j).numpy() for j in jobs], page)


def test_texture_lattice(tmp_path):
    """Rows of bricks: bonds of a half, a third and none, upright, rows only and columns only."""
    walls = [(96, 48, 0.5, 0, 1, 1), (96, 48, 1 / 3, 0, 1, 0.5), (37.3, 23.1, 0.5, 1, 0.5, 1), (0, 72, 0, 0, 0, 0.5), (120, 0, 0, 1, 1, 0), (0, 0, 0, 0, 0, 0)]
    cases = [(p, x, y, stride) for p in walls for stride in (4, 1) for x, y in ((-31, 7), (10**6, -10**6), (2**33, -2**34))]
    jobs = [[7, x, y, 21, 17, list(canon_params(p)), stride] for p, x, y, stride in cases]
    page = node("universal.js", "for (const j of jobs) put(UniversalNoise.latticeField(...j));", jobs, tmp_path)
    same([param_lattice_field(7, x, y, 21, 17, p, stride=stride).numpy() for p, x, y, stride in cases], page, 1e-5)


def test_stone_noise(tmp_path):
    jobs = [[seed, x, y, z, 6, 5, 4, 3, 3001] for seed in (7, 2**31 - 1) for x, y, z in zip(FAR, FAR[::-1], (0, -3, 5, 9, -9, 1, 2, 3, 4))]
    hash_z = json.loads((ASSETS / "fracture" / "model.json").read_text())["hashZ"]                 # comes with the weights
    page = node("fracture.js", f"FractureModel.setHash({json.dumps(hash_z)});"
                " for (const j of jobs) { const a = FractureModel.noiseVolume(...j), one = new Float32Array(a.length / 4 * 3);"
                " for (let i = 0; i < a.length / 4; i++) for (let c = 0; c < 3; c++) one[c * a.length / 4 + i] = a[4 * i + c]; put(one); }", jobs, tmp_path)
    same([noise_volume(*j).numpy() for j in jobs], page)


def test_last_steps_of_a_break(tmp_path):
    """The fifty steps down the fracture energy that follow the network."""
    d, w, h = 32, 40, 36
    rng = np.random.default_rng(0)
    tough = np.exp(rng.normal(0, 0.5, (d, h, w))).astype(np.float32)
    start = (16 + rng.normal(0, 3, (h, w))).clip(0.5, 31.5).astype(np.float32)
    start[3, 4], start[7, 7] = 0.5, 31.5
    tough.transpose(1, 2, 0).copy().tofile(tmp_path / "tough.f32")
    start.tofile(tmp_path / "start.f32")
    page = node("fracture.js", 'const z = read("start.f32"); FractureModel.lowerCost(z, read("tough.f32"), ...jobs); put(z);', [w, h, d, 50, 0.15], tmp_path)
    ours = lower_cost(torch.from_numpy(start)[None], torch.from_numpy(tough)[None], 50)[0].numpy()
    assert np.abs(ours - start).max() > 1
    same([ours], page, 0.02)
