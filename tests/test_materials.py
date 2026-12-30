"""Every material of the village and of the SDK, one by one: how it breaks and what its texture looks like.  After them the stuffs
of the other kinds of places (offices), in the same way.

    python -m pytest tests/test_materials.py
    python -m pytest -k "FieldStone or Pine"

The breaking part compiles unreal/Village/Tests/material_test.cpp, the game's own code without the engine, and answers its questions
with the trained network, as the game does.  It is skipped where there is no C++ compiler.  Textures that are laid from photographs
exist only in the game; SliceKit's own check (-SliceKitCheck on the level EveryMaterial) looks at those.

The stuffs of the other kinds of places have a network of their own, models/village/town.pt: without it their textures are skipped.
Glass has none: the game draws its panes itself (FVillageTextures::Glaze), so only its breaking and its joints are looked at here.
"""
import ast
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from texsynth import checkpoint, panelnet, tile
from texsynth.noise import noise_field

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "unreal" / "Village"
# In the order of the game (enum Material in VillagePlan.h) and of the texture network's codes (scripts/train/train_village.py).
NAMES = ["OldBrick", "RedBrick", "Ashlar", "ClayPlaster", "GreyPlaster", "ClayTile", "SlateTile", "Cobble", "FloorPlanks", "PaintedPlanks", "Pine",
         "RottenWood", "Trail", "Soil", "DryGrass", "Rock", "MossyStone", "MossyAshlar", "FieldStone", "GreyStone", "MossyBrick", "WhiteBrick"]
# The stuffs of the other kinds of places follow them, in the order of the second network's codes (TOWN in scripts/train/train_village.py).
TOWN = ["Concrete", "StainedConcrete", "PaintedConcrete", "Asphalt", "Paving", "WarmPlaster", "Carpet", "Linoleum", "Terrazzo", "FloorTile", "Laminate",
        "Veneer", "GreyVeneer", "Leather", "SheetMetal", "CorrugatedIron", "RustyMetal"]
ALL = NAMES + TOWN + ["Glass"]                                # glass is the last material and has no network
TOWN_PT = ROOT / "models" / "village" / "town.pt"
# Painted in one colour: what a network makes of it is nearly as even, so its colour may vary half as much as that of the others.
EVEN = {"PaintedConcrete"}
# Both pale and even.  They differ in their grain, which the numbers of test_no_two_materials_look_alike do not see.
ALIKE = {("GreyPlaster", "Leather")}


def photographs():
    """SLICES of scripts/unreal/export_village_photos.py: the materials that are laid from photographs, with their joints."""
    tree = ast.parse((ROOT / "scripts" / "unreal" / "export_village_photos.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "SLICES")


PHOTOS = photographs()


# ---- how it breaks ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def program(tmp_path_factory):
    compiler = next((c for c in ("g++", "clang++", "c++") if shutil.which(c)), None)
    if not compiler:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("materials")
    sources = [CODE / "Tests" / "material_test.cpp", *(CODE / "Source" / "Village" / "Private" / n for n in ("VillagePlan.cpp", "VillageBreak.cpp"))]
    flags = ["-std=c++17", "-O2", f"-I{CODE / 'Source' / 'Village' / 'Public'}"]
    jobs = [subprocess.Popen([compiler, *flags, "-c", str(s), "-o", str(out / (s.stem + ".o"))], stderr=subprocess.PIPE, text=True) for s in sources]
    for j in jobs:
        errors = j.communicate()[1]
        assert j.returncode == 0, errors[-3000:]
    path = out / "material_test.exe"
    subprocess.run([compiler, *(str(out / (s.stem + ".o")) for s in sources), "-static", "-o", str(path)] if "g++" in compiler
                   else [compiler, *(str(out / (s.stem + ".o")) for s in sources), "-o", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def reports(program):
    """What the test says of each material, with the trained network working out every blow."""
    net = panelnet.load(ROOT / "models" / "village" / "panel.pt")
    patch, lines, blows = panelnet.PATCH, [], 0
    with subprocess.Popen([str(program), "pipe"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p, torch.inference_mode():
        while kind := p.stdout.read(1):
            if kind == b"T":
                lines.append(p.stdout.read(struct.unpack("<i", p.stdout.read(4))[0]).decode())
                continue
            assert kind == b"Q", kind
            x = np.frombuffer(p.stdout.read(4 * panelnet.N_IN * patch * patch), "<f4").copy()
            p.stdin.write(net(torch.from_numpy(x).reshape(1, panelnet.N_IN, patch, patch)).numpy().astype("<f4").tobytes())
            p.stdin.flush()
            blows += 1
    assert lines and lines[-1].startswith("END") and blows > 1000, lines[-1:]
    return lines


@pytest.mark.parametrize("name", ALL)
def test_it_breaks_as_it_should(reports, name):
    mine = [x for x in reports if name in x.replace(":", " ").split()]
    print("\n".join(mine))
    assert any(x.startswith("good " + name) for x in mine), "\n".join(mine) or "unreal/Village/Tests/material_test.cpp says nothing of it"


# ---- what it looks like ----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as m:
        yield m


def network(path, count):
    model, codes, _ = checkpoint.load(path)
    assert len(codes) == count
    return model, codes, checkpoint.load_lattice_params(path)


@pytest.fixture(scope="module")
def textures(monkeypatch_module):
    """Makes a part of a material's tile, by its number in ALL: the village's with one network, those after them with the other."""
    networks = [network(ROOT / "models" / "village" / "textures.pt", len(NAMES))]
    made, noise = {}, {}

    def kept(*key):                                          # the whole tile's noise is asked for again and again
        if key not in noise:
            noise[key] = noise_field(*key)
        return noise[key]
    monkeypatch_module.setattr(tile, "noise_field", kept)

    def make(index, seed=1, x0=0, y0=0, size=128):
        key = (index, seed, x0, y0, size)
        if key not in made:
            if index >= len(NAMES) and len(networks) < 2:
                if not TOWN_PT.exists():
                    pytest.skip("models/village/town.pt is not there (scripts/train/train_village.py --names town trains it)")
                networks.append(network(TOWN_PT, len(TOWN)))
            model, codes, lattices = networks[index >= len(NAMES)]
            name = list(codes)[index - len(NAMES) * (index >= len(NAMES))]
            units, at = tile.UNITS.get(name), lattices.get(name, (0,) * 6)
            made[key] = tile.make(model, codes[name], seed, units, (at[4], at[5]) if units else (0.0, 0.0), x0, y0, size)
        return made[key]
    return make


@pytest.mark.parametrize("index", [k for k in range(len(NAMES) + len(TOWN)) if k not in PHOTOS] + [
    pytest.param(len(ALL) - 1, marks=pytest.mark.skip(reason="no network makes glass: the game draws it (FVillageTextures::Glaze), which runs only in Unreal"))], ids=lambda k: ALL[k])
def test_its_texture(textures, index):
    a = textures(index)
    assert a.shape == (4, 128, 128) and torch.isfinite(a).all()
    # It repeats without a seam: a window over the edge of the tile holds the same pixels.
    over = textures(index, x0=tile.PERIOD - 64, y0=tile.PERIOD - 64)
    assert torch.allclose(over[:, 64:, 64:], a[:, :64, :64], atol=1e-4)
    # Another seed gives another picture of the same material.
    b = textures(index, seed=2)
    assert (a - b).abs().mean() > 0.01
    assert (a[:3].mean((1, 2)) - b[:3].mean((1, 2))).abs().max() < 0.15
    # Neither its colour nor its height is flat, and no large part of it is burnt out or black.
    assert a[:3].mean(0).std() > (0.005 if ALL[index] in EVEN else 0.01) and a[3].std() > 0.02
    assert ((a[:3] > 0.995).all(0) | (a[:3] < 0.005).all(0)).float().mean() < 0.02


def test_no_two_materials_look_alike(textures):
    """Mean colour and contrast: two codes of a network that came out as one picture have the same, and so have two stuffs of the
    two networks that nobody could tell apart in the game."""
    all_of_them = [k for k in range(len(NAMES) + (len(TOWN) if TOWN_PT.exists() else 0)) if k not in PHOTOS]
    looks = {k: torch.cat([textures(k)[:3].mean((1, 2)), textures(k).flatten(1).std(1)]) for k in all_of_them}
    for a in all_of_them:
        for b in all_of_them:
            assert a >= b or (ALL[a], ALL[b]) in ALIKE or (looks[a] - looks[b]).abs().max() > 0.02, (ALL[a], ALL[b])


@pytest.fixture(scope="module")
def codes():
    """The name each material has in its network, in the order of ALL: none for glass, and none for the second network's where it is not there."""
    names = list(checkpoint.load(ROOT / "models" / "village" / "textures.pt")[1])
    return names + (list(checkpoint.load(TOWN_PT)[1]) if TOWN_PT.exists() else [None] * len(TOWN)) + [None]


@pytest.fixture(scope="module")
def table(program):
    rows = [line.split() for line in subprocess.run([str(program), "table"], capture_output=True, text=True, check=True).stdout.splitlines()]
    return {int(r[0]): r[1:] for r in rows}


@pytest.mark.parametrize("index", range(len(ALL)), ids=lambda k: ALL[k])
def test_its_joints_are_where_its_texture_shows_them(table, codes, index):
    """The walls break along the numbers in VillageBreak.cpp, and the pictures are made from numbers in Python."""
    name, family, width, across, down, bond, upright, vary = table[index]
    assert name == ALL[index]
    if index in PHOTOS:
        _, _, a, d, b, w, *_, v, _, _ = PHOTOS[index]
        assert (int(across), int(down), float(bond), float(width), float(vary)) == (a, d, b, w, v)
        return
    if codes[index] is None and ALL[index] != "Glass":
        pytest.skip("models/village/town.pt is not there, so it is not known which lattice its picture has")
    # A pattern printed on a sheet has a lattice, on which the network draws it, but nothing breaks along it.
    want = None if codes[index] in tile.PRINTS else tile.UNITS.get(codes[index])
    if want:
        assert (int(across), int(down), int(upright)) == (want[0], want[1], want[3]) and abs(float(bond) - want[2]) < 1e-6
        assert float(vary) == 0
    else:
        assert int(across) == int(down) == 0 or family == "rotten"        # rot breaks wood into small blocks that no picture shows
