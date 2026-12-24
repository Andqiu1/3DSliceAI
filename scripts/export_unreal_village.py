"""Write what the village (unreal/Village) reads at run time: its textures' generator and the network that breaks walls.

    python scripts/export_unreal_village.py --textures runs/village_s/model.pt --panel runs/panel/model.pt \
        --out C:/path/to/MyProject/VillageData

  textures.onnx  the generator for one part of 512 x 512 px of a repeating 1024 px tile (texsynth.tile): inputs z, code, s1, s2
  textures.json  the sizes and offsets of those inputs, and per material its code, its lattice and its mean colour
  panel.onnx     x (1, 7, 64, 64) -> y (1, 3, 64, 64): cracks along right and lower borders, and speeds (texsynth.panelnet)
  golems.bin     the minds of the golems, one network each (models/village, scripts/train_golems.py)
  golembody.bin  the network that moves their bodies (models/village, scripts/train_golem_body.py)
  hands.bin      the hands, a 3D scan bent into poses (assets/village, scripts/make_village_hands.py)
  selftest.bin   one part of one material as PyTorch makes it, 8 bit, for the console command Village.SelfTest
  textures_<seed>.bin  written by the game: the finished textures of a seed, so they are made only once

With --town models/village/town.pt also the generator of the stuffs of the other kinds of places (TOWN in scripts/train_village.py).
The game does without these files: such stuffs then stay plain.
  town.onnx      the same network as textures.onnx with other weights
  town.json      per material its slice in the game's arrays (after the village's 22), its code, lattice, mean colour, and whether
                 its lattice is only a print (texsynth.tile.PRINTS); the sizes and offsets are those of textures.json
  towntest.bin   as selftest.bin, of one of these stuffs
  town_<seed>.bin  written by the game: those of these textures that a place of this seed needed
"""
import argparse
import ast
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
PART = 512

# How far the surface stands out, in pixels of the tile for a height of 1: what its shading is worked out from.
RELIEF = {
    "random_bricks_thick": 17, "castle_brick_broken_06": 11, "seaworn_sandstone_brick": 10, "patterned_clay_plaster": 7, "plaster_grey_04": 5,
    "clay_roof_tiles_02": 26, "red_slate_roof_tiles_01": 13, "cobblestone_floor_08": 22, "wooden_floor_01": 7, "distressed_painted_planks": 6,
    "pine": 6, "rough_pine_door": 12, "trail": 16, "soil": 18, "withered_grass": 16, "dark_rock": 30,
    "mossy_stone": 17, "mossy_ashlar": 10, "field_stone": 20, "grey_stone": 17, "mossy_slate": 13, "white_brick": 10,
    # The stuffs of the other kinds of places are flat things made by machines.  Their height maps still fill the whole range from
    # 0 to 1, so these numbers are small: a few millimetres on a tile of two or three metres.
    "chipped_concrete": 6, "concrete": 5, "painted_concrete_02": 3, "asphalt_02": 6, "floor_pavement": 5, "plastered_wall_03": 5,
    "dirty_carpet": 4, "old_linoleum_flooring_01": 2, "terrazzo_tiles": 2, "floor_tiles_08": 4, "laminate_floor_02": 2,
    "grey_oak_veneer_01": 2, "grey_oak_veneer_02": 2, "leather_white": 3, "corrugated_iron": 2, "corrugated_iron_02": 12, "rusty_metal_05": 4,
}


def stuffs():
    """The names of MATERIALS in scripts/train_village.py, in their order, which is that of the game's materials (enum Material in
    VillagePlan.h): the village's 22, then those of the other kinds of places.  Read, not imported: that script loads far more."""
    tree = ast.parse(open(os.path.join(ROOT, "scripts", "train_village.py"), encoding="utf-8").read())
    return list(next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MATERIALS"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", default="")
    ap.add_argument("--town", default="", help="the generator of the stuffs of the other kinds of places (models/village/town.pt)")
    ap.add_argument("--panel", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1, help="the seed of the self-test")
    a = ap.parse_args()
    import torch
    from texsynth import checkpoint, panelnet, tile
    os.makedirs(a.out, exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "assets", "village", "hands.bin"), os.path.join(a.out, "hands.bin"))
    for name in ("golems.bin", "golembody.bin"):
        shutil.copyfile(os.path.join(ROOT, "models", "village", name), os.path.join(a.out, name))

    if a.panel:
        net, path = panelnet.load(a.panel), os.path.join(a.out, "panel.onnx")
        x = torch.randn(1, panelnet.N_IN, panelnet.PATCH, panelnet.PATCH)
        with torch.no_grad():
            torch.onnx.export(net, (x,), path, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
        print(f"{path}: {os.path.getsize(path) / 1e6:.2f} MB")

    def generator(source, stem, first, test, like):
        """Writes <stem>.onnx and <stem>.json from a checkpoint, and `test` for the self-test.  `first`: the slice of its first material
        in the game's arrays.  `like`: the sizes and offsets another generator was written with, which the game reads once for both."""
        import export_unreal_texture as shared
        model, codes, _ = checkpoint.load(source)
        lattices = checkpoint.load_lattice_params(source)
        cfg = model.cfg
        a0, a1 = model.in_range(0, PART)
        sizes = {"part": PART, "period": tile.PERIOD, "stride": model.stride, "shift": tile.SHIFT, "noiseCh": cfg.noise_ch,
                 "coarse": [list(c) for c in cfg.coarse], "noiseStages": cfg.noise_stages, "start": a0, "size": a1 - a0,
                 "stages": [[lo, hi - lo] for lo, hi in model.stage_windows(a0, a1)]}
        if first and list(codes) != stuffs()[first:first + len(codes)]:
            sys.exit(f"{source} is not of the materials that MATERIALS in scripts/train_village.py lists from number {first} on, in that order: its slices would be other stuffs.")
        if like and any(json.loads(json.dumps(v)) != like.get(k) for k, v in sizes.items()):
            sys.exit(f"{source} is not built like the village's generator, so the game could not make the inputs of both alike: train it with --init-from models/village/textures.pt.")
        if missing := [n for n in codes if n not in RELIEF]:
            sys.exit(f"RELIEF in {os.path.basename(__file__)} has no number for {', '.join(missing)}: say how far each stands out.")
        z, stages, crop = tile.inputs(model, a.seed, None, (0, 0), 0, 0, PART)

        class Fixed(torch.nn.Module):
            def __init__(self, g):
                super().__init__()
                self.g = g

            def forward(self, z, code, *stages):
                return self.g(z, code, stages=list(stages))[:, :, crop[1]:crop[1] + PART, crop[0]:crop[0] + PART]
        import copy
        import torch.nn as nn
        import torch.nn.functional as F

        class Blur(nn.Module):                       # as in export_unreal_texture: the exporter needs the channel count
            def __init__(self, k, ch):
                super().__init__()
                self.ch = ch
                self.register_buffer("w", k.expand(ch, 1, 3, 3).contiguous().clone())

            def forward(self, x):
                return F.conv2d(x, self.w, groups=self.ch)
        g, ch = copy.deepcopy(model), None
        for i, m in enumerate(g.body):
            if isinstance(m, nn.Conv2d):
                ch = m.out_channels
            elif type(m).__name__ == "Binomial":
                g.body[i] = Blur(m.k, ch)
        names = ["z", "code"] + [f"s{i + 1}" for i in range(len(stages))]
        path = os.path.join(a.out, stem + ".onnx")
        with torch.no_grad():
            torch.onnx.export(Fixed(g).eval(), (z[None], torch.randn(1, cfg.embed_dim), *[s[None] for s in stages]), path, input_names=names,
                              output_names=["maps"], opset_version=17, dynamo=False)
        manifest = {"format": "VillageTown/1" if first else "Village/1", **sizes, "materials": []}
        for k, (name, code) in enumerate(codes.items()):
            u, lat = tile.UNITS.get(name), lattices.get(name, (0,) * 6)
            strength = (lat[4], lat[5]) if u else (0.0, 0.0)
            some = tile.make(model, code, a.seed, u, strength, 0, 0, 256)
            manifest["materials"].append({"name": name, "code": [float(c) for c in code], "units": list(u) if u else [0, 0, 0, 0], "strength": [float(s) for s in strength],
                                          "relief": RELIEF[name], "mean": [round(float(c), 4) for c in some[:3].mean((1, 2))]})
            if first:
                manifest["materials"][-1].update(slice=first + k, print=name in tile.PRINTS)
        json.dump(manifest, open(os.path.join(a.out, stem + ".json"), "w"))
        probe = next(n for n in codes if n in tile.UNITS)                    # one with joints, so that the lattice is tried as well
        u, lat = tile.UNITS[probe], lattices[probe]
        want = tile.make(model, codes[probe], a.seed, u, (lat[4], lat[5]), PART, 0, PART)
        with open(os.path.join(a.out, test), "wb") as f:
            f.write(np.array([a.seed, first + list(codes).index(probe), PART, 0], np.int64).tobytes())
            f.write((want.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8).tobytes())
        try:
            import onnxruntime
            z, stages, _ = tile.inputs(model, a.seed, u, (lat[4], lat[5]), PART, 0, PART)
            feeds = {"z": z[None].numpy(), "code": codes[probe].reshape(1, -1).numpy(), **{f"s{i + 1}": s[None].numpy() for i, s in enumerate(stages)}}
            got = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, feeds)[0][0]
            print(f"ONNX against PyTorch: largest difference {np.abs(np.clip(got, 0, 1) - want.numpy()).max():.1e}")
        except ImportError:
            print("onnxruntime is not installed: the export was not compared")
        print(f"{path}: {os.path.getsize(path) / 1e6:.2f} MB, {len(manifest['materials'])} materials, {model.n_params():,} parameters, input {a1 - a0} cells for {PART} px")

    if a.textures:
        generator(a.textures, "textures", 0, "selftest.bin", None)
    if a.town:
        village = os.path.join(a.out, "textures.json")
        if not os.path.exists(village):
            sys.exit(f"there is no {village} to go with: give --textures as well.")
        generator(a.town, "town", len(json.load(open(village))["materials"]), "towntest.bin", json.load(open(village)))


if __name__ == "__main__":
    main()
