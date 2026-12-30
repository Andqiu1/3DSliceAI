"""Put the endless texture generator into an Unreal Engine project (plugin unreal/InfiniteTexture).

    python scripts/unreal/export_unreal_texture.py --project C:/Users/me/UnrealProjects/MyProject --add-code
    python scripts/unreal/export_unreal_texture.py --out <folder> --textures marble,trail --photo trail=assets/materials/trail_diff.png

With --project it copies the plugin to <project>/Plugins/InfiniteTexture and writes the model to
<project>/Content/InfiniteTexture/Models/<name>/, where the plugin looks for it ("<name>" is the checkpoint's folder,
universal_height by default). --out writes only the model folder. The model folder holds:

  model.onnx     the generator, with the texture code as an input: inputs z (1, in_ch, h, w), code (1, embed_dim) and
                 one per later stage (s1, s2: 1, stage_ch, h_s, w_s); output maps (1, out_ch, H, W) in [0, 1]
                 (colour, then height for a model with height)
  model.json     what the C++ side needs to build the inputs exactly as noise.build_input and region.stage_inputs do
                 (seed, noise channels, coarse levels, lattice and stage inputs, the layer list for the halo), and
                 per texture: its code, parametric lattice, normal strength and colour correction
  selftest.json, selftest.bin
                 three regions (at negative, far and small coordinates) with the inputs PyTorch built, its raw
                 output and the final 8-bit colour, 16-bit height and 8-bit normals, so the plugin can check its
                 port (console command InfiniteTexture.SelfTest)
  thumb_<name>.jpg
                 for a texture without a photo, a small picture of its own output

The C++ port supports the inputs the shipped models use: fine and coarse hashed noise, the parametric lattice
(also at every stage) and per-stage noise. A model with the lattice bank, stone cells, streaks, flow lines, a joint mask
or a layout network is refused. --add-code gives a Blueprint-only project the small C++ module Unreal needs before it builds a code plugin.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(ROOT, "scripts", "web")]

DEFAULT_TEXTURES = ("brick_wall_006,castle_brick_broken_06,whitewashed_brick,cobblestone_floor_01,rock_wall_10,"
                    "trail,soil,dark_rock,marble,pine,osb,desert_sand")
CONTENT_DIR = "InfiniteTexture/Models"             # under the project's Content folder
SELFTEST = (                                      # (x, y, w, h) of the output pixels checked by the plugin, and
    (-1_000_037, 2_000_011, 40, 24, 0),           # which texture (index into the list shipped): the defaults give
    ((1 << 40) + 5, -(1 << 33) + 3, 32, 32, 3),   # a running bond, a grid at half strength on one axis and lines
    (7, -5, 24, 20, 9),                           # along one axis only
)


def check_supported(model):
    cfg = model.cfg
    bad = [name for name, on in (("the lattice bank", cfg.lattice), ("stone cells", bool(cfg.cells)),
                                 ("streaks", cfg.streaks), ("a layout network", bool(cfg.layout_ch)),
                                 ("a joint mask", cfg.joint_mask), ("flow lines", bool(cfg.flow)),
                                 ("flow directions", bool(cfg.flow_dir))) if on]
    if bad:
        sys.exit("the Unreal plugin does not build these inputs yet: " + ", ".join(bad))
    if cfg.coarse and any(f <= 0 for f, _ in cfg.coarse):
        sys.exit("coarse levels need a positive cell width")


def export_onnx(model, path):
    import torch
    import torch.nn as nn

    import copy
    import torch.nn.functional as F

    cfg, n_stages = model.cfg, len(model.inject)

    class Blur(nn.Module):
        """The fixed binomial blur with its channel count known, which the ONNX exporter needs (it cannot size a
        kernel expanded to the channels of a tensor whose shape is only known when the model runs)."""
        def __init__(self, k, ch):
            super().__init__()
            self.ch = ch
            self.register_buffer("w", k.expand(ch, 1, 3, 3).contiguous().clone())

        def forward(self, x):
            return F.conv2d(x, self.w, groups=self.ch)

    model = copy.deepcopy(model)
    ch = None
    for i, m in enumerate(model.body):
        if isinstance(m, nn.Conv2d):
            ch = m.out_channels
        elif type(m).__name__ == "Binomial":
            model.body[i] = Blur(m.k, ch)

    class Wrapped(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.g = g

        def forward(self, z, code, *stages):
            return self.g(z, code, stages=list(stages) if stages else None)

    ax0, ax1 = model.in_range(0, 64)
    z = torch.randn(1, cfg.in_ch, ax1 - ax0, ax1 - ax0)
    code = torch.randn(1, cfg.embed_dim)
    stages = [torch.randn(1, cfg.stage_ch, b - a, b - a) for a, b in model.stage_windows(ax0, ax1)]
    names = ["z", "code"] + [f"s{i + 1}" for i in range(n_stages)]
    axes = {"z": {2: "h0", 3: "w0"}, "maps": {2: "H", 3: "W"}}
    axes.update({f"s{i + 1}": {2: f"h{i + 1}", 3: f"w{i + 1}"} for i in range(n_stages)})
    with torch.no_grad():
        torch.onnx.export(Wrapped(model).eval(), (z, code, *stages), path, input_names=names, output_names=["maps"],
                          opset_version=17, dynamo=False, dynamic_axes=axes)
    return names


def check_onnx(path, names, case_inputs, code, want, dx, dy):
    """Largest difference between ONNX Runtime and PyTorch on one self-test region, or a note why it was not run."""
    try:
        import onnxruntime
    except ImportError:
        return "not checked (onnxruntime is not installed)"
    feeds = {"code": np.asarray(code, np.float32)[None]}
    feeds.update({n: t.numpy()[None] for n, t in zip([n for n in names if n != "code"], case_inputs)})
    got = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, feeds)[0][0]
    want = want.numpy()
    got = got[:, dy:dy + want.shape[1], dx:dx + want.shape[2]]
    worst = float(np.abs(got - want).max())
    if worst > 0.01:
        sys.exit(f"{path} does not give what PyTorch gives: the largest difference is {worst:.2e}")
    return f"largest difference from PyTorch {worst:.2e}"


def region_inputs(model, seed, x0, y0, w, h, lattice_params):
    """The inputs region.generate_region_float builds for pixels [x0, x0+w) x [y0, y0+h)."""
    from texsynth.noise import build_input
    from texsynth.region import stage_inputs

    cfg = model.cfg
    ax0, ax1 = model.in_range(x0, x0 + w)
    ay0, ay1 = model.in_range(y0, y0 + h)
    z = build_input(cfg.noise_ch, cfg.coarse, seed, ax0, ay0, ax1 - ax0, ay1 - ay0,
                    plattice=lattice_params if cfg.plattice else None, stride=model.stride)
    return [z] + stage_inputs(model, seed, ax0, ay0, ax1, ay1, lattice_params)


def write_selftest(model, seed, codes, manifest, folder):
    """Inputs and outputs of three regions as PyTorch makes them, for the plugin's self-test."""
    import torch
    from texsynth.color import apply_transform
    from texsynth.maps import generate_maps
    from texsynth.region import generate_region, generate_region_float

    blobs, off, cases = [], 0, []

    def add(t, dtype="<f4"):
        nonlocal off
        a = np.ascontiguousarray(np.asarray(t), dtype=dtype)
        blobs.append(a.tobytes())
        entry = {"offset": off, "count": int(a.size), "shape": list(a.shape), "type": dtype}
        off += a.nbytes
        return entry

    textures = manifest["textures"]
    for k, (x, y, w, h, ti) in enumerate(SELFTEST):
        t = textures[ti % len(textures)]
        name = t["name"]
        lp = t.get("latticeRaw")
        color = (np.asarray(t["colorA"], np.float32), np.asarray(t["colorB"], np.float32)) if "colorA" in t else None
        height = model.cfg.out_ch >= 4
        gx, gy, gw, gh = (x - 1, y - 1, w + 2, h + 2) if height else (x, y, w, h)   # normals need one more pixel
        ins = region_inputs(model, seed, gx, gy, gw, gh, lp)
        raw = generate_region_float(model, seed, gx, gy, gw, gh, code=codes[name], lattice_params=lp)
        case = {"texture": name, "x": x, "y": y, "w": w, "h": h, "grown": [gx, gy, gw, gh],
                "inputs": [add(i.numpy()) for i in ins], "raw": add(raw.numpy())}
        dx = gx - model.out_range(*model.in_range(gx, gx + gw))[0]
        dy = gy - model.out_range(*model.in_range(gy, gy + gh))[0]
        print(f"  self-test region {k} ({name}): ONNX "
              + check_onnx(os.path.join(folder, "model.onnx"), manifest["inputs"], ins, t["code"], raw, dx, dy), flush=True)
        if height:
            m = generate_maps(model, seed, x, y, w, h, code=codes[name], lattice_params=lp, color=color,
                              normal_strength=t["strength"])
            case["diffuse"] = add(m["diffuse"], "u1")
            case["height"] = add(m["height"], "<u2")
            case["normal"] = add(m["normal"], "u1")
        else:
            case["diffuse"] = add(generate_region(model, seed, x, y, w, h, code=codes[name]), "u1")
        cases.append(case)
    with open(os.path.join(folder, "selftest.bin"), "wb") as fh:
        for b in blobs:
            fh.write(b)
    with open(os.path.join(folder, "selftest.json"), "w") as fh:
        json.dump({"cases": cases, "note": "float32 little endian unless type says otherwise; maps are (C, H, W), "
                   "diffuse and normal (H, W, 3), height (H, W); diffuse has the colour correction"}, fh, indent=1)
    return len(cases)


def export_model(ckpt, folder, texture_names, photos):
    import torch
    from texsynth import checkpoint

    torch.set_grad_enabled(False)
    model, codes, seed = checkpoint.load(ckpt)
    check_supported(model)
    cfg = model.cfg
    os.makedirs(folder, exist_ok=True)

    names = [n for n in texture_names if n]
    for n in names:                                # the project's own photos give each texture its colour correction
        p = os.path.join(ROOT, "assets", "materials", f"{n}_diff.png")
        if n not in photos and os.path.exists(p):
            photos[n] = p
    textures = []
    if cfg.out_ch >= 4:
        from export_web import height_textures
        from texsynth.noise import canon_params
        stored = checkpoint.load_lattice_params(ckpt)
        consts, _ = height_textures(model, seed, ckpt, codes, names, photos, folder)
        for n, c in zip(names, consts):
            t = {"name": n, "code": codes[n].tolist(), "lattice": c["lattice"], "strength": c["strength"],
                 "photo": c["photo"]}
            if "colorA" in c:
                t["colorA"], t["colorB"] = c["colorA"], c["colorB"]
            # the raw parameters give the same canonical lattice; keep them for the self-test's PyTorch side
            raw = stored.get(n)
            if raw is None:
                from texsynth.pitch import lattice_params
                from PIL import Image
                raw = lattice_params(np.asarray(Image.open(photos[n]).convert("RGB")).astype(np.float64) / 255.0)
            if any(float(v) for v in raw[6:]):
                sys.exit(f"{n}: the Unreal plugin draws plain grids only, not the layout {list(raw[6:])}")
            assert list(canon_params(raw)) == c["lattice"], n
            t["latticeRaw"] = [float(v) for v in raw]
            textures.append(t)
    else:
        for n in names:
            if n not in codes:
                sys.exit(f"{n}: not in {ckpt} (a model without height has no encoder for photos)")
            textures.append({"name": n, "code": codes[n].tolist()})

    inputs = export_onnx(model, os.path.join(folder, "model.onnx"))
    manifest = {
        "format": "InfiniteTexture/1", "onnx": "model.onnx", "inputs": inputs, "output": "maps",
        "seed": int(seed), "noiseCh": cfg.noise_ch, "coarse": [list(c) for c in cfg.coarse],
        "plattice": bool(cfg.plattice), "platticeStages": bool(cfg.plattice_stages), "noiseStages": cfg.noise_stages,
        "stride": model.stride, "ops": [[k, int(p)] for k, p in model.ops], "inCh": cfg.in_ch,
        "stageCh": cfg.stage_ch, "stages": len(model.inject), "outCh": cfg.out_ch, "embedDim": cfg.embed_dim,
        "receptiveField": model.receptive_field(), "params": model.n_params(),
        "source": os.path.relpath(os.path.abspath(ckpt), os.path.abspath(ROOT)).replace(os.sep, "/"),
        "exported": datetime.date.today().isoformat(), "textures": textures,
    }
    n_cases = write_selftest(model, seed, codes, manifest, folder)
    for t in textures:
        t.pop("latticeRaw", None)
    with open(os.path.join(folder, "model.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    size = os.path.getsize(os.path.join(folder, "model.onnx")) / 1e6
    print(f"wrote {folder}: model.onnx ({size:.1f} MB), {len(textures)} textures, {n_cases} self-test regions")


def install(project, add_code):
    from export_unreal_sim import BUILD, MODULE, TARGET, write_if_missing

    projects = [f for f in os.listdir(project) if f.endswith(".uproject")]
    if len(projects) != 1:
        sys.exit(f"expected one .uproject in {project}")
    uproject = os.path.join(project, projects[0])
    plugin = os.path.join(project, "Plugins", "InfiniteTexture")
    shutil.copytree(os.path.join(ROOT, "unreal", "InfiniteTexture"), plugin, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("Binaries", "Intermediate"))
    print(f"plugin  -> {plugin}")

    # Package the model folder with a game: it is read as plain files, not as assets.
    ini = os.path.join(project, "Config", "DefaultGame.ini")
    line = f'+DirectoriesToAlwaysStageAsNonUFS=(Path="{CONTENT_DIR}")'
    text = open(ini, encoding="utf-8").read() if os.path.exists(ini) else ""
    if line not in text:
        section = "[/Script/UnrealEd.ProjectPackagingSettings]"
        text = text.replace(section, section + "\n" + line, 1) if section in text else \
            text.rstrip("\n") + ("\n\n" if text else "") + section + "\n" + line + "\n"
        os.makedirs(os.path.dirname(ini), exist_ok=True)
        with open(ini, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"packaging: {CONTENT_DIR} added to {ini}")

    if add_code:
        name = os.path.splitext(projects[0])[0]
        src = os.path.join(project, "Source")
        for p, t in [(os.path.join(src, f"{name}.Target.cs"), TARGET.format(name=name, kind="Game", project=name)),
                     (os.path.join(src, f"{name}Editor.Target.cs"),
                      TARGET.format(name=name + "Editor", kind="Editor", project=name)),
                     (os.path.join(src, name, f"{name}.Build.cs"), BUILD.format(project=name)),
                     (os.path.join(src, name, f"{name}.cpp"), MODULE.format(project=name))]:
            if write_if_missing(p, t):
                print(f"wrote   {p}")
        info = json.load(open(uproject, encoding="utf-8"))
        modules = info.setdefault("Modules", [])
        if not any(m.get("Name") == name for m in modules):
            modules.append({"Name": name, "Type": "Runtime", "LoadingPhase": "Default"})
        plugins = info.setdefault("Plugins", [])
        for p in ("InfiniteTexture", "NNERuntimeORT", "ProceduralMeshComponent"):
            if not any(q.get("Name") == p for q in plugins):
                plugins.append({"Name": p, "Enabled": True})
        with open(uproject, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(info, fh, indent="\t")
        print(f"turned on InfiniteTexture, NNERuntimeORT and ProceduralMeshComponent in {uproject}")


def main():
    ap = argparse.ArgumentParser(description="Put the endless texture generator into an Unreal Engine project.")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--project", help="the folder of the .uproject: copies the plugin and writes the model")
    where.add_argument("--out", help="write only the model folder, here")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "universal_height", "model.pt"))
    ap.add_argument("--name", help="the model folder's name (default: the checkpoint's folder)")
    ap.add_argument("--textures", default=DEFAULT_TEXTURES, help="comma-separated textures to ship")
    ap.add_argument("--photo", action="append", default=[], help="name=path of a texture's colour photo; a texture "
                    "the checkpoint does not have is encoded from it")
    ap.add_argument("--add-code", action="store_true", help="add the C++ module a Blueprint-only project needs")
    ap.add_argument("--src", default=os.path.join(ROOT, "src"), help="the texsynth source tree to use")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    name = a.name or os.path.basename(os.path.dirname(os.path.abspath(a.model)))
    if a.project:
        install(a.project, a.add_code)
        folder = os.path.join(a.project, "Content", *CONTENT_DIR.split("/"), name)
    else:
        folder = a.out
    photos = dict(p.split("=", 1) for p in a.photo)
    names = a.textures.split(",")
    names += [n for n in photos if n not in names]
    export_model(a.model, folder, names, photos)


if __name__ == "__main__":
    main()
