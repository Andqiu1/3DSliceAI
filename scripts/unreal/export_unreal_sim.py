"""Put the cutting and breaking sim into an Unreal Engine project.

    python scripts/unreal/export_unreal_sim.py --project C:/Users/me/UnrealProjects/MyProject --add-code

It copies, into the project:
  Plugins/SliceSim     the C++ plugin in unreal/SliceSim (the port of pages/assets/cut.js and its networks)
  SliceData/cut        the blocks of the browser demo (index.json and the two atlases of each block)
  SliceData/cracks     the crack network, as the browser reads it (model.json and model.bin)
  SliceData/fracture   the fracture network: model.json for its settings, fracture.onnx for Unreal's NNE
  SliceData/statue     the statue the block can start as (made once by make_statue_shape.py, about half a minute)

The ONNX file is exported from models/fracture_net/model.pt and checked against PyTorch with onnxruntime when
that is installed.  --add-code gives a Blueprint-only project the small C++ module it needs before Unreal will
build a code plugin, and turns the plugin on in the .uproject.  Close the editor before building.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

TARGET = """using UnrealBuildTool;

public class {name}Target : TargetRules
{{
	public {name}Target(TargetInfo Target) : base(Target)
	{{
		Type = TargetType.{kind};
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("{project}");
	}}
}}
"""

BUILD = """using UnrealBuildTool;

public class {project} : ModuleRules
{{
	public {project}(ReadOnlyTargetRules Target) : base(Target)
	{{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] {{ "Core", "CoreUObject", "Engine" }});
	}}
}}
"""

MODULE = """#include "Modules/ModuleManager.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, {project}, "{project}");
"""


def write_if_missing(path, text):
    if os.path.exists(path):
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return True


def add_code(project_dir, uproject):
    name = os.path.splitext(os.path.basename(uproject))[0]
    src = os.path.join(project_dir, "Source")
    made = [p for p, t in [
        (os.path.join(src, f"{name}.Target.cs"), TARGET.format(name=name, kind="Game", project=name)),
        (os.path.join(src, f"{name}Editor.Target.cs"), TARGET.format(name=name + "Editor", kind="Editor", project=name)),
        (os.path.join(src, name, f"{name}.Build.cs"), BUILD.format(project=name)),
        (os.path.join(src, name, f"{name}.cpp"), MODULE.format(project=name)),
    ] if write_if_missing(p, t)]
    with open(uproject, encoding="utf-8") as fh:
        info = json.load(fh)
    modules = info.setdefault("Modules", [])
    if not any(m.get("Name") == name for m in modules):
        modules.append({"Name": name, "Type": "Runtime", "LoadingPhase": "Default"})
    plugins = info.setdefault("Plugins", [])
    for plugin in ("SliceSim", "NNERuntimeORT"):
        if not any(p.get("Name") == plugin for p in plugins):
            plugins.append({"Name": plugin, "Enabled": True})
    with open(uproject, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(info, fh, indent="\t")
    return made


def export_onnx(path):
    import numpy as np
    import torch
    from texsynth.fracnet import Fracture

    fr = Fracture.load(os.path.join(ROOT, "models", "fracture_net", "model.pt"))
    fr.net.eval()
    x = torch.randn(1, fr.depth, 64, 96)
    torch.onnx.export(fr.net, x, path, opset_version=17, dynamo=False, input_names=["log_toughness"], output_names=["height"],
                      dynamic_axes={"log_toughness": {2: "H", 3: "W"}, "height": {1: "H", 2: "W"}})
    try:
        import onnxruntime
    except ImportError:
        return "exported (onnxruntime is not installed, so it was not checked)"
    with torch.no_grad():
        want = fr.net(x).numpy()
    got = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"log_toughness": x.numpy()})[0]
    return f"exported, largest difference from PyTorch {float(np.abs(got - want).max()):.2e}"


def main():
    ap = argparse.ArgumentParser(description="Put the cutting and breaking sim into an Unreal Engine project.")
    ap.add_argument("--project", required=True, help="the folder of the .uproject")
    ap.add_argument("--add-code", action="store_true", help="add the C++ module a Blueprint-only project needs")
    ap.add_argument("--onnx", help="an exported fracture.onnx to copy instead of exporting one")
    a = ap.parse_args()
    projects = [f for f in os.listdir(a.project) if f.endswith(".uproject")]
    if len(projects) != 1:
        sys.exit(f"expected one .uproject in {a.project}")
    uproject = os.path.join(a.project, projects[0])

    plugin = os.path.join(a.project, "Plugins", "SliceSim")
    shutil.copytree(os.path.join(ROOT, "unreal", "SliceSim"), plugin, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("Binaries", "Intermediate"))
    data = os.path.join(a.project, "SliceData")
    assets = os.path.join(ROOT, "pages", "assets")
    shutil.copytree(os.path.join(assets, "cut"), os.path.join(data, "cut"), dirs_exist_ok=True)
    shutil.copytree(os.path.join(assets, "cracks"), os.path.join(data, "cracks"), dirs_exist_ok=True)
    os.makedirs(os.path.join(data, "fracture"), exist_ok=True)
    shutil.copy2(os.path.join(assets, "fracture", "model.json"), os.path.join(data, "fracture", "model.json"))
    onnx_path = os.path.join(data, "fracture", "fracture.onnx")
    if a.onnx:
        shutil.copy2(a.onnx, onnx_path)
        note = "copied"
    else:
        note = export_onnx(onnx_path)
    statue = os.path.join(data, "statue", "statue.shape")
    if not os.path.exists(statue):
        sys.path.insert(0, os.path.join(ROOT, "scripts", "art"))
        import make_statue_shape
        from pathlib import Path

        if make_statue_shape.MESH.exists():
            depth, _ = make_statue_shape.make_shape(make_statue_shape.MESH, 154, (224, 160, 160))
            make_statue_shape.write_shape(Path(statue), depth)
            print(f"statue  -> {statue}")
    print(f"plugin  -> {plugin}")
    print(f"data    -> {data}")
    print(f"fracture.onnx {note}")
    if a.add_code:
        for path in add_code(a.project, uproject):
            print(f"wrote   {path}")
        print(f"turned on SliceSim and NNERuntimeORT in {uproject}")


if __name__ == "__main__":
    main()
