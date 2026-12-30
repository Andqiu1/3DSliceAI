"""Make SliceKit, the plugin that lets other people's Unreal 5.9 games use our breaking and our textures.

    python unreal/make_sdk.py

It needs what unreal/make_village_game.py needs (Unreal 5.9, Python with torch, numpy, pillow and onnx, and a compiler) and
works in a folder of its own, SliceKitBuild in your home folder (--work names another).  The steps:
  gather    one plugin out of the four in this repository, inside a small project that only serves to build it
  data      the networks and photographed stones, written from this repository
  build     compiles it for the Unreal editor
  setup     makes its materials, one set of finished textures and the example level, in an editor without a window
  plugin    has Unreal build the plugin for use in any project, for the editor and for packaged games
  zip       packs it: SliceKit-Windows.zip or SliceKit-Mac.zip, ready to be unpacked into a project's Plugins folder
  try       unpacks that zip into an empty project, for a look at the example level
Name steps to do only those:  python unreal/make_sdk.py setup plugin zip

A plugin that is built on Windows runs in the editor on Windows.  Its source comes with it, so that a Mac can build its own.
"""
import argparse
import json
import platform
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import make_village_game as game
from make_village_game import MAC, REPO, SYSTEM, VERSION, failed, find_engine, run, stop, write

NAME = "SliceKitHost"
STEPS = ["gather", "data", "build", "setup", "plugin", "zip", "try"]
CODE = {"InfiniteTexture": ["InfiniteTexture", "InfiniteTextureEditor"], "SliceSim": ["SliceSim"], "Village": ["Village"], "SliceKit": ["SliceKit"]}
MARK = "made by make_sdk.txt"
RENDERING = "\n".join(game.FILES["Config/DefaultEngine.ini"].split("\n")[4:])        # as the village's, without its start level


def project_file(path, plugins, module=None):
    write(path, json.dumps({"FileVersion": 3, "EngineAssociation": VERSION, "Category": "", "Description": "",
                            **({"Modules": [{"Name": module, "Type": "Runtime", "LoadingPhase": "Default"}]} if module else {}),
                            "Plugins": [{"Name": p, "Enabled": True} for p in plugins]}, indent="\t") + "\n")


def gather(a):
    if a.host.exists() and any(a.host.iterdir()) and not (a.host / MARK).exists():
        stop(f"{a.host} is there already and was not made by this script.  Name another folder with --work.")
    write(a.host / MARK, "Everything in this folder can be made again with unreal/make_sdk.py from the 3DSliceAI repository.\n")
    project_file(a.host / f"{NAME}.uproject", ["SliceKit", "PythonScriptPlugin"], NAME)
    for name, text in game.FILES.items():
        if name.startswith("Source/"):
            write(a.host / name.replace(game.NAME, NAME), text.replace(game.NAME, NAME))
    write(a.host / "Config/DefaultEngine.ini", RENDERING)
    wanted = {Path("SliceKit.uplugin"): REPO / "unreal/SliceKit/SliceKit.uplugin", Path("Config/FilterPlugin.ini"): REPO / "unreal/SliceKit/Config/FilterPlugin.ini",
              Path("README.md"): REPO / "unreal/SliceKit/README.md"}
    for plugin, modules in CODE.items():
        for module in modules:
            for p in (REPO / "unreal" / plugin / "Source" / module).rglob("*"):
                if p.is_file():
                    wanted[Path("Source") / module / p.relative_to(REPO / "unreal" / plugin / "Source" / module)] = p
    for p in (REPO / "unreal/Village/Art").rglob("*"):
        if p.is_file():
            wanted[p.relative_to(REPO / "unreal/Village")] = p
    for name, source in wanted.items():
        write(a.plugin / name, source.read_bytes())
    for old in [p for part in ("Source", "Art") for p in (a.plugin / part).rglob("*") if p.is_file() and p.relative_to(a.plugin) not in wanted]:
        old.unlink()                           # a file that the repository no longer has
    print(f"  {a.plugin}")


def data(a):
    out = a.plugin / "Data"
    env = dict(game.os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    village, stone = out / "VillageData", out / "SliceData"
    run([sys.executable, REPO / "scripts/unreal/export_unreal_village.py", "--textures", REPO / "models/village/textures.pt", "--panel", REPO / "models/village/panel.pt", "--out", village], a.work / "networks.log", cwd=REPO, env=env)
    run([sys.executable, REPO / "scripts/unreal/export_village_photos.py", "--out", village], a.work / "photos.log", cwd=REPO, env=env)
    if a.slice_data:
        shutil.copytree(a.slice_data, stone, dirs_exist_ok=True)
    else:                                      # without the small networks for a first look at large breaks, which are not in the repository
        sys.path.insert(0, str(REPO / "scripts/unreal"))
        import export_unreal_sim
        for part in ("cut", "cracks"):
            shutil.copytree(REPO / "pages/assets" / part, stone / part, dirs_exist_ok=True)
        (stone / "fracture").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "pages/assets/fracture/model.json", stone / "fracture/model.json")
        print("  fracture.onnx " + export_unreal_sim.export_onnx(str(stone / "fracture/fracture.onnx")))
    run([sys.executable, REPO / "scripts/unreal/export_unreal_texture.py", "--out", out / "InfiniteTexture/universal_height"], a.work / "endless.log", cwd=REPO, env=env)


def build(a):
    script, log = a.engine / "Engine/Build/BatchFiles" / ("Mac/Build.sh" if MAC else "Build.bat"), a.work / "build.log"
    run([script, NAME + "Editor", SYSTEM, "Development", f"-Project={a.host / (NAME + '.uproject')}", "-WaitMutex"], log)
    if not (a.plugin / "Binaries" / SYSTEM / "UnrealEditor.modules").exists():
        failed("the compiler ended without an error, but it did not make the plugin.", log)


def editor(a, project, script, what, makes):
    log, began = a.work / f"setup_{what}.log", time.time()
    run([a.engine / "Engine/Binaries" / SYSTEM / ("UnrealEditor-Cmd" if MAC else "UnrealEditor-Cmd.exe"), project, "-run=pythonscript", f"-script={script.as_posix()} {what}",
         "-unattended", "-nosplash", "-AllowCommandletRendering", f"-abslog={log}"], log, quiet=True)
    if not makes.exists() or makes.stat().st_mtime < began - 2:
        failed(f"the editor ended without an error, but it did not make {makes.name}.", log)


def setup(a):
    project, script = a.host / f"{NAME}.uproject", REPO / "unreal/setup_sdk.py"
    if not a.example_only:
        for folder in ("Village", "SliceSim", "InfiniteTexture"):       # the plugin's classes hold on to materials that are there already, and the editor dies of changing those
            shutil.rmtree(a.plugin / "Content" / folder, ignore_errors=True)
        editor(a, project, script, "materials", a.plugin / "Content/InfiniteTexture/M_InfiniteTextureTile.uasset")
        if not all((a.plugin / f"Content/Village/{n}.uasset").exists() for n in ("M_GolemPaint", "M_GolemEyes")):
            failed("the editor ended without an error, but it did not make the materials of the golems.", a.work / "setup_materials.log")
    shutil.rmtree(a.plugin / "Content/Example", ignore_errors=True)            # Unreal makes no level where there is one
    editor(a, project, script, "example", a.plugin / "Content/Example/EveryMaterial.umap")
    # The first set of textures goes along, so that nobody has to wait for it.
    ready = a.host / "Saved/Village/textures_1.bin"
    if not ready.exists():
        failed("the textures of seed 1 were not made.", a.work / "setup_example.log")
    shutil.copy2(ready, a.plugin / "Data/VillageData/textures_1.bin")


def plugin(a):
    if a.made.exists():
        shutil.rmtree(a.made)
    script, log = a.engine / "Engine/Build/BatchFiles" / ("RunUAT.sh" if MAC else "RunUAT.bat"), a.work / "plugin.log"
    while True:
        try:
            run([script, "BuildPlugin", f"-Plugin={a.plugin / 'SliceKit.uplugin'}", f"-Package={a.made}", f"-TargetPlatforms={SYSTEM}", "-NoP4", "-utf8output", "-unattended"], log)
            break
        except SystemExit:                     # Unreal builds one thing at a time on a computer, and this step does not wait by itself
            if not re.search("conflicting ?instance", log.read_text(encoding="utf-8", errors="replace"), re.I):
                raise
            print("  Another Unreal build is running.  This one tries again in 20 seconds.", flush=True)
            time.sleep(20)
    for part in (f"Binaries/{SYSTEM}/UnrealEditor.modules", "Data/VillageData/textures.onnx", "Content/Example/SliceKitExample.umap", "Content/Example/EveryMaterial.umap"):
        if not (a.made / part).exists():
            failed(f"the plugin was built, but {part} is missing in it.", log)
    # A plugin that is on by itself does not make Unreal compile a program for a project without code: the packaged game would lack
    # all of this code, without an error.  So it has to be switched on by hand, and Unreal's plugin builder drops the line that says so.
    about = a.made / "SliceKit.uplugin"
    write(about, json.dumps({**json.loads(about.read_text(encoding="utf-8-sig")), "EnabledByDefault": False}, indent="\t") + "\n")


def try_(a):
    """An empty project without any code of its own, as a game designer would start one, with what is in the zip."""
    if a.empty.exists():
        shutil.rmtree(a.empty)
    project_file(a.empty / "Empty.uproject", ["SliceKit"])
    write(a.empty / "Config/DefaultEngine.ini", "[/Script/EngineSettings.GameMapsSettings]\nGameDefaultMap=/SliceKit/Example/SliceKitExample\nEditorStartupMap=/SliceKit/Example/SliceKitExample\n")
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(a.empty / "Plugins")
    print(f"  {a.empty / 'Empty.uproject'}\n  Open it, or play the example at once:\n"
          f"  \"{a.engine / 'Engine/Binaries' / SYSTEM / 'UnrealEditor'}\" \"{a.empty / 'Empty.uproject'}\" /SliceKit/Example/SliceKitExample -game -windowed -ResX=1280 -ResY=720")


def hide_home(blob):
    """Compilers write the path of every source file into what they make.  The user name in it becomes as many x."""
    user = Path.home().name
    for form in ("utf-8", "utf-16-le"):
        for slash in ("\\", "/", "\\\\"):
            for folder in ("Users", "users", "home"):
                was = f"{folder}{slash}{user}".encode(form)
                blob = blob.replace(was, f"{folder}{slash}{'x' * len(user)}".encode(form))
    # Compiled files also name every text after its first letters, with ?2 for a backslash, and wide ones with ?$AA before each letter.
    wide = lambda text: "".join("?$AA" + c for c in text)
    for was, now in ((f"?2{user}?2", f"?2{'x' * len(user)}?2"), (f"?2{wide(user)}", f"?2{wide('x' * len(user))}")):
        blob = blob.replace(was.encode(), now.encode())
    return blob


def zip_(a):
    size = 0
    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(a.made.rglob("*")):
            if p.is_file() and p.suffix not in (".pdb", ".log"):
                blob = hide_home(p.read_bytes())
                size += len(blob)
                z.writestr("SliceKit/" + p.relative_to(a.made).as_posix(), blob, zipfile.ZIP_STORED if p.name.startswith("textures_") else zipfile.ZIP_DEFLATED)
    print(f"\nThe SDK is {a.zip} ({a.zip.stat().st_size / 1e6:.0f} MB, {size / 1e6:.0f} MB unpacked).")


def main():
    if platform.system() not in ("Windows", "Darwin"):
        stop("this makes the plugin for Windows or the Mac, on that system.")
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", metavar="step", help="only these steps: " + ", ".join(STEPS))
    ap.add_argument("--engine", default="", help=f"the folder of Unreal {VERSION}, where it is not found by itself")
    ap.add_argument("--work", type=Path, default=Path.home() / "SliceKitBuild", help="the folder to work in (default: %(default)s)")
    ap.add_argument("--slice-data", type=Path, help="a finished SliceData folder for the blocks (scripts/unreal/export_unreal_fast.py makes one)")
    ap.add_argument("--example-only", action="store_true", help="setup: the materials are there, make only the example level")
    a = ap.parse_args()
    if unknown := [s for s in a.steps if s not in STEPS]:
        stop(f"there is no step {unknown[0]}.  The steps are {', '.join(STEPS)}.")
    a.engine, a.work = find_engine(a.engine), a.work.expanduser().resolve()
    a.host, a.made, a.empty = a.work / NAME, a.work / "Made/SliceKit", a.work / "Empty"
    a.plugin, a.zip = a.host / "Plugins/SliceKit", a.work / f"SliceKit-{'Mac' if MAC else 'Windows'}.zip"
    print(f"Unreal: {a.engine}\nWorking in: {a.work}")
    for step in [s for s in STEPS if not a.steps or s in a.steps]:
        began = time.time()
        print(f"\n{step}", flush=True)
        (globals().get(step + "_") or globals()[step])(a)
        print(f"  {step} took {(time.time() - began) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
