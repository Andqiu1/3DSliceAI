"""Make the abandoned village as a game, on Windows or on a Mac, from nothing but this repository and Unreal 5.9.

    python unreal/make_village_game.py

A game for Windows is made on Windows, a game for the Mac on a Mac: Unreal cannot make one on the other.  Needed first:
  both      Unreal Engine 5.9, Python 3.10 or newer, and  pip install torch numpy pillow onnx
  Windows   Visual Studio 2022 with "Desktop development with C++"
  Mac       Xcode, opened once, and with Xcode 26 or newer also  xcodebuild -downloadComponent MetalToolchain

It works in a folder of its own, VillageBuild in your home folder (--work names another), and does six steps:
  project   a small Unreal project with the village's code in it
  data      the networks, the photographed stones, the hands and the golems' minds, written from this repository
  build     compiles the code for the Unreal editor
  setup     makes the materials and the level, then the golems' materials, in an editor without a window
  package   compiles the game and packs it
  finish    checks that the game has its data, adds a page on how to play, and on Windows a file to start it with
The first time takes long, since Unreal prepares every shader.  Later runs only do what has changed.  Name steps to do
only those:  python unreal/make_village_game.py setup package finish

The game is then in VillageBuild/Game/Windows or VillageBuild/Game/Mac.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NAME = "AbandonedVillage"
VERSION = "5.9"
MAC = platform.system() == "Darwin"
SYSTEM = "Mac" if MAC else "Win64"             # what Unreal calls it
STEPS = ["project", "data", "build", "setup", "package", "finish"]
MARK = "made by make_village_game.txt"         # only a folder with this file in it is ever written over
TOWN = REPO / "models/village/town.pt"         # the network for the stuffs of office parks, which a copy of the repository may lack

TARGET = """using UnrealBuildTool;

public class {name}Target : TargetRules
{{
	public {name}Target(TargetInfo Target) : base(Target)
	{{
		Type = TargetType.{type};
		DefaultBuildSettings = BuildSettingsVersion.Latest;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("{module}");
	}}
}}
"""

FILES = {
    f"Source/{NAME}.Target.cs": TARGET.format(name=NAME, type="Game", module=NAME),
    f"Source/{NAME}Editor.Target.cs": TARGET.format(name=NAME + "Editor", type="Editor", module=NAME),
    f"Source/{NAME}/{NAME}.Build.cs": f"""using UnrealBuildTool;

public class {NAME} : ModuleRules
{{
	public {NAME}(ReadOnlyTargetRules Target) : base(Target)
	{{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[] {{ "Core", "CoreUObject", "Engine" }});
	}}
}}
""",
    f"Source/{NAME}/{NAME}.cpp": f"""#include "Modules/ModuleManager.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, {NAME}, "{NAME}");
""",
    "Config/DefaultEngine.ini": """[/Script/EngineSettings.GameMapsSettings]
GameDefaultMap=/Game/Village/VillageMap
EditorStartupMap=/Game/Village/VillageMap

[/Script/Engine.RendererSettings]
r.AllowStaticLighting=False
r.Shadow.Virtual.Enable=1
r.AntiAliasingMethod=2
r.GenerateMeshDistanceFields=True
r.DynamicGlobalIlluminationMethod=1
r.ReflectionMethod=1
r.Substrate=True
r.Substrate.ProjectGBufferFormat=0
r.DefaultFeature.AutoExposure.ExtendDefaultLuminanceRange=True
r.DefaultFeature.LocalExposure.HighlightContrastScale=0.8
r.DefaultFeature.LocalExposure.ShadowContrastScale=0.8

; On a slow frame what falls is worked out in several small steps, or it ends up inside other things.
[/Script/Engine.PhysicsSettings]
bSubstepping=True
MaxSubstepDeltaTime=0.016667
MaxSubsteps=4

[/Script/HardwareTargeting.HardwareTargetingSettings]
TargetedHardwareClass=Desktop
AppliedTargetedHardwareClass=Desktop
DefaultGraphicsPerformance=Maximum
AppliedDefaultGraphicsPerformance=Maximum

[/Script/WindowsTargetPlatform.WindowsTargetSettings]
DefaultGraphicsRHI=DefaultGraphicsRHI_DX12
-D3D12TargetedShaderFormats=PCD3D_SM5
+D3D12TargetedShaderFormats=PCD3D_SM6
-D3D11TargetedShaderFormats=PCD3D_SM5
+D3D11TargetedShaderFormats=PCD3D_SM5

; The kind of processor the game is made on, and signed so that it runs without an Apple developer account.
[/Script/MacTargetPlatform.MacTargetSettings]
-TargetedRHIs=SF_METAL_SM5
+TargetedRHIs=SF_METAL_SM6
TargetArchitecture=MacTargetArchitectureAppleSilicon
DefaultArchitecture=MacTargetArchitectureHost
EditorDefaultArchitecture=MacTargetArchitectureHost

[/Script/MacTargetPlatform.XcodeProjectSettings]
bUseAutomaticCodeSigning=False
bMacSignToRunLocally=True
CodeSigningPrefix=local.texsynth

; The village makes its textures on several threads of its own at once, so each network gets one thread.  With a pool
; that all share they would fight for it.
[/Script/NNERuntimeORT.NNERuntimeORTSettings]
EditorThreadingOptions=(bUseGlobalThreadPool=False,IntraOpNumThreads=1,InterOpNumThreads=1,ExecutionMode=SEQUENTIAL)
GameThreadingOptions=(bUseGlobalThreadPool=False,IntraOpNumThreads=1,InterOpNumThreads=1,ExecutionMode=SEQUENTIAL)
""",
    # The networks and photographs lie outside Content, so the packager has to be told of them.
    "Config/DefaultGame.ini": """[/Script/UnrealEd.ProjectPackagingSettings]
+MapsToCook=(FilePath="/Game/Village/VillageMap")
+DirectoriesToAlwaysCook=(Path="/Game/Village")
+DirectoriesToAlwaysStageAsNonUFS=(Path="../VillageData")
""",
    # In a window at first, whichever way the game is started.
    "Config/DefaultGameUserSettings.ini": """[/Script/Engine.GameUserSettings]
bUseVSync=False
ResolutionSizeX=1280
ResolutionSizeY=720
LastUserConfirmedResolutionSizeX=1280
LastUserConfirmedResolutionSizeY=720
FullscreenMode=2
LastConfirmedFullscreenMode=2
PreferredFullscreenMode=1
Version=5
""",
}

HOW = """ABANDONED VILLAGE

Start: {start}
{again}

W A S D walk, mouse look, Space jump, Shift run, Ctrl or C crouch
1 hammer, 2 pickaxe, 3 axe, 4 hands (or the mouse wheel), 5 build
Left click strikes, right click strikes hard
With the hands: left click picks a piece up or puts it down, opens and shuts doors, and pulls loose bricks out of a wall;
right click pushes, or throws what you hold
F salvages the loose piece you look at or carry: four fifths of its weight go into your bank (hold F to take one after another).
Glass, carpet and sheet metal are worth nothing: F clears them away
B opens the bank: 100 kg of one stuff make a golem of it, 500 kg a worker, which fetches more of its own stuff
Golems follow you; G tells them to stay, and again to come.  With empty hands, left click picks one up, right click throws or
pushes it, and F while you hold one turns it back into all that it cost.  At most 20 golems, 5 of them workers.
A golem that is struck with a tool cracks, and after about three blows it falls to pieces, which can be salvaged like any others
5 builds with what is in the bank.  A preview shows where the part would stand, green where it can.  Left click builds it, right
click takes one back at its full weight, the wheel turns it, R changes the part (block, walls, doorway, window, pillar,
floor, steps) and T the stuff.  What you build stays in its place, and breaks like everything else

Two kinds of places: a village, or an office park of concrete frames, glass and car parks.  The game asks which whenever a
new place is made.  In a block, the columns carry everything: without one, what stood on it comes down, floor by floor.

Two ways to play.  Free village: no aim and no clock.  Wrecking day: ten minutes, a whole place and an empty bank of its own.
What you break lifts your level: light hands, big hammer, powder (Q throws a crate), thunder, mountain (X calls a boulder).
Three or four jobs are open at once, each with its own clock, and you cannot do them all.  H hands over an order from the
bank; 7, 8 and 9 choose the gift of a new level.  Your bank and golems of the free village wait and are not touched

E opens the menu: the way to play, another place by number or at random, mouse speed, graphics
{leave} closes the game

A place makes its textures the first time you go there, behind a loading screen that says how long it will take, about a
minute or two.  They are kept, so each place does this once.  A build may come with some places ready made: those open at once.

Credits: the hands are made from the 3D scan "Hand" by Artec 3D (www.artec3d.com/3d-models/hand), CC BY 4.0
(creativecommons.org/licenses/by/4.0); we thinned it, bent it into poses and coloured it. The photographs of brick, stone
and slate are from Poly Haven (polyhaven.com), CC0.
"""


def stop(message):
    sys.exit("\nStopped: " + message)


def failed(why, log):
    """Stops, with the lines of the log that look like errors, and says which file to send to whoever helps."""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
    # Unreal marks what matters with "Error:" and also shows harmless messages of its shader compiler that contain the word.
    bad = [re.sub(r"^\[[\d.:-]+\]\[ *\d+\]", "", line.rstrip())[:300] for line in lines if re.search(r"\berror\b|Traceback|BUILD FAILED", line, re.I) and not re.search(r"\b0 error|: Display:", line)]
    for line in list(dict.fromkeys(bad))[:20] or [line[:300] for line in lines[-12:]]:
        print("    " + line)
    stop(f"{why}\nThe whole log is {log}")


def run(command, log, quiet=False, **more):
    """Runs a program, shows what it says and keeps it in a log; stops everything if it fails.  A quiet one writes its log itself."""
    print("  " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    if quiet:
        code = subprocess.run([str(c) for c in command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **more).returncode
    else:
        # Straight into the file, and shown from there: Unreal leaves helpers running that would keep a pipe open for ever.
        with open(log, "wb") as kept, open(log, encoding="utf-8", errors="replace") as shown:
            p = subprocess.Popen([str(c) for c in command], stdout=kept, stderr=subprocess.STDOUT, **more)
            while True:
                ended = p.poll() is not None
                print(shown.read(), end="", flush=True)
                if ended:
                    break
                time.sleep(0.3)
        code = p.returncode
    if code:
        failed(f"the program above ended with code {code}.", log)


def find_engine(given):
    places = [given] if given else [os.environ.get("UE_ROOT")]
    if not given:
        if MAC:
            places += [f"/Users/Shared/Epic Games/UE_{VERSION}", Path.home() / f"Epic Games/UE_{VERSION}", f"/Applications/Epic Games/UE_{VERSION}"]
        else:
            import winreg
            for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                try:
                    with winreg.OpenKey(root, rf"SOFTWARE\EpicGames\Unreal Engine\{VERSION}") as key:
                        places.append(winreg.QueryValueEx(key, "InstalledDirectory")[0])
                except OSError:
                    pass
            places += [Path.home() / f"Epic Games/UE_{VERSION}", rf"C:\Program Files\Epic Games\UE_{VERSION}"]
    for place in places:
        if place and (Path(place) / "Engine/Build/BatchFiles").is_dir():
            return Path(place)
    stop(f"Unreal Engine {VERSION} was not found" + (f" in {given}" if given else "") + ".  Name its folder, the one with Engine in it:  --engine \"<folder>\"")


def write(path, what):
    """Writes a file only if it would change, so that Unreal does not build everything again."""
    what = what.encode("utf-8") if isinstance(what, str) else what.replace(b"\r\n", b"\n") if path.suffix in (".h", ".cpp", ".cs", ".uplugin") else what
    if path.exists() and path.read_bytes() == what:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(what)


def project(a):
    folder = a.project
    if folder.exists() and any(folder.iterdir()) and not (folder / MARK).exists():
        stop(f"{folder} is there already and was not made by this script.  Name another folder with --work.")
    write(folder / MARK, "Everything in this folder can be made again with unreal/make_village_game.py from the 3DSliceAI repository.\n")
    write(folder / f"{NAME}.uproject", json.dumps({
        "FileVersion": 3, "EngineAssociation": VERSION, "Category": "", "Description": "An abandoned village made from one number",
        "Modules": [{"Name": NAME, "Type": "Runtime", "LoadingPhase": "Default"}],
        "Plugins": [{"Name": "Village", "Enabled": True}, {"Name": "NNERuntimeORT", "Enabled": True}, {"Name": "PythonScriptPlugin", "Enabled": True, "TargetAllowList": ["Editor"]}],
    }, indent="\t") + "\n")
    for name, text in FILES.items():
        write(folder / name, text)
    source, plugin = REPO / "unreal/Village", folder / "Plugins/Village"
    wanted = [p.relative_to(source) for p in source.rglob("*") if p.is_file() and p.relative_to(source).parts[0] in ("Source", "Art", "Village.uplugin")]
    for name in wanted:
        write(plugin / name, (source / name).read_bytes())
    for old in [p for part in ("Source", "Art") for p in (plugin / part).rglob("*") if p.is_file() and p.relative_to(plugin) not in wanted]:
        old.unlink()                           # a file that the repository no longer has
    print(f"  {folder}")


def data(a):
    out = a.project / "VillageData"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    town = ["--town", TOWN] if TOWN.exists() else []
    run([sys.executable, REPO / "scripts/unreal/export_unreal_village.py", "--textures", REPO / "models/village/textures.pt", *town, "--panel", REPO / "models/village/panel.pt", "--out", out], a.work / "networks.log", cwd=REPO, env=env)
    run([sys.executable, REPO / "scripts/unreal/export_village_photos.py", "--out", out], a.work / "photos.log", cwd=REPO, env=env)
    if town:
        check_town(out)
    else:
        earlier = all((out / n).exists() for n in ("town.onnx", "town.json"))
        print(f"  There is no {TOWN}, so no network for the stuffs of office parks was written.  " +
              ("The one written earlier stays in use." if earlier else "Without it the game makes villages only, and does not ask for the kind of place.") +
              "\n  scripts/train/train_village.py --names town trains it.")


def check_town(out):
    """The game takes town.json only if it goes with textures.json: both networks built alike, its slices right after the village's."""
    village, town = (json.loads((out / n).read_text(encoding="utf-8")) for n in ("textures.json", "town.json"))
    first = len(village["materials"])
    alike = all(town.get(k) == v for k, v in village.items() if k not in ("format", "materials"))
    if town.get("format") != "VillageTown/1" or not alike or [m.get("slice") for m in town["materials"]] != list(range(first, first + len(town["materials"]))):
        stop(f"{out / 'town.json'} does not go with textures.json beside it, so the game would leave the stuffs of office parks plain.\n"
             f"Train {TOWN} like models/village/textures.pt (scripts/train/train_village.py --names town) and run the step data again.")
    if not (out / "town.onnx").exists():
        stop(f"there is no town.onnx in {out}.  Run the step data again.")


def build(a):
    script = a.engine / "Engine/Build/BatchFiles" / ("Mac/Build.sh" if MAC else "Build.bat")
    log = a.work / "build.log"
    run([script, NAME + "Editor", SYSTEM, "Development", f"-Project={a.uproject}", "-WaitMutex"], log)
    if not (a.project / "Binaries" / SYSTEM / "UnrealEditor.modules").exists():     # Unreal's script for the Mac hides some failures
        failed("the compiler ended without an error, but it did not make the village's code.", log)


def setup(a):
    editor = a.engine / "Engine/Binaries" / SYSTEM / ("UnrealEditor-Cmd" if MAC else "UnrealEditor-Cmd.exe")
    log = a.work / "setup.log"
    began = time.time()
    run([editor, a.uproject, "-run=pythonscript", f"-script={(REPO / 'unreal/setup_village.py').as_posix()}", "-unattended", "-nosplash", "-AllowCommandletRendering", f"-abslog={log}"], log, quiet=True)
    level = a.project / "Content/Village/VillageMap.umap"
    if not level.exists() or level.stat().st_mtime < began - 2:
        failed("the editor ended without an error, but it did not make the level.", log)
    # What is painted on the golems, and their eyes, have materials of their own.
    run([editor, a.uproject, "-run=pythonscript", f"-script={(REPO / 'unreal/setup_golems.py').as_posix()}", "-unattended", "-nosplash", "-AllowCommandletRendering", f"-abslog={a.work / 'setup_golems.log'}"], a.work / "setup_golems.log", quiet=True)
    if not all((a.project / "Content/Village" / f"{n}.uasset").exists() for n in ("M_GolemPaint", "M_GolemEyes")):
        failed("the editor ended without an error, but it did not make the materials of the golems.", a.work / "setup_golems.log")


def package(a):
    if not (a.project / "Content/Village/VillageMap.umap").exists():
        stop("the project has no level yet.  Run the step setup first.")
    # Cleared here and not left to the packager, which has stopped at a staged copy of the last run without saying so.
    staged = a.project / "Saved/StagedBuilds"
    if staged.exists():
        shutil.rmtree(staged)
    began, log = time.time(), a.work / "package.log"
    script = a.engine / "Engine/Build/BatchFiles" / ("RunUAT.sh" if MAC else "RunUAT.bat")
    run([script, "BuildCookRun", f"-project={a.uproject}", f"-target={NAME}", "-noP4", f"-platform={SYSTEM}", "-clientconfig=Development", "-build", "-cook", "-iterativecooking", "-map=/Game/Village/VillageMap",
         "-stage", "-pak", "-archive", f"-archivedirectory={a.game.parent}", "-nocompileeditor", "-skipbuildeditor", "-nodebuginfo", "-utf8output", "-unattended"], log)
    app, whole = a.game / f"{NAME}.app", staged / f"{SYSTEM}/{NAME}.app"
    if MAC and whole.exists():
        # Unreal 5.9 archives the bare program from Binaries/Mac, without the game's content, over whatever app was
        # there; the staged app has the content inside, signed.  ditto keeps the signature whole.
        shutil.rmtree(app, ignore_errors=True)
        run(["ditto", whole, app], log, quiet=True)
    paks = [p for p in a.game.rglob("*.pak") if p.stat().st_mtime > began - 2]
    if not paks:
        failed(f"the packager ended without an error, but there is no new game in {a.game}.", log)


def finish(a):
    start = a.game / (f"{NAME}.app" if MAC else f"{NAME}.exe")
    inside = start / "Contents/UE" / NAME if MAC else a.game / NAME
    if not start.exists():
        stop(f"there is no {start}.  Run the step package first.")
    wanted = ["panel.onnx", "textures.onnx", "textures.json", "photos.bin", "hands.bin", "golems.bin", "golembody.bin"] + (["town.onnx", "town.json"] if TOWN.exists() else [])
    missing = [n for n in wanted if not (inside / "VillageData" / n).exists()]
    if missing:
        stop(f"the game lacks {', '.join(missing)} in {inside / 'VillageData'}.  Run the steps data, package and finish again.")
    if not (inside / "VillageData/town.onnx").exists():
        print("  This game has no network for the stuffs of office parks (town.onnx): it makes villages only, and does not ask for the kind of place.")
    if MAC:
        text = HOW.format(start=f"{NAME}.app", leave="Cmd+Q", again=f"Village 2:  in a terminal in this folder   open {NAME}.app --args -VillageSeed=2\n\n"
                          "A Mac that did not make this game itself refuses to open it at first, since it is not signed by a known developer.\n"
                          "Try to open it once, then allow it under System Settings > Privacy & Security > Open Anyway.")
        subprocess.run(["codesign", "--verify", "--deep", str(start)], check=False)
    else:
        # AbandonedVillage.exe looks here for what a PC may lack, and offers to install it.
        redist = "Engine/Extras/Redist/en-us"
        for name in ("vc_redist.x64.exe", "GameInputRedist.msi"):
            if (a.engine / redist / name).exists():
                (a.game / redist).mkdir(parents=True, exist_ok=True)
                shutil.copy2(a.engine / redist / name, a.game / redist / name)
        (a.game / "Play village.bat").write_bytes(f"@echo off\r\nrem Alt+F4 closes the game.\r\nstart \"\" \"%~dp0{NAME}.exe\" %*\r\n".encode())
        text = HOW.format(start="Play village.bat", leave="Alt+F4", again="Village 2:  open a terminal here and type   & '.\\Play village.bat' -VillageSeed=2")
    (a.game / "How to play.txt").write_text(text, encoding="utf-8", newline="\n" if MAC else "\r\n")
    size = sum(p.stat().st_size for p in a.game.rglob("*") if p.is_file() and not p.is_symlink())
    print(f"\nThe game is {start} ({size / 1e6:.0f} MB with everything in {a.game}).")


def main():
    if platform.system() not in ("Windows", "Darwin"):
        stop("this makes the game for Windows or the Mac, on that system.")
    sys.stdout.reconfigure(errors="replace")   # a terminal that lacks a letter is no reason to stop
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="*", metavar="step", help="only these steps: " + ", ".join(STEPS))
    ap.add_argument("--engine", default="", help=f"the folder of Unreal {VERSION}, where it is not found by itself")
    ap.add_argument("--work", type=Path, default=Path.home() / "VillageBuild", help="the folder to work in (default: %(default)s)")
    a = ap.parse_args()
    if unknown := [s for s in a.steps if s not in STEPS]:
        stop(f"there is no step {unknown[0]}.  The steps are {', '.join(STEPS)}.")
    a.engine, a.work = find_engine(a.engine), a.work.expanduser().resolve()
    a.project, a.game = a.work / NAME, a.work / "Game" / ("Mac" if MAC else "Windows")
    a.uproject = a.project / f"{NAME}.uproject"
    print(f"Unreal: {a.engine}\nWorking in: {a.work}")
    for step in [s for s in STEPS if not a.steps or s in a.steps]:
        began = time.time()
        print(f"\n{step}", flush=True)
        globals()[step](a)
        print(f"  {step} took {(time.time() - began) / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
