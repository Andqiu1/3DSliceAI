# SliceKit

An Unreal Engine 5.9 plugin for games in which things break. It has two parts:

- **Breaking.** Walls, whole houses, anything you put together from slabs, and solid blocks of stone or wood. They break where they are struck, each material in its own way: brick along its joints, wood along its grain, tiles one by one. What loses its support falls down.
- **Textures.** Twenty-two building materials that repeat without a seam and come out different for every seed, and twelve textures that go on without end and never repeat.

Small neural networks make both while the game runs. They run on an ordinary processor; no graphics card is needed for them.

It is a student project (3DSliceAI, <https://github.com/Andqiu1/3DSliceAI>) and at version 0.1, so expect rough edges.

## Install

1. Close Unreal. Make a folder called `Plugins` in your project's folder, next to the `.uproject` file, if there is none.
2. Unpack the zip there. You should then have `YourProject/Plugins/SliceKit/SliceKit.uplugin`.
3. Open the project, tick **SliceKit** under **Edit > Plugins** and let Unreal restart. If it asks whether to build missing modules, say yes (see "Which computers" below).
4. Open the example: in the Content Browser, switch on **Settings > Show Plugin Content**, then open `SliceKit Content/Example/SliceKitExample` and press **Play**.

The first start takes several minutes, because Unreal prepares the materials for your computer. Until it is done, things show grey squares. It does that once.

`EveryMaterial`, next to it, is a lane with a wall of each of the 22 materials and their names, to choose from and to try the tools on.

In the example: W A S D to walk, mouse to look, 1 hammer, 2 pickaxe, 3 axe, 4 hands, left click to strike or pick up, right click to strike hard or throw, F for a burst, Esc to leave.

**Which computers.** The Windows zip has everything ready for the editor on Windows with Unreal 5.9. To *package* a game, or if your Unreal is another build of 5.9, you also need Visual Studio 2022 with "Desktop development with C++", as for any plugin with code. On a Mac the plugin has to be built from its source, which is in the zip; you need Xcode and a project with C++ in it (**Tools > New C++ Class** makes it one).

## Things to put in a level

Find these under **Place Actors** by their names, or spawn them.

### Breakable Structure

Something built. In the editor it shows plain boxes; the real thing is built when play starts, in the background, within a fraction of a second for most. It stays where the actor stood then: do not move it afterwards. The actor's scale does not count, sizes are in centimetres.

`Form` chooses what it is:

| Form | What you get | Settings |
|---|---|---|
| Wall | One wall, the actor in the middle of its foot | `Wall Size`, `Wall Thickness`, `Wall Material`, `Wall Openings` |
| House | A finished house with rooms, floors, stairs, doors and a roof; the actor stands before the middle of its front | `House` (cottage, house, long house, barn, hall, shed), `Decay` from 0 (well kept) to 1 (ruin) |
| Parts | Your own building | `Parts`, `Has Rooms` |

- `Variation`: another number gives another house, and other flaws in a wall.
- `Seed` (under Village): the number the textures come from. All structures with the same seed share one set. Seed 1 comes with the plugin. Any other seed is made the first time, which takes a minute or two in the background, while the walls stay plain; it is then kept in `Saved/Village`.
- `Max Pieces` (under Village): how many loose pieces may lie about. Beyond it the oldest small ones go.

The ground has to come from your level, with collision. The lower edge of a wall belongs on it.

**Your own building.** A part is a flat slab with a corner, a turn, a width, a height and a thickness:

- `Wall`, `Beam` and `Fence` stand upright: the width runs along X, the height along Z, the front looks along -Y, and the thickness goes back along +Y.
- `Floor` and `Roof` lie flat: the width runs along X, the height along Y, and the thickness goes down from the corner. Turn them to make a slope.
- `Front`, `Back` and `Inside` are its materials; `Inside` is what a break shows.
- `On Ground` is for what stands on the ground. Everything else is held up by the parts it touches, so let parts touch or overlap a little. What touches nothing falls when play starts.

Two Blueprint functions make parts for you: `Make Wall Part` (from one point to another) and `Make Floor Part`.

### Breakable Block

A solid block that can be broken, chiselled and sawn again and again. `Block Name` is `marble`, `dark_rock` or `pine`. `Start As Statue` turns it into a statue of the same stone. The inside of the stone goes on from the outside wherever you open it. `Block Height` is how tall it stands.

### Endless Ground

A flat ground around the camera that never repeats. `Texture` is one of twelve: `trail`, `soil`, `desert_sand`, `cobblestone_floor_01`, `rock_wall_10`, `castle_brick_broken_06`, `brick_wall_006`, `whitewashed_brick`, `dark_rock`, `marble`, `pine`, `osb`. `Tile Size` sets how large it looks.

### Breakable Village

The whole abandoned village of our game from one `Seed`, with land, lanes and trees. It needs a level of its own: open `SliceKit Content/Village/VillageMap` and press Play. There you can also bank what you break (F), build with it (5) and make golems of it (B), small helpers that follow you. These belong to the village and cannot be used in other levels yet. Leave `Place Kind` at Village: the textures of our office park are not in the SDK, so its walls would stay plain.

## Letting the player break things

**The easy way: the Breaker component.** Add `Breaker` to the character your player controls. It aims where the player looks. Call its functions from your input:

- `Swing (Power)`: a blow with `Tool`. It lands after `Swing Seconds`; play your animation meanwhile. The break is worked out during the swing, so that it shows in the frame of the blow.
- `Use Hands`: picks up a loose piece, opens or shuts a door, pulls a loose brick out. When something is carried, it puts it down.
- `Throw Or Push`: throws what is carried, or pushes what is looked at.
- `Look At`: what the hands could do here, for a hint on the screen.
- `On Landed`: whether the blow met something, and which actor.

**Without a character:**

- `Strike Along (Origin, Direction, Tool, Power, Reach)`: one blow, for a bullet, a robot or a falling anvil.
- `Break Around (Center, Radius, Power, Blows)`: an explosion.

Both work on structures, blocks and the village. A power of 1 is a firm blow with a hammer, 2 a heavy one.

**Tools.** On a structure the hammer breaks out pieces, the pickaxe goes deep in one spot, and the axe splits wood along its grain. On a block the hammer breaks it, the pickaxe chisels chips off, and the axe saws it through.

**Events of a structure**, for sounds, scores and effects: `On Ready`, `On Struck (At, Material, Power)`, `On Broke (New Pieces, At)`, `On Landed (At, Material, Loudness)`. The plugin itself raises dust and crumbs but makes no sound.

In C++ it is the same. Add `"SliceKit"` and `"Village"` to the dependencies in your `Build.cs`:

```cpp
#include "BreakableStructure.h"
#include "SliceKitLibrary.h"

// A wall in front of the player, and a heavy blow against it.
const FTransform Place(FRotator::ZeroRotator, FVector(0, 300, 0));
ABreakableStructure* Wall = GetWorld()->SpawnActorDeferred<ABreakableStructure>(ABreakableStructure::StaticClass(), Place);
Wall->WallMaterial = EBreakMaterial::FieldStone;
Wall->WallSize = FVector2D(500, 300);
Wall->FinishSpawning(Place);

AActor* What = nullptr;                // later, once Wall->IsReady()
USliceKitLibrary::StrikeAlong(this, FVector(0, 100, 150), FVector(0, 1, 0), What, EVillageTool::Hammer, 2.0f, 300.0f);
```

`Source/SliceKit/Private/SliceKitExample.cpp` is the whole player of the example, about sixty lines.

## Textures for your own things

- `Make Material Textures (Material, Seed)`: one of the 22 building materials as ordinary textures, 1024 x 1024, `Base Color` (with the height in its alpha) and `Normal`. They repeat without a seam. It works in the background and calls you when they are there.
- `Generate Textures (Texture, X, Y, Width, Height)` and `Generate Textures (Async)`: any region of an endless texture as `Base Color`, `Normal` and `Height Map`. Regions side by side fit together exactly, and the same numbers always give the same picture. The first of the two holds the game until it is done, about three seconds for 256 by 256 pixels on a laptop without a separate graphics card, so use it only while loading and the `Async` one while the game runs.
- **Tools > Infinite Texture Baker** in the editor saves a region as ordinary texture assets, for games that need nothing made while they run.

Keep the textures you get in a variable, or Unreal clears them away.

## Packaging a game

Nothing special is needed: the networks in `Plugins/SliceKit/Data` are packed by themselves. They add about 150 MB. If you do not need the ready textures of seed 1, delete `Data/VillageData/textures_1.bin` (62 MB); they are then made at the first start. If you do not use the village, you can also delete `golems.bin` (20 MB).

We recommend these lines in `Config/DefaultEngine.ini`. On a slow frame, Unreal then works out falling pieces in several small steps; without them, pieces more easily end up inside other things. This holds for all physics in your project:

```ini
[/Script/Engine.PhysicsSettings]
bSubstepping=True
MaxSubstepDeltaTime=0.016667
MaxSubsteps=4
```

If you use other seeds, also add this to the same file. The textures are made on several threads at once, and each network then keeps to its own:

```ini
[/Script/NNERuntimeORT.NNERuntimeORTSettings]
EditorThreadingOptions=(bUseGlobalThreadPool=False,IntraOpNumThreads=1,InterOpNumThreads=1,ExecutionMode=SEQUENTIAL)
GameThreadingOptions=(bUseGlobalThreadPool=False,IntraOpNumThreads=1,InterOpNumThreads=1,ExecutionMode=SEQUENTIAL)
```

## Is it working?

Start the example with `-SliceKitCheck`, in a packaged game or like this:

```powershell
& "<Unreal>\Engine\Binaries\Win64\UnrealEditor.exe" "<your project>.uproject" /SliceKit/Example/SliceKitExample -game -windowed -SliceKitCheck -log
```

It strikes everything in the level, sees whether everything has its material, looks over the textures of every material (do they repeat without a seam, are they flat, does the shading follow the height), makes each endless texture, writes one line for each into the log ("Check: good" or "Check: BAD") and closes, while textures are still being made, which must not crash either: the last line of the log is then "Log file closed". Give it `/SliceKit/Example/EveryMaterial` in place of `SliceKitExample` to test all 22 materials. With `-SliceKitPictures` it also saves a picture of everything it struck in `Saved/Screenshots`.

## What it cannot do yet

- **One player.** Nothing is sent over a network, and the first player is the one that loose pieces make way for.
- **Structures do not move** once they are built. Only their pieces do.
- **Structures do not hold each other up.** Put what belongs together into one structure.
- **Saving.** What is broken is whole again when the level is loaded anew.
- **Closing the game** waits until the textures that are just being made are done: a few seconds with an endless ground, longer after asking for a large region with `Generate Textures (Async)`.
- **Slabs only.** Structures are made of flat slabs, in cells of 4 cm. Round towers are not possible.

## Building the plugin from the repository

`python unreal/make_sdk.py` in the 3DSliceAI repository makes this whole folder and the zip: it gathers the code, writes the networks, makes the materials and the example, and has Unreal build the plugin. The start of the script says what it needs.

## Credits

- The hands in the village game are made from the 3D scan "Hand" by Artec 3D (<https://www.artec3d.com/3d-models/hand>), CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>). We thinned it, bent it into poses and coloured it. If you ship `Data/VillageData/hands.bin`, keep this credit; if you do not use the village game, you can delete the file.
- The photographs the textures come from, and the statue, are from Poly Haven (<https://polyhaven.com>), CC0.
