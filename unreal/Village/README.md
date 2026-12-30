# The abandoned village

A game for Unreal 5.9: walk around an abandoned village and break its walls, roofs, floors and doors with a hammer, a pickaxe or an axe. One number, the seed, decides the map, the houses, how far each has decayed, and every texture. The same seed gives the same village again.

## Make the game, on Windows or on a Mac

One script makes the whole game from this repository. It makes the Unreal project too, so there is nothing to set up in Unreal first:

```
python unreal/make_village_game.py
```

Unreal can only make a Windows game on Windows and a Mac game on a Mac, so run it on the kind of computer the game is for. What has to be there first:

| | Windows | Mac |
|---|---|---|
| Unreal | Unreal Engine 5.9 from the Epic Games Launcher | the same |
| Compiler | Visual Studio 2022 with "Desktop development with C++" | Xcode, opened once. From Xcode 26 on also `xcodebuild -downloadComponent MetalToolchain` |
| Python | 3.10 or newer, with `pip install torch numpy pillow onnx` | the same, `python3` and `pip3` |
| The game is in | `VillageBuild\Game\Windows` in your home folder; start `Play village.bat` | `VillageBuild/Game/Mac` in your home folder; start `AbandonedVillage.app` |
| Close it with | Alt+F4 | Cmd+Q |

The first run takes long, since Unreal prepares every shader. Later ones only do what changed. `--work` names another folder, `--engine` the folder of Unreal if the script does not find it, and with the names of steps it does only those: `python unreal/make_village_game.py setup package finish`. If a step fails, the script stops and says which one and where its log is.

The game goes to somebody else as the whole folder, zipped. A Mac that did not make the game refuses to open it at first, since it is not signed by a developer Apple knows. Try to open it once, then allow it under System Settings > Privacy & Security > Open Anyway.

[docs/make-the-mac-game.md](../../docs/make-the-mac-game.md) goes through all of this step by step for the Mac.

On the Mac both networks run on the processor, because Unreal's way to run them on the graphics card (DirectML) exists on Windows only.

**State on 2026-12-22:** all steps have been run on Windows, and on a Mac with macOS 27, Xcode 27.3 and Apple silicon. On the Windows laptop without a graphics card they took about half an hour, 21 minutes of it for `setup`, which compiles the materials the first time. The Windows game was started from its zip and walked through. The bank, the golems, building, the wrecking day and the office park came after that and have been compiled on Windows only.

## Set up in a project of your own

In a C++ project with this folder copied to `Plugins/Village` and the engine plugin `NNERuntimeORT` turned on:

```
python scripts/unreal/export_unreal_village.py --textures models/village/textures.pt --town models/village/town.pt --panel models/village/panel.pt --out <project>/VillageData
python scripts/unreal/export_village_photos.py --out <project>/VillageData
```

`--town` writes the second network, for the office park; without it the game makes villages only.

Build the project, open it, run `unreal/setup_village.py` with File > Execute Python Script (with `materials` or `tool` behind its name it makes only those and leaves the level alone), then `unreal/setup_golems.py` the same way (the golems' paint and eyes; without it they are drawn with the material of the tools), open `/Game/Village/VillageMap` and press Play. `unreal/package_slice_demo.ps1` makes a Windows game of it, together with the block to break. The settings `make_village_game.py` gives its own project are in `FILES` there: physics in sub-steps, one thread per network, and `/Game/Village` always cooked, which the golems' two materials need because they are loaded by name.

## Keys

| Key | What it does |
|---|---|
| WASD, mouse, Space | walk, look, jump |
| Shift, Ctrl or C | run, crouch |
| 1, 2, 3, 4 or the wheel | hammer, pickaxe, axe, hands |
| Left button | a quick blow; with the hands: pick up or put down, open or shut a door or shutter, pull a loose brick out, take a board off |
| Right button | a heavy blow; with the hands: push, or throw what you hold |
| F | takes a loose piece, looked at or carried, into the bank, for four fifths of its weight; held: one after another. What the bank has no use for (glass, carpet, sheet metal) is cleared away |
| B | the bank: 100 kg of one stuff make a golem, 500 kg a worker that brings in more by itself |
| 5 | build: left button builds, right button takes back, the wheel turns, R changes the part, T the stuff (with Shift the other way) |
| G | the golems come along, or stay where you stand |
| Q, X, H, 7 to 9 | only on a wrecking day: throw powder, call a boulder, hand an order over, choose a gift |
| E, Esc or Tab | menu: free play or wrecking day, another place (a village or an office park, by number or at random), mouse speed, graphics, what the networks run on |

## Two ways to play

The game asks at the start, and the menu can change it. Whenever a new place is made, it also asks of which kind: a village or an office park. The **free village** has no aim and no clock. A **wrecking day** lasts ten minutes: destruction starts with light tools and grows to powder and boulders, and several jobs are open at once, so one has to choose. It begins with a whole village and an empty bank, and leaves the bank and the golems of the free village alone. [docs/wrecking-day.md](../../docs/wrecking-day.md) has its rules.

## The bank and the golems

What is broken can be salvaged for four fifths of its weight, and 100 kg of one stuff make a golem of it, about 0.8 m tall. For 500 kg it is a worker with a hammer, a pickaxe or an axe, which looks for more of its stuff. There can be 20 golems, 5 of them workers. Each has a small network of its own that moves its body; that they talk, spar, dance or embrace comes from that and is nowhere written down. They can be picked up with the hands, and F turns one back into all that it cost. A tool cracks a golem; after about three blows, more for a worker, it falls to pieces that weigh what it cost, and the others who saw it are afraid. [docs/golems.md](../../docs/golems.md) says how it plays, how it is made and how to train it.

## Building

With 5 the bank becomes walls, doorways, windows, pillars, floors, steps and blocks of any stuff in it, at their real weight. A part stands where something carries it and nothing is in its way, and lines up with what is built beside it. It is made of the same cells as the village (`AVillageActor::Build`), so a blow knocks a hole in it, and what loses its foot falls (`Structure::chip`). A part that was taken back in time gives its whole weight; what was broken off is salvaged like all rubble. Up to 200 parts are kept for each village in `Saved/Village/built_<seed>.json`, with the holes in them.

## How a village comes about

`VillagePlan.cpp` has no Unreal in it, so `Tests/plan_test.cpp` can check hundreds of villages in a few minutes.

1. **Land.** Hills from the same hashed lattice noise the textures use.
2. **Square and roads.** Two to four main lanes run from the square to the edge of the map. Each is the cheapest path over the land. Steep stretches cost more, so lanes wind, and where winding costs too much they turn into stairs.
3. **Houses.** Each house tries places at random and takes a good one: near a lane, near other houses but not too near, on ground that is not steep. A house that is not on a lane gets a path of its own at once, and the next house sees that path.
4. **Building.** Walls, windows, floors on beams, stairs, roofs on rafters, chimneys. Rooms get what fits them: a hearth at the chimney, tables with benches, beds, shelves, barrels, hay in the barns, rows of benches in the hall. Furniture keeps clear of doors and stairs, and it is made of boards and stones like the rest, so it breaks and falls too. How decayed a house is changes slowly over the map, so ruins stand together.
5. **What touches what.** Every part knows which parts carry it. What decay left hanging has fallen before the player arrives.
6. **Around it.** Garden walls, stairs, a well, meadows with old field walls, orchards in rows, woods at the edge. Nobody has lived here for years: grass has taken most of the yards and paths back, nettles stand along the walls, and dirt and moss fill the joints of the cobbles.

Steps 2 and 3 follow Emilien et al., [Procedural Generation of Villages on Arbitrary Terrains](https://perso.liris.cnrs.fr/egalin/Articles/2012-villages.pdf) (2012), and Galin et al., [Procedural Generation of Roads](https://perso.liris.cnrs.fr/egalin/Articles/2010-roads.pdf) (2010). The papers print few of their numbers, so ours are our own.

The test walks each map on foot, as a person 56 cm wide who can climb a step of 42 cm. It checks that every house can be entered from the start, that the inner stairs reach every upper floor, that no lane runs through a house, and that no ground comes up through a floor.

## Another kind of place: the office park

A new world is a kind of place and a number. Beside the village there is an abandoned office park (`Place::Offices`, `Plan::makeOffices`), and the game asks which it shall be whenever a new world is made. `Tests/office_test.cpp` checks parks as `plan_test.cpp` checks villages, and `Tests/office_map.py` draws them.

1. **Land and streets.** Ground that was levelled once, a paved plaza, two streets that cross at it and run out of the map, one street around it, and a car park off that one.
2. **Blocks.** Seven to ten are drawn, of one to five storeys (one that finds no room is left out), each with its front to a street and a paved way to its door. The tall ones stand near the plaza.
3. **The frame.** A block is a frame of concrete, 4.8 m from column to column. Columns stand on columns from the ground to the roof. Under every floor beams lie from column to column, and a slab lies across each bay on the two beams at its ends. Outer walls and partitions fill the frame, one panel to a bay and storey; they hang between their columns, stand on the slab at their foot and carry nothing.
4. **Inside.** Stairs of concrete treads on steel, a lobby, rooms behind partitions with doors and glazed panels, open floors with rows of desks, cupboards, cabinets, here and there a long table. On the roof a hut over the stairs and a parapet.
5. **Out of doors.** A dry basin on the plaza with beds, trees, benches and bollards around it, lamps along the streets, a shelter where the bus stopped, a roof of corrugated iron over the car park, low brick walls before the doors. These are the small things to begin with.

Because the frame carries everything, it comes down the way one expects (`carries` in `Plan::findContacts`). Without a panel of the outer wall only its glass goes. Without a column the columns above it go, the beams that ended on it, the floors on those beams, and the panels of wall that stood on those floors beside it, storey by storey up to the roof; the rest of the block stands. A panel stays while it has the floor under it or a column at each side: one column alone does not carry it (`stands` in `Structure::settle`). What a blow leaves of a panel stands on that floor too, and of what hangs on one column only a short reach stays, as with any masonry. Without its columns on the ground nothing stays up. Such a fall is many parts at once, so in a block the falling parts are divided into few large pieces, and of a great fall the smallest are only seen as dust (`MostFall`).

Glass does not chip: a tap leaves a pane whole, and a firm blow takes all of it, in shards. Concrete was cast in one piece, so it has no joints to break along and crumbles where it sticks out.

What carries a block was cast thick, with steel in it (`Slab::cast`: a column, a wall of concrete from 24 cm, a beam of the frame). A blow takes a bowl out of the near half of such a part and no more, the bowl growing with the blow, and a crack does not part it. So a column takes a pickaxe some twenty hard blows and a hammer far more, a beam about ten, and a light blow hardly marks either; powder cuts either at once. The panels between the columns, the slabs, the partitions, a kerb and the rim of the basin are thin or carry nothing, and break like any wall.

The park has 18 materials of its own after the village's 22: concrete in three states, asphalt, paving, plaster, carpet, linoleum, terrazzo, floor tiles, laminate, two veneers, leather, three kinds of sheet metal, and glass. A second texture network makes 17 of them (`models/village/town.pt`, trained by `scripts/train/train_village.py --names town`); the game draws the glass itself. A village never makes them, and its texture arrays have 22 slices as before; a park's have 40. Where `town.onnx` is not in `VillageData`, the game does not ask for the kind of place and makes villages.

## How things break

A wall is a grid of 4 cm cells with joints between its bricks, stones, tiles or boards. A blow asks a small network where cracks run. The network learned that from a simulation on the graphics card (`texsynth/panel.py`): a thin panel of points and beams that bends, cracks and throws pieces out. `VillageBreak.cpp` then cuts along those cracks. Afterwards every part that lost its support comes down too. Masonry reaches only a short way over nothing: 36 cm without mortar and 56 to 68 cm with it when one side holds it, and at most 0.9 m and 2.5 to 2.8 m between two sides that both stand, as an arch would (`overhang` in `VillageBreak.cpp`). What breaks off is a solid body that falls, lands with a sound and a puff of dust, and stays where it lies. A piece passes through the wall it was knocked out of until it has left it, but through nothing else (`IsClearOfWall` in `VillageActor.cpp`). A slow one that is still in the wall's thickness when that moment is over would come to rest inside the wall: it is set before the wall's nearer free face and falls from there (`PushOut`). And a piece that trembles where it lies, on a slope or against a wall, without leaving its place for three seconds is laid to rest like one that is slow, except near golems.

A lintel, a sill or a shelf stays up only while solid cells touch it on both sides of its middle (`gripped` in `VillageBreak.cpp`), so a stub that sticks out of a wall by more than half falls.

Everything breaks, except the earth itself. Fences stand on posts, so a rail comes down when a post it is nailed to is gone. Ground floors lie on the earth, and what is struck out of them jumps up.

| Material | How it breaks |
|---|---|
| Brick, cut stone | along the mortar in steps, so whole bricks and clumps of bricks come out. About two in five of the bricks at the edge of a hole snap through instead, more under a heavy blow or the pickaxe, and fewer of the stones. The half by the hole falls, the other stays in the wall |
| Plaster | comes off in ragged flakes around the hole and shows the bricks behind it |
| Roof tiles, slate | come off as whole tiles and show the boards they are nailed to; those split like planks |
| Planks, beams | split along the grain with long splinters; an axe works best |
| Rotten wood | crumbles into blocks; brown rot cracks wood across the grain as well as along it |
| Trees | see below |
| Doors, shutters | split like planks; when a third is gone, or after a few hard blows, the hinges give and the rest falls, and also when the wall at both hinges is gone. About one door in seven was left shut |

What a break lays open is not the weathered outside again. A brick is baked clay with grit and small stones in it, with a paler skin of mortar where a neighbour sat. Cut stone shows grey, sandy or dark rock. Both come from the rock texture, coloured in the material.

**Trees** (`VillageTree.cpp`) have a trunk of tapering rings with limbs on it. Each blow with the axe cuts a notch as deep as its force allows, and an axe fells an ordinary tree in three to five heavy blows. The part above the cut then turns about it, away from whoever struck and to the side the tree leans to. Its boxes follow the trunk and the limbs, so it lands on its branches. Lying trunks can be cut up, limbs cut off, and bushes cut down. Whatever weighs more than 55 kg and lands hard strikes what it lands on, so a tree goes through a fence or a roof.

**The hands** pull a brick or stone out where the joints around it are open enough, near an edge of a hole or in a dry wall. How much holds it is the same sum that decides which bricks stay up after a blow (`Structure::pull`). They lift up to 120 kg, and what is heavy slows you down. They are a 3D scan of a real hand, ["Hand"](https://www.artec3d.com/3d-models/hand) by Artec 3D ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), which we thinned, bent into poses and coloured (`scripts/art/make_village_hands.py`, `assets/village/README.md`). They are seen only while the hands are chosen, not on the tools.

**Rubble from long ago** is as real as what you break yourself. What fell while the village decayed is drawn house by house, since most of it is never touched, but each piece has its weight and its shape. The first time you take, push, kick or strike one it becomes a loose piece like any other (`WakeRest` in `VillageActor.cpp`).

**The player** has a body. Falling pieces bounce off it, which is felt and heard, and small rubble is pushed aside by the feet. If a wall or a door comes to stand where the player is, the game moves them out by the shortest way, or back to the last place with room (`KeepFree` in `VillageGame.cpp`). A loose piece under the player's feet is brought to rest (`TickFooting` in `VillageActor.cpp`), so that it does not carry, turn or throw them.

**The mouse** is held in the middle of the window while one plays (`VillageMouse.cpp`). The game reads how far the mouse moves, not where its cursor is, so the hidden cursor can stay in a square of two pixels and never reaches the taskbar or another window. Unreal alone opens that hold to the whole window at every click, and Windows can drop it too, so the game looks in every frame and takes it again. The menu, Alt+Tab and the title bar give the mouse back. This is for Windows; on a Mac the system itself holds a hidden cursor still.

**The screens** are all in `VillageScreens.cpp`: the menu, the sheets that ask something (how to play, what kind of place, the end of a day), the bank, the loading screen, and what is drawn over the world while one plays; `FVillageRush::Draw` adds the day's clock, jobs and gifts. The colours, type sizes and distances that screens share are in `VillageLook.h`, so that two screens cannot drift apart; a value that one widget alone has (the colour of a stuff in the bank, the width of one of its columns, the size of a job's card) stands where that widget is made. The sheets are Slate widgets, which Unreal scales with the height of the window, and the playing screen is drawn on the canvas with one scale, 1 on a screen of 1080 lines: a screen is the same share of a small window as of a large one. On the playing screen a key is written in gold before what it does. Under the crosshair stands what is ahead and what the keys do with it; what the keys do in the state one is in (building, carrying something) stands in a line over the tools, not across the thing itself.

**The swing gives time to compute.** While a tool rests on a wall, the break it would make is already being worked out on a copy of that wall. A swing takes 0.66 s, a heavy one 1.1 s, with a shine running along the tool and a glint at its end, and the finished break is put in place when the tool lands. If the wall changed meanwhile, or the player turned, it is worked out anew.

We compared the results with descriptions and photos of real breaks: [masonry cracks that follow the joints](https://www.nps.gov/articles/common-problems-with-brick-masonry.htm) and [the blocks of brown-rotted wood](https://extension.psu.edu/brown-rot-in-wood).

The idea of cutting out only the part near the blow, and then looking for pieces that are no longer attached, is from Müller, Chentanez and Kim, [Real Time Dynamic Fracture with Volumetric Approximate Convex Decompositions](https://matthias-research.github.io/pages/publications/fractureSG2013.pdf) (2013).

## Textures

A village has 22 materials in tiles of 1024 x 1024 px that repeat without a seam (an office park has 18 more, see above). One generator makes 12 of them (`texsynth/tile.py`): plaster, clay tiles, cobbles, wood, rock and the ground. All brick and stone walls and the slates, ten in all, are laid from photographs. All are made on the processor from the village's seed, behind a loading screen that says how long it will still take. Nobody plays meanwhile, so the village is not drawn and up to eight threads get the whole processor. The menu works there too, so one can go to another village without waiting. Should a texture fail, the log says so and the village opens all the same. Finished ones are kept in `Saved/Village`, so a seed is only computed once and opens at once the next time. `Village.SelfTest` in the console compares the game's result with PyTorch's.

### Stones from photographs

Walls of brick and stone and slate roofs come from five scans by [Poly Haven](https://polyhaven.com) (CC0): `mossy_stone_wall`, `mossy_sandstone`, `mossy_brick`, `random_bricks_thick` and `grey_roof_tiles_02`. They lie in `Photos/` with a list of where each single stone, brick and slate is. No network learned from them. For every place between the joints of a wall, the seed picks a stone of about the right size out of the photograph, or the left end of one and the right end of another of the same colour (`Lay` in `VillageTextures.cpp`). Colour and height come along together. So a wall has real stones, they are other ones in every village, and the joints are still where the wall breaks.

The stones of a wall differ in length and its rows in height, as real ones do: a joint moves by up to a quarter of a stone, by its number in the texture. The breaking code, the laying of the stones and the material work it out alike (`jointShift` in `VillageBreak.h`). At a corner the stones of the front go on round it, and rows are level through the whole village, so the joints of two walls meet.

A bare wall and a mossy one are the same stones. For the bare one, `scripts/unreal/export_village_photos.py` takes the moss out of the photograph: the joints get the colour of lime mortar and a stone gets the colour of the rest of it. Red brick is the exception. The bare one uses the red bricks of `random_bricks_thick`, and the mossy one `mossy_brick`.

### Height and normals

The generator makes a colour and a height for every point. Both are used:

- **Normals** come from the height, so light falls on the side of a stone that faces the sun.
- **Depth.** The material follows the line of sight into the height map until it meets the surface (parallax occlusion mapping). Seen aslant, stones cover the joints behind them. From the place it finds, a second line runs towards the sun, and a stone in its way throws a shadow there. How deep each material goes is `RELIEF` in `scripts/unreal/export_unreal_village.py`, the same number its normals are made with.
- **Hollows** get less light from the sky than what stands out around them.

Within 11 m the stones also stand out as real shapes: every whole stone, brick and tile gets a raised face with rounded edges, one to three centimetres in front of its joint (`Slab::raise`). So the edge of a wall is no straight line, and corners show single bricks. `Village.Stones 0` in the console turns this off. Unreal's own way to do this, Nanite tessellation, needs a graphics card the laptop we test on does not have.

The depth inside a face is worked out for each pixel. It fades out between 10 and 17 m, where nobody sees it. The fast graphics take 12 steps along the line of sight and the full ones 28. `-VillageDepth=0` turns depth and shadows off, to compare.

### Colours and light

We put pictures of the game beside photographs of abandoned villages and heaps of broken brick (Wikimedia Commons). Real ones are cooler, greener and dirtier than our first version, so the sun is now nearly white, the sky is blue, plaster is flat with streaks where rain ran down, and red brick is red and not pink.

A texture covers about two metres and repeats, which alone gives every wall the same stones in the same strong colours. The material (`SKIN` in `unreal/setup_village.py`) therefore changes it as weather would:

- Colours are paler than in the photographs the model learned from, with stains of rust and ochre.
- Every stone, brick, tile and board has its own brightness and warmth and leans a little its own way. The material knows where each one lies, since the joints are where the village breaks its walls.
- Closer than 15 m, stone and brick get fine grain and small cracks, from the rock texture drawn small. Each stone takes them from another place in it.

The sun is much stronger than the sky, so walls have a bright and a dark side. Walls in the shade get some warm light from below, as if from sunlit ground (`BOUNCE`). It is a sum in the material, not a light, so it costs almost nothing. The eye adapts a little in dark rooms.

### Moss

Red brick, old brick, grey stone and cut stone each have a mossy double with its joints in the same places, so the material can go from one to the other in the middle of a wall. How damp a wall is depends on the village, the house, its decay and which way it faces: more on the side away from the sun, and at the foot.

### Plants

Grass and leaves stand on cards of two triangles. Each card shows one of eight tufts or eight twigs from one picture, `Art/plants.png`, which `scripts/art/make_village_plants.py` draws by sums, not from photographs. The picture says how light a place is, how withered, and where there is nothing; the colour comes from the plant itself. That looks fuller than single blades and needs fewer triangles.

### On the graphics card

Both networks, the one for textures and the one for breaks, can run on the graphics card. Choose it in the menu, or start the game with `-VillageNetworks=Card` or `-VillageNetworks=Processor`. Unreal runs them there with DirectML, so this works on Windows only. Without a choice the game takes the card when it has more than 3 GB of memory of its own, and the processor otherwise. If the card cannot run them, the game says so in its log and stays on the processor. `Village.SelfTest` checks either.

| Same weights, same input | Processor | Graphics card |
|---|---|---|
| Nvidia H100 server (PyTorch, `scripts/measure/time_village_networks.py`): a quarter of a texture | 467 to 526 ms on 8 threads | 12 to 14 ms |
| The same server: one break | 82 to 147 ms | 1.2 ms |
| Largest difference between the two | | 1 of 255 in the textures, 0 of 8,192 crack points |

On the laptop below, the self-test passes on its built-in graphics chip too, but the chip is slower than the processor there, so the processor stays the choice. The whole game has not run on the H100: that is a Linux server without the graphics drivers the game needs, so only the networks were tested on it.

### One thread per network

The runtime for the networks can give all of them one shared pool of threads. The village makes its textures on eight threads at once, and with a pool each of them would want all of it. A project made by `make_village_game.py` turns the pool off in its `Config/DefaultEngine.ini`, for the editor and for the game. In a project of your own, the `Play village.bat` that `unreal/package_slice_demo.ps1` writes turns it off for the village; Unreal's own setting for a packaged game is one thread too, and for Play in the editor it is a pool of all cores, which you can change under Project Settings > Plugins > NNERuntimeORT, "Use global thread pool". The game writes a warning to its log when the pool is on.

## Tests

```
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public plan_test.cpp  ..\Source\Village\Private\VillagePlan.cpp
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public break_test.cpp ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public tree_test.cpp  ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp ..\Source\Village\Private\VillageTree.cpp ..\Source\Village\Private\VillageScenery.cpp
```

`material_test.cpp`, compiled the same way, takes every material as the walls, roofs and floors it is used for and strikes them with every tool: does it stand, does it break along its joints or its grain, does the right tool do the most, does a break show the right inside. `python -m pytest tests/test_materials.py` compiles it, lets the trained network work out the blows and tests the textures too, with one line for every material (`-k FieldStone` for one).

`structure_test.cpp`, compiled like `break_test.cpp`, checks what the SDK builds with this code: single walls, houses on their own and things put together from parts.

`built_test.cpp`, compiled like `break_test.cpp` with `VillageGolemBody.cpp` and `VillageGolemMind.cpp` added (it asks them what each stuff looks like), strikes built parts of every stuff until nothing stands: nothing may be lost, and what still stands must have a foot. Then it sets powder off at every house of three villages (`Structure::blast`).

`golem_test.cpp` checks the golems' bodies, and compares their rules with those they were trained by; `python -m pytest tests/test_golems.py` compiles and runs it. `golem_view.cpp` draws every kind into a picture without Unreal.

`glitch_test.cpp`, compiled like `break_test.cpp`, counts what looks wrong: faces of two parts in one plane, which flicker, open shutters inside their wall, and broken pieces that stay in the air. `glitch_test 1 8` tests villages 1 to 8 and ends with `good` or `BAD`; `glitch_test 3 3 list` names every case in village 3.

`office_test.cpp`, compiled like `break_test.cpp`, tests office parks: every block at a street with its door, nothing whole falling by itself, the things out of doors on their posts, and what carries what (an outer wall panel, a column, a beam, all columns on the ground taken away in turn), that a column and a beam take many hard blows and give in the end, then walks every floor and roof. `office_test 8 1` tests parks 1 to 8. `office_test dump 2 park.txt` writes a park for `office_map.py`, which draws it from above or storey by storey.

`plan_test 100 201` tests villages 201 to 300, and `break_test seed 3` and `tree_test seed 3` test village 3, so several can run side by side. `break_test` also takes the posts of every fence away and strikes every ground floor; `tree_test` fells every tree.

`plan_test map 7 out.txt` writes the plan of village 7 as text and `python plan_map.py out.txt out.png` draws it; `plan_test walk 7 3` prints what can be reached on foot around building 3 of it, as letters. `break_test show out.txt` writes nine walls, roofs and floors of the older materials after two blows of each tool, with the pieces that came off, and `python break_view.py out.txt out.png .` draws them in plain colours. A folder with `tex_<k>.png` and `hgt_<k>.png` of material k in place of the `.` gives them their textures; no script here writes those. The blows are those of the rule that stands in for the network, and `show` leaves a file `asked.bin` with the network's questions in the current folder, which nothing here reads.

With `-VillageTour` the game plays itself (`VillageTour.cpp`): it walks, gives one part of each kind seven blows, looks into eight rooms, saves pictures in `Saved/VillageTour`, writes the frame times to the log and quits. `-VillageSeed=2` picks the village, and `-VillagePlace=offices` makes it an office park, with its own parts to strike. `-VillageNoPictures` only measures. `-VillageNext=3` opens the menu while the first village loads, then asks for another village after 8 seconds, while the first one's textures are still being made; `-VillageNext=offices_3` asks for an office park, the other kind of place. Where the first place's textures were kept and it stands at once, the tour blasts something and asks from the place that stands, as somebody does from the menu. The loading screen is saved as `loading.png`. `-VillageRounds=5` tours five villages in a row and logs the memory in use. `-VillageDeeds` tries out what one can do; two of its deeds, `-VillageDeed=clip+footing -VillageOnlyDeeds`, count loose pieces that reach into something and measure how steadily one stands on them. With `-VillageLook` it only walks and looks from above, about 20 seconds a village.

With `-VillageTour -VillageFaces` it stands before one wall, roof and floor of each kind without striking and takes pictures head-on and aslant, in about a minute.

With `-VillageTour -VillageDeeds` (`VillageDeeds.cpp`) it fells trees, cuts bushes, breaks fences and ground floors, takes up pieces that fell by themselves, opens doors, pulls bricks out, throws them, is put into the middle of twelve walls and has pieces of wall fall on its head, and the log says what went badly. `-VillageOnlyDeeds` stops after that. `-VillageDeed=tree+clip` does only these (`day`, `play`, `boom` and `pace` test the wrecking day: see [docs/wrecking-day.md](../../docs/wrecking-day.md)), `-VillageHeaps=24` walks over so many heaps of rubble, and `-VillageFilm -VillageFilmAll` keeps every other frame as a picture, for a film.

Smaller switches for these runs: `-VillageStill` lets the tour stand still where it starts for 82 seconds, in place of the walk, the blows and the deeds, then writes the frame times and quits, to tell the engine's own pauses from the game's; `-VillageProfile` asks the engine for one `ProfileGPU` four seconds in; `-VillageShine` takes three swings in slow motion, picture by picture, and ends; `-VillageNoAhead` turns off the work that is done ahead of a blow while one aims, to compare; `-VillageTextureThreads=4` sets how many threads make the textures at most (8 otherwise). In the deed `golems`, `-VillageNoWorkers` leaves the workers out and `-VillageGolemsFor=75` says for how many seconds they are watched; `-VillageWorkFor=45` does so for each worker of the deed `work`. The deed `film` runs only when it is named (`-VillageDeed=film`): `-VillageFilmFrom=1` begins it with the workers and `2` with the company, and the same two switches set its lengths (60 and 24 seconds otherwise).

With `-VillageTour -VillageFeet` the player's own body goes in at every door, up every stair and along every lane, about five minutes a village, and the log says where it was stopped and by what. A door that was left shut it breaks open with the axe. `-VillageFeetOnly=door+stai` leaves out the lanes.

## Speed

Measured on a laptop without a graphics card (Core i7-1360P with its built-in Iris Xe graphics), in the packaged game at 1280 x 720 with the fast graphics and no frame cap:

| | |
|---|---|
| From starting the game to walking in its village, textures kept | 6 to 7 s |
| Planning a village, building its walls, placing it | 500 ms, 350 ms, 380 ms |
| Walking and looking around, processor held back | 48 frames a second, slowest hundredth 29 to 35 ms |
| While things break and up to 140 pieces lie about, processor held back | 49 frames a second in two villages, slowest hundredth 27 and 29 ms, 1 frame of 8,393 over 50 ms |
| The same tour of village 3 in the editor's game window, with the processor faster | 78 frames a second, slowest hundredth 20 ms, no frame over 50 ms |
| Depth and its shadows | too little to tell: 46 and 48 frames a second with them, 47 without, one run after the other |
| One blow, worked out in the background | 0.3 ms on average in the test; mostly 1 to 20 ms with its networks and meshes in the game |
| Textures of a new seed, on eight threads behind the loading screen | 26 to 61 s, and 2 minutes while the processor was held back the most |

These times depend more on the laptop than on the game. Something below Windows (its firmware, a cooling mode or the charger, we do not know which) at times holds the processor to half or a quarter of its speed. In the editor's game window at 1600 x 900 the same view of village 2 took about 98 ms a frame at a quarter of the speed, and 18 ms an hour later without that. So compare settings only within one run: `-VillageTry="r.BloomQuality 0|r.ScreenPercentage 62"` with `-VillageTour` switches each one on and off by turns and writes both times to the log. When frames stay slow, the fast graphics draw fewer pixels (100, 85, 72 or 62 percent across). In play the fast graphics stop at 60 frames a second, which saves a laptop's power for the rest. For a demo, set the power mode to "Best performance" (Settings > System > Power & battery) and plug the laptop in. Kept textures can be copied from `Saved/Village` to `VillageData`, and then those seeds start with their own textures at once.

Do not measure behind a locked screen without setting the environment variable `UE-DisallowScreenSaverInhibitor` to 1. Unreal's screen saver blocker was on in ten runs of ours behind the lock screen, and they stuttered: 39 to 49 frames a second, with 39 to 168 frames over 50 ms. With it off, the same tour of village 4 ran at 54 frames a second, with 4 and 9 such frames. With the screen unlocked it does not matter: started as a player would, blocker on, the tour ran at 54 frames a second in two runs, with none of 9,492 frames over 50 ms while things broke, and that with the processor at half speed.
