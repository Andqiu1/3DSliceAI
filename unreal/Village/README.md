# The abandoned village

A game for Unreal 5.9: walk around an abandoned village and break its walls, roofs, floors and doors with a hammer, a pickaxe or an axe. One number, the seed, decides the map, the houses, how far each has decayed, and every texture. The same seed gives the same village again.

## Set up

In a C++ project with this folder copied to `Plugins/Village` and the engine plugin `NNERuntimeORT` turned on:

```
python scripts/export_unreal_village.py --textures models/village/textures.pt --panel models/village/panel.pt --out <project>/VillageData
```

Build the project, open it, run `unreal/setup_village.py` with File > Execute Python Script, open `/Game/Village/VillageMap` and press Play. `unreal/package_slice_demo.ps1` makes a game that runs without Unreal.

| Key | What it does |
|---|---|
| WASD, mouse, Space | walk, look, jump |
| Shift, Ctrl or C | run, crouch |
| 1, 2, 3, 4 or the wheel | hammer, pickaxe, axe, hands |
| Left button | a quick blow; with the hands, pick up or put down |
| Right button | a heavy blow; with the hands, throw |
| E, Esc or Tab | menu: another seed, mouse speed, graphics |

## How a village comes about

`VillagePlan.cpp` has no Unreal in it, so `Tests/plan_test.cpp` can check hundreds of villages in a few minutes.

1. **Land.** Hills from the same hashed lattice noise the textures use.
2. **Square and roads.** Two to four main lanes run from the square to the edge of the map. Each is the cheapest path over the land. Steep stretches cost more, so lanes wind, and where winding costs too much they turn into stairs.
3. **Houses.** Each house tries places at random and takes a good one: near a lane, near other houses but not too near, on ground that is not steep. A house that is not on a lane gets a path of its own at once, and the next house sees that path.
4. **Building.** Walls, windows, floors on beams, stairs, roofs on rafters, chimneys. Rooms get what fits them: a hearth at the chimney, tables with benches, beds, shelves, barrels, hay in the barns, rows of benches in the hall. Furniture keeps clear of doors and stairs, and it is made of boards and stones like the rest, so it breaks and falls too. How decayed a house is changes slowly over the map, so ruins stand together.
5. **What touches what.** Every part knows which parts carry it. What decay left hanging has fallen before the player arrives.
6. **Around it.** Garden walls, stairs, a well, meadows with old field walls, orchards in rows, woods at the edge.

Steps 2 and 3 follow Emilien et al., [Procedural Generation of Villages on Arbitrary Terrains](https://perso.liris.cnrs.fr/egalin/Articles/2012-villages.pdf) (2012), and Galin et al., [Procedural Generation of Roads](https://perso.liris.cnrs.fr/egalin/Articles/2010-roads.pdf) (2010). The papers print few of their numbers, so ours are our own.

The test walks each map on foot, as a person 56 cm wide who can climb a step of 42 cm. It checks that every house can be entered from the start, that the inner stairs reach every upper floor, that no lane runs through a house, and that no ground comes up through a floor.

## How things break

A wall is a grid of 4 cm cells with joints between its bricks, stones, tiles or boards. A blow asks a small network where cracks run. The network learned that from a simulation on the graphics card (`texsynth/panel.py`): a thin panel of points and beams that bends, cracks and throws pieces out. `VillageBreak.cpp` then cuts along those cracks. Afterwards every part that lost its support comes down too. What breaks off is a solid body that falls, lands with a sound and a puff of dust, and stays where it lies. The hands can pick it up and throw it.

| Material | How it breaks |
|---|---|
| Brick, cut stone | along the mortar in steps, so whole bricks and clumps of bricks come out; now and then one breaks across |
| Plaster | comes off in ragged flakes around the hole and shows the bricks behind it |
| Roof tiles, slate | shatter into small pieces |
| Planks, beams | split along the grain with long splinters; an axe works best |
| Rotten wood | crumbles into blocks; brown rot cracks wood across the grain as well as along it |
| Doors, shutters | split like planks; when a third is gone, or after a few hard blows, the hinges give and the rest falls. About one door in seven was left shut |

We compared the results with descriptions and photos of real breaks: [masonry cracks that follow the joints](https://www.nps.gov/articles/common-problems-with-brick-masonry.htm) and [the blocks of brown-rotted wood](https://extension.psu.edu/brown-rot-in-wood).

The idea of cutting out only the part near the blow, and then looking for pieces that are no longer attached, is from Müller, Chentanez and Kim, [Real Time Dynamic Fracture with Volumetric Approximate Convex Decompositions](https://matthias-research.github.io/pages/publications/fractureSG2013.pdf) (2013).

## Textures

One generator makes 16 materials in tiles of 1024 x 1024 px that repeat without a seam (`texsynth/tile.py`). They are made while the game runs, on the processor, from the village's seed, on four threads that Windows keeps on the efficient cores. What covers most of the village is made first. Until they are ready the walls show the textures of another seed. Finished ones are kept in `Saved/Village`, so a seed is only computed once. `Village.SelfTest` in the console compares the game's result with PyTorch's.

### One thread per network

The runtime for the networks can give all of them one shared pool of threads. Each run then takes the whole pool, however few threads the village asks for, and about one frame in nine took longer than 50 ms while textures were being made. With one thread per network it was 10 frames of 9,580. `Play village.bat` turns the pool off for the village. Unreal's own setting for a packaged game is one thread too; for Play in the editor it is a pool of all cores, which you can change under Project Settings > Plugins > NNERuntimeORT, "Use global thread pool". The game writes a warning to its log when the pool is on.

## Tests

```
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public plan_test.cpp  ..\Source\Village\Private\VillagePlan.cpp
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public break_test.cpp ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp
```

With `-VillageTour` the game plays itself: it walks, gives one part of each kind seven blows, looks into eight rooms, saves pictures in `Saved/VillageTour`, writes the frame times to the log and quits. `-VillageSeed=2` picks the village. `-VillageNoPictures` only measures. `-VillageNext=3` asks for another village after 14 seconds, while the first one's textures are still being made, and `-VillageWait=60` starts the tour after a minute without waiting for the textures. `-VillageRounds=5` tours five villages in a row and logs the memory in use. With `-VillageLook` it only walks and looks from above, about 20 seconds a village.

With `-VillageTour -VillageFeet` the player's own body goes in at every door, up every stair and along every lane, about five minutes a village, and the log says where it was stopped and by what. A door that was left shut it breaks open with the axe. `-VillageFeetOnly=door+stai` leaves out the lanes.

## Speed

Measured on a laptop without a graphics card (Core i7-1360P with its built-in Iris Xe graphics), in the packaged game at 1280 x 720 with the fast graphics and no frame cap:

| | |
|---|---|
| From starting the game to standing in the village | 4 s |
| Planning a village, building its walls, placing it | 120 ms, 400 ms, 170 ms |
| Walking and looking around | 89 frames a second, slowest hundredth 14 ms |
| While things break and up to 140 pieces lie about | 76 frames a second, slowest hundredth 19 ms |
| One blow, worked out in the background | 0.3 ms on average in the test; 1 to 11 ms with its networks and meshes in the game |
| Textures of a new seed, on four quiet threads | 194 s and 415 s in two runs, both with the processor slowed down (see below). One plays on meanwhile, at 46 frames a second in the slower run |

In play the fast graphics stop at 60 frames a second, which saves a laptop's power for the rest. The same laptop can also be two to four times slower. In four other runs we got 47 to 54 frames a second while things broke, with 1 to 17 frames over 50 ms in runs of about 3,000 to 5,000 frames; Windows was in its "Best power efficiency" mode then, and the processor stayed near 1 GHz under a long load. For a demo, set the power mode to "Best performance" (Settings > System > Power & battery) and plug the laptop in. Kept textures can be copied from `Saved/Village` to `VillageData`, and then those seeds start with their own textures at once.

Do not measure behind a locked screen without setting the environment variable `UE-DisallowScreenSaverInhibitor` to 1. Unreal's screen saver blocker was on in ten runs of ours behind the lock screen, and they stuttered: 39 to 49 frames a second, with 39 to 168 frames over 50 ms. With it off, the same tour of village 4 ran at 54 frames a second, with 4 and 9 such frames. With the screen unlocked it does not matter: started as a player would, blocker on, the tour ran at 54 frames a second in two runs, with none of 9,492 frames over 50 ms while things broke, and that with the processor at half speed.
