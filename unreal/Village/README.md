# The abandoned village

A game for Unreal 5.9: walk around an abandoned village and break its walls, roofs, floors and doors with a hammer, a pickaxe or an axe. One number, the seed, decides the map, the houses, how far each has decayed, and every texture. The same seed gives the same village again.

## Set up

In a C++ project with this folder copied to `Plugins/Village` and the engine plugin `NNERuntimeORT` turned on:

```
python scripts/export_unreal_village.py --textures runs/village_s/model.pt --panel runs/panel/model.pt --out <project>/VillageData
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

`VillagePlan.cpp` has no Unreal in it, so `Tests/plan_test.cpp` can check hundreds of villages in a minute.

1. **Land.** Hills from the same hashed lattice noise the textures use.
2. **Square and roads.** Two to four main lanes run from the square to the edge of the map. Each is the cheapest path over the land. Steep stretches cost more, so lanes wind, and where winding costs too much they turn into stairs.
3. **Houses.** Each house tries places at random and takes a good one: near a lane, near other houses but not too near, on ground that is not steep. A house that is not on a lane gets a path of its own at once, and the next house sees that path.
4. **Building.** Walls, windows, floors on beams, stairs, roofs on rafters, chimneys, crates. How decayed a house is changes slowly over the map, so ruins stand together.
5. **What touches what.** Every part knows which parts carry it. What decay left hanging has fallen before the player arrives.
6. **Around it.** Garden walls, stairs, a well, meadows with old field walls, orchards in rows, woods at the edge.

Steps 2 and 3 follow Emilien et al., [Procedural Generation of Villages on Arbitrary Terrains](https://perso.liris.cnrs.fr/egalin/Articles/2012-villages.pdf) (2012), and Galin et al., [Procedural Generation of Roads](https://perso.liris.cnrs.fr/egalin/Articles/2010-roads.pdf) (2010). The papers print few of their numbers, so ours are our own.

The test walks each map on foot, as a person 56 cm wide who can climb a step of 42 cm. It checks that every house can be entered from the start, that the inner stairs reach every upper floor, that no lane runs through a house, and that no ground comes up through a floor.

## How things break

A wall is a grid of 4 cm cells with joints between its bricks, stones, tiles or boards. A blow asks a small network where cracks run. The network learned that from a simulation on the graphics card (`texsynth/panel.py`): a thin panel of points and beams that bends, cracks and throws pieces out. `VillageBreak.cpp` then cuts along those cracks. Afterwards every part that lost its support comes down too.

| Material | How it breaks |
|---|---|
| Brick, cut stone | along the mortar in steps, so whole bricks and clumps of bricks come out; now and then one breaks across |
| Plaster | comes off in flakes and shows the bricks behind it |
| Roof tiles, slate | shatter into small pieces |
| Planks, beams | split along the grain with long splinters; an axe works best |
| Rotten wood | crumbles into blocks; brown rot cracks wood across the grain as well as along it |

We compared the results with descriptions and photos of real breaks: [masonry cracks that follow the joints](https://www.nps.gov/articles/common-problems-with-brick-masonry.htm) and [the blocks of brown-rotted wood](https://extension.psu.edu/brown-rot-in-wood).

The idea of cutting out only the part near the blow, and then looking for pieces that are no longer attached, is from Müller, Chentanez and Kim, [Real Time Dynamic Fracture with Volumetric Approximate Convex Decompositions](https://matthias-research.github.io/pages/publications/fractureSG2013.pdf) (2013).

## Textures

One generator makes 16 materials in tiles of 1024 x 1024 px that repeat without a seam (`texsynth/tile.py`). They are made while the game runs, on the processor, from the village's seed. Until they are ready the walls show the textures of another seed. Finished ones are kept in `Saved/Village`, so a seed is only computed once. `Village.SelfTest` in the console compares the game's result with PyTorch's.

## Tests

```
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public plan_test.cpp  ..\Source\Village\Private\VillagePlan.cpp
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public break_test.cpp ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp
```

With `-VillageTour` the game plays itself: it walks, breaks nine houses with all three tools, saves pictures in `Saved/VillageTour`, writes the frame times to the log and quits.
