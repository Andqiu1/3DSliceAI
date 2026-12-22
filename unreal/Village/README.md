# The abandoned village

A game for Unreal 5.9: walk around an abandoned village and break its walls, roofs, floors and doors with a hammer, a pickaxe or an axe. One number, the seed, decides the map, the houses, how far each has decayed, and every texture. The same seed gives the same village again.

## Set up

In a C++ project with this folder copied to `Plugins/Village` and the engine plugin `NNERuntimeORT` turned on:

```
python scripts/export_unreal_village.py --textures models/village/textures.pt --panel models/village/panel.pt --out <project>/VillageData
python scripts/export_village_photos.py --out <project>/VillageData
```

Build the project, open it, run `unreal/setup_village.py` with File > Execute Python Script (with `materials` or `tool` behind its name it makes only those and leaves the level alone), open `/Game/Village/VillageMap` and press Play. `unreal/package_slice_demo.ps1` makes a game that runs without Unreal.

| Key | What it does |
|---|---|
| WASD, mouse, Space | walk, look, jump |
| Shift, Ctrl or C | run, crouch |
| 1, 2, 3, 4 or the wheel | hammer, pickaxe, axe, hands |
| Left button | a quick blow; with the hands, pick up or put down |
| Right button | a heavy blow; with the hands, throw |
| E, Esc or Tab | menu: another seed, mouse speed, graphics, what the networks run on |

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

## How things break

A wall is a grid of 4 cm cells with joints between its bricks, stones, tiles or boards. A blow asks a small network where cracks run. The network learned that from a simulation on the graphics card (`texsynth/panel.py`): a thin panel of points and beams that bends, cracks and throws pieces out. `VillageBreak.cpp` then cuts along those cracks. Afterwards every part that lost its support comes down too. Masonry reaches only a short way over nothing: 36 cm without mortar and 56 to 68 cm with it when one side holds it, and at most 0.9 m and 2.5 to 2.8 m between two sides that both stand, as an arch would (`overhang` in `VillageBreak.cpp`). What breaks off is a solid body that falls, lands with a sound and a puff of dust, and stays where it lies. The hands can pick it up and throw it.

| Material | How it breaks |
|---|---|
| Brick, cut stone | along the mortar in steps, so whole bricks and clumps of bricks come out. About two in five of the bricks at the edge of a hole snap through instead, more under a heavy blow or the pickaxe, and fewer of the stones. The half by the hole falls, the other stays in the wall |
| Plaster | comes off in ragged flakes around the hole and shows the bricks behind it |
| Roof tiles, slate | shatter into small pieces |
| Planks, beams | split along the grain with long splinters; an axe works best |
| Rotten wood | crumbles into blocks; brown rot cracks wood across the grain as well as along it |
| Doors, shutters | split like planks; when a third is gone, or after a few hard blows, the hinges give and the rest falls. About one door in seven was left shut |

What a break lays open is not the weathered outside again. A brick is baked clay with grit and small stones in it, with a paler skin of mortar where a neighbour sat. Cut stone shows grey, sandy or dark rock. Both come from the rock texture, coloured in the material.

**The swing gives time to compute.** While a tool rests on a wall, the break it would make is already being worked out on a copy of that wall. A swing takes 0.66 s, a heavy one 1.1 s, with a shine running along the tool and a glint at its end, and the finished break is put in place when the tool lands. If the wall changed meanwhile, or the player turned, it is worked out anew.

We compared the results with descriptions and photos of real breaks: [masonry cracks that follow the joints](https://www.nps.gov/articles/common-problems-with-brick-masonry.htm) and [the blocks of brown-rotted wood](https://extension.psu.edu/brown-rot-in-wood).

The idea of cutting out only the part near the blow, and then looking for pieces that are no longer attached, is from Müller, Chentanez and Kim, [Real Time Dynamic Fracture with Volumetric Approximate Convex Decompositions](https://matthias-research.github.io/pages/publications/fractureSG2013.pdf) (2013).

## Textures

There are 22 materials in tiles of 1024 x 1024 px that repeat without a seam. One generator makes 12 of them (`texsynth/tile.py`): plaster, clay tiles, cobbles, wood, rock and the ground. All brick and stone walls and the slates, ten in all, are laid from photographs. All are made on the processor from the village's seed, behind a loading screen that says how long it will still take. Nobody plays meanwhile, so the village is not drawn and up to eight threads get the whole processor. The menu works there too, so one can go to another village without waiting. Should a texture fail, the log says so and the village opens all the same. Finished ones are kept in `Saved/Village`, so a seed is only computed once and opens at once the next time. `Village.SelfTest` in the console compares the game's result with PyTorch's.

### Stones from photographs

Walls of brick and stone and slate roofs come from five scans by [Poly Haven](https://polyhaven.com) (CC0): `mossy_stone_wall`, `mossy_sandstone`, `mossy_brick`, `random_bricks_thick` and `grey_roof_tiles_02`. They lie in `Photos/` with a list of where each single stone, brick and slate is. No network learned from them. For every place between the joints of a wall, the seed picks a stone of about the right size out of the photograph, or the left end of one and the right end of another of the same colour (`Lay` in `VillageTextures.cpp`). Colour and height come along together. So a wall has real stones, they are other ones in every village, and the joints are still where the wall breaks.

The stones of a wall differ in length and its rows in height, as real ones do: a joint moves by up to a quarter of a stone, by its number in the texture. The breaking code, the laying of the stones and the material work it out alike (`jointShift` in `VillageBreak.h`). At a corner the stones of the front go on round it, and rows are level through the whole village, so the joints of two walls meet.

A bare wall and a mossy one are the same stones. For the bare one, `scripts/export_village_photos.py` takes the moss out of the photograph: the joints get the colour of lime mortar and a stone gets the colour of the rest of it. Red brick is the exception. The bare one uses the red bricks of `random_bricks_thick`, and the mossy one `mossy_brick`.

### Height and normals

The generator makes a colour and a height for every point. Both are used:

- **Normals** come from the height, so light falls on the side of a stone that faces the sun.
- **Depth.** The material follows the line of sight into the height map until it meets the surface (parallax occlusion mapping). Seen aslant, stones cover the joints behind them. From the place it finds, a second line runs towards the sun, and a stone in its way throws a shadow there. How deep each material goes is `RELIEF` in `scripts/export_unreal_village.py`, the same number its normals are made with.
- **Hollows** get less light from the sky than what stands out around them.

This is done for each pixel, so walls need no more triangles. It fades out between 10 and 17 m, where nobody sees it. The fast graphics take 12 steps along the line of sight and the full ones 28. `-VillageDepth=0` turns depth and shadows off, to compare.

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

Grass and leaves stand on cards of two triangles. Each card shows one of eight tufts or eight twigs from one picture, `Art/plants.png`, which `scripts/make_village_plants.py` draws by sums, not from photographs. The picture says how light a place is, how withered, and where there is nothing; the colour comes from the plant itself. That looks fuller than single blades and needs fewer triangles.

### On the graphics card

Both networks, the one for textures and the one for breaks, can run on the graphics card. Choose it in the menu, or start the game with `-VillageNetworks=Card` or `-VillageNetworks=Processor`. Unreal runs them there with DirectML, so this works on Windows only. Without a choice the game takes the card when it has more than 3 GB of memory of its own, and the processor otherwise. If the card cannot run them, the game says so in its log and stays on the processor. `Village.SelfTest` checks either.

| Same weights, same input | Processor | Graphics card |
|---|---|---|
| Nvidia H100 server (PyTorch, `scripts/time_village_networks.py`): a quarter of a texture | 467 to 526 ms on 8 threads | 12 to 14 ms |
| The same server: one break | 82 to 147 ms | 1.2 ms |
| Largest difference between the two | | 1 of 255 in the textures, 0 of 8,192 crack points |

On the laptop below, the self-test passes on its built-in graphics chip too, but the chip is slower than the processor there, so the processor stays the choice. The whole game has not run on the H100: that is a Linux server without the graphics drivers the game needs, so only the networks were tested on it.

### One thread per network

The runtime for the networks can give all of them one shared pool of threads. The village makes its textures on eight threads at once, and with a pool each of them would want all of it. `Play village.bat` turns the pool off for the village. Unreal's own setting for a packaged game is one thread too; for Play in the editor it is a pool of all cores, which you can change under Project Settings > Plugins > NNERuntimeORT, "Use global thread pool". The game writes a warning to its log when the pool is on.

## Tests

```
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public plan_test.cpp  ..\Source\Village\Private\VillagePlan.cpp
cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public break_test.cpp ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp
```

`plan_test 100 201` tests villages 201 to 300, so several can run side by side.

With `-VillageTour` the game plays itself: it walks, gives one part of each kind seven blows, looks into eight rooms, saves pictures in `Saved/VillageTour`, writes the frame times to the log and quits. `-VillageSeed=2` picks the village. `-VillageNoPictures` only measures. `-VillageNext=3` opens the menu while the first village loads, then asks for another village after 8 seconds, while the first one's textures are still being made. The loading screen is saved as `loading.png`. `-VillageRounds=5` tours five villages in a row and logs the memory in use. With `-VillageLook` it only walks and looks from above, about 20 seconds a village.

With `-VillageTour -VillageFaces` it stands before one wall, roof and floor of each kind without striking and takes pictures head-on and aslant, in about a minute.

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
