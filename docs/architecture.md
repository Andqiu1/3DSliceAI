# Architecture

How the parts of this project fit together, which rules keep it correct, and where to look when you want to change something. The spec is [roadmap.md](../roadmap.md); the results of each part are in the documents that [docs/README.md](README.md) lists.

## The whole in one picture

```mermaid
flowchart LR
  A[assets/<br>photos, simulated breaks, scans] --> S[scripts/train/]
  P[src/texsynth/<br>textures, solids, breaking, golems] --> S
  S --> M[models/<br>trained networks]
  M --> W[scripts/web/, scripts/unreal/]
  W --> G[index.html, pages/<br>demos in the browser]
  W --> U[unreal/<br>plugins and games]
  P --> G
  P --> U
```

Everything starts in Python: networks are defined in `src/texsynth`, trained by the scripts in `scripts/train/`, and kept in `models/`. The web page and the Unreal plugins do not run Python. They have their own copies of the code around the networks (in JavaScript and C++), and get the networks through the exporters in `scripts/web/` and `scripts/unreal/`. Those copies have to agree with the Python; [the table below](#code-that-exists-twice) says what checks that.

## One idea in three places

**Random access.** Any part of a result can be made by itself, at any time, and it fits its neighbours. That works because nothing is stored: a number (the seed) and a position are hashed into random values, and what is made there depends only on the values near that position.

| Where | The number | What comes from it |
|---|---|---|
| Endless textures | world seed + pixel position | colour, height, normals of any region |
| Objects that are cut | object seed + list of cuts | every piece and every face, computed again on demand |
| The village and the office park | kind of place + seed | land, lanes or streets, houses or blocks, furniture, plants, every texture |

## The Python package

### Textures

`noise.py` hashes 64-bit positions → `model.py` (`Generator`, only convolutions without padding) → `region.py` (`generate_region`: noise for the region and a margin as wide as the network can see, run, crop) → `maps.py` and `normals.py` (normals are always computed from the height, never learned).

`encoder.py` turns a photo into the code that tells the generator which texture to make; `fit.py` improves that code. `pitch.py` measures courses of bricks and the like, so that the hashed lattice has the same spacing. `patches.py` is another way, without a network: it copies pieces of the photo. `refine.py` is a small clean-up network on top of the patches, trained against the patch discriminators of `adversarial.py`. `texture_kind.py` tells regular photos from irregular ones, and `scripts/render/extend_auto.py` extends them differently: the patches with the clean-up network for regular ones, the patches alone (or the universal generator) for irregular ones. `tiling.py` and `layout_detect.py` describe and find the layout of a regular texture (bricks in any bond, herringbone, basketweave) for the lattice inputs of `noise.py`; `flow.py` gives irregular textures a direction, lines and bands.

Rules that must hold (tests: `test_seam`, `test_noise`, `test_maps`):
- An output pixel depends only on noise within a fixed distance. So no normalization, no attention, no global pooling.
- Positions are 64-bit integers until they are hashed.
- Region origins lie on multiples of the network's stride.

### Solids and breaking

`solid.py` is the same generator in 3D, so a cut can show what is inside. `objects.py` keeps an object as a **record**: seed, size and the list of its cuts. Pieces and faces follow from the record.

A blow on a block of stone uses two networks: `cracks.py` says where cracks run (it learned from the simulation in `blow.py`), and `fracnet.py` gives the shape of each broken face (it learned from the solver in `fracture.py`, with input from `toughness.py`).

A blow on something thin, a wall, a roof or a floor, uses a third: `panelnet.py`, which learned from the simulation in `panel.py`. It works on a grid of small cells and says between which of them it breaks. On a laptop without a separate graphics card (Core i7-1360P, December 30), one blow on brick took 4.5 to 6.5 seconds to simulate and the network 14 to 18 milliseconds, in PyTorch. While other programs kept the processor busy it was 14 to 17 seconds and 80 to 190 milliseconds, so measure with nothing else running: `python scripts/measure/time_wall_blow.py --device cpu`.

### The village and its golems

`tile.py` makes repeating tiles for the village's surfaces. `golem_body.py` is the network that turns what a golem wants into a posture. `golems.py` is the yard in which their minds were trained, 132 small networks at once, and `golem_guide.py` the lessons they begin with. See [golems.md](golems.md).

## Models

| File | Trained by | Used by |
|---|---|---|
| `models/universal_height` | `train_universal.py` | page, Unreal ground, teacher of the village's textures |
| `models/shared_7tex` | `train.py` | page (textures), `scripts/render/cut_object.py --outside texture`, `scripts/unreal/export_unreal.py` |
| `models/fracture_net` | `train_fracture.py` | block demos (page and Unreal) |
| `models/crack_net` | `train_cracks.py` | block demos |
| `models/refine` | `train_refine.py` | `scripts/render/extend_auto.py`, for regular and semi-regular photos |
| `models/texture_kind` | `fit_texture_kind.py` | `scripts/render/extend_auto.py`: which extender a photo goes to |
| `models/village/textures.pt` | `train_village.py` | village, SDK, "Real or game?" page |
| `models/village/town.pt` | `train_village.py --names town` | the office park's 17 materials |
| `models/village/panel.pt` | `train_panel.py` | village, SDK |
| `models/village/golembody.bin`, then `golems.bin` | `train_golem_body.py`, then `train_golems.py` | village |

What a training run writes goes to `runs/`, which is not tracked. A model that is used is copied to `models/`.

## The web pages

The site is plain HTML, CSS and JavaScript without a build step. GitHub Pages publishes the repository from the root of `main`, so the front page, the overview for any reader, is `index.html` at the root, and everything else is in `pages/`: `demos.html` has the two full demos, `game.html` is the game's page, and `details.html` has the numbers, tests and plan. `pages/index.html` only forwards old links. All share `pages/assets/style.css`. `tests/test_site.py` checks the links, the ids and the tokens of every page. Every page takes its colors, fonts, sizes and distances from the tokens in `assets/tokens.css`. The figures of the first page are ordinary pictures that a script makes answer the reader: `assets/figures.js` for the textures, and `assets/wall.js` for the brick wall, which breaks by the game's own network (`assets/wall-net.js`). `assets/universal.js` runs the generator in WebGL, `assets/cut.js` is the block that breaks (with `cracks.js` and `fracture.js`, which work beside the page in `break-worker.js`), and `assets/real-worker.js` runs the village's textures for "Real or game?". `pages/assets/cut`, `cracks` and `fracture` are also what the Unreal block demo reads, so they are not only for the page.

## Unreal

Four plugins for Unreal 5.9:

| Plugin | What it is |
|---|---|
| `SliceSim` | a block of stone or a statue that is cut and broken |
| `InfiniteTexture` | a ground whose texture is made around the camera |
| `Village` | the village game |
| `SliceKit` | the SDK: `make_sdk.py` joins the code of the other three with a small module of its own into one plugin |

`ABreakableStructure` of the SDK is an `AVillageActor` with another plan. Code that both use must therefore not assume a village; `AVillageActor::bLand` tells. Unreal is stricter for a plugin than for a game: each file has to include every header it uses.

### The village in layers

```mermaid
flowchart TB
  subgraph Engine["With Unreal"]
    Game["VillageGame<br>keys, hands, which screen is up"]
    Screens["VillageScreens, VillageLook<br>menu, sheets, bank, what is drawn while one plays"]
    Tour["VillageTour, VillageDeeds<br>the game plays itself: tests"]
    Rush["VillageRush<br>the wrecking day: jobs, levels, points"]
    Keeper["VillageGolems<br>bank, golems in the world, saving"]
    Actor["VillageActor<br>the village, loose pieces, built parts, jobs"]
    Tex["VillageTextures<br>networks, texture making"]
    Mesh["VillageMesh<br>drawing and collision"]
  end
  subgraph Plain["Plain C++, tested without Unreal"]
    Plan["VillagePlan<br>seed to panels"]
    Break["VillageBreak<br>cells, cracks, what falls"]
    Tree["VillageTree, VillageScenery<br>plants, land, tools"]
    Golem["VillageGolemBody, Mind, Rig<br>shape, networks, limbs"]
  end
  Game --> Keeper --> Actor
  Game --> Rush --> Keeper & Actor
  Screens --> Game & Rush
  Tour --> Game
  Game --> Actor
  Actor --> Tex & Mesh
  Actor --> Plan & Break & Tree
  Keeper --> Golem
```

**The plan.** `Plan::make(seed)` lists everything that stands as a flat `Panel`: a wall, a roof, a floor, a door, a fence. The order of random draws decides the village, so one draw more or less changes every village after it.

**Kinds of places.** A world is a kind of place and a seed (`FVillageKey`). `Settings::place` chooses the plan: `Place::Village`, or `Place::Offices`, for which `Plan::makeOffices` lays streets and raises blocks on concrete frames. Everything after the plan is the same code: cells, breaking, meshes, golems, the wrecking day. What differs is in tables: the words on the screen (`VillageWords`), the numbers of a wrecking day (`FVillageRush::NumbersOf`), the ground's four covers (`Covers` in the ground's material), the names of saved files. An office park has 18 materials of its own after the village's 22; their textures come from a second network, which a village never runs and whose slices a village's texture arrays do not have. Where that network is missing (`town.onnx`), the game does not offer the office park. A new kind of place is a new plan, a row in each table and, if it needs them, materials at the end of the list.

**The cells.** `Structure` lays a grid of 4 cm cells over every panel (`Slab`). A cell is there or gone. Breaking, meshes, collision and weight all come from the cells.

**The jobs.** All of that is worked out on another thread, one job at a time, because only one may change the village. The game thread gives a job (`Begin`) and takes the result (`Apply`).

### What happens at the start

1. `AVillageActor::BeginPlay` loads the networks; `Build` starts a job.
2. The job makes the plan, the cells, lets fall what does not stand, lays the rubble, and makes the meshes and the land.
3. The game thread makes components of the result; other threads make the textures, or read the ones kept from last time.
4. When both are there, the loading screen goes, and the player and the golems arrive.

### What happens in one blow

1. A click starts the swing. While the tool is on its way, the blow is **already worked out** on a copy of the wall (`Aim`).
2. The job asks the network where the wall breaks (`Structure::strike`), takes out what has come loose, and makes the meshes of the wall and of the pieces.
3. The tool lands: if the result fits where the player looks now, it is shown in the same frame. If not, a new job starts.
4. Pieces fly off as bodies of Unreal's physics. A piece that has come to rest is frozen until something near it changes: one that is slow for more than a second, or one that trembles where it lies (on a slope, against a wall) without leaving its place or turning for three seconds, unless a golem is near. One that comes to rest inside a part that stands is set before that part's face first. At most 140 lie about; then the oldest small ones go.
5. A moment later another job finds what nothing holds up any more (`Structure::settle`), until nothing falls.

Loose pieces break further with `Structure::split`. Parts that the player built stand by themselves and use `Structure::chip`: a hole, and the rest stands as long as it has a foot.

### The golems

Five times a second each golem perceives (others, the player, stones, how it feels), and its network answers: where to go, where to look, what to do with its hands. Another network turns that into a posture, and `GolemRig` puts the feet on the ground. **There are no scripted states.** The game decides only what a golem *perceives* and what follows in the world: if a worker should do something else, change what it sees, or train it.

Workers get their target from `AVillageActor::FindQuarry` and the way there from `FindWay`. They strike with the same `Strike` as the player.

### The two ways to play

The free village is the game without `VillageRush`. On a wrecking day the controller owns an `FVillageRush`, which has all the rules (jobs, levels, gifts, points) and draws them on the screen. It only uses what the others offer: `AVillageActor::Blast` for powder, `GetSites` and `StandingKg` for what there is to break, the bank through the keeper. `AVillageGolemKeeper::SetApart` puts the player's own bank and golems aside for that time, and nothing is saved until they are back.

### What is saved

| File in `Saved/Village` | What |
|---|---|
| `golems.json` | the bank and the golems; they come along into every village |
| `built_<seed>.json` | what the player built in that village; `built_offices_<seed>.json` in an office park |
| `textures_*.bin` | textures of villages that were visited |
| `town_*.bin` | the office materials of office parks that were visited |

Broken walls are not saved: a village is whole again at the next visit.

## Code that exists twice

Change both sides together.

| Python or first | Copy | Checked by |
|---|---|---|
| `golems.py`, `golem_body.py` | `VillageGolemMind.cpp` | `tests/test_golems.py` |
| `tile.py` | `VillageTextures.cpp` | console command `Village.SelfTest` |
| units in `tile.py` and `export_village_photos.py` | `stuffOf` in `VillageBreak.cpp` | `tests/test_materials.py` |
| `noise.py`, `region.py`, `maps.py` | `InfiniteTexture` plugin | console command `InfiniteTexture.SelfTest` |
| `cracks.py` | `pages/assets/cracks.js` | `tests/test_cracks.py` (needs Node) |
| `cracks.py`, `fracnet.py`, `toughness.py` | `SliceSim` plugin | no automatic check |
| `toughness.py`, `fracnet.py` | `pages/assets/fracture.js` | `tests/test_page_copies.py` (needs Node): the hashed stone and the last steps; what runs in WebGL is not checked |
| `noise.py` | `pages/assets/universal.js` | `tests/test_page_copies.py` (needs Node): the inputs; what runs in WebGL is not checked |
| `panelnet.py`, `features` in `panel.py` | `pages/assets/wall-net.js`, `wall.js` | `tests/test_wall_web.py` (needs Node) |
| `jointShift` in `VillageBreak.h` | the shader in `setup_village.py` | no automatic check |

## Tests

| What | How |
|---|---|
| Python, and the village's C++ through it (needs `g++` or `clang++` on the path; without one, as with Visual Studio alone, those tests are skipped) | `python -m pytest -rs` |
| The village's plain C++ on many seeds | `unreal/Village/Tests`, see [its README](../unreal/Village/README.md#tests) |
| The game itself | `AbandonedVillage.exe -VillageTour -VillageDeeds` plays through a list of deeds, says `BAD` for what is wrong, and saves pictures; `-VillageOnlyDeeds -VillageDeed=raise` plays one |

There is no automatic run on GitHub: run them before pushing.

## Making things

| To make | Run |
|---|---|
| The village game | `python unreal/make_village_game.py` |
| The SDK plugin | `python unreal/make_sdk.py` |
| The data of a web demo | `scripts/web/export_web.py`, `export_block.py`, `export_cracks_web.py`, `export_fracture_web.py` |

## Where to change what

| I want to... | Look in |
|---|---|
| add a material to the village | `enum Material` in `VillagePlan.h` (its name in `nameOf`, `VillagePlan.cpp`), `stuffOf` in `VillageBreak.cpp`, `stockOf` in `VillageGolemBody.cpp` (its account in the bank), `UNITS` in `tile.py`, `MATERIALS` in `scripts/train/train_village.py`, `RELIEF` in `scripts/unreal/export_unreal_village.py`, then `tests/test_materials.py` |
| change how something breaks | `VillageBreak.cpp`, and `panel.py` + `train_panel.py` if the network should learn it |
| add a key | `VillageGame.cpp` (`PlayerTick`), and its line in the menu's table of keys (`MakeMenu` in `VillageScreens.cpp`), in `HOW` in `unreal/make_village_game.py` (the game's `How to play.txt`) and in the table of keys in `unreal/Village/README.md` |
| change a menu, a sheet, the bank or what is drawn while one plays | `VillageScreens.cpp` (`DrawHUD` for the playing screen), and `FVillageRush::Draw` for the day's clock, jobs and gifts. The colours, type sizes and distances that screens share are in `VillageLook.h`: put there what two screens use |
| add a test that plays the game | a deed in `VillageDeeds.cpp` (`DeedsTick`) |
| change the wrecking day | `VillageRush.cpp`; its numbers are in [wrecking-day.md](wrecking-day.md) |
| add a part one can build | the table `Shapes` in `VillageActor.cpp` |
| change what golems do | what they perceive (`VillageGolems.cpp`), or their lessons and rewards (`golem_guide.py`, `golems.py`) and train |
