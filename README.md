# Infinite Texture Synthesis

A texture generator that produces any region of an unbounded texture on demand, with no tiling, the same output every time, and the same cost at any coordinate. A small convolutional network turns a hashed random field into texture, so regions generated independently match at their edges.

This is a project in progress, not a product. The [project page](https://andqiu1.github.io/3DSliceAI/pages/) has the live demos and the current status. The project spec and roadmap are in [roadmap.md](roadmap.md).

## Setup

Python 3.10 or newer with PyTorch:

```
pip install torch numpy pillow pytest
```

Training with the VGG loss also needs `torchvision`, and exporting networks to Unreal needs `onnx`.

## Run the tests

```
python -m pytest
```

## CPU and GPU

Training, rendering and the cut demo take `--device`:

- `auto` (default): the GPU if PyTorch can use one, otherwise the CPU
- `cpu`: always the CPU
- `gpu`: the GPU, or an error if PyTorch cannot use one

```
python scripts/train.py --texture soil --device gpu
python scripts/render.py runs/soil/model.pt --device cpu
```

GPU mode needs a GPU build of PyTorch. With an NVIDIA card on Windows or Linux, use the CUDA command from https://pytorch.org/get-started/locally/. On Apple Silicon the standard build already uses the GPU. To check what PyTorch sees:

```
python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"
```

The first value is for NVIDIA cards and the second for Apple Silicon. GPU mode works when either is `True`.

## Cutting and solid textures

A cut exposes the inside of an object. Two ways to texture the exposed face are in the repo:

- **Per-plane faces** (`texsynth.slicing.cut_face`): each cutting plane gets its own region of a 2D texture, seeded by the object, the plane's direction and its depth. Both halves read the same lattice, so they share one surface and fit together exactly.
- **A 3D solid texture** (`texsynth.solid`): a color and a height at every point of space, from a 3D version of the generator (hashed 3D noise, valid 3D convolutions, a halo on all three axes). A cut reads that field on the plane, so the pattern continues from the outer faces into the cut and two cuts that cross agree along their shared line. It is trained on 2D maps only, by comparing slices of the volume with crops of the material's maps.

```
python scripts/train_solid.py --texture marble --device gpu      # train a solid from 2D maps
python scripts/slice_demo.py --solid runs/marble_solid/model.pt --normal 0.2 0.1 1
python scripts/export_block.py runs/marble_solid/model.pt        # a block for the page's cutting demo
```

The relief of a cut face can be learned from a simulated break instead of the weathered height map. `make_fracture_maps.py` computes a break as the least-energy surface through a slab whose toughness follows the photo (weak seams and grain boundaries in stone, tough fibres along the grain in wood; `texsynth.fracture`), and writes it to `assets/fracture/` as a height map aligned with the color photo. For wood it also builds an end-grain face, because there is no photo of one. `train_solid.py --relief fracture` then trains the height on those maps, with an extra loss on their normal maps to keep facets and ridges sharp. The model is quasi-static: it has no impact point and no dynamics.

```
python scripts/make_fracture_maps.py --materials marble dark_rock pine --device gpu
python scripts/train_solid.py --texture pine --relief fracture --device gpu
```

`slice_demo.py` writes the face's color, 16-bit height and normal map (one per half), a lit preview and an OBJ mesh per half. Normal maps are computed from the height (`texsynth.normals`), in the OpenGL convention of the exemplars.

The cutting demo on the project page slices blocks that `export_block.py` generated ahead of time. The solid texture network does not run in the browser. The fracture network does (see below).

### Objects that are cut more than once

One model makes an object, inside and out: the **split model** (the 3D solid texture). The outer faces of the box are views of the same 3D field as every face a cut exposes, so a vein on the outside goes on around each edge and corner and into every cut. The box is snapped to whole voxels, so faces that meet on an edge or at a corner read the same voxels there (`texsynth.cube` adds a border to each face for a texture atlas). The outside has no height. The **texture model** (the shared 2D generator) can still make the outside instead (`FaceSource.planar`), as six faces of their own, but then lines do not continue from one face to the next or into a cut.

`texsynth.objects` is the record an object needs to be cut any number of times. An object is a box of one material with a seed, in a frame of its own that never moves. A cut gives two pieces, and each piece is the same record plus the cuts that bound it and the side of each it lies on. Nothing else is stored: every face is recomputed from the record, and the two sides of a cut always get the same surface. A later cut ends exactly where an earlier one passes.

A cut is made with a tool. A **saw** leaves a flat face. A **hammer** leaves the learned break relief, at the depth recorded in the checkpoint. Both read the same color on the same plane. The caller decides where the plane goes (a physics engine, or a rule of the game).

A blow needs no plane. `Piece.strike` takes the point that is hit and the direction of the blow, and the piece falls into pieces that meet along the line of the blow. The direction matters: the cracks run into the piece along it, so a slanted blow near an edge can knock off a chip. More than 45 degrees from straight on, the hammer slips: the blow goes in at 45 degrees and loses energy. The crack network (below) decides how many cracks there are and which way they run. Without it a simple rule does: cracks go where the material is darkest, more of them for a harder blow, and pine hit across its grain splits in two along it.

```python
from texsynth.objects import FaceSource, break_depth_of, new_object
from texsynth.solid import load_solid

model, checkpoint = load_solid("runs/marble_split/model.pt")          # the split model: inside and outside
solid = FaceSource.solid(model)
block = new_object("marble", seed=7, size=(0.7, 0.5, 0.5), pixels_per_unit=256,
                   break_depth=break_depth_of(checkpoint, 256))
outside = block.outer_faces(solid)                                    # six faces of the same 3D field
below, above = block.hammer(point=(0, 0, 0), normal=(1, 0.2, 0.1))    # a break
left, right = below.saw(point=(0, 0, 0), normal=(0, 0, 1))            # then a flat cut through one piece
face = left.cut_face(0, solid)                                        # color, height, outline and mesh of a face
kept = left.outer_faces(solid, solid)                                 # the part of the outside this piece kept
record = left.to_dict()                                               # plain values, ready for JSON
pieces = block.strike(point=(0.05, 0.02, 0.25), direction=(0, 0, -1),  # or hit it at a point
                      energy=1.5, source=solid)
```

```
python scripts/cut_object.py runs/marble_split/model.pt --out outputs/pieces
```

`cut_object.py` makes an object, applies a list of saw and hammer cuts, and writes the record of every piece, a section picture with the pieces together and pulled apart, the six outer faces of the new object, and the maps and an OBJ mesh for every face of every piece. `--outside texture` makes the outside with the 2D texture model instead (`--texture-model` picks it). The demo on the page does the same with stored blocks: the outside of each block is its own outermost voxels (`scripts/export_block.py`, `--solid-outside`), and it keeps going up to 14 pieces. There a piece can also be picked, shown alone or deleted, which the Python record does not do. Meshes are trimmed to whole pixels, so the edge between two faces of a piece can show a gap of up to one pixel.

### Breaking stone with a network

For marble and dark rock, a hammer cut can get its surface from a second network that predicts the break of that face, instead of the relief the solid learned.

- **Input:** the toughness of a slab 32 voxels thick around the cutting plane (`texsynth.toughness`). Dark veins in the face's colors, hashed grains, hashed flaws and the stone around the blow are weak.
- **Output:** the height of the break at every pixel (`texsynth.fracnet`), about 1.9 M parameters, fully convolutional, followed by 50 steps down the fracture energy.
- **Training:** 48 slabs solved by `texsynth.fracture`, with a loss on height, on slope and on the fracture energy of the network's own surface.

```
python scripts/train_fracture.py --widths 64 96 128 --dilations 1 2 4 8 16 8 4 2 1 --steps 12000 --batch 12 --device gpu
python scripts/cut_object.py runs/marble_split/model.pt --fracture-model models/fracture_net/model.pt --cut strike 0  0.05 0.02 0.25  0 0 -1 --energy 1.5
python scripts/export_fracture_web.py models/fracture_net/model.pt      # for the page's demo
```

```python
from texsynth.fracnet import Fracture
fracture = Fracture.load("models/fracture_net/model.pt")
source = FaceSource.broken(FaceSource.solid(model), fracture, "marble")
pieces = block.strike(point=(0.05, 0.02, 0.25), direction=(0, 0, -1), energy=1.0, source=source)
```

On four slabs kept out of training, a 256 px face takes 0.19 s on an H100 (0.003 s of it is the network) against 3.2 s for the solver. The surface lies 1.8 voxels from the solver's on average, where the breaks have a standard deviation of 7.7. Its energy is about 2% above the solver's when both get the final steps.

### Where the cracks of a blow go

A blow can crack a piece in two, star it, or leave it whole. A third network decides, and it learned that from a simulation.

- **Simulation** (`texsynth.blow`): a section of the piece in the plane of the struck face. A small hole under the hammer is pushed open for a moment, waves run out from it, and cracks open where the stress is too high for the material (a phase-field model of fracture). The number of cracks, their directions and their bends all come out of it. Wood is about 5.6 times dearer to cut across its fibres than to split along them.
- **Input:** a map of the piece around the point as the hammer sees it, 64 distances by 128 directions (`texsynth.cracks`). Each place of the map is a line through the piece along the blow. The map holds the toughness from the generated colors where that line enters and inside the stone, the outline of the piece, the fibres, and the energy of the blow.
- **Output:** the chance of a crack at every place of the map, from a small convolutional network with 0.49 M parameters. `trace` then follows the cracks from the point to the edge. With fewer than two of them the piece holds, or, after a hard blow, a chip comes off.
- **Chips:** the demo's chisel, and a hard hammer blow that finds fewer than two cracks, take a chip off instead of splitting the piece. The same network looks at a section along the chisel; the cracks that come back out of the face bound the chip, and the fracture network roughens its face. Where none comes back, a small bowl stands in.
- **Training:** 8,302 simulated blows on random pieces of marble, dark rock and pine: 6,842 straight on and 1,460 at a slant, up to 45 degrees off. Another 768 decide when to stop, and the network is kept from step 12,000, before it starts to memorize. It was then trained for 12,000 more steps from those weights with 1,920 simulated chisel blows added (`--edge`): blows just inside a face, where a crack that comes back out of the face takes a chip off.

```
python scripts/train_cracks.py --solids runs/marble_split/model.pt runs/dark_rock_split/model.pt runs/pine_split/model.pt --device gpu
python scripts/cut_object.py runs/marble_split/model.pt --crack-model models/crack_net/model.pt --fracture-model models/fracture_net/model.pt --cut strike 0  0.05 0.02 0.25  0 0 -1 --energy 1.5
python scripts/export_cracks_web.py models/crack_net/model.pt           # for the page's demo
```

On 768 simulated blows kept out of training, half of them slanted (a crack counts as found when one of the network's lies within 15 degrees of it on average):

| | Network | Before the chisel blows | The old rule (darkest direction) |
|---|---|---|---|
| Cracks found | 78% | 75% | 42% |
| Cracks drawn that are real | 72% | 76% | 33% |
| Right number of cracks | 60% | 60% | 35% |
| Right about breaking or holding | 96% | 94% | 77% |
| Median angle to the true crack | 4 degrees | 4 degrees | 17 degrees |

On 384 chisel blows kept out of training it finds 78% of the cracks (58% before), 89% of the cracks it draws are real (81% before), and the median angle is 2 degrees (4.3 before).

The network before this one learned from straight blows only. On the straight blows here the two are within half a point of each other on every line, and on the slanted ones the new one is a little better (right number of cracks 60% against 58%, breaking or holding 93% against 92%).

The simulation is not exact either. When the toughness is changed by 5%, the simulation itself finds 90% of its own cracks again.

In the page's demo a click is a blow at that point, in the direction you are looking, and its cracks follow the bends the network draws. `Piece.strike` takes the number and the directions from the network, but there each crack follows a plane, with the break on top.

Limits: wood keeps the relief learned by the solid. The blow simulation is flat: it averages the piece along the line of the blow, and it keeps one branch of a crack that forks. The veins of the piece move the break by about one voxel on average, and the rest follows hashed grains. Where the cracks go has not been compared with real blows.

### Compared with real stone

`scripts/compare_breaks.py` compares our broken faces with 3D scans of six real ones (tension fractures by Kristofer Marsch, TU Berlin, [CC BY 4.0](https://doi.org/10.14279/depositonce-9592.3), 440 MB, not in this repository; reading them needs `scipy`). It measures the typical slope between two points of a face for every distance between them.

| Face | Roughness exponent H | Slope over one voxel, if the block is 20 cm wide |
|---|---|---|
| Granite | 0.73 | 0.27 |
| Basalt | 0.71 | 0.20 |
| Limestone | 0.86 | 0.33 |
| Schist | 0.66 | 0.22 |
| Medium sandstone | 0.62 | 0.21 |
| Fine sandstone | 0.61 | 0.08 |
| Ours, marble and dark rock | 0.76 | 0.23 |
| Ours as the network draws it | 0.76 | 0.70 |

The exponent says how fast the bumps shrink with their size, and ours is inside the range of the real ones. The simulation and the network that learned from it make the bumps about three times too steep, so stone keeps a third of their height (`RELIEF` in `fracnet.py`). That factor is measured, not learned, and it is the same for every stone, while real ones differ: fine sandstone is much smoother than limestone. There was no scan of marble, so limestone is the closest. `--relief 1` measures the faces without the factor. In the page's demo the bends of a crack come on top, so its faces are a little steeper along the crack.

## The village game

`unreal/Village` is a small Unreal 5.9 game: an abandoned village to walk through and break with a hammer, a pickaxe or an axe. One seed decides the land, the lanes, the houses, their furniture and every texture. Brick, plaster, roof tiles, sound wood and rotten wood each break in their own way, with a network that learned from a simulation where a blow makes cracks. Plaster, roof tiles, wood, cobbles and the ground come from the generator above, computed on the processor while the game runs. Walls of brick and stone are laid from CC0 photographs, stone by stone. A new world can also be an abandoned office park of concrete frames and glass. What is broken can be salvaged into a bank, which pays for golems that follow you and for workers that bring in more ([docs/golems.md](docs/golems.md)), and for walls, floors and steps to build. Beside the free village there is a wrecking day of ten minutes, with levels and more jobs than one can do ([docs/wrecking-day.md](docs/wrecking-day.md)). It runs on a laptop without a graphics card; `python unreal/make_village_game.py` makes the game on Windows or on a Mac. [Its README](unreal/Village/README.md) says what that needs, how the game works and how fast it is.

## Use it in your own game

`python unreal/make_sdk.py` packs the breaking and the textures into one Unreal 5.9 plugin, SliceKit. It adds walls, whole houses and blocks of stone that can be put into any level and broken there, a component that lets a character strike and carry things, and functions that make textures while a game runs. All of it can be used from Blueprints. [Its guide](unreal/SliceKit/README.md) shows how.

## Layout

[docs/architecture.md](docs/architecture.md) says how the parts fit together, and [docs/README.md](docs/README.md) lists every document.

- `src/texsynth/`: the Python package
- `scripts/`: training, rendering, measuring and exporting, [listed by purpose](scripts/README.md)
- `tests/`: the pytest suite
- `assets/`: exemplar textures, `<material>_<kind>.png` with `kind` one of `diff` (color), `disp` (height), `nor` (normal), and the simulated breaks, photographs and scans that other parts use
- `models/`: the trained networks that the pages, the games and the tests load. Commands above that name `runs/...` need a model you trained yourself.
- `pages/`: the site: an overview with the live demos, the game's page, and the details
- `unreal/`: the Unreal 5.9 plugins, and the scripts that make the village game and the SDK
- `docs/`: documents
- `reports/`, `research_notes/`: a findings-only survey of prior work on the spec's topics, and a reading report on natural fracture surfaces
- `roadmap.md`: the spec
