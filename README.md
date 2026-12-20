# Infinite Texture Synthesis

A texture generator that produces any region of an unbounded texture on demand, with no tiling, the same output every time, and the same cost at any coordinate. A small convolutional network turns a hashed random field into texture, so regions generated independently match at their edges.

This is a five-day project in progress, not a product. The [project page](https://andqiu1.github.io/3DSliceAI/pages/) has the live demos and the current status. The project spec and five-day roadmap are in [roadmap.md](roadmap.md).

## Setup

Python 3.10 or newer with PyTorch:

```
pip install torch numpy pillow pytest
```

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

## Your own texture

The shared model gives every texture a 64-number code, so a new texture needs only a new code (generator frozen). Fit one from any picture (needs the VGG-19 weights, `python scripts/fetch_vgg.py`):

```
python scripts/fit_texture.py models/shared_7tex/model.pt --image my_photo.png --name bark --steps 800
```

It writes `fit_bark.pt` (the model plus the new code), a montage `fit_bark.png`, and `code_bark.json` next to the checkpoint. 600 steps take about five minutes on an Apple GPU. A flat, evenly lit, top-down picture of at least 512 px works best; the model was trained at the pixel scale of the 1k assets, so shrink very large photos. Load `code_bark.json` on the project page under "Your own texture" to pan it, blend it with the other seven and jump to far coordinates in the browser. The same panel also has a quick match that runs entirely in the browser and finds the closest blend of the known textures for a picture, without fitting anything.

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

Two models make an object. The **texture model** (the shared 2D generator) makes its outside once, when the object is made: six faces that depend on the object's seed. The **split model** (the 3D solid texture) makes every face a cut exposes. The two show the same material, but a line on the outside does not continue onto a cut face or around an edge of the box, and the outside has no height.

`texsynth.objects` is the record an object needs to be cut any number of times. An object is a box of one material with a seed, in a frame of its own that never moves. A cut gives two pieces, and each piece is the same record plus the cuts that bound it and the side of each it lies on. Nothing else is stored: every face is recomputed from the record, and the two sides of a cut always get the same surface. A later cut ends exactly where an earlier one passes.

A cut is made with a tool. A **saw** leaves a flat face. A **hammer** leaves the learned break relief, at the depth recorded in the checkpoint. Both read the same color on the same plane. The caller decides where the plane goes (a physics engine, or a rule of the game).

A blow needs no plane. `Piece.strike` takes the point that is hit and the direction of the blow. Cracks leave that point where the material under it is darkest, because dark veins are weak, and the piece comes apart into two to four pieces that meet there, more of them for a harder blow. Pine hit across its grain splits in two along it. Which way the cracks go and how many there are is a rule, not something a network learned.

```python
from texsynth import checkpoint as shared
from texsynth.objects import FaceSource, break_depth_of, new_object
from texsynth.solid import load_solid

textures, codes, _ = shared.load("models/shared_7tex/model.pt")       # the texture model: the outside
skin = FaceSource.planar(textures, code=codes["marble"])
model, checkpoint = load_solid("runs/marble_split/model.pt")          # the split model: the cut faces
block = new_object("marble", seed=7, size=(0.7, 0.5, 0.5), pixels_per_unit=256,
                   break_depth=break_depth_of(checkpoint, 256))
outside = block.outer_faces(skin)                                     # six faces, made once for this object
below, above = block.hammer(point=(0, 0, 0), normal=(1, 0.2, 0.1))    # a break
left, right = below.saw(point=(0, 0, 0), normal=(0, 0, 1))            # then a flat cut through one piece
face = left.cut_face(0, FaceSource.solid(model))                      # color, height, outline and mesh of a face
kept = left.outer_faces(skin, FaceSource.solid(model))                # the part of the outside this piece kept
record = left.to_dict()                                               # plain values, ready for JSON
pieces = block.strike(point=(0.05, 0.02, 0.25), direction=(0, 0, -1),  # or hit it at a point: four pieces
                      energy=1.5, source=FaceSource.solid(model))
```

```
python scripts/cut_object.py runs/marble_split/model.pt --out outputs/pieces
```

`cut_object.py` makes an object, applies a list of saw and hammer cuts, and writes the record of every piece, a section picture with the pieces together and pulled apart, the six outer faces of the new object, and the maps and an OBJ mesh for every face of every piece. `--texture-model` picks the 2D model for the outside (the shared model in `models/` by default). The demo on the page does the same with stored blocks: `scripts/export_block.py` writes each block's outside from the texture model next to the block (`--skin-only` remakes just the outside), and the page makes up to four cuts. Meshes are trimmed to whole pixels, so the edge between two faces of a piece can show a gap of up to one pixel. The outer faces of the box are not exported: in the plan they come from the 2D texture model.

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

In the page's demo a click is a blow at that point. Its cracks can also bend at the point and wander on the way out, which `Piece.strike` does not do: there each crack follows a plane, with the break on top.

Limits: wood keeps the relief learned by the solid. The network shapes each crack's surface. It does not choose where cracks go, and nothing simulates a crack moving over time. The veins of the piece move the break by about one voxel on average, and the rest follows hashed grains. Nothing has been compared with real broken stone yet; `reports/Natural fracture surfaces with AI.md` says how that could be done.

## Layout

- `src/texsynth/` — the Python package
- `tests/` — pytest suite
- `assets/` — exemplar textures, `<material>_<kind>.png` with `kind` one of `diff` (color), `disp` (height), `nor` (normal)
- `reports/`, `research_notes/` — a findings-only survey of prior work on the spec's topics, and a reading report on natural fracture surfaces
