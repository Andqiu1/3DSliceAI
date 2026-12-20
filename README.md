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

## Cutting and solid textures

A cut exposes the inside of an object. Two ways to texture the exposed face are in the repo:

- **Per-plane faces** (`texsynth.slicing.cut_face`): each cutting plane gets its own region of a 2D texture, seeded by the object, the plane's direction and its depth. Both halves read the same lattice, so they share one surface and fit together exactly.
- **A 3D solid texture** (`texsynth.solid`): a color and a height at every point of space, from a 3D version of the generator (hashed 3D noise, valid 3D convolutions, a halo on all three axes). A cut reads that field on the plane, so the pattern continues from the outer faces into the cut and two cuts that cross agree along their shared line. It is trained on 2D maps only, by comparing slices of the volume with crops of the material's maps.

```
python scripts/train_solid.py --texture marble --device gpu      # train a solid from 2D maps
python scripts/slice_demo.py --solid runs/marble_solid/model.pt --normal 0.2 0.1 1
python scripts/export_block.py runs/marble_solid/model.pt        # a block for the page's cutting demo
```

`slice_demo.py` writes the face's color, 16-bit height and normal map (one per half), a lit preview and an OBJ mesh per half. Normal maps are computed from the height (`texsynth.normals`), in the OpenGL convention of the exemplars.

The cutting demo on the project page slices blocks that `export_block.py` generated ahead of time. It does not run the network in the browser.

## Layout

- `src/texsynth/` — the Python package
- `tests/` — pytest suite
- `assets/` — exemplar textures, `<material>_<kind>.png` with `kind` one of `diff` (color), `disp` (height), `nor` (normal)
- `reports/`, `research_notes/` — findings-only survey of prior work on the spec's topics
