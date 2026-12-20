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

## Layout

- `src/texsynth/` — the Python package
- `tests/` — pytest suite
- `assets/` — exemplar textures, `<material>_<kind>.png` with `kind` one of `diff` (color), `disp` (height), `nor` (normal)
- `reports/`, `research_notes/` — findings-only survey of prior work on the spec's topics
