# Infinite Texture Synthesis

A texture generator that produces any region of an unbounded texture on demand, with no tiling, the same output every time, and the same cost at any coordinate. A small convolutional network turns a hashed random field into texture, so regions generated independently match at their edges.

The project spec and five-day roadmap are in [roadmap.md](roadmap.md).

## Setup

Python 3.10 or newer with PyTorch:

```
pip install torch numpy pillow pytest
```

## Run the tests

```
python -m pytest
```

## Layout

- `src/texsynth/` — the Python package
- `tests/` — pytest suite
- `assets/` — exemplar textures, `<material>_<kind>.png` with `kind` one of `diff` (color), `disp` (height), `nor` (normal)
- `*.blend.zip` — original material downloads
- `reports/`, `research_notes/` — findings-only survey of prior work on the spec's topics
