# What the `universal-lattice-layout` branch adds

This branch works toward one model that extends any texture photo, structure included, and now makes height and
normal maps as well. It started from `main` at 49ba4e0 and was merged into `main` after the partner's 3aa85a6 ("Unreal:
physics, a menu...").

All 329 tests pass. Every new input channel keeps the seam guarantee: overlapping regions match exactly, with tests at
offsets up to 2^41 to 2^50.

## The model: one generator and an exemplar encoder for any texture

- **Lattice channels** (`noise.py`, `model.py`). Exact-integer stripe and brick lattices built on absolute
  coordinates. `--plattice` adds a lattice per texture, with brick, tile and plank pitch and stagger.
  `--plattice-stages` feeds it again at 2 px and 1 px so joints are sharp.
- **Fine noise at later stages** (`--noise-stages`): white noise at 2 px and 1 px, so fine detail such as a weave can
  be drawn.
- **Layout network** (`model.py`): a coarse network on 16 px noise that reaches about 700 px, for large structure.
  It lifts the cap on structure size, but it is not used in the current best model.
- **Autocorrelation loss** (`loss.py`): luminance and edge energy along x and y, so spacing comes out right. The
  encoder can also read autocorrelation profiles.
- **Lattice estimate from the photo** (`pitch.py`, `scripts/measure/estimate_pitch.py`). Brick, tile and plank pitch and
  stagger are read from each exemplar instead of labelled by hand:
  - edge-energy autocorrelation
  - a per-course search for brick length and stagger
  - a joint-contrast test, so weaves (denim, hessian) get no lattice instead of a fake brick grid
- **Colour correction** (`color.py`): Gaussian optimal transport in RGB, per texture. It works pixel by pixel, so it
  cannot break seams.
- **Fitting a code with the generator frozen** (`scripts/train/fit_code.py`): tells encoder limits apart from generator
  limits.

## Height (displacement) and normal maps

- **Generator output:** with `--height` it has a fourth channel, height (`GenConfig(out_ch=4)`).
- **New losses** (`loss.py`, `scripts/train/train_universal.py`):
  - VGG sliced Wasserstein on height, and on colour and height together
  - height mean, spread and autocorrelation
  - colour-height correlation at 1, 4 and 16 px, which keeps the relief the right way up under the colours (bricks
    high, mortar low)
  - height slope at 1, 2 and 4 px, plus a spectrum term on height
- **Normals** (`maps.py`): computed from the generated height, grown by 1 px so tiles still meet seamlessly. OpenGL
  convention.
- **Normal steepness** (`maps.estimate_strength`): estimated from the photo's shading, as luminance slope over height
  slope. Poly Haven height maps share no physical scale, so this replaces a fixed constant. Leave-one-out error is a
  factor of about 1.9, against 2.5 for the constant.
- **`scripts/render/render_maps.py`:** writes the diffuse, 16-bit displacement, normal and lit preview maps for any region,
  from a stored texture or from any photo.
- **`scripts/train/fetch_polyhaven.py --maps disp|nor`:** downloads the height and normal maps, checked by MD5.
- **`train_universal.py --reschedule`:** resumes onto a shorter learning-rate schedule.

## Checks and measurements

- **`scripts/measure/maps_check.py`:** on unseen textures, scores:
  - height fidelity, against using brightness as height
  - the colour-height relation
  - the normal tilt as drawn, against real normal maps
- **`scripts/measure/pitch_check.py`:** on unseen textures, checks the structure spacing found, any structure invented on
  plain textures, VGG fidelity and colour error.
- **`scripts/measure/spec_report.py`:** the measurements the spec asks for. Model size; time for a 1024 x 1024 region;
  fidelity; repetition at long lags, against a tiled photo.
- **`scripts/measure/scale_check.py`, `scripts/measure/eval_universal.py`:** structure size.
- **GPU memory:** the checks free cached GPU memory per texture, so they can share a GPU with training.

## Speed

`build_input` now interpolates the coarse noise lattices on the GPU when given a device. On a busy shared H100 this
cut a 1024 x 1024 region of all three maps from 3.9-5.1 s to 1.2-1.5 s. On CUDA the noise is bitwise identical to the
CPU path. On an Apple M6 a region takes 0.53 s either way.

## The model in the repo: `models/universal_height/` (run L)

- **Training:** 9,000 steps on the H100, on 135 textures (128 from Poly Haven, seven of the project's own), with 16
  Poly Haven textures held out.
- **Size:** generator 3.29 M parameters, encoder 2.2 M on top of the public VGG-19.
- **On the held-out textures**, against run I (the same setup without height):

  | | Run I | Run L |
  |---|---|---|
  | Colour VGG distance / floor, structured | 8.6 | 7.7 |
  | Colour VGG distance / floor, plain | 8.8 | 6.6 |
  | Colour error | 0.007 | 0.004 |

- **Structure spacing:** found on 9 of 10 strong axes.
- **Height:** better than brightness-as-height on 15 of 16 textures. The relief is the right way up on 6 of 9 clear
  cases.

The details and earlier runs are in `docs/height-and-normals.md`.

Still not right:
- Normals on unseen textures are about half as steep as the real ones.
- Denim gets blotchy, nearly flat height.
- The relief is upside down on a few textures.

## Notes

- `docs/next-steps.md` section 11: larger ideas for any texture and for regular patterns. Ideas only.
- `docs/height-and-normals.md`: how height and normals work, the checks, and results for runs J, K and L.
- `docs/marble-splits-and-cube-corners.md` has two additions:
  - a check of a learned marble split model: its veins run through the block as far in depth as across a slice, but
    it lacks large veins
  - a plan for one solid model for any texture

## Unreal (partner's files)

`unreal/SliceSim` did not build on a Mac (clang with `-Werror`). Commit 9b8a49a makes two small changes to the
partner's files:

- `SliceDemo.cpp`: a `for` loop that always breaks after one pass becomes an `if`, plus `#include "Engine/Engine.h"`.
- `SliceBlockActor.cpp`: `#include "TextureResource.h"`.

The partner's newer 3aa85a6 still failed to build on a Mac without these. In the merge into `main`, the only
conflict was the include list in `SliceDemo.cpp`. The partner's includes were kept, and both fixes carried over.
The merged plugin builds on a Mac (UE 5.9).
