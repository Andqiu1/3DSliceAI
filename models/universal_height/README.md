# Universal model with height (run L)

One generator and an exemplar encoder for any texture photo. It makes diffuse colour and displacement (height); the
normal map is computed from the height. Trained on 135 textures with height maps (128 from Poly Haven, seven of the
project's own), with 16 more Poly Haven textures held out for checks. Generator 3,286,884 parameters, encoder 2,203,968 on top of the public
VGG-19 features.

| | |
| --- | --- |
| Checkpoint | `model.pt` (22 MB: generator, encoder, per-texture codes and lattice parameters), loaded with `texsynth.checkpoint.load` |
| Preview | `samples.png`: two held-out textures (`whitewashed_brick`, `castle_brick_broken_06`) at x = 10^6, y = -3 x 10^6, diffuse and normals |

```bash
python scripts/render/render_maps.py models/universal_height/model.pt --exemplar path/to/photo.png --x 1000000 --y 0 --w 1024 --h 1024 --lit -o out/photo
python scripts/render/render_maps.py models/universal_height/model.pt --texture marble --w 1024 --h 1024 -o out/marble
```

With `--normal path/to/normal.png` (the photo's OpenGL normal map) the relief is turned the right way up and the normals
are made as steep as the example's; see `docs/height-and-normals.md`. `--exemplar` encodes the photo, estimates its lattice pitch and the normal steepness from its shading, and matches its
colours. Outputs: `_diff.png` (8-bit RGB), `_disp.png` (16-bit), `_nor.png` (OpenGL), `_lit.png` (four light directions).

## How it was trained (H100, 2.6 hours)

`scripts/train/train_universal.py` with `--height --plattice --plattice-stages --noise-stages 8 --rescale 2`, coarse noise at
8 to 256 px, batch 16, 384 px crops, 9,000 steps (2,000 on a 14,000-step schedule, then `--reschedule` onto a 9,000-step
cosine). Losses: VGG sliced Wasserstein on colour, on height and on both together, colour statistics, spectrum,
patchiness, autocorrelation, colour-height correlation and height slope.

## Measured on the 16 held-out textures

See `docs/height-and-normals.md` for the table and the comparison with earlier runs.

- Colour VGG distance / floor, median: 7.7 structured, 6.6 plain (run I without height: 8.6 and 8.8).
- Lattice pitch found on 9 of 10 strong axes, none invented on plain textures.
- Height VGG distance / floor, median 9.9; better than using brightness as height on 15 of 16.
- Repetition at long lags +0.20 structured, +0.01 plain (tiled photo +1.00).
- A 1024 x 1024 region of all three maps: 0.53 s on an Apple M6 GPU, 1.2 s on an H100 shared with another job.

## Known problems

- Normals on unseen textures typically lean 10 degrees where the real ones lean 16, and the steepness estimate is off by about a
  factor of 2 for a single texture.
- The relief is the right way up under the colours (bricks high, mortar low) in 6 of 9 clear cases, not all.
- Fabrics with a sharp weave (`denim_fabric_06`) get blotchy, nearly flat height: no training fabric has that relief.
