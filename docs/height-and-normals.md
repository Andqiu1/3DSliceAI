# Height and normal maps from the universal model

The universal model (`scripts/train/train_universal.py`) can make all three maps for any texture photo: diffuse colour,
displacement (height) and normals. The encoder still sees only the colour photo, so a new texture needs nothing more.

```
python scripts/render/render_maps.py runs/proto_L/model.pt --exemplar my_photo.png --w 1024 --lit -o out/photo
python scripts/render/render_maps.py runs/proto_L/model.pt --texture brick_wall_006 --x 1000000 -o out/brick
```

This writes `out/photo_diff.png` (8-bit RGB), `out/photo_disp.png` (16-bit greyscale), `out/photo_nor.png` (OpenGL
normals) and, with `--lit`, `out/photo_lit.png` (the colour lit from four directions, for checking by eye).

## How it works

- **Height is a fourth output channel.** The generator outputs colour and height together (`out_ch = 4`), trained
  with `--height` from each texture's `_disp.png`, stretched so its 1 %-99 % range fills [0, 1]. Poly Haven's height
  maps come as 16-bit grey or 8-bit grey in L, RGB or RGBA files; `maps.load_height` reads them all.
- **Normals are never predicted.** `texsynth/maps.py` computes them from the generated height, grown by one pixel so
  the border pixels have neighbours. They cannot disagree with the height, and overlapping regions agree on all three
  maps (`tests/test_maps.py`, at offsets up to 2^41).
- **Losses for height**, on top of the colour losses:
  - VGG sliced Wasserstein on the height, and on colour and height features joined, so the two match as a pair;
  - the correlation of each colour channel with height, per pixel and after 4 and 16 px pooling. Without it the
    relief often came out upside down under the colours (run J), because feature losses see an edge the same way
    whichever way up the height is;
  - the height's slope at 1, 2 and 4 px and its spectrum. The slope is what a normal map shows.
- **Steepness.** How many pixels of relief a unit of stretched height stands for is not in a stretched height map,
  and Poly Haven's maps share no physical scale (checked against their published sizes). `maps.estimate_strength`
  reads it from the photo: the relief steep enough to explain the photo's brightness changes, with one constant fitted
  on 18 exemplars that have a normal map made from their height. It is computed once per texture on a fixed sample
  region, so every region of a texture gets the same normals. `--strength` or `--normal` (a real normal map) override
  it.

## Checks

`scripts/measure/maps_check.py` scores a model on textures it never trained on:

- **height VGG/floor:** VGG distance of the generated height to the real height, over the floor (two crops of the real
  height). Also for a baseline that uses the generated colour's brightness as height, the usual trick without a
  height map.
- **colour-height r:** the correlation of brightness and height, real against generated (are the high parts the light
  ones, the dark ones, or neither?).
- **tilt:** for textures with a real normal map, the mean angle of the normals from straight up, real against
  generated (with the real map's fitted steepness, and with the estimated one).

## Results so far (3,000-step runs on 45 textures, checked on the 99 they never saw)

| | Run J | Run K |
|---|---|---|
| Height VGG/floor, median (lower is closer) | 10.8 | 11.0 |
| Better than brightness-as-height | 89 of 99 | 92 of 99 |
| Right light/dark-high/low relation (textures where it is clear) | 11 of 47 | 29 of 47 |
| Error in that relation, mean | 0.57 | 0.27 |
| Normal tilt, median (real 15.8 degrees), with the real map's steepness | 7.9 | 8.2 |
| The same, with the estimated steepness | | 9.9 |

Run K is run J plus the colour-height correlation and slope losses.

Height costs some colour fidelity at this length. Against run I (the same setup without height, both checked on this
Mac on the same 99 textures), run K's colour VGG/floor is 9.2 against 7.4 on structured textures and 13.0 against
11.3 on plain ones, with the pitch still found on 30 of 30 axes and nothing invented. The generator now shares its
capacity between two maps.

On textures it trained on, run K's fine height detail and slopes match the real maps closely (hessian: fine share
0.56 against 0.59). On unseen ones the height is often too smooth, so the normals are too flat. Denim is the clearest
case: the only denim in training has a smooth height map, so the model gives the unseen `denim_fabric_06` (a sharp
weave) almost no fine relief. More varied training textures are the fix (run L trains on all of them).

## Run L: all textures, 9,000 steps

Run L trains run K's setup on 135 textures with height maps (128 from Poly Haven, seven of the project's own),
holding out 16 more (eight with a clear pitch, eight without, eight of them with real normal maps). It ran 9,000 steps in 2.6 hours on the H100: 2,000 steps on a
14,000-step schedule, then resumed with `--reschedule` onto a 9,000-step cosine so it would finish.

On the 16 held-out textures (none of which runs I or K saw either):

| | Run I (no height) | Run K | Run L |
|---|---|---|---|
| Colour VGG/floor, median, structured / plain | 8.6 / 8.8 | | 7.7 / 6.6 |
| Mean colour error, median | 0.007 | | 0.004 |
| Pitch found (strong axes) | 10 of 10 | | 9 of 10 |
| Height VGG/floor, median | | 8.3 | 9.9 (better than K on 11 of 16) |
| Better than brightness-as-height | | | 15 of 16 |
| Right light/dark-high/low relation, clear cases | | 5 of 9 | 6 of 9 |
| Error in that relation, mean | | 0.24 | 0.18 |
| Normal tilt with the estimated steepness, median (real 15.8) | | 9.9 | 9.8 |

So the longer, wider run wins back the colour fidelity height had cost (it is now better than run I), keeps the
relief the right way up a little more often, and finds every pitch but one: `snow_04`'s weak 309 px swell. Bricks,
mortar, tiles and plank gaps are high and low in the right places in the lit renders (`runs/proto_L/maps_check.png`).

Still wrong: denim. Both denims are held out and the training fabrics have smooth height maps, so `denim_fabric_06`'s
height is blotchy (height VGG/floor 86, worse than brightness-as-height) and its normals nearly flat. A sharp-weave
fabric in training, or a fine-detail term that does not depend on the training set, is the fix.

Size and speed (`scripts/measure/spec_report.py`): the generator has 3.29 million parameters (13 MB, 6.6 MB in float16) and
the encoder 2.2 million plus the public VGG-19; the 135 training photos it replaces take 454 MB. A 1024 x 1024
region with all three maps takes 0.53 s on an Apple M6 GPU and 1.8 s on its CPU. On the shared H100 it first took 3.8 s:
profiling showed 70% of that was `build_input` interpolating the coarse noise lattices on the CPU, which another
user's job was keeping busy (load 12 to 24 on 26 cores). `build_input` now interpolates on the GPU when given a
device. On CUDA the noise is bitwise identical to the CPU's, so the output does not change; on MPS it differs by at
most 5e-7 (one value in about 116,000 of the 8-bit maps moves by one level) and is still seamless. With the box
equally busy, the H100 time fell from 3.9 to 5.1 s to 1.2 to 1.5 s (diffuse only: 0.65 to 0.8 s); the Mac's time
did not change. Repetition
at long lags is +0.20 (structured) and +0.01 (plain) against +1.00 for the tiled photo.

## From a colour photo and a normal map

Textures often come as a colour photo and a normal map, with no height map. `render_maps.py --exemplar photo.png
--normal normal.png` uses both:

1. **Height from the normal map.** `maps.height_from_normal` rebuilds the height whose slopes best match the
   normals: least squares in the Fourier domain, with the same central difference the normals are drawn with. On the
   8 held-out textures with real maps, the rebuilt height correlates 0.67 to 0.90 with the real height map. A normal
   map holds slopes, so the largest swells are the least certain part.
2. **The relief the right way up.** The colour-height correlation of the photo and the rebuilt height is compared
   with the generated one. If they clearly disagree, the generated height is flipped. Its mean and spread are also
   set to the example's.
3. **Normals as steep as the example's.** The strength is chosen so the generated normals lean as far from straight
   up, on average, as the example's (`maps.strength_for_tilt`).
4. **Optionally, `--fit-steps N`**: the texture's code is refined with the generator frozen, on colour and the
   rebuilt height, using the training losses (`texsynth.fit`).

Steps 2 to 4 give constants for the whole texture, measured on the fixed sample region, so seams stay exact
(`tests/test_normal_guide.py`).

On the 8 held-out textures with real normal maps (run L, scored against the real height and normal maps):

| | Colour photo only | + normal map | + normal map, 200 fit steps |
|---|---|---|---|
| Normal tilt off by, mean (degrees) | 8.3 | 0.6 | 0.4 |
| Relief the right way up (clear cases) | 3 of 5 | 5 of 5 | 5 of 5 |
| Colour-height correlation off by, mean | 0.27 | 0.19 | 0.11 |
| Height VGG/floor, median, against the real height map | 13.1 | 13.6 | 17.9 |
| Colour VGG/floor, median | 10.6 | 10.7 | 9.9 |

The guide (steps 1 to 3) is a clear gain at no cost: it takes about a second. It fixed the steepness and flipped the
two upside-down textures (castle brick, whitewashed brick).

Fitting the code is mixed:
- **Better:** denim (height VGG/floor 84 to 70, colour 21.5 to 11.0) and stone tiles (10.6 to 5.3). The colour
  improves on six of eight.
- **Worse:** against the real height map, on five of eight (wooden gate 15.8 to 37.3). Part of that is the target:
  the fit follows the height rebuilt from the normal map, which is not the stored height map.
- **Cost:** about 2 to 4 minutes per texture.

So `--fit-steps` defaults to 0. Scoring the generated normal map against the real one would show better whether the
fit helps.

## Open

- Normals on unseen textures typically lean 10 degrees where the real ones lean 16, unless a normal map is given.
- The steepness estimate is off by a factor of about 2 for a single texture.
- The colour-height relation is right on 29 of 47 clear cases for run K and 6 of 9 for run L, not all.
- Fine relief on textures unlike any in training (denim).
- Normals and the fine noise hash still run on the CPU (about 0.3 s of the H100's 1.3 s).
- The Unreal plugin `InfiniteTexture` (`scripts/unreal/export_unreal_texture.py`) makes its normals from this model's
  height and darkens the hollows, but does not raise the ground yet.
- The web demo (`scripts/web/export_web.py`, `pages/assets/model_height/`) has height for twelve textures only: the
  encoder does not run in the browser.
