# Next steps: how to fix the open problems

Written 2026-12-20 as a plan. Done since then: the exemplar patches, the pitch estimate, a lattice per texture, and
height. Items marked **to check** are
guesses from reading the code, to be confirmed before building on them.

The goal is one model that extends any texture. The open problems, and where each is handled below:

| Problem | Section |
|---|---|
| Bricks, tiles, planks and cobbles come out as blotches | [1](#1-a-lattice-set-per-texture) |
| Structure larger than about 40 px is lost | [2](#2-training-that-can-see-large-structure) |
| Unseen textures are 7x the floor, trained ones 1.6x | [3](#3-generalisation-to-unseen-textures) |
| Periodic grid at 4 to 8 px with the lattice | [4](#4-the-4-to-8-px-grid) |
| Slow steps, rough comparisons | [5](#5-speed) and [6](#6-measurement) |
| H100 disk is deleted on 2026-12-24 03:30 UTC | [7](#7-h100-copy-off) |
| Outside and cut faces of marble do not match | [8](#8-marble-and-cube-corners) |
| Uncommitted work, no `.gitignore`, shared files | [9](#9-repo) |
| No displacement or normals in the universal model | [10](#10-displacement-and-normals) |
| Larger ideas for "any texture" and for planks, bricks, tiles and tessellations | [11](#11-larger-ideas-any-texture-and-regular-patterns) |

## Order of work

1. Copy the models off the H100, add `.gitignore`, commit the working tree on a branch (sections 7 and 9).
2. Fixed test set, the regular-structure metric and a profile of one training step (sections 6 and 5).
3. The two cheap diagnostics: the lattice ablation (section 4) and the code fit (section 3).
4. Parametric lattice, 512 px crops and the coarse loss, compared on short paired runs (sections 1 and 2).
5. One long run that finishes before 2026-12-23, leaving a day to copy it off.
6. Outside faces from the solid (section 8). It needs no GPU, so it can run alongside.

Every model change must keep the guarantees in `CLAUDE.md`: run `python -m pytest -k "seam or noise"` after
each one.

## 1. A lattice set per texture

**What is wrong today** (`src/texsynth/noise.py`, `lattice_field`; `src/texsynth/model.py`, `Generator.gate`):

- The lattice is a bank of 14 fixed pitches (19 to 205 px). A texture's real pitch can be up to 9% away from
  the nearest one.
- The bank is 252 input channels (112 stripe, 140 brick) next to 40 noise channels. The first convolution is
  mostly lattice, which probably explains why the full 146-texture mix dilutes it.
- The gate is `2 * sigmoid(Linear(code))`, initialised near 1 for every channel. Nothing in the loss pushes
  it to choose, so it picks about the same pitches for every texture.
- Each brick row is shifted by a random amount (`roff`). Real brick alternates by half a brick and tile does
  not shift at all.

**The change:** one lattice whose shape is a few numbers per texture, in place of the bank and the gate.
(Section [11](#11-larger-ideas-any-texture-and-regular-patterns) generalises this from rows and columns to
any repeating pattern; if that is built first, it replaces the table below.)

| Parameter | Meaning | Examples |
|---|---|---|
| `pitch_x`, `pitch_y` | cell width and height in px | brick 120 x 40, tile 96 x 96, plank 600 x 70 |
| `bond` | shift of each row, as a fraction of `pitch_x` | 0 tile, 0.5 running-bond brick, 0.33 third bond |
| `jitter` | how far cell centres move at random, 0 to 1 | 0 tile and brick, 1 cobbles |
| `strength` | 0 turns the lattice off | 0 for soil, sand, bark |

Channels per pixel (about 8 instead of 252): random value of the cell, distance to the nearest border along
x and along y, position inside the cell as sin and cos on each axis, and with jitter the distance to the
second-nearest centre minus the nearest.

**Keeping it exact at any distance:**

- Hold the pitches as integers in units of 1/64 px. The cell index is `floor((64 * x + offset) / pitch)` in
  int64, as the bank does today with whole pixels.
- The row shift is `(row * bond_units) mod pitch`, also in integers.
- For jitter, hash one centre per cell, look at the 3 x 3 cells around the pixel, and compute distances from
  the pixel's offset inside its own cell (small numbers), never from absolute coordinates.
- The parameters are constant over space, so locality and the seam guarantee are unchanged. Add to
  `tests/test_noise.py`: for random parameters, a window equals the crop of a larger window, also at 10^6.

**Where the parameters come from:**

- `floor` and the hash have no useful gradient, so the pitch cannot be learned through the generator. Give
  the encoder a second small head that predicts the five numbers, trained with a direct loss against labels.
- Labels: hand-label the 42 structured textures (about 20 minutes with an image viewer and a ruler tool),
  and use `strength = 0` for the rest. This is more reliable than the estimator, which failed on
  `brick_wall_04` and `floor_tiles_08`.
- A better estimator, for textures outside the labelled set: take the edge-energy autocorrelation of the
  full 1024 px exemplar (`loss.axis_autocorr` on `loss._edge_energy`), and for each candidate pitch p score
  the comb `mean(ac[p], ac[2p], ac[3p]) - mean(ac[p/2], ac[3p/2], ac[5p/2])`. Take the best p per axis. The
  first-peak rule locks onto half-bricks and mortar width; the comb does not.
- While training the generator, feed it the label, not the head's prediction, and resize exemplar crops by a
  random factor of 0.5 to 2 with the label scaled to match. The generator then sees a continuous range of
  pitches from 42 textures. A 90 degree rotation in `Aug` swaps the x and y labels.

**Storing and using it:** save the five numbers per texture next to the code in the checkpoint
(`checkpoint.save`), and pass them through `generate_region` to `build_input`. The web demo needs the same
arithmetic in JavaScript before a lattice model can go live.

## 2. Training that can see large structure

**What is wrong today:** the renderer sees 96 px. Training patches are 248 px (`--patch 256` minus `ALIGN`)
and the correlation loss stops at 96 px (`--ac-lag 96`), so no loss can tell a 60 px brick from a 150 px
one. The layout network reaches about 700 px, but with these patches almost nothing rewards it. Judge runs D
and E with that in mind: no gain there does not show the layout idea is wrong.

**Changes, cheapest first:**

1. **Larger crops.** `--patch 512 --enc-crop 512 --ac-lag 224 --w-ac <as in the lattice run>`. A 512 px patch
   costs 4 times a 256 px one, so drop the batch to about 8, or alternate: even steps at 256 px with batch
   24, odd steps at 512 px with batch 6.
2. **VGG loss at coarse scale.** In `scripts/train/train_universal.py`, next to `l_vgg = vgg(gen, ref)`:

   ```python
   l_vgg = l_vgg + sum(vgg(F.avg_pool2d(gen, s), F.avg_pool2d(ref, s)) for s in (2, 4))
   ```

   On a 2x or 4x smaller image, VGG's features cover 2 or 4 times the area, so a 150 px brick looks to it
   like a 40 px one, which it handles.
3. **Train the layout network directly.** Add a 1 x 1 convolution from the layout output to RGB. On some
   steps, run only the layout network over 64 x 64 cells (1024 px of texture, almost free) and compare with
   the exemplar shrunk 16 times, using `multiscale_swd` (2 levels), `color_stats_loss` and `autocorr_loss`.
   The exemplars tile, so a wrap-around crop of the whole 1024 px tile is valid.
4. **If the layout network still does not help:** add a coarser stage to the renderer itself (a fourth entry
   in `--widths`, stride 8). The halo grows, the guarantees do not change.

The patchiness bands at 192 and 256 px in `loss.PATCHY_BANDS` are skipped below about 512 px crops, so
change 1 also switches those on.

## 3. Generalisation to unseen textures

**First find which part is weak.** For each held-out texture, start from the encoder's code and fit only the
code with the generator frozen, then evaluate with `eval_universal.py --code`.

- `scripts/train/fit_texture.py` needs three small changes first: read a texture from `assets/polyhaven/`
  (it uses `map_path`, which only finds `assets/materials/<name>_diff.png`), start from `enc.encode(exemplar)` instead
  of the mean code, and pass the layout noise when the model has a layout network.
- If the fitted code closes most of the gap to the trained textures (1.6x), the encoder is the weak part.
- If it does not, the generator cannot make that texture with any code, and the fix is on the generator side.

**If the encoder is weak:**

- More textures. 134 is few. `python scripts/train/fetch_polyhaven.py --count 600` takes most of Poly Haven;
  ambientCG has roughly 2,000 more CC0 materials (needs its own fetch script).
- Give the encoder scale: VGG statistics of the exemplar at 1x, 2x and 4x shrink, not only at 1x, plus
  `--enc-ac` with the longer lag from section 2.

**If the generator is weak:**

- A larger code (`embed_dim` 64 to 256).
- The random-resize augmentation from section 1 for every texture, so sizes between the training textures
  are covered.

**Either way**, the realistic route to "any texture" is: encode, then fit the code for a minute or two.
Record both numbers (encoder only, encoder plus fit) in every evaluation.

## 4. The 4 to 8 px grid

Spike 5.9 on `denmin_fabric_02` with the lattice, 1.4 without. **To check**, in this order:

1. **Is it real?** Denim is a weave. Run `repetition.lattice_spike` on the exemplar itself. If the exemplar's
   own spike is high, report generated over exemplar in `eval_universal.py`, not the raw value.
2. **Does it come from the lattice channels?** Zero them at generation time and measure again. No training:

   ```python
   from texsynth.noise import N_LATTICE
   n0 = model.cfg.noise_ch + sum(ch for _, ch in model.cfg.coarse)
   def drop(mod, args):
       z = args[0].clone(); z[:, n0:n0 + N_LATTICE] = 0
       return (z,) + args[1:]
   hook = model.register_forward_pre_hook(drop)      # hook.remove() afterwards
   ```

   Then zero one kind at a time (cell value, sin and cos, border distance) to find which carries it.
3. **Likely cause:** the lattice features are sampled once per 4 px cell (`lattice_field`, `stride=4`) with
   hard edges. Pitches such as 19, 23 and 33 px are not multiples of 4, so every border snaps to the 4 px
   grid in a repeating pattern.

**Fix if confirmed:** make each feature the average over its 4 px cell (the exact fraction of the cell on
each side of a border) instead of the value at the centre pixel, or compute the lattice per pixel and feed
it into the last stage as well. Do this as part of the new lattice in section 1.

## 5. Speed

A step is about 1 s at batch 24 for a network of a few million parameters, which is slow for an H100.
**To check:** the noise and the 252 lattice channels are built with numpy on the CPU in three Python threads
(`make_batch` in `train_universal.py`), and Python threads mostly run one at a time.

1. **Profile one step first.** Time `make_batch`, the forward and backward pass, and each loss, with
   `torch.cuda.synchronize()` before each reading. Also check `nvidia-smi` for the partner's jobs: sharing
   has slowed a run from 0.6 to 1.85 s per step before.
2. **If the CPU is the limit:** hash on the GPU. int64 multiplication in torch wraps the same way as uint64
   in numpy; a right shift by k must be followed by `& ((1 << (64 - k)) - 1)` to be a logical shift, and
   constants above 2^63 are written as their signed value. Test bit-for-bit equality with the numpy path on
   random windows, including negative coordinates. The lattice in section 1 also cuts the work by about 30x.
3. **If the GPU is the limit:**
   - `torch.autocast("cuda", dtype=torch.bfloat16)` around the generator and VGG. Keep the FFT losses and
     the sorts in float32.
   - Batch the VGG loss. `VGGSlicedLoss.forward` loops over samples and layers (120 sorts per step); take
     the same number of points per sample, stack to (N, M, C) and sort once per layer.
   - `model.to(memory_format=torch.channels_last)` and `torch.compile(model)`.
4. **Usable checkpoints from stopped runs:** keep an averaged copy of the weights
   (`torch.optim.swa_utils.AveragedModel` with `get_ema_multi_avg_fn(0.999)`) and save that as `model.pt`.
   For short tests set `--steps` to the real length, so the learning-rate schedule completes.

## 6. Measurement

1. **One fixed test set.** Write about 24 held-out names to `docs/eval_set.txt`: 8 with no regular structure,
   8 regular (brick, tile, plank, weave), 8 with large structure. Pass the same list to every run with
   `--hold-names`, and evaluate every run with the same command:

   ```bash
   python scripts/measure/eval_universal.py runs/<run>/model.pt --train 12 --out runs/<run>/eval
   ```

   The evaluation already uses fixed crops and a fixed seed; the differences between earlier comparisons came
   from different hold-out lists.
2. **A metric for regular structure.** Add to `eval_universal.py`, for exemplar and generated image at
   1024 px: the comb pitch from section 1 on each axis and the height of the comb. Report the pitch error
   `|log(pitch_gen / pitch_real)|` and the strength ratio, only for textures whose exemplar comb is clearly
   above noise. VGG distance stays as the general measure.
3. **Coarse VGG distance.** Also report the VGG distance on 2x and 4x shrunk images. It responds to
   structure size where the full-size one does not.
4. **Comparing two runs:** compare texture by texture on the same set (how many of the 24 improved), not
   two means. Use 3,000-step runs only to rank ideas, and confirm the winner at full length.

## 7. H100 copy-off

The box ends 2026-12-24 03:30 UTC and its disk is deleted. Connection details are in the README outside this
repo (`uncategorized/`). The key never goes into the repo.

```bash
rsync -av -e "ssh -i <key>" --include='*/' --include='model.pt' --include='state.pt' --include='train.log' --include='holdout.json' --include='samples_*.png' --exclude='*' ubuntu@<host>:~/checkpoints/ runs/h100/
```

- Run it now, after every finished run, and a last time on 2026-12-23.
- `state.pt` is what `--resume` needs to continue a run elsewhere; `model.pt` is enough to generate.
- `runs/` is not committed. Models worth sharing go into `models/<name>/` with a short README, as
  `models/shared_7tex` does, or onto a GitHub release if they are large.
- Only `~/texsynth-shared` and `~/checkpoints` are ours on the box. Leave the partner's folders and tmux
  sessions alone.

## 8. Marble and cube corners

The design is in [marble-splits-and-cube-corners.md](marble-splits-and-cube-corners.md) (on `origin/main`).
The steps, in order:

1. **Get a marble solid model.** Ask the partner for the checkpoint and its settings, or train one while the
   H100 lasts: `python scripts/train/train_solid.py --texture marble --steps 10000 --device gpu`.
2. **Check that veins hold together in 3D** before building on it. Render slices one voxel apart
   (`solid.solid_block`) and flip through them: veins should slide, not flicker. Render a cube with three
   faces showing. If veins flicker, give the solid a 3D input that forms sheets (warped 3D noise, with a
   vein where it crosses zero), the 3D counterpart of the 2D lattice.
3. **Outside faces from the solid.** In `scripts/render/cut_object.py` and `scripts/web/export_block.py`, build `skin`
   with `FaceSource.solid` instead of `FaceSource.planar` for marble. Check that `Piece.outer_face` places
   faces on whole voxels, so two faces read the same voxels along their shared edge. Add a test: the edge
   pixels of two neighbouring faces are equal, and so is the corner pixel of three.
4. **Colour on rough breaks.** Generate a slab as thick as the relief and read each pixel's colour at its
   break height, with linear interpolation between layers, instead of on the flat plane.
5. **Materials with no solid** (brick, wood with a grain) keep the 2D model on the outside.

`objects.py`, `slicing.py`, `solid.py` and `fracnet.py` are the partner's. Agree the changes first, or put
new code in a new module that calls theirs through one function (colour and height of the solid at a list
of 3D points).

## 9. Repo

State on 2026-12-20: local `main` is 1 commit ahead of GitHub (`24bbc31`, the encoder) and 6 behind; the
lattice, loss, encoder and layout changes are uncommitted; there is no `.gitignore`.

1. **`.gitignore` before anything else**, so `git add -A` cannot commit the 255 MB of Poly Haven images:

   ```
   assets/polyhaven/
   runs/
   .venv/
   .pytest_cache/
   .DS_Store
   *_key
   *_key.pub
   ```

2. **Commit the working tree on a branch**, after `python -m pytest` passes, as four commits: lattice
   channels and their tests; the autocorrelation loss; the encoder's autocorrelation input; the layout
   network.
3. **Catch up with GitHub:** `git fetch`, then `git rebase origin/main`. The 6 remote commits touch the
   pages, the slides, `models/shared_7tex`, one doc and one new script (`scripts/web/make_slide_images.py`), and
   none of the files changed locally, so conflicts are unlikely.
4. **Open a pull request** instead of pushing to `main`, since the repo is shared.
5. **The demo model** (`models/shared_7tex`, `pages/assets/model/`) changes only when a new model beats it
   on those 7 textures on the fixed test set. `scripts/web/export_web.py` and `pages/assets/site.js` need the
   encoder codes and, for a lattice model, the lattice arithmetic.

## 10. Displacement and normals

1. **Data:** `scripts/train/fetch_polyhaven.py` downloads only `["Diffuse"]["1k"]["png"]`. Also fetch the height
   map from the same files listing (check the key name in the JSON) as `<name>_disp.png`. The 7 original
   textures already have `disp` and `nor` maps.
2. **Model:** `out_ch = 4` (RGB and height). Normals are computed from height by `normals.py`, as the spec
   says. `scripts/train/train_maps.py` already does this for one model and is the place to copy from.
3. **Loss:** the VGG loss takes 3 channels. Keep it on RGB, and add a second VGG term on a random mix of the
   4 channels into 3 (a random 3 x 4 matrix per step, the same for generated and real). A mix only matches
   when colour and height line up, so this keeps the two maps aligned. `multiscale_swd` on the stacked 4
   channels does the same at small scale.
4. **Encoder:** it keeps reading RGB only, so a user can supply a photo with no height map. The height
   scale differs per texture: normalise each height map to unit range for training and store the scale.
5. **Check:** the map-consistency test in `CLAUDE.md`: normals from the generated height against the
   exemplar's normals, and a lit render as the light moves.

## 11. Larger ideas: any texture and regular patterns

Added 2026-12-20. Ideas, not tested. Papers are named from memory: check them before relying on details.

The two goals need different things. "Any texture" needs the model to carry more information about the
exemplar than 64 numbers. Regular patterns need a coordinate frame that the model is given.

**Why the grid has to be given.** Each output pixel depends only on nearby random noise. A function like
that can make patterns that are regular over a short distance, but not mortar lines that stay straight over
thousands of pixels. Long-range order has to come in through the inputs. So a grid input is a requirement
for bricks and tiles, and the model's job is to learn what goes inside the grid.

### 11.1 A lattice frame from two vectors

Any repeating tessellation is one unit cell repeated along two vectors `a` and `b`. Give the generator its
position `(u, v)` inside that cell and it learns the motif. This is the idea of the periodic spatial GAN
(Bergmann et al., 2017).

| Pattern | `a` (px) | `b` (px) |
|---|---|---|
| Running-bond brick, 120 x 40 | (120, 0) | (60, 40) |
| Square tile, 96 | (96, 0) | (0, 96) |
| Hexagons, pitch p | (p, 0) | (p / 2, 0.866 p) |
| Diamonds, pitch p | (p, p) | (p, -p) |
| Herringbone, basketweave | the cell that holds one full repeat (two or more bricks) | |

- **Inputs to the generator:** sin and cos of `2 pi u` and `2 pi v`, the same at twice the frequency, and
  about 8 hashed random values per cell (so each brick can differ, and a cell with several bricks has
  enough values to share out).
- **Exact at any distance:** hold `a` and `b` as integers in 1/64 px. With `X = 64 x`, `Y = 64 y` and
  `det = ax * by - ay * bx`, the numerator `by * X - bx * Y` is an int64; its floor division by `det` is the
  cell index and the remainder over `det` is `u`. The same for `v`. Vectors up to 512 px and coordinates up
  to 2^40 px stay inside int64.
- **Small irregularity:** move the position by a smooth hashed noise (one of the coarse noise levels, with
  a per-texture amplitude) before computing the cell. Lines then wander slightly, as real courses do.
- **Tests:** as for the lattice in section 1, a window equals the crop of a larger window for random
  vectors, also at 10^6.

### 11.2 Three layout types

| Type | Covers | Parameters | How |
|---|---|---|---|
| Periodic | brick, tile, hexagon, weave, herringbone | `a`, `b`, warp | section 11.1 |
| Rows with random joints | planks, ashlar stone | row height, mean length, length spread | rows of fixed height; joint k of a row sits at `(k + j) * length` with `j` hashed per row and joint |
| Random cells | cobbles, flagstones, cracked mud | density, jitter, stretch | hashed centre per grid cell, nearest and second-nearest centre among the 3 x 3 cells around |

Each type has a strength, so a texture can use one, none, or a mix. The per-row random shift in today's
brick lattice is right for planks and wrong for bricks.

### 11.3 Finding the lattice: estimate, then confirm by trying

1. Take the 2D autocorrelation of the edge energy of the full exemplar (`scripts/measure/repetition.py` has
   `autocorr` and `peaks`).
2. Build candidates from pairs of strong peaks that do not lie on one line, each reduced to its two
   shortest vectors. Keep the best five, and add "no lattice".
3. For each candidate, fit the code for about 200 steps with the generator frozen, using the average-cell
   loss below plus VGG. Keep the candidate with the lowest loss.

One estimate can lock onto a half-brick or the mortar width; a wrong candidate cannot reach a low loss.

### 11.4 Average-cell loss

Today's losses compare statistics, so nothing says where the mortar goes. With a known lattice:

1. For every pixel compute `(u, v)` and its bin in a 32 x 32 grid over the cell.
2. Average the colours per bin (`index_add_`, which passes gradients to the pixel values). The result is
   the mean cell, a 3 x 32 x 32 image. Also keep the variance per bin.
3. Do the same for the exemplar crop with its lattice.
4. The lattice gives the vectors but not where a cell starts, so the two mean cells differ by a cyclic
   shift. Find the shift once per texture by cross-correlation and store it.
5. Loss: mean absolute difference of the two mean cells, plus the same for the variances.

A rotation in `Aug` rotates the vectors too.

### 11.5 Synthetic training data

Write `scripts/make_synthetic_lattices.py`: random layout type and parameters, random mortar width and
colour, each cell filled with a crop of one of the real stochastic textures and a random tint. The lattice
of every image is known exactly. Uses:

- Train a head of the encoder to predict the lattice, to replace step 2 of section 11.3.
- Teach the generator to use the frame at every size and angle before the real structured textures.
- Measure pitch error exactly.

### 11.6 Losses built for structure

- **Autocorrelation of VGG features** (Sendik and Cohen-Or, 2017): for the relu2_1 and relu3_1 feature
  maps, the autocorrelation per channel (by FFT) up to half the map, matched between generated and real.
  `loss.autocorr_loss` does this for luminance and edges only.
- **Adversarial loss:** a small patch discriminator that also sees the code. It is what the papers on
  structured textures use, but it is more work and less stable. Last resort.

### 11.7 A feature tile instead of a vector

A vector cannot hold a motif and its layout. A small grid of features can.

- **Encoder:** a small convolutional head on the VGG relu3_1 features, pooled to T x T (T of 16 to 32) with
  16 channels. Keep the 64-number code for colour and overall style.
- **Regular textures:** resample one unit cell of the exemplar onto the T x T grid by `(u, v)` and encode
  it. The generator reads the tile at its own `(u, v)` (bilinear, wrapping) as extra input channels. The
  tile and the lattice then form one design.
- **Stochastic textures:** each 64 px cell picks a hashed offset into the tile, and neighbouring cells are
  blended with smooth weights, divided by the root of the sum of squared weights so the variance is kept
  (as `build_input` does for coarse noise).
- **Guarantees:** every lookup is a function of absolute coordinates and the hash, and the tile is constant
  per texture. Add the seam test for a model with a tile.
- **Size:** 32 x 32 x 16 is about 16,000 numbers per texture, against 3 million in a 1024 px exemplar.

### 11.8 Encode, then fit

1. Fit the code, starting from the encoder's (section 3).
2. Then fit a low-rank change to each convolution's weights (rank 4), with the generator frozen, for a
   minute or two. Store it per texture.

The weights stay constant over space, so the guarantees hold. The ceiling to measure against is a model
trained from scratch on that one texture, which already works.

### 11.9 The exemplar as memory

Place exemplar patches at hashed offsets and blend them (Heitz and Neyret, 2018, do this for stochastic
textures with no network). For regular textures, restrict the offsets to whole lattice vectors so bricks
line up. Train one small network, shared by all textures, to clean up the blends.

It replicates almost anything. The cost is that the "model" then includes the exemplar, so the size
comparison in the spec no longer favours it.

### Order to try

1. Sections 11.1 and 11.4 on the 42 structured textures with hand-labelled vectors, as a 3,000-step run
   paired against the current lattice. This is the smallest change that tests whether a given frame makes
   bricks crisp.
2. Sections 11.5 and 11.3, to stop hand-labelling.
3. Section 11.7, the feature tile.
4. Section 11.8, if unseen textures still lag.
