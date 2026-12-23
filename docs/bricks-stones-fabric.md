# Bricks, stones, fabric and artifacts (2026-12-21)

These problems came from the contact sheets of all 144 textures (run L, `scripts/contact_sheets.py`):

1. **Bricks and rocks**
   - Pavers that are one colour each (`brick_pavement_03`) come out as several blotches per paver, on straight
     rows.
   - Bricks of many colours (`brick_wall_005`, `brick_wall_006`) become brick-like noise.
   - Rocky ground sometimes turns into bricks and sometimes into thick noise.
   - Diagonal bricks and planks fail, as do large planks.
   - Basketweave patterns (`double_brick_floor`, `patterned_paving`: pairs of bricks turned 90 degrees in each square)
     become single squares.
2. **Fabric**
   - Fabric grain comes out as noise with no direction.
   - The plaits of `dirty_carpet` are missing.
   - Lines of one colour and seams are lost.
3. **Artifacts**
   - Invented bricks.
   - Things blending into each other.
   - Rocks or pine needles lying on the ground become noise in their colours instead of rocks or needles.

**Outcome.**
- **The generator is not fixed.** It has two new kinds of input that should help. A short fine-tune of run L with
  them left its output almost unchanged ("Runs M and M2"). A run with them from the start leans on them heavily, but
  it was stopped undertrained at step 1,000 ("Run N").
- **Copying patches of the photo on a hashed grid fixes most of the list.** This is the "exemplar as memory" of
  `docs/next-steps.md`, section 11.9, without its clean-up network (next section).

## Exemplar patches (`texsynth.patches`, `scripts/extend_texture.py`)

The plane is cut into rows of cells, 128 to 256 px. Each row is shifted by a hashed amount, so seams do not line up.
Each cell copies the photo, colour and height together, from a position hashed from the cell and the seed.
Neighbouring cells cross-fade over a margin, with weights that sum to one.

For a regular texture, the offset between a cell and its source is a whole lattice vector, so joints line up and
every brick or paver is a real one:
- **Finding the lattice** (`find_lattice`). The 2-D autocorrelation of the edges of the slightly blurred photo gives
  up to two vectors. They need not be axis-aligned, so diagonal parquet, rotated pavers and basketweave work too.
  - A candidate must be a local peak that fits 3.5 times across the photo.
  - The correlation must dip a third, a half and two thirds of the way to it, so ridges (grain, stripes) are not
    periods.
  - It must reach 0.75 of the best candidate, so the partial match from one course to the next in a running bond
    is not taken for a period.
  - The basis is reduced to its shortest vectors, and each reduced vector must pass the same tests. Reduction can
    turn two good vectors into one along the grain: rows of planks gave (71, 173) - (0, 167) = (71, 6), which shifted
    the rows 6 px at every seam.
  - A lone vector within 6 degrees of an axis is put on the axis. With one vector the copies are free along the rows
    and whole across them. A vector 2 degrees off would tilt the rows and shift a copy taken 800 px away by 11 px.
- **Staggered bonds** (`lattice_for`). When `pitch.lattice_params` measures a stagger, the lattice is (px, 0) and
  (bond x px, py). In the 2-D autocorrelation the stagger peak sits on the ridge of the bed joints and drifts
  along it: `whitewashed_brick` gave (51, 36) instead of (57, 37), and the copies showed half-brick joints.
  - A stagger within 0.08 of a half brick is taken as exactly half. The measurement reads half bonds a little
    low (0.45 to 0.49), and an error of 0.01 moves a copy taken ten courses away by a tenth of a brick.
  - On six staggered textures, three seeds each, the copies' edge correlation at the lattice vectors was as high
    or higher with exactly half than with the measured stagger. `red_slate_roof_tiles_01`, measured at 0.45, lost
    its stagger in the copies for some seeds.
- **Fallback.** When the 2-D search finds nothing, the axis pitches of `pitch.lattice_params` are used, doubled
  when the doubled pitch still repeats 5 times. Without a measured stagger the pattern may alternate from one cell
  to the next: a basketweave turns every square (`double_brick_floor`), and twice the pitch is a period either
  way. This also covers courses of irregular bricks (`brick_wall_005`).
- Pitches must repeat at least 5 times across the photo. A pitch of a quarter of the photo leaves only a few source
  positions, and a false one would then repeat the same few patches. So large structures (formwork panels,
  corrugated iron, a wall's planks at 256 px) are not kept across cells.
- **Without a lattice** the sources are free, and the cells copy real stones, pebbles, leaves and weave. In a
  cross-fade the higher surface wins (`height_blend`: weights times exp((height - highest) / 0.04)), as terrain
  layers blend by height. A stone then lies on top of its neighbour instead of the two showing through each other,
  as they did with Heitz and Neyret's variance-preserving blend (still available as `preserve=1`).
- **One entry point**, `patches.extend(rgb, height, seed, x0, y0, w, h)`, holds these settings. It is used by
  `scripts/extend_texture.py`, `scripts/contact_sheets.py` and `scripts/pitch_check.py` (pass `patches` in place
  of a checkpoint).

**Long lines** (`find_lines`, `layout_for`). A seam, a crack, a streak or a formwork joint that runs across the
whole photo used to end at every cell border, because each cell copies from its own place.
- **Finding them.** The luminance minus a 6 px blur is averaged down each column (and along each row). A line is a
  column that stands 6 robust deviations out, and still shows, at half that, in three of the photo's four quarters,
  so a single spot does not count. Weaker peaks within 18 px of a found line are its blur's side lobes.
- **Lines the lattice already lines up are left alone.** With two lattice vectors (bricks, tiles), nothing changes.
  With one vector along an axis (rows of planks), only lines along the other axis can be new.
- **Evenly spaced lines** that repeat at least 5 times become a lattice vector across them, so the copies keep
  their spacing: tile grout every 128 px (`terrazzo_tiles`) or 171 px (`mixed_stone_tiles`).
- **Other lines are kept whole with strips.** For vertical lines the cells form columns, shifted up and down; for
  horizontal ones, rows shifted sideways; for both, a plain grid. A column whose shared source holds a line copies
  from that same x in every cell, so the line runs through the column without a break. Every other cell picks its
  own source, among those that hold no line, so no line is cut short. Lines then come about as often as in the
  photo, and the rest keeps its variety. A first try that shared the source in every column stacked the small
  cracks of `asphalt_02` down the columns.
- **Effect.** 34 of the 144 textures get strips. The seams of `denim_fabric`, the strips of `concrete`, the main
  crack of `asphalt_02`, the streaks of `bitumen`, the grout of `granite_tile_03`, the formwork of
  `concrete_wall_008`, the lanes of `running_track`, the tracks of `snow_04` and the crossbars of `wooden_gate` and
  `rough_pine_door` now run unbroken. Courses of irregular bricks also line up better (`brick_wall_04`,
  `random_bricks_thick`, `cobblestone_floor_02`).
- **Not kept: the spacing of lines that repeat fewer than 5 times** (formwork panels and wall boards at 256 px).
  The lines are whole but their spacing is random, which the held-out check counts as a wrong pitch.
- **Rare lines are rare.** The one big crack of `asphalt_02` shows in about one column in six, as in the photo, so
  a 1,500 px view may not have it.

**Uneven light.** The colour's slowest swells (blur of half a cell) are removed before copying. Copies from the
bright and the dark side of a photo otherwise show as blocks (`running_track`).

**Height.** It is copied with the colour, with its slow swells removed (`flatten_height`, blur of a quarter of a
cell). Otherwise every patch sits at its own level and the normals draw a ridge at every seam. With a photo alone,
`extend_texture.py` uses the photo's brightness as a rough stand-in. With `--normal` it recovers the height from the
normal map and leans the normals as much as the given map does on average (15.5 degrees given, 14.1 generated, on
`brick_wall_006`).

**Guarantees.** Each pixel depends only on its position and on the hashed choices of at most four cells. 34 tests in
`tests/test_patches.py` check that:
- overlapping regions agree exactly, at 0 and at 2^40
- the output is deterministic
- the weights sum to one
- a periodic exemplar continues exactly
- the running-bond lattice is found, with a stagger near half a brick taken as exactly half
- long lines are found, but not short marks or noise, and evenly spaced ones become a lattice
- with strips, the seams, determinism and far offsets still hold, and a line is never cut short (and was before)
- noise gets no lattice
- planks get only their row spacing
- the height blend keeps all of the above and lets the higher patch win

A 2048 x 2048 region takes 1.5 s on the CPU.

**Results** (`scripts/contact_sheets.py models/universal_height/model.pt patches`, on all 144 textures):

| Problem | Patches |
|---|---|
| One colour per wavy paver (`brick_pavement_03`) | Fixed: real pavers, lined up; some look half-light at seams |
| Multicoloured bricks (`brick_wall_005`, `brick_wall_006`) | Fixed: real bricks, courses lined up |
| Rocky ground turning into bricks or noise | Fixed: real rocks |
| Diagonal bricks and planks (`diagonal_parquet`) | Fixed: lattice found along the diagonals |
| Basketweave (`patterned_paving`) | Fixed: exact |
| Basketweave (`double_brick_floor`) | Fixed: squares and their turns line up |
| Large planks (`brown_planks_04`) | Real planks, rows lined up (a joint can jog 1 to 2 px) |
| Fabric grain, plaits | Kept |
| One long line, crack or seam (`denim_fabric`, `asphalt_02`, `concrete_wall_008`) | Fixed: kept whole along its length |
| Invented bricks | None: nothing is drawn that is not in the photo |
| Blending | Only in the cross-fades. Free copies blend by height, so stones overlap rather than show through |
| Rocks and needles on the ground | Real ones, copied |

**Measured** with `scripts/pitch_check.py models/universal_height/model.pt patches --vgg --color-match`, on 55
textures with a pitch and 8 without, held-out and training alike:

| Check | Run L | Patches |
|---|---|---|
| Colour VGG distance / floor, median, textures with a pitch | 4.3 to 4.8 | 1.0 to 1.1 |
| Colour VGG distance / floor, median, plain textures | 5.9 to 7.4 | 1.6 to 1.8 |
| Mean colour error | 0.004 | 0.002 |
| Pitch reproduced (of 64 axes) | 58, none wrong | 48, 6 wrong (49, 2 wrong before long lines) |
| Invented structure on plain axes (of 16) | 0 | 0 |

- **Closeness.** The floor is two crops of the photo itself, so the patches are about as close to the photo as the
  photo is to itself. The score uses random projections; the ranges are over three runs.
- **Lost pitches.**
  - The large ones, 150 to 310 px, left out by the 5-repeat rule: formwork, corrugated iron, wall panels, the
    carpet, the running track's lanes and the tiles of `roof_09` (where a third of the pitch is found instead).
  - Since long lines are kept whole, `concrete_wall_008` (both axes), `japanese_wooden_wall`, `metal_plate_02` and
    `roof_09`'s courses count as wrong instead of missing or right: their lines run unbroken, at random spacing.
    `wooden_gate` is now right: its crossbars are no longer cut.
  - `pavement_06`'s x pitch, where the 2-D lattice disagrees with the 1-D one.
- **No invented structure** on plain textures, so the cell grid does not show up as a repeat.

**Costs.**
- The photo is part of the "model": about 4 MB for 1024 x 1024 colour and height. The spec's size comparison no
  longer favours it.
- Real content repeats. A distinctive feature, such as the one big white rock of `rocks_ground_03`, can come back
  in another cell. The texture is not periodic, though.
- Seams can show where the cross-fade mixes unrelated patches.
- Not wired into the web demo or the Unreal plugin.

**Next.** Section 11.9 adds one small network, shared by all textures, trained to clean up the cross-fades. Another
option is to feed the copied patches to the generator as an input, so it learns to keep their shapes.

## Why

The generator turns hashed noise into a texture with a stack of small convolutions, steered by one code per texture.
Its inputs had:
- smooth noise at several sizes
- white noise
- for textures with a detected pitch, a straight lattice of joints with one random value per cell

Nothing in that input has the shape of a stone, a paver or a strand. A stack of 3 x 3 convolutions over smooth noise
makes rounded blotches, and nothing gives it sharp borders between neighbours of different colours. Fine detail had
no direction: every input was the same in every direction. So the network fell back on blotches. Where a lattice was
detected it drew straight bricks, even under irregular stones.

The invented bricks on rocky ground do not come from the pitch estimator. None of `rocky_terrain`, `rocks_ground_03`,
`rocks_ground_06`, `gravel_stones`, `ganges_river_pebbles`, `flower_scattered_gravel` or `mossy_rock` gets a lattice.
The model draws them from the texture's code alone.

## What changed

- **Stone cells** (`noise.cell_field`, `--cells 16,32,64,128`). A Voronoi diagram of hashed points, at four sizes. Each
  pixel belongs to the cell of its nearest point. The channels are:
  - the cell's two random values: one colour per stone, paver or pebble
  - the distance to the cell's point: a dome per stone, for shading
  - the distance to the cell's border: sharp joints between neighbours

  They are fed at stage 0 and, as value and border, at both finer stages. Points are integers in half-pixel units and
  squared distances are exact integers, so the cells are exact at any distance and regions still meet without seams.
  Tests: `tests/test_cells_streaks.py`.
- **Streaks** (`noise.streak_field`, `--streaks`). Values that stay constant along 8 directions, at the 2 px and
  1 px stages. Each direction gives:
  - one channel per whole line: grain, twill, combed or brushed surfaces, lines of one colour
  - one channel per 16-cell segment: short strokes such as straw, needles and fibres
- **Starting from a trained model** (`train_universal.py --init-from`, `checkpoint.expand_state`). A model with new
  inputs starts from a trained model's weights. The new inputs' weights start at zero, so it computes exactly what
  the old model did, or at random with `--init-new-scale`.
- **Comparing models** (`scripts/contact_sheets.py`). It now takes several models and `--names`, and puts their
  generated colour and normals side by side for chosen textures.

## Runs M and M2

Both start from run L, with the same textures and the same 16 held-out ones, adding stone cells at 16, 32, 64 and
128 px and streaks. The shared H100 was busy with another user's two jobs, so both are short fine-tunes at batch 8 on
320 px patches, about 1.7 s per step.

**Run M** started the new inputs' weights at zero, so it began exactly at L. At step 1,000 it still looked like L on
every problem texture:
- The new inputs' weights had grown to only 3 to 9% of the old inputs'. Mean weight norm per input: 0.10 against 2.95
  at stage 0, then 0.10 against 1.17 and 0.07 against 1.17 at the later stages.
- The old weights had moved 4 to 6%.

The losses only compare feature statistics with unrelated crops of the photo, so nothing pulls hard toward a new kind
of input. A converged network keeps doing what it did. M was stopped there.

**Run M2** started the new inputs' weights at random, at 0.4 of the old inputs' size (`--init-new-scale 0.4`):
- Steps 1 to 500 ran at learning rate 1.5e-4.
- It then resumed on a 1,400-step schedule, from 1.1e-4 annealed to zero.
- The new weights stayed at 37 to 40% of the old ones'.

Even so, M2 changed little:

| Check | Run L | Run M2 |
|---|---|---|
| Colour VGG distance / floor, median, 55 textures with a pitch | 4.8 | 4.6 |
| Colour VGG distance / floor, median, 8 plain textures | 6.6 | 7.1 |
| Mean colour error | 0.004 | 0.003 |
| Pitch reproduced (of 64 axes) | 53 | 53 |
| Invented structure on plain axes (of 16) | 0 | 0 |

- **Layout.** The 24 named problem textures keep run L's layout. The generated colour differs from L's by 2 to 12
  levels (of 255) on average.
- **Use of the new inputs.** Cutting them out of M2 changes its output by 2.4 to 6.3 levels. It uses them for fine
  detail, not for where stones, pavers or strands go.
- **Measurement.** Both models were measured the same way, with the pitch rule below still active, so they compare
  with each other but not with earlier notes.

M2 is not adopted. `models/universal_height` stays run L. M2 is in `runs/proto_M2/` (not committed).

To find out whether stone cells and streaks help, the layout has to be learned with them: train with them from the
start, or much longer than 1,400 steps. A loss that rewards structure, not only feature statistics, may also be
needed.

## Run N

Run N trained from scratch with stone cells and streaks, on the same data and held-out textures as L. It used
batch 8, 320 px patches and a 2,400-step schedule.
- **Stopped at step 1,000.** Another user's jobs slowed the shared H100 to 3 s per step (load average 82 on 26
  cores), so the run could not finish in the session.
- **To resume:** its state is in `~/checkpoints/proto_N/state.pt` on the H100 (wiped 2026-12-24), and
  `run_proto.sh N` resumes it. The step-1,000 model is in `runs/proto_N/model_step1000.pt` (not committed).

What it showed:
- **It uses the new inputs.** Their weights are as large as the old inputs' (96 to 102%). Cutting them changes
  the output by 11 to 25 levels of 255; for M2 it was 2 to 6.
- **It is undertrained at step 1,000.** The output is grainy, with cell-shaped blotches, and worse than run L on
  every one of the 24 named textures.
- **Open question.** Whether a fully trained model with these inputs beats L needs the whole run, several hours on
  this box.

## Runs O and O2: the universal model on the seven original textures

On the seven original textures (osb, pine, dark rock, marble, desert sand, soil, carved layers), run L was 2 to 7
times worse than the specialized `models/shared_7tex` model. That model was trained on these seven only. The cause
is training, not the encoder: L's stored codes and its codes from the photo score about the same. In L's training
the seven are 7 of 135 textures, about 5% of samples, with no 512 px stage.

Two fine-tunes from L on the H100, each 3,000 steps at learning rate 1e-4, with all 135 textures still in training:
- **Run O:** half of every batch from the seven (`--focus`, `--focus-frac 0.5`), rescaling on half the samples
  (`--rescale-p 0.5`), batch 16, 384 px crops.
- **Run O2:** from O, at batch 12 with 512 px crops (the size `shared_7tex` ended on) and rescaling on 30% of samples.
  `desert_sand`'s false lattice (pitches 265 and 256 px) is cleared with `--no-lattice`.

VGG distance to the photo over the floor (the photo against itself, shifted), mean of 4 crops, stored code. Lower is
better:

| Texture | Specialized | L | O | O2 |
|---|---|---|---|---|
| osb | 5.44 | 12.59 | 5.39 | **4.36** |
| pine | 0.80 | 1.93 | 1.55 | 1.34 |
| dark_rock | 1.78 | 3.01 | 1.83 | **1.64** |
| marble | 3.75 | 13.38 | 7.32 | 5.79 |
| desert_sand | 0.89 | 6.20 | 4.80 | 5.42 |
| soil | 0.39 | 0.91 | 0.68 | 0.42 |
| carved_layer_stack | 0.71 | 1.95 | 1.39 | 1.18 |
| median | 0.89 | 3.01 | 1.83 | 1.64 |

**This score misleads.** By it O2 matches the specialized model on osb, dark rock and soil, but it does not look
like it: osb has round flakes, not long strands, and marble and dark rock have light patches, not cracks. The score
uses the VGG statistics the models are trained to match, so a model can match them and still look wrong. (The
vertical lines in O2's sand in the first sheets were a bug in the comparison script, which drew every model with
run L's false sand lattice.)

`scripts/realism_check.py` shares nothing with the training losses. Per texture and model, it trains a small CNN
from scratch to tell crops of the photo from crops of the output: trained on the top halves, tested on the bottom
halves, at full size and at 1/4 size, with no flips or colour changes. Detectability = 2 x (accuracy - 0.5): 0 means
the CNN can't tell them apart. The control is the photo's left half against its right half. Mean of 2 seeds:

| Texture | Control | Specialized | L | O2 | O2 + 1,500 steps (no patch loss / patch loss 0.1 / 1.0) |
|---|---|---|---|---|---|
| osb | 0.30 | 0.89 | 0.97 | 0.98 | 0.98 / 0.97 / 0.98 |
| pine | 0.07 | 0.48 | 0.22 | 0.42 | 0.39 / 0.35 / 0.32 |
| dark_rock | 0.06 | 0.52 | 0.72 | 0.68 | 0.64 / 0.66 / 0.60 |
| marble | 0.00 | 0.89 | 0.91 | 0.99 | 1.00 / 0.99 / 0.99 |
| desert_sand | 0.15 | 0.80 | 1.00 | 0.99 | — |
| soil | 0.47 | 0.75 | 0.97 | 0.94 | 0.93 / 0.96 / 0.96 |
| carved_layer_stack | 0.10 | 0.66 | 0.92 | 0.83 | 0.86 / 0.87 / 0.73 |
| mean | 0.17 | 0.71 | 0.82 | 0.83 | 0.83 / 0.83 / 0.80 |

This agrees with the eye: fine-tuning did not make the universal model more realistic. What was tried, all from O2:
- **The whitened patch loss of `train.py`** (`--w-patch`, now in `train_universal.py`). At the specialized model's
  weight, 0.02, it is about 0.0007 of a loss near 0.8, so it can't be what makes that model sharp. At weights 0.1
  and 1.0 it changed little.
- **Training on the seven only (1,500 steps) or on marble only (600 steps).** Marble stayed at 0.92 and 0.99.
- **Marble only, without rescaling, the height losses, the autocorrelation loss or colour changes (600 steps
  each).** All five marbles look the same: polygon cells with dark outlines and white blotches in columns. A short
  fine-tune at learning rate 1e-4 moves colour and statistics but not the shapes, which run L's training set.
- **The encoder is not the cause.** Its code for a texture turned 90 degrees, or shown at half or twice the size, is
  as far from the original's as another texture's code is, so training targets are not mixed up.

From scratch, on the seven only, 3,000 steps each at batch 8 and 256 px: F1 is the universal recipe; F2 drops height,
rescaling, colour changes, the autocorrelation loss and turns of oriented textures (new `--rotate`); F3 also uses the
specialized noise levels (4, 16, 64, 256 px); F4 adds the patch loss for the colour-statistics loss. Fref is
`train.py`, the specialized model's own script, for the same 3,000 steps. None of them, Fref included, has cracks yet.
Marble's white blotches are strongest in F1 and nearly gone in F3 and F4. So at equal steps the universal recipe is
not worse than the specialized one. The specialized model's look comes from its long schedule: 8,500 steps at batch
12 to 32 on seven textures, ending at 512 px crops. That is about 30 times more training per texture than run L,
which spread 11,000 steps at batch 16 over 135 textures.

On the 16 held-out textures (`pitch_check.py`), nothing got worse:

| Check | L | O | O2 |
|---|---|---|---|
| Pitch found / missing / wrong of 64 | 58 / 6 / 0 | 59 / 5 / 0 | 59 / 5 / 0 |
| Invented on plain textures | 0/16 | 0/16 | 0/16 |
| VGG/floor, structured, vs L in the same run | — | 4.1 vs 4.4 | 4.4 vs 4.7 |
| VGG/floor, plain, vs L in the same run | — | 7.1 vs 6.6 | 5.3 vs 7.1 |

The models are in `runs/proto_O/model.pt` and `runs/proto_O2/model.pt` (not committed), and on the H100 in
`~/checkpoints/proto_O` and `proto_O2` until 2026-12-24.

## Short tests for the long run: white spots and cracks

Every model from the universal recipe has light patches ("white spots") in marble and dark rock, and no thin
cracks. Measured as the share of pixels brighter than the photo's top 1%, and how many of them fall in 9 x 9 clumps:

| Marble | Bright pixels | In clumps |
|---|---|---|
| Photo | 0.99% | 0.03% |
| Specialized (8,500 steps) | 0.77% | 0.00% |
| O2 (run L + fine-tunes) | 7.74% | 3.78% |
| G0: long-run recipe, from scratch on the seven, 3,000 steps | 5.19% | 0.96% |
| G1: G0 without height losses | 4.14% | 0.09% |
| G2: G0 without rescaling and colour changes | 8.83% | 2.79% |
| H5: G0 + VGG loss on 2x enlarged crops, weight 3 | 5.26% | 1.34% |
| H6: same at 4x, weight 3 | 5.84% | 2.33% |
| **H7: same at 2x, weight 10** | **1.25%** | **0.00%** |

All tests are from scratch on the seven originals, 3,000 steps at batch 8 and 256 px. What they showed:
- **More training alone does not remove the spots.** O2 had about 15,000 steps and is the worst.
- **The colour-height coupling adds clumps** (G1 against G0). Marble's height map is big bright facets, and the
  correlation and joint colour+height losses paint them into the colour. Dropping the height losses would leave the
  height channel, and so the normal maps, untrained; `--w-hjoint` and `--w-hcorr` can loosen the coupling instead.
- **The zoom loss (`--w-zoom`, `--zoom-factor`) fixes both.** It runs the VGG loss again on crops enlarged 2x, so a
  1-2 px crack is 2-4 px wide to VGG and counts in the loss. At weight 10 (H7), marble has dark crack lines and
  broken facets with no white spots, dark rock has curving cracks and shadowed ledges, and sand has dark ripple
  shadows. At weight 1 or 3 it helps less; 4x is worse than 2x. It costs about 1.3 times the time per step.
- **Larger crops add little.** H5 continued for 1,000 steps at 512 px (H5L) looks the same.
- **Cell and streak inputs (`--cells`, `--streaks`) hurt.** They give flat polygon mosaics and a knit-like grid.
- **The specialized model's own script, `train.py`, at 3,000 steps** (Fref) looks like G0: spots, no cracks.
- **Repeating textures don't suffer.** On the 42 brick, plank and tile textures of `run_proto.sh`, 1,000 steps
  from scratch: pitch reproduced on 40 of 40 axes with the zoom loss at weight 10, 38 of 40 without, none invented
  on plain textures. Roof tiles and paving look alike in both, a little crisper with it.
- **Loosening the colour-height coupling did not help with the zoom loss** (H8: `--w-hcorr 0 --w-hjoint 0` with
  zoom weight 3): 2.75% of marble's pixels in bright clumps against 1.34% coupled. The coupling stays.
- **Height is still blobbier than the photos'**, which are large smooth facets with crack lines; with the zoom loss
  the facet edges are sharper.

The long run (`start_U.sh` on the H100) uses the G0 recipe with `--w-zoom 10`, the five labels cleared, and stages
of 18,000 steps at batch 24 and 256 px, 4,000 at batch 16 and 384 px, and 2,500 at batch 12 and 512 px, about 7.4
hours on an idle H100. It was started on 2026-12-22, ran at 1.7 to 3.7 s per step on the shared GPU, and was cut to
1,500 steps of the first stage to finish that evening (see below).

False lattice labels on training textures, cleared with `--no-lattice` for the long run: `desert_sand` (265 x 256 px,
the grid misses the ripples), `dirty_carpet` (264 x 254 px, half the real stripe period, two repeats in the photo),
`denim_fabric` (one seam), `running_track` (one lane line), `bitumen` (irregular roller streaks). The other 12
labels whose brightness barely repeats are real: plank and veneer strips, parquet, bricks, cobblestones, formwork,
metal panels, a climbing wall's bolt grid and snow tracks.

## Tests a to c: inputs and a loss for long, thin and directional shapes (2026-12-22)

H7 still draws short flakes for osb's strands, wavy blotches for pine's grain, short broken ripples for sand and
loose outlines for carved_layer_stack's nested layers. All four are long, thin or directional shapes, and the
network had only noise that is the same in every direction, inside a 96 px view. Three fixes, each tested from
scratch on the seven with the H7 recipe. All runs were cut short to finish by 21:30 Pacific: a and b got 2,000
steps, c 1,400, against H7's 3,000.

- **a. Directional noise** (`--flow-dir`, `texsynth/flow.py`). Each photo's main direction and stretch come from the
  ellipse of its autocorrelation (pine 0 degrees, stretch 5; desert_sand 93 degrees, stretch 6; soil none; the
  others 1.4 to 1.8). The coarse noise levels are stretched to match, on a lattice whose coordinates are integer
  linear maps of the pixel position, so it stays exact at any distance; with no stretch it equals the old noise
  bit for bit. The direction follows the training's 90 degree turns and flips.
- **b. Smooth lines and contour bands** (`--flow`, switched on per texture with `--flow-lines`, `--flow-bands`). Lines
  where a smooth noise crosses zero (distance to the line from the noise and its slope, two sizes), and bands from
  the sine and cosine of a smooth noise, at stage 0 and at the 2 px and 1 px stages. Lines for marble and
  dark_rock, bands for carved_layer_stack and pine. Tested without direction, to see their effect alone.
- **c. Detector loss** (`--w-adv 0.1`, `texsynth/adversarial.py`). Patch discriminators at full, 1/2 and 1/4 size that
  also see the texture code, trained alongside the generator with the logistic loss and an R1 penalty. The first
  try (C1) had the penalty on the sum over the score map, about 1,000 times too strong: the detector stayed at 50%
  accuracy for 900 steps and was discarded. With the penalty on each crop's mean score (C2) it tells photo from
  generated 70-90% of the time throughout.

New tests: `tests/test_flow.py` (crops of larger windows, seams and determinism at offsets up to 2^50, the identity
case, the direction under turns and flips, the inputs reaching the output) and `tests/test_adversarial.py`.

Detectability from `scripts/realism_check.py` (0 = the detector can't tell the photo from the render, 1 = always can;
mean of scales 1 and 4 and two seeds), all on the H100. The specialized model scores 0.78 here against 0.71 on the
Mac: the detector trains a little differently on each machine, so only numbers from one machine compare.

| Texture | control | specialized (8,500 steps) | H7 (3,000) | a: direction (2,000) | b: lines, bands (2,000) | c: detector (1,400) | U: all textures (1,500) |
|---|---|---|---|---|---|---|---|
| osb | 0.30 | 0.87 | 0.97 | 0.97 | 0.96 | 0.98 | 0.93 |
| pine | 0.07 | 0.54 | **0.28** | 0.57 | 0.55 | 0.50 | 0.84 |
| dark_rock | 0.05 | 0.70 | 0.71 | 0.92 | **0.69** | 0.90 | 0.76 |
| marble | 0.00 | **0.89** | 0.93 | 0.93 | 0.99 | 0.99 | 0.98 |
| desert_sand | 0.16 | **0.81** | 0.99 | 0.96 | 1.00 | 1.00 | 1.00 |
| soil | 0.45 | **0.76** | 0.95 | 0.92 | 0.95 | 0.91 | 0.96 |
| carved_layer_stack | 0.14 | 0.86 | 0.94 | 0.91 | 0.95 | **0.79** | 0.97 |
| mean | 0.17 | **0.78** | 0.82 | 0.88 | 0.87 | 0.87 | 0.92 |

(control: the photo's left half against its right half.)

![tests a to c](../runs/originals/flow_tests.jpg) (not committed: `runs/` is local; columns: photo, specialized,
H7, a, b, c, U)

What the sheet and the scores show:
- **a helps sand clearly**: long, full-height vertical ripples, much closer to the photo than H7's short broken
  ones. Pine keeps its horizontal grain, about as H7. At 2,000 steps its marble, dark rock and osb are no better
  than H7, and dark rock is worse.
- **b does not help at this length**: the bands make pine wavier and give carved_layer_stack no nested bands; the
  lines give marble no more cracks.
- **c brings white flecks back into marble and bright streaks into sand.** The detector is strong (70-90%) and at
  weight 0.1 it pushes towards high-contrast detail rather than towards the right shapes.
- **c is the only model to beat the specialized one on carved_layer_stack (0.79 against 0.86)**, and H7 beats it
  on pine (0.28 against 0.54); everywhere else the specialized model is still the hardest to tell apart.
- **The score and the eye disagree on sand**: a's ripples look much more like the photo, but every model scores
  0.96 to 1.00 there. Judge sand by eye.
- **None of the three reaches the specialized model's mean (0.78) yet**: a 0.88, b 0.87, c 0.87, H7 0.82, all from
  shorter runs than H7's.

Run U (all 135 textures, 16 held out) was also cut to 1,500 steps, so it is a first check, not the planned long
run. Pitch check on the 16 held-out textures: 59 of 64 pitches found, 5 missing, none wrong, no structure
invented on the 12 plain axes (run L under the same check: 58, 6, 0, 0), so the repeating textures lost nothing. Its renders of the seven look like the early H7 runs:
white flecks in marble, bright streaks in sand.

### Why the renders look bumpy

Seen on the sheets: the renders are too bumpy and noisy, cracks in the stones come out as raised bumps on the base
stone, and pine, a smooth polished board, comes out bumpy. Close up (`runs/originals/bumps_closeup.jpg`), the
universal models paint soft lit dents, a light streak beside a dark one as if a bumpy surface were lit from the
side, where the pine photo has flat colour with fine straight grain lines, dark knots and board seams, and where the
marble photo has thin dark crack lines they draw raised slabs with shaded edges. The specialized model draws
neither.

First suspect, measured: `train_universal.py` stretches each height map so its 1-99% band fills 0 to 1
(`data.stretch_to_unit`). Pine's band is 0.9% of the full height scale, so its height is magnified 117 times;
osb's 34 times, marble's 5, the rest 1.2 to 2.2. The scanner noise of a flat board becomes deep relief, and the
losses that tie colour to height could paint it into the colour. `--height-scale real` now keeps each map's true
range (centred at 0.5), and `--couple-min-relief 0.1` applies the colour-height terms only to textures with real
relief (not pine or osb).

But the height is not the cause of the dents. The same dents appear with no height channel at all, in G1 (the
universal recipe without height) and in Fref (the specialized model's own script, colour only), both at 3,000 steps
(`runs/originals/bumps_cause.jpg`), and E2 (real relief, no coupling for flat textures) still has them at 1,000
steps. They are what all these networks draw early in training. The specialized model lost them over a far longer
schedule, about 9 times more training per texture: 5,000 steps at batch 32, then fine-tunes on 384 and 512 px
crops. Simple statistics do not see the difference: `scripts/bump_check.py` measures the fine (1 px) and mid (2-8 px)
detail and how line-like it is, and every model is within 0.8 to 1.1 of its photo on all three.

### Round E: direction, real relief and a longer schedule (2026-12-22 night)

The other user's jobs held 46 GB of the GPU, so only two runs fit at once. Both from scratch on the seven with the
H7 recipe plus `--flow-dir --height-scale real --couple-min-relief 0.1`: E2 with the zoom loss at weight 10, E3 at
weight 3. Realism at 3,000 steps (same window and machine as the table above):

| Texture | specialized | H7 | E2 (zoom 10) | E3 (zoom 3) |
|---|---|---|---|---|
| osb | **0.87** | 0.97 | 0.88 | 0.99 |
| pine | 0.54 | 0.28 | 0.70 | 0.40 |
| dark_rock | 0.70 | 0.71 | 0.82 | **0.55** |
| marble | **0.89** | 0.93 | 0.93 | 0.97 |
| desert_sand | **0.81** | 0.99 | 0.90 | 0.98 |
| soil | **0.76** | 0.95 | 0.91 | 0.93 |
| carved_layer_stack | 0.86 | 0.94 | 0.91 | **0.75** |
| mean | **0.78** | 0.82 | 0.86 | 0.80 |

By eye (`runs/originals/E23_3k.jpg`): sand has long vertical ripples in both (the direction input); pine's marks
run straight along the grain but are still dark smears, not fine grain lines and seams; E3's marble has the white
flecks back, so the zoom weight of 10 is what keeps them away. E3 beats the specialized model on dark rock, pine and
carved layers and loses on marble and osb.

From 3,000 to 6,000 steps the dents barely changed (`runs/originals/E23_6k_closeup.jpg`), so E3 was stopped and
its slot used for T1, T2 and T3, all 3,000 steps from scratch. T1: E2's recipe without the rescaling augmentation
(which shows the photo at up to 2x, a blurred target) and turning only the textures without a direction, as the
specialized model was trained; osb's direction is switched off (its 1.46 stretch is spurious: the strands lie every
way, and the stretched noise lined all its flakes up). T2: T1 without the white-noise inputs at the 2 px and 1 px
stages (`--noise-stages 0`). T3: T1 with the detector loss at 0.03. E2 went on to 9,000 steps and then 1,200 steps
on 384 px crops (E2x).

| Texture | specialized | H7 (3,000) | E2 (9,000) | E2x (+1,200 at 384 px) | T1 | T2 | T3 |
|---|---|---|---|---|---|---|---|
| osb | **0.87** | 0.97 | 0.94 | 0.91 | 0.94 | 0.99 | 0.89 |
| pine | 0.54 | **0.28** | 0.59 | 0.63 | 0.53 | 0.55 | 0.63 |
| dark_rock | 0.70 | 0.71 | 0.77 | 0.82 | 0.69 | 0.88 | **0.66** |
| marble | 0.89 | 0.93 | 0.98 | 0.97 | 0.91 | 0.91 | **0.80** |
| desert_sand | 0.81 | 0.99 | 0.96 | 0.93 | 0.87 | **0.78** | 0.91 |
| soil | **0.76** | 0.95 | 0.92 | 0.92 | 0.96 | 0.91 | 0.97 |
| carved_layer_stack | 0.86 | 0.94 | 0.77 | **0.66** | 0.86 | 0.85 | 0.89 |
| mean | **0.78** | 0.82 | 0.85 | 0.83 | 0.82 | 0.84 | 0.82 |

By eye (`runs/originals/night_closeup.jpg`, `runs/originals/night_E2_T1.jpg`):
- **The long schedule draws cracks.** At 9,000 steps, and after the 384 px stage, E2's marble has thin dark crack lines
  crossing the surface, much nearer the photo than H7's raised slabs. The realism score does not see it (0.97-0.98).
- **T1 is the best of the 3,000-step runs**: the best sand of any universal model (0.87) and thin cracks in dark
  rock (0.69, level with the specialized model), mean 0.82. Turning off the rescaling and the turns of directional
  textures cost nothing and helped sand and rock.
- **Pine is still the clear failure**: dark lens-shaped smears along the grain instead of fine grain lines, round
  knots and board seams, in every run.
- **Without the fine white-noise inputs (T2) pine is the smoothest yet**, long even grain lines close to a polished
  board, and sand scores best of all models (0.78, the specialized model 0.81); but marble gets white smeared
  streaks and osb triangular flakes (0.99). The fine noise is needed for the stones and hurts the polished wood: it
  should be switched per texture, like the line and band inputs.
- **The gentle detector (T3, weight 0.03) gives the best marble and dark rock scores of any model** (0.80 and 0.66,
  the specialized model 0.89 and 0.70), though by eye marble has some white flecks again.
- **No model reaches the specialized model's mean of 0.78.** The best universal recipes score 0.82 (H7, T1, T3), each
  winning some textures: H7 pine, T2 sand, T3 marble and dark rock, E2x carved layers. The specialized model still
  wins osb and soil.

Next, in order: (1) the T1 recipe with fine noise switched per texture (off for pine) and the detector at 0.03, on
the long schedule (9,000 steps, then 384 px), which drew the cleanest cracks; (2) the same in the universal run with
all textures, checked with `pitch_check.py` on the held-out bricks; (3) for pine, its board seams (a real one-axis
lattice) never show: check what its lattice label gives the network.


## Tried and reverted: dropping pitches with no visible repeat

A pitch that repeats fewer than 5 times across the photo had to repeat in brightness as well (autocorrelation at
least 0.15), or it was dropped. This was aimed at grids invented on carpet, denim and sand. Of 151 labels it dropped 9.

Rendering run L with and without it showed real structure lost:
- the formwork joints of `concrete_wall_008`, visible in the photo and in L's output
- the seam line of `denim_fabric`
- probably also the planks of `pine` and the panel seams of `metal_plate_02` and `t_concrete_wall_002`

Thin joints on a flat surface barely change the brightness, so brightness can't tell them from noise. Those lines,
seams and planks are things the list above says are already missing, so the rule was reverted.

## Still open

For the generator (the network), all of the original list is still open:
- **Training with the new inputs from the start, to the end.** Run N leans on them but stopped at step 1,000.
- **Diagonal bricks and planks.** The generator's lattice is axis-aligned. The patches' `find_lattice` already finds
  diagonal vectors. The generator would need a lattice from two vectors, exact at any distance with integer cross
  products.
- **Basketweave and other layouts** where the joint inside each cell turns from cell to cell. This needs a layout type
  in the lattice parameters.
- **Objects lying on a surface** (rocks, needles, leaves) are drawn as textures, not as objects. Patches copy them.
- **Large planks and long structures** are limited by the 96 px receptive field and the coarsest noise.
- **Invented bricks on rocky ground** come from the model, not from a false lattice (see "Why").

For the patches:
- **The clean-up network** of section 11.9, for the cross-fades.
- **Lattices dominated by grain** (`brown_planks_04`): weight the joints more than the grain inside a plank.
- **Spacing of lines that repeat fewer than 5 times** (formwork panels, wall boards): the lines are whole, the
  spacing random. Keeping it would leave only two or three sources per strip.
- **Diagonal and curved long lines**: `find_lines` looks along the axes only. A wandering crack is kept whole, but
  where two copies of it meet, its two ends can be a few px apart.
- **Half-light pavers.** Where two aligned copies cross-fade, a light paver and a dark one at the same spot average
  out (`brick_pavement_03`). Switching copies per lattice cell, at the joints, would need the lattice's phase.


### Round V and W: the combined recipe, the long schedule, and the specialized model's noise (2026-12-22)

V1 and V2 are T1 with the fine stage noise switched off for pine only (`--no-fine pine`, new), V1 also with the
detector at 0.03, each on the long schedule (3,000, then 9,000 steps, then 1,200 steps at 384 px). W1 and W2 test
whether the universal inputs cause the clumped look: the specialized model's noise only (coarse noise at 16, 64 and
256 px, no repeat grid, no fine stage noise), 3,000 steps from scratch on the seven; W2 keeps the fine stage noise.

| Model | osb | pine | dark rock | marble | sand | soil | carved | mean |
|---|---|---|---|---|---|---|---|---|
| specialized | **0.87** | 0.54 | 0.70 | **0.89** | **0.81** | **0.76** | 0.86 | **0.78** |
| V1, 3,000 | 0.95 | 0.50 | 0.48 | 1.00 | 0.89 | 0.95 | 0.78 | 0.79 |
| V1, 9,000 | 0.93 | 0.63 | 0.92 | 0.99 | 0.82 | 0.89 | 0.80 | 0.85 |
| V1x, + 384 px | 0.87 | 0.49 | 0.59 | 0.99 | 0.87 | 0.95 | 0.84 | 0.80 |
| V2, 3,000 | 0.94 | **0.43** | 0.64 | 1.00 | 0.93 | 0.83 | 0.83 | 0.80 |
| V2, 9,000 | 0.96 | 0.56 | 0.61 | 0.99 | 0.87 | 0.91 | 0.89 | 0.83 |
| V2x, + 384 px | 0.93 | 0.51 | 0.65 | 1.00 | 0.91 | 0.95 | **0.61** | 0.79 |
| W1: specialized noise | 1.00 | 0.70 | 0.69 | 0.99 | 0.90 | 0.96 | 0.87 | 0.87 |
| W2: W1 + fine noise | 0.99 | 0.88 | 0.67 | 0.99 | 0.94 | 0.88 | 0.97 | 0.90 |

**The realism scores mislead on the stones.** By eye (`runs/originals/dark_rock_cracks.jpg`) the photo's dark rock has
long connected dark cracks and shadowed ledges, which the specialized model keeps; every universal model draws short
light-tan smears and pale lines instead, yet scores 0.48-0.69 against 0.70. The check judges 64 px crops, most of which
hold no crack, learns from the handful of cracks in one half-photo, and moves by about 0.1 between runs (the dark-rock
control ranged 0.04-0.13). Two pixel measures (dark vs light fine-detail extremes, thin dark vs light line pixels with
a Hessian) also put every model within about 15% of the photo: the difference is how the lines connect, not how many
there are. Until a crack-length measure exists, the sheets decide.

By eye (`runs/originals/V_final.jpg`, `runs/originals/W_test.jpg`):
- **The long schedule did not remove the tight clumps or the two-layer look** on the stones. V1's pine became two-tone
  camouflage patches and its marble white patches (the detector again); V2's pine has dark streaks with light outlines.
- **The specialized model's noise inputs did not help either (W1, W2).** Same clumps, marble's white flecks back, pine
  streaky. So the universal inputs (fine coarse levels, the repeat grid, which the stones get as all zeros anyway, and
  the fine stage noise) are not the cause.
- These runs see only the seven irregular textures, so the clumps do not come from learning the repeating textures.
  What remains different from the specialized model is the training (batch 32 against 8, about twice the samples per
  texture even against V2x, and its 384 and 512 px stages), the conditioning (a learned embedding per texture against
  the exemplar encoder's code), and the height output. The specialized script's own run cut to 3,000 steps (Fref) had
  the same dents, which points at the training.

## Overnight and 2026-12-23: chips, the joint mask, and two extenders chosen by a detector

### What did not remove the chips and lumps (judged by eye, sheets in `runs/overnight/`)

| run | from | change | result |
| --- | --- | --- | --- |
| P2 | D3, P1 | piece shape loss, stone cells at full size, 6,000 steps | no visible change from 1,000 to 6,000 steps |
| P2adv | P2 | critic 0.03 | the same as P2 |
| NC1 | P2 5000 | colour-height coupling off (`--w-hcorr 0 --w-hjoint 0`), 1,500 steps | the same as P2 |
| JM1 | P2 6000 | joint mask (`--joint-mask`: pieces and joints as two layers put together by the lattice's joint distance), 2,500 steps | layers stay identical (0.002 apart, joint half-width about 1.3 px): the old single layer already paints the mortar, and the chips sit inside the bricks, beyond the mask |
| I1 | P2 6000 | irregular textures only, blotch penalty (`--w-blotch 2`) | the same as P2: the chips are on every texture |

The piece losses were zero on about half the logged steps: brick and tile photos are rare in a batch of 4 drawn from
180 textures, with 30 % of it going to the seven originals. The chips come with run D's settings (`--height-scale real`,
`--no-fine`, layout inputs): run U (zoom loss, stretched height) and `models/universal_height` have none.

### Regular and semi-regular textures: the patches and a clean-up network (`texsynth.refine`, `scripts/train_refine.py`)

The patch method copies real pieces of the photo along its lattice; what gives it away is its cross-fades (two bricks
showing through each other, soft bands between cells). A network on top, made of unpadded convolutions with no
stride or normalization, keeps the guarantees: a region is the patch method over the region plus a 48 px halo, then
the network (`tests/test_refine.py`: seams, determinism and far offsets).

| run | what the network sees and does | result |
| --- | --- | --- |
| R1, R2 | the blend; residual correction, critic on whole crops | changes the output by under 0.4 %: the critic cannot find the seams |
| R3, R4 | the blend and the seam map; critic only at the seams, layout hold released there | the same |
| S1 | the four overlapping copies and their weights (`patch_region(parts=True)`); chooses between them, entropy penalty | no more ghosting (crisp bricks), but some cuts run through a piece |
| S2, S3 | S1 plus a cut cost (image quilting's rule: a cut costs what the copies differ along it) | thin streaks of another copy |
| S1b, S4 | S1 continued with a stronger critic (2), then 384 px crops and batch 16 (`models/refine`) | cuts follow the edges of bricks and stones more often, pieces stay whole; a few slivers on floor_tiles_06 |

On irregular textures the patch method alone already looks the most like the photo (rock_wall_14, rocky_trail,
bark); the selector only adds square cuts there.

### Irregular textures: the universal generator trained on them alone

I2 and I3 start from `models/universal_height` (no chips) with run U's settings and the blotch penalty, on the 90
irregular textures and the seven originals (I2 batch 8 x 2, I3 batch 16; I4 is I3 without the blotch penalty). At
1,000 steps neither differs visibly from `universal_height`: no chips, but marble's white clumps and rock_wall_14's
smeared stones stay. `models/shared_7tex` remains the closest network on marble and dark_rock.

Also fixed in the patch method itself: a chequerboard (floor_tiles_06) repeats its colours every two tiles, not one,
so copies one tile apart swapped light and dark tiles; `patches._chequer` copies along the diagonals instead.

### Which extender: `texsynth.texture_kind`, `scripts/fit_texture_kind.py`, `scripts/extend_auto.py`

A logistic regression on pooled VGG features and the patch method's layout finder, fitted on `assets/texture_kind.json`
(92 regular or semi-regular, 90 irregular): 80 % cross-validated, the same as the layout finder alone. About half of
its errors are labels that are themselves wrong (castle_brick_broken_06, cobblestone_floor_001, marble_mosaic_tiles,
mixed_stone_tiles and diagonal_parquet labelled irregular; snow_04, lacquered_cherry_wood and blue_plaster_wall labelled
regular). `scripts/extend_auto.py` runs it and sends a regular photo to the patches with `models/refine`, and an
irregular one to the patches alone (decided for the demo: on marble, dark_rock, rock_wall_14, rocky_trail and bark
they look more like the photo than any of the networks; `--irregular universal` still gives the universal generator).
Sheet: `runs/refine/combined.jpg`.

### Seams on free copies, and copies that repeat (2026-12-23, afternoon)

Two problems seen at 1536 px: carved_layer_stack showed a square grid, and photos with few repeats (floor_tiles_06
has 4 x 4 tiles) showed the same few tiles again and again. Sheet: `runs/refine/turns_warp.jpg` (photo, before,
after, at x = 1,000,000).

| Change | Why | Result |
|---|---|---|
| No clean-up network on free copies (no lattice) | it learned on lattice copies and cuts free ones along the square cells | carved_layer_stack and pine use the patches alone |
| Wandering cell borders for free copies (`warp`, 0.6 of the cross-fade, value noise of world position) | straight cross-fades show as a grid | no straight seams on carved_layer_stack |
| A lattice copy may start anywhere in the photo that keeps the lattice in step | the old rule kept copies half a lattice cell from every side: one tile position on floor_tiles_06 | many more distinct tiles |
| Copies turned or mirrored where the photo allows (`symmetries_for`) | four times (tiles) to eight times the pieces | floor_tiles_06, linoleum, rock_wall_14: all 8; brick_wall_04: the mirrors and the half turn; carved_layer_stack, marble: those that keep the grain; bark (baked light), pine and layouts with lines: none |

A turned copy is snapped to the lattice relative to the unturned copy's source (a few steps), not from the world
origin: the lattice is measured to a fraction of a pixel, and at x = 1,000,000 the turned copies otherwise drifted
off the tiling by hundreds of pixels (floor_tiles_06 swapped light and dark tiles; caught on the sheet, now a test).

**Cells that meet on the joints** (`joints_for`). The cells were a tile wide but not lined up with the tiles, so on
floor_tiles_06 two copies still met inside a tile, and the cut showed. When the photo's long straight lines fall on
the lattice's spacing both across and down, and each runs unbroken (sharper across than the tile beside it along
three quarters of its length, which a running bond's staggered joints are not), the cells become whole tiles: a
copy starts on a joint of the fitted grid, cells cross-fade over 6 px either side of the joint, and which copies may
meet is decided in whole joints (a chequer is ((1, 1), (1, -1)) in joints), so it is exact at any distance. It
applies to floor_tiles_06, floor_tiles_08, brown_floor_tiles, granite_tile_02, floor_pavement and
patterned_concrete_pavers_03 among the 92 regular photos; running bonds, the octagon linoleum and the patterned
bricks keep the wide cross-fades. Sheet: `runs/refine/joints.jpg` (this morning against now, full-size crops):
no more cuts inside tiles.

**Courses** (brick walls, slates, roofs). A brick wall's horizontal mortar runs unbroken but its vertical joints
stagger, so whole-tile cells cannot apply. When only the horizontal joints pass (with a second test for rough
bricks: the mortar is lighter or darker than the brick on both sides over most 24 px stretches), cell rows meet on
the courses: each copy starts on a course joint of the photo, and across it is put in step with the bond (each course
shifted by the lattice's stagger, modulo the bond's length; the world's large coordinates cancel between
neighbouring cells). Across, the cells keep their width and wide cross-fade, where the clean-up network chooses the
cut. Rounding the course height to whole px instead (first try) put courses up to 14 px out of step on
brick_wall_11 (21.3 px courses, 48 in the photo). Applies to brick_wall_04, brick_wall_006, brick_wall_11,
brick_wall_12, factory_brick, whitewashed_brick, double_brick_floor, the linoleum, roofs and slates, pavement_06 and
patterned_paving. Sheet: `runs/refine/courses.jpg`. No more horizontal cuts through bricks; some vertical cuts
between two bricks of a course remain.

**Staircase cells for regular bonds.** In a regular bond the vertical joints fall every brick length in each
course, shifted by the stagger from one course to the next. `_bond_for` finds their phase (the share of predicted
joints that stand out, within 4 px, against a typical phase; ties to the strongest joints; with no stagger they must
stand out nearly everywhere, which rejects brick_wall_04's irregular bond). Cells then cut along them as a staircase:
each copy starts on a course joint and on one of that course's vertical joints, so its joints fall on its cell's
borders in every course (no world coordinate enters), with an 8 px cross-fade. Used on brick_wall_11,
whitewashed_brick, factory_brick, the linoleum; brick_wall_04, brick_wall_12, roofs and slates keep course rows with
wide fades across. On a synthetic bond with a shade per brick, 0 of 385 bricks are cut (149 with course rows alone).
The stagger is now measured from the photo (neighbouring courses' column profiles cross-correlated, folded on the
brick length), not read off the lattice: brick_wall_04's lattice said 0 because its long horizontal joints dominate,
while its courses are shifted by half a brick (99 of 198 px). With that it gets staircase cells and whole bricks,
and so do red_slate_roof_tiles_01 and patterned_paving.


**Min-cost seams for semi-regular photos.** 57 of the 192 photos have a lattice or long lines but no joints the
grid, course or bond cells can use (roof tiles, cobbles, herringbone, pavers, sandstone blocks, parquet). Their
cells met on straight cross-fades that cut tiles and stones in half. Now (`patch_region(quilt=True)`, set by
`refine.prepare` when there is a layout but no joints) neighbouring copies meet along the path where they differ
least (image quilting's minimum-error cut, smoothed over 5 px, with a 2 px feather), in an overlap widened to a
quarter of a cell so the path can go round a stone. A vertical seam is found over its row's whole height; a
horizontal one in pieces one cell long whose ends sit at the cheapest point of the band there. Both depend only on
the two copies, so regions made apart still agree exactly (tested at 0, 10^6 and 2^40, with two-vector, one-vector
and line layouts). The clean-up network is not run on these (each pixel already comes from one copy; it was trained
on cross-faded copies). By eye: brick_floor, herringbone_concrete_tile_03, brick_pavement_03, brick_wall_005,
patterned_brick_floor_02, grey_roof_tiles, white_sandstone_bricks, rectangular_parquet, oak_wood_planks lose their
straight cuts; stone_tiles_03 (cobbles out of step from copy to copy) and roof_09 still showed a few cut pieces.
Then cells choose their copy: even cells of even rows keep their hashed source; the others, in a fixed order, try 8
hashed sources and keep the one whose seams with the neighbours already fixed cost least (odd columns: left and
right; odd rows: the rows above and below). Each choice depends on a bounded set of cells, so regions still agree.
The cobbles then come out whole and in step. Cost: about 4x slower (some 2 s per 600 px region on the CPU).
Sheet: runs/refine/seams.jpg (before | now at x = 10^6). Left: one cut tile in herringbone_concrete_tile_03, some
rows of roof_09 out of step.

Then, instead of 8 hashed tries, a cell between fixed neighbours searches the whole photo (an FFT of the masked
squared difference of its overlap with them) and takes by hash one of the positions within 10% of the best, at least
24 px from just continuing a neighbour (which would repeat the photo verbatim). With a two-vector lattice only
positions in step with it (within 2 px) count. Where find_lattice gives one vector, `second_vector` looks for a
second by a laxer test (the strongest autocorrelation off v's line by half its length, at least 0.75 of v's): it
finds herringbone's (-0.6, 257), which find_lattice rejects, and keeps the copies that are not chosen in step. It
is used only there. By eye: herringbone_concrete_tile_03 becomes an unbroken herringbone (before, close tiles merged
where copies out of step met), the cobbles of stone_tiles_03 come out whole and in step, grey_roof_tiles and roof_09
rows line up better. Grain photos (planks, fabric) get a grain-length second vector; harmless there.

**Special photos (one or a few long features: docs/texture-catalogue.md) keep their cross-faded strips.** With
seams there, the best-match copies ignored the shared source of each strip and the horizontal seams cut the lines:
the leather seam became a stub, the denim seams and the running track's line broke. So seams apply only where there
is a lattice; layouts of long lines alone (asphalt_02, fabric_leather_01, running_track, concrete_wall_008,
wooden_barrel, snow_04, denim_fabric) use the strips as before, which keep each line whole, and where lines are kept
beside a lattice (roof_09, brick_floor, wooden_gate) every cell keeps its strip's source and only the seams are
chosen. Still wrong: asphalt_02's big crack wanders, so it is not kept as a line and does not appear.

The running track's one painted line (found as its two edges, 18 px apart) came out twice: a strip counted as
holding a line even when the line lay in its cross-fade, and the strip beside it could carry the same feature.
Now lines this close are one feature, a strip holds a feature as often as the photo has one (its share of the
photo's extent), and then holds it clear of the cross-fades, with no other line in them. The track now has one
line; the seams of fabric_leather_01 and denim_fabric come once per photo width, whole. Only features a strip can
hold inside it count (denim's line at x = 947, by the photo's edge, never could, which halved its seams), and they
come 1.5 times as often as in the photo (LINE_OFTEN), so a window the photo's size shows one. Sheet:
runs/refine/special.jpg. Still off on the special photos: climbing_wall shows mostly the small holds (best matches
favour plain wall; a wider tolerance shows more holds but fuses cobbles elsewhere), asphalt_02's wandering crack,
wooden_barrel's hoops and the tyre tracks of snow_04 and snow_05 come out broken.

**Matching only where copies would be out of step; seams that can turn.** Choosing copies to match their
neighbours favoured the plainest parts of a photo: climbing_wall's big holds hardly came. Where the photo's own
lattice has two vectors every copy is already in step, so now only the seams are chosen there (climbing_wall gets
its holds back, mostly whole); matching stays for one-vector layouts (with `second_vector`), cobbles and herringbone.
Seams may also move up to 16 px sideways between rows, paying for each pixel they run along, so they can follow a
joint that turns across them (stone_tiles_03's cobbles come out cleaner). brick_pavement_03 still shows a few
pavers half light, half dark. Cost: some 3 to 6 s per 600 px region on the CPU.
Then no line feature in two strips side by side (`_keep_lines(u_prev=...)`): the running track's lane lines came
80 px apart where the photo has them 500 px apart.

**Wider strips for photos laid out by long lines alone.** snow_04's tyre tracks are some 150 px wide, and a 192 px
strip holds only 92 px clear of its fades, so every track was cut. Such photos now take the widest strip, up to 0.42
of the photo (`LINES_SIZE`), that leaves a tenth of each axis free of lines (`LINES_FREE`; denim gets 304 px, the
track 336, the others 416). A held feature now only has to fit inside its strip, not leave room on both sides in the
photo, so asphalt_02's crack near the edge comes back whole. snow_04's tracks run long; wooden_barrel's hoops are
still broken, and snow_05 and reed_roof_03 (no layout found, treated as irregular) are unchanged.
