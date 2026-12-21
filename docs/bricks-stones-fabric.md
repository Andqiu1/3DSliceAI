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

**Outcome of this session: none of these is fixed yet.** The generator has two new kinds of input that should help.
A short fine-tune of run L with them left its output almost unchanged. They need a longer training run that learns
the layout with them from the start. The details follow.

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

- **Training with the new inputs from the start.** This is the next experiment for one colour per stone, fabric grain,
  lines and less blending.
- **Diagonal bricks and planks.** The lattice is axis-aligned. The fix is a lattice from two integer vectors, exact at
  any distance with integer cross products, plus a pitch search over orientations.
- **Basketweave and other layouts** where the joint inside each cell turns from cell to cell. This needs a layout type
  in the lattice parameters, detected from the photo, and training.
- **Objects lying on a surface** (rocks, needles, leaves) are still drawn as textures, not as objects. A network that
  only sees noise has to invent each object's shape. Stamping pieces of the exemplar (the "exemplar as memory" idea
  in `docs/next-steps.md`) is the likely next step.
- **Large planks and long structures** are still limited by the 96 px receptive field and the coarsest noise.
- **Invented bricks on rocky ground** come from the model, not from a false lattice (see "Why").
