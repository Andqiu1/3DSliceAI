# Marble splits and cube corners: ideas

Status: design notes. Idea A (the outside from the solid, snapped faces, edge gutters) is implemented: see
"Implemented" at the end. Ideas B and C are not. They are written to settle the approach before
building. "Today" below means the code when this was written (`src/texsynth/objects.py`, `slicing.py`,
`solid.py`, `toughness.py`, `scripts/render/cut_object.py`, `scripts/web/export_block.py`).

Two questions:

1. Several splits of one marble block should each look a little different, but the veins must be the same
   veins: in the same places, with the same colour and width, continuing from one face and one split to the next.
2. A cube has to be textured with no inconsistency, even though three faces meet at each corner, where a flat
   texture has four tiles meeting at a point.

They have one answer: **one 3D field per block, and every surface (outside faces, edges, corners, saw cuts,
hammer splits) is a view of it.**

## How it works today

- **Cut faces** are read from the 3D solid texture (`FaceSource.solid`, `slicing.solid_cut_face`): one field,
  one voxel per pixel, seeded by the object. Both halves of a cut read the same field at the same lattice
  coordinates, so they interlock, and two cuts that cross agree along their shared line (`tests/test_solid.py`).
- **Outside faces** (`Piece.outer_face`) are read from `skin`, which the scripts build with `FaceSource.planar`:
  the 2D model, where each plane gets a texture of its own, seeded by the object and the plane. So the outside
  is not the same field as the inside. Veins on an outer face do not continue onto a cut face, and the six
  outer faces do not continue into each other across edges and corners.
- **Colour on a rough break** is read on the flat cut plane, not at the displaced break surface. A vein does not
  shift where the break is rough, as it would in real stone.
- `toughness.py` already treats dark veins in the colour of the struck face as weak, so breaks are drawn to them.
- A trained marble solid model is not in `models/` (only `shared_7tex` and `fracture_net`).

## Why a cube corner cannot be fixed in 2D

- An edge is only a fold. It unrolls flat, so a 2D texture can continue across one edge exactly.
- A corner cannot. Three 90 degree faces add up to 270 degrees around the corner, where a plane has 360. The missing
  90 degrees is curvature concentrated at the vertex, and no flattening of its neighbourhood exists. Going around a
  corner returns you rotated by 90 degrees, so a vein or grain direction cannot close up. Any 2D atlas has to cut
  from each corner along at least one edge (a cube net cuts 7 of the 12 edges), and the cut edges are where a flat
  texture mismatches.

| Option | At a corner |
|---|---|
| 2D atlas with seams | mismatch along cut edges and at corners |
| Triplanar blend of three projections | no seam, but veins ghost and blur near corners |
| 2D generator, neighbours unfolded across edges | exact across edges; a defect within about one receptive field (96 px) of each corner |
| **Solid texture (3D field)** | exact everywhere, if the 3D model is good |

The 2D unfold is the fallback for materials with no 3D model (wood with a grain, bricks). Marble is isotropic,
which is why it is the first material for the solid.

## Idea A: the outside from the solid

Use the solid as `skin` for the outer faces. An axis-aligned plane at whole-voxel positions returns the voxels
themselves (`solid_face`), so two faces that meet on an edge read the same voxels along it, and the three faces
at a corner read the same voxel. The veins on the outside then continue onto every cut, because both are slices
of one field.

- Atlas gutters: pad each face's texture with the pixels of the neighbouring face across each edge, unfolded, so
  filtering and mip-mapping across an edge show no seam. The diagonal pixel at a corner has no neighbour (that is the
  missing 90 degrees); fill it from either neighbour.
- Check: faces are placed "within half a pixel of the box" today (`outer_face`). For exact sharing along edges, the
  face planes need to be snapped to whole-voxel positions and meet on the same voxel line.

## Idea B: a vein field that is guaranteed consistent

First check whether the learned marble solid has veins that stay coherent in 3D: look at the three orthogonal slices
and some oblique ones. The roadmap already lists this as a risk (some exemplars have no consistent 3D extension).

If it does not, add an analytic vein layer. Sketch:

    vein(p) = profile( | dot(n, p) / spacing + warp * fbm3(p / scale) | )

with a few vein sets, each with its own direction `n` and spacing from a hash of (block seed, set), `fbm3` built
from `slicing.lattice_noise_3d` (exact integer-hash noise, same bits in any window), and `profile` a smooth step
that sets the vein width. A second noise gates the veins so they branch and fade. Vein position, width and colour
then depend only on the block seed and the 3D position, so they are consistent on every face, cut and edge by
construction, and the density and width are controls. The network keeps the stone matrix (grain, haze); the
veins are composited over it.

## Idea C: splits that differ, with veins locked

Separate what must agree from what should differ:

| Band | Depends on | Same across splits? |
|---|---|---|
| Veins: position, width, hue | block seed and 3D position only | yes, exactly |
| Relief of the break and the facets | the cut (plane, tool, strike) | no; mirrored on the two halves of one cut |
| Grain sparkle, dust, chips, small tint and brightness jitter | the cut and the side | no |

- Vein colour is read at the **displaced** break surface (plane point plus normal times relief height), not on the
  flat plane, so a vein moves where the break is rough. This needs the solid sampled at arbitrary 3D points
  (today `solid_face` handles planes), which is cheap for the analytic layer.
- Variation changes only the stone matrix and is applied weakly over veins. A single strength knob (0 to 1) scales
  tint jitter, detail amplitude and relief depth spread (for example depth times 0.8 to 1.2).
- The two halves of one split share veins and mirrored relief, and differ only in the micro detail.
- Feed the 3D vein field into the toughness model, so splits follow veins (veins are weak planes in marble), while
  different strike points still give different breaks.

## Checks

- Veins agree along every line shared by two cuts, and between an outer face and the cut that meets it.
- Cube: continuity across all 12 edges (difference across the fold is no larger than inside a face), the same
  value at all 8 corners, and a vein crossing an edge keeps its position and width.
- A vein plane is analytic, so its trace on every face can be computed independently and compared.
- With variation on, the vein mask keeps an overlap of at least 0.98 with variation off. Two splits differ in
  detail by more than the floor (two crops of one face) and far less than two different materials do.
- All of it again at huge offsets (10^6 and 2^40) and with repeated runs, like the other seam tests.

## Risks and open questions

- The learned 3D marble may be incoherent; the analytic vein layer is the fallback, with a different look to tune.
- `objects.py`, `slicing.py`, `solid.py` and `fracnet.py` are shared files. New code should go in new modules
  (for example `veins.py`) with small hooks, agreed before editing.
- Materials with a grain direction need one exemplar per axis for the solid, so the 2D unfold fallback stays
  relevant for them.
- Whether to quantise the vein field to the voxel lattice (exact equality at shared edge voxels) or evaluate it
  analytically at the face pixel centres (smoother, equal up to float rounding).

## Suggested order

1. Outside from the solid, with the edge and corner tests (no training; a small test solid is enough).
2. Check the learned marble solid; add the analytic vein layer if it fails.
3. Per-split variation with locked veins, sampling at the displaced surface.
4. Fracture toughness from the 3D vein field.

## Implemented

Idea A, step 1 of the order above:

- `FaceSource.solid` is marked `volumetric`. `Piece.outer_face` given such a skin reads the solid directly on the
  face plane (no 2D-style turning of the x faces), so the outside is the same field as every cut.
- `Piece.half` / `Piece.half_px` snap the box to whole pixels (at most half a pixel; nothing changes when the box is
  already whole pixels). `inside`, the half-spaces and `outer_face` all use it, so faces that meet on an edge own
  the same voxels and the three faces at a corner own the same voxel. Without it a side that rounds up lost a row
  of pixels on its neighbour.
- `texsynth/cube.py`: `padded_outer_faces(piece, skin, pad)` adds an unfolded gutter from the neighbouring face to
  each face; the diagonal pixels past a corner are filled from the neighbour across the first edge they pass.
- `tests/test_cube.py`: all 12 edges and 8 corners agree (for boxes that round up, down and are whole), the outside
  equals `solid_block` voxels, veins match between an outer face and a saw cut, gutters unfold correctly.

- The page: `scripts/web/export_block.py --solid-outside` (default: marble, dark rock and pine) leaves the 2D skin out and records
  `"outside": "solid"`; `cut.js` then shows the block's own voxels on the six faces, one 3D texture, so edges and
  corners agree and no gutter is needed. All three blocks on the page are made this way.
  `padded_outer_faces` is for atlas consumers.

Not done: Ideas B and C.

### Check of a learned marble split model (2026-12-21)

`train_solid.py --texture marble --relief fracture`, 10,000 steps on the H100 (68 minutes). Correlation of luminance
between two slices of a 160-voxel block k voxels apart, against the same shift within one slice and within the
marble photo:

| k (voxels or px) | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| between slices (z) | 0.80 | 0.54 | 0.39 | 0.23 | 0.05 | 0.01 |
| within a slice (x) | 0.78 | 0.50 | 0.27 | 0.12 | 0.00 | 0.01 |
| within the photo (x) | 0.74 | 0.49 | 0.29 | 0.19 | 0.12 | 0.07 |

The y and x directions behave like z. So the solid is a true 3D field: its structure carries through depth at least
as far as across a slice, and cuts at any angle look alike. Its fine structure matches the photo. What it lacks is
large structure: past 16 px the photo still correlates and the solid does not, so big veins and colour patches are
missing (the same coarse-structure limit the 2D models had before their coarse noise and autocorrelation loss).
With this model, `cut_object.py` with the crack and fracture networks breaks a block into pieces whose veins run
straight across every crack.

## Next: one solid model for any texture

Today each material needs its own solid (`train_solid.py --texture marble`, 10,000 steps). The 2D side already has
one model for any photo (`train_universal.py`: an exemplar encoder picks the texture, the generator draws it). The
same recipe should carry over to 3D:

- **Generator:** `solid.py`'s 3D network with the 2D model's FiLM conditioning on the code, and the 3D counterparts of
  its inputs that make sense in a volume (coarse noise; no parametric lattice at first: brick and plank courses are
  2D ideas, and a material with a grain needs the axes rule below).
- **Encoder:** the 2D model's `ExemplarEncoder`, unchanged. It sees only the colour photo, so any photo gives a block.
- **Training:** as `train_solid.py`, slices through slabs in the x, y and z directions compared with crops of each
  texture's colour and height (or simulated break) maps, with the universal model's losses (VGG on colour and on
  height, colour-height correlation, slope), many textures per batch, each sample its own code.
- **Materials with a grain:** a per-texture axis label (none, or the grain direction), so wood trains only the slice
  directions that contain its grain, as `train_solid.py --axes zy` does today.
- **Cost:** a slab is as thick as the network's receptive field (56 voxels for the current solid), so it has about
  56 times as many voxels as the slice it gives. With small slices (128 voxels) and the per-material solid's widths
  (96, 64, 48), a marble solid trains at about 0.4 s per step on the H100 (12 slices per step), the same order as
  the 2D universal run (0.9 s for 16 crops of 384 px); many textures per batch need no more per step.
- **First check:** train on marble, dark rock and pine together and compare each with its own per-material solid
  (VGG over floor of slices in all three directions, and the vein coherence check above). Then add the Poly Haven
  stone, concrete and ground textures, which have no grain.
