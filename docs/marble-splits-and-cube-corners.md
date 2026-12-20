# Marble splits and cube corners: ideas

Status: design notes. Nothing here is implemented yet. They are written to settle the approach before
building. "Today" below means the code when this was written (`src/texsynth/objects.py`, `slicing.py`,
`solid.py`, `toughness.py`, `scripts/cut_object.py`, `scripts/export_block.py`).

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
