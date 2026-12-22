# Texture side: what to do next (2026-12-21)

Suggestions for the texture work. They come from running run L (`models/universal_height`) and the patch method
(`texsynth.patches`) side by side on our own textures, and from the checks the spec still asks for.

The H100 ends 2026-12-24 03:30 UTC (2026-12-23 19:30 in California), and its disk is deleted then. Steps that need
it come first.

## What we saw

Each image is the same region, 2048 x 1024 at (1,000,000, 250,000), made on the laptop's CPU. The picture is
[runL-vs-patches.jpg](runL-vs-patches.jpg): the photo, then run L, then patches.

| Texture | Run L | Patches |
|---|---|---|
| `pine` | Bands and blotches, no knots, wavy plank edges | Real planks and knots; some knots come back side by side |
| `osb` | Rounded blobs instead of sharp strands | Hard to tell from the photo |
| `dark_rock` | A streaky, cloth-like look, no stepped cracks | Real cracks; one stepped crack shows three or four times in the view |
| `marble` | White blotchy cells, none of the thin dark lines | Looks like the photo |
| `trail` (not trained on, read by the encoder) | Close, a little blotchy | Close |

- **Run L:** it keeps plain textures, but turns sharp shapes (knots, strands, cracks, thin lines) into blotches,
  even on textures it was trained on. This matches `docs/bricks-stones-fabric.md`.
- **Patches:** they get the shapes right, because the shapes are copied from the photo. A distinctive feature can
  come back in a nearby cell.
- **Time on this laptop** (4 fast cores, the Unreal editor open):
  - Run L: 32 to 40 s per region. A new photo took 66 s, since it goes through the encoder and VGG-19 first.
  - Patches: 15 to 19 s per region.
  - Patches with the photo's lattice and lines worked out once: a 1024 x 1024 region still took 10 s. About 4 s
    of that is spent preparing the photo again on every call (flattening its light and height).
- **Tests:** `tests/test_patches.py` passes (34 tests). `test_fit_code_moves_the_code_and_keeps_regions_seamless`
  failed here only because `torchvision` was missing; it passes now that it is installed.

## In order

### 1. Copy the H100 off: today, and again on 2026-12-23

Use the rsync in `docs/next-steps.md` section 7, including `~/checkpoints/proto_N/state.pt`. Nothing on the box can
be recovered after the wipe.

### 2. Finish run N, with the pass mark set before it runs

Run N is the only open test of whether the generator can learn shapes, now that it has stone cells and streaks as
inputs. It stopped undertrained at step 1,000; `run_proto.sh N` resumes it.

- **Pass mark:** better than run L on most of the 24 named problem textures, and on `pine`, `osb`, `dark_rock` and
  `marble`. Judge it with the same contact sheets and `pitch_check.py` as in `docs/bricks-stones-fabric.md`.
- **If it fails:** stop training generator variants. Runs M and M2 already showed that a short fine-tune from run L
  does not change the layout. Spend the time on steps 3 to 5 instead.
- **If it passes:** it replaces run L in `models/universal_height`, and steps 3 to 6 still apply.

### 3. Patches as the base, and a network for the seams (section 11.9)

Patches have the shapes; what they do badly is the cross-fades, where unrelated patches mix and light and dark
pavers average out. A small network shared by all textures can clean those up. That keeps a learned part in the
method, which the presentation and the spec both need.

- **Input:** the patched colour and height, plus the cross-fade weights, so the network knows where the seams are.
- **Training:** no pairs are needed.
  - Use the spec's losses (sliced Wasserstein on VGG features of colour and height) between the cleaned seam bands
    and crops of the photo.
  - Add a term that keeps the output equal to the input away from the seams.
- **Rules:** fully convolutional, with no normalization layers and a bounded receptive field. Then a region is the
  patched region plus a halo, run through the network and cropped, and the seam test holds as it does for the
  generator. Add the network to `tests/test_patches.py`'s seam and far-offset tests.
- **Check:** VGG distance against the floor and pitch, compared with patches alone, plus `brick_pavement_03`
  (half-light pavers) and `pine` by eye.

### 4. Fewer repeats, and faster patches

- **Repeats.** Re-draw a cell's source when it lands within about half a cell of a neighbour's source.
  - Compare with the neighbours' first draws (their raw hashes), not their final choices. A cell's output then
    still depends on a bounded set of cells; comparing with final choices could chain across the plane and break
    the guarantee.
  - Check by eye on `pine` and `dark_rock`, as in the picture.
- **Speed.** Prepare the photo once per texture (lattice, lines, flattened colour and height) and keep it, so a
  region costs only the copying. Then measure a 1024 x 1024 region for the spec, on this laptop and on the H100.
  The infinite-pan viewer and the Unreal ground both need it fast.

### 5. Ground tiles for Unreal (the spec's Day 4 check)

The spec's Unreal check is a large patch of ground with displacement and no visible seams. The demo level still
has the engine's checker floor.

- **Texture side:** export a 4 x 4 square of 2048 px tiles for one ground texture (`trail` or `soil`), from whichever
  method wins step 2 or 3, at a far offset.
  - Each tile needs colour, 16-bit height and normals.
  - Write them to `SliceData/ground/<material>/tile_<i>_<j>_{diff,disp,nor}.png`, plus a `ground.json` with the tile
    size in pixels and the height's range.
  - `scripts/export_unreal.py --ground` already writes colour from the older shared model, and can be extended.
- **Unreal side (not the texture side's job):** put the tiles on a plane under the block. Use displacement where
  this laptop's Iris Xe graphics can run it, and the normal-map fallback where it cannot. Then check the tile borders
  in the engine.

### 6. One metrics table

The spec asks for one table against a tiled photo, with the same measurements for each method.

- **Rows:** run L, patches (with the clean-up network if step 3 lands) and the tiled photo.
- **Measurements:** fidelity, repetition, size and the time for a 1024 x 1024 region. Use `scripts/spec_report.py`
  on one fixed set of textures. It takes only a checkpoint now; let it take `patches` the way `pitch_check.py` and
  `contact_sheets.py` do.
- Put the table in the README, and be plain about size:
  - Patches carry the photo, about 4 MB for colour and height.
  - Run L's file is 22 MB (3.29 M generator and 2.2 M encoder parameters).
  - Reading a new photo also needs VGG-19, a 548 MB download.

## Repo housekeeping

- **`torchvision`:** it is now needed by `test_normal_guide.py` (through `VGGSlicedLoss`), and its first run downloads
  the 548 MB VGG-19 weights. Either skip that test when it is missing (`pytest.importorskip("torchvision")`) or add
  `torchvision` to the dependencies in `CLAUDE.md` and the README. Install the CPU build that matches the installed
  `torch`, for example `torchvision==0.28.0+cpu` for `torch` 2.13.
- **`.gitignore`:** still missing (`docs/next-steps.md` section 9). `runs/`, `outputs/`, `__pycache__/` and `.claude/`
  show up as untracked on every machine.

## Not now

- **New generator inputs, or more fine-tunes from run L,** unless run N passes.
- **Patches in 3D.** The breakable blocks take their outside and every cut face from the 3D solid, so veins carry on
  around edges and into cracks. Copies of a 2D photo cannot give that. If there is spare time, the larger marble
  veins the solid lacks (`docs/marble-splits-and-cube-corners.md`) would show on every block in the Unreal demo.
