# Shared 7-texture model

One generator, one learned code per texture: `soil, pine, dark_rock, marble, osb, desert_sand, carved_layer_stack`
(`trail` is held out for the new-texture fitting test). 1,423,619 parameters, receptive field 96 px, diffuse only.
Noise input: fine lattice plus coarse lattices with 16, 64 and 256 px cells.

| | |
| --- | --- |
| Checkpoint | `model.pt` (5.7 MB), loaded with `texsynth.checkpoint.load` |
| Preview | `samples.png`: generated (top) and exemplar crops (bottom), same texture order |

```bash
python scripts/render/render.py models/shared_7tex/model.pt --texture marble --x 1000000 --y -2000 -o marble.png
```

## How it was trained (H100)

1. **5,000 steps**, batch 32, 256 px crops: VGG-19 sliced Wasserstein loss, whitened patch loss, `spectrum_loss`
   (removes the 4 px lattice weave), random 90 degree rotations and flips of the exemplar for soil, dark rock, marble
   and osb.
2. **1,500 steps**, batch 16, 384 px crops, learning rate 2e-4: a third coarse noise level (256 px cells) is added, its
   weights start at zero (`--init`), plus `patchiness_loss` at weight 0.1.
3. **2,000 steps**, batch 12, 512 px crops, learning rate 1.5e-4: same, patchiness weight 0.3, with larger windows.

## Measured (`scripts/measure/repetition.py`, 1024 px renders)

- **Lattice weave** (spike at the 4 px noise period, 1.0 = none): at most 1.3 on all seven textures
  (it was 7 to 15 on pine, dark rock and marble before `spectrum_loss`).
- **Seams and determinism:** overlapping regions match exactly (max uint8 difference 0) at offsets 0, 10^6, 2^40 and 2^50,
  and a rerun is identical.
- **Crack and structure size variety.** Mean "patchiness" over the 8-16, 16-32, 32-64 and 64-128 px size bands, in 256 px blocks
  (how unevenly structure of each size is spread over the image; real textures mix busy and calm areas):

| texture | exemplar | before (step 5000) | this model |
| --- | --- | --- | --- |
| marble | 0.23 | 0.09 | 0.23 |
| dark_rock | 0.41 | 0.09 | 0.29 |
| pine | 0.33 | 0.14 | 0.25 |
| soil | 0.15 | 0.09 | 0.13 |
| osb | 0.16 | 0.10 | 0.12 |
| desert_sand | 0.36 | 0.15 | 0.24 |
| carved_layer_stack | 0.20 | 0.09 | 0.19 |

## Known problems

- Crack and structure sizes still vary a little less than in the exemplars, most in dark rock, pine and desert sand.
- Long structures (pine planks, long rock ledges) do not appear; the receptive field is 96 px and the largest noise cell 256 px.
- Training stopped at 8,500 steps in total, early in the planned schedule; more training should help detail.
- The web demo in `pages/` loads this model (`scripts/web/export_web.py models/shared_7tex/model.pt --out pages/assets/model --gallery pages/assets/img/universal_gallery.jpg`); its output matches PyTorch to within 1/255.
