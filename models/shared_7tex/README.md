# Shared 7-texture model (step 6000)

One generator, one learned code per texture: `soil, pine, dark_rock, marble, osb, desert_sand, carved_layer_stack`
(`trail` was held out for the new-texture fitting test). 1,412,099 parameters, receptive field 96 px, diffuse only.

| | |
| --- | --- |
| Checkpoint | `model.pt` (5.7 MB), loaded with `texsynth.checkpoint.load` |
| Training | 6,000 of a planned 12,000 steps, batch 8, 192 px patches, VGG-19 sliced Wasserstein loss (average pooling) + whitened patch loss, smooth coarse noise, bilinear upsampling. Run on a Mac (MPS); stopped when training moved to the H100. |
| Preview | `samples_step6000.png`: generated (top) and exemplar crops (bottom), same texture order |

```bash
python scripts/render.py models/shared_7tex/model.pt --texture marble --x 1000000 --y -2000 -o marble.png
```

## Known problems (this is a snapshot, not the final model)

Measured with `scripts/repetition.py` (1.0 = no artefact, real textures about 1.0):

- **A faint regular weave at the noise lattice's 4 px period**, worst on pine (spike 14.8 along y), also dark rock and marble (2 to 4).
  Soil, osb, desert sand and carved layer stack are clean (about 1.0 to 1.2).
- Cause: the network gets noise on a 4 px lattice and learns to use the lattice phase. It was trained before the spectral loss
  (`texsynth.loss.spectrum_loss`) that removes it; a 3-texture test with that loss brought the spikes to 1.0 to 2.2.
- Long structures (pine planks, rock cracks) do not appear; the receptive field is 96 px.
