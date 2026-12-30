# Day 1 status (foundation)

Roadmap: [../roadmap.md](../../roadmap.md). Code is in `src/texsynth/`:

| Module | Role |
| --- | --- |
| `noise.py` | Hashed lattice noise, 64-bit coordinates, integer-exact values |
| `model.py` | Fully convolutional generator (valid convs, no normalization), exact halo via `in_range` / `out_range` |
| `region.py` | Random-access region generation (`generate_region`), tiled output equals single-shot |
| `loss.py` | Sliced Wasserstein loss on VGG-19 features (main) plus whitened pixel patches (colour) |
| `data.py` | (partner) exemplar loading and random crops |

Scripts: `scripts/train/train.py` (one texture, diffuse), `scripts/render/render.py` (any region from a checkpoint).
Tests: `tests/test_seam.py` (seam, determinism, position-independent cost, locality, no normalization),
`tests/test_noise.py`.

| Exit check | State |
| --- | --- |
| Seam test exact | passing; independent overlapping regions differ by exactly 0, also at 10^6 and 2^40 |
| One texture looks right | soil: close in colour, grit, pebbles and dark patches; fibre streaks are slightly artificial (image below) |
| Nanite displacement | not started |

![exemplar, patch-loss v1, VGG loss + coarse noise](soil_exemplar_vs_v1_vs_v2.png)

Left: exemplar. Middle: VGG loss with coarse noise, 5000 steps. Right: same, 10000 steps, batch 8, 192 px patches.

Known limits: long structures (pine planks, rock cracks) still do not appear, since the receptive field is
about 88 px even with the 16 px and 64 px coarse noise lattices; diffuse only (displacement and normals are Day 2).
Training needs the VGG-19 weights: `python scripts/train/fetch_vgg.py` once (575 MB, cached outside the repo).

```bash
python scripts/train/fetch_vgg.py                              # once, training only
python scripts/train/train.py --texture soil                   # 10000 steps, ~50 min on an M-series GPU; --threads 2 caps CPU
python scripts/render/render.py runs/soil/model.pt --x 1000000 --y -2000 -o region.png
python -m pytest
```
