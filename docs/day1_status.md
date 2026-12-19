# Day 1 status (foundation)

Roadmap: [../roadmap.md](../roadmap.md). Code is in `src/texsynth/`:

| Module | Role |
| --- | --- |
| `noise.py` | Hashed lattice noise, 64-bit coordinates, integer-exact values |
| `model.py` | Fully convolutional generator (valid convs, no normalization), exact halo via `in_range` / `out_range` |
| `region.py` | Random-access region generation (`generate_region`), tiled output equals single-shot |
| `loss.py` | Sliced Wasserstein loss on multi-scale whitened patches |
| `data.py` | (partner) exemplar loading and random crops |

Scripts: `scripts/train.py` (one texture, diffuse), `scripts/render.py` (any region from a checkpoint).
Tests: `tests/test_seam.py` (seam, determinism, position-independent cost, locality, no normalization),
`tests/test_noise.py`.

| Exit check | State |
| --- | --- |
| Seam test exact | passing; independent overlapping regions differ by exactly 0, also at 10^6 and 2^40 |
| One texture looks right | partial: soil is plausible but not crisp (image below) |
| Nanite displacement | not started |

![exemplar left, generated right](day1_soil_exemplar_vs_generated.png)

Known limits (Day 2 work): no multi-scale noise, so large structure (pine planks, rock cracks) cannot
appear (receptive field about 88 px); diffuse only.

```bash
python scripts/train.py --texture soil --steps 4000      # writes runs/soil/model.pt
python scripts/render.py runs/soil/model.pt --x 1000000 --y -2000 -o region.png
python -m pytest
```
