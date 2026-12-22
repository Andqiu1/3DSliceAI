# Networks of the village game

| File | What it is | Trained by |
| --- | --- | --- |
| `textures.pt` | one generator for the 16 materials of `unreal/Village`, colour and height, 993,692 parameters | `scripts/train_village.py --widths 144,72,36 --hours 5 --batch 16`, 6,669 steps on one H100, then `--init-from` that model with `--lr 2.5e-4 --hours 2.75` for 10,456 more |
| `panel.pt` | decides how a blow cracks a wall, a roof or a floor | `scripts/train_panel.py`, on the blows simulated in `src/texsynth/panel.py` |

`samples.jpg` shows each material twice: the generated texture above, the example it learned from below.

Seven of the materials learned from photographs. The other nine learned from textures made by the shared model in `models/universal_height`, so for those the lower picture is that model's work (`MATERIALS` in `scripts/train_village.py` says which is which).

```
python scripts/export_unreal_village.py --textures models/village/textures.pt --panel models/village/panel.pt --out <project>/VillageData
```
