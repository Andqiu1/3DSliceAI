# Networks of the village game

| File | What it is | Trained by |
| --- | --- | --- |
| `textures.pt` | one generator for the 22 materials of `unreal/Village`, colour and height, 994,076 parameters | `scripts/train_village.py --widths 144,72,36 --hours 5 --batch 16`, 6,669 steps on one H100, then `--init-from` that model with `--lr 2.5e-4 --hours 2.75` for 10,456 more, both on 16 materials; then six more materials were added and all 22 trained together with `--lr 3e-4 --hours 1.1` for 3,715 steps |
| `panel.pt` | decides how a blow cracks a wall, a roof or a floor | `scripts/train_panel.py`, on the blows simulated in `src/texsynth/panel.py` |

`samples.jpg` shows each material twice: the generated texture above, the example it learned from below.

Seven of the materials learned from photographs. Nine learned from textures made by the shared model in `models/universal_height`, so for those the lower picture is that model's work (`MATERIALS` in `scripts/train_village.py` says which is which). The last six, the mossy walls among them, learned from textures of the shared model with two of its materials blended (`MIXES`).

Adding the six cost the first 16 little. Against the model before, the mean distance to the examples went from 0.0129 to 0.0136 for colour and from 0.0171 to 0.0177 for height, and repetition stayed at 0.0394. Two random sets of crops of the examples are 0.0139, 0.0195 and 0.0408 apart by the same measures.

```
python scripts/export_unreal_village.py --textures models/village/textures.pt --panel models/village/panel.pt --out <project>/VillageData
```
