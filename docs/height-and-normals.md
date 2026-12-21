# Height and normal maps from the universal model

The universal model (`scripts/train_universal.py`) can make all three maps for any texture photo: diffuse colour,
displacement (height) and normals. The encoder still sees only the colour photo, so a new texture needs nothing more.

```
python scripts/render_maps.py runs/proto_L/model.pt --exemplar my_photo.png --w 1024 --lit -o out/photo
python scripts/render_maps.py runs/proto_L/model.pt --texture brick_wall_006 --x 1000000 -o out/brick
```

This writes `out/photo_diff.png` (8-bit RGB), `out/photo_disp.png` (16-bit greyscale), `out/photo_nor.png` (OpenGL
normals) and, with `--lit`, `out/photo_lit.png` (the colour lit from four directions, for checking by eye).

## How it works

- **Height is a fourth output channel.** The generator outputs colour and height together (`out_ch = 4`), trained
  with `--height` from each texture's `_disp.png`, stretched so its 1 %-99 % range fills [0, 1]. Poly Haven's height
  maps come as 16-bit grey or 8-bit grey in L, RGB or RGBA files; `maps.load_height` reads them all.
- **Normals are never predicted.** `texsynth/maps.py` computes them from the generated height, grown by one pixel so
  the border pixels have neighbours. They cannot disagree with the height, and overlapping regions agree on all three
  maps (`tests/test_maps.py`, at offsets up to 2^41).
- **Losses for height**, on top of the colour losses:
  - VGG sliced Wasserstein on the height, and on colour and height features joined, so the two match as a pair;
  - the correlation of each colour channel with height, per pixel and after 4 and 16 px pooling. Without it the
    relief often came out upside down under the colours (run J), because feature losses see an edge the same way
    whichever way up the height is;
  - the height's slope at 1, 2 and 4 px and its spectrum. The slope is what a normal map shows.
- **Steepness.** How many pixels of relief a unit of stretched height stands for is not in a stretched height map,
  and Poly Haven's maps share no physical scale (checked against their published sizes). `maps.estimate_strength`
  reads it from the photo: the relief steep enough to explain the photo's brightness changes, with one constant fitted
  on 18 exemplars that have a normal map made from their height. It is computed once per texture on a fixed sample
  region, so every region of a texture gets the same normals. `--strength` or `--normal` (a real normal map) override
  it.

## Checks

`scripts/maps_check.py` scores a model on textures it never trained on:

- **height VGG/floor:** VGG distance of the generated height to the real height, over the floor (two crops of the real
  height). Also for a baseline that uses the generated colour's brightness as height, the usual trick without a
  height map.
- **colour-height r:** the correlation of brightness and height, real against generated (are the high parts the light
  ones, the dark ones, or neither?).
- **tilt:** for textures with a real normal map, the mean angle of the normals from straight up, real against
  generated (with the real map's fitted steepness, and with the estimated one).

## Results so far (3,000-step runs on 45 textures, checked on the 99 they never saw)

| | Run J | Run K |
|---|---|---|
| Height VGG/floor, median (lower is closer) | 10.8 | 11.0 |
| Better than brightness-as-height | 89 of 99 | 92 of 99 |
| Right light/dark-high/low relation (textures where it is clear) | 11 of 47 | 29 of 47 |
| Error in that relation, mean | 0.57 | 0.27 |
| Normal tilt, median (real 15.8 degrees), with the real map's steepness | 7.9 | 8.2 |
| The same, with the estimated steepness | | 9.9 |

Run K is run J plus the colour-height correlation and slope losses.

Height costs some colour fidelity at this length. Against run I (the same setup without height, both checked on this
Mac on the same 99 textures), run K's colour VGG/floor is 9.2 against 7.4 on structured textures and 13.0 against
11.3 on plain ones, with the pitch still found on 30 of 30 axes and nothing invented. The generator now shares its
capacity between two maps.

On textures it trained on, run K's fine height detail and slopes match the real maps closely (hessian: fine share
0.56 against 0.59). On unseen ones the height is often too smooth, so the normals are too flat. Denim is the clearest
case: the only denim in training has a smooth height map, so the model gives the unseen `denim_fabric_06` (a sharp
weave) almost no fine relief. More varied training textures are the fix (run L trains on all of them).

## Open

- Normals on unseen textures are still about half as steep as real ones.
- The steepness estimate is off by a factor of about 2 for a single texture.
- The colour-height relation is right on 29 of 47 clear cases, not all.
- The web demo and the Unreal export do not use height from this model yet.
