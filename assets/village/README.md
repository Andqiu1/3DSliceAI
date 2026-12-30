# The hands of the village game

`hands.bin` is made from the 3D scan ["Hand"](https://www.artec3d.com/3d-models/hand) by [Artec 3D](https://www.artec3d.com),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), downloaded on 2026-12-22 (`hand-wrl.7z`, 10.3 MB, not in this repository).

What we changed: the scan of 400,000 points was thinned to 8,000, given bones and bent into four poses (open, loose,
holding, a fist), enlarged by 10 percent, and coloured from its shape, since it comes without colours. The right hand is
its mirror image. `scripts/art/make_village_hands.py` and `scripts/art/slim_mesh.cpp` do this.
