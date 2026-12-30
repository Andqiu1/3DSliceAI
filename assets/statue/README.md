# Statue shapes

`marble_bust_01/` is "Marble Bust 01" from Poly Haven (https://polyhaven.com/a/marble_bust_01), released under
CC0. The two files are the 1k glTF and its geometry buffer as downloaded on 2026-12-21. Its textures were not
downloaded, since only the shape is used: the statue in the Unreal sim is made of the block's own stone.

`scripts/art/make_statue_shape.py` turns the mesh into the voxel shape the Unreal sim starts from (see "A statue in
place of the block" in `docs/unreal-engine.md`).
