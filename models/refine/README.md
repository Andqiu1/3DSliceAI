# Clean-up network for the exemplar patches (run S4)

`texsynth.refine.Selector`, 0.78 M parameters, halo 48 px. The patch method (`texsynth.patches`) lays real pieces of
the photo along its lattice and cross-fades neighbouring cells; this network is given the (up to) four overlapping
copies and their weights and chooses between them where they overlap, so two bricks no longer show through each
other. It starts as the patch method's own blend, and keeps its guarantees (`tests/test_refine.py`).

Trained by `scripts/train/train_refine.py --arch selector` on 85 regular and semi-regular Poly Haven textures (bricks,
tiles, pavers, planks, cobblestones), with double_brick_floor, whitewashed_brick and the other held-out ones kept
out: S1 (1,100 steps, entropy 0.2, critic 1) then S1b (1,500 steps, critic 2) on the shared H100, then S4 (3,000
steps, 384 px crops, batch 16) on the second machine. Losses: a patch discriminator at three scales judging only the
seams, VGG sliced Wasserstein (colour and height), the entropy of the choice at the seams, 8 x 8 px averages held
away from them.

```bash
python scripts/render/extend_auto.py assets/polyhaven/brick_wall_04_diff.png --x 1000000 --w 1024 -o out/brick_wall_04
```
