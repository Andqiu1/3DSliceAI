# Fix the flickering surfaces and the floating pieces in the village game

A task for whoever (person or agent) works on the game while the SDK is being finished. Read `CLAUDE.md` and `unreal/Village/README.md` first.

![A window in village 1 after some blows](flicker-and-floating.jpg)

What the player saw in village 1, near house 9: a wooden beam broken in three, and all three parts stay in the air. Grey pieces of stone poke through a wooden surface and flicker with it.

There are two problems:

1. **Flicker ("z-fighting").** Two parts have a face in the same plane, or one part reaches a few centimetres into another. The graphics card cannot decide which one is in front.
2. **Floating.** A broken piece stays although hardly anything holds it.

## Measure it first

`unreal/Village/Tests/glitch_test.cpp` counts both without Unreal. A village takes 20 seconds to a minute and a half, depending on the computer, so run several side by side:

```
cd unreal/Village/Tests
g++ -std=c++17 -O2 -I../Source/Village/Public glitch_test.cpp ../Source/Village/Private/VillagePlan.cpp ../Source/Village/Private/VillageBreak.cpp -o glitch_test
./glitch_test 1            # village 1
./glitch_test 1 1 list     # the same, and names every case with its place
```

Before any fix it ends with `BAD`. In villages 1 to 4:

| | Now | Goal |
|---|---|---|
| Faces in one plane | 0.34 to 0.72 square metres a house | below 0.02 |
| Open shutters that reach into their wall | 34 of 89, 46 of 81, 49 of 84, 44 of 90 | 0 |
| Sills and lintels that touch nothing | 2 a village | 0 |
| Pieces held beside their middle only | about 100 to 155 a village, three out of four are shelf boards | 0 |

The test looks at the plan of the houses and at which cells are left. It does not see the meshes, so it cannot tell everything that flickers. Look in the game too (below).

## Where the flicker comes from

All of these are in `unreal/Village/Source/Village/Private/VillagePlan.cpp`, where the houses are put together.

**Shutters inside the wall. Most likely what the picture shows.** Search for `// Doors, shutters, sills and lintels.` The hinge of a shutter lies 1 cm behind the face of the wall (`- out * (w.door ? 6 : 1)`), and shutters open 120 to 176 degrees. Near 176 degrees the shutter lies almost in the plane of the wall, and it is 4 cm thick, so part of it is inside. On top of that, whole stones stand out of a wall when the player is close (`Slab::raise` in `VillageBreak.cpp`), so they come through a shutter that only just clears the wall.
Ideas: put the hinge of a shutter in front of the face by its own thickness and the height of the stones, or open it less far. The hinge is also where the door swings when it is used, so check that shutters still shut into their window.

**Tops of foundations.** Search for `const auto footing`. The four foundation walls overlap at the corners, and their tops all lie at the height of the ground floor. So they lie in one plane with each other, and in places with the floor. These are most of the `wall and wall` and some of the `wall and floor` cases.
Ideas: end the side foundations where the front ones end, and put all tops a little (1 cm) below the floor. The walls stand on them, so they must still touch.

**Chimney and foundation.** Their undersides lie in one plane. They are under the ground, so nobody sees it. It costs nothing to move one of them 1 cm.

**Stairs and upper floors.** The top step has the height of the floor and overlaps it (`Kind::Step`).

**Roof slopes** meet at the ridge with their end faces in one plane, and some beams cross at one height. Both are small.

A few millimetres are not enough at a distance: the farther away, the coarser the depth. Use at least 1 cm for what is seen from across a lane.

## Why pieces float

This is in `unreal/Village/Source/Village/Private/VillageBreak.cpp`, in `Structure::settle`, in the function `stands`.

- **Sills, lintels and ridges (`Kind::Trim`)** fall into the last line, `default: return n > 0 || q.ground > 0;`. One single touching point is enough to hold a piece of any size, wherever that point is. The beam in the picture has the size of a wooden lintel, 20 by 14 cm.
- **Furniture (`Kind::Prop`) that lies flat** needs support on both sides of its middle, but with a slack of a tenth of the length of the *whole* board (`0.1 * P.width + 3`). For a short stub that slack is most of its length, so stubs of shelf boards stick out from one end. Take the slack from the piece (`q.u1 - q.u0`), as beams and floors do.
- **Touching points are searched up to 7 cm outside an edge** (`Plan::findContacts` in `VillagePlan.cpp`), plus 3 to 4 cm of tolerance. A gap of up to 10 cm still counts as touching.
- **`partAt` looks one cell further** (4 cm) when the cell at the touching point is gone, so a piece can hold on to a wall that has broken away beside it.
- **Shutters and doors** stay as long as one touching point with the wall is left, also when the wall at their hinges is gone.

What should happen: a lintel is built into the wall. A piece of it stays if a good part of its length still sits in solid wall. If the wall around it is gone, it falls. A piece in the middle of a window with no wall above or below falls.

After a blow on a wall, only the struck panel and what touches it is looked at again. Check that this reaches the lintels, sills and shutters of that wall.

## Do not break these

- **The same seed makes the same village.** Do not use more or fewer random numbers (`r.range`, `r.chance`) than now, or every later house changes. Move things without drawing new numbers.
- **It has to stay fast.** No new triangles for this, and no extra work in every frame.
- **Nothing may fall by itself in a new village** that stands now. Lintels and sills that lose their hold when the village is made would lie on the ground in front of every house.
- **The SDK uses the same code** for walls and houses in other people's games. Nothing may assume a whole village (`AVillageActor::bLand` tells).
- `Kind::Door`, `Prop` and `Trim` are also what the hands pick up and open. Doors must still open and shut.
- The texture model and `unreal/InfiniteTexture` belong to the other half of the team. Do not train or change them.

## Test the fix

Without Unreal, all in `unreal/Village/Tests` and built like `glitch_test` (the README there has the commands):

| Test | What it tells |
|---|---|
| `glitch_test` | ends with `good`. Try villages 1 to 8 |
| `plan_test 20` | every house can still be entered, stairs still lead up |
| `break_test seed 3` | nothing falls that should stand, no cell is lost |
| `structure_test` | houses on their own still stand (what the SDK builds) |
| `python -m pytest tests/test_materials.py` | every material still breaks as it should |

Then in the game. `python unreal/make_village_game.py --work <an empty folder>` builds and packs it. Do not build into the folder of the game that people play.

- `-VillageTour -VillageFaces -VillageSeed=1` takes pictures of one wall, roof and floor of each kind.
- `-VillageTour -VillageDeeds -VillageSeed=1` breaks things, opens doors and pulls bricks out, and logs what went wrong.
- Walk to house 9 of village 1, around x -2400, y 3450. The log names the house when the player bumps into a wall. Look at the open shutters from near and from across the lane while moving. Then break a lintel, and break the wall around a lintel.

Compare pictures from before and after of the same place.

## Who edits what

Work in a copy of your own, so that half-finished changes do not mix:

```
git worktree add ../3DSliceAI-fix -b fix-flicker-and-floating origin/main
```

| Yours | The SDK's, please leave alone |
|---|---|
| `VillagePlan.cpp`, `VillagePlan.h` | `unreal/SliceKit`, `unreal/make_sdk.py`, `unreal/setup_sdk.py` |
| `VillageBreak.cpp`, `VillageBreak.h` | `VillageActor.*`, `VillageTextures.*`, `Village.Build.cs` |
| `unreal/Village/Tests/glitch_test.cpp` | `unreal/SliceSim`, `unreal/setup_village.py` |

If a fix needs one of the files on the right, keep the change small and name it in the commit message. Both sides changed `VillageActor.cpp`, so it will have to be merged.

Two Unreal builds at the same time on one laptop take very long. Do the tests without Unreal first, and build when the other side does not.

## Done when

- `glitch_test` says `good` for villages 1 to 8 and the other tests still pass.
- The same places in the game do not flicker, near or far.
- A broken lintel falls when the wall around it is gone, and stays where the wall still holds it.
- `unreal/Village/README.md` mentions `glitch_test` in its list of tests.
- The branch is pushed and merged into `main`.
