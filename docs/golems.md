# The salvage bank and the golems

What you break in the village can be picked up, banked by weight, and turned into golems: small helpers about 0.8 m tall, built of the stuff they were paid with. This page says how it plays, how it is made, and how to train the golems' networks again.

## How it plays

1. Break something. Look at a loose piece and press **F** (or hold F to take one after another). It works with any tool in hand, and with a piece you are carrying.
2. The piece goes into the bank for four fifths of its weight: a stone of 50 kg gives 40 kg. A piece above 120 kg has to be broken smaller first. Earth is worth nothing.
3. The bank keeps eleven accounts, one for each stuff: old, red and white brick, sandstone, field stone, grey stone, slate, clay tile, plaster, timber and rotten wood. A piece counts as plaster if most of what one sees of it is still plastered, and otherwise as what is under it. An office park has no accounts of its own: concrete, paving, terrazzo and floor tiles count as grey stone, its plaster as plaster, laminate and veneer as timber. Asphalt, carpet, linoleum, leather, sheet metal and glass are worth nothing, and F clears them away (`stockOf` in `VillageGolemBody.cpp`). **B** opens it.
4. **100 kg** of one stuff make a golem of it, **500 kg** a worker. Its parts lie on the ground for a moment and then put themselves together.
5. Golems come along with you. **G** tells them to stay about where you stand, and G again to come along.
6. With empty hands (**4**), a left click picks a golem up and puts it down again, and a right click throws it, or pushes one that stands. **F** while you hold one turns it back into **all** that it cost, 100 or 500 kg.

7. A tool **cracks** a golem. After about three light blows, or five for a worker, it falls to pieces of its own stuff that weigh what it cost; salvaged, they give four fifths of it. Left alone, a golem mends within two minutes and a worker within three and a half. Golems nearby are frightened and like you less, most of all those who were fond of it.

At most 20 golems live at once, and at most 5 of them are workers. The bank and the golems are kept in `Saved/Village/golems.json` and come along into every village. If another program holds that file when the game starts, nothing is written over it, and the game says so.

**Workers** look for their own stuff within about 26 m of the others, walls and loose pieces alike, strike it and bring what comes off into the bank, for four fifths of its weight as with you. Their tool goes by the stuff:

| Tool | Stuff |
|---|---|
| hammer | old, red and white brick, clay tile, plaster |
| pickaxe | sandstone, field stone, grey stone, slate |
| axe | timber, rotten wood |

They find their way round walls and fences: `AVillageActor::FindWay` reads off the plan what stands in the way, and tries only the way it has found against the real things. Slates and tiles are up on the roofs, so their workers strike the wall below an eave until some come down. A worker whose stuff is nowhere near says so when you look at it.

They wear a red neckerchief and a belt with a pouch. Breaking is worked out for one blow at a time, and yours come first; the blows in between only raise dust.

## How they look

`VillageGolemBody.cpp` lays each golem of single stones, bricks, slates, tiles or boards, in the village's own textures, so a golem of red brick shows the same bricks as a red brick wall. A number (its salt) moves every stone a little and knocks off other corners, so no two are alike. What is not of that stuff (iron, brass, leather, cloth, rope, leaves, moss, mushrooms, tools) is textured too: each such part takes one of sixteen squares of `unreal/Village/Art/golem_paint.png`, which `scripts/art/make_golem_paint.py` draws, with its own colour, slope and roughness. The eyes are cut glass and shine. `unreal/setup_golems.py` makes the two materials, `M_GolemPaint` and `M_GolemEyes`.

| Stuff | What it looks like |
|---|---|
| Old brick | courses of brick with a chimney, a leaded window in its breast, and ivy |
| Red brick | the same courses, a diamond of bricks on its breast, a crack beside its eye |
| White brick | a fan of bricks, a stepped hat, and a box of flowers on it |
| Sandstone | carved blocks: a rose, fluted pilasters, a moustache and beard, battlements |
| Field stone | a heap of boulders and pebbles, lichen, a beard of moss, grass and flowers on its head |
| Grey stone | flat stones stacked like a cairn, wedged with small ones, signs cut into its breast |
| Slate | thin layers, a crest, shoulder plates, copper nails and a chain |
| Clay tile | a robe and a hat of roof tiles, a moustache of two more, a golden weathercock |
| Plaster | round and soft, cracked, with beams and bricks where the plaster is gone |
| Timber | a barrel with a chest for a head: iron corners, a lock for a mouth, a rope belt, a twig with leaves |
| Rotten wood | bark, roots, splinters for teeth, mushrooms, hanging moss, antlers of twigs |

Each is made twice, once in full (38,000 to 75,000 triangles) and once plainer (8,000 to 25,000), which is shown from 5.6 m on. That happens on another thread.

## How they move

A golem has a skeleton of 17 parts. From what it wants to what one sees, there are three steps:

1. Its **mind**, a network of its own, says five times a second how much of each of 20 movements it makes, in what tone, how fast, how loud, where its hands go and what it attends to.
2. One **body network**, shared by all (58 numbers in, 192 and 128 in the middle, 41 out), turns that into a posture: where hips, chest, head, hands and feet belong. It knows what one looks at, so a hand that claps, strikes or lifts goes to what it is meant for. It was trained on movements written in `src/texsynth/golem_body.py` and passes smoothly from any mix of them to any other.
3. The **rig** (`VillageGolemRig.cpp`) brings the joints there: two-bone inverse kinematics for arms and legs, springs for the weight of each part, feet that stand on the real ground and step when they have to. A push goes through the springs too.

There is no list of states. Nothing in the game says "these two are sparring".

## How they think

| | Golems | Workers |
|---|---|---|
| Networks | 88, eight for each stuff | 44, four for each stuff |
| Each | 225 numbers in, 192 and 128 in the middle, 45 out | the same |

A new golem gets a network that no other golem has while there are any left. It is told what it feels (strength, company, play, a change of place, fear, joy, boredom), what its three nearest do and where their hands are, how much it likes each, where you are, the nearest loose stone, the heap, what it knows, and for a worker where its stuff is.

What comes of the answers is worked out from bodies alone (`GolemYard::touch` and `pass`):

| It happens | when |
|---|---|
| a greeting | both raise a hand to each other within a while |
| news is told | one speaks and the other is turned to it and listens; if both speak, nobody hears a word. News is what the other does not know yet: a stone, a danger, a worker's find, or some small sight of the village |
| a blow, a parry, a dodge | a fast hand reaches the other's body, or a hand held before it, or passes over one that ducks |
| hands are clapped | open palms meet half way |
| an embrace | two slow hands lie on the other's back |
| a stone is lifted | both hands reach it, low down |
| a stone is broken off | a worker's tool lands on its stuff |

A blow at one that was not ready for it hurts, and is remembered. What is told is real: where a stone lies, where it was fun, where it was dangerous.

They are trained in small yards with one another (`src/texsynth/golems.py`). First each copies a guide (`src/texsynth/golem_guide.py`) in the temperament of its stuff, more and more on what follows from its own decisions; then it is on its own, and is paid only for what its kind enjoys (`TRAITS`). Every fifth begins tired out and lonely: in the village they live on and on, and one that never learnt to sit down when its strength is gone would stand about for good. The game does not have the guide.

Two things are not left to the networks: a golem more than 8 m from the others (a worker: 29 m), or one you have just called, walks back by a simple rule; and if it gets stuck on the way, or is left far behind, it falls to pieces and puts itself together near you.

## What they cost

Golems are made on another thread. Twenty of them, the most there can be, are the worst case, so a few things are done seldom or elsewhere:

- They decide five times a second and move their bodies' words 25 times a second. All decisions of a round together are one small sum.
- Their feelers are traced by other threads, a fifth of the golems at a time.
- A golem that stands still does not run its movement, and a foot that stands does not look for the ground again.
- Further than 16 m away, or out of sight, joints move about 20 times a second; from about 5 m on a plainer model is drawn.

`-VillageTour -VillageDeeds -VillageOnlyDeeds -VillageDeed=golems` says what a frame takes with them, with them asleep and without them. With `-VillageGolemLog` the log also says what each part of it takes, and what every worker is after.

## Train them again

```
python scripts/train/train_golem_body.py --out runs/golem_body --minutes 8 --device gpu
python scripts/train/train_golems.py --body runs/golem_body/body.pt --out runs/golems --minutes 170 --teach 60 --device gpu
```

They write `golembody.bin` and `golems.bin`, which are then copied to `models/village/`; `scripts/unreal/export_unreal_village.py` brings them into the game. `body.pt` and `minds.pt`, which training itself reads, are not in the repository, so training again starts with the first command and replaces both files in `models/village/` together. `report.json` says how often each kind did what. To go on from a run of your own: `--init runs/golems/minds.pt --lead 0 --teach 0 --anchor 0.4 --anchor-end 0.35`. The numbers in the log are those of golems that try things out; what they do when they mean it is better, and has to be measured apart.

The rules exist twice: in Python for the training and in `VillageGolemMind.cpp` for the game. Change both together. `python -m pytest tests/test_golems.py` compiles the C++, compares the two step by step, and lets the trained ones live together for ten minutes. A change of the body's movements needs the body network trained again, and then the minds, since they fight and lift with it.
