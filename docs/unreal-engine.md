# Unreal Engine: how our pieces fit

Status: the three routes below are still exploration, and each lists what to test. The breaking sim further down
(the plugin `unreal/SliceSim`) is built and runs in the editor.

The files named below come from `python scripts/export_unreal.py --out <a folder outside the repo>`.

## The machine

- The laptop has Intel Iris Xe graphics (no separate GPU), 32 GB of memory and Visual Studio 2022 Community with
  the C++ tools, which Unreal needs for any C++ code. The editor will run, slowly. Lumen and Nanite tessellation
  may be too slow there or may not run at all; that is the first thing to check.
- Keep Unreal projects out of OneDrive. Windows puts Documents inside OneDrive on this laptop, and Unreal's
  default project folder is `Documents\Unreal Projects`, so pick another folder (for example
  `C:\Users\<you>\UnrealProjects`) when making a project.

## Three routes, easiest first

### 1. Ground from pictures (no code)

The texture network makes the ground color, so the first step is the plan from the slides: export large squares as
pictures and put them on a landscape or a plane.

- Material: the exported color into Base Color. Because every square is made from the same hashed noise, squares
  exported next to each other join without a seam, so a big landscape can take many of them side by side.
- Height: the shared network makes color only. Displacement for Nanite tessellation, and a normal map computed from
  it (`normals.py`), have to wait until a network makes height. Until then the ground is flat with color.
- To test: Nanite tessellation on this laptop's graphics, and how Nanite landscapes take a displacement map. Epic's
  docs describe landscape displacement driving Nanite tessellation; check its stage (experimental or not) in the
  installed version.

### 2. The blocks as volume textures (no code)

The 3D network fills a whole block (224 x 160 x 160 voxels for marble, dark rock and pine). Unreal can store that as a
volume texture, and a material can read it at each point's position inside the object. Then every face of the object,
including faces that do not exist yet, shows the stone that is there.

- Import `volumes/<block>_volume.png`: 160 slices of 224 x 160, 16 across and 10 down. Right-click it,
  choose Create Volume Texture, and set the tile size to 224 x 160. The slices are cut from the page's JPEG
  atlas; for full quality, make them again from the 3D model.
- Material: sample the volume texture with UVW = (Local Position minus the object's local bounds minimum) divided by
  the bounds size, on a box shaped 224 : 160 : 160.
- Breaking: Fracture Mode (Chaos) splits the box into a Geometry Collection and gives the new faces an internal
  material slot. Use the same volume material there, so the inside of every piece continues the outside, the
  same guarantee our demo has.
- To test: whether pieces keep their own local coordinates as they fly apart (the texture must move with the piece),
  which way each axis runs, and the reported problem with internal materials on Nanite Geometry Collections
  (turn Nanite off for these if needed).
- Limit: Chaos fractures in the editor, ahead of time. Its Voronoi and radial patterns are Unreal's, not our crack
  network's.

### 3. Our networks inside the game (C++)

Unreal's Neural Network Engine (NNE) runs ONNX models. Its ONNX Runtime plugin (`NNERuntimeORT`) has a CPU runtime
and a DirectML one for the graphics card.

- Texture network: `onnx/texture_<material>.onnx` takes the noise for a square plus its border and gives the color.
  Each material's 64 numbers are folded into the weights, so there is one file per material and no extra input.
  The C++ side has to make the hashed noise exactly as `noise.py` does (64-bit integer mixing, then the smooth
  coarse levels of `build_input`). `onnx/test_noise_desert_sand.bin` and `test_color_desert_sand.png` are one
  square's noise and the color it must give, to check a C++ port. Squares then stream in around the camera into
  textures, as in the panning demo.
- Measured: ONNX Runtime on the CPU matches PyTorch to within 0.000006. After rounding to 8 bits, 5 to 9 of the
  205,932 values in the test square land one step apart, because they sit right on a rounding boundary. Squares
  made by the same runtime still join exactly; only a comparison with PyTorch's pictures shows the difference.
- Speed: PyTorch on this laptop's CPU takes about 45 s for 2048 x 2048, about 0.2 s per 128 px square. Streaming
  ground on the CPU needs a smaller or faster network; the DirectML runtime on the graphics card is the other way.
- Breaking where the hammer hits: the Geometry Script plugin can cut a mesh with a plane while the game runs
  (Apply Mesh Plane Cut on a Dynamic Mesh). The crack network would choose the cracks from the hit point, and the
  fracture network (`onnx/fracture.onnx`) the height of each broken face. The cut faces then need enough triangles
  to show that height, and each piece needs its own collision.
- To test: that the exported models load in NNE, CPU against DirectML speed, and whether a plane cut plus displaced
  faces is fast enough for one hit.
- Missing: the crack network's input (the map drawn around the hit) and the toughness are built in Python and in
  `cut.js`; both would need a C++ port. The CPU timings in the speed notes apply here too: building the toughness
  is the slow part, so bake it into the block first.

## Order to try

1. Install the engine, make an empty project outside OneDrive, check that the editor runs at a usable speed.
2. Route 2 with the marble block: volume material on a box, then Fracture Mode. This shows our main idea, a
   broken inside that matches the outside, with no code.
3. Route 1 with a few ground squares on a plane.
4. Route 3: load `texture_desert_sand.onnx` in NNE from a small C++ actor and make one square.

## The breaking sim in Unreal (plugin `unreal/SliceSim`)

`unreal/SliceSim` is a C++ plugin that runs the demo of `pages/assets/cut.js` in a level: saw cuts, hammer blows,
the chisel, deleting pieces and undo. It is a port, not a new design. The block, the record of operations and the
pieces follow `cut.js` line by line. The crack network runs as `cracks.onnx` and the fracture network as
`fracture.onnx`, both through NNE's ONNX Runtime on the CPU. The browser ray casts the pieces; a game needs
triangles, so each piece is meshed with surface nets from the same inside test. Texture
coordinates hold each point's place in the block, so one material colors every piece from the block's volume
texture. The volume texture's alpha holds the stored height, and on the block's outer faces the material tilts the
normal by its slope, so the outside shows the height map as the browser does (the "Relief" parameter, set from the
block's stored depth). Each piece gets convex collision and falls under gravity (below).

Install into a project, build, then set up the level:

```
python scripts/export_unreal_sim.py --project C:/Users/me/UnrealProjects/MyProject --add-code
"C:/Users/me/Epic Games/UE_5.9/Engine/Build/BatchFiles/Build.bat" MyProjectEditor Win64 Development -Project="C:/Users/me/UnrealProjects/MyProject/MyProject.uproject" -WaitMutex
```

For the fast networks (below), export them over that, from the folder `scripts/train_fracture_fast.py` wrote
(`<run>`):

```
python scripts/export_unreal_fast.py --project C:/Users/me/UnrealProjects/MyProject --fracture <run>/full_32_64_96/model.pt --preview <run>/preview/model.pt [--preview4 <run2>/preview/model.pt]
```

`--preview4` adds a second preview network that breaks at a quarter of the resolution go to (big faces); the
first one then does those at half. The quarter-resolution one in use now was trained on 384-pixel slabs
(`--size 384`), the half-resolution one at half only (`--preview-steps 2`) and with the 8-bit rounding of the
export (`--qat`, below). A preview trained at half only is refused without `--preview4`, since Unreal would use it
at a quarter too.

Then open the project and run `unreal/setup_slice_sim.py` from File > Execute Python Script (or type
`py "<path>/setup_slice_sim.py"` in the editor's Cmd box). It makes the material `M_SliceVolume` and a level
`/Game/SliceSim/L_SliceDemo` from the engine's basic template, places a `SliceBlockActor` in it and sets that
level's game mode to `SliceDemoGameMode`. In Play:

- left click uses the tool or a button of the menu; left drag turns the camera around the block, and so does a
  right drag with any tool; the wheel zooms
- H hammer, C chisel, S saw, V pick a piece, T trace a line (below), 1 2 3 4 how hard (tap, light, medium, hard)
- X (or Delete) deletes the picked piece, or the one under the mouse; F zooms in on the picked piece or shows them all
- G gravity on or off, O pieces apart or together (without gravity), K chisel chips delete themselves or stay,
  Z undo, R new block
- B starts from a statue in place of the block, or from the block again (below)
- Tab walks around the block on foot, or goes back to the view from outside (below)

The menu in the top right corner shows the tool, how hard, gravity, the picked piece and its share of the block,
and the piece under the mouse; its buttons do the same as the keys. The last news is along the bottom. Over the
game the mouse is a white crosshair with a black edge, which the plugin draws itself: Windows' own crosshair
inverts what is under it and all but vanishes over the grey floor.

With gravity (the default) the block is set down on the floor when play starts, and the pieces are simulated
bodies: they fall, knock into each other and come to rest. New pieces start where their parent was, and every
split adds 100 units a second (`PushApart`) to each of its new pieces, away from the crack; a chip gets it out of
the face. A chip deletes itself after falling for 1.5 seconds (`bChipsDeleteThemselves`, `ChipSeconds`; K in
Play switches it), and undo brings it back with its cut. Friction comes from Unreal's default physical material (friction 0.7, bounce 0.3), with a little
damping, so a piece pushed along the floor slides about 7 units; measured, the two halves of a split ended about
19 units apart. Each bigger piece collides as ten convex parts (`CollisionParts`): k-means groups points inside
the piece on a coarse grid, and each group gets the hull of its points and of the surface vertices nearest to
it. A hull keeps only its farthest point along each of 40 directions, so a part has at most 40 points instead
of up to 280, and every point moves three quarters of a voxel towards the middle of its part. The parts follow
a broken face, so pieces that fit together rest on each other with no gap to speak of, and they no longer
overlap where the faces meet, so they do not push each other away. Making the bodies on the game thread
takes a third of the time it did (20 to 70 ms for a break instead of 30 to 190). Without gravity the pieces hold
still, and "apart" slides them straight away from their cracks without turning them, so rough faces do not pass
through each other.

A big break is shown coarse first and made full afterwards. When a crack's face has more than `PreviewPixels`
pixels (16,384 by default), a preview network works it out first from the slab sampled at the middle pixel of
every 4 x 4 (or 2 x 2) block, so only a sixteenth of the slab is built, and its heights are spread back over the
face. Those pieces are meshed in cells twice as big and shown at once. The surface keeps the face's colour and
the crack's path; a worker then builds the full slab, runs the full network and its polish, and when nothing else
reads the sim the heights are swapped in and the pieces on that break are meshed again. The fracture network
scales the break by a third (`StonePredicted`), so coarse and full differ by a voxel or so and the pieces stay as
they are; their motion is kept when their collision is made again. Chips are small and are always worked out in
full. A click that comes while the last tool is still being worked out is kept and runs as soon as it is in.

`PreviewPixels` trades the first look's speed against how close it is to the full break. A hammer split's face is
about 320 x 320 pixels, so at 16,384 it is previewed at a quarter of the resolution; at 32,768 at half. On 32 such
slabs read from blocks the preview trained on 256-pixel slabs is 2.2 voxels from the labels at a quarter of the
resolution and 0.95 at half (the full network plus polish: 0.59); one trained on 384-pixel slabs is 1.22 at a
quarter (1.26 in 8 bits) but worse at half on smaller faces (1.47 against 1.02 on 208-pixel slabs). So the plugin
loads both when `fracture_preview4` is there: quarter-resolution breaks go to the second, half-resolution ones to
the first, and a split costs no more time. Training the first at half only and with the 8-bit rounding brought it
from 1.04 to 0.89 voxels in 8 bits on 208-pixel slabs (in 32 bits 0.88 against 1.02, better on 31 of 32). In the editor the half-resolution preview for split faces
(`PreviewPixels` 32,768) took about 40 ms more for a split (networks 117 to 133 ms against 74 to 97 ms; the status
still said 0.2 seconds) and 50 to 60 ms more for a blow of four or five cracks. A preview that reads each block's mean toughness instead of its middle pixel was
worse (1.78 against 1.33 voxels on 128-pixel slabs): the mean blurs away the weak spots a crack runs through.

What made it fast:

- **Smaller networks, trained on the GPU.** `scripts/train_fracture_fast.py` labels thousands of random slabs with
  the fracture network plus 50 to 100 polish steps and trains smaller networks to copy those breaks: a full one
  (widths 32, 64, 96: 0.99M parameters against 1.88M, half the time) and the preview network. On slabs they never
  saw, the full one plus 20 polish steps lands 0.70 voxels from the labels (the old network alone: 0.83), and the
  preview at a quarter of the resolution 2.9 voxels (the old network on the same coarse input plus polish: 6.3).
  Later runs started from the one before, with labels from 100 polish steps, and from the third on 60% of the
  slabs read from a block's toughness grid as the plugin reads them. On 128 slabs read from blocks the third
  (`ffgrid`) is 0.65 voxels from the labels after 20 polish steps and its preview 1.33, against 0.68 and 1.39 for
  the second. Its networks are the ones exported now.
- **8-bit networks.** `scripts/export_unreal_fast.py` quantizes `fracture.onnx` to 8 bits (static, per channel,
  calibrated on 16 stone slabs, half of them read from a block, with ranges from the 99.999th percentile; the last
  layer, the height, stays in 32 bits). On 128 slabs read from blocks the 8-bit breaks after the polish are 0.015
  voxel further from the labels than the 32-bit ones, and the 8-bit preview 0.024 further. A network can lose
  much more: a half-resolution preview trained further at a high learning rate was 0.92 voxels off in 32 bits but
  1.29 in 8 bits, whatever the calibration or the layers kept in 32 bits. Its last layers had grown weights up to
  nine times larger, which magnify the rounding of every layer before them. `train_fracture_fast.py --qat` trains
  with the export's rounding (`simulate_8bit`: each layer's input to 256 levels over its running range, weights to
  255 levels per output channel, gradients passed straight through); the simulated 8-bit error is within 0.01
  voxel of the exported network's. Trained so from the earlier preview (an hour, then 14 minutes more at a third
  of the learning rate), the half-resolution preview loses only 0.016 voxel in 8 bits (0.875 against 0.891). `--keep-best` writes a network only when its held-out error is the
  lowest so far, so a run that diverges keeps its best.
- **Six threads.** ONNX Runtime is fastest here with 6 to 8 threads: with all 16 the i7-1360P's efficiency cores
  slow it down. The export script sets `NNERuntimeORTSettings` in `Config/DefaultEngine.ini` (6 threads in the
  editor and in a game).
- **The block's toughness, worked out once.** When play starts a worker works out the stone's toughness at every
  voxel of the block and a margin of 16 (`FSliceToughness`, 256 x 192 x 192 points in about 0.9 s, 47 MB). A break
  then reads its slab from it, between grid points, along the plane and the crack's path
  (`toughness.slab_from_block` in Python is the same), instead of working out six hashed noises at each of its 3.7
  million points. The full slab went from 0.7 to 1 s to about 0.05 s. The stone is now the same stone wherever it
  is cut: a weak grain boundary is still there for the next cut. On such slabs the networks are as accurate as on
  the hashed ones they were trained on (student 0.67 voxels from the labels, preview 1.98). `bToughnessGrid` turns
  it off; breaks made before it is ready hash their own slab as before.
- **Surface nets instead of marching cubes.** The inside test is evaluated on a grid in parallel; each cell the
  surface passes through gets one vertex, and each crossing edge a quad, with fewer and better shaped triangles
  than marching cubes. The two pieces of a split are meshed in about 0.04 s (0.5 s before). Unreal draws the side
  a triangle winds clockwise to, so the mesher turns each piece's triangles to make its signed volume negative.
- **The crack network through ONNX Runtime**: 4 ms a blow instead of about 100 ms in the plugin's own loops.
- **Collision made once** per piece, after its mesh and convex parts are in, instead of twice.

Each tool logs where its time went (lines starting `Networks:`, `Meshes:` and `Refined:` in the output log; `log
LogSliceSim Verbose` adds what each frame costs). Measured on this laptop (i7-1360P, Iris Xe, CPU only, plugged in,
nothing else running), from the click to the pieces on screen:

| Action | First version with physics | With coarse first (before this) | Now |
| --- | --- | --- | --- |
| hammer blow that splits in two | 18.9 s | 1.1 to 1.6 s | 0.1 to 0.2 s (networks 0.06 s, of which the slab 0.02 s and the preview network 0.01 to 0.02 s; meshes 0.04 s); full break 0.3 s later |
| hammer blow, 4 or 5 cracks | 15.2 s | | 0.2 s; full breaks 0.6 s later |
| chisel chip | 8.7 s | 1.1 s | 0.1 s (networks 0.04 s) |

Timings swing 2 to 4 times with what else runs: with Zoom and Discord open, the same split took 1.1 to 1.5 s
before these changes. The editor runs a game at 17 to 22 frames a second on this laptop with 1 to 16
pieces and checks for finished work once a frame, which adds up to a frame or two to each number; the
plugin's own tick takes under 2 ms of it.

Most of a frame is drawing. With the engine's default anti-aliasing (TSR) a frame took 83 ms, and half of
that was TSR: TAA took 44 ms and FXAA 40 ms, while turning off Lumen, virtual shadow maps, ambient occlusion,
motion blur or bloom changed nothing that could be measured. So set
`r.AntiAliasingMethod=2` (TAA) in `Config/DefaultEngine.ini`, under `[/Script/Engine.RendererSettings]`
(Project Settings > Rendering > Anti-Aliasing Method); 1 (FXAA) is a little quicker with rougher edges. The
plugin used to set each piece's material every frame, and a dynamic mesh makes its render data again on every
`SetMaterial`, so frames got slower with every piece (124 ms with 14); it now sets one only when it changes.

| Class | What it does |
| --- | --- |
| `FSliceSim` (`SliceSimCore`) | the block, the record, the layout of the pieces, the exact ray pick, blows and chips |
| `FSliceCrackNet` | the crack network: the map around the blow, `cracks.onnx` through NNE, tracing the cracks |
| `FSliceFractureNet` | the block's toughness grid, the slab of the struck face, `fracture.onnx` (and the preview network) through NNE, the polish |
| `SliceMesher` | surface nets per piece, simplification above a triangle limit, the volume texture coordinates, the convex parts |
| `ASliceBlockActor` | loads `SliceData`, keeps one dynamic mesh per piece, physics, picking and deleting, runs the networks and meshing on worker threads |
| `ASliceDemoController`, `ASliceDemoHUD` | the camera, the keys above and the menu |
| `ASliceDemoWalker` | the person on foot |

## Chips: blows that do not split the piece

A hammer blow used to split its piece or hold. Now a blow takes a chip off when the crack network finds fewer
than two cracks, and the chisel always takes a chip. A chip is one more surface over the struck face: the piece
keeps its number, the chip becomes a piece of its own, lifts off and falls away. This is what makes chiselling and
sculpting possible.

The shape of a chip comes from the crack network itself. `scripts/train_cracks.py --edge` simulates chisel blows:
the same phase-field simulation of a blow (`texsynth.blow`), but in the section along the blow, with the point on
the struck face. In that section cracks come back to the face (a chip) or run on to the far side (a split). The
current crack network was fine-tuned from its weights on those blows together with its earlier examples. For a
chip, the browser and the plugin draw that section around the point, ask the network for its cracks, and use the
ones that come back as the chip's outline and depth along the chisel. Across the chisel the chip is rounded off.
The fracture network roughens the chip's face like any break. Where the network finds no crack that comes back, a
bowl under the point stands in. A chip is kept within a few times the tool's size.

Fine-tuning (H100, 1,920 simulated chisel blows plus the 8,302 earlier blows, 12,000 steps from the earlier
weights; the network's size is unchanged at 487,233 parameters), measured on held-out blows against the simulation:

| Held-out blows | Network | Cracks found | Cracks that are real | Count right | Median angle off |
| --- | --- | --- | --- | --- | --- |
| chisel | before | 58% | 81% | 41% | 4.3 degrees |
| chisel | after | 78% | 89% | 58% | 2.0 degrees |
| straight hammer | before | 75% | 77% | 60% | 3.8 degrees |
| straight hammer | after | 78% | 72% | 56% | 3.9 degrees |
| slanted hammer | before | 76% | 75% | 60% | 4.1 degrees |
| slanted hammer | after | 78% | 72% | 64% | 4.4 degrees |

## Scored lines: tracing where it should split

With the trace tool (T) a left drag that starts on the block draws a line over it. On release the line is scored
into the stone: a groove 6 voxels wide and 12 deep (`ScoreHalfWidth`, `ScoreDepth`). Tracing over a line again
takes it 12 deeper. Undo takes the last line out, and a new block has none. From Blueprint or Python the same is
`BeginTrace`, `TraceTo` for each ray, `EndTrace`.

The networks are not told about the line. Scoring only changes the block's voxels along it: their colour goes
darker than the stone's darkest veins, and their stored height drops by 2 voxels so the material lights a groove.
The crack network already reads dark stone as weak, which is how veins steer a crack, so a blow on the line finds
weak stone leading away from it on both sides. It reads colour and the piece's outline, not the stored height,
which is why the groove is dark as well as low. The fracture network gets the same slab as before; it roughens the
break and does not steer it.

Two things were added around the networks, and neither is an input to them. A hammer blow that lands within 7
voxels of a line is put on the line (`ScoreSeatVoxels`), as a point seats in a groove. After a blow near a line the
menu says whether the cracks ran along it (`GetLastFollowed`: the share of the line within 100 voxels of the blow
that lies within 5 voxels of a crack).

Measured in Play on the marble block. Each row is 5 blows at each strength (3 on the slanted line and the
curves), straight down unless it says otherwise:

| The line and the blow | Share of the line the cracks ran along |
| --- | --- |
| straight line, blow on it, strength 0.6, 0.8 and 1.5 | 75 to 100% |
| blow 4 voxels beside it (set on the line) | 77 to 100% |
| blow 12 voxels beside it | 0 to 23% |
| blow far from it | 0 to 8% |
| line traced twice | 77 to 100%, no better than once |
| hammer leaning 20 or 35 degrees along the line | 73 to 100% |
| hammer leaning 20 degrees across the line, strength 0.8 | 83 to 100% |
| hammer leaning 35 degrees across the line | 5 of 10 blows only took a chip off; the 5 splits ran along 25 to 83% |
| line slanted across the top | 72 to 100%; 1 blow of 9 took a chip off |
| curve of radius 300 voxels | 93 to 100% |
| curve of radius 150 voxels | 59 to 91% |
| curve of radius 80 voxels | 40 to 55% |

So it works for straight and gently curved lines struck on the line with the hammer coming down on the face. The
network's cracks run nearly straight from the blow, so a tight curve is followed for about half its length. Wood
was not tried in Play; on the crack network alone (in Python) a score across pine was followed less often than on
marble, since wood splits along its grain.

Strength 1 is a tap (0.5). Straight down on the marble block, 10 taps on plain stone all held, and 4 of 5 taps on
a scored line split it along the line. That is not a rule: one slanted tap on plain stone, with a line elsewhere
on the block, split it. Scoring a line 165 to 300 voxels long took 9 to 30 ms, and only the changed box of the
volume texture is sent to the GPU again.

## On foot

Tab (or "On foot" in the menu) puts a person beside the block, seen through their own eyes; Tab again goes back
to the view from outside and leaves them where they stand. W A S D walk, Space jumps, Shift runs. The mouse stays
free for the tools and the menu, which work as they do from outside, so looking around is a drag with the right
button held, or a left drag that starts beside the block. S walks backwards, so on foot the saw is on Q.

The person (`ASliceDemoWalker`) is 175 units tall, with the eyes 11 below the top of the head. The block stands
180 tall: `BlockHeight` sets `UnitsPerVoxel` when play starts (1.125 for the blocks here, which are 160 voxels
tall, so 252 by 180 on the ground). Walking is 280 units a second, running 520, and a jump rises 82 (measured).
The pieces block the person's way. Tested in Play through the real keys and mouse events: walking each way,
jumping, looking around, tracing a line and splitting the block along it from where the person stood.

## A statue in place of the block

B (or "A statue" in the menu) starts from a statue in place of the whole block, and B again goes back to the
block. The statue is made of the block's own stone: the same voxels, cut to a shape. It is sawn, struck,
chiselled and scored as the block is, and it can be walked around.

The shape comes from a mesh. `scripts/make_statue_shape.py` reads `assets/statue/marble_bust_01` (Poly Haven's
"Marble Bust 01", CC0; only its shape is used, not its textures) and writes `SliceData/statue/statue.shape`: for
every voxel of a grid around the statue, how deep inside the statue it is, up to 6 voxels either way, one byte
each. A voxel is inside when lines through it along the three axes cross the mesh an odd number of times, and two
of the three have to agree, so a small hole in a mesh does not leak. The bust is 154 voxels tall in a grid of
98 x 157 x 106 (1.6 MB), which takes about 35 seconds to make. `export_unreal_sim.py` makes it when the project
has none.

In the sim the shape is one more thing a point of a piece has to be inside, like the block's own box
(`FSliceSim::SetForm`). The inside test, the mesher, the ray under the mouse and the lines that measure how
thick the stone is under a blow all read it, so nothing else had to learn about statues. The networks get what
they got before: colour from the block's voxels and the piece's outline, which is now the statue's. A piece's
share in the menu counts against the statue, not the block.

The statue's mesh cells are 1 voxel (`StatueMeshCellVoxels`) against the block's 2, since the statue fills about
a tenth of the block and its shape is what is looked at.

Measured in Play on the marble block (one run, the laptop's CPU):

| | |
| --- | --- |
| the whole statue | 102,598 triangles, meshed in about 330 ms (the whole block: 97,280 in about 260 ms) |
| a medium blow on the chest | 3 pieces, shown after 0.3 seconds, the full break 1.1 seconds later |
| a line traced across the chest | 78 voxels long, scored in 9 ms |
| a light blow on that line | 4 pieces, and the cracks ran along 64% of the line |
| the chisel on the head | a chip, after 0.5 seconds (0.4 of it meshing the rest of the statue again) |

Limits. It is a bust with a small pedestal, not a whole figure, and its page does not say it is a 3D scan. Its
colour is the block's marble, not the bust's own. Where a line through the statue leaves the stone and enters it
again (under the chin, say) the thickness under a blow counts the gap as stone. Undo is ignored while pieces are
still being meshed, as it always was, and the statue's finer mesh makes that wait about 0.3 seconds.

## How Nanite relates

Checked in the 5.9 engine source:

- Nanite data is built only in the editor. The Nanite builder is an editor module (`Engine/Source/Developer`), and
  a static mesh built while a game runs is built without Nanite (`UStaticMesh::BuildFromMeshDescriptions` does a fast
  build there). Dynamic meshes (`UDynamicMeshComponent`) have no Nanite path at all.
- So pieces made by a blow while the game runs cannot be Nanite. The plugin uses dynamic meshes for them, with a
  triangle limit per piece (`MaxTrianglesPerPiece`) and the meshing cell size (`MeshCellVoxels`) to keep them
  cheap. At 2 voxels a cell a piece of the 224 x 160 x 160 block has tens of thousands of triangles.
- Geometry Collections (Fracture Mode) can be Nanite: their pieces are built into Nanite in the editor and move as
  Nanite at run time. That fits blocks broken ahead of time: break them with our sim, then bake.
- Nanite tessellation with displacement maps (`FMeshNaniteSettings.DisplacementMaps`, a texture, magnitude and
  center per map) fits our broken faces well, because each is a height over a plane. It also needs the editor's
  Nanite build, so it applies to baked pieces only.
- Nanite needs Shader Model 6 and 64-bit atomics. This laptop's Iris Xe runs Unreal in SM5, so Nanite does not run
  here at all; the plugin does not need it.

In short: live breaking uses ordinary dynamic meshes; Nanite is for pieces broken ahead of time, with the break's
heights as a displacement map.

## Endless textures in Unreal (plugin `unreal/InfiniteTexture`)

`unreal/InfiniteTexture` runs the texture network inside the engine through NNE (ONNX Runtime, CPU by default) and
makes colour, height and normal maps of any region, as `region.py` and `maps.py` do. The hashed inputs are a C++
port of `noise.py` (fine and coarse noise, the parametric lattice, per-stage noise); change the two together.

Install into a project, build, then set up the level:

```
python scripts/export_unreal_texture.py --project C:/Users/me/UnrealProjects/MyProject --add-code
```

That copies the plugin to `Plugins/InfiniteTexture`, writes `models/universal_height` (with the texture code as an
input, so one `model.onnx` serves every texture in `model.json`) to `Content/InfiniteTexture/Models/universal_height`,
and adds that folder to the packaged files. `--textures` and `--photo name=path` choose what ships. Build the
project, open it and run `unreal/setup_infinite_texture.py` (File > Execute Python Script): it makes the tile
material `/Game/InfiniteTexture/M_InfiniteTextureTile` and a level `L_InfiniteTextureDemo` with an
`InfiniteTextureGround`. Press Play and fly around; tiles are made around the camera on worker threads.

What the plugin offers:

- `AInfiniteTextureGround`: streams square tiles around the camera (and the editor's viewport camera). Each tile
  texture has one pixel of its neighbours on each edge, so filtering crosses tile borders without a seam.
- Blueprint nodes `Generate Textures` and `Generate Textures (Async)`, `Get Texture Names`.
- Tools > Infinite Texture Baker: bakes a region into saved texture assets and a material instance
  (also `unreal.InfiniteTextureEditorLibrary.bake_textures` from Python).
- Project Settings > Plugins > Infinite Texture: the default model and the NNE runtime (`NNERuntimeORTDml` for the
  graphics card on Windows).
- Self-test against the Python reference the export stores (`selftest.json`): the console command
  `InfiniteTexture.SelfTest`, the baker's Self-test button, or headless
  `UnrealEditor-Cmd <project> -run=InfiniteTextureSelfTest`.

Checked on a Mac with UE 5.9 (plugin built with `RunUAT BuildPlugin`, self-test run headless): the hashed inputs
are bit-identical to Python's, also at coordinates around 2^40; the network through NNE is within 6.6e-7 of
PyTorch; colour and normals match exactly and height within 1 of 65535. Overlapping regions of the same size agree
exactly (the ground's tiles are all one size). A region made in pieces of another size can differ by 1 of 65535 in
height on a few pixels, because ONNX Runtime adds up in another order. The setup script ran headless. Not yet
looked at: the ground in the viewport (tile orientation and the normal maps' lighting), on Windows, and speed.
