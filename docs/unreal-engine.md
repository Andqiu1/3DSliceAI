# Unreal Engine: how our pieces fit

Status: the three routes below were written as an exploration, and each lists what to test. Since then the endless
texture (`unreal/InfiniteTexture`) and the crack and fracture networks (in `unreal/SliceSim`) have been ported to C++. The breaking sim further down
(the plugin `unreal/SliceSim`) is built and runs in the editor.

The files named below come from `python scripts/unreal/export_unreal.py --out <a folder outside the repo>`.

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
block's stored depth; a break gets the same from the stone it cuts through, see "The meshes of the pieces"
below). The same node shades those faces by the height itself: a place lower than the stone three
voxels around it is drawn darker, down to 55%, and a higher one a little lighter. A tilted normal shows only where
the light meets a face at a low angle. This laptop runs DirectX 11 and has no bounced light, so the block's sunlit
ends and top looked flat, and so did every face in shadow; the long side, which the sun grazes, was the only one
with relief. The slope is drawn 1.6 times as steep as it is for the same reason. Each piece gets convex collision
and falls under gravity (below).

Install into a project, build, then set up the level:

```
python scripts/unreal/export_unreal_sim.py --project C:/Users/me/UnrealProjects/MyProject --add-code
"C:/Users/me/Epic Games/UE_5.9/Engine/Build/BatchFiles/Build.bat" MyProjectEditor Win64 Development -Project="C:/Users/me/UnrealProjects/MyProject/MyProject.uproject" -WaitMutex
```

For the fast networks (below), export them over that, from the folder `scripts/train/train_fracture_fast.py` wrote
(`<run>`):

```
python scripts/unreal/export_unreal_fast.py --project C:/Users/me/UnrealProjects/MyProject --fracture <run>/full_32_64_96/model.pt --preview <run>/preview/model.pt [--preview4 <run2>/preview/model.pt]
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
- Tab walks around the block on foot, with first-person controls, or goes back to the view from outside (below)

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

- **Smaller networks, trained on the GPU.** `scripts/train/train_fracture_fast.py` labels thousands of random slabs with
  the fracture network plus 50 to 100 polish steps and trains smaller networks to copy those breaks: a full one
  (widths 32, 64, 96: 0.99M parameters against 1.88M, half the time) and the preview network. On slabs they never
  saw, the full one plus 20 polish steps lands 0.70 voxels from the labels (the old network alone: 0.83), and the
  preview at a quarter of the resolution 2.9 voxels (the old network on the same coarse input plus polish: 6.3).
  Later runs started from the one before, with labels from 100 polish steps, and from the third on 60% of the
  slabs read from a block's toughness grid as the plugin reads them. On 128 slabs read from blocks the third
  (`ffgrid`) is 0.65 voxels from the labels after 20 polish steps and its preview 1.33, against 0.68 and 1.39 for
  the second. Its networks are the ones exported now.
- **8-bit networks.** `scripts/unreal/export_unreal_fast.py` quantizes `fracture.onnx` to 8 bits (static, per channel,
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

The shape of a chip comes from the crack network itself. `scripts/train/train_cracks.py --edge` simulates chisel blows:
the same phase-field simulation of a blow (`texsynth.blow`), but in the section along the blow, with the point on
the struck face. In that section cracks come back to the face (a chip) or run on to the far side (a split). The
current crack network was fine-tuned from its weights on those blows together with its earlier examples. For a
chip, the browser and the plugin draw that section around the point, ask the network for its cracks, and use the
ones that come back as the chip's outline and depth along the chisel. Across the chisel the chip is rounded off.
The fracture network roughens the chip's face like any break. Where the network finds no crack that comes back, a
bowl under the point stands in. A chip is kept within a few times the tool's size.

Fine-tuning (H100, 1,863 simulated chisel blows plus the 8,302 earlier blows, 12,000 steps from the earlier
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

A line marks only the piece it was drawn on. The two faces of a break lie at the same place in the block and read
the same voxels, so a line drawn on one of them used to show on the face across the gap as well. Now each traced
point keeps the piece it was drawn on, the groove takes only voxels inside that piece (`FSliceSim::Within`), and a
broken face reads the volume 1.5 voxels inside its own piece, where a groove of the piece across does not reach. A
blow is put on a line only if the line was scored into the piece that was struck. Checked in Play: after a saw
cut, a line drawn on one cut face (6992 voxels changed) showed on that piece and not on the one facing it.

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

## The meshes of the pieces: closed, sharp at the edges, rough on a break

Four things were wrong with the meshes in the first packaged game: holes in a piece that one could see the ground
through, rims of thin shards in teeth and diamonds, every edge and corner rounded, and breaks as smooth as if
polished. All four are in `SliceMesher::BuildPiece`, the sim's heights and the stone's material.

**Holes.** Two causes, both found by counting them in a run of 33 blows on three blocks (159 pieces meshed):

- The grid a piece is meshed on was the box round the piece's sample points, and for a big piece those points are a
  twelfth of the block apart. A thin part of the piece could reach past the box, and the mesh ended there in a
  straight edge. Now, when a node on a side of the grid is inside the piece, the box grows that way and the test is
  made again. It grew 16 times in that run.
- The mesh library takes no third triangle on an edge. Where stone is about a cell thick, the two sheets of its
  surface share a cell's vertex and ask for one, and the triangle was left out. It now goes in on three vertices of
  its own at the same places: 858 triangles in that run.

With `slice.CheckMeshes 1` the mesher counts, for each mesh, the edges that an odd number of triangles meet at; a
closed surface has none, and the count is on the `Meshes:` line of the log. Over the same 33 blows after the
changes: 0 open edges in 157 pieces.

**Teeth on thin rims.** Stone thinner than a mesh cell shows on the grid only where a node happens to fall inside
it, so a feathered rim came out in the grid's own pattern. Three steps deal with it. Stone thinner than 1.25 cells
between two faces that run nearly parallel (under 18 degrees fully, not at all from 32) counts as outside; how
thick the stone is does not depend on the grid, so the rim is a clean line, blunt, 2.5 voxels high
(`slice.BluntThin`, 0 for off). A node inside with at most one of its six neighbours inside counts as outside too,
and so does a clump of fewer than 12 nodes apart from the rest. A piece that would lose all of its stone, a thin
chip, keeps it.

**Sharp edges and corners.** Surface nets put a cell's vertex at the mean of the points where the surface crosses
the cell's edges. In a cell that holds an edge of the piece that mean lies inside the corner, so every edge was
cut off by up to a cell (2 voxels, about 2 cm on the 1.8 m block), and the normals, taken from the slope of the
inside test across the cell, bent the light round it. A piece is what lies inside all of its surfaces, its breaks
and the block's faces. So a vertex with two or three of them within three quarters of a cell is moved to where
they meet (a few Newton steps), if that point is in the vertex's own cell. Such a vertex then gets one normal for
each face that meets there, and one set of texture coordinates with each, so the light breaks at the edge and a
break next to an outer face reads the volume at its own place. Faces under 26 degrees apart are left to the rule
for thin rims. `slice.SharpEdges 0` gives the old meshes to compare. Meshing the 33 blows took as long with it as
without (median 193 ms a batch of pieces against 201 ms).

**Rough breaks.** The fracture network's surface is all gentle waves, and split stone comes apart in flat chips
that meet at sharp edges. So a stone's break gets facets on top of the crack's path and the network's heights
(`BreakFacets` in `SliceSimCore.cpp`): points scattered over the break's plane, one to a cell, each at a height of
its own and joined into triangles. A triangle is flat, and two neighbours meet at a hard crease. Two layers, 20 and 8
voxels across, up to about 5.5 and 2.4 voxels high; the small one is stronger in some places than in others, so some
chips are broken up further and some are one flat face. The heights depend only on the place on the plane and the
break's seed, so both sides of a break get the same ones and still fit, and the full break that replaces the preview
keeps the preview's facets. Wood gets none. `slice.BreakRough` scales them (1 is the usual, 0 none).

The first version of the facets had soft steps between them, and the mesher rounded what was left: inside faces
looked like bubbles. So a vertex of the mesh is now also moved onto a crease of the break (the place where the
planes around it meet, from their slopes, kept inside the vertex's own cell), a square of the mesh is cut in two
along the crease and not across it, and the normals on two sides of a crease are kept apart when they differ by
more than 10 degrees.

The mesh's cells are 2 voxels, too coarse for the grain of the stone. So the material tilts the normal on a break
as it does on an outer face, by the slope of the stored height along two directions that lie in the face, and
shades it by the height in the same way, at three tenths of the strength: in full, the soft shapes of the stored
height covered the flat facets. The mesher marks the vertices of a break for this (the second number of
the second texture coordinate), so the skin of a statue stays smooth. It reads the volume nine times a pixel, as
before.

The same 33 blows with all of this, checked mesh by mesh: 0 open edges in 157 pieces. What the creases cost in
meshing time is lost in the noise of the laptop: all 57 batches took 32.3 s and 42.3 s in two runs of the new code,
and 32.6 s with the sharp edges, the blunt rims and the facets switched off. Not looked at: how a rim looks on a
shard thinner than the ones these runs made.

## On foot

Tab (or "On foot" in the menu) puts a person beside the block, seen through their own eyes; Tab again goes back
to the view from outside and leaves them where they stand. On foot it plays as first-person block games do:

- the mouse looks around, and a crosshair marks the middle of the view, which is where the tools work
- W A S D walk, Space jumps (held, again on landing), Ctrl runs, Shift sneaks (slower, lower, not off an edge)
- left click uses what the person holds; with the trace tool the line is drawn for as long as the button is held,
  along where the crosshair goes. Right or middle click picks the piece under the crosshair
- with the pick tool (8) the left button, held on a piece, carries it: it stays at the crosshair, as far away as
  it was when taken hold of, while the head turns and the person walks. Letting go drops it; a short click still
  picks the piece. From outside, a drag with the pick tool that starts on a piece carries it with the mouse
- 1 to 9 or the mouse wheel choose what the person holds, shown in a row along the bottom: four hammers (tap,
  light, medium, hard), chisel, saw, trace, pick, delete. The number keys are taken by this, so there is a
  hammer for each strength
- a tool reaches 450 units from the eyes (`Reach`; 0 is no limit). Further than that a click says so
- E opens the menu with the mouse free; E again, or a click beside the menu, goes back. Z, R, B, G, K and X work
  as from outside
- the menu has two sliders for how fast the mouse turns the view, left and right and up and down, each from 25% to
  400% of the usual in steps of 5%, with the usual in the middle. They also set how fast a drag turns the view from
  outside. They are kept from one run to the next in `GameUserSettings.ini`, section `SliceSim.Demo`
- under them the menu shows the frames a second and has the graphics, fast or full (see "How fast it runs" below).
  On foot the corner box shows both

The person (`ASliceDemoWalker`) is 175 units tall, with the eyes 11 below the top of the head. The block stands
180 tall: `BlockHeight` sets `UnitsPerVoxel` when play starts (1.125 for the blocks here, which are 160 voxels
tall, so 252 by 180 on the ground). Walking is 280 units a second, running 520, sneaking 110 with the eyes 17.5
lower, and a jump rises 82 (measured). The pieces block the person's way. The head turns 0.1 degrees for each
count of the mouse (`LookSpeed`).

Tested in Play with real key and button events: the number keys and the wheel, a blow at the crosshair, the
click that is too far, a line traced by turning the head, picking with the right button, the menu on E, sneaking
and running. That test turned the head through `LookBy` with `bCaptureMouse` off, so that it would not take the
real mouse; the mouse turning the head in a live window has not been tried yet.

**Carrying.** `BeginDrag`, `DragTo` (every frame) and `EndDrag` on the block do it, and work from Blueprint or
Python too. The piece is not set in place by hand. Each frame it is given a speed towards its place that closes
most of the gap in a tenth of a second, never more than the whole gap in one frame and at most 12 m a second, so
it keeps its collisions and pushes other pieces aside. While it is held gravity does not pull on it, it is kept
half a unit clear of the ground under it (measured from its lowest collision point as it is turned), and the
person passes through it. Let go with the person standing in it, it lets them through until they have stepped out.
On foot the place is worked out from where the eyes look after the frame's turn of the head, and the piece gets
the person's own speed on top, so it does not fall a step behind when they walk. Physics here steps a thirtieth of
a second at most in a frame, which is less than a frame at 25 frames a second, and the speed allows for that.

Measured on foot in Play at 25 frames a second, about what the packaged game makes on this laptop. Each frame the
test takes the point the piece is held by and asks how far from the crosshair it is drawn:

| What the person does | Held point off the crosshair | Change from one frame to the next |
| --- | --- | --- |
| stands still, the piece in the air | 0.1 to 0.2 degrees | 0.02 degrees at most |
| turns the head at 60 degrees a second | 2.0 to 2.8 degrees behind | 0.13 degrees (rms), 0.39 at most |
| turns the head at 180 degrees a second | 5.1 to 7.1 degrees behind | 0.38 degrees (rms), 0.93 at most |
| walks sideways or backwards, 280 units a second | 0.0 degrees | 0.01 degrees at most |
| looks down until the piece is at the ground | it stops at the ground and stays | 0.09 degrees (rms), 0.31 at most |
| turns the head at 40 degrees a second, the piece at the ground | 3 to 17 degrees behind | 0.88 degrees (rms), 1.75 at most |

The last row is not smooth. The block's other pieces lay where the piece was dragged, and what held it back was
not looked into. Before the piece was given the person's speed and the view after the turn, it trailed about 10
degrees behind a person walking sideways (same test, measured at the piece's middle). From outside, a piece
followed an emulated mouse drag of 160 by 120 pixels. Not tried: a short click that picks, and carrying with a
real mouse in a live window.

**Back onto the floor.** A person who ends up under the floor is set back on it. Each frame on foot a ray from
above finds the floor at the person's place; if its top is above their feet they are lifted onto whatever lies
there (`KeepOnFloor`), and the log says how far under they were. This is a net and not a cure. The report was of
falling through after climbing a piece, jumping and striking hard with the hammer, and that was not reproduced; the
likely way is a new piece's collision appearing where the person stands and pushing them out downwards. Checked in
Play by putting the person 4 m under the floor: they stood on it again within a second.

## A statue in place of the block

B (or "A statue" in the menu) starts from a statue in place of the whole block, and B again goes back to the
block. The statue is made of the block's own stone: the same voxels, cut to a shape. It is sawn, struck,
chiselled and scored as the block is, and it can be walked around.

The shape comes from a mesh. `scripts/art/make_statue_shape.py` reads `assets/statue/marble_bust_01` (Poly Haven's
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

## A statue beside the block

A level can hold several stones. `unreal/setup_slice_statue.py` (File > Execute Python Script, after
`setup_slice_sim.py`, with the statue's shape in `SliceData/statue`) places a second `SliceBlockActor`,
`SliceStatue`, 420 units beside the block, with `bStartAsStatue` on: the same stone as the block, cut to the
statue's shape. The tools and the menu work on one stone at a time: on foot the one looked at, from outside the one
a click lands on, and the menu's first line says which. Undo, a new block and B act on that stone; gravity and the
chips setting go for all of them. Each stone works its toughness out as play starts.

Tested in Play: both stones ready, a click from outside on the statue broke the statue and left the block whole,
and on foot the stone faced was the one worked on. In one run, frames a second were 16 with both stones and 18 with
the statue gone, so the second stone costs little.

## Dirt under the block: the endless texture as the demo's ground

`unreal/setup_slice_ground.py` (File > Execute Python Script, after both plugins are built in and
`setup_slice_sim.py` and `setup_infinite_texture.py` have run) gives the breaking sim's level a ground made by the
texture network, `soil` unless another name is passed:

- an `InfiniteTextureGround` makes the dirt in 7 by 7 tiles of 400 units (256 pixels each) around the camera, and
  follows it. The tiles are drawn level with the block's foot and do not collide.
- the level's floor stays as what the block, its pieces and the person stand on, stretched to 1 km each way. Past the
  tiles it shows a 1024 pixel region of the same texture that the generator made once, repeated in mirror image
  every 1600 units.
- the ground has the tag `SliceGivesWay` and makes one tile at a time. The demo's controller rests the tick of every
  actor with that tag for as long as a stone is being worked on (its toughness as play starts, a blow, its meshes,
  its full break), so no new tile starts then. A tile already under way still finishes.

Measured in Play on the laptop (CPU only), whose speed drifts by a factor of two to three from run to run (see "How
fast it runs" below), so the numbers are only comparable within a run:

- tiles: one a second in the first run (two jobs, 49 tiles in about 48 s); 0.27 a second in a later run, the same
  with one job as with two, and 0.16 a second in a run where the processor was held at half speed. The frames a second were 27 with tiles being made and 28 with the ground
  resting.
- as play starts: in a Play of the user's, before the ground gave way, the block's toughness took 8.1 s with the
  tiles being made beside it (0.85 s alone). With the ground giving way, two stones had their toughness 2.2 to 3.7 s
  after Play.
- a blow on the whole block (3 cracks, in one run): the pieces 0.4 s after the click with the ground resting, 0.8 s
  with tiles being made. The full break followed 6.9 s later with the ground resting (the first blow of the run),
  2.6 s later with one tile under way, 8.4 s later with two. One job is what the setup script sets.

Seen from outside and on foot the ground has no visible tile edges, and no visible edge where the tiles give way to
the floor. A tile shows a stand-in patch of the same dirt until its own texture arrives. Not measured: walking far.
Fewer tiles are a setting of the ground (View Radius 2 makes 25); deleting `InfiniteGround` from the level leaves the
floor with its dirt and nothing made during play.

## How fast it runs, and the fast graphics

Measured on the laptop the demo is shown on: a Core i7-1360P with Iris Xe integrated graphics and no graphics card,
where Unreal falls back to Direct3D 11. Its speed drifts with heat and power: the same test gave 20 frames a second
in one run and 16 in another, and the texture network made a tile in 1 s in one run and 3.7 s in another. So each
comparison below was made back and forth inside one run, four rounds, medians taken. The view was 1355 by 539.

What a frame costs:

- the graphics card is the limit. With the project's settings a frame took it 48 to 62 ms. Hiding the block, the
  statue and the ground changed nothing: the time goes to effects over the whole screen. A profile of one frame
  (30.8 ms on a cool machine): volumetric clouds 3.8 ms, the sky light's capture of the sky 2.5 ms, bloom 2.2 ms,
  ambient occlusion 0.8 ms, the meshes about 1 ms for each pass over 200,000 triangles.
- the game thread took 20 to 31 ms. In a profile of 20.4 ms, the editor's own windows (Slate) were 9.1 ms, two more
  editor tasks 3.1 ms, the demo's menu 1.4 ms and the world's tick 1.7 ms. With the controller and the stones not
  ticking at all the picture went from 32 frames a second to 33.
- tiles being made cost 1 to 2 frames a second in the median (30 against 32, 27 against 28), and stalls: see below.

**Fast graphics.** The menu has "Graphics: Fast / Full", with the frames a second beside it. Fast switches off
volumetric clouds, ambient occlusion, screen-space reflections, motion blur, lens flares and depth of field, turns
bloom down and keeps two shadow cascades of 1024 pixels. Full leaves the project's settings alone. Integrated
graphics start with fast; the choice is kept in `GameUserSettings.ini`. When play ends the engine's settings are put
back as they were (checked: each read as before).

Measured back and forth: full 20 frames a second and fast 30 in one run (the graphics card's frame 48 ms and
33 ms), full 16 and fast 29 in another (62 ms and 34 ms). The stones and the ground look the same; the sky loses
its clouds. A larger view is measured as a game window below.

**As a game window.** `unreal/play_slice_demo.ps1 -Project <the .uproject>` starts the demo with the editor's
`-game` switch: the same project and plugins in one window, with no editor around it (`-Width`, `-Height` and
`-Fullscreen` set the window; Alt+F4 closes it). Measured at 1280 by 720 with both stones and the ground, in the
test project, played by a script:

- ready 2 s after play began; the game thread took 9 to 11 ms a frame, against 20 to 31 in the editor
- 29 to 38 frames a second with fast graphics, from outside and on foot; 16 to 21 with full
- a blow on the block: 3 pieces 0.6 s after the click, the full break 4.3 s later
- at 1600 by 900, the launcher's own size: 26 to 31 frames a second with fast graphics, 22 to 24 with full; a
  blow gave 3 pieces after 0.6 s and the full break 3.7 s later. A full-screen view was not tried

**Drawing fewer pixels was tried and taken out.** A first version of fast graphics also drew a large view at 80 to
85% of its pixels each way (`r.ScreenPercentage`) and scaled it up. In both runs with it (views of 1423 by 889 and
1600 by 900) the scripted click from outside did not reach the block; with full graphics at 1600 by 900 it did,
and with the setting left alone it does with fast graphics too. The cause is not found, so fast graphics leave
that setting alone.

The launcher itself was run once on the test project: the demo was up 17 s after the command, with fast graphics.
Not tried there: the real mouse and keyboard (the test clicks through code). A packaged build is described below.

**The processor ran at half speed.** During that run Windows' own counter of processor performance read 115% of the
nominal speed for the first seconds and 48 to 51% from then on, with a quarter of the processor in use. The laptop
was on mains with Windows' power mode at "Best power efficiency". Everything that waits for the processor follows
it: a tile took 4 to 6 s (1 s in the first run of the ground), 27 to 32 of the 49 tiles were in after 170 s, and the
block's toughness took 1.3 to 3.1 s (0.85 s). A second run did the same, 12 s in. Setting the power mode to "Best
performance" (Settings, System, Power and battery) is the first thing to try. Its effect is not measured yet.

**Stalls while a tile is made.** In one run in the editor with fast graphics, 12 s with the ground resting and 12 s
with tiles being made in turn, twice: with the ground resting none of 632 frames took over 80 ms (the slowest took
48 ms); with tiles being made 45 of 458 did (9.8%), up to 225 ms, at the same median of 32 to 33 ms. The frames a
tile arrived in were ordinary (27 to 44 ms in another run), so making its textures is not the cause: the stalls come
while a tile's network runs. Four threads for the networks in place of six changed nothing (101 slow frames in 55 s
against 111, and tiles no slower: 15 against 12). The integrated graphics share the processor's power and memory
with the network, which is the likely reason; that is not measured. As a game, 17 frames in 130 s took 120 to
210 ms. Switching from fast to full once took 1.8 s. So the live ground costs smoothness for as long as it is
filling, which at half processor speed is several minutes; View Radius 2 halves that.

**Earlier guess, withdrawn.** An earlier version of this page put slow runs down to the test window being behind
other windows. The editor does slow itself down when it is not in front, but not in the unattended runs the tests
use, so that was not the cause.

## Packaged as a standalone game

`unreal/package_slice_demo.ps1 -Project <the .uproject> -Out <a folder>` builds the demo as a Windows game that
runs without Unreal. It compiles the game, cooks the demo level and writes the game to `<Out>\Windows`; start it
with `Play breaking demo.bat` in that folder (Alt+F4 closes it). Keep `<Out>` outside OneDrive: the game is about 760 MB.
Close a running copy of the game before packaging over it.

The script adds three things the packager does not do by itself:

- the sim's data. The plugin reads `<Project>/SliceData` from outside `Content` at run time, so the packager does
  not take it along; the script copies it into the game
- a start file. The project's default map is Unreal's template, so `Play breaking demo.bat` names the demo level
- the ground's tile material. The ground loads it by name at run time, and the cook does not follow that, so the
  script has `Content/InfiniteTexture` cooked by name. Without it the generated tiles show Unreal's grey checker

Measured on the laptop:

- the first packaging took 46 minutes: 19 to compile and link the game, 27 to cook, nearly all of that compiling
  shaders for DirectX 12 and DirectX 11 with the processor at half speed. With the shaders cached, a second cook
  took 20 s
- a later run with nothing to compile took 3.4 minutes, 20 to 36 s of it the cook
- the game is 757 MB, 14 MB of it the sim's data
- this laptop cannot run DirectX 12 with shader model 6, so the game starts on DirectX 11. The stones are ready 7 s
  after the window opens. With the ground's tiles drawn and fast graphics it made 22 to 27 frames a second at
  1280 by 720, the graphics card taking 29 to 84 ms a frame

**A run that stops without an error.** Twice the packager stopped at "Cleaning Stage Directory", while it deleted
the staged copy of the run before (`Saved/StagedBuilds/Windows`), with exit code 0 and without "BUILD SUCCESSFUL".
The old game stayed where it was, so it looked like a run that had worked. A third-party antivirus was the active
one at the time. With it switched off and the staged folder deleted by hand first, packaging went through; which
of the two cured it was not separated. The script now deletes that folder itself and checks that the game's .pak
file was written by this run. The script as it stands has not been run from start to end: the game here was
packaged with the same steps by hand.

**The stone's material and DirectX 12.** The first cook warned that `M_SliceVolume` did not compile for DirectX 12
and that the default material would be used: its custom node read the volume with `Sample`, which a ray tracing
hit shader may not use. This laptop runs DirectX 11, where it compiled, so it did not show here; on a PC with a
graphics card the stones would have been grey. `setup_slice_sim.py` now writes `SampleLevel` (the volume has one
mip level, so the picture is the same). In a project set up before that, run
`py "<path>/setup_slice_sim.py" material` in the editor: it makes the material again and leaves the level and the
block in it as they are. After the change the cook has no warnings. Not checked: the game on a PC that runs
DirectX 12. For DirectX 11 the editor's log says the compiler's first attempt at this material failed and a second
route compiled it ("Cross-compiled shader to intermediate HLSL after first attempt crashed FXC"). That was so
before the shading was added and with the node written without branches, and the material draws as it should.

## Endless textures in Unreal (plugin `unreal/InfiniteTexture`)

`unreal/InfiniteTexture` runs the texture network inside the engine through NNE (ONNX Runtime, CPU by default) and
makes colour, height and normal maps of any region, as `region.py` and `maps.py` do. The hashed inputs are a C++
port of `noise.py` (fine and coarse noise, the parametric lattice, per-stage noise); change the two together.

Install into a project, build, then set up the level:

```
python scripts/unreal/export_unreal_texture.py --project C:/Users/me/UnrealProjects/MyProject --add-code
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
