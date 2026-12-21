# Unreal Engine: how our pieces fit

Status: exploration. Nothing here has been tried inside the editor yet. Each route below lists what to test.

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
pieces follow `cut.js` line by line. The crack network runs on the CPU from the same `model.bin` as the browser. The
fracture network runs as `fracture.onnx` through NNE's ONNX Runtime on the CPU. The browser ray casts the pieces;
a game needs triangles, so each piece is meshed with marching cubes from the same inside test. Texture
coordinates hold each point's place in the block, so one material colors every piece from the block's volume
texture. The volume texture's alpha holds the stored height, and on the block's outer faces the material tilts the
normal by its slope, so the outside shows the height map as the browser does (the "Relief" parameter, set from the
block's stored depth). Each piece gets convex collision and falls under gravity (below).

Install into a project, build, then set up the level:

```
python scripts/export_unreal_sim.py --project C:/Users/me/UnrealProjects/MyProject --add-code
"C:/Users/me/Epic Games/UE_5.9/Engine/Build/BatchFiles/Build.bat" MyProjectEditor Win64 Development -Project="C:/Users/me/UnrealProjects/MyProject/MyProject.uproject" -WaitMutex
```

Then open the project and run `unreal/setup_slice_sim.py` from File > Execute Python Script (or type
`py "<path>/setup_slice_sim.py"` in the editor's Cmd box). It makes the material `M_SliceVolume` and a level
`/Game/SliceSim/L_SliceDemo` from the engine's basic template, places a `SliceBlockActor` in it and sets that
level's game mode to `SliceDemoGameMode`. In Play:

- left click uses the tool or a button of the menu; left drag turns the camera around the block; the wheel zooms
- H hammer, C chisel, S saw, V pick a piece, 1 2 3 how hard
- X (or Delete) deletes the picked piece, or the one under the mouse; F zooms in on the picked piece or shows them all
- G gravity on or off, O pieces apart or together (without gravity), Z undo, R new block

The menu in the top right corner shows the tool, how hard, gravity, the picked piece and its share of the block,
and the piece under the mouse; its buttons do the same as the keys. The last news is along the bottom.

With gravity (the default) the block is set down on the floor when play starts, and the pieces are simulated
bodies: they fall, knock into each other and come to rest. New pieces start where their parent was, and every
split adds 100 units a second (`PushApart`) to each of its new pieces, away from the crack; a chip gets it out of
the face. Friction comes from Unreal's default physical material (friction 0.7, bounce 0.3), with a little
damping, so a piece pushed along the floor slides about 7 units; measured, the two halves of a split ended about
19 units apart. Each bigger piece collides as six convex parts: k-means groups points inside the piece on a
coarse grid, and each group gets the hull of its points and of the surface vertices nearest to it. The parts
follow a broken face, so pieces that fit together do not push each other away. Without gravity the pieces hold
still, and "apart" slides them straight away from their cracks without turning them, so rough faces do not pass
through each other.

A big break is shown coarse first and made full afterwards. When a crack's face has more than `PreviewPixels`
pixels (16,384 by default), the fracture network first runs on the toughness slab averaged over 2 x 2 or 4 x 4
pixels (half or quarter resolution, whichever brings it under that), the polish runs at that size too, and the
heights are spread back over the face. Those pieces are meshed in cells twice as big and shown at once. The
surface keeps the face's colour, the crack's path and the full slab; a worker then runs the network and the
polish on the full slab, and when nothing else reads the sim the heights are swapped in and the pieces on that
break are meshed again. The full break is the same as one worked out in full at once. The fracture network
scales the break by a third (`StonePredicted`), so coarse and full differ by a few voxels and the pieces stay as
they are; their motion is kept when their collision is made again. Tools stay usable meanwhile: a blow during a
refinement waits only for the network it is using. Chips are small and are always worked out in full.

Each tool logs where its time went (lines starting `Networks:`, `Meshes:` and `Refined:` in the output log).
Measured on this laptop (i7-1360P, Iris Xe, CPU only). The first three rows were on battery with Zoom running,
which made the same blow take anywhere from 3.4 to 7.5 s:

| Action | Before | Now |
| --- | --- | --- |
| hammer blow that splits in two | 18.9 s | 3.4 to 7.5 s (networks 2.1 to 6.2 s, meshes about 1 s) |
| chisel chip | 8.7 s | 1.7 to 2.4 s (networks 0.3 s) |
| hammer blow, 4 cracks | 15.2 s | 6.6 to 6.8 s (networks 4.9 s, meshes 1.2 to 1.7 s) |
| split in two, coarse first, plugged in | | pieces shown after 1.6 s (networks 1.0 s, of which the slab 0.65 s and the quarter-resolution network 0.13 s; meshes 0.5 s); full break 2.3 s later (network 0.9 s, polish 0.4 s, meshes 0.7 s) |

"Before" is the first version with physics, whose collision came from `FConvexDecomposition3` (7.6 s a piece).
Most of what is left is the fracture network itself at full resolution: 0.9 to 4 s for one face of about 340 by
340 pixels. Python's ONNX Runtime takes as long for the same input on this laptop, so NNE adds nothing to it. A
tool is refused while the last one is still being worked out or meshed.

| Class | What it does |
| --- | --- |
| `FSliceSim` (`SliceSimCore`) | the block, the record, the layout of the pieces, the exact ray pick, blows and chips |
| `FSliceCrackNet` | the crack network: the map around the blow, the network, tracing the cracks |
| `FSliceFractureNet` | the toughness of the struck face, `fracture.onnx` through NNE, the polish |
| `SliceMesher` | marching cubes per piece (following the surface from seeds), simplification, the volume texture coordinates, the convex parts |
| `ASliceBlockActor` | loads `SliceData`, keeps one dynamic mesh per piece, physics, picking and deleting, runs the networks and meshing on worker threads |
| `ASliceDemoController`, `ASliceDemoHUD` | the camera, the keys above and the menu |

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

## How Nanite relates

Checked in the 5.9 engine source:

- Nanite data is built only in the editor. The Nanite builder is an editor module (`Engine/Source/Developer`), and
  a static mesh built while a game runs is built without Nanite (`UStaticMesh::BuildFromMeshDescriptions` does a fast
  build there). Dynamic meshes (`UDynamicMeshComponent`) have no Nanite path at all.
- So pieces made by a blow while the game runs cannot be Nanite. The plugin uses dynamic meshes for them, with a
  triangle limit per piece (`MaxTrianglesPerPiece`) and the marching cubes cell size (`MeshCellVoxels`) to keep them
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
