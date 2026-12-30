# Scripts

Run them from the root of the repository, for example `python scripts/render/render.py --help`. Most take `--device auto|cpu|gpu`.

Each section below is one folder. A few scripts import another one; those that need one from another folder add that folder to their path at the top.

## train/

Train the networks, fit codes, and fetch or make what they learn from.

| Script | What it does |
|---|---|
| `train.py` | Train one shared model on several textures (diffuse), one learned code per texture |
| `train_universal.py` | Train ONE generator plus an exemplar encoder on many textures, so any new texture can be encoded in a single step (and then optionally refined: `render_maps.py --exemplar --normal --fit-steps N`; `fit_code.py` measures what refining gains) |
| `train_maps.py` | Train color and height together on one material's real maps |
| `train_solid.py` | Train a 3D solid texture from a material's 2D maps, with no 3D data |
| `fit_code.py` | Fit one texture's code with the universal generator frozen, starting from the encoder's guess |
| `fit_texture.py` | Add a new texture to a trained shared model by fitting only its code (generator frozen) |
| `train_refine.py` | Train the clean-up network on top of the exemplar patches (texsynth.refine) for regular and semi-regular textures |
| `fit_texture_kind.py` | Fit the regular / irregular detector (texsynth.texture_kind) on the labels in assets/labels/texture_kind.json, and save it where `extend_auto.py` reads it |
| `make_fracture_maps.py` | Simulate how each material breaks, and save the break as a new map aligned with its photo |
| `train_fracture.py` | Train the fracture network: a network that predicts how a slab of stone breaks |
| `train_fracture_fast.py` | Train small, fast fracture networks that copy a big one: one for whole faces, one for quick previews |
| `train_cracks.py` | Train the network that decides where the cracks of a hammer blow go |
| `train_village.py` | Train the village's materials into one small generator (brick, stone, plaster, roof tiles, cobbles, wood, ground); with `--names town` the office park's (concrete, asphalt, carpet, sheet metal) into a second one |
| `train_panel.py` | Train the network that breaks walls, roofs and floors (src/texsynth/panelnet.py) on simulated blows (panel.py) |
| `train_golem_body.py` | Train the golems' body network (texsynth.golem_body): what a mind wants in, the posture of the whole body out |
| `train_golems.py` | Train the golems' minds: 132 networks at once, in thousands of small yards (texsynth.golems), by proximal policy optimization |
| `fetch_vgg.py` | One-time download of the VGG-19 ImageNet weights used by the training loss |
| `fetch_polyhaven.py` | Download a varied set of CC0 diffuse maps from Poly Haven (https://polyhaven.com) as training textures |

## render/

Make textures and cut objects.

| Script | What it does |
|---|---|
| `render.py` | Render any region of the infinite texture from a trained model |
| `render_maps.py` | Diffuse, displacement and normal maps of any region, for a trained texture or for ANY photo (encoded on the fly) |
| `extend_texture.py` | Extend a texture photo to any region by copying patches of it on a hashed grid (texsynth.patches) |
| `extend_auto.py` | Extend any texture photo, choosing the extender by the kind of texture: patches with the clean-up network for regular ones, patches alone or the universal generator for irregular ones |
| `slice_demo.py` | Cut an object with a plane and export the exposed face for both halves |
| `cut_object.py` | Make an object, cut it several times with a saw or a hammer, and export every piece |

## measure/

| Script | What it does |
|---|---|
| `eval_universal.py` | How well does a universal model handle textures it never trained on? |
| `spec_report.py` | The measurements roadmap.md asks for, for a universal model, against a tiled-exemplar baseline |
| `maps_check.py` | How good are the generated height and normals? For textures the model never trained on (or --names), each encoded from its colour photo only |
| `repetition.py` | Repetition metric: autocorrelation of a large render (roadmap 'Repetition' row) |
| `scale_check.py` | Do generated textures have the same feature size as their exemplars? |
| `estimate_pitch.py` | Estimate the pitch of regular structure for every exemplar, and draw overlays to check it by eye |
| `pitch_check.py` | Does a model reproduce the regular structure (brick courses, tile joints, plank edges) of its exemplar? |
| `realism_check.py` | How easily a small network tells a model's output from the photo: a check that shares nothing with the training loss |
| `bump_check.py` | How noisy or bumpy renders are against their photo: the energy of the luminance in two detail bands |
| `compare_breaks.py` | Compare our broken stone faces with 3D scans of real ones |
| `time_wall_blow.py` | How long one hammer blow on a brick wall takes to simulate, and how long the network needs for the same wall |
| `contact_sheets.py` | Contact sheets: for every texture with a height map, the original and its normals next to the generated texture and its normals |
| `time_village_networks.py` | The village game's two networks on the processor and on a graphics card: how long they take, and whether both give the same |

## web/

What the project page loads.

| Script | What it does |
|---|---|
| `export_web.py` | Export a trained shared model for the in-browser demo (pages/assets/universal.js) |
| `export_block.py` | Generate a block of a trained solid texture for the cutting demo on the page |
| `export_fracture_web.py` | Export the fracture network for the page's cutting demo (pages/assets/fracture.js) |
| `export_cracks_web.py` | Export the crack network for the page's cutting demo (pages/assets/cracks.js) |
| `make_figures_web.py` | The pictures of the texture figures on the first page (pages/assets/figures.js) |
| `make_wall_web.py` | The brick wall on the first page and the network that breaks it (pages/assets/wall.js) |
| `make_real_or_game.py` | What the "Real or game?" page needs |
| `make_slide_images.py` | Render the example images used in pages/slides.html from a shared model checkpoint |
| `make_talk_images.py` | Render the pictures used in pages/presentation.html from a shared model checkpoint |

## unreal/

What the Unreal projects read. The scripts that build the game and the SDK are in the folder [unreal](../unreal/README.md) at the root.

| Script | What it does |
|---|---|
| `export_unreal_sim.py` | Put the cutting and breaking sim into an Unreal Engine project |
| `export_unreal_fast.py` | Give an Unreal project the fast versions of the networks |
| `export_unreal_texture.py` | Put the endless texture generator into an Unreal Engine project (plugin unreal/InfiniteTexture) |
| `export_unreal_village.py` | Write what the village (unreal/Village) reads at run time: its textures' generator and the network that breaks walls; with `--town` the office park's generator beside them |
| `export_village_photos.py` | Pack the five real photographs of old walls and roofs for the village game (unreal/Village) |
| `export_unreal.py` | Export what an Unreal Engine test project needs: networks as ONNX, ground pictures, blocks as volume slices |

## art/

Hands, plants and paint of the village game, and the statue's shape.

| Script | What it does |
|---|---|
| `make_village_hands.py` | Turns the 3D scan of a hand into the hands of the village game: thinned, given bones, bent into the poses the game shows |
| `make_village_plants.py` | Draw the plants of the village game: eight tufts of grass and eight twigs with leaves, by sums, not from photographs |
| `make_golem_paint.py` | Draw what the painted parts of the village's golems are made of: iron, leather, cloth, rope, leaves ..., by sums, not from photographs |
| `make_statue_shape.py` | Turn a statue's mesh into the shape the Unreal sim can start from in place of the whole block |

`slim_mesh.cpp` is a small mesh simplifier that `make_village_hands.py` compiles. `export_village_photos.py` changes a file that `export_unreal_village.py` writes, so run it after that one.
