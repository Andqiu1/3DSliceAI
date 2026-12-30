# Infinite Texture Synthesis

A texture generator that produces any region of an unbounded texture on demand: no tiling, the same output every time, and the same cost at coordinate 0 or 1,000,000. A small fully convolutional network turns a hashed random field into material maps, so neighboring regions agree at their edges without stitching or shared state. One model covers many materials, selected by a learned per-texture embedding.

The spec and the five-day roadmap are in [roadmap.md](roadmap.md). This file summarizes them; `roadmap.md` wins where they differ.

## Commands

```
python -m pytest            # all tests
python -m pytest -k seam    # one group
```

No install step is needed: pytest adds `src/` to the path (see `pyproject.toml`). Dependencies are `torch`, `torchvision`, `numpy`, `pillow`, `pytest`.

## Layout

- `roadmap.md` — the project spec, daily goals and exit checks.
- `src/texsynth/` — the package. `data.py` loads exemplars and samples random crops. The texture model itself (`noise.py`, `model.py`, `region.py`, `maps.py`, the encoder, the exemplar patches) is described under "Textures" in `docs/architecture.md`.
  `slicing.py` textures the face a cut exposes, `solid.py` is the 3D solid texture (the 2D design on a 3D lattice, with the same seam tests), `normals.py` computes normal maps from height, `fracture.py` simulates a break as the least-energy surface through a slab, and `objects.py` is the record of an object and its pieces (seed, frame, list of saw and hammer cuts) for cutting more than once (`Piece.strike` is a blow at a point, whose cracks spread from it): the outside of a new object and the faces a cut expose both come from the 3D solid, so they continue into each other (`cube.py` pads outer faces for an atlas; the 2D texture model can still make the outside, without that). `toughness.py` builds the toughness of the stone around a struck face, and `fracnet.py` is the network that predicts the break from it (stone only, trained by `scripts/train/train_fracture.py` on the solver in `fracture.py`). `cracks.py` is the network that decides how many cracks a blow makes and where they go, trained by `scripts/train/train_cracks.py` on the blows simulated in `blow.py`.
  `panel.py` simulates a blow on a thin wall, roof or floor (joints, grain, tools) and `panelnet.py` is the network that learned it, trained by `scripts/train/train_panel.py`. `tile.py` makes repeating tiles from the texture model for the village game, whose model `scripts/train/train_village.py` trains.
  `golem_body.py` is the network that moves the village's golems (`scripts/train/train_golem_body.py`), `golems.py` the yard in which they learned to live together, with their networks, and `golem_guide.py` the lessons they begin with (`scripts/train/train_golems.py`); `VillageGolemMind.cpp` mirrors the yard's rules, so change both together (`tests/test_golems.py`, `docs/golems.md`).
- `unreal/` — Unreal 5.9 plugins and their setup scripts: `SliceSim` (the block to break), `InfiniteTexture` (the partner's ground), and `Village`, the abandoned village game (see `unreal/Village/README.md`). It has two ways to play, the free village and the wrecking day (`VillageRush`, `docs/wrecking-day.md`); its menus, sheets, bank and playing screen are in `VillageScreens.cpp` (the day's clock, jobs and gifts in `FVillageRush::Draw`), with the colours, sizes and distances they share in `VillageLook.h`; in `VillageTour.cpp` and `VillageDeeds.cpp` the game plays itself, for tests. `unreal/make_village_game.py` makes the whole village game from this repository, on Windows or on a Mac (project, networks, build, level, packaging). `scripts/unreal/export_unreal_village.py` writes the village's networks, `scripts/unreal/export_village_photos.py` cuts CC0 photographs into single stones for its walls and roofs, `scripts/art/make_village_plants.py` draws its grass and leaves, `scripts/art/make_golem_paint.py` the textures of what golems wear. `unreal/SliceKit` is the SDK: one plugin that `unreal/make_sdk.py` puts together from these three and its own small module, with Blueprint actors for breakable walls, houses and blocks, for use in other people's games (`unreal/SliceKit/README.md` is their guide). Code that both use must not assume a village: `AVillageActor::bLand` tells. `VillagePlan`, `VillageBreak`, `VillageTree`, `VillageScenery` and `VillageGolemBody`, `VillageGolemMind`, `VillageGolemRig` (with `VillageGolem.h` and `VillageDraw.h`) have no Unreal in them (`VillageGolems`, with an s, is the Unreal keeper); run `unreal/Village/Tests` on many seeds after changing them. A world is a kind of place and a seed: `VillagePlan` also plans the office park (`Place::Offices`, tested by `Tests/office_test.cpp`), and no village may change when another kind of place does.
- `tests/` — pytest suite. `test_materials.py` tests each of the 40 materials (the 22 of the village and the SDK, and the 18 of the office park), breaking (it compiles the game's own C++) and texture; add a line there for a new one. `test_site.py` and `test_docs.py` check the links, ids and tokens of the site and the paths named in the documents.
- `assets/fracture/` — simulated break height maps (and a synthesized end-grain face for wood) made by `scripts/train/make_fracture_maps.py`. Not photographs.
- `assets/village/hands.bin` — the hands of the village game, from a CC BY 4.0 scan by Artec 3D that must stay credited (`scripts/art/make_village_hands.py`).
- `assets/materials/<material>_<kind>.png` — CC0 exemplars, 1024x1024, for eight materials (`carved_layer_stack`, `dark_rock`, `desert_sand`, `marble`, `osb`, `pine`, `soil`, `trail`). `diff` is 8-bit RGB color, `disp` is 16-bit grayscale height, `nor` is 16-bit RGB OpenGL normals.
- `assets/polyhaven/` — CC0 textures from Poly Haven. `manifest.json` lists the 192 textures fetched with `scripts/train/fetch_polyhaven.py` (150 by its seeded pick, 42 with `--add`; a run without `--add` or `--maps` writes the manifest anew, so do not run it so in this folder); 15 of them are in git: the 14 that `scripts/train/train_village.py` names and `tree_bark_03`. `assets/statue/` is the bust for the Unreal block (its README has the source). `assets/labels/texture_labels.json`, `texture_kind.json` and `lattice_layouts.json` are labels set by hand for the texture training.
- `index.html` and `pages/` — the GitHub Pages site, published from the root of `main`. The front page is `index.html` at the root (https://andqiu1.github.io/3DSliceAI/), every other page and all it loads are in `pages/`, and `pages/index.html` only forwards old links. The front page is the overview for any reader, built on the project's two points (textures are heavy and ours are made on the spot; breaking is slow to work out and ours is learned) and with few details; its figures answer the reader (`assets/figures.js`, `assets/wall.js`) and are ordinary pictures without scripts. `demos.html` has the two full demos, `game.html` is the game's own page, `details.html` holds the numbers, the tests and the plan, `architecture.html` the networks' architecture as a page. Every page links `assets/tokens.css` first: the design tokens of the whole site (colors, fonts, type sizes, the scale of distances, borders, corners). A stylesheet writes out no such value of its own, only the sizes of single drawings, grid columns and breakpoints, so change the look there. `index.html`, `demos.html`, `game.html`, `details.html`, `real.html` and `quiz.html` share `assets/style.css`; `architecture.html`, `presentation.html` and `slides.html` have stylesheets of their own on the same tokens. `presentation.html` is the class presentation with two live demos, `slides.html` the older technical slides. `quiz.html` asks for the photo among textures, `real.html` for the photograph beside one that was made: `assets/real-worker.js` cuts pieces out of scans and runs the village's network (`assets/model_village/`, from `scripts/web/export_web.py`), lit alike, and `scripts/web/make_real_or_game.py` prepares the scans and the walls from the game. Its answers hold recipes from which `texsynth` makes the same pictures again. `assets/universal.js` mirrors `noise.py` and must stay exact. `assets/fracture.js` mirrors `toughness.py` and `fracnet.py`: change them together and run `scripts/web/export_fracture_web.py`. `assets/cracks.js` mirrors `cracks.py`, with `scripts/web/export_cracks_web.py`. `assets/wall-net.js` runs `panelnet.py` for the brick wall of the first page (`scripts/web/make_wall_web.py`, `tests/test_wall_web.py`), and `scripts/web/make_figures_web.py` makes the pictures in `assets/made/`.
- `docs/`: documents, listed in `docs/README.md`. `docs/architecture.md` is the map of the whole project; keep it true when a part changes. `scripts/README.md` lists the scripts, which lie in folders by purpose (`train`, `render`, `measure`, `web`, `unreal`, `art`). `models/` holds the trained networks in use.
- `docs/research/` — a findings-only survey of prior work on the spec's topics, and a reading report on natural fracture surfaces with suggestions, each with its source notes.

## Design rules that keep the guarantees

These come from the spec. Breaking one breaks seamlessness or determinism, so check them on every model change.

- **Noise:** an integer hash of each lattice cell (x, y) and a world seed gives a random vector per cell. Use 64-bit integer coordinates so results are exact at any distance.
- **Generator:** about 6 to 8 convolution layers, roughly 1 to 1.5 million parameters for one texture. It outputs diffuse (color) and displacement (height); the normal map is computed from the displacement. No normalization layers, no attention, no global pooling. Each output pixel may depend only on a bounded neighborhood of noise.
- **Multi-scale noise:** coarser hashed lattices feed deeper layers to give large-scale structure without a larger receptive field.
- **Conditioning:** a learned embedding per texture modulates the generator.
- **Training:** random generated patches against random exemplar crops, with a sliced Wasserstein loss on the stacked diffuse and displacement channels so the maps stay aligned. Gram-matrix loss is the fallback. No paired data.
- **Region generation:** hash the noise for the region plus a halo equal to the receptive field, run the network, crop. Region origins align to the network's total stride.
- **Output:** quantize to 8 bits to reduce floating-point drift. Bitwise equality across different devices is not guaranteed, so the demo runs on one fixed runtime.

## Tests the spec requires

- **Seam test:** overlapping regions generated independently match exactly (within float tolerance) on every map. It must pass before training work matters, and it runs on every change.
- **Determinism:** repeated runs and far offsets (around 10^6) give identical output.
- **Map consistency:** normals computed from the generated displacement match the exemplar's normals, and lit renders look right as the light moves.
- Also measured and reported against a tiled-exemplar baseline: texture fidelity (sliced Wasserstein or Gram distance), repetition (no periodic autocorrelation peaks), model size against source texture size, time for a 1024x1024 region.

## Scope

Guaranteed core, in order: hash noise, the 2D generator, a passing seam test; diffuse, displacement and normal maps trained jointly on one texture, then one shared model for 5 to 10 or more textures; an infinite-pan viewer plus measured size and speed.

Stretch goals, in priority order, none allowed to put the core at risk: fitting a new embedding for an unseen texture with the generator frozen; paint-a-map terrain blending; real-time generation inside Unreal Engine through its Neural Network Engine; an exemplar encoder; 3D solid textures.

Unreal Engine is the showcase, added after the core works. The planned route exports generated tiles as images and applies them to a landscape or plane, with the displacement map driving Nanite tessellation and a normal-map-only fallback kept ready.

## Conventions

- Write device-agnostic PyTorch (`device` passed in or taken from the input). Scripts take `--device auto|cpu|gpu` and resolve it with `texsynth.device.pick_device`; call `use_exact_gpu_math()` before generating regions.
- Tensors are float32, channels first, values in [0, 1].
