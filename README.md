# Infinite Texture Synthesis

A class project by Andre Qiu and Ronchen Luo. We train small neural networks on photos of brick, wood, soil and other materials, so that a game can make its textures instead of storing pictures of them. Other networks predict how a wall or a block of stone breaks where it is hit. Both are used in a small Unreal game.

The [project page](https://andqiu1.github.io/3DSliceAI/) explains it with figures and demos that run in the browser.

![The village in the game: plastered and stone houses with tiled roofs around a well](pages/assets/game/village.jpg)

## Where to look

| | |
|---|---|
| Play the game | the [releases](https://github.com/Andqiu1/3DSliceAI/releases) have it for Windows and an older version for the Mac; [its README](unreal/Village/README.md) says how it works and how to build it |
| Use the breaking and the textures in another Unreal game | [SliceKit's guide](unreal/SliceKit/README.md) |
| See how the parts fit together | [docs/architecture.md](docs/architecture.md) |
| Cut and break blocks in Python | [docs/cutting-and-breaking.md](docs/cutting-and-breaking.md) |
| Find a script | [scripts/README.md](scripts/README.md) |
| Read our plan from the first day | [roadmap.md](roadmap.md) |

## Set up

Python 3.10 or newer with PyTorch. There is nothing to install from this repository itself.

```
pip install torch torchvision numpy pillow pytest
python -m pytest
```

Training, one of the tests and reading a photo of your own use VGG-19, a public network of 575 MB. PyTorch downloads it once, when it is first needed. Exporting networks to Unreal needs `onnx`, and `onnxruntime` to check what was exported.

## Make a texture

The trained networks are in `models/`. Marble, a million pixels from the start:

```
python scripts/render/render.py models/shared_7tex/model.pt --texture marble --x 1000000 --y -2000 --out marble.png
```

Color, height and normals from a photo of your own. The network has never seen it, so the result is a guess.

```
python scripts/render/render_maps.py models/universal_height/model.pt --exemplar photo.png --x 0 --y 0 --w 1024 --h 1024 --lit --out out/photo
```

Scripts take `--device auto`, `cpu` or `gpu`. `auto` uses the graphics card if PyTorch can: an NVIDIA card with a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/), or a Mac with Apple silicon.

## Folders

| Folder | What is in it |
|---|---|
| `index.html`, `pages/` | the project page: the front page, and the other pages with everything they load |
| `src/texsynth/` | the Python package: textures, cutting and breaking, golems |
| `scripts/` | what one runs: `train`, `render`, `measure`, `web`, `unreal`, `art` |
| `models/` | the trained networks that the page, the game and the tests load |
| `assets/` | photos of materials with their height and normal maps, simulated breaks, 3D scans, and labels |
| `unreal/` | four plugins for Unreal 5.9, and the scripts that build the game and the SDK |
| `docs/` | [documents](docs/README.md), with the reading reports from before the project in `docs/research` |
| `tests/` | the tests; those of the game compile its C++ |

## Sources

- Photos of materials: [Poly Haven](https://polyhaven.com) (CC0)
- The hands in the game: "Hand" by Artec 3D ([CC BY 4.0](assets/village/README.md))
- Scans of broken rocks that we compared ours with: Kristofer Marsch, TU Berlin ([CC BY 4.0](https://doi.org/10.14279/depositonce-9592.3))
