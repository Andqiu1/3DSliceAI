# Unreal

Four plugins for Unreal 5.9 and the scripts around them. [docs/architecture.md](../docs/architecture.md) says how they fit together.

| Folder | What it is | Its guide |
|---|---|---|
| `Village` | the abandoned village game | [Village/README.md](Village/README.md) |
| `SliceKit` | the SDK for other people's games, put together from the other three | [SliceKit/README.md](SliceKit/README.md) |
| `SliceSim` | a block of stone or a statue that is cut and broken | [docs/unreal-engine.md](../docs/unreal-engine.md) |
| `InfiniteTexture` | a ground whose texture is made around the camera | the last section of the same |

Run in a terminal: `make_village_game.py` (the whole village game, on Windows or on a Mac), `make_sdk.py` (the SliceKit plugin), `package_slice_demo.ps1` (a project's demos as a Windows game), `play_slice_demo.ps1` (the breaking demo in a game window, without the editor).

Run inside the editor with File > Execute Python Script; the two `make_` scripts run theirs by themselves: `setup_village.py` (after `scripts/unreal/export_unreal_village.py` and a build), then `setup_golems.py`; `setup_slice_sim.py` (after `scripts/unreal/export_unreal_sim.py` and a build), then `setup_slice_statue.py`; `setup_infinite_texture.py` (after `scripts/unreal/export_unreal_texture.py` and a build), then `setup_slice_ground.py`, which needs both; `setup_sdk.py` is run by `make_sdk.py`.
