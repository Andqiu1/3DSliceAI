"""Stand a statue beside the block in the breaking sim's demo level (run inside the editor: File > Execute Python
Script, after unreal/setup_slice_sim.py, with SliceData/statue/statue.shape in the project).

It places a second SliceBlockActor, "SliceStatue", that starts as the statue: the same stone as the block, cut to
the statue's shape, and as tall.  In Play the tools and the menu work on the stone looked at on foot, or clicked
from outside.  Run it again to move the statue: py "<path>/setup_slice_statue.py" <x> <y>
"""

import sys

import unreal

LEVEL = "/Game/SliceSim/L_SliceDemo"
# Beside the block and a little behind it as the view from outside starts, with 2.7 m between the two.
X = float(sys.argv[1]) if len(sys.argv) > 2 else 0.0
Y = float(sys.argv[2]) if len(sys.argv) > 2 else -420.0


def log(msg):
    unreal.log("[SliceStatue] " + msg)


levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
if not unreal.EditorAssetLibrary.does_asset_exist(LEVEL) or not levels.load_level(LEVEL):
    raise RuntimeError("no " + LEVEL + ": run unreal/setup_slice_sim.py first")
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
block = None
for a in actors.get_all_level_actors():
    if a.get_actor_label() == "SliceStatue":
        actors.destroy_actor(a)
    elif a.get_actor_label() == "SliceBlock":
        block = a
if block is None:
    raise RuntimeError("the level has no SliceBlock: run unreal/setup_slice_sim.py first")
at = block.get_actor_location()
statue = actors.spawn_actor_from_class(unreal.SliceBlockActor, unreal.Vector(at.x + X, at.y + Y, at.z), unreal.Rotator(0, 0, 0))
statue.set_actor_label("SliceStatue")
for name in ("volume_material", "block_name", "data_directory", "block_height"):   # the same stone as the block
    statue.set_editor_property(name, block.get_editor_property(name))
statue.set_editor_property("start_as_statue", True)
levels.save_current_level()
log(f"placed SliceStatue at ({at.x + X:.0f}, {at.y + Y:.0f}): press Play")
