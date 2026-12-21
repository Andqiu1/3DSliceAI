"""Set up the cutting and breaking sim in the open level of an Unreal project (run inside the editor:
File > Execute Python Script, after scripts/export_unreal_sim.py and a build with the SliceSim plugin).

It makes /Game/SliceSim/M_SliceVolume, a material that colors a piece from the block's volume texture at
(UV0.x, UV0.y, UV1.x) and tints it blue where the "Picked" parameter is 1, places one SliceBlockActor, and
makes SliceDemoGameMode the level's game mode, so Play shows the block with the demo's tools.  All of it goes in
its own level, /Game/SliceSim/L_SliceDemo (made from the engine's basic template the first time), so no other level
is changed.
"""

import unreal

FOLDER = "/Game/SliceSim"
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()


def log(msg):
    unreal.log("[SliceSim] " + msg)


def connect(a, out, b, ins):
    for i in ins:
        if mel.connect_material_expressions(a, out, b, i):
            return
    raise RuntimeError(f"could not connect {a.get_name()}.{out} to {b.get_name()} {ins}")


# A volume texture for the parameter's default: the material does not compile without one.
default = None
for path in ("/Game/SliceAI/VT_Marble", f"{FOLDER}/VT_Default"):
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        default = unreal.load_asset(path)
        break
if default is None:
    default = tools.create_asset("VT_Default", FOLDER, unreal.VolumeTexture, unreal.VolumeTextureFactory())

path = f"{FOLDER}/M_SliceVolume"
mat = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else \
    tools.create_asset("M_SliceVolume", FOLDER, unreal.Material, unreal.MaterialFactoryNew())
mel.delete_all_material_expressions(mat)
uv0 = mel.create_material_expression(mat, unreal.MaterialExpressionTextureCoordinate, -1000, 0)
uv1 = mel.create_material_expression(mat, unreal.MaterialExpressionTextureCoordinate, -1000, 150)
uv1.set_editor_property("coordinate_index", 1)
mask = mel.create_material_expression(mat, unreal.MaterialExpressionComponentMask, -800, 150)
mask.set_editor_property("r", True)
mask.set_editor_property("g", False)
uvw = mel.create_material_expression(mat, unreal.MaterialExpressionAppendVector, -600, 50)
sample = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameterVolume, -400, 0)
sample.set_editor_property("parameter_name", "Volume")
sample.set_editor_property("texture", default)
picked = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -400, 300)
picked.set_editor_property("parameter_name", "Picked")
picked.set_editor_property("default_value", 0.0)
blue = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -400, 450)
blue.set_editor_property("constant", unreal.LinearColor(0.068, 0.163, 0.323, 1.0))
share = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -200, 300)
share.set_editor_property("const_b", 0.45)
lerp = mel.create_material_expression(mat, unreal.MaterialExpressionLinearInterpolate, -100, 100)
connect(uv1, "", mask, ["Input", ""])
connect(uv0, "", uvw, ["A"])
connect(mask, "", uvw, ["B"])
connect(uvw, "", sample, ["Coordinates", "UVs", ""])
connect(picked, "", share, ["A"])
connect(sample, "RGB", lerp, ["A"])
connect(blue, "", lerp, ["B"])
connect(share, "", lerp, ["Alpha"])
mel.connect_material_property(lerp, "", unreal.MaterialProperty.MP_BASE_COLOR)
rough = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -100, 300)
rough.set_editor_property("r", 0.65)
mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
mel.recompile_material(mat)
log("made " + path)

LEVEL = f"{FOLDER}/L_SliceDemo"
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
if unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
    levels.load_level(LEVEL)
elif not levels.new_level_from_template(LEVEL, "/Engine/Maps/Templates/Template_Default"):
    raise RuntimeError("could not make " + LEVEL)
log("level " + LEVEL)

actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
for a in actors.get_all_level_actors():
    if a.get_actor_label() == "SliceBlock":
        actors.destroy_actor(a)
block = actors.spawn_actor_from_class(unreal.SliceBlockActor, unreal.Vector(0, 0, 150), unreal.Rotator(0, 0, 0))
block.set_actor_label("SliceBlock")
block.set_editor_property("volume_material", mat)
log("placed SliceBlock")

world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
world.get_world_settings().set_editor_property("default_game_mode", unreal.SliceDemoGameMode)
log("the level's game mode is SliceDemoGameMode: press Play")
levels.save_current_level()
unreal.EditorAssetLibrary.save_directory(FOLDER)
