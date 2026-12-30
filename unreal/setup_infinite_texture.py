"""Set up the endless texture in an Unreal project (run inside the editor: File > Execute Python Script, after
scripts/unreal/export_unreal_texture.py and a build with the InfiniteTexture plugin).

It bakes a small region of one texture to /Game/InfiniteTexture/Preview (the material's default textures, made by
the plugin itself, so their texture settings match what the plugin makes at run time), then makes
/Game/InfiniteTexture/M_InfiniteTextureTile, the material of the ground's tiles and of baked material instances:

  BaseColor  texture parameter, colour (sRGB), darkened in the hollows by Cavity
  Normal     texture parameter, normal map (Unreal's green-down convention, as the plugin writes it)
  Height     texture parameter, linear greyscale (0 low, 1 high)
  Cavity     how much the low parts are darkened (0: not at all)
  Roughness

Then it makes the level /Game/InfiniteTexture/L_InfiniteTextureDemo from the engine's basic template, removes the
template's floor and places an InfiniteTextureGround: press Play and fly around (W A S D, mouse, E and Q up and
down); new ground appears around the camera as it moves. Change the ground's Texture in its details to switch.

Pass a texture name as the first argument to start with another one: py "<path>/setup_infinite_texture.py" trail
"""

import sys

import unreal

FOLDER = "/Game/InfiniteTexture"
TEXTURE = sys.argv[1] if len(sys.argv) > 1 else "marble"
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()


def log(msg):
    unreal.log("[InfiniteTexture] " + msg)


def connect(a, out, b, ins):
    for i in ins:
        if mel.connect_material_expressions(a, out, b, i):
            return
    raise RuntimeError(f"could not connect {a.get_name()}.{out} to {b.get_name()} {ins}")


names = unreal.InfiniteTextureLibrary.get_texture_names("")
if not names:
    raise RuntimeError("no model found in Content/InfiniteTexture/Models: run "
                       "python scripts/unreal/export_unreal_texture.py --project <this project> first")
if TEXTURE not in names:
    log(f"{TEXTURE} is not in the model; using {names[0]} (the model has: {', '.join(names)})")
    TEXTURE = names[0]

# Default textures: a region the plugin bakes, so sampler types and texture settings match its run-time textures.
result = unreal.InfiniteTextureEditorLibrary.bake_textures(TEXTURE, 1000000, 0, 256, 256, f"{FOLDER}/Preview",
                                                           "Preview", False)
# Unreal's Python gives a function that returns a bool and has outputs back as its outputs, or None when it fails.
if not result:
    raise RuntimeError("could not bake the preview textures (the Output Log says why)")
assets = result[0]
by_name = {a.get_name(): a for a in assets}
color, normal = by_name["T_Preview_BaseColor"], by_name["T_Preview_Normal"]
height = by_name.get("T_Preview_Height")
log(f"baked {', '.join(by_name)} from {TEXTURE}")

path = f"{FOLDER}/M_InfiniteTextureTile"
mat = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else \
    tools.create_asset("M_InfiniteTextureTile", FOLDER, unreal.Material, unreal.MaterialFactoryNew())
mel.delete_all_material_expressions(mat)


def texture_param(name, tex, sampler, x, y):
    e = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameter2D, x, y)
    e.set_editor_property("parameter_name", name)
    e.set_editor_property("texture", tex)
    e.set_editor_property("sampler_type", sampler)
    return e


def scalar_param(name, value, x, y):
    e = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, x, y)
    e.set_editor_property("parameter_name", name)
    e.set_editor_property("default_value", value)
    return e


base = texture_param("BaseColor", color, unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, -900, -200)
nrm = texture_param("Normal", normal, unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL, -900, 150)
mel.connect_material_property(nrm, "RGB", unreal.MaterialProperty.MP_NORMAL)
rough = scalar_param("Roughness", 0.8, -400, 350)
mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
if height is not None:
    hgt = texture_param("Height", height, unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE, -900, 500)
    cavity = scalar_param("Cavity", 0.3, -900, 850)
    keep = mel.create_material_expression(mat, unreal.MaterialExpressionOneMinus, -650, 850)
    shade = mel.create_material_expression(mat, unreal.MaterialExpressionLinearInterpolate, -450, 600)
    shade.set_editor_property("const_b", 1.0)
    times = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -250, -100)
    connect(cavity, "", keep, ["Input", ""])
    connect(keep, "", shade, ["A"])
    connect(hgt, "R", shade, ["Alpha"])
    connect(base, "RGB", times, ["A"])
    connect(shade, "", times, ["B"])
    mel.connect_material_property(times, "", unreal.MaterialProperty.MP_BASE_COLOR)
else:
    mel.connect_material_property(base, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
mel.recompile_material(mat)
unreal.EditorAssetLibrary.save_loaded_asset(mat)
log("made " + path)

LEVEL = f"{FOLDER}/L_InfiniteTextureDemo"
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
if unreal.EditorAssetLibrary.does_asset_exist(LEVEL):
    levels.load_level(LEVEL)
elif not levels.new_level_from_template(LEVEL, "/Engine/Maps/Templates/Template_Default"):
    raise RuntimeError("could not make " + LEVEL)
log("level " + LEVEL)

actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
for a in actors.get_all_level_actors():
    label = a.get_actor_label()
    if label == "InfiniteGround" or (label.startswith("Floor") and isinstance(a, unreal.StaticMeshActor)):
        actors.destroy_actor(a)
ground = actors.spawn_actor_from_class(unreal.InfiniteTextureGround, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
ground.set_actor_label("InfiniteGround")
ground.set_editor_property("texture", TEXTURE)
ground.set_editor_property("tile_material", mat)
log(f"placed InfiniteGround ({TEXTURE}): press Play")
levels.save_current_level()
unreal.EditorAssetLibrary.save_directory(FOLDER)
