"""Set up the cutting and breaking sim in the open level of an Unreal project (run inside the editor:
File > Execute Python Script, after scripts/unreal/export_unreal_sim.py and a build with the SliceSim plugin).

It makes /Game/SliceSim/M_SliceVolume, a material that colors a piece from the block's volume texture at
(UV0.x, UV0.y, UV1.x), lights the outer faces of the block from the height the volume stores in alpha (as the
browser demo does), and tints a piece blue by the "Picked" parameter (1 for the picked piece, less for the one under
the mouse).  It places one SliceBlockActor, and makes SliceDemoGameMode the level's game mode, so Play shows the
block with the demo's tools and menu; the block sets itself down on the floor and its pieces fall.  All of it goes in
its own level, /Game/SliceSim/L_SliceDemo (made from the engine's basic template the first time), so no other level
is changed.

In a project that is already set up, `py "<path>/setup_slice_sim.py" material` makes the material again and leaves
the level and the block in it as they are.
"""

import sys

import unreal

ONLY_MATERIAL = len(sys.argv) > 1 and sys.argv[1] == "material"

FOLDER = "/Game/SliceSim"
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()


def log(msg):
    unreal.log("[SliceSim] " + msg)


# N is the mesh normal in the block's axes; UVW the place in the volume; Dim its voxels along the block's x, y, z;
# Deep the voxels of depth a stored height of 1 stands for; Broken is 1 on a face a break made.  On an outer face
# (normal along an axis, on the box's side) the slope over two voxels gives the normal, as cut.js does.  A broken
# face gets the same from the stone it cuts through, along two directions that lie in the face: its large shape is
# in the mesh, but the mesh's cells are two voxels, and without the grain a break looked polished.  It gets
# three tenths of it: in full, the soft shapes of the stored height covered the flat chips and hard creases of the
# mesh, and a break looked rounded.  Anywhere else (the skin of a statue) N comes back as it was.
# The fourth number shades the face by its height: a place lower than the stone three voxels around it is darker,
# a higher one a little lighter (1 on any other face).  A normal alone shows only where the light strikes the face
# at a low angle: lit from straight on, or in shadow, the face looked flat.  The slope is drawn 1.6 times as steep
# as it is for the same reason.
# The texture is read with SampleLevel: a ray tracing hit shader may not use Sample, and with it the material did
# not compile for DirectX 12 when the project was cooked.  The volume has one mip level, so the result is the same.
# For DirectX 11 the log says "Cross-compiled shader to intermediate HLSL after first attempt crashed FXC" when
# this material compiles: the compiler's first attempt fails and Unreal's second route compiles it.  That was so
# with branches in this code and is so without them, and the material draws as it should.
OUTER_CODE = """
float3 a = abs(N);
float onZ = (a.z >= a.x && a.z >= a.y) ? 1.0 : 0.0;
float onX = (1.0 - onZ) * ((a.x >= a.y) ? 1.0 : 0.0);
float onY = 1.0 - onZ - onX;
float3 n0 = float3(onX * sign(N.x), onY * sign(N.y), onZ * sign(N.z));
float3 ta = float3(1.0 - onX, onX, 0.0);
float3 tb = float3(0.0, onZ, 1.0 - onZ);
float3 side = min(UVW, 1.0 - UVW) * Dim.xyz;
float edge = onX * side.x + onZ * side.y + onY * side.z;
bool outer = Deep > 0.0 && max(a.x, max(a.y, a.z)) >= 0.97 && edge <= 1.5;
float3 nb = N / max(length(N), 0.001);
float3 fa = ta - nb * dot(ta, nb);
fa = fa / max(length(fa), 0.001);
float3 fb = cross(nb, fa);
float3 nn = outer ? n0 : nb;
float3 ua = outer ? ta : fa;
float3 ub = outer ? tb : fb;
float amount = outer ? 1.0 : ((Broken > 0.5 && Deep > 0.0) ? 0.3 : 0.0);
float3 sa = float3(ua.x / Dim.x, -ua.z / Dim.y, ua.y / Dim.z);
float3 sb = float3(ub.x / Dim.x, -ub.z / Dim.y, ub.y / Dim.z);
float ga = 0.5 * Deep * (Tex.SampleLevel(TexSampler, UVW + sa, 0).a - Tex.SampleLevel(TexSampler, UVW - sa, 0).a);
float gb = 0.5 * Deep * (Tex.SampleLevel(TexSampler, UVW + sb, 0).a - Tex.SampleLevel(TexSampler, UVW - sb, 0).a);
float around = 0.25 * (Tex.SampleLevel(TexSampler, UVW + 3.0 * sa, 0).a + Tex.SampleLevel(TexSampler, UVW - 3.0 * sa, 0).a
    + Tex.SampleLevel(TexSampler, UVW + 3.0 * sb, 0).a + Tex.SampleLevel(TexSampler, UVW - 3.0 * sb, 0).a);
float hollow = Deep * (Tex.SampleLevel(TexSampler, UVW, 0).a - around);
float3 tilted = nn - amount * 1.6 * (ga * ua + gb * ub);
return float4(tilted / max(length(tilted), 0.001), clamp(1.0 + amount * 0.3 * hollow, 0.55, 1.15));
"""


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
broken = mel.create_material_expression(mat, unreal.MaterialExpressionComponentMask, -800, 300)   # 1 on a break
broken.set_editor_property("r", False)
broken.set_editor_property("g", True)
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
shaded = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -250, 0)
connect(uv1, "", mask, ["Input", ""])
connect(uv1, "", broken, ["Input", ""])
connect(uv0, "", uvw, ["A"])
connect(mask, "", uvw, ["B"])
connect(uvw, "", sample, ["Coordinates", "UVs", ""])
connect(picked, "", share, ["A"])
connect(sample, "RGB", shaded, ["A"])
connect(shaded, "", lerp, ["A"])
connect(blue, "", lerp, ["B"])
connect(share, "", lerp, ["Alpha"])
mel.connect_material_property(lerp, "", unreal.MaterialProperty.MP_BASE_COLOR)

# The outer faces: a slice of the solid like any cut, so they take the height stored there, standing out of the face.
# The normal is worked out in the block's own axes (Unreal X, Y, Z = the block's x, z, y) and handed over in world
# space.  A broken face takes its mesh normal, tilted by the grain of the stone it cuts through.
heights = mel.create_material_expression(mat, unreal.MaterialExpressionTextureObjectParameter, -1000, 600)
heights.set_editor_property("parameter_name", "Heights")
heights.set_editor_property("texture", default)
relief = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -1000, 750)
relief.set_editor_property("parameter_name", "Relief")
relief.set_editor_property("default_value", 0.0)
dim = mel.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -1000, 850)
dim.set_editor_property("parameter_name", "Dim")
dim.set_editor_property("default_value", unreal.LinearColor(224.0, 160.0, 160.0, 0.0))
vnormal = mel.create_material_expression(mat, unreal.MaterialExpressionVertexNormalWS, -1000, 1000)
to_local = mel.create_material_expression(mat, unreal.MaterialExpressionTransform, -800, 1000)
to_local.set_editor_property("transform_source_type", unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD)
to_local.set_editor_property("transform_type", unreal.MaterialVectorCoordTransform.TRANSFORM_LOCAL)
outer = mel.create_material_expression(mat, unreal.MaterialExpressionCustom, -500, 700)
outer.set_editor_property("description", "OuterFaceNormal")
outer.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT4)
def custom_input(name):
    i = unreal.CustomInput()   # Unreal's Python structs take no keyword arguments
    i.set_editor_property("input_name", name)
    return i


outer.set_editor_property("inputs", [custom_input(n) for n in ("UVW", "N", "Dim", "Deep", "Tex", "Broken")])
outer.set_editor_property("code", OUTER_CODE)
facing = mel.create_material_expression(mat, unreal.MaterialExpressionComponentMask, -380, 700)   # the normal
shade = mel.create_material_expression(mat, unreal.MaterialExpressionComponentMask, -380, 450)    # the shade
for part, channels in ((facing, "rgb"), (shade, "a")):
    for channel in "rgba":
        part.set_editor_property(channel, channel in channels)
to_world = mel.create_material_expression(mat, unreal.MaterialExpressionTransform, -250, 700)
to_world.set_editor_property("transform_source_type", unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL)
to_world.set_editor_property("transform_type", unreal.MaterialVectorCoordTransform.TRANSFORM_WORLD)
unit = mel.create_material_expression(mat, unreal.MaterialExpressionNormalize, -100, 700)
connect(vnormal, "", to_local, ["Input", ""])
connect(uvw, "", outer, ["UVW"])
connect(to_local, "", outer, ["N"])
connect(dim, "", outer, ["Dim"])
connect(relief, "", outer, ["Deep"])
connect(heights, "", outer, ["Tex"])
connect(broken, "", outer, ["Broken"])
connect(outer, "", facing, ["Input", ""])
connect(outer, "", shade, ["Input", ""])
connect(shade, "", shaded, ["B"])
connect(facing, "", to_world, ["Input", ""])
connect(to_world, "", unit, ["VectorInput", "Input", ""])
mel.connect_material_property(unit, "", unreal.MaterialProperty.MP_NORMAL)
mat.set_editor_property("tangent_space_normal", False)
rough = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -100, 300)
rough.set_editor_property("r", 0.65)
mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
mel.recompile_material(mat)
log("made " + path)
unreal.EditorAssetLibrary.save_loaded_asset(mat)

if ONLY_MATERIAL:
    log("the material only: the level is as it was")
else:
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
