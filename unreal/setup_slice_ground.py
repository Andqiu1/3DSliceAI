"""Give the breaking sim's demo level an endless dirt ground (run inside the editor: File > Execute Python Script).

It needs both plugins built into the project and their own setup scripts run first: unreal/setup_slice_sim.py
(the level /Game/SliceSim/L_SliceDemo) and unreal/setup_infinite_texture.py (the tile material).

In the level it places an InfiniteTextureGround, which makes the texture in square tiles around the camera as it
moves, and keeps the level's floor under it:

  the tiles   drawn half a unit above the floor, without collision.  They appear a moment after play starts, so
              they cannot be what the block is set down on.
  the floor   still what the block, its pieces and the person stand on, stretched to a kilometre each way.  The
              tiles reach only a few tiles from the camera, so beyond them the floor shows a region of the same
              texture that the generator made once, repeated in mirror image so that it has no hard edges.

Pass a texture name to use another one: py "<path>/setup_slice_ground.py" trail
"""

import sys

import unreal

LEVEL = "/Game/SliceSim/L_SliceDemo"
FOLDER = "/Game/SliceSim/Ground"
TILE_MATERIAL = "/Game/InfiniteTexture/M_InfiniteTextureTile"
TEXTURE = sys.argv[1] if len(sys.argv) > 1 else "soil"
TILE_SIZE = 400.0      # world units a tile covers (the plugin's default): a pixel is 1.56 units, a voxel of the block 1.125
TILE_PIXELS = 256
VIEW_RADIUS = 3        # tiles on each side of the camera's: 7 x 7 tiles, 14 m each way
FLOOR_HALF = 100000.0  # the floor is stretched to reach this far each way (1 km), so walking does not come to an edge
FAR_PIXELS = 1024      # the side of the region baked for the floor beyond the tiles
LIFT = 0.5             # how far above the floor the tiles are drawn

mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
eal = unreal.EditorAssetLibrary


def log(msg):
    unreal.log("[SliceGround] " + msg)


def connect(a, out, b, ins):
    for i in ins:
        if mel.connect_material_expressions(a, out, b, i):
            return
    raise RuntimeError(f"could not connect {a.get_name()}.{out} to {b.get_name()} {ins}")


if not eal.does_asset_exist(TILE_MATERIAL):
    raise RuntimeError("no " + TILE_MATERIAL + ": run unreal/setup_infinite_texture.py first")
if not eal.does_asset_exist(LEVEL):
    raise RuntimeError("no " + LEVEL + ": run unreal/setup_slice_sim.py first")
names = unreal.InfiniteTextureLibrary.get_texture_names("")
if TEXTURE not in names:
    raise RuntimeError(f"the model has no texture {TEXTURE} (it has: {', '.join(names)})")

# The floor beyond the tiles: a region of the same texture, baked once and repeated in mirror image.
baked = unreal.InfiniteTextureEditorLibrary.bake_textures(TEXTURE, 1000000, 0, FAR_PIXELS, FAR_PIXELS, FOLDER, "GroundFar", False)
if not baked:
    raise RuntimeError("could not bake the far ground (the Output Log says why)")
by_name = {a.get_name(): a for a in baked[0]}
color, height = by_name["T_GroundFar_BaseColor"], by_name.get("T_GroundFar_Height")
for tex in (color, height):
    if tex is not None:
        tex.set_editor_property("address_x", unreal.TextureAddress.TA_MIRROR)
        tex.set_editor_property("address_y", unreal.TextureAddress.TA_MIRROR)
        eal.save_loaded_asset(tex)

path = f"{FOLDER}/M_SliceGroundFar"
far = unreal.load_asset(path) if eal.does_asset_exist(path) else \
    tools.create_asset("M_SliceGroundFar", FOLDER, unreal.Material, unreal.MaterialFactoryNew())
mel.delete_all_material_expressions(far)
world = mel.create_material_expression(far, unreal.MaterialExpressionWorldPosition, -1500, 0)
flat = mel.create_material_expression(far, unreal.MaterialExpressionComponentMask, -1300, 0)
flat.set_editor_property("r", True)
flat.set_editor_property("g", True)
flat.set_editor_property("b", False)
flat.set_editor_property("a", False)
period = mel.create_material_expression(far, unreal.MaterialExpressionConstant, -1300, 150)
period.set_editor_property("r", FAR_PIXELS * TILE_SIZE / TILE_PIXELS)   # the world size of the baked region
uv = mel.create_material_expression(far, unreal.MaterialExpressionDivide, -1100, 50)
connect(world, "", flat, ["Input", ""])
connect(flat, "", uv, ["A"])
connect(period, "", uv, ["B"])
base = mel.create_material_expression(far, unreal.MaterialExpressionTextureSample, -850, -100)
base.set_editor_property("texture", color)
base.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
connect(uv, "", base, ["UVs", "Coordinates"])
if height is not None:   # darker in the hollows, as the tiles' own material does it (its Cavity of 0.3)
    hgt = mel.create_material_expression(far, unreal.MaterialExpressionTextureSample, -850, 250)
    hgt.set_editor_property("texture", height)
    hgt.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_GRAYSCALE)
    connect(uv, "", hgt, ["UVs", "Coordinates"])
    shade = mel.create_material_expression(far, unreal.MaterialExpressionLinearInterpolate, -550, 250)
    shade.set_editor_property("const_a", 0.7)
    shade.set_editor_property("const_b", 1.0)
    times = mel.create_material_expression(far, unreal.MaterialExpressionMultiply, -300, 0)
    connect(hgt, "R", shade, ["Alpha"])
    connect(base, "RGB", times, ["A"])
    connect(shade, "", times, ["B"])
    mel.connect_material_property(times, "", unreal.MaterialProperty.MP_BASE_COLOR)
else:
    mel.connect_material_property(base, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
rough = mel.create_material_expression(far, unreal.MaterialExpressionConstant, -300, 300)
rough.set_editor_property("r", 0.8)
mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
mel.recompile_material(far)
eal.save_loaded_asset(far)
log("made " + path)

levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
if not levels.load_level(LEVEL):
    raise RuntimeError("could not open " + LEVEL)
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
floor = None
for a in actors.get_all_level_actors():
    label = a.get_actor_label()
    if label == "InfiniteGround":
        actors.destroy_actor(a)
    elif label.startswith("Floor") and isinstance(a, unreal.StaticMeshActor):
        floor = a
if floor is None:
    raise RuntimeError("the level has no floor to keep under the tiles")
origin, extent = floor.get_actor_bounds(False)
if extent.x < FLOOR_HALF:   # its material goes by position in the world, so stretching it does not stretch the dirt
    scale = floor.get_actor_scale3d()
    grow = FLOOR_HALF / max(extent.x, extent.y, 1.0)
    floor.set_actor_scale3d(unreal.Vector(scale.x * grow, scale.y * grow, scale.z))
    log(f"floor stretched from {extent.x:.0f} by {extent.y:.0f} to {extent.x * grow:.0f} by {extent.y * grow:.0f} each way")
    origin, extent = floor.get_actor_bounds(False)
top = origin.z + extent.z
floor.static_mesh_component.set_material(0, far)
ground = actors.spawn_actor_from_class(unreal.InfiniteTextureGround, unreal.Vector(0.0, 0.0, top + LIFT), unreal.Rotator(0, 0, 0))
ground.set_actor_label("InfiniteGround")
ground.set_editor_property("texture", TEXTURE)
ground.set_editor_property("tile_material", unreal.load_asset(TILE_MATERIAL))
ground.set_editor_property("tile_size", TILE_SIZE)
ground.set_editor_property("texture_pixels", TILE_PIXELS)
ground.set_editor_property("view_radius", VIEW_RADIUS)
ground.set_editor_property("collision", False)   # the floor under the tiles is what things stand on
# One tile at a time: the network runs them one after another anyway, and a tile already under way cannot be held
# back when a blow lands, so there should be at most one.
ground.set_editor_property("max_jobs", 1)
# The demo's controller rests the tick of every actor with this tag while a stone is being worked on, so making
# tiles does not take the processor from a break (or from the stones getting ready as play starts).
ground.set_editor_property("tags", [unreal.Name("SliceGivesWay")])
levels.save_current_level()
eal.save_directory(FOLDER)
log(f"placed InfiniteGround ({TEXTURE}) {LIFT} above the floor at z {top:.1f}: {2 * VIEW_RADIUS + 1} tiles of {TILE_SIZE:.0f} each way; press Play")
