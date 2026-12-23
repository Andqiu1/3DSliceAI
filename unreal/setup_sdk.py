"""Make what the SliceKit plugin carries in its Content folder: its materials, the village's level and the example level.
unreal/make_sdk.py runs it in an editor without a window, first with `materials`, then with `example`: the plugin's classes
look for their materials when the editor starts, so the example needs a start of its own.

    UnrealEditor-Cmd <project> -run=pythonscript -script="<path>/setup_sdk.py materials"

It runs the setup scripts that are used in a project, with the plugin's folder in place of the project's.
"""
import sys
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(sys.argv[0]).resolve().parent
WHAT = sys.argv[1] if len(sys.argv) > 1 else "materials"


def run(name, folder, *args, until=None):
    text = (HERE / name).read_text(encoding="utf-8")
    line = f'FOLDER = "/Game/{folder}"'
    if text.count(line) != 1:
        raise RuntimeError(f"{name} no longer has the line {line}")
    text = text.replace(line, f'FOLDER = "/SliceKit/{folder}"')
    if until:
        if text.count(until) != 1:
            raise RuntimeError(f"{name} no longer has the line {until}")
        text = text[:text.index(until)]
    kept, sys.argv = sys.argv, [str(HERE / name), *args]
    try:
        exec(compile(text, str(HERE / name), "exec"), {"__name__": "__main__", "__file__": str(HERE / name)})
    finally:
        sys.argv = kept
    unreal.EditorAssetLibrary.save_directory(f"/SliceKit/{folder}")


def start_level(name, start):
    """An empty level of the example with sun, sky and ground.  Gives the function that puts something into it."""
    path = "/SliceKit/Example/" + name
    levels, actors = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        levels.load_level(path)
        for a in actors.get_all_level_actors():
            actors.destroy_actor(a)
    elif not levels.new_level(path):
        raise RuntimeError("could not make " + path)

    def spawn(kind, name, x=0, y=0, z=0, yaw=0, pitch=0, **settings):
        a = actors.spawn_actor_from_class(kind, unreal.Vector(x, y, z), unreal.Rotator(roll=0, pitch=pitch, yaw=yaw))
        a.set_actor_label(name)
        for k, v in settings.items():
            a.set_editor_property(k, v)
        return a

    def light(a, kind, **settings):
        c = a.get_component_by_class(kind)
        c.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
        for k, v in settings.items():
            c.set_editor_property(k, v)

    light(spawn(unreal.DirectionalLight, "Sun", z=3000, yaw=38, pitch=-34), unreal.DirectionalLightComponent, intensity=9.0, atmosphere_sun_light=True, dynamic_shadow_distance_movable_light=6000.0)
    spawn(unreal.SkyAtmosphere, "Sky")
    light(spawn(unreal.SkyLight, "Sky light", z=1500), unreal.SkyLightComponent, real_time_capture=True, intensity=1.0)
    spawn(unreal.ExponentialHeightFog, "Haze")
    spawn(unreal.EndlessGround, "Ground")
    spawn(unreal.PlayerStart, "Start", **start)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    world.get_world_settings().set_editor_property("default_game_mode", unreal.SliceKitExampleGameMode)
    return spawn


def finish_level(name):
    unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).save_current_level()
    unreal.EditorAssetLibrary.save_directory("/SliceKit/Example")
    unreal.log("[SliceKit] made the level " + name)


def example():
    M, H, F = unreal.BreakMaterial, unreal.BreakableHouse, unreal.BreakableForm
    spawn = start_level("SliceKitExample", dict(y=-500, z=100, yaw=90))
    # A row of walls, each breaking in its own way.
    walls = [("Brick", M.OLD_BRICK, 36), ("Plaster on brick", M.CLAY_PLASTER, 32), ("Field stone", M.FIELD_STONE, 44), ("Mossy cut stone", M.MOSSY_CUT_STONE, 44), ("Boards", M.ROTTEN_WOOD, 8)]
    for k, (name, of, thick) in enumerate(walls):
        spawn(unreal.BreakableStructure, "Wall: " + name, x=-900 + 450 * k, y=500, variation=k + 1, wall_material=of, wall_thickness=thick, wall_size=unreal.Vector2D(320, 260))
    spawn(unreal.BreakableStructure, "Cottage", x=0, y=1300, form=F.HOUSE, house=H.COTTAGE, decay=0.35, variation=4)
    # Put together from parts: four posts that carry a roof of boards.
    parts = [unreal.SliceKitLibrary.make_floor_part(unreal.Vector(-160, -120, 232), unreal.Vector2D(320, 240), 8, M.PINE, False)]
    for x, y in ((-152, -112), (128, -112), (-152, 88), (128, 88)):
        post = unreal.SliceKitLibrary.make_wall_part(unreal.Vector(x, y, 0), unreal.Vector(x + 24, y, 0), 224, 24, M.GREY_STONE)
        post.set_editor_property("shape", unreal.BreakableShape.BEAM)
        parts.append(post)
    spawn(unreal.BreakableStructure, "Shelter from parts", x=-1100, y=-100, form=F.PARTS, parts=parts, variation=7)
    spawn(unreal.BreakableBlock, "Block of marble", x=750, y=-50, z=120)
    finish_level("SliceKitExample")


def every_material():
    """All 22 materials as walls along both sides of a lane, each with its name, and the two kinds of tiles as roofs at its end."""
    M, F = unreal.BreakMaterial, unreal.BreakableForm
    spawn = start_level("EveryMaterial", dict(x=-2100, z=100))

    def sign(text, x, y, z, yaw):
        c = spawn(unreal.TextRenderActor, "Sign: " + text, x=x, y=y, z=z, yaw=yaw).text_render
        for k, v in dict(text=text, world_size=26.0, text_render_color=unreal.Color(r=30, g=28, b=25, a=255), horizontal_alignment=unreal.HorizTextAligment.EHTA_CENTER).items():
            c.set_editor_property(k, v)

    WOOD, PLASTER = (M.FLOOR_PLANKS, M.PAINTED_PLANKS, M.PINE, M.ROTTEN_WOOD), (M.CLAY_PLASTER, M.GREY_PLASTER)
    rows = [[M.OLD_BRICK, M.RED_BRICK, M.WHITE_BRICK, M.MOSSY_BRICK, M.MOSSY_STONE, M.CLAY_PLASTER, M.GREY_PLASTER, M.CLAY_ROOF_TILE, M.SLATE_ROOF_TILE, M.FLOOR_PLANKS, M.PAINTED_PLANKS],
            [M.CUT_STONE, M.MOSSY_CUT_STONE, M.FIELD_STONE, M.GREY_STONE, M.COBBLE, M.ROCK, M.TRAIL, M.SOIL, M.DRY_GRASS, M.PINE, M.ROTTEN_WOOD]]
    for side, row in enumerate(rows):
        for k, of in enumerate(row):
            name = of.name.replace("_", " ").capitalize()
            x, y, yaw = 360 * (k - 5), (-320 if side else 320), (180 if side else 0)
            spawn(unreal.BreakableStructure, "Material: " + name, x=x, y=y, yaw=yaw, variation=k + 1, wall_material=of, wall_thickness=8 if of in WOOD else 32 if of in PLASTER else 36, wall_size=unreal.Vector2D(280, 240))
            sign(name, x, y + (-22 if y > 0 else 22), 262, -90 if y > 0 else 90)
    for side, of in enumerate((M.CLAY_ROOF_TILE, M.SLATE_ROOF_TILE)):
        low = unreal.SliceKitLibrary.make_wall_part(unreal.Vector(-150, -120, 0), unreal.Vector(150, -120, 0), 100, 24, M.OLD_BRICK)
        high = unreal.SliceKitLibrary.make_wall_part(unreal.Vector(-150, 96, 0), unreal.Vector(150, 96, 0), 208, 24, M.OLD_BRICK)
        roof = unreal.SliceKitLibrary.make_floor_part(unreal.Vector(-170, -150, 101), unreal.Vector2D(340, 330), 16, of, False)
        for k, v in dict(shape=unreal.BreakableShape.ROOF, turn=unreal.Rotator(roll=-26.565, pitch=0, yaw=0), back=M.FLOOR_PLANKS, inside=of).items():
            roof.set_editor_property(k, v)
        spawn(unreal.BreakableStructure, "Roof: " + of.name.replace("_", " ").lower(), x=2350, y=-260 if side else 260, yaw=-90, form=F.PARTS, parts=[low, high, roof], variation=side + 1)
    finish_level("EveryMaterial")


if WHAT == "example":
    unreal.SystemLibrary.execute_console_command(None, "Village.MakeTextures 1")
    example()
    every_material()
else:
    run("setup_village.py", "Village")
    run("setup_golems.py", "Village")
    run("setup_slice_sim.py", "SliceSim", "material")
    run("setup_infinite_texture.py", "InfiniteTexture", "trail", until='LEVEL = f"{FOLDER}/L_InfiniteTextureDemo"')
unreal.log("[SliceKit] finished " + WHAT)
