"""Set up the abandoned village in an Unreal project (run inside the editor: File > Execute Python Script, after
scripts/unreal/export_unreal_village.py and a build with the Village plugin).

It makes, in /Game/Village:
  M_Village        walls, roofs, floors and everything broken off them, read from two texture arrays.  The vertex colour
                   says which texture (red), how much sky a place sees (green), whether it is a fresh break (blue) and
                   whether it is a crack (alpha)
  M_VillageGround  the land: cobbles, trail, dry grass and bare rock by the vertex colour, soil where none of them lies.  In
                   another kind of place other stuffs lie in their stead, which the parameters Covers and Rules say
  M_VillagePlant   grass and leaves on cards, cut out by the picture T_VillagePlants, coloured by the vertices
  M_VillageTool, M_VillageCrumb   colours straight from the vertices, no textures
  M_VillageDust    soft puffs of dust that a blow throws up
  M_VillageSky     a hazy afternoon sky with clouds, on a dome
  VillageMap       a level with a low sun, that sky, haze, and one VillageActor that builds the village when play starts

Run it again to make the materials and the level anew.  `py "<path>/setup_village.py" materials` leaves the level alone,
and `tool` instead of `materials` makes only the material of the tools.
"""
import json
import math
import os
import sys

import unreal

WHAT = sys.argv[1] if len(sys.argv) > 1 else "all"
FOLDER = "/Game/Village"
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
assets = unreal.EditorAssetLibrary
P = unreal.MaterialProperty
SUN = (-29.0, 38.0)                    # how far it looks down, and which way
a, b = math.radians(SUN[0]), math.radians(SUN[1])
towards = (-math.cos(a) * math.cos(b), -math.cos(a) * math.sin(b), -math.sin(a))


def log(msg):
    unreal.log("[Village] " + msg)


def found(*places):
    """The first of these files that the project has: its own, or the one that came with the SDK (unreal/make_sdk.py)."""
    root = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())
    return root + next((p for p in places if os.path.exists(root + p)), places[0])


def connect(a, out, b, *ins):
    for i in ins or ("",):
        if mel.connect_material_expressions(a, out, b, i):
            return
    raise RuntimeError(f"could not connect {a.get_name()}.{out} to {b.get_name()} {ins}")


def new_material(name, **settings):
    path = f"{FOLDER}/{name}"
    mat = unreal.load_asset(path) if assets.does_asset_exist(path) else tools.create_asset(name, FOLDER, unreal.Material, unreal.MaterialFactoryNew())
    mel.delete_all_material_expressions(mat)
    for k, v in settings.items():
        mat.set_editor_property(k, v)
    return mat


def node(mat, kind, x, y, **settings):
    e = mel.create_material_expression(mat, getattr(unreal, "MaterialExpression" + kind), x, y)
    for k, v in settings.items():
        e.set_editor_property(k, v)
    return e


def custom(mat, name, x, y, size, code, **inputs):
    """A piece of shader code with named inputs, each an (expression, output) pair."""
    c = node(mat, "Custom", x, y, description=name, output_type=getattr(unreal.CustomMaterialOutputType, f"CMOT_FLOAT{size}"), code=code)
    names = []
    for n in inputs:
        i = unreal.CustomInput()
        i.set_editor_property("input_name", n)
        names.append(i)
    c.set_editor_property("inputs", names)
    for n, (e, out) in inputs.items():
        connect(e, out, c, n)
    return c


def vertex_color(mat, x, y):
    """All four numbers of the vertex colour: the node gives the colour and its alpha apart."""
    vc, both = node(mat, "VertexColor", x, y), node(mat, "AppendVector", x + 150, y)
    connect(vc, "", both, "A")
    connect(vc, "A", both, "B")
    return both


def finish(mat):
    mel.recompile_material(mat)
    assets.save_loaded_asset(mat)
    log("made " + mat.get_path_name())


def default_array(name, srgb):
    """A small texture array for a parameter's default: the material does not compile without one."""
    path = f"{FOLDER}/{name}"
    if assets.does_asset_exist(path):
        return unreal.load_asset(path)
    source = unreal.load_asset("/Engine/EngineResources/DefaultTexture")
    own = assets.duplicate_asset(source.get_path_name(), f"{FOLDER}/{name}_Source")
    own.set_editor_property("srgb", srgb)
    own.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_DEFAULT)
    assets.save_loaded_asset(own)
    a = tools.create_asset(name, FOLDER, unreal.Texture2DArray, unreal.Texture2DArrayFactory())
    a.set_editor_property("source_textures", [own, own])
    a.set_editor_property("srgb", srgb)
    assets.save_loaded_asset(a)
    return a


def sample(mat, x, y, name, texture, srgb, uvw):
    s = node(mat, "TextureSampleParameter2DArray", x, y, parameter_name=name, texture=texture,
             sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR if srgb else unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    connect(uvw, "", s, "Coordinates", "UVs", "")
    return s


def texture_object(mat, x, y, name, texture, srgb):
    """A texture array handed to shader code, which reads it where it likes."""
    return node(mat, "TextureObjectParameter", x, y, parameter_name=name, texture=texture,
                sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR if srgb else unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)


def to_surface(mat, x, y, e, out=""):
    """A direction in the world as the surface sees it: along the texture's x and y, and out of the surface."""
    t = node(mat, "Transform", x, y, transform_source_type=unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_WORLD,
             transform_type=unreal.MaterialVectorCoordTransform.TRANSFORM_TANGENT)
    connect(e, out, t, "", "Input")
    return t


# ---- the height map as real depth ------------------------------------------------------------------------------------

SLICES = 40                            # village::NumMaterials: the texture arrays have a slice for each of them, made or not


def depths():
    """For every material number, how deep its height map reaches, in textures, and how its stones are laid: from VillageData/textures.json,
    and for the stuffs of the other kinds of places from town.json beside it, where there is one (scripts/unreal/export_unreal_village.py writes
    both).  A material that neither of them has is flat and has no joints."""
    path = found("VillageData/textures.json", "Plugins/SliceKit/Data/VillageData/textures.json")
    made = json.load(open(path))["materials"]
    town = os.path.join(os.path.dirname(path), "town.json")
    if os.path.exists(town):
        for m in json.load(open(town))["materials"]:
            at = m.get("slice", len(made))             # its number among the materials: they follow the village's
            made += [{}] * (at + 1 - len(made))
            made[at] = m
    if len(made) > SLICES:
        raise RuntimeError(f"textures.json and town.json reach material {len(made) - 1}, and the materials made here have room for {SLICES}")
    # One place more than there are materials: what a break shows has numbers of its own, far above, and is laid like nothing.
    made += [{}] * (SLICES + 1 - len(made))
    # A pattern printed on one sheet or woven into it has a lattice, on which the network drew it, but no units: none has a tone of its own.
    units = [[0, 0, 0, 0] if m.get("print") else m.get("units", [0, 0, 0, 0]) for m in made]
    return ", ".join("%.4f" % (m.get("relief", 0) / 1024.0) for m in made[:SLICES]), ", ".join("float4(%g, %g, %.6f, %g)" % tuple(u) for u in units), \
        ", ".join("float2(%g, %g)" % (m.get("vary", 0), 1 if m.get("photo") else 0) for m in made)


DEPTHS, UNITS, LAID = depths()
# The line of sight is followed into the height map until it meets the surface (parallax occlusion mapping), then a second
# line from there towards the sun tells whether a stone beside it throws its shadow there.  It gives the place in the
# texture that is seen (x, y), its height (z) and how much sun it gets (w).  Far off it fades into the plain normal map.
DEPTH = """
static const float Deeps[40] = { %s };
float2 dx = ddx(Uv), dy = ddy(Uv);
float mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) * 1048576.0 + 1e-9));
float slice = %s, deep = Deeps[(int)slice] * Much * saturate((1700.0 - Far) / 700.0) * (%s);
float2 at = Uv;
float h = Col.SampleLevel(ColSampler, float3(at, slice), mip).a, lit = 1.0;
[branch] if (deep > 0.0004 && V.z > 0.02)
{
    float2 way = V.xy / max(V.z, 0.28) * deep;
    int n = (int)ceil(lerp(Steps, 0.45 * Steps, V.z) * lerp(1.0, 0.5, saturate((Far - 350.0) / 750.0)));
    float each = 1.0 / n, start = frac(52.9829189 * frac(dot(floor(Spot.xy), float2(0.06711056, 0.00583715)) + 0.61803 * Turn));
    float t = 0.0, before = max(0.0, 1.0 - h), seen = h;
    [loop] for (int i = 0; i < n; ++i)
    {
        float next = min(1.0, (i + 0.5 + 0.5 * start) * each);
        seen = Col.SampleLevel(ColSampler, float3(Uv - way * next, slice), mip).a;
        float gap = 1.0 - next - seen;
        if (gap <= 0.0) { t = lerp(t, next, before / max(1e-4, before - gap)); break; }
        before = gap; t = next;
    }
    at = Uv - way * t;
    h = Col.SampleLevel(ColSampler, float3(at, slice), mip).a;
    [branch] if (S.z > 0.04 && Far < 1100.0)
    {
        float2 up = S.xy / max(S.z, 0.2) * deep;
        float block = 0.0, rest = min(1.0 - h, 0.8);
        [loop] for (int j = 1; j <= 5; ++j)
        {
            float s = rest * (j - 0.5 * start) / 5.0;
            block = max(block, Col.SampleLevel(ColSampler, float3(at + up * s, slice), mip).a - h - s);
        }
        lit = lerp(1.0, 1.0 - saturate(7.0 * block), saturate(deep * 250.0) * saturate((1100.0 - Far) / 350.0));
    }
}
return float4(at, h, lit);
"""


def depth_node(m, x, y, slice_code, share, colors, uv, inputs):
    """The code above with what it needs: the texture, the eye, the sun."""
    eye = to_surface(m, x - 300, y + 200, node(m, "CameraVectorWS", x - 550, y + 200))
    sun = to_surface(m, x - 300, y + 350, node(m, "VectorParameter", x - 550, y + 350, parameter_name="Sun", default_value=unreal.LinearColor(*towards, 0.0)))
    much = node(m, "ScalarParameter", x - 300, y + 500, parameter_name="Depth", default_value=1.0)
    steps = node(m, "ScalarParameter", x - 300, y + 600, parameter_name="Steps", default_value=14.0)
    turn = custom(m, "Turn", x - 300, y + 800, 1, "return View.StateFrameIndexMod8;")
    return custom(m, "Depth", x, y, 4, DEPTH % (DEPTHS, slice_code, share), Col=(colors, ""), Uv=(uv, ""), V=(eye, ""), S=(sun, ""), Much=(much, ""), Steps=(steps, ""),
                  Far=(node(m, "PixelDepth", x - 300, y + 700), ""), Spot=(node(m, "ScreenPosition", x - 300, y + 900), "PixelPosition"), Turn=(turn, ""), **inputs)


# ---- walls, roofs, floors, pieces ------------------------------------------------------------------------------------

# Colour, and in the fourth number how open to the sky the place is.  Big: a slow drift of light and dark over a wall, from
# the height of the soil texture stretched wide.  Rock runs from grey into ochre with it, with thin dark veins, as the
# photographs of weathered cliffs do.  A fresh break is lighter than the weathered face around it.
# Moss grows in patches where it is damp, over the same stones: old brick, cut stone and red brick each have a mossy double, a
# photograph, whose joints lie in the same places.  Photographs (`real`) keep the colours they were taken with.  On other masonry it starts in the joints and is
# only a colour, and plaster gets a dull green stain.  The vertex colour's alpha says how damp (0 to 0.8), and 1 marks a crack.
MOSS = """
float id = round(Vc.r * 255.0), damp = Vc.a < 0.9 ? Vc.a / 0.8 : 0.0;
float twin = id == 0.0 || id == 19.0 ? 16.0 : id == 2.0 ? 17.0 : id == 1.0 ? 20.0 : -1.0;
if (damp <= 0.0 || Vc.b > 0.6 || id == 28.0 || id == 29.0 || (id >= 32.0 && id <= 39.0)) return 0.0;      // nothing grows on carpet, linoleum, laminate, veneer, leather, metal or glass, however damp the plan says a part is
if (id == 3.0 || id == 4.0) return float2(-1.0, 0.6 * smoothstep(0.4, 1.25, damp + 1.2 * (Big - 0.5) + 0.35 * (0.5 - At.z)));
if (twin < 0.0 || twin >= %d.0) return float2(-1.0, saturate((1.5 * damp - (id == 5.0 ? 0.95 : 0.8) + 2.2 * (Big - 0.5) + 0.9 * (0.55 - At.z)) * 2.6));      // no double: it creeps out of the joints
return float2(twin, saturate((1.75 * damp - (id == 1.0 ? 1.02 : id == 2.0 ? 0.70 : 0.42) + 1.9 * (Big - 0.5) + 0.35 * (0.5 - At.z)) * 3.5));
"""
READ = """
float id = round(Vc.r * 255.0);
float2 dx = ddx(Uv), dy = ddy(Uv);
float4 c = Tex.SampleGrad(TexSampler, float3(At.xy, id < %d.0 ? id : 15.0), dx, dy);
[branch] if (Moss.x > 0.0 && Moss.y > 0.01) c = lerp(c, Tex.SampleGrad(TexSampler, float3(At.xy, Moss.x), dx, dy), Moss.y);
return c;
"""
# No two stones, tiles or boards are alike: x how light one is, y how warm, z and w how it leans.  It fades out towards its
# joints, whose lines the network draws only about where the lattice has them, and where it gets smaller than a few pixels.
CELL = """
static const float4 Units[41] = { %s };
static const float2 Laid[41] = { %s };                                     // how much the stones differ in length; 1 where they come from a photograph
struct FJoint
{
    // jointShift in VillageBreak.h
    float Shift(int one, int row, int2 n)
    {
        uint h = (uint)(((one %% n.x) + n.x) %% n.x) * 374761393u + (uint)(((row %% n.y) + n.y) %% n.y) * 668265263u + 1013904223u;
        h = (h ^ (h >> 13)) * 1274126177u;
        h ^= h >> 16;
        return (float)(h & 65535u) / 32767.5 - 1.0;
    }
} Joint;
float id = round(Vc.r * 255.0);
float4 u = Units[(int)min(id, 40.0)];
float2 at = u.w > 0.5 ? At.yx : At.xy;
float2 cell = float2(0.5, u.y > 0.0 ? at.y * u.y + 0.61 : 0.5);
float vary = Laid[(int)min(id, 40.0)].x;
bool photo = Laid[(int)min(id, 40.0)].y > 0.5;
float row = u.y > 0.0 ? floor(cell.y) : 0.0;
if (vary > 0.0)
{
    int2 n = int2(10000, (int)u.y);
    float a = 0.55 * vary * Joint.Shift(7777, (int)row, n), b = 0.55 * vary * Joint.Shift(7777, (int)row + 1, n), f = cell.y - row;
    if (f < a) { row -= 1.0; b = a; a = 0.55 * vary * Joint.Shift(7777, (int)row, n); }
    else if (f >= 1.0 + b) { row += 1.0; a = b; b = 0.55 * vary * Joint.Shift(7777, (int)row + 1, n); }
    cell.y = row + clamp((cell.y - row - a) / (1.0 + b - a), 0.0001, 0.9999);
}
if (u.x > 0.0) cell.x = at.x * u.x + 0.37 + frac(row * u.z);
float one = u.x > 0.0 ? floor(cell.x) : 0.0;
if (vary > 0.0)
{
    int2 n = int2((int)u.x, (int)u.y);
    float a = vary * Joint.Shift((int)one, (int)row, n), b = vary * Joint.Shift((int)one + 1, (int)row, n), f = cell.x - one;
    if (f < a) { one -= 1.0; b = a; a = vary * Joint.Shift((int)one, (int)row, n); }
    else if (f >= 1.0 + b) { one += 1.0; a = b; b = vary * Joint.Shift((int)one + 1, (int)row, n); }
    cell.x = one + clamp((cell.x - one - a) / (1.0 + b - a), 0.0001, 0.9999);
}
""" % (UNITS, LAID)
STONES = CELL + """
if (u.x + u.y <= 0.0 || Vc.b > 0.9) return float4(0.0, 0.0, 0.0, 0.0);
float2 wide = fwidth(u.w > 0.5 ? Uv.yx : Uv) * u.xy;
float4 h = frac(sin(float4(dot(float2(one, row), float2(12.9898, 78.233)), dot(float2(one, row), float2(39.346, 11.135)), dot(float2(one, row), float2(73.156, 52.235)), dot(float2(one, row), float2(26.651, 91.417)))) * 43758.5453) * 2.0 - 1.0;
float2 edge = min(frac(cell), 1.0 - frac(cell));
return h * smoothstep(0.0, 0.10, min(edge.x, edge.y)) * saturate(1.6 - 3.0 * max(wide.x, wide.y));
"""
# Close by, the grain and the fine cracks of rock, from the rock texture drawn small: a texture of 2 m has none of its own.
# x how much lighter or darker, y cracks, z and w how it bends the normal.  Each stone takes it from another place, or one
# would see the same crack on all of them.
DETAIL = CELL + """
float near = saturate((1500.0 - Far) / 1000.0) * step(Vc.a, 0.9) * (photo && Vc.b < 0.9 ? 0.45 : 1.0);
if (id >= 8.0 && id <= 11.0) near = 0.0;                                   // wood has its own grain
if (id == 28.0 || id == 29.0 || (id >= 32.0 && id <= 39.0)) near = 0.0;     // and there is no stone in carpet, linoleum, laminate, veneer, leather, metal or glass
float2 dx = ddx(Uv), dy = ddy(Uv);
[branch] if (near <= 0.0) return float4(0.0, 0.0, 0.0, 0.0);
float3 spot = float3(float2(-At.y, At.x) * 3.7 + frac(sin(float2(dot(float2(one, row), float2(45.164, 27.619)), dot(float2(one, row), float2(17.317, 63.121)))) * 24634.6345) * step(Vc.b, 0.6), 15.0);
float4 c = Col.SampleGrad(ColSampler, spot, float2(-dx.y, dx.x) * 3.7, float2(-dy.y, dy.x) * 3.7);
float2 n = Nor.SampleGrad(NorSampler, spot, float2(-dx.y, dx.x) * 3.7, float2(-dy.y, dy.x) * 3.7).rg * 2.0 - 1.004;
return near * float4(clamp(dot(c.rgb, float3(0.3, 0.55, 0.15)) / 0.035, 0.3, 2.2) - 1.0, photo && Vc.b < 0.9 ? 0.0 : smoothstep(0.30, 0.10, c.a), n.y, -n.x);      // stones in a photograph have cracks of their own
"""
SKIN = """
static const float Colourful[23] = { 0.80, 0.62, 0.55, 0.78, 0.90, 0.74, 0.45, 0.70, 1.0, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.85, 0.85, 0.80, 0.75, 0.75, 0.60, 0.60 };
float id = round(Vc.r * 255.0);
float real = id <= 2.0 || id == 6.0 || (id >= 16.0 && id <= 21.0) ? 1.0 : 0.0;      // from a photograph
if (id == 253.0) id = 16.0; else if (id == 254.0) id = 24.0; else if (id == 255.0) id = 25.0; else if (id >= 22.0) id += 4.0; else if (id >= 16.0) id += 1.0;      // below, 16 is the inside of sandstone, 24 that of brick, 25 that of old walls, and the stuffs of the other kinds of places begin at 26
float3 c = Tex.rgb;
float h = At.z, big = saturate(1.6 * Big - 0.3);
if (id == 3.0 || id == 4.0) c = lerp(id == 3.0 ? float3(0.375, 0.300, 0.228) : float3(0.295, 0.277, 0.238), c, 0.35);
float fresh = smoothstep(0.75, 1.0, Vc.b);
// Timber that has stood in the rain for years is grey; where it breaks, its own colour shows.
float grey = dot(c, float3(0.3, 0.55, 0.15));
if (id == 10.0 || id == 11.0) c = lerp(grey.xxx * float3(1.16, 1.0, 0.86), c, lerp(0.22, 0.62, fresh)) * (id == 10.0 ? lerp(0.8, 1.5, fresh) : 1.25);
if (id == 10.0) c = lerp(c, float3(0.51, 0.345, 0.18) * (0.5 + 2.0 * grey), 0.85 * fresh);      // freshly split pine is pale
if (id == 11.0)
{
    // Boards of a hand's breadth, no two weathered alike, with gaps between them.  Far off they melt into one tone.
    float x = Uv.x * 11.0 + 0.12 * (Big - 0.5), e = min(frac(x), 1.0 - frac(x)), near = saturate(1.5 - 5.0 * fwidth(x)) * step(Vc.b, 0.02);
    float board = lerp(0.7, 1.35, frac(sin(floor(x) * 12.9898) * 43758.5453)) * lerp(0.22, 1.0, smoothstep(0.015, 0.06, e));
    c *= lerp(1.0, board, near * (1.0 - fresh));
}
if (id == 8.0) c = lerp(grey.xxx * float3(1.1, 1.0, 0.88), c, 0.55) * 0.72;
if (id == 9.0) c = lerp(c, float3(0.40, 0.27, 0.15) * (0.5 + 1.2 * grey), 0.8 * fresh);
if (id == 15.0 || id == 16.0)
{
    float g = dot(c, float3(0.3, 0.55, 0.15));
    float3 stone = lerp(float3(0.30, 0.29, 0.27), float3(0.42, 0.27, 0.13), smoothstep(0.35, 0.8, big + 0.35 * (h - 0.5)));
    if (id == 16.0) stone = lerp(float3(0.47, 0.355, 0.225), float3(0.50, 0.32, 0.155), smoothstep(0.3, 0.9, big + 0.35 * (h - 0.5)));      // inside sandstone
    c = stone * (0.35 + 6.0 * g) * lerp(0.55, 1.0, smoothstep(0.03, 0.16, abs(Big - 0.5) + 0.25 * h));
}
// Inside, brick is baked clay: red, darker where it burnt, full of pale and black grit, with pits.  Old mortar sticks to some of it.
if (id == 24.0)
{
    float g = dot(c, float3(0.3, 0.55, 0.15)) * 6.0, grit = frac(sin(dot(floor(Uv * 1024.0), float2(12.9898, 78.233))) * 43758.5453), close = saturate(1.6 - 900.0 * max(fwidth(Uv.x), fwidth(Uv.y)));
    c = lerp(float3(0.135, 0.040, 0.019), float3(0.275, 0.100, 0.049), saturate(0.75 * g + 0.6 * (Big - 0.5))) * (0.55 + 0.65 * h);
    c = lerp(c, grit > 0.5 ? float3(0.34, 0.25, 0.17) : float3(0.05, 0.03, 0.022), close * step(0.93, abs(grit * 2.0 - 1.0)) * 0.7);
    c = lerp(c, float3(0.25, 0.225, 0.185) * (0.55 + 0.7 * g), 0.8 * smoothstep(0.66, 0.74, Big + 0.35 * (h - 0.5)));
}
if (id == 25.0) { float g = dot(c, float3(0.3, 0.55, 0.15)) * 6.0; c = lerp(float3(0.155, 0.138, 0.115), float3(0.25, 0.205, 0.148), big) * (0.35 + 0.75 * g) * (0.7 + 0.5 * h); }
if (id == 19.0 || id == 20.0) c = lerp(c, grey.xxx * float3(1.25, 1.17, 1.02), 0.75 * fresh);      // clean stone under the weathered skin
if (id == 3.0 || id == 4.0) c *= lerp(1.0, float3(0.62, 0.62, 0.50), Moss.y);                 // plaster is only stained
else if (Moss.x < 0.0 && (id < 8.0 || id > 16.0)) c = lerp(c, lerp(float3(0.034, 0.038, 0.018), float3(0.105, 0.112, 0.054), saturate(1.7 * grey + 0.5 * (h - 0.5))), 0.8 * Moss.y);
// Weather takes the colour out, and leaves each stone its own: some lighter, some warmer, with stains of rust and ochre.
bool wood = id >= 8.0 && id <= 11.0, plaster = id == 3.0 || id == 4.0;
float g = dot(c, float3(0.3, 0.55, 0.15));
c = lerp(g.xxx, c, lerp(lerp(id >= 26.0 ? 1.0 : Colourful[(int)min(id, 22.0)], 1.0, 0.5 * fresh), 1.0, real));      // the stuffs of the other kinds of places keep their colours
if (id == 5.0) c *= float3(1.0, 0.86, 0.66);                                // fired clay is orange: with less colour alone it turned pink
if (id >= 24.0) real = 1.0;
c *= 1.0 + (wood ? 0.18 : lerp(0.27, 0.12, real)) * Stone.x;
c *= lerp(1.0, Stone.y > 0.0 ? float3(1.16, 1.0, 0.78) : float3(0.93, 1.0, 1.09), (wood ? 0.4 : lerp(0.9, 0.2, real)) * abs(Stone.y));
if (!wood && !plaster) c = lerp(c, g * float3(1.28, 0.98, 0.64), 0.38 * smoothstep(0.5, 0.95, big + 0.3 * Stone.y) * (1.0 - fresh) * (1.0 - 0.8 * real));
c *= (1.0 + (plaster ? 0.34 : id == 5.0 ? 0.32 : lerp(0.45, 0.25, real)) * Fine.x) * (1.0 - (plaster ? 0.34 : 0.42) * Fine.y);
if (plaster) c *= float3(1.10, 0.985, 0.92);                                 // yellowish lime in the blue light of the shade would look green
float dirt = plaster ? lerp(0.66, 1.06, smoothstep(0.05, 0.62, big)) : lerp(0.72, 1.12, big);
if (plaster) c = lerp(c * float3(0.92, 0.95, 0.90), c, smoothstep(0.05, 0.62, big));
dirt = lerp(dirt, lerp(0.84, 1.08, big), real);
c *= lerp(dirt, 1.0, fresh);
if (id < 24.0) c = lerp(c, c * 1.35 + 0.012, fresh);
// The next leaf of a wall, where the first has fallen: the same stones, under what is left of the mortar between the two.
if (!wood && !plaster && id < 24.0 && id != 15.0 && id != 16.0) c = lerp(c, float3(0.150, 0.130, 0.103) * (0.6 + 0.9 * h) * (1.0 + 0.4 * Fine.x), step(0.7, Vc.b) * step(Vc.b, 0.9) * (0.12 + 0.62 * smoothstep(0.46, 0.66, Big + 0.3 * (0.5 - h))));
// Joints lie in shadow, both the sun's (At.w) and that of the stones around them, which leave them little sky.
float deep = id == 3.0 || id == 4.0 ? 0.4 : id >= 8.0 && id <= 11.0 ? 0.6 : 1.0;
deep *= 1.0 - (id == 2.0 || id == 18.0 ? 0.25 : 0.65) * real * (1.0 - fresh);   // cut stone was photographed in flat light
float hollow = saturate(1.9 * (Round - h - 0.03)) * deep, ridge = saturate(1.6 * (h - Round - 0.04)) * deep;
// Mortar lies in them, pale, where the weather has not washed it out.  Dry walls, cobbles and roofs have none.
float filled = (id <= 2.0 || id == 17.0 || id == 18.0 || id == 20.0 || id == 22.0 ? 1.0 : 0.0) * smoothstep(0.30, 0.62, Big + 0.12 * Fine.x) * (1.0 - fresh) * (1.0 - real);
c = lerp(c, float3(0.30, 0.272, 0.228) * (1.0 + 0.4 * Fine.x), 0.7 * hollow * filled);
c *= (1.0 - lerp(0.40, 0.10, filled) * hollow) * (1.0 + 0.10 * ridge) * lerp(1.0, 0.52, (1.0 - At.w) * lerp(0.6, 1.0, deep) * (1.0 - 0.6 * filled));
if (wood) c *= float3(1.0, 1.0, 0.90);
// Glass is too dusty to see through, and it mirrors: the sky where one looks up along it, the dark far side of the street where one
// looks level, and more of either the flatter one looks.  A face that looks into a room has no sky in it (the vertex's green says which:
// Slab::lights in VillageBreak.cpp has to give such a face of a pane little), nor has an edge where it broke.
if (id == 43.0)
{
    float3 front = normalize(Front), back = reflect(-Eye, front);
    float glance = 1.0 - saturate(dot(Eye, front));
    float3 sky = lerp(float3(0.80, 0.84, 0.88), float3(0.17, 0.30, 0.56), sqrt(max(back.z, 0.0)));      // the colours of SKY, with less light in them
    sky = lerp(float3(0.16, 0.15, 0.13), 0.8 * sky, smoothstep(-0.05, 0.30, back.z));
    c = lerp(c, sky, lerp(0.40, 0.85, glance * glance * sqrt(glance)) * smoothstep(0.45, 0.9, Vc.g) * (1.0 - fresh));
}
float crack = step(0.9, Vc.a);
c *= 1.0 - 0.88 * crack;
return float4(saturate(c), Vc.g * (1.0 - lerp(0.62, 0.35, filled) * hollow) * (1.0 - 0.7 * crack));
"""
# The height around a place, from a small copy of the texture: what lies below it is a hollow.
ROUND = """
float id = round(Vc.r * 255.0);
float2 dx = ddx(Uv), dy = ddy(Uv);
float mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) * 1048576.0 + 1e-9));
return Col.SampleLevel(ColSampler, float3(At.xy, id < %d.0 ? id : 15.0), max(mip + 1.0, 5.0)).a;
"""

NORMAL = """
float id = round(Vc.r * 255.0);
float2 n = (Nor.rg * 2.0 - 1.004) * Much * (id == 3.0 || id == 4.0 ? 0.28 : 1.0);      // plaster is flat, whatever its colour says
n += (id >= 8.0 && id <= 11.0 ? 0.05 : 0.15) * Stone.zw + (id == 3.0 || id == 4.0 ? 0.35 : 0.75) * Fine.zw * (1.0 - 0.5 * Vc.b);
float l = length(n);
n *= min(1.0, 0.96 / max(l, 1e-3));
return normalize(float3(n, sqrt(saturate(1.0 - dot(n, n))) + 0.02));
"""


# Sunlight that the ground and the walls across throw back: it comes from below and from the side away from the sun, and gives
# the stones of a wall in the shade their shape.  B is where from, in the surface's own directions.
BOUNCE = """
float b = saturate(0.5 + 0.5 * dot(N, B));
return Rgb * float3(1.0, 0.80, 0.58) * (0.30 * b * b * Ao * Ao);
"""

# How the stuffs of the other kinds of places take the light, from concrete (22) on in the order of village::Material: how rough each is
# in the hollows of its height map (its heads are smoother, as in the village), and how bright its sheen, which is 0.28 on all that a
# village is made of.  Nothing gets smoother than 0.42: below 0.4 Lumen follows a ray of its own for every pixel, and a front of windows
# is many pixels.  Glass and bare sheet metal have the brightest sheen there is instead.
TOWN = (
    (0.88, 0.28),                      # concrete
    (0.88, 0.28),                      # stained concrete
    (0.76, 0.34),                      # painted concrete
    (0.92, 0.24),                      # asphalt
    (0.84, 0.28),                      # paving
    (0.88, 0.28),                      # warm plaster
    (1.00, 0.08),                      # carpet
    (0.66, 0.42),                      # linoleum
    (0.62, 0.50),                      # terrazzo
    (0.62, 0.50),                      # floor tile
    (0.64, 0.45),                      # laminate
    (0.68, 0.40),                      # veneer
    (0.68, 0.40),                      # grey veneer
    (0.92, 0.16),                      # leather
    (0.50, 1.00),                      # sheet metal
    (0.62, 0.75),                      # corrugated iron
    (0.84, 0.40),                      # rusty metal
    (0.50, 1.00),                      # glass
)
GLOSS = """
static const float2 Gloss[%d] = { %s };
float id = round(Vc.r * 255.0);
bool town = id >= 22.0 && id < %d.0;
float2 own = Gloss[(int)clamp(id - 22.0, 0.0, %d.0)];
""" % (len(TOWN), ", ".join("float2(%g, %g)" % t for t in TOWN), SLICES, len(TOWN) - 1)


def make_skin(colors, normals):
    m = new_material("M_Village")
    vc, uv = vertex_color(m, -1500, 200), node(m, "TextureCoordinate", -1500, 0)
    far = custom(m, "Wide", -1250, 250, 3, "return abs(Vc.r * 255.0 - 3.5) < 0.7 ? float3(Uv.x * 0.6 + 0.37, Uv.y * 0.10 + 0.2, 13.0) : float3(Uv * 0.23 + 0.37, 13.0);", Uv=(uv, ""), Vc=(vc, ""))
    big = sample(m, -950, 550, "Colors", colors, True, far)
    col, bumps = texture_object(m, -1900, 0, "Colors", colors, True), texture_object(m, -1900, 300, "Normals", normals, False)
    # A fresh break is a small face: its own shape is modelled, so the texture on it is not as deep.
    at = depth_node(m, -1100, -500, f"(round(Vc.r * 255.0) < {SLICES}.0 ? round(Vc.r * 255.0) : 15.0)", "step(Vc.a, 0.9) * (1.0 - (Vc.r > 0.994 ? 0.25 : 0.6) * Vc.b) * (abs(Vc.r * 255.0 - 3.5) < 0.7 ? 0.3 : 1.0)", col, uv, dict(Vc=(vc, "")))
    moss = custom(m, "Moss", -900, 850, 2, MOSS % SLICES, Vc=(vc, ""), Big=(big, "A"), At=(at, ""))
    tex, nor = (custom(m, "Read" + n, -800, y, 4, READ % SLICES, Tex=(t, ""), Uv=(uv, ""), At=(at, ""), Vc=(vc, ""), Moss=(moss, "")) for n, t, y in (("Colour", col, 0), ("Normal", bumps, 300)))
    around = custom(m, "Around", -800, 150, 1, ROUND % SLICES, Col=(col, ""), Uv=(uv, ""), At=(at, ""), Vc=(vc, ""))
    stone = custom(m, "Stones", -900, 1000, 4, STONES, Vc=(vc, ""), At=(at, ""), Uv=(uv, ""))
    fine = custom(m, "Fine", -900, 1150, 4, DETAIL, Vc=(vc, ""), At=(at, ""), Uv=(uv, ""), Col=(col, ""), Nor=(bumps, ""), Far=(node(m, "PixelDepth", -1100, 1150), ""))
    # For glass: where a place is seen from and which way it faces, in the world.
    skin = custom(m, "Skin", -550, 0, 4, SKIN, Stone=(stone, ""), Fine=(fine, ""), Tex=(tex, ""), Big=(big, "A"), Vc=(vc, ""), Uv=(uv, ""), At=(at, ""), Round=(around, ""), Moss=(moss, ""),
                  Eye=(node(m, "CameraVectorWS", -800, 1450), ""), Front=(node(m, "VertexNormalWS", -800, 1550), ""))
    rgb, ao = node(m, "ComponentMask", -300, 0, r=True, g=True, b=True, a=False), node(m, "ComponentMask", -300, 150, r=False, g=False, b=False, a=True)
    connect(skin, "", rgb, "", "Input")
    connect(skin, "", ao, "", "Input")
    mel.connect_material_property(rgb, "", P.MP_BASE_COLOR)
    mel.connect_material_property(ao, "", P.MP_AMBIENT_OCCLUSION)
    much = node(m, "ScalarParameter", -800, 800, parameter_name="Relief", default_value=1.25)
    n = custom(m, "Relief", -550, 350, 3, NORMAL, Nor=(nor, ""), Much=(much, ""), Vc=(vc, ""), Stone=(stone, ""), Fine=(fine, ""))
    mel.connect_material_property(n, "", P.MP_NORMAL)
    side = math.hypot(towards[0], towards[1])
    back = to_surface(m, -800, 1300, node(m, "Constant3Vector", -1050, 1300, constant=unreal.LinearColor(-0.86 * towards[0] / side, -0.86 * towards[1] / side, -0.51, 0.0)))
    mel.connect_material_property(custom(m, "Bounce", -300, 900, 3, BOUNCE, N=(n, ""), B=(back, ""), Rgb=(rgb, ""), Ao=(ao, "")), "", P.MP_EMISSIVE_COLOR)
    rough = custom(m, "Roughness", -550, 600, 1, GLOSS + "return (town ? max(0.42, own.x - 0.16 * At.z) : (id == 6.0 ? 0.62 : id == 7.0 || id == 2.0 || id >= 15.0 ? 0.78 : 0.88) - 0.16 * At.z) + 0.1 * Moss.y;",
                   Vc=(vc, ""), At=(at, ""), Moss=(moss, ""))
    mel.connect_material_property(rough, "", P.MP_ROUGHNESS)
    mel.connect_material_property(custom(m, "Sheen", -300, 700, 1, GLOSS + "return town ? own.y : 0.28;", Vc=(vc, "")), "", P.MP_SPECULAR)
    finish(m)
    return m


# ---- the land --------------------------------------------------------------------------------------------------------

# The two covers that weigh most at a place, and how they share it: x and y their slices, z the second one's share.  Covers: the
# slices the four of the vertex colour are drawn with, which are not the same stuffs in every kind of place; the fifth is soil.
COVER = """
float w[5] = { Vc.r, Vc.g, Vc.b * 0.95, Vc.a, saturate(1.0 - Vc.r - Vc.g - Vc.b - Vc.a) + 0.02 };
float id[5] = { Covers.x, Covers.y, Covers.z, Covers.w, 13.0 };
int a = 0, b = 1;
if (w[1] > w[0]) { a = 1; b = 0; }
for (int i = 2; i < 5; ++i)
{
    if (w[i] > w[a]) { b = a; a = i; }
    else if (w[i] > w[b]) b = i;
}
return float3(id[a], id[b], w[b] / max(1e-3, w[a] + w[b]));
"""
# Whatever stands higher shows first: grass between the cobbles, soil in the hollows of a trail.  Three of the covers have rules of
# their own, which go by a cover's place among the four and not by the number of a slice: the first has joints that fill with dirt,
# the third is dry grass, the fourth bare rock.  Rules says which of the three hold (x, y, z), for in another kind of place
# something else may lie there: asphalt has no joints.
LAND = """
float lead = (1.0 - Mix.z) * (0.35 + A.a), next = Mix.z * (0.35 + B.a), top = max(lead, next) - 0.09;
float s = max(0.0, next - top) / max(1e-4, max(0.0, lead - top) + max(0.0, next - top));
float big = saturate(1.6 * Big - 0.3);
float3 ca = A.rgb, cb = B.rgb;
float3 stone = lerp(float3(0.30, 0.29, 0.27), float3(0.42, 0.27, 0.13), smoothstep(0.35, 0.8, big));
if (Mix.x == Covers.w && Rules.z > 0.5) ca = stone * (0.35 + 6.0 * dot(ca, float3(0.3, 0.55, 0.15)));
if (Mix.y == Covers.w && Rules.z > 0.5) cb = stone * (0.35 + 6.0 * dot(cb, float3(0.3, 0.55, 0.15)));
float3 straw = lerp(float3(0.30, 0.42, 0.13), float3(0.62, 0.62, 0.32), saturate(1.1 * big - 0.05));      // greener where it is damp
if (Mix.x == Covers.z && Rules.y > 0.5) ca *= straw;
if (Mix.y == Covers.z && Rules.y > 0.5) cb *= straw;
float3 c = lerp(ca, cb, s) * lerp(0.70, 1.18, big);
c = lerp(dot(c, float3(0.3, 0.55, 0.15)).xxx * float3(1.06, 1.0, 0.89), c, 0.6);               // sun and rain have bleached it
float h = lerp(A.a, B.a, s);
// Nobody has swept here for years: dirt fills the joints of the cobbles, in places up to their heads, and moss and weeds grow in it.
float paved = Rules.x < 0.5 ? 0.0 : Mix.x == Covers.x ? 1.0 - s : Mix.y == Covers.x ? s : 0.0;
[branch] if (paved > 0.01)
{
    float lies = smoothstep(0.32, 0.72, Big), fill = lerp(0.36, 0.74, lies), cover = paved * smoothstep(fill + 0.07, fill - 0.07, h);
    float3 dirt = lerp(float3(0.115, 0.092, 0.062), float3(0.17, 0.145, 0.105), saturate(1.5 * h)), moss = lerp(float3(0.045, 0.060, 0.016), float3(0.105, 0.135, 0.040), saturate(1.6 * h));
    c = lerp(c, lerp(dirt, moss, smoothstep(0.42, 0.60, frac(Big * 3.7 + 0.2) * 0.5 + 0.5 * Big)), 0.92 * cover);
    c *= lerp(1.0, 0.84, paved * lies);
}
float hollow = saturate(1.8 * (Round - h - 0.03)), ridge = saturate(1.5 * (h - Round - 0.04));
return float4(saturate(c * (1.0 - 0.45 * hollow) * (1.0 + 0.14 * ridge) * lerp(0.55, 1.0, At.w)), s);
"""


def make_ground(colors, normals):
    m = new_material("M_VillageGround")
    vc, uv = vertex_color(m, -1900, 300), node(m, "TextureCoordinate", -1900, 0)
    # The village's covers unless VillageActor says others for its kind of place: cobbles, trail, dry grass and rock, with all three rules.
    slices, covers = node(m, "VectorParameter", -2400, 250, parameter_name="Covers", default_value=unreal.LinearColor(7.0, 12.0, 14.0, 15.0)), node(m, "AppendVector", -2150, 250)
    connect(slices, "", covers, "A")
    connect(slices, "A", covers, "B")
    rules = node(m, "VectorParameter", -2400, 450, parameter_name="Rules", default_value=unreal.LinearColor(1.0, 1.0, 1.0, 0.0))
    mix = custom(m, "Cover", -1650, 300, 3, COVER, Vc=(vc, ""), Covers=(covers, ""))
    col, bumps = texture_object(m, -2100, 600, "Colors", colors, True), texture_object(m, -2100, 800, "Normals", normals, False)
    small = custom(m, "Small", -1700, 0, 2, "return Uv / 2.6;", Uv=(uv, ""))
    # The cover that weighs most gives the depth, which runs out where the next one takes over.  Grass is not as deep.
    at = depth_node(m, -1450, -600, "Mix.x", "saturate(4.0 * (0.5 - Mix.z)) * (Mix.x == Covers.z && Rules.y > 0.5 ? 0.4 : 1.0)", col, small, dict(Mix=(mix, ""), Covers=(covers, ""), Rules=(rules, "")))
    far = custom(m, "Wide", -1350, 450, 3, "return float3(float2(Uv.x * 0.8 + Uv.y * 0.6, Uv.y * 0.8 - Uv.x * 0.6) / 23.0, 13.0);", Uv=(uv, ""))
    ta, tb, na, nb = (custom(m, n, -1050, y, 4, f"return Tex.SampleGrad(TexSampler, float3(At.xy, Mix.{k}), ddx(Uv), ddy(Uv));", Tex=(t, ""), At=(at, ""), Uv=(small, ""), Mix=(mix, ""))
                      for n, y, t, k in (("First", 0, col, "x"), ("Second", 250, col, "y"), ("FirstNormal", 500, bumps, "x"), ("SecondNormal", 750, bumps, "y")))
    around = custom(m, "Around", -1050, 1250, 1, "float2 dx = ddx(Uv), dy = ddy(Uv); float mip = 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) * 1048576.0 + 1e-9);"
                    " return lerp(Col.SampleLevel(ColSampler, float3(At.xy, Mix.x), max(mip + 1.0, 5.0)).a, Col.SampleLevel(ColSampler, float3(At.xy, Mix.y), max(mip + 1.0, 5.0)).a, Mix.z);",
                    Col=(col, ""), Uv=(small, ""), At=(at, ""), Mix=(mix, ""))
    big = sample(m, -1050, 1000, "Colors", colors, True, far)
    land = custom(m, "Land", -650, 0, 4, LAND, A=(ta, ""), B=(tb, ""), Mix=(mix, ""), Big=(big, "A"), At=(at, ""), Round=(around, ""), Covers=(covers, ""), Rules=(rules, ""))
    rgb, share = node(m, "ComponentMask", -400, 0, r=True, g=True, b=True, a=False), node(m, "ComponentMask", -400, 200, r=False, g=False, b=False, a=True)
    connect(land, "", rgb, "", "Input")
    connect(land, "", share, "", "Input")
    mel.connect_material_property(rgb, "", P.MP_BASE_COLOR)
    n = custom(m, "Relief", -300, 500, 3, "float2 n = (lerp(Na.rg, Nb.rg, S) * 2.0 - 1.004) * 1.35; n *= min(1.0, 0.96 / max(length(n), 1e-3)); return normalize(float3(n, sqrt(saturate(1.0 - dot(n, n))) + 0.02));",
               Na=(na, ""), Nb=(nb, ""), S=(share, ""))
    mel.connect_material_property(n, "", P.MP_NORMAL)
    mel.connect_material_property(node(m, "Constant", -200, 300, r=0.92), "", P.MP_ROUGHNESS)
    mel.connect_material_property(node(m, "Constant", -200, 400, r=0.2), "", P.MP_SPECULAR)
    finish(m)
    return m


# ---- plants, tools, crumbs -------------------------------------------------------------------------------------------

SKY = """
struct F
{
    float hash(float2 p) { p = frac(p * float2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x); }
    float noise(float2 p)
    {
        float2 i = floor(p), f = frac(p);
        f = f * f * (3.0 - 2.0 * f);
        return lerp(lerp(hash(i), hash(i + float2(1, 0)), f.x), lerp(hash(i + float2(0, 1)), hash(i + float2(1, 1)), f.x), f.y);
    }
    float cloud(float2 p)
    {
        float s = 0.0, a = 0.5;
        for (int k = 0; k < 5; ++k) { s += a * noise(p); p = float2(p.x * 1.6 - p.y * 1.2, p.x * 1.2 + p.y * 1.6) + 7.3; a *= 0.5; }
        return s;
    }
} f;
float3 d = normalize(At - Eye);
float z = max(d.z, 0.0), sun = saturate(dot(d, Sun));
float3 c = lerp(float3(0.80, 0.84, 0.88), float3(0.17, 0.30, 0.56), pow(z, 0.5));
c += float3(1.0, 0.82, 0.60) * (0.22 * pow(sun, 6.0) + 0.6 * pow(sun, 90.0));
float2 p = d.xy / (z + 0.10) * 1.25 + float2(0.006, 0.003) * T;
float n = f.cloud(p), lit = saturate(0.5 + 2.6 * (n - f.cloud(p + 0.22 * normalize(Sun.xy + 1e-3))));
float cover = smoothstep(0.40, 0.68, n) * smoothstep(0.0, 0.16, z);
float3 white = lerp(float3(0.46, 0.50, 0.57), float3(1.10, 1.07, 1.02), lit);
return lerp(c, white, 0.85 * cover) * Bright;
"""


def make_sky(sun):
    m = new_material("M_VillageSky", two_sided=True, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
    at, eye, time = node(m, "WorldPosition", -900, 0), node(m, "CameraPositionWS", -900, 150), node(m, "Time", -900, 300)
    way = node(m, "VectorParameter", -900, 450, parameter_name="Sun", default_value=unreal.LinearColor(*sun, 0.0))
    bright = node(m, "ScalarParameter", -900, 650, parameter_name="Bright", default_value=1.0)
    mel.connect_material_property(custom(m, "Sky", -500, 0, 3, SKY, At=(at, ""), Eye=(eye, ""), T=(time, ""), Sun=(way, ""), Bright=(bright, "")), "", P.MP_EMISSIVE_COLOR)
    finish(m)
    return m


def plants_picture():
    """Tufts of grass and twigs with leaves, drawn by scripts/art/make_village_plants.py: Art/plants.png of the plugin."""
    task = unreal.AssetImportTask()
    path = found("Plugins/Village/Art/plants.png", "Plugins/SliceKit/Art/plants.png")
    for k, v in dict(filename=path, destination_path=FOLDER, destination_name="T_VillagePlants", automated=True, replace_existing=True, save=True).items():
        task.set_editor_property(k, v)
    tools.import_asset_tasks([task])
    t = unreal.load_asset(f"{FOLDER}/T_VillagePlants")
    if not t:
        raise RuntimeError("could not import " + path)
    for k, v in dict(srgb=False, compression_settings=unreal.TextureCompressionSettings.TC_DEFAULT, do_scale_mips_for_alpha_coverage=True, alpha_coverage_thresholds=unreal.Vector4(0, 0, 0, 0.4)).items():
        t.set_editor_property(k, v)
    assets.save_loaded_asset(t)
    return t


# Every card shows a whole tuft of grass (its y from 0 to 1) or a twig with leaves (2 to 3).  The whole part of x says which one.
CARD_AT = """
float2 f = float2(frac(Uv.x), saturate(Uv.y < 1.5 ? Uv.y : Uv.y - 2.0)) * 0.94 + 0.03;
return float2((fmod(floor(Uv.x), 8.0) + f.x) / 8.0, (Uv.y < 1.5 ? 0.5 : 1.0) - 0.5 * f.y);
"""


def make_plant():
    m = new_material("M_VillagePlant", two_sided=True, blend_mode=unreal.BlendMode.BLEND_MASKED, opacity_mask_clip_value=0.4)
    vc = vertex_color(m, -900, 0)
    at = custom(m, "Where", -1000, 150, 2, CARD_AT, Uv=(node(m, "TextureCoordinate", -1200, 150), ""))
    card = node(m, "TextureSample", -800, 150, texture=plants_picture(), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    connect(at, "", card, "UVs", "Coordinates", "")
    rgb = custom(m, "Color", -450, 0, 3, "return lerp(Vc.rgb, float3(0.30, 0.245, 0.11), 0.75 * D) * 1.4 * L;", Vc=(vc, ""), L=(card, "R"), D=(card, "G"))
    mel.connect_material_property(rgb, "", P.MP_BASE_COLOR)
    mel.connect_material_property(card, "A", P.MP_OPACITY_MASK)
    # Both sides of a leaf are lit alike: the engine turns the normal of the far side round, and this turns it back.
    sign = node(m, "TwoSidedSign", -900, 300)
    mel.connect_material_property(custom(m, "Up", -600, 300, 3, "return float3(0.0, 0.0, S);", S=(sign, "")), "", P.MP_NORMAL)
    place, time = node(m, "WorldPosition", -900, 500), node(m, "Time", -900, 650)
    wind = custom(m, "Wind", -600, 500, 3, "float p = dot(At.xy, float2(0.0042, 0.0031)); float g = sin(1.7 * T + p) + 0.5 * sin(3.9 * T + 2.7 * p); return float3(4.0, 2.2, 0.0) * (g * Vc.a);",
                  At=(place, ""), T=(time, ""), Vc=(vc, ""))
    mel.connect_material_property(wind, "", P.MP_WORLD_POSITION_OFFSET)
    mel.connect_material_property(node(m, "Constant", -300, 100, r=0.95), "", P.MP_ROUGHNESS)
    mel.connect_material_property(node(m, "Constant", -300, 200, r=0.1), "", P.MP_SPECULAR)
    finish(m)
    return m


SHINE = """
float d = At.z + 0.75 * At.x + 0.35 * At.y - Shine;
float band = exp(-d * d / 11.0), tail = d < 0 ? exp(d / 11.0) : 0;
return Glow * (band * lerp(0.30, 0.95, M) + tail * lerp(0.05, 0.22, M)) * float3(1.0, 0.90, 0.72);
"""


def make_tool():
    m = new_material("M_VillageTool")
    vc = vertex_color(m, -700, 0)
    mel.connect_material_property(custom(m, "Color", -400, 0, 3, "return Vc.rgb * lerp(1.0, 0.50, Vc.a);", Vc=(vc, "")), "", P.MP_BASE_COLOR)
    metal = custom(m, "Metal", -400, 150, 1, "return Vc.a;", Vc=(vc, ""))
    mel.connect_material_property(metal, "", P.MP_METALLIC)
    mel.connect_material_property(custom(m, "Roughness", -450, 350, 1, "return lerp(0.75, 0.50, M);", M=(metal, "")), "", P.MP_ROUGHNESS)
    # A band of light that runs up the tool while its blow is worked out, with a fading tail.  "Shine": where it is, in cm along the handle.
    at = node(m, "LocalPosition", -700, 520)
    shine = node(m, "ScalarParameter", -700, 640, parameter_name="Shine", default_value=-100.0)
    glow = node(m, "ScalarParameter", -700, 740, parameter_name="Glow", default_value=0.0)
    mel.connect_material_property(custom(m, "Shines", -400, 550, 3, SHINE, At=(at, ""), Shine=(shine, ""), Glow=(glow, ""), M=(metal, "")), "", P.MP_EMISSIVE_COLOR)
    finish(m)
    return m


def make_crumb():
    m = new_material("M_VillageCrumb", used_with_instanced_static_meshes=True)
    parts = [(node(m, "PerInstanceCustomData", -700, 120 * i, data_index=i, const_default_value=0.3), "") for i in range(3)]
    mel.connect_material_property(custom(m, "Color", -400, 0, 3, "return float3(R, G, B);", R=parts[0], G=parts[1], B=parts[2]), "", P.MP_BASE_COLOR)
    mel.connect_material_property(node(m, "Constant", -400, 300, r=0.95), "", P.MP_ROUGHNESS)
    finish(m)
    return m


def make_dust():
    m = new_material("M_VillageDust", used_with_instanced_static_meshes=True, two_sided=True, blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT, shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
    d = [(node(m, "PerInstanceCustomData", -900, 110 * i, data_index=i, const_default_value=0.3), "") for i in range(5)]
    mel.connect_material_property(custom(m, "Color", -500, 0, 3, "return float3(R, G, B);", R=d[0], G=d[1], B=d[2]), "", P.MP_EMISSIVE_COLOR)
    puff = custom(m, "Puff", -500, 250, 1, '''
struct F { float h(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
  float n(float2 p) { float2 i = floor(p), f = frac(p); f = f * f * (3 - 2 * f); return lerp(lerp(h(i), h(i + float2(1, 0)), f.x), lerp(h(i + float2(0, 1)), h(i + 1), f.x), f.y); } } z;
float2 q = (Uv - 0.5) * 2;
float body = 0.65 * z.n(q * 2.1 + Salt * 37.0) + 0.35 * z.n(q * 5.3 + Salt * 91.0);
float edge = saturate(1 - length(q));
return Thick * saturate(edge * 1.9 - 0.75 * body) * saturate((Far - 45) / 90);''',
                  Uv=(node(m, "TextureCoordinate", -900, 600), ""), Thick=d[3], Salt=d[4], Far=(node(m, "PixelDepth", -900, 700), ""))
    soft = node(m, "DepthFade", -250, 250, fade_distance_default=22.0)
    connect(puff, "", soft, "Opacity", "InOpacity")
    mel.connect_material_property(soft, "", P.MP_OPACITY)
    finish(m)
    return m


# ---- the level -------------------------------------------------------------------------------------------------------

def make_level(skin, ground, plant, tool, crumb, dust, air):
    path = f"{FOLDER}/VillageMap"
    levels, actors = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem), unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if assets.does_asset_exist(path):
        levels.load_level(path)
        for a in actors.get_all_level_actors():
            if a.get_actor_label().startswith("Village"):
                actors.destroy_actor(a)
    elif not levels.new_level(path):
        raise RuntimeError("could not make " + path)

    def spawn(kind, name, at=(0, 0, 0), turn=(0, 0, 0)):
        a = actors.spawn_actor_from_class(getattr(unreal, kind), unreal.Vector(*at), unreal.Rotator(roll=turn[0], pitch=turn[1], yaw=turn[2]))
        a.set_actor_label("Village" + name)
        return a

    def put(o, **settings):
        for k, v in settings.items():
            o.set_editor_property(k, v)

    sun = spawn("DirectionalLight", "Sun", (0, 0, 5000), (0, SUN[0], SUN[1])).get_component_by_class(unreal.DirectionalLightComponent)
    put(sun, mobility=unreal.ComponentMobility.MOVABLE, intensity=10.0, light_color=unreal.Color(r=255, g=238, b=214), atmosphere_sun_light=False, dynamic_shadow_distance_movable_light=6500.0,
        dynamic_shadow_cascades=3, cascade_distribution_exponent=2.6, light_source_angle=0.6, shadow_bias=0.4)
    dome = spawn("StaticMeshActor", "Dome", (0, 0, 0))
    dome.set_actor_scale3d(unreal.Vector(8000, 8000, 8000))
    shape = dome.static_mesh_component
    shape.set_mobility(unreal.ComponentMobility.MOVABLE)
    shape.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Sphere"))
    shape.set_material(0, air)
    # Everyone stands inside it: it must not be solid.  (By itself it would take the sphere's own collision again on loading.)
    put(shape, use_default_collision=False)
    shape.set_collision_profile_name("NoCollision")
    put(shape, cast_shadow=False)
    # The sky's light: the dome, and once a village stands the houses and the land as well (VillageActor takes it anew).
    sky = spawn("SkyLight", "Sky", (0, 0, 3000)).get_component_by_class(unreal.SkyLightComponent)
    put(sky, mobility=unreal.ComponentMobility.MOVABLE, real_time_capture=False, intensity=0.95, lower_hemisphere_is_black=False, lower_hemisphere_color=unreal.LinearColor(0.13, 0.125, 0.10, 1.0))
    # Haze up to the hills on the horizon, which end in the colour the sky has there.  The dome itself lies beyond it.
    fog = spawn("ExponentialHeightFog", "Haze", (0, 0, -300)).get_component_by_class(unreal.ExponentialHeightFogComponent)
    put(fog, fog_density=0.017, fog_height_falloff=0.02, start_distance=1200.0, fog_max_opacity=0.97, fog_cutoff_distance=200000.0, fog_inscattering_luminance=unreal.LinearColor(0.64, 0.69, 0.75, 1.0),
        directional_inscattering_luminance=unreal.LinearColor(0.26, 0.20, 0.13, 1.0), directional_inscattering_exponent=6.0, directional_inscattering_start_distance=3000.0)
    look = spawn("PostProcessVolume", "Look")
    put(look, unbound=True)
    s = look.get_editor_property("settings")
    for k, v in dict(auto_exposure_min_brightness=-1.3, auto_exposure_max_brightness=1.0, auto_exposure_bias=0.35, auto_exposure_speed_up=2.0, auto_exposure_speed_down=1.2, vignette_intensity=0.32, bloom_intensity=0.35,
                     color_saturation=unreal.Vector4(1.0, 1.0, 1.0, 1.0), color_contrast=unreal.Vector4(1.10, 1.10, 1.10, 1.0),
                     color_gain_shadows=unreal.Vector4(0.97, 1.0, 1.04, 1.0)).items():
        s.set_editor_property("override_" + k, True)
        s.set_editor_property(k, v)
    look.set_editor_property("settings", s)
    village = spawn("VillageActor", "Itself")
    put(village, material=skin, ground_material=ground, plant_material=plant, tool_material=tool, crumb_material=crumb, crumb_mesh=unreal.load_asset("/Engine/BasicShapes/Cube"),
        dust_material=dust, dust_mesh=unreal.load_asset("/Engine/BasicShapes/Plane"))
    spawn("PlayerStart", "Start", (0, 0, 30000))
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    put(world.get_world_settings(), default_game_mode=unreal.VillageGameMode)
    levels.save_current_level()
    log("made the level " + path + ": press Play")


colors_default, normals_default = default_array("T_DefaultColors", True), default_array("T_DefaultNormals", False)
made = (make_tool(),) if WHAT == "tool" else (make_skin(colors_default, normals_default), make_ground(colors_default, normals_default), make_plant(), make_tool(), make_crumb(), make_dust(), make_sky(towards))
if WHAT == "all":
    make_level(*made)
assets.save_directory(FOLDER)
log("finished")
