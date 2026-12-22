"""Set up the abandoned village in an Unreal project (run inside the editor: File > Execute Python Script, after
scripts/export_unreal_village.py and a build with the Village plugin).

It makes, in /Game/Village:
  M_Village        walls, roofs, floors and everything broken off them, read from two texture arrays.  The vertex colour
                   says which texture (red), how much sky a place sees (green), whether it is a fresh break (blue) and
                   whether it is a crack (alpha)
  M_VillageGround  the land: cobbles, trail, dry grass and bare rock by the vertex colour, soil where none of them lies
  M_VillagePlant, M_VillageTool, M_VillageCrumb   colours straight from the vertices, no textures
  M_VillageDust    soft puffs of dust that a blow throws up
  M_VillageSky     a hazy afternoon sky with clouds, on a dome
  VillageMap       a level with a low sun, that sky, haze, and one VillageActor that builds the village when play starts

Run it again to make the materials and the level anew.  `py "<path>/setup_village.py" materials` leaves the level alone.
"""
import json
import math
import sys

import unreal

ONLY_MATERIALS = len(sys.argv) > 1 and sys.argv[1] == "materials"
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

def depths():
    """For every material number, how deep its height map reaches, in textures, and how its stones are laid: from VillageData/textures.json."""
    path = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()) + "VillageData/textures.json"
    made = json.load(open(path))["materials"]
    deep = [m["relief"] / 1024.0 for m in made]
    rock = deep[15]
    units = [m["units"] for m in made] + [[0, 0, 0, 0]] * 32
    return len(deep), ", ".join(f"{d:.4f}" for d in (deep + [rock] * 32)[:32]), ", ".join("float4(%g, %g, %.6f, %g)" % tuple(u) for u in units[:32])


SLICES, DEPTHS, UNITS = depths()
# The line of sight is followed into the height map until it meets the surface (parallax occlusion mapping), then a second
# line from there towards the sun tells whether a stone beside it throws its shadow there.  It gives the place in the
# texture that is seen (x, y), its height (z) and how much sun it gets (w).  Far off it fades into the plain normal map.
DEPTH = """
static const float Deeps[32] = { %s };
float2 dx = ddx(Uv), dy = ddy(Uv);
float mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) * 1048576.0 + 1e-9));
float slice = %s, deep = Deeps[(int)slice] * Much * saturate((1700.0 - Far) / 700.0) * (%s);
float2 at = Uv;
float h = Col.SampleLevel(ColSampler, float3(at, slice), mip).a, lit = 1.0;
[branch] if (deep > 0.0004 && V.z > 0.02)
{
    float2 way = V.xy / max(V.z, 0.28) * deep;
    int n = (int)ceil(lerp(Steps, 0.45 * Steps, V.z));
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
    [branch] if (S.z > 0.04)
    {
        float2 up = S.xy / max(S.z, 0.2) * deep;
        float block = 0.0, rest = min(1.0 - h, 0.8);
        [loop] for (int j = 1; j <= 5; ++j)
        {
            float s = rest * (j - 0.5 * start) / 5.0;
            block = max(block, Col.SampleLevel(ColSampler, float3(at + up * s, slice), mip).a - h - s);
        }
        lit = lerp(1.0, 1.0 - saturate(7.0 * block), saturate(deep * 250.0));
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
# Moss grows in patches where it is damp, over the same stones: old brick, cut stone and slate each have a mossy double whose
# joints lie in the same places.  On other masonry it starts in the joints and is
# only a colour, and plaster gets a dull green stain.  The vertex colour's alpha says how damp (0 to 0.8), and 1 marks a crack.
MOSS = """
float id = round(Vc.r * 255.0), damp = Vc.a < 0.9 ? Vc.a / 0.8 : 0.0;
float twin = id == 0.0 || id == 19.0 ? 16.0 : id == 2.0 ? 17.0 : id == 6.0 ? 20.0 : -1.0;
if (damp <= 0.0 || Vc.b > 0.6) return 0.0;
if (id == 3.0 || id == 4.0) return float2(-1.0, 0.6 * smoothstep(0.4, 1.25, damp + 1.2 * (Big - 0.5) + 0.35 * (0.5 - At.z)));
if (twin < 0.0 || twin >= %d.0) return float2(-1.0, saturate((1.5 * damp - (id == 5.0 ? 0.95 : 0.8) + 2.2 * (Big - 0.5) + 0.9 * (0.55 - At.z)) * 2.6));      // no double: it creeps out of the joints
return float2(twin, saturate((1.75 * damp - 0.62 + 1.9 * (Big - 0.5) + 0.35 * (0.5 - At.z)) * 3.5));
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
static const float4 Units[32] = { %s };
float id = round(Vc.r * 255.0);
float4 u = Units[(int)min(id, 31.0)];
float2 at = u.w > 0.5 ? At.yx : At.xy;
float2 cell = float2(0.5, u.y > 0.0 ? at.y * u.y + 0.61 : 0.5);
float row = u.y > 0.0 ? floor(cell.y) : 0.0;
if (u.x > 0.0) cell.x = at.x * u.x + 0.37 + frac(row * u.z);
float one = u.x > 0.0 ? floor(cell.x) : 0.0;
""" % UNITS
STONES = CELL + """
if (u.x + u.y <= 0.0 || Vc.b > 0.6) return float4(0.0, 0.0, 0.0, 0.0);
float2 wide = fwidth(u.w > 0.5 ? Uv.yx : Uv) * u.xy;
float4 h = frac(sin(float4(dot(float2(one, row), float2(12.9898, 78.233)), dot(float2(one, row), float2(39.346, 11.135)), dot(float2(one, row), float2(73.156, 52.235)), dot(float2(one, row), float2(26.651, 91.417)))) * 43758.5453) * 2.0 - 1.0;
float2 edge = min(frac(cell), 1.0 - frac(cell));
return h * smoothstep(0.0, 0.10, min(edge.x, edge.y)) * saturate(1.6 - 3.0 * max(wide.x, wide.y));
"""
# Close by, the grain and the fine cracks of rock, from the rock texture drawn small: a texture of 2 m has none of its own.
# x how much lighter or darker, y cracks, z and w how it bends the normal.  Each stone takes it from another place, or one
# would see the same crack on all of them.
DETAIL = CELL + """
float near = saturate((1500.0 - Far) / 1000.0) * step(Vc.a, 0.9);
if (id >= 8.0 && id <= 11.0) near = 0.0;                                   // wood has its own grain
float2 dx = ddx(Uv), dy = ddy(Uv);
[branch] if (near <= 0.0) return float4(0.0, 0.0, 0.0, 0.0);
float3 spot = float3(float2(-At.y, At.x) * 3.7 + frac(sin(float2(dot(float2(one, row), float2(45.164, 27.619)), dot(float2(one, row), float2(17.317, 63.121)))) * 24634.6345) * step(Vc.b, 0.6), 15.0);
float4 c = Col.SampleGrad(ColSampler, spot, float2(-dx.y, dx.x) * 3.7, float2(-dy.y, dy.x) * 3.7);
float2 n = Nor.SampleGrad(NorSampler, spot, float2(-dx.y, dx.x) * 3.7, float2(-dy.y, dy.x) * 3.7).rg * 2.0 - 1.004;
return near * float4(clamp(dot(c.rgb, float3(0.3, 0.55, 0.15)) / 0.035, 0.3, 2.2) - 1.0, smoothstep(0.30, 0.10, c.a), n.y, -n.x);
"""
SKIN = """
static const float Colourful[23] = { 0.80, 0.62, 0.55, 0.78, 0.90, 0.56, 0.45, 0.70, 1.0, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.85, 0.85, 0.80, 0.75, 0.75, 0.60, 0.60 };
float id = round(Vc.r * 255.0);
if (id == 30.0) id = 16.0; else if (id >= 16.0) id += 1.0;                // below, 16 is the inside of sandstone
float3 c = Tex.rgb;
float h = At.z, big = saturate(1.6 * Big - 0.3);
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
// Inside, brick is red, and patches of mortar stick to it.
if (id == 19.0 || id == 20.0) c = lerp(c, grey.xxx * float3(1.25, 1.17, 1.02), 0.75 * fresh);      // clean stone under the weathered skin
if (id <= 1.0 || id == 22.0) c = lerp(c, lerp(float3(0.27, 0.245, 0.21), float3(0.30, 0.125, 0.075), smoothstep(0.2, 0.55, h)) * (0.35 + 1.5 * grey), 0.88 * fresh);
if (id == 3.0 || id == 4.0) c *= lerp(1.0, float3(0.62, 0.62, 0.50), Moss.y);                 // plaster is only stained
else if (Moss.x < 0.0 && (id < 8.0 || id > 16.0)) c = lerp(c, lerp(float3(0.034, 0.038, 0.018), float3(0.105, 0.112, 0.054), saturate(1.7 * grey + 0.5 * (h - 0.5))), 0.8 * Moss.y);
// Weather takes the colour out, and leaves each stone its own: some lighter, some warmer, with stains of rust and ochre.
bool wood = id >= 8.0 && id <= 11.0, plaster = id == 3.0 || id == 4.0;
float g = dot(c, float3(0.3, 0.55, 0.15));
c = lerp(g.xxx, c, lerp(Colourful[(int)min(id, 22.0)], 1.0, 0.5 * fresh));
c *= 1.0 + (wood ? 0.18 : 0.27) * Stone.x;
c *= lerp(1.0, Stone.y > 0.0 ? float3(1.16, 1.0, 0.78) : float3(0.93, 1.0, 1.09), (wood ? 0.4 : 0.9) * abs(Stone.y));
if (!wood && !plaster) c = lerp(c, g * float3(1.28, 0.98, 0.64), 0.38 * smoothstep(0.5, 0.95, big + 0.3 * Stone.y) * (1.0 - fresh));
c *= (1.0 + (plaster ? 0.22 : id == 5.0 ? 0.32 : 0.45) * Fine.x) * (1.0 - (plaster ? 0.2 : 0.42) * Fine.y);
if (plaster) c *= float3(1.10, 0.985, 0.92);                                 // yellowish lime in the blue light of the shade would look green
float dirt = plaster ? lerp(0.86, 1.05, big) : lerp(0.72, 1.12, big);
c *= lerp(dirt, 1.0, fresh);
c = lerp(c, c * 1.35 + 0.012, fresh);
// Joints lie in shadow, both the sun's (At.w) and that of the stones around them, which leave them little sky.
float deep = id == 3.0 || id == 4.0 ? 0.4 : id >= 8.0 && id <= 11.0 ? 0.6 : 1.0;
float hollow = saturate(1.9 * (Round - h - 0.03)) * deep, ridge = saturate(1.6 * (h - Round - 0.04)) * deep;
// Mortar lies in them, pale, where the weather has not washed it out.  Dry walls, cobbles and roofs have none.
float filled = (id <= 2.0 || id == 17.0 || id == 18.0 || id == 20.0 || id == 22.0 ? 1.0 : 0.0) * smoothstep(0.30, 0.62, Big + 0.12 * Fine.x) * (1.0 - fresh);
c = lerp(c, float3(0.30, 0.272, 0.228) * (1.0 + 0.4 * Fine.x), 0.7 * hollow * filled);
c *= (1.0 - lerp(0.40, 0.10, filled) * hollow) * (1.0 + 0.10 * ridge) * lerp(1.0, 0.52, (1.0 - At.w) * lerp(0.6, 1.0, deep) * (1.0 - 0.6 * filled));
if (id == 0.0) c = lerp(dot(c, float3(0.3, 0.55, 0.15)).xxx * float3(1.08, 1.0, 0.88), c, lerp(0.72, 1.0, saturate(Moss.y)));      // old brick is dusty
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
float2 n = (Nor.rg * 2.0 - 1.004) * Much * (id == 3.0 || id == 4.0 ? 0.6 : 1.0);      // plaster is flat, whatever its colour says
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


def make_skin(colors, normals):
    m = new_material("M_Village")
    vc, uv = vertex_color(m, -1500, 200), node(m, "TextureCoordinate", -1500, 0)
    far = custom(m, "Wide", -1250, 250, 3, "return float3(Uv * 0.23 + 0.37, 13.0);", Uv=(uv, ""))
    big = sample(m, -950, 550, "Colors", colors, True, far)
    col, bumps = texture_object(m, -1900, 0, "Colors", colors, True), texture_object(m, -1900, 300, "Normals", normals, False)
    # A fresh break is a small face: its own shape is modelled, so the texture on it is not as deep.
    at = depth_node(m, -1100, -500, f"(round(Vc.r * 255.0) < {SLICES}.0 ? round(Vc.r * 255.0) : 15.0)", "step(Vc.a, 0.9) * (1.0 - 0.6 * Vc.b)", col, uv, dict(Vc=(vc, "")))
    moss = custom(m, "Moss", -900, 850, 2, MOSS % SLICES, Vc=(vc, ""), Big=(big, "A"), At=(at, ""))
    tex, nor = (custom(m, "Read" + n, -800, y, 4, READ % SLICES, Tex=(t, ""), Uv=(uv, ""), At=(at, ""), Vc=(vc, ""), Moss=(moss, "")) for n, t, y in (("Colour", col, 0), ("Normal", bumps, 300)))
    around = custom(m, "Around", -800, 150, 1, ROUND % SLICES, Col=(col, ""), Uv=(uv, ""), At=(at, ""), Vc=(vc, ""))
    stone = custom(m, "Stones", -900, 1000, 4, STONES, Vc=(vc, ""), At=(at, ""), Uv=(uv, ""))
    fine = custom(m, "Fine", -900, 1150, 4, DETAIL, Vc=(vc, ""), At=(at, ""), Uv=(uv, ""), Col=(col, ""), Nor=(bumps, ""), Far=(node(m, "PixelDepth", -1100, 1150), ""))
    skin = custom(m, "Skin", -550, 0, 4, SKIN, Stone=(stone, ""), Fine=(fine, ""), Tex=(tex, ""), Big=(big, "A"), Vc=(vc, ""), Uv=(uv, ""), At=(at, ""), Round=(around, ""), Moss=(moss, ""))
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
    rough = custom(m, "Roughness", -550, 600, 1, "float id = round(Vc.r * 255.0); return (id == 6.0 ? 0.62 : id == 7.0 || id == 2.0 || id >= 15.0 ? 0.78 : 0.88) - 0.16 * At.z + 0.1 * Moss.y;", Vc=(vc, ""), At=(at, ""), Moss=(moss, ""))
    mel.connect_material_property(rough, "", P.MP_ROUGHNESS)
    mel.connect_material_property(node(m, "Constant", -300, 700, r=0.28), "", P.MP_SPECULAR)
    finish(m)
    return m


# ---- the land --------------------------------------------------------------------------------------------------------

# The two covers that weigh most at a place, and how they share it: x and y their slices, z the second one's share.
COVER = """
float w[5] = { Vc.r, Vc.g, Vc.b * 0.95, Vc.a, saturate(1.0 - Vc.r - Vc.g - Vc.b - Vc.a) + 0.02 };
float id[5] = { 7.0, 12.0, 14.0, 15.0, 13.0 };
int a = 0, b = 1;
if (w[1] > w[0]) { a = 1; b = 0; }
for (int i = 2; i < 5; ++i)
{
    if (w[i] > w[a]) { b = a; a = i; }
    else if (w[i] > w[b]) b = i;
}
return float3(id[a], id[b], w[b] / max(1e-3, w[a] + w[b]));
"""
# Whatever stands higher shows first: grass between the cobbles, soil in the hollows of a trail.
LAND = """
float lead = (1.0 - Mix.z) * (0.35 + A.a), next = Mix.z * (0.35 + B.a), top = max(lead, next) - 0.09;
float s = max(0.0, next - top) / max(1e-4, max(0.0, lead - top) + max(0.0, next - top));
float big = saturate(1.6 * Big - 0.3);
float3 ca = A.rgb, cb = B.rgb;
float3 stone = lerp(float3(0.30, 0.29, 0.27), float3(0.42, 0.27, 0.13), smoothstep(0.35, 0.8, big));
if (Mix.x == 15.0) ca = stone * (0.35 + 6.0 * dot(ca, float3(0.3, 0.55, 0.15)));
if (Mix.y == 15.0) cb = stone * (0.35 + 6.0 * dot(cb, float3(0.3, 0.55, 0.15)));
float3 straw = lerp(float3(0.42, 0.46, 0.20), float3(0.78, 0.70, 0.42), saturate(0.15 + 1.1 * big));      // greener where it is damp
if (Mix.x == 14.0) ca *= straw;
if (Mix.y == 14.0) cb *= straw;
float3 c = lerp(ca, cb, s) * lerp(0.70, 1.18, big);
c = lerp(dot(c, float3(0.3, 0.55, 0.15)).xxx * float3(1.06, 1.0, 0.89), c, 0.6);               // sun and rain have bleached it
float h = lerp(A.a, B.a, s);
float hollow = saturate(1.8 * (Round - h - 0.03)), ridge = saturate(1.5 * (h - Round - 0.04));
return float4(saturate(c * (1.0 - 0.45 * hollow) * (1.0 + 0.14 * ridge) * lerp(0.55, 1.0, At.w)), s);
"""


def make_ground(colors, normals):
    m = new_material("M_VillageGround")
    vc, uv = vertex_color(m, -1900, 300), node(m, "TextureCoordinate", -1900, 0)
    mix = custom(m, "Cover", -1650, 300, 3, COVER, Vc=(vc, ""))
    col, bumps = texture_object(m, -2100, 600, "Colors", colors, True), texture_object(m, -2100, 800, "Normals", normals, False)
    small = custom(m, "Small", -1700, 0, 2, "return Uv / 2.6;", Uv=(uv, ""))
    # The cover that weighs most gives the depth, which runs out where the next one takes over.
    at = depth_node(m, -1450, -600, "Mix.x", "saturate(4.0 * (0.5 - Mix.z)) * (Mix.x == 14.0 ? 0.4 : 1.0)", col, small, dict(Mix=(mix, "")))
    far = custom(m, "Wide", -1350, 450, 3, "return float3(float2(Uv.x * 0.8 + Uv.y * 0.6, Uv.y * 0.8 - Uv.x * 0.6) / 23.0, 13.0);", Uv=(uv, ""))
    ta, tb, na, nb = (custom(m, n, -1050, y, 4, f"return Tex.SampleGrad(TexSampler, float3(At.xy, Mix.{k}), ddx(Uv), ddy(Uv));", Tex=(t, ""), At=(at, ""), Uv=(small, ""), Mix=(mix, ""))
                      for n, y, t, k in (("First", 0, col, "x"), ("Second", 250, col, "y"), ("FirstNormal", 500, bumps, "x"), ("SecondNormal", 750, bumps, "y")))
    around = custom(m, "Around", -1050, 1250, 1, "float2 dx = ddx(Uv), dy = ddy(Uv); float mip = 0.5 * log2(max(dot(dx, dx), dot(dy, dy)) * 1048576.0 + 1e-9);"
                    " return lerp(Col.SampleLevel(ColSampler, float3(At.xy, Mix.x), max(mip + 1.0, 5.0)).a, Col.SampleLevel(ColSampler, float3(At.xy, Mix.y), max(mip + 1.0, 5.0)).a, Mix.z);",
                    Col=(col, ""), Uv=(small, ""), At=(at, ""), Mix=(mix, ""))
    big = sample(m, -1050, 1000, "Colors", colors, True, far)
    land = custom(m, "Land", -650, 0, 4, LAND, A=(ta, ""), B=(tb, ""), Mix=(mix, ""), Big=(big, "A"), At=(at, ""), Round=(around, ""))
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
float3 c = lerp(float3(0.92, 0.87, 0.78), float3(0.24, 0.35, 0.54), pow(z, 0.5));
c += float3(1.0, 0.70, 0.38) * (0.30 * pow(sun, 6.0) + 0.6 * pow(sun, 90.0));
float2 p = d.xy / (z + 0.10) * 1.25 + float2(0.006, 0.003) * T;
float n = f.cloud(p), lit = saturate(0.5 + 2.6 * (n - f.cloud(p + 0.22 * normalize(Sun.xy + 1e-3))));
float cover = smoothstep(0.40, 0.68, n) * smoothstep(0.0, 0.16, z);
float3 white = lerp(float3(0.42, 0.44, 0.49), float3(1.12, 1.03, 0.92), lit);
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


def make_plant():
    m = new_material("M_VillagePlant", two_sided=True)
    vc = vertex_color(m, -900, 0)
    mel.connect_material_property(custom(m, "Color", -600, 0, 3, "return Vc.rgb;", Vc=(vc, "")), "", P.MP_BASE_COLOR)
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


def make_tool():
    m = new_material("M_VillageTool")
    vc = vertex_color(m, -700, 0)
    mel.connect_material_property(custom(m, "Color", -400, 0, 3, "return Vc.rgb;", Vc=(vc, "")), "", P.MP_BASE_COLOR)
    metal = custom(m, "Metal", -400, 150, 1, "return Vc.a;", Vc=(vc, ""))
    mel.connect_material_property(metal, "", P.MP_METALLIC)
    mel.connect_material_property(custom(m, "Roughness", -450, 350, 1, "return lerp(0.75, 0.42, M);", M=(metal, "")), "", P.MP_ROUGHNESS)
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
    put(sun, mobility=unreal.ComponentMobility.MOVABLE, intensity=9.5, light_color=unreal.Color(r=255, g=224, b=184), atmosphere_sun_light=False, dynamic_shadow_distance_movable_light=6500.0,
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
    put(sky, mobility=unreal.ComponentMobility.MOVABLE, real_time_capture=False, intensity=0.95, lower_hemisphere_is_black=False, lower_hemisphere_color=unreal.LinearColor(0.16, 0.13, 0.10, 1.0))
    # Haze up to the hills on the horizon, which end in the colour the sky has there.  The dome itself lies beyond it.
    fog = spawn("ExponentialHeightFog", "Haze", (0, 0, -300)).get_component_by_class(unreal.ExponentialHeightFogComponent)
    put(fog, fog_density=0.017, fog_height_falloff=0.02, start_distance=1200.0, fog_max_opacity=0.97, fog_cutoff_distance=200000.0, fog_inscattering_luminance=unreal.LinearColor(0.74, 0.71, 0.66, 1.0),
        directional_inscattering_luminance=unreal.LinearColor(0.30, 0.19, 0.09, 1.0), directional_inscattering_exponent=6.0, directional_inscattering_start_distance=3000.0)
    look = spawn("PostProcessVolume", "Look")
    put(look, unbound=True)
    s = look.get_editor_property("settings")
    for k, v in dict(auto_exposure_min_brightness=-1.3, auto_exposure_max_brightness=1.0, auto_exposure_bias=0.35, auto_exposure_speed_up=2.0, auto_exposure_speed_down=1.2, vignette_intensity=0.32, bloom_intensity=0.35,
                     color_saturation=unreal.Vector4(0.95, 0.95, 0.95, 1.0), color_contrast=unreal.Vector4(1.08, 1.08, 1.08, 1.0),
                     color_gain_shadows=unreal.Vector4(0.95, 0.99, 1.07, 1.0)).items():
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
made = (make_skin(colors_default, normals_default), make_ground(colors_default, normals_default), make_plant(), make_tool(), make_crumb(), make_dust(), make_sky(towards))
if not ONLY_MATERIALS:
    make_level(*made)
assets.save_directory(FOLDER)
log("finished")
