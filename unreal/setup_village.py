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
import math
import sys

import unreal

ONLY_MATERIALS = len(sys.argv) > 1 and sys.argv[1] == "materials"
FOLDER = "/Game/Village"
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
assets = unreal.EditorAssetLibrary
P = unreal.MaterialProperty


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


# ---- walls, roofs, floors, pieces ------------------------------------------------------------------------------------

# Colour, and in the fourth number how open to the sky the place is.  Big: a slow drift of light and dark over a wall, from
# the height of the soil texture stretched wide.  Rock runs from grey into ochre with it, with thin dark veins, as the
# photographs of weathered cliffs do.  A fresh break is lighter than the weathered face around it.
SKIN = """
float id = round(Vc.r * 255.0);
float3 c = Tex.rgb;
float h = Tex.a, big = saturate(1.6 * Big - 0.3);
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
if (id >= 15.0)
{
    float g = dot(c, float3(0.3, 0.55, 0.15));
    float3 stone = lerp(float3(0.30, 0.29, 0.27), float3(0.42, 0.27, 0.13), smoothstep(0.35, 0.8, big + 0.35 * (h - 0.5)));
    if (id == 16.0) stone = lerp(float3(0.47, 0.355, 0.225), float3(0.50, 0.32, 0.155), smoothstep(0.3, 0.9, big + 0.35 * (h - 0.5)));      // inside sandstone
    c = stone * (0.35 + 6.0 * g) * lerp(0.55, 1.0, smoothstep(0.03, 0.16, abs(Big - 0.5) + 0.25 * h));
}
// Inside, brick is red, and patches of mortar stick to it.
if (id <= 1.0) c = lerp(c, lerp(float3(0.27, 0.245, 0.21), float3(0.30, 0.125, 0.075), smoothstep(0.2, 0.55, h)) * (0.35 + 1.5 * grey), 0.88 * fresh);
float dirt = lerp(0.72, 1.12, big);
c *= lerp(dirt, 1.0, fresh);
c = lerp(c, c * 1.35 + 0.012, fresh);
// Joints lie in shadow.  Plaster and boards have none: their height is only a gentle swell.
float deep = id == 3.0 || id == 4.0 ? 0.12 : id >= 8.0 && id <= 11.0 ? 0.45 : 1.0;
c *= lerp(1.0, lerp(0.72, 1.08, smoothstep(0.1, 0.7, h)), deep);
if (id == 0.0) c = lerp(dot(c, float3(0.3, 0.55, 0.15)).xxx * float3(1.08, 1.0, 0.88), c, 0.72);      // old brick is dusty
c *= 1.0 - 0.88 * Vc.a;
return float4(saturate(c), Vc.g * lerp(1.0, lerp(0.62, 1.0, h), deep) * (1.0 - 0.7 * Vc.a));
"""

NORMAL = """
float id = round(Vc.r * 255.0);
float2 n = (Nor.rg * 2.0 - 1.004) * Much * (id == 3.0 || id == 4.0 ? 0.42 : 1.0);      // plaster is flat, whatever its colour says
return normalize(float3(n, sqrt(saturate(1.0 - dot(n, n))) + 0.02));
"""


def make_skin(colors, normals):
    m = new_material("M_Village")
    vc, uv = vertex_color(m, -1500, 200), node(m, "TextureCoordinate", -1500, 0)
    at = custom(m, "Slice", -1250, 0, 3, "return float3(Uv, min(round(Vc.r * 255.0), 15.0));", Uv=(uv, ""), Vc=(vc, ""))
    far = custom(m, "Wide", -1250, 250, 3, "return float3(Uv * 0.23 + 0.37, 13.0);", Uv=(uv, ""))
    tex, nor, big = sample(m, -950, 0, "Colors", colors, True, at), sample(m, -950, 300, "Normals", normals, False, at), sample(m, -950, 550, "Colors", colors, True, far)
    skin = custom(m, "Skin", -550, 0, 4, SKIN, Tex=(tex, "RGBA"), Big=(big, "A"), Vc=(vc, ""), Uv=(uv, ""))
    rgb, ao = node(m, "ComponentMask", -300, 0, r=True, g=True, b=True, a=False), node(m, "ComponentMask", -300, 150, r=False, g=False, b=False, a=True)
    connect(skin, "", rgb, "", "Input")
    connect(skin, "", ao, "", "Input")
    mel.connect_material_property(rgb, "", P.MP_BASE_COLOR)
    mel.connect_material_property(ao, "", P.MP_AMBIENT_OCCLUSION)
    much = node(m, "ScalarParameter", -800, 800, parameter_name="Relief", default_value=1.0)
    n = custom(m, "Relief", -550, 350, 3, NORMAL, Nor=(nor, "RGBA"), Much=(much, ""), Vc=(vc, ""))
    mel.connect_material_property(n, "", P.MP_NORMAL)
    rough = custom(m, "Roughness", -550, 600, 1, "float id = round(Vc.r * 255.0); return (id == 6.0 ? 0.62 : id == 7.0 || id == 2.0 || id >= 15.0 ? 0.78 : 0.88) - 0.12 * Tex.a;", Vc=(vc, ""), Tex=(tex, "RGBA"))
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
float h = lerp(A.a, B.a, s);
return float4(saturate(c * lerp(0.7, 1.08, smoothstep(0.1, 0.7, h))), s);
"""


def make_ground(colors, normals):
    m = new_material("M_VillageGround")
    vc, uv = vertex_color(m, -1900, 300), node(m, "TextureCoordinate", -1900, 0)
    mix = custom(m, "Cover", -1650, 300, 3, COVER, Vc=(vc, ""))
    a = custom(m, "First", -1350, 0, 3, "return float3(Uv / 2.6, Mix.x);", Uv=(uv, ""), Mix=(mix, ""))
    b = custom(m, "Second", -1350, 200, 3, "return float3(Uv / 2.6, Mix.y);", Uv=(uv, ""), Mix=(mix, ""))
    far = custom(m, "Wide", -1350, 450, 3, "return float3(float2(Uv.x * 0.8 + Uv.y * 0.6, Uv.y * 0.8 - Uv.x * 0.6) / 23.0, 13.0);", Uv=(uv, ""))
    ta, tb = sample(m, -1050, 0, "Colors", colors, True, a), sample(m, -1050, 250, "Colors", colors, True, b)
    na, nb = sample(m, -1050, 500, "Normals", normals, False, a), sample(m, -1050, 750, "Normals", normals, False, b)
    big = sample(m, -1050, 1000, "Colors", colors, True, far)
    land = custom(m, "Land", -650, 0, 4, LAND, A=(ta, "RGBA"), B=(tb, "RGBA"), Mix=(mix, ""), Big=(big, "A"))
    rgb, share = node(m, "ComponentMask", -400, 0, r=True, g=True, b=True, a=False), node(m, "ComponentMask", -400, 200, r=False, g=False, b=False, a=True)
    connect(land, "", rgb, "", "Input")
    connect(land, "", share, "", "Input")
    mel.connect_material_property(rgb, "", P.MP_BASE_COLOR)
    n = custom(m, "Relief", -300, 500, 3, "float2 n = lerp(Na.rg, Nb.rg, S) * 2.0 - 1.004; return normalize(float3(n, sqrt(saturate(1.0 - dot(n, n))) + 0.02));",
               Na=(na, "RGBA"), Nb=(nb, "RGBA"), S=(share, ""))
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
float3 c = lerp(float3(0.98, 0.90, 0.76), float3(0.27, 0.38, 0.56), pow(z, 0.5));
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
    put(sun, mobility=unreal.ComponentMobility.MOVABLE, intensity=6.8, light_color=unreal.Color(r=255, g=226, b=188), atmosphere_sun_light=False, dynamic_shadow_distance_movable_light=6500.0,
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
    put(sky, mobility=unreal.ComponentMobility.MOVABLE, real_time_capture=False, intensity=1.25, lower_hemisphere_is_black=False, lower_hemisphere_color=unreal.LinearColor(0.16, 0.13, 0.10, 1.0))
    # Haze up to the hills on the horizon, which end in the colour the sky has there.  The dome itself lies beyond it.
    fog = spawn("ExponentialHeightFog", "Haze", (0, 0, -300)).get_component_by_class(unreal.ExponentialHeightFogComponent)
    put(fog, fog_density=0.028, fog_height_falloff=0.02, start_distance=1200.0, fog_max_opacity=0.97, fog_cutoff_distance=200000.0, fog_inscattering_luminance=unreal.LinearColor(0.80, 0.74, 0.64, 1.0),
        directional_inscattering_luminance=unreal.LinearColor(0.30, 0.19, 0.09, 1.0), directional_inscattering_exponent=6.0, directional_inscattering_start_distance=3000.0)
    look = spawn("PostProcessVolume", "Look")
    put(look, unbound=True)
    s = look.get_editor_property("settings")
    for k, v in dict(auto_exposure_min_brightness=-0.4, auto_exposure_max_brightness=1.0, auto_exposure_bias=0.35, auto_exposure_speed_up=2.0, auto_exposure_speed_down=1.2, vignette_intensity=0.32, bloom_intensity=0.35,
                     color_saturation=unreal.Vector4(0.94, 0.93, 0.90, 1.0), color_contrast=unreal.Vector4(1.05, 1.05, 1.05, 1.0)).items():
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


SUN = (-29.0, 38.0)                    # how far it looks down, and which way
a, b = math.radians(SUN[0]), math.radians(SUN[1])
towards = (-math.cos(a) * math.cos(b), -math.cos(a) * math.sin(b), -math.sin(a))
colors_default, normals_default = default_array("T_DefaultColors", True), default_array("T_DefaultNormals", False)
made = (make_skin(colors_default, normals_default), make_ground(colors_default, normals_default), make_plant(), make_tool(), make_crumb(), make_dust(), make_sky(towards))
if not ONLY_MATERIALS:
    make_level(*made)
assets.save_directory(FOLDER)
log("finished")
