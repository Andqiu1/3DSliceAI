"""Makes the materials of the golems (run inside the editor, after setup_village.py):

  T_GolemPaint     iron, leather, cloth, rope, leaves ... in sixteen squares: Art/golem_paint.png of the plugin (scripts/art/make_golem_paint.py)
  M_GolemPaint     what is painted on a golem, a worker's tool too: the colour of the vertices, with the square that their fourth number names
  M_GolemEyes      the eyes: the colour of the vertices, shining through cut glass.  "Glow": how bright

Without them the game draws both with the material of the tools.
"""
import unreal

mel, assets, tools = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary, unreal.AssetToolsHelpers.get_asset_tools()
FOLDER = "/Game/Village"
P = unreal.MaterialProperty

# Where a place lies in the picture, and how fast that changes, from the place in its square before it repeats.
WHERE = """
float k = floor(Vc.a * 255.0 / 16.0);
float2 cell = float2(fmod(k, 4.0), floor(k / 4.0));
float2 at = (cell + (frac(Uv) * 224.0 + 16.0) / 256.0) / 4.0;
float s = 224.0 / 1024.0;
return Texture2DSampleGrad(Sheet, SheetSampler, at, ddx(Uv) * s, ddy(Uv) * s);
"""
LEAN = "float2 n = 1.0 - 2.0 * T.gb; return float3(-n * 1.0, sqrt(saturate(1.0 - dot(n, n))));"
METAL = "float k = floor(Vc.a * 255.0 / 16.0); return (k == 1.0 ? 0.65 : k == 2.0 ? 0.80 : k == 14.0 ? 0.85 : 0.0) * saturate(1.7 - 1.3 * T.a);"


def picture():
    task = unreal.AssetImportTask()
    plugins = unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_plugins_dir())
    path = next((p for p in (f"{plugins}{name}/Art/golem_paint.png" for name in ("Village", "SliceKit")) if unreal.Paths.file_exists(p)), None)
    if not path:
        raise RuntimeError("there is no Art/golem_paint.png in the plugin")
    for k, v in dict(filename=path, destination_path=FOLDER, destination_name="T_GolemPaint", automated=True, replace_existing=True, save=True).items():
        task.set_editor_property(k, v)
    tools.import_asset_tasks([task])
    t = unreal.load_asset(f"{FOLDER}/T_GolemPaint")
    if not t:
        raise RuntimeError("could not import " + path)
    for k, v in dict(srgb=False, compression_settings=unreal.TextureCompressionSettings.TC_BC7).items():
        t.set_editor_property(k, v)
    assets.save_loaded_asset(t)
    return t


def material(name, **settings):
    path = f"{FOLDER}/{name}"
    m = unreal.load_asset(path) if assets.does_asset_exist(path) else tools.create_asset(name, FOLDER, unreal.Material, unreal.MaterialFactoryNew())
    mel.delete_all_material_expressions(m)
    for k, v in settings.items():
        m.set_editor_property(k, v)
    return m


def node(m, kind, x, y, **settings):
    e = mel.create_material_expression(m, getattr(unreal, "MaterialExpression" + kind), x, y)
    for k, v in settings.items():
        e.set_editor_property(k, v)
    return e


def connect(a, out, b, into):
    if not mel.connect_material_expressions(a, out, b, into):
        raise RuntimeError(f"could not connect {a.get_name()} to {into} of {b.get_name()}")


def custom(m, x, y, size, code, **inputs):
    c = node(m, "Custom", x, y, output_type=getattr(unreal.CustomMaterialOutputType, f"CMOT_FLOAT{size}"), code=code)
    names = []
    for n in inputs:
        i = unreal.CustomInput()
        i.set_editor_property("input_name", n)
        names.append(i)
    c.set_editor_property("inputs", names)
    for n, e in inputs.items():
        connect(e, "", c, n)
    return c


def painted(m, sheet):
    """The four numbers of the vertices, and those of the picture there."""
    vc, both = node(m, "VertexColor", -1100, 0), node(m, "AppendVector", -950, 0)
    connect(vc, "", both, "A")
    connect(vc, "A", both, "B")
    picture_ = node(m, "TextureObject", -1100, 300, texture=sheet, sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    return both, custom(m, -750, 150, 4, WHERE, Vc=both, Uv=node(m, "TextureCoordinate", -1100, 180), Sheet=picture_)


sheet = picture()

m = material("M_GolemPaint", two_sided=False)
vc, t = painted(m, sheet)
mel.connect_material_property(custom(m, -400, 0, 3, "return saturate(Vc.rgb * T.r * 2.0);", Vc=vc, T=t), "", P.MP_BASE_COLOR)
mel.connect_material_property(custom(m, -400, 150, 3, LEAN, T=t), "", P.MP_NORMAL)
mel.connect_material_property(custom(m, -400, 300, 1, "return T.a;", T=t), "", P.MP_ROUGHNESS)
mel.connect_material_property(custom(m, -400, 450, 1, METAL, Vc=vc, T=t), "", P.MP_METALLIC)
mel.connect_material_property(node(m, "Constant", -400, 600, r=0.35), "", P.MP_SPECULAR)
mel.recompile_material(m)
assets.save_loaded_asset(m)
unreal.log("[Village] made M_GolemPaint")

m = material("M_GolemEyes", shading_model=unreal.MaterialShadingModel.MSM_UNLIT)
vc, t = painted(m, sheet)
glow = node(m, "ScalarParameter", -600, 400, parameter_name="Glow", default_value=6.0)
mel.connect_material_property(custom(m, -400, 0, 3, "float c = 2.0 * T.r; return Vc.rgb * Glow * c * c;", Vc=vc, T=t, Glow=glow), "", P.MP_EMISSIVE_COLOR)
mel.recompile_material(m)
assets.save_loaded_asset(m)
unreal.log("[Village] made M_GolemEyes")
