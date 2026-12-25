# Texture catalogue and the demo training plan

Updated 2026-12-22. Every texture we have: 192 from Poly Haven in `assets/polyhaven/` (CC0; 48 added today) plus the 8
originals in `assets/`. Each one's kind and surface were set by eye on the sorting page, one at a time, with its height
map beside it; they are in [`assets/texture_labels.json`](../assets/texture_labels.json) (kind, surface, role in run D),
which the run reads. The lattice and direction columns are what `pitch.lattice_params` and `flow.measure_flow` measure.
Kinds as in [universal-architecture.md](universal-architecture.md):

- **Regular:** a lattice that repeats exactly (bricks, tiles, weave, corrugation, herringbone, panels).
- **Semi-regular:** rows or cells whose sizes vary (cobbles, stone walls, flagstones, cracked mud, crack networks).
- **Irregular:** no layout; shapes from noise (soil, rock, grain, sand, bark). Wood grain alone is irregular, with a
  direction; boards with seams are not.
- **Special:** one or a few large features across the photo (a seam, a door frame, tyre tracks, furrows). A generator
  that sees 96 px cannot learn these from one photo, and they teach it to scatter pieces of them everywhere.

**Surface:** smooth if the faces between the layout's gaps are flat (polished wood, glazed tile, paint, sealed metal),
rough if grit or small bumps cover them. Smooth textures are trained without the fine per-stage noise (`--no-fine`),
the change that stopped the generator drawing pine as bumpy.

## Counts

| Kind | All | Smooth | Rough | Train | Held out | Left out |
|---|---|---|---|---|---|---|
| Regular | 66 | 49 | 17 | 59 | 7 | 0 |
| Semi-regular | 43 | 10 | 33 | 40 | 3 | 0 |
| Irregular | 79 | 10 | 69 | 74 | 5 | 0 |
| Special | 12 | 5 | 7 | 0 | 2 | 10 |
| **All** | **200** | **74** | **126** | **173** | **17** | **10** |

The 17 held out are run U's 16 (so the pitch check compares directly with run L's 58 of 64) plus `trail`.

**What the sorting changed** (24 kinds of 200, most of them on the edges between two kinds):
- Planks and panels laid in a fixed pattern (`wooden_floor_01`, `laminate_floor_02`, `plank_flooring_04`,
  `dark_paneled_wood`) are regular, not semi-regular.
- Some bricks and roof tiles that vary a lot (`brick_wall_005`, `castle_brick_broken_06`, `clay_roof_tiles_02`,
  `white_sandstone_bricks`) are semi-regular.
- Plaster with crack networks or trowel patches (`blue_plaster_wall`, `beige_wall_001`, `concrete_slab_wall`,
  `patterned_clay_plaster`) is semi-regular.
- `terrazzo_tiles` (a tile grid shows in its height), `dirty_carpet` and `faux_fur_geometric` are regular.
- `granite_tile_03`, `japanese_wooden_wall` and `rough_pine_door` are regular rather than special, so run D trains on
  them; `fabric_leather_01` (one stitched seam), `farm_furrows` and `reed_roof_03` are special and left out.
- `park_dirt` is marked regular; that may be a slip (it looks like plain dirt). It stays as marked until checked.

## What we have against what was wanted

| Kind | Before today | Now | Wanted | Still missing |
|---|---|---|---|---|
| Regular | 40 | 66 | about 55 | hexagons, chevron, diamond, Flemish bond. Herringbone (5), basketweave (4 with the bricks), knit and fine weave (5) are now in, but today's lattice is axis-aligned, so diagonal layouts get no lattice input. |
| Semi-regular | 28 | 43 | about 40 | crazy paving is still only 1 |
| Irregular | 72 | 79 | about 75 | connected cracks and veins: 3 irregular ones added (`marble_cliff_01`, `marble_rock_02`, `cracked_concrete`) to the 5 there were; the cracked mud and cracked paint added today are semi-regular, and the polished marble is a tile (regular) |
| Special | 12 | 12 | none | |

## The demo run (run D)

- **Data:** 173 training textures (all but the 10 special ones and the 17 held out), the seven originals drawn for 30%
  of each batch.
- **Recipe:** `start_U.sh`'s (`--w-zoom 10`, the parametric lattice, `--no-lattice` for the five false ones plus
  `black_walnut_veneer_03` and `oak_veneer_03`) with two changes that act per texture: the true height relief
  (`--height-scale real`, so pine's near-flat height is no longer stretched 117x) and no fine stage noise for the 71
  smooth textures in training and held out. `--no-fine` now works on a model without flow inputs: the switch is
  stored as each texture's 6-element flow params and `flow_params_for` returns it at render time.
- **Schedule:** 18,000 steps at batch 24 (8 x 3 accumulated), 256 px; 4,000 at batch 16 (4 x 4), 384 px, lr 2e-4;
  2,600 at batch 12 (3 x 4), 512 px, lr 1.5e-4. Each stage saves its own model (`proto_D1..3`). Stage 1 ran at 1.03
  s/step on a quiet H100: about 8.5 hours in all if it stays quiet, about 15 if the other jobs come back, to be done
  by 4 AM Pacific on 2026-12-23 (12:00 UTC). Stages 2 and 3 can be shortened before they start (`~/checkpoints/D_S2`,
  `D_S3`).
- **Checks before it is used:** `realism_check.py` after each stage, `pitch_check.py` on the held out after the last;
  sheets on the seven against `models/shared_7tex`; seams and determinism.
- **Fallback for the demo:** `models/universal_height` (run L) for regular and semi-regular textures,
  `models/shared_7tex` for the seven.

## Every texture

### Regular: 66

| Texture | Layout | Surface | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|---|
| double_brick_floor | basketweave | rough | 51 x 51 (both) | none | held out | pairs of bricks turning 90 degrees |
| patterned_brick_floor_02 | basketweave bricks | smooth | 51 x 51 (both) | none | train | new |
| patterned_brick_floor_03 | basketweave bricks | smooth | 51 x 51 (both) | none | train | new |
| patterned_paving | basketweave pavers | smooth | 51 x 51 (both) | 90° ×1.4 | train |  |
| japanese_wooden_wall | boards + battens | smooth | 256 x 93 (both) | 0° ×6.0 | train | dark boards, a few long battens; was leave out |
| pavement_06 | brick pavers | smooth | 57 x 114 (both) | 0° ×2.3 | held out |  |
| brick_wall_006 | brick, running bond | rough | 48 x 26 (both) bond | 178° ×2.2 | train | small bricks |
| brick_wall_04 | brick, running bond | rough | 198 (x) | 0° ×1.6 | train | dark knapped faces |
| brick_wall_11 | brick, running bond | rough | 68 x 21 (both) bond | 0° ×6.0 | train | small, low contrast |
| brick_wall_12 | brick, running bond | rough | 126 x 47 (both) bond | 0° ×1.7 | train |  |
| factory_brick | brick, running bond | rough | 189 x 64 (both) bond | 0° ×6.0 | train |  |
| seaworn_sandstone_brick | brick, running bond | smooth | 254 x 129 (both) bond | 0° ×2.9 | train | large bricks |
| whitewashed_brick | brick, running bond | smooth | 114 x 37 (both) bond | 180° ×3.5 | held out |  |
| floor_tiles_06 | checkerboard marble | smooth | 256 x 256 (both) | none | train | new |
| marble_mosaic_tiles | checkered mosaic | smooth | none | none | train | detector misses it |
| container_side | corrugation | smooth | none | 90° ×6.0 | train | vertical ribs |
| corrugated_iron | corrugation | smooth | none | none | train | faint |
| corrugated_iron_02 | corrugation | smooth | 183 (x) | 90° ×6.0 | train |  |
| corrugated_iron_03 | corrugation | smooth | 232 (y) | 90° ×6.0 | train | ribs and rivets |
| diagonal_parquet | diagonal parquet | smooth | none | 62° ×3.5 | train | diagonal layout: the axis-aligned lattice cannot express it |
| rough_pine_door | door | smooth | none | 90° ×5.5 | train | door frame and cross brace; was leave out |
| park_dirt | fine grain | rough | none | none | train |  |
| dirty_carpet | fine pile + stripes | rough | 264 x 254 (both) | 90° ×1.4 | train | detected lattice is false (on --no-lattice) |
| bi_stretch | fine weave | smooth | 23 (x) | none | train | new |
| denim_fabric_06 | fine weave | smooth | none | none | held out | 1-2 px threads |
| denmin_fabric_02 | fine weave | rough | none | 90° ×6.0 | held out | 1-2 px threads |
| hessian_380 | fine weave | smooth | none | 0° ×4.1 | train |  |
| rough_linen | fine weave | rough | none | none | train | new |
| tatami_mat_borderless | fine weave | rough | 20 (y) | 90° ×6.0 | train |  |
| faux_fur_geometric | geometric pile | smooth | 148 x 256 (both) | 1° ×1.4 | train | new |
| herringbone_brick | herringbone bricks | smooth | none | none | train | new |
| brick_floor | herringbone bricks, diagonal | rough | 93 x 114 (both) | 143° ×1.4 | train | new |
| herringbone_parquet | herringbone parquet | rough | 256 (x) | none | train | new |
| herringbone_concrete_tile_03 | herringbone pavers | smooth | 171 x 256 (both) | none | train | new |
| weathered_pvc_tank | horizontal bands | smooth | 206 (y) | 0° ×6.0 | train |  |
| cotton_jersey | knit | smooth | none | 0° ×6.0 | train | new |
| granite_tile_03 | large tiles + speckle | smooth | none | none | train | few joints across the photo (the long-line case); was leave out |
| marble_01 | marble tiles, veins | smooth | 243 (y) | 180° ×6.0 | train | new |
| old_linoleum_flooring_01 | octagon pattern | smooth | 85 x 85 (both) | none | train |  |
| dark_paneled_wood | panels | smooth | 147 x 170 (both) | 179° ×2.0 | train | new |
| metal_plate_02 | panels | smooth | 172 x 245 (both) | 89° ×1.7 | train |  |
| t_concrete_wall_002 | panels | smooth | 256 x 82 (both) | none | train | concrete panels with brick-like rows |
| metal_plate | panels with rivets | smooth | 79 x 93 (both) | 124° ×1.6 | train | new |
| rectangular_parquet | parquet | smooth | 127 (y) | 90° ×6.0 | train | rows of small blocks |
| brick_pavement_03 | pavers | smooth | 93 x 47 (both) bond | 178° ×1.8 | train | interlocking pavers, one colour each |
| patterned_concrete_pavers_03 | pavers with dots | smooth | 171 x 171 (both) | none | train |  |
| plank_flooring_04 | planks | smooth | 49 (x) | 90° ×6.0 | train | new |
| laminate_floor_02 | planks, random joints | smooth | 128 (y) | 0° ×6.0 | train |  |
| wooden_floor_01 | planks, random joints | smooth | 273 x 37 (both) | 180° ×6.0 | train |  |
| grey_cartago_01 | polished stone tiles | smooth | 102 (x) | none | train | new |
| ribbed_corduroy | ribs | smooth | none | 90° ×6.0 | train | new |
| grey_roof_tiles | roof tiles | rough | 64 x 103 (both) | 7° ×1.7 | held out | mossy |
| red_slate_roof_tiles_01 | roof tiles | smooth | 83 x 43 (both) bond | 0° ×6.0 | train | mossy |
| roof_09 | roof tiles | smooth | 283 x 169 (both) | 12° ×1.4 | train | large curved tiles |
| roof_3 | roof tiles | rough | 60 x 93 (both) | none | train |  |
| roof_slates_03 | slates | rough | 55 x 35 (both) bond | 180° ×6.0 | train | new |
| rusted_shutter | slats | smooth | 195 x 45 (both) | 180° ×2.7 | train | fine horizontal period |
| rounded_square_tiled_wall | small rounded tiles | smooth | 26 x 26 (both) bond | none | train | new |
| terrazzo_tiles | speckle | smooth | none | none | held out |  |
| brown_floor_tiles | square tiles | smooth | 146 x 146 (both) | none | train |  |
| floor_pavement | square tiles | smooth | 51 x 51 (both) | none | train | small grid |
| floor_tiles_08 | square tiles | smooth | 204 x 205 (both) | 179° ×1.4 | train |  |
| granite_tile_02 | square tiles | smooth | 205 x 205 (both) | 0° ×1.5 | train | new |
| interior_tiles | square tiles | smooth | 113 x 113 (both) | none | train | new |
| mixed_stone_tiles | square tiles | rough | none | none | train | faint joints, detector misses it |
| metal_grate_rusty | tread plate | smooth | 146 x 170 (both) | none | train | new |

### Semi-regular: 43

| Texture | Layout | Surface | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|---|
| stone_brick_wall_001 | ashlar | rough | none | none | train | rectangular stones of varied size; detector finds nothing |
| stone_wall_04 | ashlar | rough | 85 (y) | 0° ×2.3 | train | rows of grey stones |
| stone_wall_05 | ashlar | rough | none | 179° ×1.6 | train | new |
| rough_plaster_brick_02 | brick under plaster | rough | none | 1° ×3.0 | train | faint rows |
| brick_wall_005 | brick, running bond | rough | 64 (y) | 1° ×1.7 | train | many-coloured bricks |
| castle_brick_broken_06 | brick, running bond | rough | 51 x 28 (both) bond | 177° ×2.1 | held out | damaged bricks |
| white_sandstone_bricks | brick, running bond | rough | 86 (y) | 177° ×2.2 | train | faint |
| random_bricks_thick | bricks, random lengths | rough | none | 1° ×2.1 | train | rows with random joints |
| concrete_slab_wall | cast panels | smooth | 185 (y) | 0° ×6.0 | train | new |
| cobblestone_floor_001 | cobbles | rough | none | 5° ×1.3 | held out | irregular cobbles, no clear rows |
| cobblestone_floor_01 | cobbles | rough | 126 x 146 (both) | none | train | near-regular rows |
| cobblestone_floor_02 | cobbles | rough | 134 x 156 (both) | none | train | near-regular rows |
| cobblestone_floor_08 | cobbles | rough | 102 (y) | none | train | loose rows |
| mud_cracked_dry_03 | cracked mud | rough | none | none | train | new |
| mud_cracked_dry_riverbed_002 | cracked mud | rough | none | none | train | new |
| stone_tiles_02 | crazy paving | smooth | none | none | train | random polygons with light grout |
| pebble_bricks | faint brick rows | rough | none | none | train | low contrast; detector finds nothing |
| rock_tile_floor | flagstones | rough | none | none | train | new |
| stone_pathway | flagstones | rough | none | none | train | new |
| ganges_river_pebbles | packed pebbles | rough | none | none | train | dense random cells |
| blue_plaster_wall | paint crack network | rough | none | none | train | new |
| beige_wall_001 | plain paint, trowel marks | rough | none | none | train | new |
| oak_wood_planks | planks, random joints | smooth | none | 1° ×6.0 | train | faint joints, detector misses them |
| wood_floor_worn | planks, random joints | smooth | 244 x 79 (both) | 0° ×6.0 | train |  |
| brown_planks_04 | planks, rows | smooth | 169 (y) | 0° ×6.0 | train | clapboard, fixed row height |
| distressed_painted_planks | planks, rows | smooth | 73 (x) | 90° ×6.0 | train | vertical boards |
| pine | planks, rows | smooth | 288 (y) | 0° ×5.0 | train, original (30%) | original; board seams, grain, knots; polished |
| stained_pine | planks, rows | smooth | 136 (y) | 180° ×6.0 | train | horizontal boards |
| clay_roof_tiles_02 | roof tiles | rough | 44 x 76 (both) | 90° ×6.0 | train | columns of tiles, staggered |
| large_pebbles | rounded cobbles | rough | none | none | train | new |
| broken_wall | rubble stones | rough | none | 175° ×1.7 | train | random stone cells, no rows |
| old_stone_wall | rubble wall | rough | none | 1° ×1.5 | train | new |
| stone_tiles_03 | setts in grass | rough | 127 (y) | none | held out | square setts in a loose grid |
| cobblestone_floor_04 | setts, mossy | rough | 103 x 78 (both) bond | none | train | new |
| rock_wall_10 | stone wall | smooth | none | 177° ×1.8 | train | rough stones in loose rows |
| rock_wall_17 | stone wall | rough | none | 1° ×1.8 | train | stones in rough rows |
| patterned_plaster_wall | stone-shaped rows | rough | none | 180° ×4.1 | train | irregular block shapes in rows |
| rock_wall_12 | stones in mortar | rough | none | none | train | random cells |
| patterned_clay_plaster | trowel arcs | rough | none | 15° ×2.3 | train | repeated strokes, no lattice |
| concrete | vertical bands | rough | none | 90° ×6.0 | train | board-formed concrete, bands of varying width |
| decrepit_wallpaper | vertical strips | rough | 150 (y) | 90° ×5.5 | train | paper strips and streaks |
| coated_pine | wood grain, knots | rough | none | 0° ×6.0 | train | new |
| lacquered_cherry_wood | wood grain, lacquered | smooth | none | 0° ×6.0 | train | new |

### Irregular: 79

| Texture | Layout | Surface | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|---|
| eucalyptus_bark | bark | rough | none | 95° ×1.5 | train |  |
| tree_bark_03 | bark | rough | none | 93° ×2.3 | held out | directional, moss |
| concrete_floor_damaged_01 | blotches | rough | none | none | train |  |
| damaged_concrete_floor_02 | blotches | rough | none | 85° ×1.7 | train |  |
| garage_floor | blotches | rough | none | none | train |  |
| muddy_tracks | blotches | rough | none | none | train |  |
| painted_concrete_02 | blotches | smooth | none | 1° ×1.7 | train |  |
| plaster_grey_04 | blotches | smooth | none | none | train |  |
| plastered_wall_03 | blotches | rough | none | none | train |  |
| carved_layer_stack | contour bands | smooth | none | 128° ×1.7 | train, original (30%) | original |
| cracked_concrete | cracks | rough | none | none | train | new |
| cracked_red_ground | faint cracks, grit | rough | none | none | train | new |
| asphalt_track | featureless | rough | none | none | train | nearly uniform dark |
| flour | featureless | rough | none | 0° ×6.0 | train |  |
| leather_white | featureless | rough | none | none | train |  |
| moon_02 | featureless | smooth | none | none | train |  |
| moon_dusted_02 | featureless | rough | none | none | train |  |
| rubberized_track | featureless | rough | none | none | train |  |
| asphalt_01 | fine grain | rough | none | none | train |  |
| asphalt_03 | fine grain | rough | none | none | train | nearly flat |
| asphalt_04 | fine grain | rough | none | none | train |  |
| brown_leather | fine grain | rough | none | 90° ×6.0 | train |  |
| chipped_concrete | fine grain | rough | none | 5° ×1.4 | train | scale-like chips |
| coast_sand_03 | fine grain | rough | none | 153° ×1.4 | train |  |
| concrete_floor_03 | fine grain | rough | none | 90° ×6.0 | train |  |
| farm_soil | fine grain | rough | none | none | train |  |
| gravel_floor | fine grain | rough | none | none | train |  |
| gravel_floor_02 | fine grain | rough | none | none | train |  |
| gravel_stones | fine grain | rough | none | none | train |  |
| rocky_trail | fine grain | rough | none | none | train | gravel |
| seaside_rock | fine grain | rough | none | none | train |  |
| shell_floor_01 | fine grain | rough | none | none | train | shell fragments |
| soil | fine grain | rough | none | none | train, original (30%) | original |
| stadium_limestone_gravel_floor | fine grain | rough | none | none | train |  |
| trail | fine grain | rough | none | none | held out (original) | original, held out |
| withered_grass | fine grain | rough | none | 90° ×1.4 | train |  |
| bark_willow_02 | fissured bark | rough | none | 89° ×3.6 | train | new |
| rocks_ground_06 | large rocks | rough | none | none | train |  |
| marble_cliff_01 | marble rock, cracks | rough | none | 86° ×3.0 | train | new |
| marble_rock_02 | marble rock, cracks | rough | none | 3° ×2.1 | train | new |
| japanese_zelkova_bark | peeling bark | rough | none | none | train | new |
| desert_sand | ripples | smooth | 265 x 256 (both) | 93° ×6.0 | train, original (30%) | original; directional |
| rock_04 | rock | smooth | none | none | held out | granite-like speckle |
| rock_face | rock | rough | none | none | train |  |
| dark_rock | rock + cracks | rough | none | 178° ×1.5 | train, original (30%) | original; connected dark cracks and ledges |
| mossy_rock | rock + cracks | smooth | none | none | train | a few long cracks |
| rocky_terrain | rock slabs + moss | rough | none | 178° ×1.9 | train | has turned into bricks in past runs |
| coral_fort_wall_03 | rough + stones | rough | none | 79° ×1.3 | train |  |
| rusty_metal_02 | rust spots | smooth | none | 90° ×1.9 | train |  |
| rusty_metal_05 | rust streaks | smooth | none | none | held out |  |
| brown_mud_rocks_01 | scattered objects | rough | none | none | train | pebbles on mud |
| burned_ground_01 | scattered objects | rough | none | none | train | twigs and ash |
| dry_decay_leaves | scattered objects | rough | none | none | train | leaves |
| flower_scattered_gravel | scattered objects | rough | none | none | train |  |
| forest_leaves_03 | scattered objects | rough | none | none | held out | leaves |
| rocks_ground_03 | scattered objects | rough | none | none | train |  |
| clay_floor_001 | smooth + cracks | rough | none | none | train | thin cracks on a smooth surface |
| sandstone_cracks | smooth + cracks | rough | none | 16° ×1.8 | train | connected crack network: a good crack test |
| smooth_concrete_floor | smooth concrete, scratches | rough | none | none | train | new |
| dirt | soil | rough | none | none | train | new |
| excavated_soil_wall | soil with cracks | rough | none | 94° ×1.6 | train | new |
| asphalt_snow | speckle | rough | none | none | train |  |
| rock_wall_14 | stones in mortar | rough | none | none | train | random cells |
| osb | strands | rough | none | 178° ×1.5 | train, original (30%) | original; flakes in every direction |
| dark_rock_02 | stratified rock | rough | none | 177° ×1.5 | train | new |
| reed_roof_04 | straw | rough | none | 93° ×2.6 | train | directional |
| thatch_roof_angled | straw | rough | none | 85° ×6.0 | train | directional |
| bitumen | streaks | rough | 309 (y) | 0° ×6.0 | train | faint long horizontal bands; detected lattice is false (on --no-lattice) |
| marble | veins + cracks | rough | none | 104° ×1.4 | train, original (30%) | original |
| american_walnut_veneer | wood grain | rough | none | 0° ×6.0 | train | fine grain along x |
| bamboo_veneer | wood grain | rough | none | 0° ×6.0 | train |  |
| black_walnut_veneer_03 | wood grain | rough | 93 (y) | 0° ×6.0 | train | detected 93 px y-pitch is grain, not a repeat |
| grey_lati_veneer | wood grain | rough | none | 0° ×6.0 | train |  |
| grey_oak_veneer_01 | wood grain | rough | none | 0° ×6.0 | train |  |
| grey_oak_veneer_02 | wood grain | rough | none | 0° ×6.0 | train |  |
| oak_veneer_02 | wood grain | rough | none | 0° ×6.0 | train |  |
| oak_veneer_03 | wood grain | rough | 106 (y) | 0° ×6.0 | train |  |
| wood_table_001 | wood grain | smooth | none | 90° ×6.0 | train | one wide board |
| plywood | wood grain, plies | rough | none | 0° ×6.0 | train | new |

### Special (one or a few large features): 12

| Texture | Layout | Surface | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|---|
| wooden_gate | boards + rail | smooth | 49 x 263 (both) | 90° ×4.0 | held out | one rail across |
| asphalt_02 | fine grain + one long crack | rough | none | none | leave out | one crack runs through the whole photo |
| farm_furrows | furrows | rough | 146 (y) | 179° ×2.5 | leave out | new |
| fabric_leather_01 | leather with one seam | smooth | none | 0° ×6.0 | leave out | new |
| climbing_wall | objects on a plate | smooth | 103 x 208 (both) | none | leave out | climbing holds: a few large objects |
| running_track | one painted line | rough | 246 (y) | 180° ×2.8 | leave out |  |
| concrete_wall_008 | panel grid + long lines | smooth | 256 x 258 (both) | 90° ×6.0 | leave out | faint panel joints and long single lines |
| wooden_barrel | staves + hoops | rough | none | 90° ×2.1 | leave out | a few hoops across |
| reed_roof_03 | straw | rough | none | none | leave out | directional; was train |
| snow_04 | tyre tracks | smooth | 309 (x) | 90° ×5.0 | held out | two long tracks |
| snow_05 | tyre tracks | rough | none | none | leave out | tracks with tread chevrons |
| denim_fabric | weave + seam | rough | 258 (x) | none | leave out | fine weave with one seam down the middle |
