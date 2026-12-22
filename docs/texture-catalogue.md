# Texture catalogue and the demo training plan

Written 2026-12-22. Every texture we have (144 from Poly Haven in `assets/polyhaven/`, CC0, plus the 8 originals in
`assets/`), each put in one of the kinds of [universal-architecture.md](universal-architecture.md), checked by eye
on thumbnails. The lattice and direction columns are what `pitch.lattice_params` and `flow.measure_flow` measure.

- **Regular:** a lattice that repeats exactly (bricks, tiles, weave, corrugation).
- **Semi-regular:** rows or cells whose sizes vary (planks, cobbles, stone walls, crazy paving).
- **Irregular:** no layout; shapes from noise (soil, rock, grain, sand, bark).
- **Special:** one or a few large features across the photo (a seam, a door frame, tyre tracks). A generator that
  sees 96 px cannot learn these from one photo, and they teach it to scatter pieces of them everywhere.

## Counts

| Kind | All | Train | Held out | Left out |
|---|---|---|---|---|
| Regular | 40 | 33 | 7 | 0 |
| Semi-regular | 28 | 26 | 2 | 0 |
| Irregular | 72 | 66 | 6 | 0 |
| Special | 12 | 0 | 2 | 10 |
| **All** | **152** | **125** | **17** | **10** |

The 17 held out are run U's 16 (so the pitch check compares directly with run L's 58 of 64) plus `trail`.

## How many of each

| Kind | Have | In the demo run | Want later | What is missing |
|---|---|---|---|---|
| Regular | 40 | 33 train, 7 held out | about 55 | hexagons, herringbone, chevron, diamond, Flemish bond, twill and knit fabric, grates: none of each. Only 2 weaves in training. These need the two-vector frame (design step 4) first: today's lattice is axis-aligned, so more of them now would only teach the model to fail. |
| Semi-regular | 28 | 26 train, 2 held out | about 40, 5 held out | flagstones and crazy paving (1), cracked mud (0), more cobbles and ashlar. They need rows with random joints and per-texture cells (design step 5) to gain much. |
| Irregular | 72 | 66 train, 6 held out | about 75, with a different mix | connected cracks and veins: only 5 (dark_rock, marble, sandstone_cracks, clay_floor_001, mossy_rock), against 9 wood veneers, 7 nearly featureless surfaces and about 12 fine gravels. About 6 more crack and vein textures (cracked mud, slate, cracked paint, cracked concrete, two marbles) would target the failure seen most. |
| Special | 12 | left out (2 stay held out) | none | |

**Share of training samples** (`--focus` gives the seven originals 30%; the rest are drawn evenly): the seven 30%,
other irregular 36%, regular 20%, semi-regular 15%. Run U trained on this mix: at 1,500 steps it found 59 of 64
held-out pitches with none wrong, so the regular side holds up with a fifth of the samples.

**The detectors miss many layouts.** The lattice finder sees nothing on 23 of the 68 regular and semi-regular
textures (diagonal parquet, the stone walls, faint weaves and tiles), and finds a false one on 5 irregular ones
(`desert_sand`, `bitumen` and `dirty_carpet` are already on `--no-lattice`; `black_walnut_veneer_03` and `oak_veneer_03`, whose grain reads as a pitch, are not). For those the
model gets no layout input and has to draw the layout from noise, which a 96 px view cannot do over long distances.

## The demo run

- **Data:** the 125 training textures above; the 10 special ones left out; the 17 held out unchanged.
- **Recipe:** `start_U.sh` (originals at 30%, `--w-zoom 10`, the parametric lattice, `--no-lattice` for the five
  false ones, plus the two veneers) plus two changes that act per texture: the true height relief (`--height-scale real`, so pine's
  near-flat height is no longer stretched 117x) and no fine stage noise for pine. Not the direction stretch or the
  end of rescaling: they helped the seven but act on every texture and were never checked on repeating ones.
- **Schedule:** 14,000 steps at batch 24 (8 x 3 accumulated), 256 px; 3,000 at batch 16 (4 x 4), 384 px, lr 2e-4;
  2,000 at batch 12 (3 x 4), 512 px, lr 1.5e-4. About 8 hours on a quiet H100, about 17 if the other jobs are busy.
  Each stage saves its own model.
- **Checks before it is used:** `pitch_check.py` on the 16 held out (run L: 58 of 64, none wrong) and on the 42
  structured; `realism_check.py` and sheets on the seven against `models/shared_7tex`; seams and determinism.
- **Fallback for the demo:** `models/universal_height` (run L) for regular and semi-regular textures,
  `models/shared_7tex` for the seven, chosen by whether the lattice finder finds a lattice.

## Every texture

### Regular: 40

| Texture | Layout | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|
| double_brick_floor | basketweave | 51 x 51 (both) | none | held out | pairs of bricks turning 90 degrees |
| patterned_paving | basketweave pavers | 51 x 51 (both) | 90° ×1.4 | train |  |
| pavement_06 | brick pavers | 57 x 114 (both) | 0° ×2.3 | held out |  |
| brick_wall_005 | brick, running bond | 64 (y) | 1° ×1.7 | train | many-coloured bricks |
| brick_wall_006 | brick, running bond | 48 x 26 (both) bond | 178° ×2.2 | train | small bricks |
| brick_wall_04 | brick, running bond | 198 (x) | 0° ×1.6 | train | dark knapped faces |
| brick_wall_11 | brick, running bond | 68 x 21 (both) bond | 0° ×6.0 | train | small, low contrast |
| brick_wall_12 | brick, running bond | 126 x 47 (both) bond | 0° ×1.7 | train |  |
| castle_brick_broken_06 | brick, running bond | 51 x 28 (both) bond | 177° ×2.1 | held out | damaged bricks |
| factory_brick | brick, running bond | 189 x 64 (both) bond | 0° ×6.0 | train |  |
| seaworn_sandstone_brick | brick, running bond | 254 x 129 (both) bond | 0° ×2.9 | train | large bricks |
| white_sandstone_bricks | brick, running bond | 86 (y) | 177° ×2.2 | train | faint |
| whitewashed_brick | brick, running bond | 114 x 37 (both) bond | 180° ×3.5 | held out |  |
| marble_mosaic_tiles | checkered mosaic | none | none | train | detector misses it |
| container_side | corrugation | none | 90° ×6.0 | train | vertical ribs |
| corrugated_iron | corrugation | none | none | train | faint |
| corrugated_iron_02 | corrugation | 183 (x) | 90° ×6.0 | train |  |
| corrugated_iron_03 | corrugation | 232 (y) | 90° ×6.0 | train | ribs and rivets |
| diagonal_parquet | diagonal parquet | none | 62° ×3.5 | train | diagonal layout: the axis-aligned lattice cannot express it |
| denim_fabric_06 | fine weave | none | none | held out | 1-2 px threads |
| denmin_fabric_02 | fine weave | none | 90° ×6.0 | held out | 1-2 px threads |
| hessian_380 | fine weave | none | 0° ×4.1 | train |  |
| tatami_mat_borderless | fine weave | 20 (y) | 90° ×6.0 | train |  |
| weathered_pvc_tank | horizontal bands | 206 (y) | 0° ×6.0 | train |  |
| old_linoleum_flooring_01 | octagon pattern | 85 x 85 (both) | none | train |  |
| metal_plate_02 | panels | 172 x 245 (both) | 89° ×1.7 | train |  |
| t_concrete_wall_002 | panels | 256 x 82 (both) | none | train | concrete panels with brick-like rows |
| rectangular_parquet | parquet | 127 (y) | 90° ×6.0 | train | rows of small blocks |
| brick_pavement_03 | pavers | 93 x 47 (both) bond | 178° ×1.8 | train | interlocking pavers, one colour each |
| patterned_concrete_pavers_03 | pavers with dots | 171 x 171 (both) | none | train |  |
| clay_roof_tiles_02 | roof tiles | 44 x 76 (both) | 90° ×6.0 | train | columns of tiles, staggered |
| grey_roof_tiles | roof tiles | 64 x 103 (both) | 7° ×1.7 | held out | mossy |
| red_slate_roof_tiles_01 | roof tiles | 83 x 43 (both) bond | 0° ×6.0 | train | mossy |
| roof_09 | roof tiles | 283 x 169 (both) | 12° ×1.4 | train | large curved tiles |
| roof_3 | roof tiles | 60 x 93 (both) | none | train |  |
| rusted_shutter | slats | 195 x 45 (both) | 180° ×2.7 | train | fine horizontal period |
| brown_floor_tiles | square tiles | 146 x 146 (both) | none | train |  |
| floor_pavement | square tiles | 51 x 51 (both) | none | train | small grid |
| floor_tiles_08 | square tiles | 204 x 205 (both) | 179° ×1.4 | train |  |
| mixed_stone_tiles | square tiles | none | none | train | faint joints, detector misses it |

### Semi-regular: 28

| Texture | Layout | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|
| stone_brick_wall_001 | ashlar | none | none | train | rectangular stones of varied size; detector finds nothing |
| stone_wall_04 | ashlar | 85 (y) | 0° ×2.3 | train | rows of grey stones |
| rough_plaster_brick_02 | brick under plaster | none | 1° ×3.0 | train | faint rows |
| random_bricks_thick | bricks, random lengths | none | 1° ×2.1 | train | rows with random joints |
| cobblestone_floor_001 | cobbles | none | 5° ×1.3 | held out | irregular cobbles, no clear rows |
| cobblestone_floor_01 | cobbles | 126 x 146 (both) | none | train | near-regular rows |
| cobblestone_floor_02 | cobbles | 134 x 156 (both) | none | train | near-regular rows |
| cobblestone_floor_08 | cobbles | 102 (y) | none | train | loose rows |
| stone_tiles_02 | crazy paving | none | none | train | random polygons with light grout |
| pebble_bricks | faint brick rows | none | none | train | low contrast; detector finds nothing |
| ganges_river_pebbles | packed pebbles | none | none | train | dense random cells |
| laminate_floor_02 | planks, random joints | 128 (y) | 0° ×6.0 | train |  |
| oak_wood_planks | planks, random joints | none | 1° ×6.0 | train | faint joints, detector misses them |
| wood_floor_worn | planks, random joints | 244 x 79 (both) | 0° ×6.0 | train |  |
| wooden_floor_01 | planks, random joints | 273 x 37 (both) | 180° ×6.0 | train |  |
| brown_planks_04 | planks, rows | 169 (y) | 0° ×6.0 | train | clapboard, fixed row height |
| distressed_painted_planks | planks, rows | 73 (x) | 90° ×6.0 | train | vertical boards |
| pine | planks, rows | 288 (y) | 0° ×5.0 | train, original (30%) | original; board seams, grain, knots; polished |
| stained_pine | planks, rows | 136 (y) | 180° ×6.0 | train | horizontal boards |
| broken_wall | rubble stones | none | 175° ×1.7 | train | random stone cells, no rows |
| stone_tiles_03 | setts in grass | 127 (y) | none | held out | square setts in a loose grid |
| rock_wall_10 | stone wall | none | 177° ×1.8 | train | rough stones in loose rows |
| rock_wall_17 | stone wall | none | 1° ×1.8 | train | stones in rough rows |
| patterned_plaster_wall | stone-shaped rows | none | 180° ×4.1 | train | irregular block shapes in rows |
| rock_wall_12 | stones in mortar | none | none | train | random cells |
| rock_wall_14 | stones in mortar | none | none | train | random cells |
| concrete | vertical bands | none | 90° ×6.0 | train | board-formed concrete, bands of varying width |
| decrepit_wallpaper | vertical strips | 150 (y) | 90° ×5.5 | train | paper strips and streaks |

### Irregular: 72

| Texture | Layout | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|
| eucalyptus_bark | bark | none | 95° ×1.5 | train |  |
| tree_bark_03 | bark | none | 93° ×2.3 | held out | directional, moss |
| concrete_floor_damaged_01 | blotches | none | none | train |  |
| damaged_concrete_floor_02 | blotches | none | 85° ×1.7 | train |  |
| garage_floor | blotches | none | none | train |  |
| muddy_tracks | blotches | none | none | train |  |
| painted_concrete_02 | blotches | none | 1° ×1.7 | train |  |
| plaster_grey_04 | blotches | none | none | train |  |
| plastered_wall_03 | blotches | none | none | train |  |
| carved_layer_stack | contour bands | none | 128° ×1.7 | train, original (30%) | original |
| asphalt_track | featureless | none | none | train | nearly uniform dark |
| flour | featureless | none | 0° ×6.0 | train |  |
| leather_white | featureless | none | none | train |  |
| moon_02 | featureless | none | none | train |  |
| moon_dusted_02 | featureless | none | none | train |  |
| rubberized_track | featureless | none | none | train |  |
| asphalt_01 | fine grain | none | none | train |  |
| asphalt_03 | fine grain | none | none | train | nearly flat |
| asphalt_04 | fine grain | none | none | train |  |
| brown_leather | fine grain | none | 90° ×6.0 | train |  |
| chipped_concrete | fine grain | none | 5° ×1.4 | train | scale-like chips |
| coast_sand_03 | fine grain | none | 153° ×1.4 | train |  |
| concrete_floor_03 | fine grain | none | 90° ×6.0 | train |  |
| farm_soil | fine grain | none | none | train |  |
| gravel_floor | fine grain | none | none | train |  |
| gravel_floor_02 | fine grain | none | none | train |  |
| gravel_stones | fine grain | none | none | train |  |
| park_dirt | fine grain | none | none | train |  |
| rocky_trail | fine grain | none | none | train | gravel |
| seaside_rock | fine grain | none | none | train |  |
| shell_floor_01 | fine grain | none | none | train | shell fragments |
| soil | fine grain | none | none | train, original (30%) | original |
| stadium_limestone_gravel_floor | fine grain | none | none | train |  |
| trail | fine grain | none | none | held out (original) | original, held out |
| withered_grass | fine grain | none | 90° ×1.4 | train |  |
| dirty_carpet | fine pile + stripes | 264 x 254 (both) | 90° ×1.4 | train | detected lattice is false (on --no-lattice) |
| rocks_ground_06 | large rocks | none | none | train |  |
| desert_sand | ripples | 265 x 256 (both) | 93° ×6.0 | train, original (30%) | original; directional |
| rock_04 | rock | none | none | held out | granite-like speckle |
| rock_face | rock | none | none | train |  |
| dark_rock | rock + cracks | none | 178° ×1.5 | train, original (30%) | original; connected dark cracks and ledges |
| mossy_rock | rock + cracks | none | none | train | a few long cracks |
| rocky_terrain | rock slabs + moss | none | 178° ×1.9 | train | has turned into bricks in past runs |
| coral_fort_wall_03 | rough + stones | none | 79° ×1.3 | train |  |
| rusty_metal_02 | rust spots | none | 90° ×1.9 | train |  |
| rusty_metal_05 | rust streaks | none | none | held out |  |
| brown_mud_rocks_01 | scattered objects | none | none | train | pebbles on mud |
| burned_ground_01 | scattered objects | none | none | train | twigs and ash |
| dry_decay_leaves | scattered objects | none | none | train | leaves |
| flower_scattered_gravel | scattered objects | none | none | train |  |
| forest_leaves_03 | scattered objects | none | none | held out | leaves |
| rocks_ground_03 | scattered objects | none | none | train |  |
| clay_floor_001 | smooth + cracks | none | none | train | thin cracks on a smooth surface |
| sandstone_cracks | smooth + cracks | none | 16° ×1.8 | train | connected crack network: a good crack test |
| asphalt_snow | speckle | none | none | train |  |
| terrazzo_tiles | speckle | none | none | held out |  |
| osb | strands | none | 178° ×1.5 | train, original (30%) | original; flakes in every direction |
| reed_roof_03 | straw | none | none | train | directional |
| reed_roof_04 | straw | none | 93° ×2.6 | train | directional |
| thatch_roof_angled | straw | none | 85° ×6.0 | train | directional |
| bitumen | streaks | 309 (y) | 0° ×6.0 | train | faint long horizontal bands; detected lattice is false (on --no-lattice) |
| patterned_clay_plaster | trowel arcs | none | 15° ×2.3 | train | repeated strokes, no lattice |
| marble | veins + cracks | none | 104° ×1.4 | train, original (30%) | original |
| american_walnut_veneer | wood grain | none | 0° ×6.0 | train | fine grain along x |
| bamboo_veneer | wood grain | none | 0° ×6.0 | train |  |
| black_walnut_veneer_03 | wood grain | 93 (y) | 0° ×6.0 | train | detected 93 px y-pitch is grain, not a repeat |
| grey_lati_veneer | wood grain | none | 0° ×6.0 | train |  |
| grey_oak_veneer_01 | wood grain | none | 0° ×6.0 | train |  |
| grey_oak_veneer_02 | wood grain | none | 0° ×6.0 | train |  |
| oak_veneer_02 | wood grain | none | 0° ×6.0 | train |  |
| oak_veneer_03 | wood grain | 106 (y) | 0° ×6.0 | train |  |
| wood_table_001 | wood grain | none | 90° ×6.0 | train | one wide board |

### Special (one or a few large features): 12

| Texture | Layout | Detected lattice (px) | Direction | Role in the demo run | Note |
|---|---|---|---|---|---|
| japanese_wooden_wall | boards + battens | 256 x 93 (both) | 0° ×6.0 | leave out | dark boards, a few long battens |
| wooden_gate | boards + rail | 49 x 263 (both) | 90° ×4.0 | held out | one rail across |
| rough_pine_door | door | none | 90° ×5.5 | leave out | door frame and cross brace |
| asphalt_02 | fine grain + one long crack | none | none | leave out | one crack runs through the whole photo |
| granite_tile_03 | large tiles + speckle | none | none | leave out | few joints across the photo (the long-line case) |
| climbing_wall | objects on a plate | 103 x 208 (both) | none | leave out | climbing holds: a few large objects |
| running_track | one painted line | 246 (y) | 180° ×2.8 | leave out |  |
| concrete_wall_008 | panel grid + long lines | 256 x 258 (both) | 90° ×6.0 | leave out | faint panel joints and long single lines |
| wooden_barrel | staves + hoops | none | 90° ×2.1 | leave out | a few hoops across |
| snow_04 | tyre tracks | 309 (x) | 90° ×5.0 | held out | two long tracks |
| snow_05 | tyre tracks | none | none | leave out | tracks with tread chevrons |
| denim_fabric | weave + seam | 258 (x) | none | leave out | fine weave with one seam down the middle |
