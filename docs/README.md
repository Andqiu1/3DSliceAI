# Documents

Start with [architecture.md](architecture.md): the parts of the project, how they fit together, and what must not break.

**The village game**
- [The game's README](../unreal/Village/README.md): what it needs, how it works, how fast it is, its tests
- [golems.md](golems.md): the salvage bank, the golems, and how their networks learned
- [wrecking-day.md](wrecking-day.md): the mode with levels and jobs, its numbers, and ideas for more
- [make-the-mac-game.md](make-the-mac-game.md): making the game on a Mac

**Other Unreal work**
- [unreal-engine.md](unreal-engine.md): the ways into Unreal, and the block that can be broken
- [SliceKit's guide](../unreal/SliceKit/README.md): the plugin for other people's games
- [unreal/README.md](../unreal/README.md): the plugins and their scripts

**Textures and breaking**
- [cutting-and-breaking.md](cutting-and-breaking.md): cutting and breaking blocks in Python, the networks for it, and how close they come to the simulations and to real stone
- [height-and-normals.md](height-and-normals.md): height and normal maps from the universal model, with results
- [marble-splits-and-cube-corners.md](marble-splits-and-cube-corners.md): how cuts and corners continue a pattern
- [bricks-stones-fabric.md](bricks-stones-fabric.md): results on regular patterns, the exemplar patches and their clean-up network, and the detector that sends a photo to one extender or the other
- [texture-catalogue.md](texture-catalogue.md): every texture we have with its kind and surface, and the plan of the demo's training run
- [next-steps.md](next-steps.md): ideas for the open problems of the texture model. Some are done by now (patches, the pitch estimate, a lattice per texture, height)
- [texture-next-steps.md](texture-next-steps.md): the plan for the texture side as of 2026-12-21

**Tools**
- [scripts/README.md](../scripts/README.md): every script, by purpose

**Models and assets**, each described beside its files: [models/village](../models/village/README.md), [models/universal_height](../models/universal_height/README.md), [models/shared_7tex](../models/shared_7tex/README.md), [models/refine](../models/refine/README.md), [assets/village](../assets/village/README.md) (the credit for the hands), [assets/statue](../assets/statue/README.md)

**Reading**, done before building and kept in [research/](research/)
- [texture-synthesis.md](research/texture-synthesis.md): earlier work on endless textures, with [notes](research/texture-synthesis-notes/) on each source
- [natural-fracture.md](research/natural-fracture.md): what is known about how stone and wood break, with [notes](research/natural-fracture-notes/)

**Finished work**, kept as a record in [history/](history/)
- [day1_status.md](history/day1_status.md): the first day
- [universal-lattice-layout-changes.md](history/universal-lattice-layout-changes.md): what that branch added
- [fix-flicker-and-floating-parts.md](history/fix-flicker-and-floating-parts.md): the task sheet for the flickering walls and floating pieces
