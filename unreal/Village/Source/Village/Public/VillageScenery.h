// What stands around the houses: the land as triangles, the country beyond the map, trees, bushes and grass, and the
// tools in the player's hands.  All of it is made from the plan's seed, on the worker thread.
#pragma once

#include "VillageBreak.h"

namespace village
{
	/** A square of the land, `step` x `step` quads from node (x, y) on.  Its vertices carry the ground's cover in place of a
	 *  material: material = cobble, light = trail, broken = grass, spare = bare rock (0 to 255 each; the rest is soil).
	 *  `wood` gets the trunks and branches of what grows there (in the materials of the houses), `leaves` and `grass`
	 *  the rest, whose vertices carry their colour (material, light, broken) and how far the wind moves them (spare).
	 *  Returns where their zero lies. */
	V3 makeGround(const Plan& plan, int x, int y, int step, Mesh& ground, Mesh& wood, Mesh& leaves, Mesh& grass);
	/** The hills beyond the map's rim, in rings that grow with the distance. */
	void makeCountry(const Plan& plan, Mesh& out);
	/** A tool as it is held: the grip at zero, its handle along Z, the working end forward (X).  Colours as leaves have
	 *  them; spare is how much like metal it is. */
	void makeTool(Tool tool, Mesh& out);
}
