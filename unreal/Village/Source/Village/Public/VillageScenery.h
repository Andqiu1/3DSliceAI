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
	/** Only what grows on such a square, without the plants that have been `felled` (one flag each). */
	void growPlants(const Plan& plan, int x, int y, int step, const V3& zero, const std::vector<uint8_t>* felled, Mesh& wood, Mesh& leaves);
	/** The hills beyond the map's rim, in rings that grow with the distance. */
	void makeCountry(const Plan& plan, Mesh& out);
	/** A tool as it is held: the grip at zero, its handle along Z, the working end forward (X).  Colours as leaves have
	 *  them; spare is how much like metal it is. */
	void makeTool(Tool tool, Mesh& out);

	/** A hand from a 3D scan, bent into some poses by scripts/art/make_village_hands.py.  The scan: "Hand" by Artec 3D
	 *  (https://www.artec3d.com/3d-models/hand), CC BY 4.0. */
	struct HandScan
	{
		enum Pose { Open, Loose, Hold, Shut, Poses };
		std::vector<uint8_t> colors;                    // three per point, 255 is 0.6
		std::vector<uint16_t> faces;
		std::vector<int16_t> at[Poses];                 // thousandths of a cm
		std::vector<int8_t> normal[Poses];
		bool read(const uint8_t* bytes, size_t count);
	};
	/** A hand and some of its sleeve: the wrist at zero, the fingers forward (X), the back of the hand up.
	 *  `share`: how much of each pose, 1 together. */
	void makeHand(const HandScan& scan, bool left, const double (&share)[HandScan::Poses], Mesh& out);
}
