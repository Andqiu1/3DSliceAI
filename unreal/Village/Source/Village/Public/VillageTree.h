// Trees and bushes, how they grow and how they are felled.  A tree is grown from its own random number, the same every
// time, so any part of it can be drawn alone: the stump, the trunk above a cut with its crown, one limb.  Nothing here
// needs Unreal.
#pragma once

#include "VillageBreak.h"

namespace village
{
	/** A cut that does not go through yet: how far up the trunk (0 the foot, 1 the tip), from which side, how deep in cm. */
	struct Notch { double at = 0, turn = 0, depth = 0; };

	/** What is left of a tree in one piece. */
	struct TreePart
	{
		int plant = -1;
		double from = 0, to = 1;                        // of the trunk
		double fromTurn = 0, toTurn = 0;                // the side each end was cut from
		uint64_t gone = 0;                              // limbs that are off, a bit each
		int limb = -1;                                  // only this limb, without the trunk
		std::vector<Notch> notches;
		std::vector<float> hurt;                        // how far through each limb is
		bool empty() const { return limb < 0 && to - from < 1e-6; }
	};

	/** The wood of a tree, to touch: a chain of thick lines for the trunk (or the stems of a bush) and one for every limb. */
	struct Timber
	{
		struct Bone { V3 a, b; double ra, rb; };
		struct Limb { double at = 0; std::vector<Bone> bones; };
		std::vector<Bone> trunk;                        // four of the same length
		std::vector<Limb> limbs;
		double length = 0;
		V3 middle(double at) const;
		double radius(double at) const;
		V3 way(double at) const;
	};

	/** Grows a plant with its foot at `zero`.  `part`: only this of it, with the wood seen where it was cut; none: all of it, as it stands among the others. */
	void growPlant(const Plan& plan, int plant, const V3& zero, const TreePart* part, Mesh* wood, Mesh* leaves, Timber* shape);

	/** The bones of a part, thick lines to touch, and its volume in cm3. */
	std::vector<Timber::Bone> bonesOf(const Timber& shape, const TreePart& part, bool limbs, double* volume = nullptr);

	/** A blow at `at` (from the foot, as the tree grew), going `way`.  `part` keeps what holds; what comes off goes into `off`.
	 *  Returns whether anything of the wood gave way that has to be drawn anew. */
	bool chop(const Plan& plan, TreePart& part, const V3& at, const V3& way, Tool tool, double power, uint64_t salt, std::vector<TreePart>& off, std::vector<Crumb>& crumbs);
}
