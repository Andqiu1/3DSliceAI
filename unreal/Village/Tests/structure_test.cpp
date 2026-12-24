// Checks what other projects build with this code (SliceKit's ABreakableStructure), without the engine: single walls, houses on
// their own and things put together from parts, turned any way and far from the origin.
//   cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public structure_test.cpp ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp
//   structure_test
#include "VillageBreak.h"

#include <chrono>
#include <cstdio>

using namespace village;

static int failures = 0;
static void check(bool ok, const char* what, double a = 0, double b = 0)
{
	if (!ok) { ++failures; if (failures < 40) printf("  %s (%g, %g)\n", what, a, b); }
}
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int cellsOf(const Slab& s) { return s.solids; }
static int settleAll(Structure& s, const Plan& plan)
{
	std::vector<int> all;
	for (int k = 0; k < (int)plan.panels.size(); ++k) all.push_back(k);
	int gone = 0;
	for (int round = 0; round < 12; ++round) { Outcome o; s.settle(all, o); if (o.pieces.empty() && !o.gone) break; gone += o.gone; }
	return gone;
}
/** Turned about the upright axis and set down somewhere, as an actor is. */
static std::vector<Panel> moved(std::vector<Panel> parts, double angle, V3 to)
{
	const double c = std::cos(angle), s = std::sin(angle);
	const auto turn = [&](V3& v) { v = { v.x * c - v.y * s, v.x * s + v.y * c, v.z }; };
	for (Panel& p : parts) { turn(p.origin); p.origin = p.origin + to; turn(p.U); turn(p.V); turn(p.N); turn(p.shut); turn(p.swing); }
	return parts;
}
static Panel wall(double width, double height, double thick, Material of)
{
	Panel p; p.kind = Kind::Wall; p.origin = { -0.5 * width, 0, 0 }; p.U = { 1, 0, 0 }; p.V = { 0, 0, 1 }; p.N = { 0, -1, 0 };
	p.width = width; p.height = height; p.thick = thick; p.front = p.back = p.core = of; p.grounded = true;
	return p;
}

int main()
{
	const V3 far{ 1234567.0, -765432.0, 5000.0 };
	// Every material as a wall of its own: it stands, it breaks, and what is cut off falls.
	for (int m = 0; m < NumMaterials; ++m)
	{
		if (m == Trail || m == Soil || m == DryGrass) continue;
		const Family f = stuffOf((Material)m).family;
		const double thick = f == Family::Wood || f == Family::Rotten ? 8 : 36;
		Plan plan; plan.makeOf(5 + m, moved({ wall(400, 280, thick, (Material)m) }, 0.7, far), false, far.z);
		Structure s; s.make(plan);
		check(plan.panels.size() == 1 && plan.panels[0].building == -1, "a wall is one panel on its own", m);
		check(settleAll(s, plan) == 0, "a new wall falls by itself", m);
		const int before = cellsOf(s.slabs[0]);
		int pieces = 0;
		for (int k = 0; k < 12; ++k)
		{
			Outcome o;
			s.strike(0, 60 + 25 * k, 120, k % 3 == 2, k % 2 ? Tool::Pickaxe : Tool::Hammer, 0.3, 1.5, 70 + k, nullptr, o);
			pieces += (int)o.pieces.size();
			Outcome fall; s.settle({ 0 }, fall); pieces += (int)fall.pieces.size();
		}
		// Cast concrete gives half its thickness at a time: twelve blows in twelve places leave craters in it and no hole.
		int halved = 0;
		for (const uint8_t c : s.slabs[0].cell) halved += (c & Slab::Solid) && (c & (Slab::HalfFront | Slab::HalfBack));
		check((cellsOf(s.slabs[0]) < before || (s.slabs[0].cast() && halved > 0)) && pieces > 0, "twelve blows leave a wall whole", m, pieces);
		Mesh mesh; s.slabs[0].mesh(plan.panels[0].origin, false, mesh);
		for (const Vertex& v : mesh.vertices) if (!std::isfinite(v.x + v.y + v.z) || std::fabs(v.x) > 600 || std::fabs(v.y) > 600 || std::fabs(v.z) > 400) { check(false, "a vertex far from its wall", m, v.x); break; }
	}
	// Houses.
	const char* names[] = { "cottage", "house", "long house", "barn", "hall", "shed" };
	for (int t = 0; t < 6; ++t)
	{
		double most = 0, worst = 0;
		int parts = 0;
		for (int v = 1; v <= 12; ++v)
		{
			const double decay = (v % 4) * 0.25, began = now();
			Plan one; one.makeHouse(v, (BuildingType)t, decay);
			const std::vector<Panel> its = one.partsOf(0);
			double low = 1e9, front = -1e9;
			for (const Panel& p : its) { low = std::min(low, p.origin.z); front = std::max(front, -p.origin.y); }
			check(its.size() > 8, "a house of few parts", t, (double)its.size());
			check(low > -90 && low <= -20, "foundations end in the ground", t, low);
			check(front < 260, "something stands far before the front", t, front);
			Plan plan; plan.makeOf(v, moved(its, 2.1 + v, far), true, far.z);
			Structure s; s.make(plan);
			int all = 0; for (const Slab& q : s.slabs) all += cellsOf(q);
			const int gone = settleAll(s, plan);
			most = std::max(most, now() - began);
			if (decay == 0) worst = std::max(worst, (double)gone / all);
			parts = (int)its.size();
			check(plan.contacts.size() > 4, "nothing in the house touches", t, (double)plan.contacts.size());
			check(plan.groundAt({ far.x, far.y }) == far.z, "the ground is not where it was said to be", t);
			// A blow near the corner of the front wall, where there is no window.
			int struck = 0;
			for (size_t k = 0; k < plan.panels.size() && !struck; ++k)
				if (plan.panels[k].kind == Kind::Wall && !plan.panels[k].fixed)
				{
					Outcome o; s.strike((int)k, 36, 60, false, Tool::Hammer, 0, 2, 9, nullptr, o);
					struck = 1;
					check(o.gone > 0 || o.cracked, "a house's wall holds a heavy blow without a crack", t, v);
				}
		}
		printf("%s: %d parts, %.0f ms at most, at decay 0 %.2f%% of it falls at first\n", names[t], parts, most, 100 * worst);
		check(worst < 0.02, "a well kept house falls down by itself", t, worst);
	}
	// A roof on four posts: it stays up on them, and comes down when they go.
	for (const bool rooms : { false, true })
	{
		std::vector<Panel> parts;
		Panel top; top.kind = Kind::Floor; top.origin = { -160, -120, 232 }; top.U = { 1, 0, 0 }; top.V = { 0, 1, 0 }; top.N = { 0, 0, 1 };
		top.width = 320; top.height = 240; top.thick = 8; top.front = top.back = top.core = Pine;
		parts.push_back(top);
		for (const V2 at : { V2{ -152, -112 }, V2{ 128, -112 }, V2{ -152, 88 }, V2{ 128, 88 } })
		{
			Panel p = wall(24, 224, 24, GreyStone); p.kind = Kind::Beam; p.origin = { at.x, at.y, 0 };
			parts.push_back(p);
		}
		Plan plan; plan.makeOf(3, moved(parts, 0.4, far), rooms, far.z);
		Structure s; s.make(plan);
		check(settleAll(s, plan) == 0, "the roof does not stay on its posts", rooms, (double)plan.contacts.size());
		int blows = 0;
		for (int p = 1; p <= 4; ++p)
			for (int k = 0; k < 14 && s.slabs[p].solids > 0.7 * 6 * 56; ++k, ++blows)
			{
				Outcome o; s.strike(p, 12, 100, false, Tool::Hammer, 0, 2.5, 40 + blows, nullptr, o);
				settleAll(s, plan);
			}
		check(s.slabs[0].solids == 0, "the roof hangs in the air without its posts", rooms, s.slabs[0].solids);
		printf("shelter: its posts broken with %d blows, %d cells of the roof left\n", blows, s.slabs[0].solids);
	}
	printf("%s: %d problems\n", failures ? "FAILED" : "ok", failures);
	return failures != 0;
}
