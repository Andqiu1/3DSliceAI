// Checks the village plan on many seeds without the engine, and writes a map of one.
//   cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public plan_test.cpp ..\Source\Village\Private\VillagePlan.cpp
//   plan_test 200            every seed from 1 to 200: does the plan make sense, and how long does it take
//   plan_test map 7 out.txt  the plan of seed 7 as text, which Tests/plan_map.py draws
#include "VillagePlan.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

using namespace village;

static int failures = 0;
static void check(bool ok, uint64_t seed, const char* what, double value = 0)
{
	if (!ok) { ++failures; if (failures < 40) printf("seed %llu: %s (%g)\n", (unsigned long long)seed, what, value); }
}

static uint64_t fingerprint(const Plan& p)
{
	uint64_t h = 1;
	const auto feed = [&](double v) { uint64_t b; memcpy(&b, &v, 8); h = mix(h ^ b); };
	for (float z : p.height) feed(z);
	for (const Panel& q : p.panels) { feed(q.origin.x); feed(q.origin.y); feed(q.origin.z); feed(q.width); feed(q.height); feed(q.thick); feed(q.front); }
	for (const Contact& c : p.contacts) { feed(c.held); feed(c.by); }
	return h;
}

int main(int argc, char** argv)
{
	if (argc > 3 && !strcmp(argv[1], "map"))
	{
		Plan p; p.make(strtoull(argv[2], nullptr, 10));
		FILE* f = fopen(argv[3], "w");
		fprintf(f, "name %s\nsquare %g %g %g\nstart %g %g %g\n", p.name.c_str(), p.square.x, p.square.y, p.squareRadius, p.start.x, p.start.y, p.startYaw);
		for (const Building& b : p.buildings) fprintf(f, "building %d %g %g %g %g %g %g %g %d %g\n", (int)b.type, b.middle.x, b.middle.y, b.right.x, b.right.y, b.width, b.depth, b.decay, b.storeys, b.floor);
		for (const Lane& l : p.lanes) { fprintf(f, "lane %d", l.mainLane); for (const LanePoint& q : l.points) fprintf(f, " %g %g %g %d", q.p.x, q.p.y, q.half, q.stairs); fprintf(f, "\n"); }
		for (const Plant& q : p.plants) fprintf(f, "plant %d %g %g %g\n", (int)q.type, q.at.x, q.at.y, q.height);
		for (const Panel& q : p.panels)
		{
			fprintf(f, "panel %d %d %g %g %g %g %g %g %g %g %g %g %g %g %g %g %g %d %d %d %d", (int)q.kind, q.building, q.origin.x, q.origin.y, q.origin.z, q.U.x, q.U.y, q.U.z, q.V.x, q.V.y, q.V.z,
				q.N.x, q.N.y, q.N.z, q.width, q.height, q.thick, q.front, q.back, (int)q.fixed, (int)q.openings.size());
			for (const Rect& o : q.openings) fprintf(f, " %g %g %g %g", o.u0, o.v0, o.u1, o.v1);
			fprintf(f, " %d", (int)q.top.size());
			for (const V2& t : q.top) fprintf(f, " %g %g", t.x, t.y);
			fprintf(f, "\n");
		}
		fprintf(f, "height"); for (float z : p.height) fprintf(f, " %.0f", z); fprintf(f, "\n");
		fprintf(f, "cover"); for (const auto& c : p.cover) fprintf(f, " %d %d %d %d", c[0], c[1], c[2], c[3]); fprintf(f, "\n");
		fclose(f);
		return 0;
	}
	const int seeds = argc > 1 ? atoi(argv[1]) : 50;
	std::set<uint64_t> prints;
	double worst = 0, sum = 0, panels = 0, buildings = 0, steps = 0, lanes = 0, contacts = 0;
	size_t fewest = 1000, most = 0;
	for (int s = 1; s <= seeds; ++s)
	{
		const uint64_t seed = s < 5 ? (uint64_t)s : mix((uint64_t)s);
		Plan p;
		const auto t0 = std::chrono::steady_clock::now();
		p.make(seed);
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		worst = std::max(worst, ms); sum += ms; panels += (double)p.panels.size(); buildings += (double)p.buildings.size(); lanes += (double)p.lanes.size(); contacts += (double)p.contacts.size();
		fewest = std::min(fewest, p.buildings.size()); most = std::max(most, p.buildings.size());
		if (s % 10 == 1) { Plan again; again.make(seed); check(fingerprint(p) == fingerprint(again), seed, "the same seed gave another village"); }
		check(prints.insert(fingerprint(p)).second, seed, "two seeds gave the same village");
		check(p.buildings.size() >= 14, seed, "few buildings", (double)p.buildings.size());
		check(p.buildings.size() && p.buildings[0].type == BuildingType::Hall, seed, "no hall");
		for (const float z : p.height) check(std::isfinite(z), seed, "height is not a number");
		for (size_t i = 0; i < p.buildings.size(); ++i)
		{
			const Building& b = p.buildings[i];
			// No two buildings overlap: corners and edge points of one are outside the others.
			for (size_t j = 0; j < p.buildings.size(); ++j)
				if (i != j)
					for (int k = 0; k <= 20; ++k)
						for (int e = 0; e < 4; ++e)
						{
							const double a = (e < 2 ? k / 20.0 - 0.5 : e == 2 ? -0.5 : 0.5) * b.width, d = (e < 2 ? (e ? 0.5 : -0.5) : k / 20.0 - 0.5) * b.depth;
							const V2 q = b.middle + b.right * a + b.right.side() * d - p.buildings[j].middle;
							const Building& o = p.buildings[j];
							check(std::fabs(q.dot(o.right)) > o.width / 2 || std::fabs(q.dot(o.right.side())) > o.depth / 2, seed, "two buildings overlap", (double)i);
						}
			// The ground does not come up through the floor, and the door can be reached.
			for (int k = 0; k < 25; ++k)
			{
				const V2 q = b.middle + b.right * (b.width * (k % 5 - 2) * 0.22) + b.right.side() * (b.depth * (k / 5 - 2) * 0.22);
				check(p.groundAt(q) < b.floor - 2, seed, "ground above a floor", p.groundAt(q) - b.floor);
			}
			const double drop = b.floor - p.groundAt(b.door);
			check(drop < 260 && drop > -45, seed, "a door far above or below the ground", drop);
			double half = 0;
			check(p.distanceToLane(b.door, &half) < 700, seed, "a door far from any lane", p.distanceToLane(b.door));
			bool door = false;
			for (int k = 0; k < b.numPanels; ++k) for (const Rect& o : p.panels[b.firstPanel + k].openings) door |= o.v0 <= 0 && o.v1 > 180;
			check(door, seed, "a building without a doorway");
		}
		for (const Lane& l : p.lanes)
			for (size_t i = 0; i < l.points.size(); ++i)
			{
				check(!p.insideBuilding(l.points[i].p, -5), seed, "a lane runs through a building");
				if (i && !l.points[i].stairs && !l.points[i - 1].stairs)
				{
					const double run = (l.points[i].p - l.points[i - 1].p).length();
					if (run > 5) check(std::fabs(l.points[i].z - l.points[i - 1].z) / run < 0.5, seed, "a steep lane without stairs", std::fabs(l.points[i].z - l.points[i - 1].z) / run);
				}
			}
		// Every part of a building is held up by something, starting from the ground.
		std::vector<char> held(p.panels.size(), 0);
		for (size_t i = 0; i < p.panels.size(); ++i) held[i] = p.panels[i].grounded;
		for (bool more = true; more;) { more = false; for (const Contact& c : p.contacts) if (held[c.by] && !held[c.held]) held[c.held] = more = true; }
		static const char* Names[] = { "wall", "roof", "floor", "beam", "door", "step", "chimney", "garden", "fence", "prop", "trim" };
		for (size_t i = 0; i < p.panels.size(); ++i)
		{
			const Panel& q = p.panels[i];
			if (q.kind == Kind::Step && q.building < 0) steps += 1;
			check(held[i], seed, Names[(int)q.kind], (double)i);
			check(std::fabs(q.U.dot(q.V)) < 1e-6 && std::fabs(q.U.dot(q.N)) < 1e-6 && std::fabs(q.U.length() - 1) < 1e-6 && std::fabs(q.V.length() - 1) < 1e-6 && std::fabs(q.N.length() - 1) < 1e-6 && std::fabs(q.V.dot(q.N)) < 1e-6, seed, "a panel with crooked axes", (double)(int)q.kind);
			check(q.width >= 4 && q.height >= 4 && q.thick >= 2, seed, "an empty panel", (double)(int)q.kind);
		}
	}
	printf("%d seeds: %.0f ms each (longest %.0f), %.1f buildings (%zu to %zu), %.0f panels, %.1f lanes, %.0f steps on lanes, %.0f contacts; %d problems\n", seeds, sum / seeds, worst, buildings / seeds, fewest, most, panels / seeds, lanes / seeds, steps / seeds, contacts / seeds, failures);
	return failures ? 1 : 0;
}
