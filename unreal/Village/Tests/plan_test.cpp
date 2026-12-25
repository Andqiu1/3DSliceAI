// Checks the village plan on many seeds without the engine, and writes a map of one.
//   cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public plan_test.cpp ..\Source\Village\Private\VillagePlan.cpp
//   plan_test 200            every seed from 1 to 200: does the plan make sense, and how long does it take
//   plan_test map 7 out.txt  the plan of seed 7 as text, which Tests/plan_map.py draws
//   plan_test walk 7 3       what can be reached on foot around building 3 of seed 7, as letters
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
static std::map<std::string, int> kinds;
static void check(bool ok, uint64_t seed, const char* what, double value = 0)
{
	if (!ok) { ++failures; ++kinds[what]; if (failures < 40) printf("seed %llu: %s (%g)\n", (unsigned long long)seed, what, value); }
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

/** Walks the village as the player does, 1.75 m tall and 56 cm wide, up steps of at most 42 cm: which places are reached from
 *  the start, and from where one can walk back.  A grid of 20 cm cells, each with one height to stand on: the ground, a step or
 *  a ground floor over it.  (The numbers are AVillageWalker's in VillageGame.cpp: a capsule of radius 28 and MaxStepHeight 42.) */
struct Walk
{
	static constexpr double S = 20;
	static constexpr int N = (int)(2 * Plan::Half / S);
	std::vector<float> stand;
	std::vector<uint8_t> blocked, reached;
	static int index(double x) { return std::min(N - 1, std::max(0, (int)((x + Plan::Half) / S))); }
	static double place(int i) { return (i + 0.5) * S - Plan::Half; }
	size_t at(V2 p) const { return (size_t)index(p.y) * N + index(p.x); }

	void make(const Plan& p)
	{
		stand.resize((size_t)N * N);
		blocked.assign(stand.size(), 0);
		reached.assign(stand.size(), 0);
		for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) stand[(size_t)j * N + i] = (float)p.groundAt({ place(i), place(j) });
		const auto each = [](const Panel& q, double gap, auto&& f)
		{
			const int a = std::max(1, (int)std::ceil(q.width / gap)), b = std::max(1, (int)std::ceil(q.height / gap));
			for (int i = 0; i <= a; ++i)
				for (int j = 0; j <= b; ++j)
				{
					const double u = q.width * i / a, v = q.height * j / b;
					if (v > q.topAt(u) + 1e-6) continue;
					bool open = false;
					for (const Rect& o : q.openings) open |= u > o.u0 && u < o.u1 && v > o.v0 && v < o.v1;
					for (const Hole& h : q.holes) open |= (V2{ u, v } - V2{ h.u, h.v }).length() < h.r;
					if (!open) f(q.at(u, v), u, v);
				}
		};
		const std::vector<float> ground = stand;
		for (const Panel& q : p.panels)
		{
			if (std::fabs(q.N.z) < 0.9 || (q.kind != Kind::Step && q.kind != Kind::Floor)) continue;
			const double top = q.N.z > 0 ? 0 : q.thick, limit = q.building >= 0 ? p.buildings[q.building].floor + 6 : 1e9;
			each(q, 8, [&](V3 a, double, double) { const size_t c = at({ a.x, a.y }); if (a.z + top < limit && a.z + top > stand[c]) stand[c] = (float)(a.z + top); });
		}
		for (const Panel& q : p.panels)
		{
			if (std::fabs(q.N.z) > 0.9 || q.kind == Kind::Door) continue;         // a shut door can be broken open
			for (const double w : { 0.0, q.thick })
				each(q, 14, [&](V3 a, double, double)
				{
					a = a - q.N * w;
					for (int j = index(a.y - 28); j <= index(a.y + 28); ++j)
						for (int i = index(a.x - 28); i <= index(a.x + 28); ++i)
						{
							const size_t c = (size_t)j * N + i;
							if (a.z > stand[c] + 44 && a.z < stand[c] + 176 && std::hypot(place(i) - a.x, place(j) - a.y) < 26) blocked[c] = 1;
						}
				});
		}
	}
	int walk(V2 from)
	{
		std::vector<int> todo{ (int)at(from) };
		reached[todo[0]] = 1;
		int count = 0;
		while (todo.size())
		{
			const int c = todo.back(), i = c % N, j = c / N;
			todo.pop_back();
			++count;
			for (int k = 0; k < 4; ++k)
			{
				const int a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3);
				if (a < 12 || b < 12 || a >= N - 12 || b >= N - 12) continue;
				const int d = b * N + a;
				if (reached[d] || blocked[d] || std::fabs(stand[d] - stand[c]) > 42) continue;
				reached[d] = 1;
				todo.push_back(d);
			}
		}
		return count;
	}
};
/** Inside one building: every surface one can stand on, storey by storey, and whether the stairs lead from the ground floor to
 *  the floors above it.  Gives the share of each upper floor that is reached. */
static std::vector<double> climb(const Plan& p, const Building& b)
{
	constexpr double S = 8;
	const int W = (int)(b.width / S), D = (int)(b.depth / S);
	const V2 corner = b.middle - b.right * (b.width / 2) - b.right.side() * (b.depth / 2);
	std::vector<std::vector<double>> stand((size_t)W * D), solid((size_t)W * D);           // tops one can stand on; heights that are in the way
	std::vector<double> floors;
	for (int k = 0; k < b.numPanels; ++k)
	{
		const Panel& q = p.panels[b.firstPanel + k];
		if (q.kind == Kind::Roof || q.kind == Kind::Door || q.kind == Kind::Trim) continue;
		const bool flatOne = std::fabs(q.N.z) > 0.9;
		if (q.kind == Kind::Floor && q.origin.z > b.floor + 100) floors.push_back(q.origin.z);
		const int na = std::max(1, (int)(q.width / 5)), nb = std::max(1, (int)(q.height / 5));
		for (int i = 0; i <= na; ++i)
			for (int j = 0; j <= nb; ++j)
			{
				const double u = q.width * i / na, v = q.height * j / nb;
				bool open = v > q.topAt(u) + 1e-6;
				for (const Rect& o : q.openings) open |= u > o.u0 && u < o.u1 && v > o.v0 && v < o.v1;
				if (open) continue;
				for (const double w : { 0.0, q.thick })
				{
					const V3 a = q.at(u, v, w);
					const V2 d = V2{ a.x, a.y } - corner;
					const int x = (int)std::floor(d.dot(b.right) / S), y = (int)std::floor(d.dot(b.right.side()) / S);
					if (x < 0 || y < 0 || x >= W || y >= D) continue;
					(flatOne && w == 0 && (q.kind == Kind::Floor || q.kind == Kind::Step) ? stand : solid)[(size_t)y * W + x].push_back(a.z);
				}
			}
	}
	for (auto* list : { &stand, &solid }) for (auto& c : *list) { std::sort(c.begin(), c.end()); c.erase(std::unique(c.begin(), c.end(), [](double a, double e) { return std::fabs(a - e) < 1; }), c.end()); }
	const auto fits = [&](int x, int y, double z)
	{
		for (int j = std::max(0, y - 2); j <= std::min(D - 1, y + 2); ++j)
			for (int i = std::max(0, x - 2); i <= std::min(W - 1, x + 2); ++i)
				for (const auto* list : { &solid, &stand })
					for (const double h : (*list)[(size_t)j * W + i]) if (h > z + 44 && h < z + 172) return false;
		return true;
	};
	std::set<std::pair<int, int>> seen;                                                       // cell and height in cm
	std::vector<std::pair<int, int>> todo;
	const auto push = [&](int c, double z) { if (seen.insert({ c, (int)std::lround(z) }).second) todo.push_back({ c, (int)std::lround(z) }); };
	for (int c = 0; c < W * D; ++c) for (const double z : stand[c]) if (std::fabs(z - b.floor) < 8 && fits(c % W, c / W, z)) push(c, z);
	while (todo.size())
	{
		const auto [c, z] = todo.back(); todo.pop_back();
		for (int k = 0; k < 4; ++k)
		{
			// The feet, 56 cm across, pass over a gap where a tread is missing.
			for (int far = 1; far <= 5; ++far)
			{
			const int x = c % W + far * ((k == 0) - (k == 1)), y = c / W + far * ((k == 2) - (k == 3));
			if (x < 0 || y < 0 || x >= W || y >= D) break;
			for (const double h : stand[(size_t)y * W + x]) if (std::fabs(h - z) <= 42 && fits(x, y, h)) push(y * W + x, h);
			}
		}
	}
	std::vector<double> share;
	for (const double f : floors)
	{
		int all = 0, in = 0;
		for (int c = 0; c < W * D; ++c) for (const double z : stand[c]) if (std::fabs(z - f) < 2) { ++all; in += (int)seen.count({ c, (int)std::lround(z) }); }
		share.push_back(all ? (double)in / all : 0);
	}
	return share;
}
static double mainPoints = 0, mainStairs = 0, meadows = 0, plants = 0, upper = 0, climbed = 0;
static double banks = 0, walkable = 0, houses = 0, entered = 0, walks = 0;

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
	if (argc > 3 && !strcmp(argv[1], "walk"))                       // walk <seed> <building>: what can be reached around it, as letters
	{
		Plan p; p.make(strtoull(argv[2], nullptr, 10));
		const Building& b = p.buildings[atoi(argv[3])];
		Walk w; w.make(p); w.walk(p.start);
		const double reach = 0.5 * std::hypot(b.width, b.depth) + 200;
		for (int j = Walk::index(b.middle.y - reach); j <= Walk::index(b.middle.y + reach); ++j)
		{
			for (int i = Walk::index(b.middle.x - reach); i <= Walk::index(b.middle.x + reach); ++i)
			{
				const size_t c = (size_t)j * Walk::N + i;
				putchar(w.blocked[c] ? '#' : w.reached[c] ? (std::fabs(w.stand[c] - b.floor) < 8 ? 'o' : '.') : std::fabs(w.stand[c] - b.floor) < 8 ? 'x' : '-');
			}
			putchar(10);
		}
		printf("floor %.0f, ground at its door %.0f, decay %.2f, %g x %g\n", b.floor, p.groundAt(b.door), b.decay, b.width, b.depth);
		return 0;
	}
	const int seeds = argc > 1 ? atoi(argv[1]) : 50, first = argc > 2 ? atoi(argv[2]) : 1;     // plan_test 100 201: villages 201 to 300
	std::set<uint64_t> prints;
	double worst = 0, sum = 0, panels = 0, buildings = 0, steps = 0, lanes = 0, contacts = 0;
	size_t fewest = 1000, most = 0;
	for (int s = first; s < first + seeds; ++s)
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
		meadows += (double)p.fields.size(); plants += (double)p.plants.size();
		for (const Lane& l : p.lanes)
			for (size_t i = 0; i < l.points.size(); ++i)
			{
				if (l.mainLane) { mainPoints += 1; mainStairs += l.points[i].stairs; }
				if (p.insideBuilding(l.points[i].p, -5))
				{
					int which = 0;
					while (std::fabs((l.points[i].p - p.buildings[which].middle).dot(p.buildings[which].right)) > p.buildings[which].width / 2 || std::fabs((l.points[i].p - p.buildings[which].middle).dot(p.buildings[which].right.side())) > p.buildings[which].depth / 2) ++which;
					check(false, seed, "a lane runs through a building", which + 0.001 * (double)i + 100 * (double)(&l - p.lanes.data()));
				}
				if (i && !l.points[i].stairs && !l.points[i - 1].stairs)
				{
					// The ground itself, over a metre: 1 is 45 degrees, the player walks up to 50.  A few lanes squeeze between two
					// houses on different levels; how many get steeper than 31 degrees is counted.
					if (i > 1 && !l.points[i - 2].stairs && l.points[i].p.length() < 12300)
					{
						const double far = (l.points[i].p - l.points[i - 2].p).length(), up = std::fabs(p.groundAt(l.points[i].p) - p.groundAt(l.points[i - 2].p));
						if (far > 40) { check(up / far < 1.0, seed, "a steep bank across a lane", up / far); banks += up / far > 0.6; }
					}
				}
			}
		// On foot from the start: into every building, along every lane, over most of the map.
		if (s % 4 == 0 || seeds <= 60)
		{
			Walk w;
			w.make(p);
			check(!w.blocked[w.at(p.start)], seed, "the start is inside something");
			walkable += w.walk(p.start) / (double)(Walk::N * Walk::N);
			for (size_t i = 0; i < p.buildings.size(); ++i)
			{
				const Building& b = p.buildings[i];
				check(w.reached[w.at(b.door)] || w.reached[w.at(b.door + b.right * 40)] || w.reached[w.at(b.door - b.right * 40)], seed, "a doorstep that cannot be reached on foot", (double)i);
				int in = 0, all = 0;
				for (double a = -0.5; a <= 0.5; a += 0.02)
					for (double d = -0.5; d <= 0.5; d += 0.02)
					{
						const size_t c = w.at(b.middle + b.right * (a * b.width) + b.right.side() * (d * b.depth));
						if (std::fabs(w.stand[c] - b.floor) > 8) continue;
						++all; in += w.reached[c];
					}
				++houses;
				entered += in > 0.3 * all;
				check(in > 0.3 * all, seed, "a building that cannot be entered on foot", (double)i + (double)(int)b.type / 10);
			}
			for (size_t i = 0; i < p.buildings.size(); ++i)
			{
				const std::vector<double> share = climb(p, p.buildings[i]);
				for (size_t k = 0; k < share.size(); ++k) { ++upper; climbed += share[k] > 0.3; check(share[k] > 0.3, seed, "an upper floor that no stair leads to", (double)i + share[k]); }
			}
			for (const Lane& l : p.lanes)
				for (size_t i = 1; i + 1 < l.points.size(); ++i)
				{
					if (l.points[i].p.length() > 12300) continue;                       // past the rim
					bool any = false;
					const V2 along = (l.points[i + 1].p - l.points[i - 1].p).unit();
					for (int k = -3; k <= 3; ++k) any |= w.reached[w.at(l.points[i].p + along.side() * (l.points[i].half * k / 4.0))] != 0;
					check(any, seed, "a lane that cannot be walked", (double)i);
				}
			walks += 1;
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
	if (walks) printf("on foot in %.0f villages: %.0f%% of the map, %.1f%% of %.0f buildings entered, %.1f%% of %.0f upper floors reached\n", walks, 100 * walkable / walks, 100 * entered / houses, houses, 100 * climbed / std::max(1.0, upper), upper);
	printf("%.0f places on lanes steeper than 31 degrees; ", banks);
	printf("%.1f%% of the main lanes is stairs; %.1f meadows, %.0f plants a village\n", 100 * mainStairs / mainPoints, meadows / seeds, plants / seeds);
	for (const auto& k : kinds) printf("  %5d x %s\n", k.second, k.first.c_str());
	return failures ? 1 : 0;
}
