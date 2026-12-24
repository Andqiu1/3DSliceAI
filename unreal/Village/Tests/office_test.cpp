// Office parks: what is built, whether it stands, what a column carries, and whether every floor and the roof can be walked to.
//
//   office_test [parks] [first seed] [list]     list: every part that falls by itself
//   office_test dump <seed> <file>              the plan as text, for Tests/office_map.py, which draws it
//
// A frame has to come down the way one expects it to (see Plan::raiseOffice and Plan::findContacts):
//   - a panel of the outer wall carries nothing: without it only its glass goes;
//   - a column carries the columns over it, the beams that end on it, and the slabs on those of them that run across the block;
//   - a beam along the block carries nothing, one across it carries the slabs at its two sides;
//   - without its columns on the ground nothing of the frame stays up;
//   - a column takes many blows: no single blow, however hard, may bring down what it carries, yet a pickaxe gets through.
#include "VillageBreak.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
using namespace village;

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static const char* KindName[] = { "wall", "roof", "floor", "beam", "door", "step", "chimney", "garden", "fence", "prop", "trim" };
static int bad = 0;
static void check(bool ok, const char* what, int seed, const std::string& more = "")
{
	if (ok) return;
	++bad;
	printf("   BAD (park %d): %s %s\n", seed, what, more.c_str());
}

static void dump(const Plan& plan, const char* path)
{
	FILE* f = fopen(path, "w");
	if (!f) return;
	fprintf(f, "name %s\nsquare %g %g %g\nstart %g %g %g\n", plan.name.c_str(), plan.square.x, plan.square.y, plan.squareRadius, plan.start.x, plan.start.y, plan.startYaw);
	for (const Building& b : plan.buildings) fprintf(f, "building %g %g %g %g %g %g %d %g %g %g\n", b.middle.x, b.middle.y, b.right.x, b.right.y, b.width, b.depth, b.storeys, b.floor, b.door.x, b.door.y);
	for (const Lane& l : plan.lanes) { fprintf(f, "lane %d", l.mainLane); for (size_t i = 0; i < l.points.size(); i += 4) fprintf(f, " %g %g %g", l.points[i].p.x, l.points[i].p.y, l.points[i].half); fprintf(f, "\n"); }
	for (const Plant& q : plan.plants) fprintf(f, "plant %d %g %g %g\n", (int)q.type, q.at.x, q.at.y, q.height);
	for (const Panel& q : plan.panels)
	{
		fprintf(f, "panel %d %d %d %d %d %g %g %g", (int)q.kind, q.building, (int)q.front, (int)q.back, (int)q.core, q.width, q.height, q.thick);
		for (const V3 v : { q.origin, q.U, q.V, q.N }) fprintf(f, " %g %g %g", v.x, v.y, v.z);
		fprintf(f, " %d", (int)q.openings.size());
		for (const Rect& o : q.openings) fprintf(f, " %g %g %g %g", o.u0, o.v0, o.u1, o.v1);
		fprintf(f, "\n");
	}
	fprintf(f, "cover"); for (const auto& c : plan.cover) fprintf(f, " %d %d %d %d", c[0], c[1], c[2], c[3]); fprintf(f, "\n");
	fprintf(f, "height"); for (float z : plan.height) fprintf(f, " %.0f", z); fprintf(f, "\n");
	fclose(f);
}

/** Everything that tells two plans apart. */
static uint64_t fingerprint(const Plan& p)
{
	uint64_t h = 1469598103934665603ull;
	const auto in = [&](double v) { h = hashOf(h, (uint64_t)std::llround(v * 16)); };
	for (const float z : p.height) in(z);
	for (const auto& c : p.cover) for (int k = 0; k < 4; ++k) in(c[k]);
	for (const Panel& q : p.panels)
	{
		for (const V3 v : { q.origin, q.U, q.V, q.N }) { in(v.x); in(v.y); in(v.z); }
		in(q.width); in(q.height); in(q.thick); in((int)q.kind); in(q.front); in(q.back); in(q.core); in(q.frame); in(q.inner); in(q.grounded); in(q.fixed);
		for (const Rect& o : q.openings) { in(o.u0); in(o.v0); in(o.u1); in(o.v1); }
		for (const Hole& o : q.holes) { in(o.u); in(o.v); in(o.r); }
	}
	for (const Contact& c : p.contacts) { in(c.held); in(c.by); }
	for (const Plant& q : p.plants) { in(q.at.x); in(q.at.y); in((int)q.type); }
	return h;
}

/** Where a part of a block is: along it, into it, and above its floor. */
struct Where { double a0, a1, d0, d1, z0, z1; };
static Where whereOf(const Building& b, const Panel& p)
{
	const V2 in = b.right.side(), corner = b.middle - b.right * (b.width / 2) - in * (b.depth / 2);
	Where w{ 1e18, -1e18, 1e18, -1e18, 1e18, -1e18 };
	for (int k = 0; k < 8; ++k)
	{
		const V3 c = p.at(k & 1 ? p.width : 0, k & 2 ? p.height : 0, k & 4 ? p.thick : 0);
		const V2 d = V2{ c.x, c.y } - corner;
		const double a = d.dot(b.right), e = d.dot(in), z = c.z - b.floor;
		w = { std::min(w.a0, a), std::max(w.a1, a), std::min(w.d0, e), std::max(w.d1, e), std::min(w.z0, z), std::max(w.z1, z) };
	}
	return w;
}

constexpr double Bay = 480, Storey = 340;
struct Part { int panel; char what; int i, j, level; };        // 'c' column, 'x' beam across, 'l' beam along, 's' slab, 'w' outer wall; level: of its top
static std::vector<Part> partsOf(const Plan& plan, const Building& b)
{
	std::vector<Part> out;
	for (int k = b.firstPanel; k < b.firstPanel + b.numPanels; ++k)
	{
		const Panel& p = plan.panels[k];
		const Where w = whereOf(b, p);
		if (p.frame && p.kind == Kind::Wall) out.push_back({ k, 'c', (int)std::lround(w.a0 / Bay), (int)std::lround(w.d0 / Bay), (int)std::lround(w.z1 / Storey) });
		else if (p.frame && p.kind == Kind::Beam)
		{
			const bool across = std::fabs(p.U.x * b.right.x + p.U.y * b.right.y) < 0.5;
			out.push_back({ k, across ? 'x' : 'l', (int)std::floor((w.a0 + 2) / Bay), (int)std::floor((w.d0 + 2) / Bay), (int)std::lround((w.z1 + 16) / Storey) });
		}
		else if (p.frame) out.push_back({ k, 's', (int)std::floor(0.5 * (w.a0 + w.a1) / Bay), (int)std::floor(0.5 * (w.d0 + w.d1) / Bay), (int)std::lround(w.z1 / Storey) });
		else if (p.kind == Kind::Wall && !p.fixed && !p.inner && p.thick == 20) out.push_back({ k, 'w', (int)std::floor(0.5 * (w.a0 + w.a1) / Bay), (int)std::floor(0.5 * (w.d0 + w.d1) / Bay), (int)std::lround(w.z1 / Storey) });
	}
	return out;
}

static void take(Structure& s, int panel)
{
	Slab& c = s.slabs[panel];
	for (uint8_t& v : c.cell) v &= (uint8_t)~Slab::Solid;
	c.solids = 0; c.touched = true;
}
/** Lets everything in a block fall that does not stand.  Gives how long the longest step took. */
static double settleBlock(Structure& s, const Building& b, int* pieces = nullptr)
{
	std::vector<int> mine; for (int k = b.firstPanel; k < b.firstPanel + b.numPanels; ++k) mine.push_back(k);
	double worst = 0;
	for (int round = 0; round < 80; ++round)
	{
		const double t = now();
		Outcome o; s.settle(mine, o);
		worst = std::max(worst, now() - t);
		if (pieces) *pieces += (int)o.pieces.size();
		if (o.pieces.empty() && !o.gone) break;
	}
	return worst;
}

/** Inside one block: every top one can stand on, and whether the stairs lead from the way in to each floor and out onto the roof.
 *  As climb() in plan_test.cpp, which walks houses; here flat roofs count as well.  Gives the share reached of each floor, and
 *  of the roof at the head of the stairs. */
static void climb(const Plan& p, const Building& b, std::vector<double>& floors, double& roof)
{
	constexpr double S = 8;
	const int W = (int)(b.width / S), D = (int)(b.depth / S);
	const V2 corner = b.middle - b.right * (b.width / 2) - b.right.side() * (b.depth / 2);
	struct Top { double z; bool roof; };
	std::vector<std::vector<Top>> stand((size_t)W * D);
	std::vector<std::vector<double>> solid((size_t)W * D);
	std::set<int> levels;
	const int topLevel = b.storeys;                                                            // where the stairs end
	for (int k = 0; k < b.numPanels; ++k)
	{
		const Panel& q = p.panels[b.firstPanel + k];
		if (q.kind == Kind::Door || (q.kind == Kind::Trim && q.core == Glass)) continue;
		const bool flatOne = std::fabs(q.N.z) > 0.9, top = flatOne && (q.kind == Kind::Floor || q.kind == Kind::Step || q.kind == Kind::Roof) && !q.fixed;
		if (q.frame && q.kind == Kind::Floor) levels.insert((int)std::lround((q.origin.z - b.floor) / Storey));
		const int na = std::max(1, (int)(q.width / 5)), nb = std::max(1, (int)(q.height / 5));
		for (int i = 0; i <= na; ++i)
			for (int j = 0; j <= nb; ++j)
			{
				const double u = q.width * i / na, v = q.height * j / nb;
				bool open = false;
				for (const Rect& o : q.openings) open |= u > o.u0 && u < o.u1 && v > o.v0 && v < o.v1;
				if (open) continue;
				for (const double w : { 0.0, q.thick })
				{
					const V3 a = q.at(u, v, w);
					const V2 d = V2{ a.x, a.y } - corner;
					const int x = (int)std::floor(d.dot(b.right) / S), y = (int)std::floor(d.dot(b.right.side()) / S);
					if (x < 0 || y < 0 || x >= W || y >= D) continue;
					if (top && w == 0) stand[(size_t)y * W + x].push_back({ a.z, q.kind == Kind::Roof }); else solid[(size_t)y * W + x].push_back(a.z);
				}
			}
	}
	for (auto& c : solid) { std::sort(c.begin(), c.end()); c.erase(std::unique(c.begin(), c.end(), [](double a, double e) { return std::fabs(a - e) < 1; }), c.end()); }
	for (auto& c : stand) { std::sort(c.begin(), c.end(), [](const Top& a, const Top& e) { return a.z < e.z; }); c.erase(std::unique(c.begin(), c.end(), [](const Top& a, const Top& e) { return std::fabs(a.z - e.z) < 1; }), c.end()); }
	std::map<std::pair<int, int>, bool> room;                                                 // asked many times of the same place
	const auto fits = [&](int x, int y, double z)
	{
		const std::pair<int, int> key{ y * W + x, (int)std::lround(z) };
		const auto known = room.find(key);
		if (known != room.end()) return known->second;
		bool free = true;
		for (int j = std::max(0, y - 2); j <= std::min(D - 1, y + 2) && free; ++j)
			for (int i = std::max(0, x - 2); i <= std::min(W - 1, x + 2) && free; ++i)
			{
				for (const double h : solid[(size_t)j * W + i]) if (h > z + 44 && h < z + 172) { free = false; break; }
				for (const Top& h : stand[(size_t)j * W + i]) if (h.z > z + 44 && h.z < z + 172) { free = false; break; }
			}
		return room[key] = free;
	};
	std::set<std::pair<int, int>> seen;                                                       // cell and height in cm
	std::vector<std::pair<int, int>> todo;
	const auto push = [&](int c, double z) { if (seen.insert({ c, (int)std::lround(z) }).second) todo.push_back({ c, (int)std::lround(z) }); };
	for (int c = 0; c < W * D; ++c) for (const Top& t : stand[c]) if (std::fabs(t.z - b.floor) < 8 && fits(c % W, c / W, t.z)) push(c, t.z);
	while (todo.size())
	{
		const auto [c, z] = todo.back(); todo.pop_back();
		for (int k = 0; k < 4; ++k)
			for (int far = 1; far <= 5; ++far)                                                   // the feet pass over a gap where a tread is missing
			{
				const int x = c % W + far * ((k == 0) - (k == 1)), y = c / W + far * ((k == 2) - (k == 3));
				if (x < 0 || y < 0 || x >= W || y >= D) break;
				for (const Top& t : stand[(size_t)y * W + x]) if (std::fabs(t.z - z) <= 42 && fits(x, y, t.z)) push(y * W + x, t.z);
			}
	}
	floors.clear();
	for (const int l : levels)
	{
		int all = 0, in = 0;
		for (int c = 0; c < W * D; ++c) for (const Top& t : stand[c]) if (!t.roof && std::fabs(t.z - b.floor - l * Storey) < 2) { ++all; in += (int)seen.count({ c, (int)std::lround(t.z) }); }
		floors.push_back(all ? (double)in / all : 0);
	}
	int all = 0, in = 0;
	for (int c = 0; c < W * D; ++c) for (const Top& t : stand[c]) if (t.roof && std::fabs(t.z - b.floor - topLevel * Storey) < 2) { ++all; in += (int)seen.count({ c, (int)std::lround(t.z) }); }
	roof = all ? (double)in / all : 0;
}

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);                       // so that what was said is there when a run is stopped
	if (argc > 3 && !strcmp(argv[1], "dump")) { Settings set; set.place = Place::Offices; Plan plan; plan.make((uint64_t)atoll(argv[2]), set); dump(plan, argv[3]); return 0; }
	const int n = argc > 1 ? atoi(argv[1]) : 6, firstSeed = argc > 2 ? atoi(argv[2]) : 1;
	const bool list = argc > 3;
	uint64_t last = 0;
	double slowPlan = 0, slowMake = 0, slowStep = 0, leastFloor = 1, leastRoof = 1, farthestDoor = 0;
	int mostPanels = 0, mostPieces = 0, columnBlows[2][2] = { { 999, 0 }, { 999, 0 } }, beamBlows[2] = { 999, 0 };      // hammer and pickaxe: fewest and most blows on a column; on a beam
	for (int seed = firstSeed; seed < firstSeed + n; ++seed)
	{
		Settings set; set.place = Place::Offices;
		const double t0 = now();
		Plan plan; plan.make((uint64_t)seed, set);
		const double t1 = now();
		Structure whole; whole.make(plan);
		const double t2 = now();
		size_t cells = 0; for (const Slab& q : whole.slabs) cells += q.solids;
		printf("park %d %s: %d blocks, %d panels, %d contacts, %.1f M cells; plan %.0f ms, structure %.0f ms\n", seed, plan.name.c_str(), (int)plan.buildings.size(), (int)plan.panels.size(),
			(int)plan.contacts.size(), cells / 1e6, t1 - t0, t2 - t1);
		slowPlan = std::max(slowPlan, t1 - t0); slowMake = std::max(slowMake, t2 - t1); mostPanels = std::max(mostPanels, (int)plan.panels.size());

		// The plan itself.
		{
			Plan again; again.make((uint64_t)seed, set);
			const uint64_t f = fingerprint(plan);
			check(f == fingerprint(again), "the same number gives another park", seed);
			check(f != last, "two numbers give the same park", seed);
			last = f;
			check(plan.place == Place::Offices, "the plan does not say it is an office park", seed);
			check(plan.buildings.size() >= 6 && plan.buildings.size() <= 12, "blocks", seed, std::to_string(plan.buildings.size()));
			for (size_t k = 0; k < plan.buildings.size(); ++k)
			{
				const Building& b = plan.buildings[k];
				check(b.type == BuildingType::Office && b.storey == Storey, "a building that is no office block", seed);
				check(std::fabs(b.middle.x) < 10800 && std::fabs(b.middle.y) < 10800, "a block off the land", seed);
				// From the door to the edge of the nearest street or of the plaza.  (Not Plan::distanceToLane: the paved way of
				// the block itself begins at its door, so that is always nothing.)
				double street = std::max(0.0, (b.door - plan.square).length() - plan.squareRadius);
				for (const Lane& l : plan.lanes)
				{
					if (!l.mainLane) continue;
					for (size_t i = 0; i + 1 < l.points.size(); ++i)
					{
						const V2 a = l.points[i].p, d = l.points[i + 1].p - a;
						const double t = std::min(1.0, std::max(0.0, (b.door - a).dot(d) / std::max(1e-9, d.dot(d))));
						street = std::min(street, std::max(0.0, (b.door - (a + d * t)).length() - l.points[i].half));
					}
				}
				farthestDoor = std::max(farthestDoor, street);
				check(street < 1000, "a door far from every street", seed, "block " + std::to_string(k) + ": " + std::to_string((int)street) + " cm");
				for (size_t o = 0; o < k; ++o) check((plan.buildings[o].middle - b.middle).length() > 0.5 * (b.depth + plan.buildings[o].depth), "two blocks in each other", seed);
			}
			check(!plan.insideBuilding(plan.start, 60), "one starts inside a block", seed);
			for (const Panel& q : plan.panels)
			{
				check(std::fabs(q.width / 4 - std::round(q.width / 4)) < 1e-6 && std::fabs(q.height / 4 - std::round(q.height / 4)) < 1e-6, "a panel off the grid of cells", seed, KindName[(int)q.kind]);
				for (const Rect& o : q.openings) check(o.u0 >= -1e-6 && o.v0 >= -1e-6 && o.u1 <= q.width + 1e-6 && o.v1 <= q.height + 1e-6 && o.u1 > o.u0 && o.v1 > o.v0, "an opening outside its panel", seed, KindName[(int)q.kind]);
			}
		}

		// Does it stand as it was built?
		{
			Structure s = whole;
			std::vector<int> all; for (int k = 0; k < (int)plan.panels.size(); ++k) all.push_back(k);
			std::map<std::string, int> fell;
			const double t3 = now();
			for (int round = 0; round < 12; ++round)
			{
				Outcome o; s.settle(all, o);
				if (o.pieces.empty() && !o.gone) break;
				std::map<int, int> cells;                                           // of each panel, in however many pieces
				for (const Piece& p : o.pieces) cells[p.panel] += p.slab->solids;
				for (const auto& [panel, n] : cells)
				{
					const Panel& q = plan.panels[panel];
					const double share = n / (double)std::max(1, whole.slabs[panel].solids);
					char name[96]; snprintf(name, sizeof name, "%s %s of %s", share > 0.5 ? "WHOLE" : "bit of", KindName[(int)q.kind], nameOf(q.core));
					++fell[name];
					check(!q.frame || share < 0.25, "a part of the frame falls by itself", seed, name);
					check(share <= 0.5 || !q.holes.empty(), "a whole part falls by itself", seed, name);
					if (list && share > 0.5) printf("      fell: panel %d of block %d, %s at z %.0f, %d holes, share %.2f\n", panel, q.building, name, q.origin.z - plan.buildings[std::max(0, q.building)].floor, (int)q.holes.size(), share);
				}
			}
			printf("   standing: %.0f ms; fell by itself:", now() - t3);
			if (fell.empty()) printf(" nothing");
			for (const auto& f : fell) printf(" %d x %s;", f.second, f.first.c_str());
			printf("\n");
		}

		// Out of doors: lamps, benches, the roofs of the shelter and of the car park hang on their posts, and on nothing else.
		{
			int things = 0, posts = 0, hung = 0, glass = 0;
			Structure s = whole;
			for (int k = 0; k < (int)plan.panels.size(); ++k)
			{
				const Panel& q = plan.panels[k];
				if (q.building >= 0) continue;
				++things; glass += q.core == Glass;
				if (q.kind != Kind::Fence) check(q.grounded, "a thing out of doors that neither stands in the ground nor hangs on posts", seed, KindName[(int)q.kind]);
				else if (q.grounded) { ++posts; take(s, k); }
				else ++hung;
				const V3 m = q.at(q.width / 2, q.height / 2, q.thick / 2);
				bool inStreet = false;                                              // the car park is none
				for (int l = 0; l < (int)plan.lanes.size(); ++l)
					if (l != plan.court) for (const LanePoint& at : plan.lanes[l].points) inStreet |= (at.p - V2{ m.x, m.y }).length() < at.half - 1;
				check(!inStreet, "a thing that stands in the street", seed, nameOf(q.core));
				check(!plan.insideBuilding({ m.x, m.y }, 10), "a thing out of doors that stands in a block", seed, nameOf(q.core));
			}
			std::vector<int> all; for (int k = 0; k < (int)plan.panels.size(); ++k) if (plan.panels[k].building < 0) all.push_back(k);
			for (int round = 0; round < 6; ++round) { Outcome o; s.settle(all, o); if (o.pieces.empty() && !o.gone) break; }
			int left = 0;
			for (const int k : all) left += plan.panels[k].kind == Kind::Fence && !plan.panels[k].grounded && s.slabs[k].solids > 0;
			check(left == 0, "something hangs in the air without its posts", seed, std::to_string(left));
			check(things > 40 && posts > 15 && hung > 8, "few things out of doors", seed, std::to_string(things));
			check(plan.court >= 0 && plan.court < (int)plan.lanes.size(), "no car park", seed);
			printf("   out of doors: %d things, of which %d posts and %d parts that hang on them, %d of glass; %d trees and bushes\n", things, posts, hung, glass, (int)plan.plants.size());
		}

		// What carries what, on the tallest block and on the lowest.
		int tallest = 0, lowest = 0;
		for (int k = 0; k < (int)plan.buildings.size(); ++k)
		{
			if (plan.buildings[k].storeys > plan.buildings[tallest].storeys) tallest = k;
			if (plan.buildings[k].storeys < plan.buildings[lowest].storeys) lowest = k;
		}
		for (const int which : { tallest, lowest })
		{
			if (which == lowest && lowest == tallest) break;
			const Building& b = plan.buildings[which];
			const std::vector<Part> parts = partsOf(plan, b);
			int nx = 0, ny = 0;
			for (const Part& p : parts) if (p.what == 's') { nx = std::max(nx, p.i + 1); ny = std::max(ny, p.j + 1); }
			const auto left = [&](const Structure& s, const Part& p) { return s.slabs[p.panel].solids; };
			const auto whole0 = [&](const Part& p) { return whole.slabs[p.panel].solids; };
			std::string at = "block " + std::to_string(which);
			// Without a panel of the outer wall.
			{
				Structure s = whole;
				for (const Part& p : parts) if (p.what == 'w' && p.level == 1) { take(s, p.panel); break; }
				settleBlock(s, b);
				for (const Part& p : parts) if (p.what != 'w') check(left(s, p) > 0.9 * whole0(p), "the frame gives way when a panel of the outer wall goes", seed, at);
			}
			// Without one column on the ground: in the middle of the block if there is one, and at its front.
			for (const bool inner : { true, false })
			{
				const Part* cut = nullptr;
				for (const Part& p : parts) if (p.what == 'c' && p.level == 1 && (inner ? p.i > 0 && p.i < nx && p.j > 0 && p.j < ny : p.j == 0 && p.i > 0 && p.i < nx)) { cut = &p; break; }
				if (!cut) continue;
				Structure s = whole;
				take(s, cut->panel);
				int pieces = 0;
				const double step = settleBlock(s, b, &pieces);
				slowStep = std::max(slowStep, step); mostPieces = std::max(mostPieces, pieces);
				int downSlabs = 0, upSlabs = 0, downWalls = 0;
				for (const Part& p : parts)
				{
					const bool gone = left(s, p) < 0.1 * whole0(p), kept = left(s, p) > 0.9 * whole0(p);
					// A panel of the front wall hangs between its two columns and stands on the floor at its foot.  Over the ground it
					// goes when the column at one side and the floor under it are gone: one column does not carry 4 m of wall.
					if (p.what == 'w' && !inner && p.level > 1 && p.j == 0 && (p.i == cut->i || p.i == cut->i - 1) && std::fabs(plan.panels[p.panel].U.x * b.right.x + plan.panels[p.panel].U.y * b.right.y) > 0.5)
					{
						check(gone, "a panel of the front wall stays up beside a column that is gone, with no floor under it", seed, at + " level " + std::to_string(p.level));
						downWalls += gone;
					}
					if (p.what == 'c') check(p.i == cut->i && p.j == cut->j ? gone : kept, p.i == cut->i && p.j == cut->j ? "a column stays up over one that is gone" : "another column falls with it", seed, at);
					// A slab lies on the beams across the block at its two ends, each of which ends on this column or does not.
					if (p.what == 's')
					{
						const bool mine = (p.i == cut->i || p.i == cut->i - 1) && (p.j == cut->j || p.j == cut->j - 1);
						check(mine ? gone : kept, mine ? "a slab stays up without the column under one of its beams" : "a slab falls that the column did not carry", seed, at + " level " + std::to_string(p.level));
						(gone ? downSlabs : upSlabs)++;
					}
				}
				printf("   block %d (%d x %d bays, %d storeys) without %s column: %d slabs down, %d stay, %d panels of the front wall down, %d pieces, longest step %.0f ms\n", which, nx, ny, b.storeys, inner ? "an inner" : "a front", downSlabs, upSlabs, downWalls, pieces, step);
			}
			// Under blows.  Cast concrete gives a bowl at a time (see strike in VillageBreak.cpp), so that a hundred tonnes never come
			// down for one swing.  Without the game's network, by the rule that stands in for it.
			for (const bool inner : { true, false })
			{
				const Part* col = nullptr;
				for (const Part& p : parts) if (p.what == 'c' && p.level == 1 && (inner ? p.i > 0 && p.i < nx && p.j > 0 && p.j < ny : p.j == 0 && p.i > 0 && p.i < nx)) { col = &p; break; }
				if (!col) continue;
				const Network none = [](const float*, float*) { return false; };
				std::vector<int> mine; for (int k = b.firstPanel; k < b.firstPanel + b.numPanels; ++k) mine.push_back(k);
				for (const Tool tool : { Tool::Hammer, Tool::Pickaxe })
				{
					Structure s = whole;
					settleBlock(s, b);                           // what decay left loose is down before the first blow
					Random r(hashOf((uint64_t)seed, (uint64_t)col->panel, (uint64_t)tool));
					int blows = 0; size_t fell = 0;
					while (blows < 400 && !fell)
					{
						Outcome o;
						s.strike(col->panel, r.range(8, 40), r.range(90, 140), blows % 2 == 1, tool, 0, 1.9, 1000 + blows, none, o);      // 1.9: a heavy blow
						++blows;
						for (int round = 0; round < 12; ++round)
						{
							Outcome f; s.settle(mine, f);
							for (const Piece& q : f.pieces) if (q.panel != col->panel) ++fell;
							if (f.pieces.empty() && !f.gone) break;
						}
					}
					check(!fell || blows >= 8, "a column gives under a few blows", seed, at + ": after " + std::to_string(blows));
					if (tool == Tool::Pickaxe) check(fell > 0, "a column that a pickaxe cannot get through", seed, at);
					columnBlows[tool == Tool::Pickaxe][0] = std::min(columnBlows[tool == Tool::Pickaxe][0], fell ? blows : 999);
					columnBlows[tool == Tool::Pickaxe][1] = std::max(columnBlows[tool == Tool::Pickaxe][1], fell ? blows : 999);
				}
			}
			// A beam the same: struck from the side in one place, it is not cut by a blow or two.
			for (const char what : { 'l', 'x' })
			{
				const Part* beam = nullptr;
				for (const Part& p : parts) if (p.what == what && p.level == 1) { beam = &p; if (p.i > 0 && p.i < nx) break; }
				if (!beam) continue;
				const Network none = [](const float*, float*) { return false; };
				std::vector<int> mine; for (int k = b.firstPanel; k < b.firstPanel + b.numPanels; ++k) mine.push_back(k);
				Structure s = whole;
				settleBlock(s, b);
				const Panel& P = plan.panels[beam->panel];
				Random r(hashOf((uint64_t)seed, (uint64_t)beam->panel));
				const int before = s.slabs[beam->panel].solids;
				int blows = 0; bool cut = false;
				while (blows < 400 && !cut)
				{
					Outcome o;
					s.strike(beam->panel, 0.5 * P.width + r.range(-14, 14), r.range(6, P.height - 6), blows % 2 == 1, Tool::Pickaxe, 0, 1.9, 3000 + blows, none, o);
					++blows;
					for (int round = 0; round < 12; ++round) { Outcome f; s.settle(mine, f); if (f.pieces.empty() && !f.gone) break; }
					cut = s.slabs[beam->panel].solids < 0.5 * before;
				}
				// Four is the least there can be: a hard blow takes a bowl half as deep as the beam out of one of its two halves.
				check(blows >= 4, "a beam is cut by fewer than four blows", seed, at + ": after " + std::to_string(blows));
				check(cut, "a beam that a pickaxe cannot get through", seed, at);
				beamBlows[0] = std::min(beamBlows[0], cut ? blows : 999); beamBlows[1] = std::max(beamBlows[1], cut ? blows : 999);
			}
			// Without one beam.
			for (const char what : { 'l', 'x' })
			{
				const Part* cut = nullptr;
				for (const Part& p : parts) if (p.what == what && p.level == 1) { cut = &p; if (p.i > 0 && p.i < nx) break; }
				if (!cut) continue;
				Structure s = whole;
				take(s, cut->panel);
				settleBlock(s, b);
				for (const Part& p : parts)
				{
					if (p.what != 's') continue;
					const bool mine = what == 'x' && p.level == cut->level && p.j == cut->j && (p.i == cut->i || p.i == cut->i - 1);
					check(mine ? left(s, p) < 0.1 * whole0(p) : left(s, p) > 0.9 * whole0(p), mine ? "a slab stays up on one beam" : what == 'l' ? "a slab falls with a beam that runs along it" : "a slab falls that the beam did not carry", seed, at);
				}
			}
			// Without all its columns on the ground.
			{
				Structure s = whole;
				for (const Part& p : parts) if (p.what == 'c' && p.level == 1) take(s, p.panel);
				int pieces = 0;
				const double step = settleBlock(s, b, &pieces);
				size_t up = 0, was = 0;
				for (const Part& p : parts) if (p.what != 'w' && !(p.what == 'c' && p.level == 1)) { up += left(s, p); was += whole0(p); }
				check(up < 0.01 * was, "part of the frame stays up without the columns on the ground", seed, at + ": " + std::to_string(100 * up / std::max<size_t>(1, was)) + " %");
				// Of all that was above the ground floor's walls, which stand on the foundation by themselves.
				size_t all = 0, stays = 0;
				for (int k = b.firstPanel; k < b.firstPanel + b.numPanels; ++k) if (whereOf(b, plan.panels[k]).z0 > 280) { all += whole.slabs[k].solids; stays += s.slabs[k].solids; }
				check(stays < 0.02 * all, "something stays up without the columns on the ground", seed, at + ": " + std::to_string(100 * stays / std::max<size_t>(1, all)) + " %");
				printf("   block %d without its ground columns: %d pieces, longest step %.0f ms, %.1f %% of what was above them is left\n", which, pieces, step, 100.0 * stays / std::max<size_t>(1, all));
			}
		}

		// Can one walk to every floor and out onto the roof?
		for (size_t k = 0; k < plan.buildings.size(); ++k)
		{
			std::vector<double> floors; double roof = 0;
			climb(plan, plan.buildings[k], floors, roof);
			std::string shares;
			for (const double f : floors) { shares += " " + std::to_string((int)std::lround(100 * f)); leastFloor = std::min(leastFloor, f); check(f > 0.55, "an upper floor that cannot be walked to", seed, "block " + std::to_string(k) + ": " + std::to_string((int)(100 * f)) + " %"); }
			leastRoof = std::min(leastRoof, roof);
			check(roof > 0.5, "the roof cannot be walked onto", seed, "block " + std::to_string(k) + ": " + std::to_string((int)(100 * roof)) + " %");
			if (list) printf("   block %d: floors reached%s %%, roof %.0f %%\n", (int)k, shares.c_str(), 100 * roof);
		}
	}
	const auto blows = [](int n) { return n >= 999 ? std::string("never") : std::to_string(n); };
	printf("the door farthest from a street or the plaza: %.0f cm\n", farthestDoor);
	printf("heavy blows until a ground column gives: hammer %s to %s, pickaxe %s to %s; until a beam is cut, pickaxe: %s to %s\n", blows(columnBlows[0][0]).c_str(), blows(columnBlows[0][1]).c_str(), blows(columnBlows[1][0]).c_str(), blows(columnBlows[1][1]).c_str(), blows(beamBlows[0]).c_str(), blows(beamBlows[1]).c_str());
	printf("%d parks: at most %d panels; slowest plan %.0f ms, structure %.0f ms, settling step %.0f ms; most pieces from one column %d; least of a floor walked %.0f %%, of a roof %.0f %%\n",
		n, mostPanels, slowPlan, slowMake, slowStep, mostPieces, 100 * leastFloor, 100 * leastRoof);
	printf(bad ? "%d BAD\n" : "all good\n", bad);
	return bad ? 1 : 0;
}
