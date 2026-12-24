// Checks every material without the engine: each as the walls, roofs and floors it is used for, under all three tools.
//   g++ -std=c++17 -O2 -I../Source/Village/Public material_test.cpp ../Source/Village/Private/VillagePlan.cpp ../Source/Village/Private/VillageBreak.cpp -o material_test
//   material_test            all materials, with the rule that stands in when there is no network
//   material_test table      what the breaking code knows of each material, for tests/test_materials.py
//   material_test pipe       with a network at the other end: writes 'Q' and its question, reads the answer; lines of text go out as 'T', their length and themselves
// tests/test_materials.py compiles it and answers with the trained network (models/village/panel.pt).
#include "VillageBreak.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace village;

static const char* Names[NumMaterials] = { "OldBrick", "RedBrick", "Ashlar", "ClayPlaster", "GreyPlaster", "ClayTile", "SlateTile", "Cobble", "FloorPlanks", "PaintedPlanks", "Pine",
	"RottenWood", "Trail", "Soil", "DryGrass", "Rock", "MossyStone", "MossyAshlar", "FieldStone", "GreyStone", "MossyBrick", "WhiteBrick",
	// the stuffs of the other kinds of places
	"Concrete", "StainedConcrete", "PaintedConcrete", "Asphalt", "Paving", "WarmPlaster", "Carpet", "Linoleum", "Terrazzo", "FloorTile", "Laminate",
	"Veneer", "GreyVeneer", "Leather", "SheetMetal", "CorrugatedIron", "RustyMetal", "Glass" };
static const char* Families[] = { "brick", "stone", "plaster", "tile", "wood", "rotten", "earth" };
static const char* Tools[] = { "hammer", "pickaxe", "axe" };

static bool piped = false;
static void say(const char* format, ...)
{
	char line[1000];
	va_list a; va_start(a, format); const int n = std::min((int)sizeof line - 1, vsnprintf(line, sizeof line, format, a)); va_end(a);
	if (piped) { fputc('T', stdout); fwrite(&n, 4, 1, stdout); fwrite(line, 1, n, stdout); fflush(stdout); }
	else puts(line);
}
static int failures = 0, current = 0;
static std::set<std::string> said;                                   // each problem of a material once
static void check(bool ok, const char* what, double a = 0, double b = 0)
{
	if (ok) return;
	++failures;
	if (said.insert(std::string(Names[current]) + what).second) say("BAD %s: %s (%g, %g)", Names[current], what, a, b);
}

/** Something built of the material: panel `at` is the one that is struck. */
struct Build { const char* name; std::vector<Panel> panels; int at; };

static bool woody(Family f) { return f == Family::Wood || f == Family::Rotten; }
static bool metal(Material m) { return m == SheetMetal || m == CorrugatedIron || m == RustyMetal; }
static Panel upright(double x, double y, double width, double height, double thick, Material of)
{
	Panel p; p.origin = { x, y, 0 }; p.U = { 1, 0, 0 }; p.V = { 0, 0, 1 }; p.N = { 0, -1, 0 };
	p.width = width; p.height = height; p.thick = thick; p.front = p.back = p.core = of; p.grounded = true;
	return p;
}
static std::vector<Build> buildsOf(Material m)
{
	const Family f = stuffOf(m).family;
	std::vector<Build> out;
	if (metal(m))
	{                                                                // a sheet, and the side of a cabinet: nothing is plastered with it
		out.push_back({ "sheet", { upright(0, 0, 400, 280, 8, m) }, 0 });
		return out;
	}
	Panel wall = upright(0, 0, 400, 280, woody(f) ? 8 : f == Family::Plaster ? 32 : 36, m);
	wall.grainAlongU = 0;
	if (f == Family::Plaster) { wall.back = GreyPlaster; wall.core = OldBrick; }
	if (m == Ashlar || m == MossyAshlar) wall.core = Rock;
	if (m == PaintedPlanks) wall.core = Pine;
	out.push_back({ "wall", { wall }, 0 });
	if (f == Family::Tile)
	{                                                                // a roof on a low wall and a high one
		Panel roof; roof.kind = Kind::Roof; roof.origin = { -20, -30, 101 }; roof.U = { 1, 0, 0 }; roof.V = { 0, 0.8944, 0.4472 }; roof.N = { 0, -0.4472, 0.8944 };
		roof.width = 340; roof.height = 330; roof.thick = 16; roof.front = roof.core = m; roof.back = FloorPlanks;
		out.push_back({ "roof", { roof, upright(0, 0, 300, 100, 24, OldBrick), upright(0, 216, 300, 208, 24, OldBrick) }, 0 });
	}
	if (woody(f) || f == Family::Earth || m == Cobble)
	{
		Panel floor; floor.kind = Kind::Floor; floor.origin = { 0, 0, 0 }; floor.U = { 1, 0, 0 }; floor.V = { 0, 1, 0 }; floor.N = { 0, 0, 1 };
		floor.width = 360; floor.height = 300; floor.thick = woody(f) ? 6 : 12; floor.front = floor.back = floor.core = m; floor.grounded = true;
		out.push_back({ "floor on the ground", { floor }, 0 });
	}
	if (woody(f))
	{                                                                // boards on two walls: they hang between them
		Panel floor = out.back().panels[0]; floor.origin.z = 200; floor.grounded = false; floor.grainAlongU = 0;
		out.push_back({ "floor over a room", { floor, upright(0, 0, 360, 194, 24, OldBrick), upright(0, 276, 360, 194, 24, OldBrick) }, 0 });
	}
	return out;
}

struct Standing { Plan plan; Structure s; };
static std::unique_ptr<Standing> stand(const Build& b, uint64_t seed)
{
	auto t = std::make_unique<Standing>();
	t->plan.makeOf(seed, b.panels, true, 0);
	t->s.make(t->plan);
	return t;
}
/** What falls until nothing more does.  Gives the number of cells. */
static int settle(Standing& t, std::vector<Piece>* pieces = nullptr)
{
	std::vector<int> all;
	for (int k = 0; k < (int)t.plan.panels.size(); ++k) all.push_back(k);
	int gone = 0;
	for (int round = 0; round < 15; ++round)
	{
		Outcome o; t.s.settle(all, o);
		if (o.pieces.empty() && !o.gone) return gone;
		gone += o.gone;
		if (pieces) for (Piece& p : o.pieces) pieces->push_back(p);
	}
	check(false, "it never stops falling", gone);
	return gone;
}

/** What a break through the middle of it shows: a material, or the inside of sandstone, that of brick or that of the oldest stones,
 *  which have numbers of their own (ShownSandstone and the two after it; SKIN in unreal/setup_village.py). */
static int insideOf(const Panel& p)
{
	const Material m = p.core;
	if (m == Rock) return p.front == Ashlar || p.front == MossyAshlar ? ShownSandstone : m;
	return m == RedBrick || m == WhiteBrick || m == MossyBrick ? ShownClay : m == OldBrick || m == MossyStone || m == GreyStone || m == FieldStone ? ShownGreyStone : m;
}

/** The surface of a slab: whole, of the right stuff, and its texture as large as the material's. */
static void checkMesh(const Slab& s, bool fresh)
{
	Mesh m; s.mesh({ 0, 0, 0 }, false, m);
	const Panel& p = *s.panel;
	if (s.solids) check(!m.indices.empty() && m.indices.size() % 3 == 0, "a slab without a surface", s.solids, (double)m.indices.size());
	for (const uint32_t i : m.indices) if (i >= m.vertices.size()) { check(false, "a triangle without its corners"); return; }
	const int core = insideOf(p);
	int inside = 0;
	for (const Vertex& v : m.vertices)
	{
		if (!std::isfinite(v.x + v.y + v.z + v.nx + v.ny + v.nz + v.s + v.t)) { check(false, "a corner that is not a number"); return; }
		const double n = std::sqrt((double)v.nx * v.nx + (double)v.ny * v.ny + (double)v.nz * v.nz);
		check(std::fabs(n - 1) < 0.02, "a normal of the wrong length", n);
		check(v.material == p.front || v.material == p.back || v.material == core || (v.material == p.core && s.layered(false)), "a surface of something else", v.material);
		inside += v.broken && v.material == core;
	}
	if (fresh) check(inside > 0, "a break that does not show the inside");
	const double tile = stuffOf(p.front).tile;
	double worst = 0; int seen = 0;
	for (size_t k = 0; k + 2 < m.indices.size(); k += 3)
	{
		const Vertex &a = m.vertices[m.indices[k]], &b = m.vertices[m.indices[k + 1]];
		if (a.material != p.front || a.broken || b.broken || a.nx * p.N.x + a.ny * p.N.y + a.nz * p.N.z < 0.99f) continue;
		const double far = std::hypot(std::hypot((double)a.x - b.x, (double)a.y - b.y), (double)a.z - b.z), turns = std::hypot((double)a.s - b.s, (double)a.t - b.t);
		if (far < 20) continue;
		worst = std::max(worst, std::fabs(turns * tile / far - 1)); ++seen;
	}
	if (seen) check(worst < 0.03, "a texture of the wrong size", worst, tile);
}

/** Cells whose plaster or tiles are gone. */
static int barePart(const Slab& s) { int n = 0; for (const uint8_t c : s.cell) n += (c & Slab::Solid) && (c & Slab::BareFront); return n; }
static uint64_t printOf(const Structure& s) { uint64_t h = 7; for (const Slab& q : s.slabs) for (const uint8_t c : q.cell) h = hashOf(h, c); return h; }

int main(int argc, char** argv)
{
	if (argc > 1 && !strcmp(argv[1], "table"))
	{
		for (int m = 0; m < NumMaterials; ++m) { const Stuff& s = stuffOf((Material)m); printf("%d %s %s %g %d %d %.9f %d %g\n", m, Names[m], Families[(int)s.family], s.tile, s.across, s.down, s.bond, (int)s.upright, s.vary); }
		return 0;
	}
	Network net;
	if (argc > 1 && !strcmp(argv[1], "pipe"))
	{
#ifdef _WIN32
		_setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY);
#endif
		piped = true;
		net = [](const float* in, float* out)
		{
			fputc('Q', stdout); fwrite(in, 4, Channels * Patch * Patch, stdout); fflush(stdout);
			return fread(out, 4, 3 * Patch * Patch, stdin) == (size_t)(3 * Patch * Patch);
		};
	}
	constexpr int Places = 4;
	const auto verdict = [&]
	{
		const auto first = said.lower_bound(Names[current]);
		return first == said.end() || first->compare(0, strlen(Names[current]), Names[current]) ? "good" : "FAILED";
	};
	for (current = 0; current < NumMaterials; ++current)
	{
		const Material m = (Material)current;
		const Stuff& stuff = stuffOf(m);
		std::string line;
		if (m == Glass)
		{
			// A pane does not chip: a tap leaves it whole, any firm blow takes all of it, in shards.
			const Build b{ "pane", { upright(0, 0, 160, 120, 4, Glass) }, 0 };
			{
				auto t = stand(b, 11);
				check(settle(*t) == 0, "it falls before anybody strikes it");
				checkMesh(t->s.slabs[0], false);
			}
			int shards = 0;
			for (int tool = 0; tool < 3; ++tool)
			{
				auto t = stand(b, 100 + tool);
				Slab& s = t->s.slabs[0];
				const int before = s.solids;
				Outcome tap, blow;
				t->s.strike(0, 60, 70, false, (Tool)tool, 0.4, 0.15, 900, net, tap);
				check(s.solids == before && tap.pieces.empty(), "a light tap breaks a pane", before - s.solids);
				t->s.strike(0, 60, 70, tool == 1, (Tool)tool, 0.4, 1.0, 901, net, blow);
				check(s.solids == 0, "a firm blow leaves glass in its frame", s.solids);
				check(blow.gone == before, "cells that left it and cells counted", before, blow.gone);
				check(blow.pieces.size() >= 3 && blow.pieces.size() <= 14, "a pane does not break into a handful of shards", (double)blow.pieces.size());
				int cells = 0;
				for (const Piece& q : blow.pieces) { cells += q.slab->solids; checkMesh(*q.slab, true); check(q.speed > 0, "a shard that is not thrown"); }
				check(cells > 0.8 * before && cells <= before, "shards that are not the pane", cells, before);
				shards += (int)blow.pieces.size();
			}
			{
				uint64_t prints[2];
				for (uint64_t& h : prints) { auto t = stand(b, 5); Outcome o; t->s.strike(0, 80, 60, false, Tool::Hammer, 0.4, 1.8, 3, net, o); h = hashOf(printOf(t->s), o.pieces.size(), o.pieces.empty() ? 0 : (uint64_t)o.pieces[0].slab->solids); }
				check(prints[0] == prints[1], "the same blow does something else the second time");
			}
			say("%s %s (%s); pane: a tap leaves it whole, a firm blow takes all of it, in %.0f shards", verdict(), Names[current], Families[(int)stuff.family], shards / 3.0);
			continue;
		}
		for (const Build& b : buildsOf(m))
		{
			const Panel& P = b.panels[b.at];
			const Material bulk = P.core == Rock ? P.front : P.core;
			const Stuff& inner = stuffOf(bulk);
			const bool layered = P.kind == Kind::Roof || (P.kind == Kind::Wall && stuffOf(P.front).family == Family::Plaster && P.front != P.core);
			int best = 0, worst = 0;
			for (int t = 1; t < 3; ++t) { if (Structure::grip((Tool)t, inner.family) > Structure::grip((Tool)best, inner.family)) best = t; if (Structure::grip((Tool)t, inner.family) < Structure::grip((Tool)worst, inner.family)) worst = t; }
			{
				auto t = stand(b, 11 + current);
				check(settle(*t) == 0, "it falls before anybody strikes it");
				checkMesh(t->s.slabs[b.at], false);
			}
			double taken[3] = {}, soft = 0; int broke[3] = {}, bared = 0, pieces = 0;
			double onJoint = 0, joints = 0, borders = 0, broken = 0, along = 0, across = 0;
			for (int place = 0; place < Places; ++place)
				for (int tool = 0; tool < 3; ++tool)
				{
					auto t = stand(b, 100 + place);
					Slab& s = t->s.slabs[b.at];
					const double u = P.width * (0.3 + 0.08 * place), v = P.height * (0.62 - 0.05 * place);
					const int before = s.solids, bareBefore = barePart(s);
					std::vector<Piece> off;
					for (int blow = 0; blow < 3; ++blow)
					{
						Outcome o;
						const int had = s.solids;
						t->s.strike(b.at, u + 9 * blow, v - 7 * blow, false, (Tool)tool, 0.4, 1.8, 900 + 10 * place + blow, net, o);
						check(had - s.solids == o.gone, "cells that left it and cells counted", had - s.solids, o.gone);
						for (Piece& q : o.pieces) off.push_back(q);
					}
					settle(*t, &off);
					int half = 0;
					for (const uint8_t c : s.cell) half += (c & Slab::Solid) && (c & (Slab::HalfFront | Slab::HalfBack));
					taken[tool] += before - s.solids + 0.5 * half;
					broke[tool] += !off.empty() || before != s.solids;
					bared += barePart(s) > bareBefore; pieces += (int)off.size();
					checkMesh(s, before != s.solids);
					for (const Piece& q : off) if (q.slab->solids > 1) checkMesh(*q.slab, true);
					if (tool != best) continue;
					// Do the breaks run along the joints?
					for (int j = 0; j + 1 < s.h; ++j) for (int i = 0; i + 1 < s.w; ++i) for (const bool up : { false, true })
					{
						const int a = i + !up, c = j + up;
						if (!s.shape(i, j) || !s.shape(a, c)) continue;
						const bool joint = s.unitOf(i, j) != s.unitOf(a, c);
						++borders; joints += joint;
						if (s.solid(i, j) != s.solid(a, c)) { ++broken; onJoint += joint; }
					}
					// Are the pieces longer along the grain?
					for (const Piece& q : off)
					{
						int i0 = 9999, i1 = -1, j0 = 9999, j1 = -1;
						for (int j = 0; j < q.slab->h; ++j) for (int i = 0; i < q.slab->w; ++i) if (q.slab->solid(i, j)) { i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j); }
						if (q.slab->solids < 4) continue;
						const bool lies = P.grainAlongU > 0.5;
						along += lies ? i1 - i0 + 1 : j1 - j0 + 1; across += lies ? j1 - j0 + 1 : i1 - i0 + 1;
					}
				}
			// It breaks, and the tool that is made for it does more than the one that is not.
			check(broke[best] >= Places - 1, "three heavy blows with the right tool leave it whole", broke[best], Places);
			check(taken[best] > taken[worst], "the wrong tool does more than the right one", taken[best], taken[worst]);
			if (inner.family == Family::Wood) check(taken[2] > taken[0] && taken[2] > taken[1], "an axe is not the best tool for wood", taken[2], std::max(taken[0], taken[1]));
			else if (inner.family != Family::Rotten) check(taken[2] < taken[0] && taken[2] < taken[1], "an axe breaks this better than a hammer or a pickaxe", taken[2], std::min(taken[0], taken[1]));
			if (inner.family == Family::Stone && (inner.across || inner.down)) check(taken[1] > 1.05 * taken[0], "a pickaxe is not the best tool for stone", taken[1], taken[0]);
			check(pieces > 0, "no loose pieces come off");
			// A light tap does less than a heavy blow.
			for (int place = 0; place < Places; ++place)
			{
				auto t = stand(b, 100 + place);
				Slab& s = t->s.slabs[b.at];
				const int before = s.solids; Outcome o;
				t->s.strike(b.at, P.width * (0.3 + 0.08 * place), P.height * (0.62 - 0.05 * place), false, (Tool)best, 0.4, 0.15, 900 + place, net, o);
				soft += before - s.solids;
			}
			check(soft < 0.5 * taken[best], "a light tap breaks as much as heavy blows", soft, taken[best]);
			// The same blow does the same thing.
			{
				uint64_t prints[2];
				for (uint64_t& h : prints) { auto t = stand(b, 5); Outcome o; t->s.strike(b.at, 0.5 * P.width, 0.5 * P.height, false, (Tool)best, 0.4, 1.8, 3, net, o); settle(*t); h = printOf(t->s); }
				check(prints[0] == prints[1], "the same blow does something else the second time");
			}
			const double share = broken ? onJoint / broken : 0, chance = borders ? joints / borders : 0, grain = across ? along / across : 0;
			const bool units = inner.across || inner.down;
			if (units && (inner.family == Family::Brick || inner.family == Family::Stone || inner.family == Family::Tile)) check(share > 1.5 * chance, "breaks do not follow the joints", share, chance);
			if (inner.family == Family::Wood) check(grain > 1.5, "splinters are not longer along the grain", grain);
			std::string tap;
			if (layered)
			{
				check(bared > 0, "its face does not come off");
				auto t = stand(b, 6); Slab& s = t->s.slabs[b.at]; const int before = s.solids; Outcome o;
				const int bareBefore = barePart(s);
				t->s.strike(b.at, 0.5 * P.width, 0.5 * P.height, false, (Tool)0, 0, 0.2, 3, net, o);
				const int bare = barePart(s) - bareBefore;
				if (P.kind == Kind::Wall) check(bare > 60 && bare > 1.5 * (before - s.solids) && s.solids > 0.97 * before, "a light tap does not take the plaster alone", bare, before - s.solids);
				char part[80]; snprintf(part, sizeof part, ", a light tap bares %d and breaks %d", bare, before - s.solids); tap = part;
				Mesh mesh; s.mesh({ 0, 0, 0 }, false, mesh);
				const Material under = P.kind == Kind::Roof ? P.back : P.core; int shown = 0;
				for (const Vertex& q : mesh.vertices) shown += q.material == under && q.nx * P.N.x + q.ny * P.N.y + q.nz * P.N.z > 0.9;
				check(shown > 0, "what is under its face does not show", shown);
			}
			// Without its foot it comes down.
			if (P.kind == Kind::Wall)
			{
				auto t = stand(b, 8); Slab& s = t->s.slabs[b.at];
				for (int j = 0; j < 4; ++j) for (int i = 0; i < s.w; ++i) { uint8_t& c = s.cell[(size_t)j * s.w + i]; if (c & Slab::Solid) { c &= (uint8_t)~Slab::Solid; --s.solids; } }
				s.touched = true;
				settle(*t);
				check(s.solids == 0, "a wall without its foot hangs in the air", s.solids);
			}
			char part[300];
			snprintf(part, sizeof part, "; %s: %s %.0f %s %.0f %s %.0f cells", b.name, Tools[0], taken[0] / Places, Tools[1], taken[1] / Places, Tools[2], taken[2] / Places);
			line += part + tap;
			if (units) { snprintf(part, sizeof part, ", %.0f%% of its breaks in joints (%.0f%% by chance)", 100 * share, 100 * chance); line += part; }
			if (inner.family == Family::Wood || inner.family == Family::Rotten) { snprintf(part, sizeof part, ", pieces %.1f times as long as wide", grain); line += part; }
		}
		say("%s %s (%s)%s", verdict(), Names[current], Families[(int)stuff.family], line.c_str());
	}
	say("END %d problems", failures);
	return failures != 0;
}
