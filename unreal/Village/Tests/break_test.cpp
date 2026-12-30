// Checks how slabs break, without the engine.
//   cl /std:c++17 /O2 /EHsc /I..\Source\Village\Public break_test.cpp ..\Source\Village\Private\VillagePlan.cpp ..\Source\Village\Private\VillageBreak.cpp
//   break_test               random blows all over a few villages: outlines, surfaces and cells must add up
//   break_test seed 3        the same for one village, so that several can run at once
//   break_test show out.txt  nine walls, roofs and floors, each under the three tools, with their pieces, for Tests/break_view.py
#include "VillageBreak.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

using namespace village;

static int failures = 0;
static void check(bool ok, const char* what, double a = 0, double b = 0)
{
	if (!ok) { ++failures; if (failures < 30) printf("  %s (%g, %g)\n", what, a, b); }
}
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Seen { double front = 0, back = 0; };
static double area(const Mesh& m, const V3& n)
{
	double a = 0;
	for (size_t k = 0; k + 2 < m.indices.size(); k += 3)
	{
		const Vertex &p = m.vertices[m.indices[k]], &q = m.vertices[m.indices[k + 1]], &r = m.vertices[m.indices[k + 2]];
		if (p.nx * n.x + p.ny * n.y + p.nz * n.z < 0.999 || p.spare == 255) continue;
		const V3 u{ q.x - p.x, q.y - p.y, q.z - p.z }, v{ r.x - p.x, r.y - p.y, r.z - p.z };
		a += 0.5 * u.cross(v).dot(n) * (WindingOut ? -1 : 1);
	}
	return a;
}

/** Triangles that would be seen from behind: turned against their own normal. */
static int wrongWay(const Mesh& m)
{
	int n = 0;
	for (size_t k = 0; k + 2 < m.indices.size(); k += 3)
	{
		const Vertex &p = m.vertices[m.indices[k]], &q = m.vertices[m.indices[k + 1]], &r = m.vertices[m.indices[k + 2]];
		const V3 c = V3{ q.x - p.x, q.y - p.y, q.z - p.z }.cross({ r.x - p.x, r.y - p.y, r.z - p.z });
		n += c.length() > 0.05 && c.unit().dot({ p.nx, p.ny, p.nz }) * (WindingOut ? -1 : 1) < 0;
	}
	return n;
}

/** The stones that stand out of a slab: turned the right way, over cells that are there, and never far from its faces. */
static void checkRaised(const Slab& s, const Mesh& m)
{
	const Panel& p = *s.panel;
	check(wrongWay(m) * 200 <= (int)m.indices.size() / 3, "raised triangles turned the wrong way", wrongWay(m), (double)m.indices.size() / 3);
	int astray = 0, far = 0;
	for (const Vertex& v : m.vertices)
	{
		if (!std::isfinite(v.x + v.y + v.z + v.nx + v.s)) { check(false, "a raised vertex that is not a number"); break; }
		const V3 d = V3{ v.x, v.y, v.z } - p.origin;
		const double u = d.dot(p.U), w = d.dot(p.V), t = -d.dot(p.N);
		bool there = false;
		for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) there |= s.solid((int)std::floor(u / Cell + 0.6 * i), (int)std::floor(w / Cell + 0.6 * j));
		astray += !there;
		far += t < -7 || t > p.thick + 7;
	}
	check(!astray, "raised vertices where nothing is", astray, (double)m.vertices.size());
	check(!far, "raised vertices far from the face", far, (double)m.vertices.size());
}

/** Out of doors: a rail hangs on its posts.  Take one post after the other away and see what is still up. */
static void checkFences(const Plan& plan, Structure& s)
{
	int rails = 0, up = 0, posts = 0, floors = 0;
	const auto standing = [&](int p) { return s.slabs[p].solids > 0; };
	for (size_t k = 0; k < plan.panels.size(); ++k)
	{
		const Panel& p = plan.panels[k];
		if (p.kind != Kind::Fence || p.building >= 0 || p.grounded || !standing((int)k)) continue;
		for (int round = 0; round < 6; ++round) { Outcome o; s.settle({ (int)k }, o); if (!o.gone) break; }
		if (!standing((int)k)) continue;
		++rails;
		std::vector<int> on;
		for (const Contact& c : plan.contacts) if (c.held == (int)k) on.push_back(c.by);
		check(on.size() == 2, "a rail that does not lie on two posts", (double)on.size(), p.width);
		for (const int q : on)
		{
			if (!standing(q)) continue;
			Slab& post = s.slabs[q];
			for (uint8_t& c : post.cell) c &= ~Slab::Solid;
			post.solids = 0; post.touched = true; ++posts;
			for (int round = 0; round < 6; ++round) { Outcome o; s.settle({ q }, o); if (!o.gone) break; }
		}
		if (standing((int)k) && ++up == 1)
		{
			const Slab& q = s.slabs[k];
			printf("  rail %d: %.0f by %.0f, %d of %d cells, touched %d, held by", (int)k, p.width, p.height, q.solids, q.w * q.h, q.touched);
			for (const int o : on) printf(" %d (%d cells)", o, s.slabs[o].solids);
			Outcome o; s.settle({ (int)k }, o); printf("; asked alone %d fall\n", o.gone);
		}
	}
	check(!up, "rails that hang in the air", up, rails);
	// A floor on the ground breaks, and what is under it does not.
	int under = 0;
	for (size_t k = 0; k < plan.panels.size(); ++k)
	{
		const Panel& p = plan.panels[k];
		if (p.kind != Kind::Floor || !p.grounded || !standing((int)k)) continue;
		Outcome o;
		const int before = s.slabs[k].solids;
		for (int blow = 0; blow < 25 && s.slabs[k].solids == before; ++blow) s.strike((int)k, 0.5 * p.width, 0.5 * p.height, false, Tool::Pickaxe, 0.3, 1.3, k * 10 + blow, nullptr, o);
		if (p.fixed) { under += s.slabs[k].solids != before; continue; }
		++floors;
		check(s.slabs[k].solids < before, "a floor that does not break", (double)p.front);
		if (s.slabs[k].solids == before) printf("  floor %d of house %d, %.0f by %.0f, %d of %d cells, its middle there: %d\n", (int)k, p.building, p.width, p.height, before, s.slabs[k].w * s.slabs[k].h, (int)s.slabs[k].solid((int)(0.5 * p.width / Cell), (int)(0.5 * p.height / Cell)));
		Outcome after; s.settle({ (int)k }, after);
		check(after.gone == 0, "a floor on the ground that falls", after.gone);
	}
	check(!under, "earth that broke", under);
	printf("  %d rails, all down after %d posts were taken away; %d ground floors broken\n", rails, posts, floors);
}

int main(int argc, char** argv)
{
	if (argc > 2 && !strcmp(argv[1], "show"))
	{
		// The network runs in Python here: every question goes to a file, and the answers come from the last run's.
		FILE* f = fopen(argv[2], "w");
		std::vector<float> answers;
		if (FILE* a = argc > 3 ? fopen(argv[3], "rb") : nullptr) { float x[3072]; size_t n; while ((n = fread(x, 4, 3072, a)) > 0) answers.insert(answers.end(), x, x + n); fclose(a); }
		FILE* asked = fopen("asked.bin", "wb"); size_t question = 0;
		const Network net = [&](const float* in, float* out) {
			fwrite(in, 4, Channels * Patch * Patch, asked);
			const size_t n = 3 * Patch * Patch, at = n * question++;
			if (at + n > answers.size()) return false;
			std::copy(answers.begin() + at, answers.begin() + at + n, out); return true; };
		Joints joints; joints.make(7);
		static const struct { const char* name; Kind kind; Material front, back, core; double thick, grain; } Cases[] = {
			{ "old brick", Kind::Wall, OldBrick, GreyPlaster, OldBrick, 32, 1 }, { "red brick", Kind::Wall, RedBrick, GreyPlaster, RedBrick, 32, 1 },
			{ "cut stone", Kind::Wall, Ashlar, Ashlar, Rock, 44, 1 }, { "plaster on brick", Kind::Wall, ClayPlaster, GreyPlaster, OldBrick, 32, 1 },
			{ "clay tiles", Kind::Roof, ClayTile, FloorPlanks, ClayTile, 16, 0 }, { "slate", Kind::Roof, SlateTile, FloorPlanks, SlateTile, 16, 0 },
			{ "planks", Kind::Floor, FloorPlanks, FloorPlanks, Pine, 6, 1 }, { "pine", Kind::Floor, Pine, Pine, Pine, 6, 1 }, { "rotten wood", Kind::Wall, RottenWood, RottenWood, RottenWood, 8, 0 } };
		for (const auto& c : Cases)
			for (int t = 0; t < 3; ++t)
			{
				Plan plan; plan.seed = 7;
				Panel p; p.kind = c.kind; p.U = { 1, 0, 0 }; p.V = { 0, 0, 1 }; p.N = { 0, -1, 0 }; p.width = 320; p.height = 280; p.thick = c.thick; p.front = c.front; p.back = c.back; p.core = c.core;
				p.grainAlongU = c.grain; p.grounded = true; p.salt = 1234 + t;
				plan.panels.push_back(p);
				Structure s; s.make(plan);
				Outcome out;
				static const Tool Tools[] = { Tool::Hammer, Tool::Pickaxe, Tool::Axe };
				for (int blow = 0; blow < 2; ++blow) s.strike(0, 150 + 34 * blow, 150 - 12 * blow, false, Tools[t], 0.3, 1.4, 99 + t + 10 * blow, net, out);
				Mesh wall; s.slabs[0].mesh({ 0, 0, 0 }, false, wall);
				const auto write = [&](const Mesh& m, double dx, double dz) {
					if (m.vertices.empty()) return;
					fprintf(f, "mesh %d %d\n", (int)m.vertices.size(), (int)m.indices.size());
					for (const Vertex& v : m.vertices) fprintf(f, "%.2f %.2f %.2f %.3f %.3f %.3f %.4f %.4f %d %d %d\n", v.x + dx, v.y, v.z + dz, v.nx, v.ny, v.nz, v.s, v.t, v.material, v.broken, v.spare);
					for (uint32_t i : m.indices) fprintf(f, "%u ", i);
					fprintf(f, "\n"); };
				fprintf(f, "case %s / %s: %d pieces, %d crumbs\n", c.name, t == 0 ? "hammer" : t == 1 ? "pickaxe" : "axe", (int)out.pieces.size(), (int)out.crumbs.size());
				write(wall, 0, 0);
				for (const Piece& q : out.pieces)
				{                                                            // pieces drawn apart from one another, beside the wall
					Mesh m; q.slab->mesh({ 0, 0, 0 }, false, m);
					write(m, 245 + (q.middle.x - 160) * 0.6, (q.middle.y - 150) * 0.6);
				}
				fprintf(f, "end\n");
			}
		fclose(f); fclose(asked);
		return 0;
	}
	// A wall over a gap: what is held on one side only falls, a narrow gap between two sides stays.
	for (const Kind kind : { Kind::Garden, Kind::Wall })
		for (const bool open : { true, false })
		{
			Plan plan; plan.seed = 5;
			Panel p; p.kind = kind; p.U = { 1, 0, 0 }; p.V = { 0, 0, 1 }; p.N = { 0, -1, 0 }; p.width = 600; p.height = 160; p.thick = 40; p.front = p.back = p.core = OldBrick;
			p.grainAlongU = 1; p.grounded = true; p.salt = 77;
			plan.panels.push_back(p);
			Structure s; s.make(plan);
			Slab& b = s.slabs[0];
			const int from = 30, to = open ? b.w : from + (kind == Kind::Garden ? 14 : 40);
			for (int j = 0; j < 20; ++j) for (int i = from; i < to; ++i) { b.cell[(size_t)j * b.w + i] &= ~Slab::Solid; --b.solids; }
			b.touched = true;
			const int before = b.solids; int rounds = 0;
			for (; rounds < 9; ++rounds) { Outcome o; s.settle({ 0 }, o); if (o.pieces.empty() && !o.gone) break; }
			int far = 0; for (int j = 0; j < b.h; ++j) for (int i = 0; i < b.w; ++i) if (b.solid(i, j)) far = std::max(far, i - from);
			printf("%s, gap %s: %d of %d cells stay, reaching %d cm out, %d rounds\n", kind == Kind::Garden ? "dry wall" : "brick wall", open ? "open" : "closed", b.solids, before, far * 4, rounds);
			if (open) check(far * 4 < (kind == Kind::Garden ? 70 : 100) && b.solids > 30 * 35, "a wall that sticks out too far", far * 4, b.solids);
			else check(b.solids == before, "a narrow gap that brings the wall down", b.solids, before);
			check(rounds < 6, "a wall that does not stop falling", rounds, 0);
		}
	double strikeMs = 0, settleMs = 0, meshMs = 0, worstMesh = 0, makeMs = 0; int strikes = 0, pieces = 0, meshes = 0, collapsed = 0; size_t vertices = 0, whole = 0;
	std::map<int, std::pair<int, int>> byFamily;
	const int only = argc > 2 && !strcmp(argv[1], "seed") ? atoi(argv[2]) : 0;
	for (int seed = only ? only : 1; seed <= (only ? only : 4); ++seed)
	{
		Plan plan; plan.make(seed);
		double t0 = now();
		Structure s; s.make(plan);
		makeMs += now() - t0;
		// Long ago: what stands without support has fallen.
		std::vector<int> all;
		for (int k = 0; k < (int)plan.panels.size(); ++k) all.push_back(k);
		int fallen = 0;
		for (int round = 0; round < 12; ++round) { Outcome o; s.settle(all, o); if (o.pieces.empty() && !o.gone) break; fallen += (int)o.pieces.size(); if (!round) { std::map<int, int> kinds; for (const Piece& q : o.pieces) ++kinds[(int)plan.panels[q.panel].kind]; printf("seed %d first fall:", seed); for (auto& k : kinds) printf(" kind %d x%d", k.first, k.second); printf("\n"); } }
		t0 = now();
		std::map<int, std::array<double, 4>> kinds;
		for (size_t k = 0; k < s.slabs.size(); ++k)
		{
			Mesh m; const double t1 = now(); s.slabs[k].mesh({ 0, 0, 0 }, true, m); vertices += m.vertices.size(); whole += m.indices.size() / 3;
			auto& q = kinds[(int)plan.panels[k].kind]; q[0] += 1; q[1] += (double)m.vertices.size(); q[2] += now() - t1; q[3] += s.slabs[k].touched;
		}
		for (auto& k : kinds) printf("  kind %d: %.0f panels (%.0f damaged), %.0f vertices, %.0f ms\n", k.first, k.second[0], k.second[3], k.second[1], k.second[2]);
		printf("seed %d: %d panels, %d pieces fell before; all meshes %.0f ms, %.0f thousand vertices so far\n", seed, (int)plan.panels.size(), fallen, now() - t0, vertices / 1000.0);
		t0 = now();
		size_t raised = 0, corners = 0, most = 0;
		for (int b = 0; b < (int)plan.buildings.size(); ++b)
		{
			Mesh m;
			for (int k = 0; k < 2 * plan.buildings[b].numPanels; ++k) s.slabs[plan.buildings[b].firstPanel + k / 2].raise({ 0, 0, 0 }, true, k & 1, m);
			raised += m.indices.size() / 3; corners += m.vertices.size(); most = std::max(most, m.indices.size() / 3);
		}
		printf("  raised stones: %.0f thousand triangles and %.0f thousand vertices in %d houses, at most %.0f thousand triangles in one, %.1f ms a house\n", raised / 1000.0, corners / 1000.0, (int)plan.buildings.size(), most / 1000.0, (now() - t0) / plan.buildings.size());
		for (size_t k = 0; k < s.slabs.size(); ++k) { Mesh m; for (const bool side : { false, true }) s.slabs[k].raise({ 0, 0, 0 }, true, side, m); checkRaised(s.slabs[k], m); }
		Random r(seed * 77);
		// By hand: what comes off leaves its place, and nothing else does.
		int asked = 0, loosened = 0, taken = 0; double weights = 0;
		for (int k = 0; k < 3000; ++k)
		{
			const int p = r.pick((int)plan.panels.size());
			Slab& b = s.slabs[p];
			if (!b.solids) continue;
			std::vector<int> solid; for (int c = 0; c < b.w * b.h; ++c) if (b.cell[c] & Slab::Solid) solid.push_back(c);
			const int c = solid[r.pick((int)solid.size())], before = b.solids;
			const double u = (c % b.w + r.unit()) * Cell, v = (c / b.w + r.unit()) * Cell;
			const bool back = r.chance(0.5);
			const double kg = s.pull(p, u, v, back, 45, k, nullptr);
			++asked;
			if (kg <= 0) continue;
			++loosened;
			check(b.solids == before, "asking took something");
			Outcome o;
			check(s.pull(p, u, v, back, 45, k, &o) == kg, "a weight that changed");
			if (kg > 45) { check(o.pieces.empty() && b.solids == before, "too heavy, yet taken", kg); continue; }
			check(before - b.solids == o.gone && (!plan.panels[p].fixed || !o.gone), "cells taken and cells counted", before - b.solids, o.gone);
			taken += !o.pieces.empty(); weights += kg;
			Mesh m; for (const bool side : { false, true }) b.raise({ 0, 0, 0 }, true, side, m); checkRaised(b, m);
		}
		printf("  by hand: %d of %d places were loose, %d things came off, %.1f kg each\n", loosened, asked, taken, weights / std::max(1, taken));
		for (int k = 0; k < 500; ++k)
		{
			const int p = r.pick((int)plan.panels.size());
			Slab& b = s.slabs[p];
			if (!b.solids) continue;
			std::vector<int> solid; for (int c = 0; c < b.w * b.h; ++c) if (b.cell[c] & Slab::Solid) solid.push_back(c);
			const int c = solid[r.pick((int)solid.size())];
			const int before = b.solids;
			const Tool tool = (Tool)r.pick(3);
			Outcome o;
			t0 = now();
			s.strike(p, (c % b.w + r.unit()) * Cell, (c / b.w + r.unit()) * Cell, r.chance(0.5), tool, r.range(0, 3), r.range(0.4, 2.6), k, nullptr, o);
			strikeMs += now() - t0; ++strikes;
			int gone = 0; for (const Piece& q : o.pieces) for (const uint8_t c : q.slab->cell) gone += (c & Slab::Solid) && !(c & (Slab::HalfFront | Slab::HalfBack));
			check(before - b.solids == o.gone, "cells that left the wall and cells counted", before - b.solids, o.gone);
			check(gone <= o.gone, "more cells in pieces than left", gone, o.gone);
			auto& fam = byFamily[(int)stuffOf(plan.panels[p].core == Rock ? plan.panels[p].front : plan.panels[p].core).family];
			fam.first += !o.pieces.empty(); ++fam.second;
			pieces += (int)o.pieces.size();
			for (int round = 0; round < 6; ++round)
			{
				Outcome fall; t0 = now(); s.settle({ p }, fall); settleMs += now() - t0;
				if (fall.pieces.empty()) break;
				collapsed += (int)fall.pieces.size();
				for (Piece& q : fall.pieces) o.pieces.push_back(q);
			}
			{ Mesh m; for (const bool side : { false, true }) b.raise({ 0, 0, 0 }, true, side, m); checkRaised(b, m); }
			for (int q = -1; q < (int)std::min<size_t>(o.pieces.size(), 12); ++q)
			{
				const Slab& t = q < 0 ? b : *o.pieces[q].slab;
				Mesh m; t0 = now(); t.mesh({ 0, 0, 0 }, true, m); const double ms = now() - t0; meshMs += ms; worstMesh = std::max(worstMesh, ms); ++meshes;
				for (const Vertex& v : m.vertices) if (!std::isfinite(v.x + v.y + v.z + v.nx + v.s)) { check(false, "a vertex that is not a number"); break; }
				// The triangles of the front cover the cells, give or take the rough outline.
				std::vector<Loop> loops; double want = 0;
				t.outline([&](int i, int j) { return t.solid(i, j); }, loops);
				for (const Loop& l : loops) want += l.area;
				const double got = area(m, t.panel->N);
				// The rough outline of a small piece can cross itself, that of a splinter often: its area then counts the crossed part as less than nothing.
				const Family stuff = stuffOf(t.panel->core == Rock ? t.panel->front : t.panel->core).family;
				const bool small = q >= 0 && t.solids < 45, splinter = small && t.solids < 30 && (stuff == Family::Wood || stuff == Family::Rotten);
				const int turned = wrongWay(m);
				check(splinter || turned * 40 <= (int)m.indices.size() / 3, "triangles turned the wrong way", turned, (double)m.indices.size() / 3);
				check(std::fabs(got - want) < (splinter ? 0.5 : small ? 0.12 : 0.03) * want + 6, "area of the front and of its outline", got, want);
				check(std::fabs(want - t.solids * 16.0) < 0.35 * t.solids * 16.0 + 60, "area of the outline and of the cells", want, t.solids * 16.0);
			}
		}
		checkFences(plan, s);
	}
	const int villages = only ? 1 : 4;
	printf("%d blows: %.2f ms each, support %.2f ms, a mesh %.2f ms (longest %.1f), %.1f pieces a blow, %d more fell; making the slabs %.0f ms a village\n", strikes, strikeMs / strikes, settleMs / strikes, meshMs / meshes, worstMesh, (double)pieces / strikes, collapsed, makeMs / villages);
	for (auto& f : byFamily) printf("family %d: %d of %d blows broke something off\n", f.first, f.second.first, f.second.second);
	printf("%.0f thousand vertices, %.0f thousand triangles a village; %d problems\n", vertices / (1000.0 * villages), whole / (1000.0 * villages), failures);
	return failures ? 1 : 0;
}
