// Counts what looks wrong in a village, without the engine: faces of two parts that lie in one plane (they flicker, "z-fighting"), and
// broken pieces that stay in the air.
//   g++ -std=c++17 -O2 -I../Source/Village/Public glitch_test.cpp ../Source/Village/Private/VillagePlan.cpp ../Source/Village/Private/VillageBreak.cpp -o glitch_test
//   glitch_test 1 4            villages 1 to 4
//   glitch_test 1 1 list       also names each pair, with the building, both panels and where it is
#include "VillageBreak.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

using namespace village;

static const char* Kinds[] = { "wall", "roof", "floor", "beam", "door or shutter", "step", "chimney", "garden wall", "fence", "furniture or hearth", "sill, lintel or ridge" };
static const char* nameOf(Kind k) { return Kinds[(int)k]; }
constexpr double Near = 0.4;       // cm: closer than this two faces flicker from a few metres away
constexpr double Least = 60;       // square cm that have to lie over each other to count

struct Face { V3 o, a, b, n; double w, h; };        // a corner, two sides, the way it looks
static void facesOf(const Panel& p, Face out[6])
{
	const V3 in = p.N * -1;
	out[0] = { p.origin, p.U, p.V, p.N, p.width, p.height };
	out[1] = { p.at(0, 0, p.thick), p.U, p.V, in, p.width, p.height };
	out[2] = { p.origin, in, p.V, p.U * -1, p.thick, p.height };
	out[3] = { p.at(p.width, 0), in, p.V, p.U, p.thick, p.height };
	out[4] = { p.origin, p.U, in, p.V * -1, p.width, p.thick };
	out[5] = { p.at(0, p.height), p.U, in, p.V, p.width, p.thick };
}
/** Whether a point is inside a panel (its openings left out), `more` cm around it included. */
static bool within(const Panel& q, V3 at, double more)
{
	const V3 d = at - q.origin;
	const double u = d.dot(q.U), v = d.dot(q.V), t = -d.dot(q.N);
	if (u < -more || v < -more || t < -more || u > q.width + more || t > q.thick + more || v > q.topAt(u < 0 ? 0 : u > q.width ? q.width : u) + more) return false;
	for (const Rect& o : q.openings) if (u > o.u0 + more && u < o.u1 - more && v > o.v0 + more && v < o.v1 - more) return false;
	return true;
}
/** How much of two faces lies in one plane, looking the same way, with nothing in front of it. */
static double shared(const std::vector<Panel>& all, int first, int count, const Panel& p, const Panel& q, const Face& f, const Face& g, V3& where)
{
	if (f.n.dot(g.n) < 0.9995 || std::fabs((g.o - f.o).dot(f.n)) > Near + 1.5) return 0;
	constexpr double Step = 4;
	double area = 0;
	for (double a = Step / 2; a < f.w; a += Step)
		for (double b = Step / 2; b < f.h; b += Step)
		{
			const V3 at = f.o + f.a * a + f.b * b, d = at - g.o;
			const double x = d.dot(g.a), y = d.dot(g.b), off = d.dot(g.n);
			if (x < 0 || y < 0 || x > g.w || y > g.h || std::fabs(off) > Near) continue;
			if (!within(p, at - f.n * 0.5, 0) || !within(q, at - f.n * (0.5 + Near), 0.1)) continue;      // both are really there
			bool hidden = false;
			for (int k = first; k < first + count && !hidden; ++k) hidden = &all[k] != &p && &all[k] != &q && within(all[k], at + f.n * 1.5, 0);
			if (hidden) continue;
			area += Step * Step; where = at;
		}
	return area;
}

/** The panel's box in the world, for a quick look at what can be near. */
struct Around
{
	V3 low, high;
	explicit Around(const Panel& p) : low{ 1e18, 1e18, 1e18 }, high{ -1e18, -1e18, -1e18 }
	{
		for (int k = 0; k < 8; ++k)
		{
			const V3 c = p.at(k & 1 ? p.width : 0, k & 2 ? p.height : 0, k & 4 ? p.thick : 0);
			low = { std::min(low.x, c.x), std::min(low.y, c.y), std::min(low.z, c.z) }; high = { std::max(high.x, c.x), std::max(high.y, c.y), std::max(high.z, c.z) };
		}
	}
	bool near(const Around& o) const { return low.x < o.high.x + 5 && o.low.x < high.x + 5 && low.y < o.high.y + 5 && o.low.y < high.y + 5 && low.z < o.high.z + 5 && o.low.z < high.z + 5; }
};

int main(int argc, char** argv)
{
	const int from = argc > 1 ? atoi(argv[1]) : 1, to = argc > 2 ? atoi(argv[2]) : from;
	const bool list = argc > 3 && !strcmp(argv[3], "list");
	struct Sum { int pairs = 0; double area = 0; };
	std::map<std::string, Sum> flicker;
	std::map<std::string, std::array<int, 3>> air;                 // pieces that stayed, that hold on to nothing, that hold on at one end only
	int houses = 0, shutters = 0, sunk = 0;                        // shutters that stand open, and those that reach into their wall
	for (int seed = from; seed <= to; ++seed)
	{
		Plan plan; plan.make(seed);
		std::vector<Around> box;
		for (const Panel& p : plan.panels) box.emplace_back(p);
		for (int b = 0; b < (int)plan.buildings.size(); ++b)
		{
			const Building& B = plan.buildings[b]; ++houses;
			for (int i = B.firstPanel; i < B.firstPanel + B.numPanels; ++i)
			{
				const Panel& p = plan.panels[i];
				if (p.kind != Kind::Door || p.swing.dot(plan.panels[i].shut) > 0.1 || p.open < 1.8) continue;
				++shutters;
				bool in = false;
				for (double u = 8; u < p.width && !in; u += 8) for (const double t : { 0.2, p.thick - 0.2 })
					for (int k = B.firstPanel; k < B.firstPanel + B.numPanels; ++k) in |= plan.panels[k].kind == Kind::Wall && within(plan.panels[k], p.at(u, 0.5 * p.height, t), 0);
				sunk += in;
			}
			for (int i = B.firstPanel; i < B.firstPanel + B.numPanels; ++i)
				for (int k = i + 1; k < B.firstPanel + B.numPanels; ++k)
				{
					const Panel &p = plan.panels[i], &q = plan.panels[k];
					if (!box[i].near(box[k])) continue;
					Face f[6], g[6]; facesOf(p, f); facesOf(q, g);
					double area = 0; V3 where, looks;
					for (const Face& x : f) for (const Face& y : g) { const double one = shared(plan.panels, B.firstPanel, B.numPanels, p, q, x, y, where); area += one; if (one > 0) looks = x.n; }
					if (area < Least) continue;
					const bool turned = p.kind > q.kind;
					Sum& s = flicker[std::string(nameOf(turned ? q.kind : p.kind)) + " and " + nameOf(turned ? p.kind : q.kind)];
					++s.pairs; s.area += area;
					if (list) printf("village %d, house %d: %s %d and %s %d, %.0f square cm at (%.0f, %.0f, %.0f), looking (%.1f, %.1f, %.1f)\n", seed, b, nameOf(p.kind), i, nameOf(q.kind), k, area, where.x, where.y, where.z, looks.x, looks.y, looks.z);
				}
		}
		// Every sill, lintel, shelf and beam gets two blows, and for a sill or a lintel the wall around it gets three.
		Structure s; s.make(plan);
		std::vector<int> all;
		for (int k = 0; k < (int)plan.panels.size(); ++k) all.push_back(k);
		const auto settle = [&](const std::vector<int>& of) { for (int round = 0; round < 12; ++round) { Outcome o; s.settle(of, o); if (o.pieces.empty() && !o.gone) break; } };
		settle(all);
		for (int k = 0; k < (int)plan.panels.size(); ++k)
		{
			const Panel& p = plan.panels[k];
			if (p.building < 0 || (p.kind != Kind::Trim && p.kind != Kind::Prop && p.kind != Kind::Beam) || p.width < 60 || !s.slabs[k].solids) continue;
			for (int blow = 0; blow < 2; ++blow) { Outcome o; s.strike(k, p.width * (0.36 + 0.28 * blow), 0.5 * p.height, false, stuffOf(p.front).family == Family::Wood ? Tool::Axe : Tool::Hammer, 1.5708, 1.6, seed * 100 + blow, nullptr, o); }
			if (p.kind == Kind::Trim && p.U.z == 0)
				for (int blow = 0; blow < 3; ++blow)
				{
					const V3 at = p.at(p.width * (0.2 + 0.3 * blow), p.height > 10 ? p.height + 10 : -10, 0.5 * p.thick);
					const Building& B = plan.buildings[p.building];
					for (int m = B.firstPanel; m < B.firstPanel + B.numPanels; ++m)
					{
						const Panel& q = plan.panels[m];
						if (q.kind != Kind::Wall || !within(q, at, 1)) continue;
						const V3 d = at - q.origin; Outcome o;
						s.strike(m, d.dot(q.U), d.dot(q.V), false, Tool::Hammer, 0, 2, seed * 100 + 10 + blow, nullptr, o);
						break;
					}
				}
			settle({ k });
			// Each part that is left: where does it touch something solid?
			const Slab& t = s.slabs[k];
			const Building& home = plan.buildings[p.building];
			std::vector<int> close;
			for (int m = home.firstPanel; m < home.firstPanel + home.numPanels; ++m) if (m != k && plan.panels[m].kind != Kind::Door && s.slabs[m].solids && box[k].near(box[m])) close.push_back(m);
			std::vector<int> label(t.cell.size(), -1); int parts = 0;
			for (int c = 0; c < t.w * t.h; ++c)
			{
				if (label[c] >= 0 || !(t.cell[c] & Slab::Solid)) continue;
				std::vector<int> stack{ c }, mine; label[c] = parts;
				while (!stack.empty())
				{
					const int a = stack.back(), i = a % t.w, j = a / t.w; stack.pop_back(); mine.push_back(a);
					for (int d = 0; d < 4; ++d) { const int x = i + (d == 0) - (d == 1), y = j + (d == 2) - (d == 3); if (t.solid(x, y) && label[y * t.w + x] < 0) { label[y * t.w + x] = parts; stack.push_back(y * t.w + x); } }
				}
				++parts;
				double low = 1e9, high = -1e9, mean = 0; int touching = 0;
				for (const int a : mine)
				{
					const double u = (a % t.w + 0.5) * Cell, v = (a / t.w + 0.5) * Cell; mean += u;
					bool touch = false;
					for (const int m : close)
					{
						if (touch) break;
						const Panel& q = plan.panels[m];
						if (!within(q, p.at(u, v, 0.5 * p.thick), 3 * (0.5 * p.thick + 5))) continue;      // far from it: only to save time
						for (const double w : { -1.0, 0.25 * p.thick, 0.5 * p.thick, 0.75 * p.thick, p.thick + 1 })
							for (const V2 side : { V2{ 0, 0 }, V2{ -3, 0 }, V2{ 3, 0 }, V2{ 0, -3 }, V2{ 0, 3 } })
							{
								const V3 at = p.at(u + side.x, v + side.y, w);
								if (!within(q, at, 1)) continue;
								const V3 d = at - q.origin; const int i = (int)std::floor(d.dot(q.U) / Cell), j = (int)std::floor(d.dot(q.V) / Cell);
								if (s.slabs[m].solid(i, j)) touch = true;
							}
					}
					if (touch || (p.grounded && v < 8)) { ++touching; low = std::min(low, u); high = std::max(high, u); }
				}
				if (mine.size() < 3) continue;
				mean /= mine.size();
				auto& n = air[nameOf(p.kind)];
				const bool beside = touching && (mean < low - 4 || mean > high + 4);
				if (list && (!touching || beside)) printf("village %d, house %d: a piece of %s %d (%.0f by %.0f by %.0f cm, %s, material %d) %s at (%.0f, %.0f, %.0f)\n", seed, p.building, nameOf(p.kind), k,
					p.width, p.height, p.thick, p.N.z > 0.9 ? "lying" : "upright", (int)p.front, touching ? "is held beside its middle only" : "hangs in the air", p.at(mean, 0).x, p.at(mean, 0).y, p.at(mean, 0).z);
				++n[0]; n[1] += !touching; n[2] += beside;
			}
		}
	}
	double sum = 0;
	printf("%d houses\nFaces in one plane:\n", houses);
	for (const auto& f : flicker) { printf("  %-48s %4d pairs, %7.2f square metres\n", f.first.c_str(), f.second.pairs, f.second.area / 10000); sum += f.second.area / 10000; }
	printf("  %.2f square metres a house\nOpen shutters: %d of %d reach into the wall they lie against\nPieces left after two blows:\n", sum / houses, sunk, shutters);
	int floating = 0;
	for (const auto& a : air) { printf("  %-24s %5d stayed, %4d touch nothing, %4d are held beside their middle only\n", a.first.c_str(), a.second[0], a.second[1], a.second[2]); floating += a.second[1] + a.second[2]; }
	const bool good = sum / houses < 0.02 && floating == 0 && sunk == 0;
	printf("%s\n", good ? "good" : "BAD");
	return !good;
}
