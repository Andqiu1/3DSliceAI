#include "VillageBreak.h"

#include <algorithm>
#include <cstring>
#include <queue>

namespace village
{
	namespace
	{
		constexpr double Pi2 = 6.283185307179586;
		double clamp(double v, double a, double b) { return v < a ? a : v > b ? b : v; }
		double lerp(double a, double b, double t) { return a + (b - a) * t; }
		double fraction(double v) { return v - std::floor(v); }
		double unitHash(uint64_t h) { return (double)(h >> 11) / 9007199254740992.0; }
		uint64_t quick(uint64_t seed, int64_t a, int64_t b) { return mix(seed + (uint64_t)a * 0x9E3779B97F4A7C15ull + (uint64_t)b * 0xD6E8FEB86659FD93ull); }
		/** Values at whole numbers joined by straight lines, -1 to 1: spikes and jags. */
		double jag(uint64_t seed, double x)
		{
			const double f = std::floor(x);
			const auto at = [&](double k) { return 2 * unitHash(quick(seed, (int64_t)k, 77)) - 1; };
			return lerp(at(f), at(f + 1), x - f);
		}
		/** Values at the corners of triangles joined by flat facets, -1 to 1: what breaks stone into angles, not waves. */
		double facet(uint64_t seed, double x, double y)
		{
			const double i = std::floor(x), j = std::floor(y), fx = x - i, fy = y - j;
			const auto at = [&](int a, int b) { return 2 * unitHash(quick(seed, (int64_t)i + a, (int64_t)j + b)) - 1; };
			const double a = at(0, 0), c = at(1, 1);
			if (fx > fy) { const double b = at(1, 0); return a + fx * (b - a) + fy * (c - b); }
			const double d = at(0, 1);
			return a + fy * (d - a) + fx * (c - d);
		}
	}

	const Stuff& stuffOf(Material m)
	{
		// Units per texture are the ones the texture network is given (scripts/train/train_village.py), rounded so that a
		// texture repeats without a seam.
		static const Stuff Table[NumMaterials] = {
			/* OldBrick      */ { Family::Brick, 200, 7, 14, 0.5, false, true, 1.0, 0.22, 1, 1, 0.12, 1.8, 0.24 },
			/* RedBrick      */ { Family::Brick, 300, 13, 36, 0.5, false, true, 0.9, 0.20, 1, 1, 0.12, 1.8, 0.05 },
			/* Ashlar        */ { Family::Stone, 230, 4, 8, 0.5, false, true, 1.6, 0.20, 1, 1, 0.10, 2.4, 0.22 },
			/* ClayPlaster   */ { Family::Plaster, 240, 0, 0, 0, false, true, 0.5, 1, 1, 1, 0.15, 1.6 },
			/* GreyPlaster   */ { Family::Plaster, 240, 0, 0, 0, false, true, 0.6, 1, 1, 1, 0.15, 1.6 },
			/* ClayTile      */ { Family::Tile, 330, 13, 23, 11.0 / 23, true, true, 0.6, 0.12, 1, 1, 0.12, 1.9 },
			/* SlateTile     */ { Family::Tile, 240, 12, 14, 0.5, false, true, 0.7, 0.12, 1, 1, 0.12, 2.6, 0.08 },
			/* Cobble        */ { Family::Stone, 210, 9, 10, 0.5, false, true, 1.5, 0.15, 1, 1, 0.12, 2.4 },
			/* FloorPlanks   */ { Family::Wood, 300, 4, 28, 0, false, true, 1.1, 0.06, 3.5, 0.45, 0.2, 0.6 },
			/* PaintedPlanks */ { Family::Wood, 205, 14, 0, 0, false, false, 1.1, 0.06, 3.5, 0.45, 0.2, 0.6 },
			/* Pine          */ { Family::Wood, 205, 0, 4, 0, false, true, 1.2, 0.5, 4.0, 0.45, 0.2, 0.6 },
			/* RottenWood    */ { Family::Rotten, 205, 15, 27, 0.618, true, false, 0.3, 0.3, 1.2, 0.8, 0.35, 0.4 },
			/* Trail         */ { Family::Earth, 260, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 1.6 },
			/* Soil          */ { Family::Earth, 260, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 1.6 },
			/* DryGrass      */ { Family::Earth, 260, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 1.6 },
			/* Rock          */ { Family::Stone, 300, 0, 0, 0, false, true, 2.0, 1, 1, 1, 0.15, 2.6 },
			// The mossy ones are old brick, cut stone and red brick where it is damp (Panel::moss): the same stones with moss on them.
			// All brick, stone and slate is laid from photographs (scripts/unreal/export_village_photos.py, which has these numbers too).
			/* MossyStone    */ { Family::Brick, 200, 7, 14, 0.5, false, true, 1.0, 0.22, 1, 1, 0.12, 1.8, 0.24 },
			/* MossyAshlar   */ { Family::Stone, 230, 4, 8, 0.5, false, true, 1.6, 0.20, 1, 1, 0.10, 2.4, 0.22 },
			/* FieldStone    */ { Family::Stone, 230, 8, 12, 0.5, false, true, 1.3, 0.13, 1, 1, 0.18, 2.4, 0.28 },
			/* GreyStone     */ { Family::Stone, 235, 7, 14, 0.5, false, true, 1.4, 0.18, 1, 1, 0.12, 2.5, 0.24 },
			/* MossyBrick    */ { Family::Brick, 300, 13, 36, 0.5, false, true, 0.9, 0.20, 1, 1, 0.12, 1.8, 0.05 },
			/* WhiteBrick    */ { Family::Brick, 230, 9, 28, 0.5, false, true, 0.9, 0.20, 1, 1, 0.12, 1.8, 0.08 },
			// The stuffs of the other kinds of places.  Concrete is stone without joints.  Carpet, linoleum, leather and asphalt are soft
			// and only ever lie on something, as straw does.  What is made of sheet metal is hollow: it weighs what a box of it would.
			/* Concrete        */ { Family::Stone, 300, 0, 0, 0, false, true, 1.8, 1, 1, 1, 0.15, 2.4 },
			/* StainedConcrete */ { Family::Stone, 300, 0, 0, 0, false, true, 1.8, 1, 1, 1, 0.15, 2.4 },
			/* PaintedConcrete */ { Family::Stone, 280, 0, 0, 0, false, true, 1.5, 1, 1, 1, 0.15, 2.3 },
			/* Asphalt         */ { Family::Earth, 300, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 2.2 },
			/* Paving          */ { Family::Stone, 400, 20, 20, 0, false, true, 1.2, 0.15, 1, 1, 0.12, 2.3 },
			/* WarmPlaster     */ { Family::Plaster, 240, 0, 0, 0, false, true, 0.55, 1, 1, 1, 0.15, 1.6 },
			/* Carpet          */ { Family::Earth, 200, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 0.3 },
			/* Linoleum        */ { Family::Earth, 240, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 1.2 },
			/* Terrazzo        */ { Family::Stone, 240, 8, 8, 0, false, true, 1.2, 0.3, 1, 1, 0.12, 2.4 },
			/* FloorTile       */ { Family::Stone, 200, 5, 5, 0, false, true, 1.0, 0.2, 1, 1, 0.12, 2.2 },
			/* Laminate        */ { Family::Wood, 160, 0, 8, 0, false, true, 0.8, 0.3, 2.5, 0.45, 0.2, 0.8 },
			/* Veneer          */ { Family::Wood, 200, 0, 0, 0, false, true, 0.9, 1, 3.0, 0.5, 0.2, 0.7 },
			/* GreyVeneer      */ { Family::Wood, 200, 0, 0, 0, false, true, 0.9, 1, 3.0, 0.5, 0.2, 0.7 },
			/* Leather         */ { Family::Earth, 120, 0, 0, 0, false, true, 1, 1, 1, 1, 0.1, 0.5 },
			/* SheetMetal      */ { Family::Plaster, 200, 0, 0, 0, false, true, 1.5, 1, 1, 1, 0.1, 0.9 },
			/* CorrugatedIron  */ { Family::Plaster, 200, 0, 0, 0, false, true, 1.0, 1, 1, 1, 0.1, 0.9 },
			/* RustyMetal      */ { Family::Plaster, 200, 0, 0, 0, false, true, 1.1, 1, 1, 1, 0.2, 0.9 },
			/* Glass           */ { Family::Tile, 200, 0, 0, 0, false, true, 0.15, 1, 1, 1, 0.3, 2.5 },
		};
		static_assert(sizeof(Table) / sizeof(Table[0]) == NumMaterials, "a row for every material");
		return Table[m < NumMaterials ? m : 0];
	}

	void Joints::make(uint64_t s)
	{
		seed = s;
		for (int m = 0; m < NumMaterials; ++m)
		{
			shiftU[m] = 0.37;                                              // SHIFT in src/texsynth/tile.py: the same for every seed
			shiftV[m] = 0.61;
		}
	}
	void Joints::unitAt(Material m, double x, double y, int64_t& row, int64_t& unit) const
	{
		const Stuff& s = stuffOf(m);
		row = unit = 0;
		// A stone reaches a little into its neighbour's place or gives some of its own away.
		if (s.down)
		{
			const double r = rowAt(m, x, y);
			row = (int64_t)std::floor(r);
			if (r < levelOf(m, row)) --row; else if (r >= levelOf(m, row + 1)) ++row;
		}
		if (s.across)
		{
			const double c = alongAt(m, x, y, row);
			unit = (int64_t)std::floor(c);
			if (c < jointOf(m, row, unit)) --unit; else if (c >= jointOf(m, row, unit + 1)) ++unit;
		}
	}
	double Joints::rowAt(Material m, double x, double y) const { const Stuff& s = stuffOf(m); return (s.upright ? x : y) * s.down + shiftV[m]; }
	double Joints::alongAt(Material m, double x, double y, int64_t row) const { const Stuff& s = stuffOf(m); return (s.upright ? y : x) * s.across + shiftU[m] + fraction(row * s.bond); }
	double Joints::levelOf(Material m, int64_t row) const
	{
		const Stuff& s = stuffOf(m);
		return row + (s.vary > 0 ? LevelVary * s.vary * jointShift(LevelJoint, (int)(((row % s.down) + s.down) % s.down)) : 0.0);
	}
	double Joints::jointOf(Material m, int64_t row, int64_t unit) const
	{
		const Stuff& s = stuffOf(m);
		const int d = std::max(1, s.down);
		return unit + (s.vary > 0 ? s.vary * jointShift((int)(((unit % s.across) + s.across) % s.across), (int)(((row % d) + d) % d)) : 0.0);
	}

	// ---- Slab -------------------------------------------------------------------------------------------------------

	namespace
	{
		/** The material whose units a slab is made of: the stone in front where the core is plain rock. */
		Material bulkOf(const Panel& p) { return p.core == Rock ? p.front : p.core; }
		bool grained(Family f) { return f == Family::Wood || f == Family::Rotten; }
		bool built(Family f) { return f == Family::Brick || f == Family::Stone || f == Family::Tile; }
		/** Comes apart by units: bricks, blocks, tiles, and the small blocks rot cuts wood into. */
		bool blocky(Family f) { return built(f) || f == Family::Rotten; }
	}

	bool Slab::layered(bool back) const
	{
		if (panel->kind == Kind::Roof) return !back && panel->front != panel->back;
		return (panel->kind == Kind::Wall) && stuffOf(layer(back)).family == Family::Plaster && layer(back) != panel->core;
	}
	bool Slab::leaves() const
	{
		const Family f = family();
		return panel->thick >= 24 && (panel->kind == Kind::Wall || panel->kind == Kind::Garden) && (f == Family::Brick || f == Family::Stone);
	}
	bool Slab::cast() const
	{
		// What carries a building.  A kerb or the rim of a basin is concrete as thick, and breaks like any wall of a yard: the first
		// job of a day among offices is to break into one.
		const Material m = bulkOf(*panel);
		return panel->thick >= 24 && (m == Concrete || m == StainedConcrete || m == PaintedConcrete)
			&& (panel->kind == Kind::Wall || (panel->kind == Kind::Beam && panel->frame));
	}
	int Slab::level(uint8_t c, bool back) const { return c & (back ? HalfBack : HalfFront) ? 2 : (c & (back ? BareBack : BareFront)) && layered(back) ? 1 : 0; }
	double Slab::depth(int l) const { return l == 2 ? 0.5 * panel->thick : l == 1 ? (panel->kind == Kind::Roof ? std::min(3.2, 0.34 * panel->thick) : std::min(1.8, 0.25 * panel->thick)) : 0; }
	Frame Slab::frame(Material m, bool) const
	{
		const Stuff& s = stuffOf(m);
		Frame f;
		f.material = m;
		f.turned = grained(s.family) && s.grainAlongX != (panel->grainAlongU > 0.5);
		f.u0 = unitHash(mix(panel->salt * 2654435761ull + m * 97ull));
		f.v0 = unitHash(mix(panel->salt * 40503ull + m * 193ull + 5));
		// Courses of masonry are level from wall to wall, so corners meet: the texture hangs from the world's height.
		if (built(s.family) && !s.upright && std::fabs(panel->V.z) > 0.99) f.v0 = fraction(-panel->origin.z / s.tile);
		return f;
	}
	int64_t Slab::unitOf(int i, int j) const { return unitOf(i, j, bulkOf(*panel)); }
	int64_t Slab::unitOf(int i, int j, Material m) const
	{
		const V2 t = frame(m, false).at((i + oi + 0.5) * Cell, (j + oj + 0.5) * Cell);
		int64_t row, unit;
		joints->unitAt(m, t.x, t.y, row, unit);
		return row * 1000003 + unit;
	}
	double Slab::flaw(double u, double v) const
	{
		if (grained(family()))
		{
			const bool gu = panel->grainAlongU > 0.5;
			const double a = gu ? u : v, c = gu ? v : u;
			return 0.6 * noise(salt + 1, a / 70, c / 40) + 1.1 * noise(salt + 2, a / 45, c / 5.5);
		}
		return 0.7 * noise(salt + 1, u / 40, v / 40) + 0.8 * noise(salt + 2, u / 9, v / 9);
	}
	double Slab::strength(int i, int j, bool up) const
	{
		const Stuff& s = stuffOf(bulkOf(*panel));
		const double u = (i + oi + (up ? 0.5 : 1.0)) * Cell, v = (j + oj + (up ? 1.0 : 0.5)) * Cell;
		double k = s.strength * std::exp(s.flaws * 1.6 * flaw(u, v));
		if ((s.across || s.down) && unitOf(i, j) != unitOf(up ? i : i + 1, up ? j + 1 : j)) k *= s.joint * std::exp(0.25 * noise(salt + 3, u / 16, v / 16));
		if (grained(s.family)) k *= (panel->grainAlongU > 0.5) != up ? s.along : s.over;
		const size_t c = (size_t)j * w + i;
		const size_t next = up ? (j + 1 < h ? c + w : c) : i + 1 < w ? c + 1 : c;      // a slab's last cells have no neighbour
		if ((cell[c] | cell[next]) & (HalfFront | HalfBack)) k *= 0.4;
		const uint8_t cracked = (up ? crackUp : crackRight)[c];
		return cracked ? k * 0.15 : k;
	}

	namespace
	{
		/** Breaks one unit (units[a] to units[b], sorted by cell) across its long side, somewhere in its middle half: of its two parts
		 *  the one with more of `near` in it goes, the other stays. */
		template <class Near, class Put> void snapUnit(const std::vector<std::pair<int64_t, int>>& units, size_t a, size_t b, int w, uint64_t salt, const Near& near, const Put& put)
		{
			int i0 = 1 << 30, i1 = -1, j0 = 1 << 30, j1 = -1;
			for (size_t k = a; k < b; ++k)
			{
				const int i = units[k].second % w, j = units[k].second / w;
				i0 = std::min(i0, i); i1 = std::max(i1, i); j0 = std::min(j0, j); j1 = std::max(j1, j);
			}
			const bool wide = i1 - i0 >= j1 - j0;
			const int from = wide ? i0 : j0, n = wide ? i1 - i0 + 1 : j1 - j0 + 1;
			if (n < 2) { for (size_t k = a; k < b; ++k) put(units[k].second, true); return; }
			const uint64_t h = hashOf(salt, 72, (uint64_t)units[a].first);
			const double cut = from + clamp(n * (0.3 + 0.4 * unitHash(h)), 1.0, n - 1.0), lean = 0.5 * unitHash(mix(h)) - 0.25;
			const auto first = [&](int c) { const int i = c % w, j = c / w; return (wide ? i + 0.5 + lean * (j - j0) : j + 0.5 + lean * (i - i0)) < cut; };
			int here = 0, there = 0;
			for (size_t k = a; k < b; ++k) if (near(units[k].second)) ++(first(units[k].second) ? here : there);
			const bool go = here != there ? here > there : (h & 1) != 0;
			std::vector<uint8_t> off(b - a);                                       // asked first, since `near` looks at what is put
			for (size_t k = a; k < b; ++k) off[k - a] = first(units[k].second) == go;
			for (size_t k = a; k < b; ++k) put(units[k].second, off[k - a] != 0);
		}
	}

	void Slab::make(const Panel& p, const Joints& js)
	{
		panel = &p; joints = &js;
		salt = mix(p.salt + 0x51ED270Bull);
		oi = oj = 0;
		w = std::max(1, (int)std::lround(p.width / Cell));
		h = std::max(1, (int)std::lround(p.height / Cell));
		cell.assign((size_t)w * h, 0);
		crackRight.assign(cell.size(), 0);
		crackUp.assign(cell.size(), 0);
		solids = 0; touched = false; loose = false;
		const double decayBare = p.kind == Kind::Wall ? 1.0 : 0.0;
		const bool lf = layered(false), lb = layered(true);
		std::vector<uint8_t> gone;
		for (int j = 0; j < h; ++j)
			for (int i = 0; i < w; ++i)
			{
				const double u = (i + 0.5) * Cell, v = (j + 0.5) * Cell, top = p.topAt(u);
				if (v >= top) continue;
				bool open = false;
				for (const Rect& o : p.openings) open |= u > o.u0 && u < o.u1 && v > o.v0 && v < o.v1;
				if (open) continue;
				uint8_t& c = cell[(size_t)j * w + i];
				c = Shape | Solid;
				if (p.fixed) continue;
				bool away = p.raggedTop > 0 && v > top - p.raggedTop * clamp(0.55 + 0.75 * noise(salt + 21, u / 95, 0.3) + 0.25 * noise(salt + 22, u / 22, 0.7), 0, 1);
				for (const Hole& o : p.holes)
				{
					const double d = V2{ u - o.u, v - o.v }.length();
					away |= d < o.r * 1.7 && d < o.r * (1 + 0.5 * noise(salt + 23, u / 45, v / 45) + 0.25 * noise(salt + 24, u / 14, v / 14));
				}
				if (away) { if (gone.empty()) gone.assign(cell.size(), 0); gone[(size_t)j * w + i] = 1; }
				if (lf || lb)
				{
					// Damp climbs from the ground, and plaster lets go under the eaves too.
					const double damp = 0.42 * std::exp(-v / 60) + 0.25 * std::exp(-(top - v) / 45), age = 0.62;
					for (const bool back : { false, true })
						if ((back ? lb : lf) && decayBare > 0 && fractal(salt + (back ? 31 : 30), u / 130, v / 130, 3) + damp > age - (p.holes.empty() ? 0 : 0.12)) c |= back ? BareBack : BareFront;
					if (p.kind == Kind::Roof) c &= ~(BareFront | BareBack);
				}
			}
		// What fell long ago went brick by brick and tile by tile.
		if (!gone.empty())
		{
			if (blocky(stuffOf(bulkOf(p)).family) && (stuffOf(bulkOf(p)).across || stuffOf(bulkOf(p)).down))
			{
				struct Count { int all = 0, gone = 0; };
				std::vector<std::pair<int64_t, int>> units;
				units.reserve(cell.size());
				for (int c = 0; c < w * h; ++c) if (cell[c] & Solid) units.push_back({ unitOf(c % w, c / w), c });
				std::sort(units.begin(), units.end());
				for (size_t a = 0; a < units.size();)
				{
					size_t b = a; int n = 0;
					while (b < units.size() && units[b].first == units[a].first) n += gone[units[b++].second];
					const bool all = 2 * n > (int)(b - a);
					// On the rim some have snapped, and one half still sits in the wall.
					const Family f = stuffOf(bulkOf(p)).family;
					const bool rim = n && n < (int)(b - a) && unitHash(hashOf(salt, 71, (uint64_t)units[a].first)) < (f == Family::Brick ? 0.3 : f == Family::Tile ? 0.05 : 0.0);        // more would cost too many triangles
					if (rim) snapUnit(units, a, b, w, salt, [&](int c) { return gone[c] != 0; }, [&](int c, bool off) { gone[c] = off; });
					else for (size_t k = a; k < b; ++k) gone[units[k].second] = all;
					a = b;
				}
			}
			for (int c = 0; c < w * h; ++c) if (gone[c]) { cell[c] &= ~Solid; touched = true; }
			slideTiles();
		}
		for (const uint8_t c : cell) solids += (c & Solid) != 0;
	}

	void Slab::slideTiles()
	{
		if (panel->kind != Kind::Roof || !layered(false) || stuffOf(layer(false)).family != Family::Tile) return;
		const Material m = layer(false);
		std::vector<int64_t> over;                                             // tiles over a place where there is no board
		for (int c = 0; c < w * h; ++c)
		{
			if ((cell[c] & (Shape | Solid)) != Shape) continue;
			const int i = c % w, j = c / w;
			bool rim = false;
			for (int k = 0; k < 4; ++k) rim |= solid(i + (k == 0) - (k == 1), j + (k == 2) - (k == 3));
			if (rim) over.push_back(unitOf(i, j, m));
		}
		if (over.empty()) return;
		std::sort(over.begin(), over.end());
		over.erase(std::unique(over.begin(), over.end()), over.end());
		for (int c = 0; c < w * h; ++c)
			if ((cell[c] & Solid) && !(cell[c] & BareFront) && std::binary_search(over.begin(), over.end(), unitOf(c % w, c / w, m))) { cell[c] |= BareFront; touched = true; }
	}

	V2 Slab::middle() const
	{
		double u = 0, v = 0; int n = 0;
		for (int j = 0; j < h; ++j) for (int i = 0; i < w; ++i) if (cell[(size_t)j * w + i] & Solid) { u += i + oi + 0.5; v += j + oj + 0.5; ++n; }
		return n ? V2{ u / n * Cell, v / n * Cell } : V2{};
	}

	/** Where a point of the slab goes when stone, plaster or wood breaks through it: its place, moved. */
	V2 Slab::warp(double u, double v) const
	{
		const Family f = family();
		if (f == Family::Stone || f == Family::Brick || f == Family::Tile)
		{                                                                 // flat facets of two sizes, with corners between them
			const double k = f == Family::Stone ? 1 : 0.6;
			return { u + k * (2.2 * facet(salt + 5, u / 10, v / 10) + 0.7 * facet(salt + 6, u / 3.2, v / 3.2)), v + k * (2.2 * facet(salt + 7, u / 10, v / 10) + 0.7 * facet(salt + 8, u / 3.2, v / 3.2)) };
		}
		if (f == Family::Rotten)
		{                                                                 // soft fibres: short blunt ends, ragged but never long splinters
			const bool gu = panel->grainAlongU > 0.5;
			const double along = gu ? u : v, across = gu ? v : u;
			const double move = 2.3 * noise(salt + 5, along / 19, across / 6.5) + 1.7 * noise(salt + 6, along / 9, across / 1.8), small = 0.7 * facet(salt + 7, along / 5, across / 5);
			return gu ? V2{ u + move, v + small } : V2{ u + small, v + move };
		}
		if (f != Family::Wood)
			return { u + 0.8 * noise(salt + 5, u / 11, v / 11) + 0.5 * noise(salt + 6, u / 3.5, v / 3.5), v + 0.8 * noise(salt + 7, u / 11, v / 11) + 0.5 * noise(salt + 8, u / 3.5, v / 3.5) };
		// Wood tears along its fibres: every fibre ends somewhere else, so an end is all spikes.
		const bool gu = panel->grainAlongU > 0.5;
		const double along = gu ? u : v, across = gu ? v : u;
		const double reach = 11.0, fibre = 2.1;
		const double block = along / 90, part = std::floor(block), t = clamp((fraction(block) - 0.4) / 0.2, 0, 1);
		const auto ends = [&](double k) { return 0.65 * jag(quick(salt, (int64_t)k, 9), across / fibre) + 0.35 * jag(quick(salt, (int64_t)k, 10), across / (3.3 * fibre)); };
		double move = reach * (t <= 0 ? ends(part) : t >= 1 ? ends(part + 1) : lerp(ends(part), ends(part + 1), t));
		// Not past an edge it was built with.
		const int i = (int)std::floor(u / Cell) - oi, j = (int)std::floor(v / Cell) - oj;
		int room = 3;
		for (int k = 1; k <= 3 && room == 3; ++k)
			for (const int s : { -1, 1 })
				if (!shape(gu ? i + s * k : clampIndex(i, w), gu ? clampIndex(j, h) : j + s * k)) { room = k - 1; break; }
		move *= clamp((room + 0.5) * Cell / reach, 0, 1) * (room == 0 ? 0.3 : 1.0);
		const double small = 0.35 * noise(salt + 7, along / 14, across / 6);
		return gu ? V2{ u + move, v + small } : V2{ u + small, v + move };
	}

	namespace
	{
		/** Where between two points of a slab the line between their units runs, 0 to 1; -1 if they are in one unit. */
		double jointBetween(const Joints& js, Material m, V2 a, V2 b)
		{
			const Stuff& s = stuffOf(m);
			if (!s.across && !s.down) return -1;
			int64_t r0, r1, c0, c1;
			js.unitAt(m, a.x, a.y, r0, c0);
			js.unitAt(m, b.x, b.y, r1, c1);
			if (r0 == r1 && c0 == c1) return -1;
			const bool rows = r0 != r1;
			const double f0 = rows ? js.rowAt(m, a.x, a.y) : js.alongAt(m, a.x, a.y, r0), f1 = rows ? js.rowAt(m, b.x, b.y) : js.alongAt(m, b.x, b.y, r1);
			const double line = rows ? js.levelOf(m, std::max(r0, r1)) : js.jointOf(m, r0, std::max(c0, c1));
			return std::fabs(f1 - f0) < 1e-9 ? 0.5 : clamp((line - f0) / (f1 - f0), 0, 1);
		}
	}

	double Slab::lineU(int i, int j) const
	{
		const double u = (i + oi) * Cell, v = (j + oj + 0.5) * Cell;
		if (shape(i - 1, j) != shape(i, j)) return u;
		const Material m = bulkOf(*panel);
		const Frame f = frame(m, false);
		const double t = jointBetween(*joints, m, f.at(u - 0.5 * Cell, v), f.at(u + 0.5 * Cell, v));
		return t >= 0 ? u + (clamp(t, 0.08, 0.92) - 0.5) * Cell : u;
	}
	double Slab::lineV(int i, int j) const
	{
		const double u = (i + oi + 0.5) * Cell, v = (j + oj) * Cell;
		if (shape(i, j - 1) != shape(i, j)) return v;
		const Material m = bulkOf(*panel);
		const Frame f = frame(m, false);
		const double t = jointBetween(*joints, m, f.at(u, v - 0.5 * Cell), f.at(u, v + 0.5 * Cell));
		return t >= 0 ? v + (clamp(t, 0.08, 0.92) - 0.5) * Cell : v;
	}
	bool Slab::jointU(int i, int j) const { return shape(i - 1, j) && shape(i, j) && unitOf(i - 1, j) != unitOf(i, j); }
	bool Slab::jointV(int i, int j) const { return shape(i, j - 1) && shape(i, j) && unitOf(i, j - 1) != unitOf(i, j); }
	V2 Slab::node(int i, int j, bool soft, bool& free) const
	{
		const double u = (i + oi) * Cell, v = (j + oj) * Cell;
		const bool a = shape(i - 1, j - 1), b = shape(i, j - 1), c = shape(i - 1, j), d = shape(i, j);
		free = false;
		if (!panel->top.empty() && (a || b) && !(c && d))
		{
			const double top = panel->topAt(u);
			if (std::fabs(top - v) < 11) return { u, top };
		}
		const bool fixedU = a != b || c != d, fixedV = a != c || b != d;
		if (fixedU && fixedV) return { u, v };
		if (soft) { free = true; return { u, v }; }
		const Stuff& s = stuffOf(bulkOf(*panel));
		const bool units = (s.across || s.down) && s.family != Family::Rotten;      // rot parts wood in small blocks, but crumbles their corners
		const bool ju0 = units && jointU(i, j - 1), ju1 = units && jointU(i, j), jv0 = units && jointV(i - 1, j), jv1 = units && jointV(i, j);
		V2 p{ u, v };
		// On the joints that meet here, where there are any.
		if (ju0 || ju1) p.x = ju0 && ju1 ? 0.5 * (lineU(i, j - 1) + lineU(i, j)) : lineU(i, ju0 ? j - 1 : j);
		if (jv0 || jv1) p.y = jv0 && jv1 ? 0.5 * (lineV(i - 1, j) + lineV(i, j)) : lineV(jv0 ? i - 1 : i, j);
		if (s.family == Family::Wood)
		{
			const V2 q = warp(u, v);
			const bool gu = panel->grainAlongU > 0.5;
			if (gu) { p.x = q.x; if (!jv0 && !jv1) p.y = q.y; }
			else { p.y = q.y; if (!ju0 && !ju1) p.x = q.x; }
		}
		else free = !(ju0 || ju1 || jv0 || jv1 || fixedU || fixedV);
		if (fixedU) p.x = u;
		if (fixedV) p.y = v;
		return p;
	}
	void Slab::between(int i, int j, bool upright, bool soft, V2 a, V2 b, std::vector<V2>& out, bool& free) const
	{
		const double u = (i + oi) * Cell, v = (j + oj) * Cell;
		const Stuff& s = stuffOf(bulkOf(*panel));
		free = true;
		if (soft) { out.push_back((a + b) * 0.5); return; }
		const bool joint = (s.across || s.down) && s.family != Family::Rotten && (upright ? jointU(i, j) : jointV(i, j));
		if (s.family == Family::Wood)
		{
			free = false;
			if ((panel->grainAlongU > 0.5) == upright)                     // across the fibres
				for (const double t : { 0.25, 0.5, 0.75 }) out.push_back(upright ? warp(u, v + t * Cell) : warp(u + t * Cell, v));
			return;
		}
		if (joint)
		{
			free = false;
			const double line = upright ? lineU(i, j) : lineV(i, j);
			for (const double t : { 0.18, 0.82 }) out.push_back(upright ? V2{ line, lerp(a.y, b.y, t) } : V2{ lerp(a.x, b.x, t), line });
			return;
		}
		for (const double t : { 0.34, 0.67 }) out.push_back(a + (b - a) * t);
	}

	void Slab::outline(const std::function<bool(int, int)>& in, std::vector<Loop>& out) const
	{
		out.clear();
		const int nw = w + 1;
		std::vector<uint8_t> ways((size_t)nw * (h + 1), 0);              // which borders start at a node: right, up, left, down
		std::vector<uint8_t> inside((size_t)w * h);
		for (int j = 0; j < h; ++j) for (int i = 0; i < w; ++i) inside[(size_t)j * w + i] = in(i, j);
		const auto has = [&](int i, int j) { return i >= 0 && j >= 0 && i < w && j < h && inside[(size_t)j * w + i]; };
		for (int j = 0; j < h; ++j)
			for (int i = 0; i < w; ++i)
			{
				if (!has(i, j)) continue;
				if (!has(i, j - 1)) ways[(size_t)j * nw + i] |= 1;
				if (!has(i + 1, j)) ways[(size_t)j * nw + i + 1] |= 2;
				if (!has(i, j + 1)) ways[(size_t)(j + 1) * nw + i + 1] |= 4;
				if (!has(i - 1, j)) ways[(size_t)(j + 1) * nw + i] |= 8;
			}
		static const int Du[4] = { 1, 0, -1, 0 }, Dv[4] = { 0, 1, 0, -1 };
		std::vector<V2> mid;
		for (int start = 0; start < (int)ways.size(); ++start)
			while (ways[start])
			{
				Loop loop;
				int at = start, d = 0;
				while (!(ways[start] & (1 << d))) ++d;
				const auto softAt = [&](int i, int j)
				{
					if (!solid(i - 1, j - 1) || !solid(i, j - 1) || !solid(i - 1, j) || !solid(i, j)) return false;
					const size_t c = (size_t)j * w + i;
					const uint8_t leaf = cell[c] & (HalfFront | HalfBack);
					return leaf == (cell[c - 1] & (HalfFront | HalfBack)) && leaf == (cell[c - w] & (HalfFront | HalfBack)) && leaf == (cell[c - w - 1] & (HalfFront | HalfBack));
				};
				const auto saddle = [&](int i, int j) { const bool a = has(i - 1, j - 1), b = has(i, j - 1), c = has(i - 1, j), d = has(i, j); return a == d && b == c && a != b; };
				do
				{
					ways[at] &= ~(1 << d);
					const int i = at % nw, j = at / nw, i2 = i + Du[d], j2 = j + Dv[d];
					// The cell inside, on the left of the way, and the one across.
					const int ci = d == 0 ? i : d == 1 ? i - 1 : d == 2 ? i - 1 : i, cj = d == 0 ? j : d == 1 ? j : d == 2 ? j - 1 : j - 1;
					const int oiC = d == 1 ? i : d == 3 ? i - 1 : ci, ojC = d == 0 ? j - 1 : d == 2 ? j : cj;
					Point p;
					p.side = !shape(oiC, ojC) ? Made : solid(oiC, ojC) ? Layer : Broken;
					p.cell = cj * w + ci;
					p.other = oiC >= 0 && ojC >= 0 && oiC < w && ojC < h ? ojC * w + oiC : -1;
					const bool softA = softAt(i, j), softB = softAt(i2, j2);
					bool free = false;
					const V2 a = node(i, j, softA, free);
					p.u = a.x; p.v = a.y; p.loose = free && !saddle(i, j) ? softA ? 2 : 1 : 0;
					loop.points.push_back(p);
					if (p.side != Made)
					{
						mid.clear();
						const bool upright = d == 1 || d == 3, forward = d < 2;
						const V2 b = node(i2, j2, softB, free);
						const bool soft = p.side == Layer && !((cell[p.cell] ^ cell[p.other]) & (HalfFront | HalfBack));
						between(std::min(i, i2), std::min(j, j2), upright, soft, forward ? a : b, forward ? b : a, mid, free);
						if (!forward) std::reverse(mid.begin(), mid.end());
						for (const V2& m : mid) { p.u = m.x; p.v = m.y; p.loose = free ? soft ? 2 : 1 : 0; loop.points.push_back(p); }
					}
					at = j2 * nw + i2;
					// Left first, so two cells that only touch at a corner stay apart.
					int next = -1;
					for (const int turn : { 1, 0, 3 }) if (ways[at] & (1 << ((d + turn) & 3))) { next = (d + turn) & 3; break; }
					if (next < 0) break;
					d = next;
				} while (true);
				// Off the grid: where nothing guides a break, its stairs are smoothed away and it gets a roughness of its own.
				std::vector<Point>& q = loop.points;
				{
					const size_t n = q.size();
					bool any = false;
					for (const Point& p : q) any |= p.loose != 0;
					if (any)
					{
						std::vector<V2> was(n);
						for (int round = 0; round < 7; ++round)
						{
							for (size_t k = 0; k < n; ++k) was[k] = { q[k].u, q[k].v };
							for (size_t k = 0; k < n; ++k)
								if (q[k].loose)
								{
									const V2 m = (was[(k + n - 1) % n] + was[(k + 1) % n]) * 0.5;
									q[k].u = 0.5 * (q[k].u + m.x); q[k].v = 0.5 * (q[k].v + m.y);
								}
						}
						for (Point& p : q)
							if (p.loose == 1) { const V2 m = warp(p.u, p.v); p.u = m.x; p.v = m.y; }
							else if (p.loose == 2)
							{
								const double a = p.u, b = p.v;
								p.u += 1.3 * noise(salt + 15, a / 17, b / 17) + 0.45 * noise(salt + 17, a / 4, b / 4);
								p.v += 1.3 * noise(salt + 16, a / 17, b / 17) + 0.45 * noise(salt + 18, a / 4, b / 4);
							}
					}
				}
				// Without points that say nothing: twice the same place, or on a straight line between like edges.
				for (int rounds = 0; rounds < 2; ++rounds)
				{
					std::vector<Point> kept;
					kept.reserve(q.size());
					const size_t n = q.size();
					for (size_t k = 0; k < n; ++k)
					{
						const Point &a = kept.empty() ? q[(k + n - 1) % n] : kept.back(), &b = q[k], &c = q[(k + 1) % n];
						const double abx = b.u - a.u, aby = b.v - a.v, bcx = c.u - b.u, bcy = c.v - b.v;
						if (abx * abx + aby * aby < 0.0025) { if (!kept.empty()) { kept.back().side = b.side; kept.back().cell = b.cell; kept.back().other = b.other; } else kept.push_back(b); continue; }
						const bool same = a.side == b.side && cell[a.cell] == cell[b.cell] && (a.side != Layer || cell[a.other] == cell[b.other]);
						if (same && std::fabs(abx * bcy - aby * bcx) < 0.02 * std::sqrt((abx * abx + aby * aby) * (bcx * bcx + bcy * bcy)) + 1e-9 && abx * bcx + aby * bcy > 0) continue;
						kept.push_back(b);
					}
					q.swap(kept);
				}
				if (q.size() < 3) continue;
				for (size_t k = 0; k < q.size(); ++k) { const Point &a = q[k], &b = q[(k + 1) % q.size()]; loop.area += 0.5 * (a.u * b.v - b.u * a.v); }
				if (std::fabs(loop.area) > 1.0) out.push_back(std::move(loop));
			}
	}

	// ---- Polygons to triangles --------------------------------------------------------------------------------------
	// Ear clipping on a linked ring, with holes joined to the outside by bridges and a space-filling curve to find the
	// points near an ear: the method of Mapbox's earcut (after Held 2001 and Eberly's notes), written anew.

	namespace
	{
		struct Ear
		{
			struct N { int i; double x, y; int prev, next; uint32_t z; int pz, nz; };
			std::vector<N> n;
			double minX = 0, minY = 0, scale = 0;

			static double area(const N& p, const N& q, const N& r) { return (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y); }
			static bool same(const N& a, const N& b) { return a.x == b.x && a.y == b.y; }
			static bool within(double ax, double ay, double bx, double by, double cx, double cy, double px, double py)
			{
				return (cx - px) * (ay - py) >= (ax - px) * (cy - py) && (ax - px) * (by - py) >= (bx - px) * (ay - py) && (bx - px) * (cy - py) >= (cx - px) * (by - py);
			}
			int add(int i, double x, double y, int last)
			{
				const int k = (int)n.size();
				n.push_back({ i, x, y, k, k, 0, -1, -1 });
				if (last >= 0) { n[k].next = n[last].next; n[k].prev = last; n[n[last].next].prev = k; n[last].next = k; }
				return k;
			}
			void drop(int k) { n[n[k].next].prev = n[k].prev; n[n[k].prev].next = n[k].next; if (n[k].pz >= 0) n[n[k].pz].nz = n[k].nz; if (n[k].nz >= 0) n[n[k].nz].pz = n[k].pz; }
			int clean(int start, int end = -1)
			{
				if (start < 0) return start;
				if (end < 0) end = start;
				int p = start; bool again;
				do
				{
					again = false;
					if (same(n[p], n[n[p].next]) || area(n[n[p].prev], n[p], n[n[p].next]) == 0)
					{
						drop(p); p = end = n[p].prev;
						if (p == n[p].next) break;
						again = true;
					}
					else p = n[p].next;
				} while (again || p != end);
				return end;
			}
			static int sign(double v) { return v > 0 ? 1 : v < 0 ? -1 : 0; }
			static bool on(const N& p, const N& q, const N& r) { return q.x <= std::max(p.x, r.x) && q.x >= std::min(p.x, r.x) && q.y <= std::max(p.y, r.y) && q.y >= std::min(p.y, r.y); }
			static bool crosses(const N& p1, const N& q1, const N& p2, const N& q2)
			{
				const int o1 = sign(area(p1, q1, p2)), o2 = sign(area(p1, q1, q2)), o3 = sign(area(p2, q2, p1)), o4 = sign(area(p2, q2, q1));
				return (o1 != o2 && o3 != o4) || (!o1 && on(p1, p2, q1)) || (!o2 && on(p1, q2, q1)) || (!o3 && on(p2, p1, q2)) || (!o4 && on(p2, q1, q2));
			}
			bool locally(int a, int b) const
			{
				const N &A = n[a], &B = n[b], &P = n[A.prev], &Q = n[A.next];
				return area(P, A, Q) < 0 ? area(A, B, Q) >= 0 && area(A, P, B) >= 0 : area(A, B, P) < 0 || area(A, Q, B) < 0;
			}
			int split(int a, int b)
			{
				const int a2 = (int)n.size(); n.push_back({ n[a].i, n[a].x, n[a].y, 0, 0, 0, -1, -1 });
				const int b2 = (int)n.size(); n.push_back({ n[b].i, n[b].x, n[b].y, 0, 0, 0, -1, -1 });
				const int an = n[a].next, bp = n[b].prev;
				n[a].next = b; n[b].prev = a;
				n[a2].next = an; n[an].prev = a2;
				n[b2].next = a2; n[a2].prev = b2;
				n[bp].next = b2; n[b2].prev = bp;
				return b2;
			}
			uint32_t curve(double x, double y) const
			{
				const auto spread = [](uint32_t v) { v = (v | (v << 8)) & 0x00FF00FF; v = (v | (v << 4)) & 0x0F0F0F0F; v = (v | (v << 2)) & 0x33333333; return (v | (v << 1)) & 0x55555555; };
				return spread((uint32_t)((x - minX) * scale)) | (spread((uint32_t)((y - minY) * scale)) << 1);
			}
			void index(int start)
			{
				std::vector<int> all;
				int p = start;
				do { n[p].z = curve(n[p].x, n[p].y); all.push_back(p); p = n[p].next; } while (p != start);
				std::sort(all.begin(), all.end(), [&](int a, int b) { return n[a].z < n[b].z; });
				for (size_t k = 0; k < all.size(); ++k) { n[all[k]].pz = k ? all[k - 1] : -1; n[all[k]].nz = k + 1 < all.size() ? all[k + 1] : -1; }
			}
			bool ear(int e) const
			{
				const N &a = n[n[e].prev], &b = n[e], &c = n[n[e].next];
				if (area(a, b, c) >= 0) return false;
				const double x0 = std::min({ a.x, b.x, c.x }), y0 = std::min({ a.y, b.y, c.y }), x1 = std::max({ a.x, b.x, c.x }), y1 = std::max({ a.y, b.y, c.y });
				const auto blocks = [&](int k)
				{
					const N& p = n[k];
					return k != n[e].prev && k != n[e].next && k != e && p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 && !same(p, a) && !same(p, c)
						&& within(a.x, a.y, b.x, b.y, c.x, c.y, p.x, p.y) && area(n[p.prev], p, n[p.next]) >= 0;
				};
				if (scale <= 0)
				{
					for (int p = n[n[e].next].next; p != n[e].prev; p = n[p].next) if (blocks(p)) return false;
					return true;
				}
				const uint32_t z0 = curve(x0, y0), z1 = curve(x1, y1);
				for (int p = n[e].pz; p >= 0 && n[p].z >= z0; p = n[p].pz) if (blocks(p)) return false;
				for (int p = n[e].nz; p >= 0 && n[p].z <= z1; p = n[p].nz) if (blocks(p)) return false;
				return true;
			}
			int cure(int start, std::vector<uint32_t>& out)
			{
				int p = start;
				do
				{
					const int a = n[p].prev, b = n[n[p].next].next;
					if (!same(n[a], n[b]) && crosses(n[a], n[p], n[n[p].next], n[b]) && locally(a, b) && locally(b, a))
					{
						out.push_back(n[a].i); out.push_back(n[p].i); out.push_back(n[b].i);
						drop(n[p].next); drop(p);
						p = start = b;
					}
					p = n[p].next;
				} while (p != start);
				return clean(p);
			}
			bool diagonal(int a, int b) const
			{
				const N &A = n[a], &B = n[b];
				if (n[A.next].i == B.i || n[A.prev].i == B.i) return false;
				int p = a;
				do { const N &q = n[p], &r = n[q.next]; if (q.i != A.i && r.i != A.i && q.i != B.i && r.i != B.i && crosses(q, r, A, B)) return false; p = q.next; } while (p != a);
				if (!locally(a, b) || !locally(b, a)) return false;
				bool in = false; const double x = 0.5 * (A.x + B.x), y = 0.5 * (A.y + B.y);
				p = a;
				do { const N &q = n[p], &r = n[q.next]; if ((q.y > y) != (r.y > y) && r.y != q.y && x < (r.x - q.x) * (y - q.y) / (r.y - q.y) + q.x) in = !in; p = q.next; } while (p != a);
				return in && (area(n[A.prev], A, n[B.prev]) != 0 || area(A, n[B.prev], B) != 0);
			}
			void clip(int e, std::vector<uint32_t>& out, int pass = 0)
			{
				if (e < 0) return;
				if (pass == 0 && scale > 0) index(e);
				int stop = e;
				while (n[e].prev != n[e].next)
				{
					const int prev = n[e].prev, next = n[e].next;
					if (ear(e))
					{
						out.push_back(n[prev].i); out.push_back(n[e].i); out.push_back(n[next].i);
						drop(e);
						e = stop = n[next].next;
						continue;
					}
					e = next;
					if (e != stop) continue;
					if (pass == 0) clip(clean(e), out, 1);
					else if (pass == 1) clip(cure(clean(e), out), out, 2);
					else
					{                                                       // cut the ring in two and go on with both
						int a = e;
						do
						{
							for (int b = n[n[a].next].next; b != n[a].prev; b = n[b].next)
								if (n[a].i != n[b].i && diagonal(a, b))
								{
									int c = split(a, b);
									a = clean(a, n[a].next); c = clean(c, n[c].next);
									clip(a, out, 0); clip(c, out, 0);
									return;
								}
							a = n[a].next;
						} while (a != e);
					}
					break;
				}
			}
			int bridge(int hole, int outer) const
			{
				int p = outer, m = -1;
				const double hx = n[hole].x, hy = n[hole].y; double qx = -1e18;
				do
				{
					const N &a = n[p], &b = n[a.next];
					if (hy <= a.y && hy >= b.y && b.y != a.y)
					{
						const double x = a.x + (hy - a.y) * (b.x - a.x) / (b.y - a.y);
						if (x <= hx && x > qx) { qx = x; m = a.x < b.x ? p : a.next; if (x == hx) return m; }
					}
					p = a.next;
				} while (p != outer);
				if (m < 0) return -1;
				const int stop = m; const double mx = n[m].x, my = n[m].y; double best = 1e18;
				p = m;
				do
				{
					const N& a = n[p];
					if (hx >= a.x && a.x >= mx && hx != a.x && within(hy < my ? hx : qx, hy, mx, my, hy < my ? qx : hx, hy, a.x, a.y))
					{
						const double t = std::fabs(hy - a.y) / (hx - a.x);
						if (locally(p, hole) && (t < best || (t == best && (a.x > n[m].x || (a.x == n[m].x && area(n[n[m].prev], n[m], n[a.prev]) < 0 && area(n[a.next], n[m], n[n[m].next]) < 0))))) { m = p; best = t; }
					}
					p = a.next;
				} while (p != stop);
				return m;
			}
		};
	}

	void triangulate(const std::vector<const Loop*>& loops, std::vector<V2>& points, std::vector<uint32_t>& triangles)
	{
		points.clear(); triangles.clear();
		if (loops.empty()) return;
		Ear e;
		size_t total = 0;
		for (const Loop* l : loops) total += l->points.size();
		e.n.reserve(total * 2 + 16);
		points.reserve(total);
		const auto ring = [&](const Loop& l, bool reverse)
		{
			const int first = (int)points.size(), n = (int)l.points.size();
			for (const Point& p : l.points) points.push_back({ p.u, p.v });
			int last = -1;
			for (int k = 0; k < n; ++k) { const int i = first + (reverse ? n - 1 - k : k); last = e.add(i, points[i].x, points[i].y, last); }
			return last >= 0 && Ear::same(e.n[last], e.n[e.n[last].next]) ? (e.drop(last), e.n[last].next) : last;
		};
		// The clipping wants the outside clockwise and holes the other way (its area() is negative inside).
		int outer = ring(*loops[0], loops[0]->area < 0);
		std::vector<int> queue;
		for (size_t k = 1; k < loops.size(); ++k)
		{
			int s = ring(*loops[k], loops[k]->area > 0), p = s, left = s;
			do { if (e.n[p].x < e.n[left].x || (e.n[p].x == e.n[left].x && e.n[p].y < e.n[left].y)) left = p; p = e.n[p].next; } while (p != s);
			queue.push_back(left);
		}
		std::sort(queue.begin(), queue.end(), [&](int a, int b) { return e.n[a].x < e.n[b].x; });
		for (const int q : queue)
		{
			const int b = e.bridge(q, outer);
			if (b < 0) continue;
			const int r = e.split(b, q);
			e.clean(r, e.n[r].next);
			outer = e.clean(b, e.n[b].next);
		}
		if (total > 80)
		{
			double x1 = -1e18, y1 = -1e18; e.minX = e.minY = 1e18;
			for (const V2& p : points) { e.minX = std::min(e.minX, p.x); e.minY = std::min(e.minY, p.y); x1 = std::max(x1, p.x); y1 = std::max(y1, p.y); }
			const double size = std::max(x1 - e.minX, y1 - e.minY);
			e.scale = size > 0 ? 32767 / size : 0;
		}
		e.clip(e.clean(outer), triangles);
	}

	// ---- Surfaces ---------------------------------------------------------------------------------------------------

	/** Along its lower edge; the beam under a stair only at its foot. */
	bool Slab::onGround(int i, int j) const { return panel->grounded && j < 3 && (std::fabs(panel->U.z) < 0.2 || std::fabs(panel->U.z) > 0.98 || i < 6 || panel->kind != Kind::Beam); }

	void Slab::lights(bool inside, uint8_t& front, uint8_t& back) const
	{
		const Panel& P = *panel;
		front = back = 255;
		if (P.building >= 0 && inside)
			switch (P.kind)
			{
			case Kind::Wall: back = 95; if (P.inner || (P.thick < 20 && P.front == GreyPlaster)) front = 95; break;
			case Kind::Roof: back = 80; break;
			case Kind::Floor: front = 110; back = 80; break;
			case Kind::Beam: case Kind::Prop: front = P.frame && !P.inner ? 255 : 100; back = 100; break;       // the beam at the edge of a frame looks out
			case Kind::Step: if (P.front != Cobble && P.front != Ashlar) front = back = 110; break;
			case Kind::Door: front = 200; back = 150; break;
			case Kind::Trim: if (P.core == Glass) { back = 95; if (P.inner) front = 95; } break;      // a pane's back looks into the room
			default: break;
			}
	}
	uint8_t Slab::damp(double v) const { return (uint8_t)(204 * clamp(panel->moss * (1.12 - 0.5 * v / std::max(1.0, panel->height)), 0.0, 1.0)); }

	void Slab::mesh(const V3& origin, bool inside, Mesh& out) const
	{
		if (!solids) return;
		const Panel& P = *panel;
		const double T = P.thick;
		const bool lf = layered(false), lb = layered(true);
		uint8_t frontLight, backLight;
		lights(inside, frontLight, backLight);
		const uint8_t sideLight = (uint8_t)((frontLight + backLight) / 2);
		// What a break shows is not what the weathered face shows (SKIN in unreal/setup_village.py): rock in the colour of
		// sandstone, baked clay full of grit, the grey stone of the oldest walls.
		const auto shown = [&](Material m, uint8_t broken)
		{
			if (m == Rock) return (uint8_t)(P.front == Ashlar || P.front == MossyAshlar ? ShownSandstone : m);
			if (broken <= 200) return (uint8_t)m;                                // the next leaf of the wall is laid like the first one
			return (uint8_t)(m == RedBrick || m == WhiteBrick || m == MossyBrick ? ShownClay : m == OldBrick || m == MossyStone || m == GreyStone || m == FieldStone ? ShownGreyStone : m);
		};
		const bool mirrored = (P.U.cross(P.V).dot(P.N) < 0) != WindingOut;       // which way round the front's triangles go

		const auto put = [&](double u, double v, double t, const V3& n, const V3& a, const V3& b, V2 tex, Material m, uint8_t light, uint8_t broken, uint8_t crack)
		{
			const V3 p = P.at(u, v, t) - origin;
			out.vertices.push_back({ (float)p.x, (float)p.y, (float)p.z, (float)n.x, (float)n.y, (float)n.z, (float)a.x, (float)a.y, (float)a.z, (float)b.x, (float)b.y, (float)b.z,
				(float)tex.x, (float)tex.y, shown(m, broken), light, broken, crack });
		};
		// Which way the texture grows on a face spanned by U and V.
		const auto axes = [](const Frame& f, const V3& u, const V3& v, V3& a, V3& b) { if (f.turned) { a = v; b = u; } else { a = u; b = v * -1; } };

		std::vector<Loop> loops;
		std::vector<V2> points; std::vector<uint32_t> tris;
		const auto face = [&](const std::function<bool(int, int)>& in, bool back, double t, Material m, uint8_t broken)
		{
			outline(in, loops);
			const Frame f = frame(m, back);
			V3 a, b;
			axes(f, P.U, P.V, a, b);
			const V3 n = back ? P.N * -1 : P.N;
			std::vector<std::vector<const Loop*>> groups;
			for (const Loop& l : loops) if (l.area > 0) groups.push_back({ &l });
			for (const Loop& l : loops)
			{
				if (l.area > 0) continue;
				std::vector<const Loop*>* home = nullptr;
				for (auto& g : groups)
				{
					bool in2 = false;
					const std::vector<Point>& q = g[0]->points;
					// Its first few points, since one of them may lie on the outline.
					int votes = 0;
					for (size_t s = 0; s < l.points.size() && s < 9; s += 3)
					{
						in2 = false;
						const Point& p = l.points[s];
						for (size_t k = 0, o = q.size() - 1; k < q.size(); o = k++)
							if ((q[k].v > p.v) != (q[o].v > p.v) && p.u < (q[o].u - q[k].u) * (p.v - q[k].v) / (q[o].v - q[k].v) + q[k].u) in2 = !in2;
						votes += in2 ? 1 : -1;
					}
					if (votes > 0 && (!home || g[0]->area < (*home)[0]->area)) home = &g;
				}
				if (home) home->push_back(&l);
			}
			for (const auto& g : groups)
			{
				triangulate(g, points, tris);
				const uint32_t first = (uint32_t)out.vertices.size();
				for (const V2& p : points) put(p.x, p.y, t, n, a, b, f.at(p.x, p.y), m, back ? backLight : frontLight, broken, back && P.building >= 0 && (P.kind == Kind::Wall || P.frame) ? (uint8_t)0 : damp(p.y));
				for (size_t k = 0; k + 2 < tris.size(); k += 3)
				{
					out.indices.push_back(first + tris[k]);
					out.indices.push_back(first + tris[k + (back != mirrored ? 2 : 1)]);
					out.indices.push_back(first + tris[k + (back != mirrored ? 1 : 2)]);
				}
			}
		};
		const auto folds = [&](Material m, uint8_t broken) { return !broken && T > 12 && built(stuffOf(m).family) && P.kind != Kind::Roof; };
		// A strip between two places of the outline, from depth t0 to t1, with a hard normal of its own.
		const auto wall = [&](const V3 (&q)[4], const V2 (&uv)[4], const double (&t)[4], const V2& way, Material m, uint8_t light, uint8_t broken)
		{
			const V3 d0 = q[2] - q[0], d1 = q[3] - q[1];
			V3 n = d0.cross(d1);
			if (n.length() < 1e-9) return;
			n = n.unit();
			const V3 outward = P.U * way.y + P.V * -way.x;
			const bool flip = n.dot(outward) < 0;
			if (flip) n = n * -1;
			const Frame f = frame(m, false);
			const bool sideways = std::fabs(way.y) > std::fabs(way.x);       // the side looks along U: it is spanned by the depth and V
			// The front's stones go on round the corner.  The top of a wall is seen from both sides, so there they go on from both.
			const bool far = !sideways && folds(m, broken) && t[0] + t[2] > T;
			const double s = ((sideways ? way.y > 0 : way.x < 0) ? 1 : -1) * (far ? -1 : 1);
			V3 a, b;
			axes(f, sideways ? P.N * -s : P.U, sideways ? P.V : P.N * -s, a, b);
			const uint32_t first = (uint32_t)out.vertices.size();
			for (int k = 0; k < 4; ++k)
			{
				const double in = far ? T - t[k] : t[k], on = far ? -s : s;
				const V2 tex = sideways ? f.at(uv[k].x + on * in, uv[k].y) : f.at(uv[k].x, uv[k].y + on * in);
				const uint8_t wet = broken || stuffOf(m).family == Family::Wood ? 0 : (uint8_t)(damp(uv[k].y) * (P.kind == Kind::Wall && P.building >= 0 ? clamp(1.0 - t[k] / T, 0.0, 1.0) : 1.0));
				out.vertices.push_back({ (float)q[k].x, (float)q[k].y, (float)q[k].z, (float)n.x, (float)n.y, (float)n.z, (float)a.x, (float)a.y, (float)a.z, (float)b.x, (float)b.y, (float)b.z,
					(float)tex.x, (float)tex.y, shown(m, broken), light, broken, wet });
			}
			for (const uint32_t k : { 0u, 1u, 2u, 0u, 2u, 3u }) out.indices.push_back(first + k);
			if (WindingOut != flip) for (size_t k = out.indices.size() - 6; k < out.indices.size(); k += 3) std::swap(out.indices[k + 1], out.indices[k + 2]);
		};

		// All round, a break is rough: rows of points between the faces, moved a little.
		const Family fam = family();
		const double shake = std::min(fam == Family::Stone ? 2.4 : 1.6, 0.13 * T);
		const bool gu = P.grainAlongU > 0.5;
		const auto rough = [&](const Point& p, double t, bool still)
		{
			if (still) return V2{ p.u, p.v };
			const double a = p.u + 0.7 * t, b = p.v - 0.6 * t;
			double du = shake * facet(salt + 41, a / 7, b / 7 + t / 5), dv = shake * facet(salt + 42, a / 7 + t / 5, b / 7);
			if (fam == Family::Wood) { (gu ? du : dv) *= 2.2; (gu ? dv : du) *= 0.3; }
			return V2{ p.u + du, p.v + dv };
		};
		/** The side of the outline between two depths, along the edge from a to b. */
		const auto edge = [&](const Point& z, const Point& a, const Point& b, double t0, double t1, bool broken, const V2& way, Material m, uint8_t mark)
		{
			const double d = t1 - t0;
			const int parts = !broken ? (std::fabs(way.y) <= std::fabs(way.x) && folds(m, mark) ? 2 : 1) : d > 24 ? 4 : d > 10 ? 3 : d > 4.5 ? 2 : 1;
			for (int r = 0; r < parts; ++r)
			{
				const double s0 = t0 + d * r / parts, s1 = t0 + d * (r + 1) / parts;
				const V2 a0 = rough(a, s0, r == 0 || z.side == Made), b0 = rough(b, s0, r == 0 || b.side == Made);
				const V2 a1 = rough(a, s1, r + 1 == parts || z.side == Made), b1 = rough(b, s1, r + 1 == parts || b.side == Made);
				const V3 q[4] = { P.at(a0.x, a0.y, s0) - origin, P.at(b0.x, b0.y, s0) - origin, P.at(b1.x, b1.y, s1) - origin, P.at(a1.x, a1.y, s1) - origin };
				const V2 uv[4] = { a0, b0, b1, a1 };
				const double t4[4] = { s0, s0, s1, s1 };
				wall(q, uv, t4, way, m, sideLight, mark);
			}
		};
		const auto isSolid = [&](int i, int j) { return (cell[(size_t)j * w + i] & Solid) != 0; };
		const Material core = P.core;
		for (const bool back : { false, true })
		{
			int has[3] = { 0, 0, 0 };
			if (!touched && !lf && !lb) has[0] = 1;
			else for (const uint8_t c : cell) if (c & Solid) ++has[level(c, back)];
			for (int l = 0; l < 3; ++l)
			{
				if (!has[l]) continue;
				const double t = back ? T - depth(l) : depth(l);
				if (!has[(l + 1) % 3] && !has[(l + 2) % 3]) { face(isSolid, back, t, l == 0 ? layer(back) : l == 1 ? under() : core, l == 0 ? 0 : l == 1 ? 60 : 200); continue; }
				face([&](int i, int j) { const uint8_t c = cell[(size_t)j * w + i]; return (c & Solid) && level(c, back) == l; }, back, t, l == 0 ? layer(back) : l == 1 ? under() : core, l == 0 ? 0 : l == 1 ? 60 : 200);
				// The edge of what is still there, seen from the part that lies deeper.
				if (!l) continue;
				for (const Loop& o : loops)
					for (size_t k = 0; k < o.points.size(); ++k)
					{
						const Point &z = o.points[(k + o.points.size() - 1) % o.points.size()], &a = o.points[k], &b = o.points[(k + 1) % o.points.size()];
						if (a.side != Layer) continue;
						const int m = level(cell[a.other], back);
						if (m >= l) continue;
						const double d0 = depth(m), d1 = depth(l);
						edge(z, a, b, back ? T - d1 : d0, back ? T - d0 : d1, l == 2, V2{ a.u - b.u, a.v - b.v }, l == 2 ? core : layer(back), l == 2 ? 255 : 40);
					}
			}
		}

		outline(isSolid, loops);
		for (const Loop& l : loops)
		{
			const size_t n = l.points.size();
			for (size_t k = 0; k < n; ++k)
			{
				const Point &z = l.points[(k + n - 1) % n], &a = l.points[k], &b = l.points[(k + 1) % n];
				const uint8_t c = cell[a.cell];
				const bool broken = a.side == Broken;
				const Material m = broken ? core : P.kind == Kind::Roof ? core : lf ? P.front : core == Rock ? P.front : core;
				double t0 = depth(level(c, false));
				if (P.kind == Kind::Roof && lf && !level(c, false))
				{                                                             // the tiles, and the boards they lie on
					edge(z, a, b, 0, depth(1), broken, V2{ b.u - a.u, b.v - a.v }, P.front, broken ? 40 : 0);
					t0 = depth(1);
				}
				edge(z, a, b, t0, T - depth(level(c, true)), broken, V2{ b.u - a.u, b.v - a.v }, m, broken ? 255 : 0);
			}
		}

		// Cracks that did not cut anything loose yet: thin dark lines on both faces.
		if (!touched || loose) return;
		std::vector<V2> line;
		const Stuff& bulk = stuffOf(bulkOf(P));
		const bool whole = blocky(fam) && (bulk.across || bulk.down);
		// A crack gapes where it runs into a hole and closes to nothing at its tip.
		const auto gape = [&](int ni, int nj)
		{
			for (const int k : { 0, 1, 2, 3 })
				if (const int i = ni - k % 2, j = nj - k / 2; i >= 0 && j >= 0 && i < w && j < h && !solid(i, j)) return 1.7;
			const auto runs = [&](const std::vector<uint8_t>& way, int i, int j) { return i >= 0 && j >= 0 && i < w && j < h && way[(size_t)j * w + i] ? 1 : 0; };
			const int n = runs(crackRight, ni - 1, nj) + runs(crackRight, ni - 1, nj - 1) + runs(crackUp, ni, nj - 1) + runs(crackUp, ni - 1, nj - 1);
			return n < 2 ? 0.12 : std::max(0.35, 0.8 + 0.9 * noise(salt + 62, (ni + oi) / 4.0, (nj + oj) / 4.0));
		};
		for (int j = 0; j < h; ++j)
			for (int i = 0; i < w; ++i)
				for (const bool up : { false, true })
				{
					const size_t c = (size_t)j * w + i;
					if (!(up ? crackUp : crackRight)[c] || !solid(i, j) || !solid(up ? i : i + 1, up ? j + 1 : j)) continue;
					if (whole)                              // cracks show in the joints, and across a brick only now and then
						if (const int64_t unit = unitOf(i, j); unit == unitOf(up ? i : i + 1, up ? j + 1 : j) && (up || unitHash(hashOf(salt, 54, (uint64_t)unit)) > (fam == Family::Brick ? 0.5 : 0.25) || (i + unit) % 3)) continue;
					if (fam == Family::Rotten && (P.grainAlongU > 0.5) != up && (i + 3 * j) % 7) continue;      // the cracks one sees in rot run with the fibres
					// Along the grain a board opens in a few long splits, not beside every fibre.
					if (fam == Family::Wood && (P.grainAlongU > 0.5) == up)
						if (unitHash(hashOf(salt, 55, (uint64_t)((up ? j + oj : i + oi) + 4096))) > 0.3 && !(unitOf(i, j) != unitOf(up ? i : i + 1, up ? j + 1 : j))) continue;
					// Across the grain it snaps in one place: of a stack of short cracks only the first shows.
					if (fam == Family::Wood && (P.grainAlongU > 0.5) != up)
					{
						bool stacked = false;
						for (int back = 1; back <= 6 && !stacked; ++back)
							stacked = up ? j >= back && crackUp[c - (size_t)back * w] : i >= back && crackRight[c - back];
						if (stacked) continue;
					}
					const int ni = up ? i : i + 1, nj = up ? j + 1 : j;
					bool free;
					const V2 a = node(ni, nj, false, free), b = up ? node(ni + 1, nj, false, free) : node(ni, nj + 1, false, free);
					line.clear();
					line.push_back(a);
					between(ni, nj, !up, false, a, b, line, free);
					line.push_back(b);
					for (const bool back : { false, true })
					{
						if (level(cell[c], back) == 2) continue;      // a rough break hides them
						const double in = depth(level(cell[c], back)) - 0.2, t = back ? T - in : in;
						const V3 nn = back ? P.N * -1 : P.N;
						// In plaster a crack only follows the joints behind it roughly, and some do not show at all.  The same in what was cast
						// or rolled out in one piece, concrete, asphalt or linoleum: there is no joint for a crack to follow, so it wanders.
						const bool skin = (level(cell[c], back) == 0 && layered(back) && stuffOf(layer(back)).family == Family::Plaster) || (!whole && fam != Family::Wood && bulkOf(P) >= NumVillageMaterials);
						if (skin && noise(salt + 57, i / 5.0, j / 5.0) > 0.1) continue;
						const auto wander = [&](const V2& p) { return fam == Family::Rotten ? V2{ p.x + 1.5 * noise(salt + 58, p.x / 13, p.y / 13) + 0.5 * noise(salt + 59, p.x / 3, p.y / 3), p.y + 1.5 * noise(salt + 60, p.x / 13, p.y / 13) + 0.5 * noise(salt + 61, p.x / 3, p.y / 3) } : skin ? V2{ p.x + 2.6 * noise(salt + 58, p.x / 11, p.y / 11) + 0.9 * noise(salt + 59, p.x / 3, p.y / 3), p.y + 2.6 * noise(salt + 60, p.x / 11, p.y / 11) + 0.9 * noise(salt + 61, p.x / 3, p.y / 3) } : p; };
						const double fine = skin ? 0.13 : fam == Family::Wood && (P.grainAlongU > 0.5) != up ? 0.09 : 0.24, wa = gape(ni, nj), wb = up ? gape(ni + 1, nj) : gape(ni, nj + 1), pieces = (double)line.size() - 1;
						for (size_t k = 0; k + 1 < line.size(); ++k)
						{
							const V2 p0 = wander(line[k]), p1 = wander(line[k + 1]);
							const V2 side = (p1 - p0).unit().side(), s0 = side * (fine * (wa + (wb - wa) * k / pieces)), s1 = side * (fine * (wa + (wb - wa) * (k + 1) / pieces));
							const V2 q[4] = { p0 - s0, p1 - s1, p1 + s1, p0 + s0 };
							const uint32_t first = (uint32_t)out.vertices.size();
							for (const V2& p : q) put(p.x, p.y, t, nn, P.U, P.V * -1, { p.x / 200, p.y / 200 }, core, back ? backLight : frontLight, 0, 255);
							for (const uint32_t o : { 0u, 1u, 2u, 0u, 2u, 3u }) out.indices.push_back(first + o);
							if (back != mirrored) for (size_t o = out.indices.size() - 6; o < out.indices.size(); o += 3) std::swap(out.indices[o + 1], out.indices[o + 2]);
						}
					}
				}
	}

	namespace
	{
		/** How a stone of a material stands out of its wall: how far (cm), how wide the joint beside it is, and how much of its corners is worn off. */
		struct Stand { double out, joint, round; };
		Stand standOf(Material m)
		{
			switch (m)
			{
			case OldBrick: case MossyStone: return { 1.3, 0.75, 0.10 };
			case RedBrick: case MossyBrick: case WhiteBrick: return { 0.75, 0.5, 0 };
			case Ashlar: case MossyAshlar: return { 1.7, 0.8, 0.06 };
			case GreyStone: return { 1.9, 0.8, 0.13 };
			case FieldStone: return { 2.7, 1.0, 0.18 };
			case Cobble: return { 1.0, 0.9, 0.2 };
			case ClayTile: return { 2.0, 0.35, 0 };
			case SlateTile: return { 1.3, 0.25, 0 };
			default: return { 0, 0, 0 };
			}
		}
	}

	bool Slab::raises(bool back) const
	{
		const Panel& P = *panel;
		if (loose || (P.kind != Kind::Wall && P.kind != Kind::Garden && P.kind != Kind::Chimney && P.kind != Kind::Step && P.kind != Kind::Roof)) return false;
		if (P.kind == Kind::Roof) return !back && stuffOf(P.front).family == Family::Tile;
		return standOf(layer(back)).out > 0 || standOf(P.core).out > 0;
	}

	void Slab::raise(const V3& origin, bool inside, bool back, Mesh& out) const
	{
		const Panel& P = *panel;
		if (!solids || !raises(back)) return;
		uint8_t frontLight, backLight;
		lights(inside, frontLight, backLight);
		const bool mirrored = (P.U.cross(P.V).dot(P.N) < 0) != WindingOut;
		for (int l = 0; l < 3; ++l)
		{
			if (l && !touched && !layered(back)) continue;
			const Material m = l == 0 ? layer(back) : l == 1 ? under() : P.core;
			const Stuff& s = stuffOf(m);
			const Stand how = standOf(m);
			if (how.out <= 0 || !s.across || !s.down || (P.kind == Kind::Roof) != (s.family == Family::Tile) || (s.family == Family::Tile && (back || l))) continue;
			const Frame f = frame(m, back);
			const double k = 1.0 / s.tile, sink = depth(l), W = P.width, H = P.height;
			const V3 n = back ? P.N * -1 : P.N, a = f.turned ? P.V : P.U, b = f.turned ? P.U : P.V * -1;
			const uint8_t light = back ? backLight : frontLight, broken = l == 0 ? 0 : l == 1 ? 60 : 200;
			const bool dry = back && P.kind == Kind::Wall && P.building >= 0;
			/** A place on the slab from one in the texture. */
			const auto place = [&](double x, double y) { return f.turned ? V2{ (y - f.v0) / k, (x - f.u0) / k } : V2{ (x - f.u0) / k, (f.v0 - y) / k }; };
			const V2 corner[4] = { f.at(0, 0), f.at(W, 0), f.at(0, H), f.at(W, H) };
			double r0 = 1e18, r1 = -1e18;
			for (const V2& c : corner) { const double r = joints->rowAt(m, c.x, c.y); r0 = std::min(r0, r); r1 = std::max(r1, r); }
			for (int64_t row = (int64_t)std::floor(r0) - 1; row <= (int64_t)std::floor(r1) + 1; ++row)
			{
				double c0 = 1e18, c1 = -1e18;
				for (const V2& c : corner) { const double o = joints->alongAt(m, c.x, c.y, row); c0 = std::min(c0, o); c1 = std::max(c1, o); }
				const double low = (joints->levelOf(m, row) - joints->shiftV[m]) / s.down, high = (joints->levelOf(m, row + 1) - joints->shiftV[m]) / s.down;
				const double shift = joints->shiftU[m] + fraction(row * s.bond);
				for (int64_t unit = (int64_t)std::floor(c0) - 1; unit <= (int64_t)std::floor(c1) + 1; ++unit)
				{
					const double from = (joints->jointOf(m, row, unit) - shift) / s.across, to = (joints->jointOf(m, row, unit + 1) - shift) / s.across;
					const V2 p = s.upright ? place(low, from) : place(from, low), q = s.upright ? place(high, to) : place(to, high);
					double u0 = std::min(p.x, q.x), u1 = std::max(p.x, q.x), v0 = std::min(p.y, q.y), v1 = std::max(p.y, q.y);
					if (u1 < 2 || v1 < 2 || u0 > W - 2 || v0 > H - 2) continue;
					// Its cells: all of them there, or a straight part of them.
					const int i0 = (int)std::ceil(u0 / Cell - 0.5), i1 = (int)std::ceil(u1 / Cell - 0.5) - 1, j0 = (int)std::ceil(v0 / Cell - 0.5), j1 = (int)std::ceil(v1 / Cell - 0.5) - 1;
					int a0 = 1 << 30, a1 = -1, b0 = 1 << 30, b1 = -1, here = 0;
					bool torn = false;
					for (int j = std::max(0, j0); j <= std::min(h - 1, j1); ++j)
						for (int i = std::max(0, i0); i <= std::min(w - 1, i1); ++i)
						{
							const size_t c = (size_t)j * w + i;
							if (!(cell[c] & Shape)) continue;
							if (!(cell[c] & Solid) || level(cell[c], back) != l) { torn = true; continue; }
							++here; a0 = std::min(a0, i); a1 = std::max(a1, i); b0 = std::min(b0, j); b1 = std::max(b1, j);
						}
					if (!here || here != (a1 - a0 + 1) * (b1 - b0 + 1)) continue;
					if (touched)
						for (int j = b0; j <= b1 && !torn; ++j)
							for (int i = a0; i <= a1 && !torn; ++i) torn = (i < a1 && crackRight[(size_t)j * w + i]) || (j < b1 && crackUp[(size_t)j * w + i]);
					if (torn) continue;
					// Where it is cut by an opening or the end of the wall it reaches up to there, without a joint.
					const bool endL = a0 > i0 || u0 < 0, endR = a1 < i1 || u1 > W, endB = b0 > j0 || v0 < 0, endT = b1 < j1 || v1 > H;
					if (endL) u0 = std::max(0.0, a0 * Cell);
					if (endR) u1 = std::min(W, (a1 + 1) * Cell);
					if (endB) v0 = std::max(0.0, b0 * Cell);
					if (endT) v1 = std::min(H, (b1 + 1) * Cell);
					if (!P.top.empty() && v1 > std::min(P.topAt(u0), P.topAt(u1)) - 1) continue;
					const uint64_t name = hashOf(salt, 90 + back, (uint64_t)row, (uint64_t)unit);
					const auto chance = [&](int which) { return unitHash(mix(name + (uint64_t)which * 0x9E3779B97F4A7C15ull)); };
					const auto put = [&](double u, double v, double up, const V3& way)
					{
						const V3 at = P.at(u, v, back ? P.thick - sink + up : sink - up) - origin;
						const V2 t = f.at(u, v);
						out.vertices.push_back({ (float)at.x, (float)at.y, (float)at.z, (float)way.x, (float)way.y, (float)way.z, (float)a.x, (float)a.y, (float)a.z, (float)b.x, (float)b.y, (float)b.z,
							(float)t.x, (float)t.y, (uint8_t)m, light, broken, dry ? (uint8_t)0 : damp(v) });
					};
					const auto tri = [&](uint32_t x, uint32_t y, uint32_t z) { out.indices.push_back(x); out.indices.push_back(back != mirrored ? z : y); out.indices.push_back(back != mirrored ? y : z); };
					const uint32_t first = (uint32_t)out.vertices.size();
					const double wide = u1 - u0, tall = v1 - v0;
					if (s.family == Family::Tile)
					{
						// It lies on the tile below it: its lower edge stands off by the thickness of that one, its upper edge is under the next.
						if (wide < 4 || tall < 5) continue;
						const double g = how.joint, lift = how.out * (0.75 + 0.5 * chance(1)), skew = 0.5 * (chance(2) - 0.5), arch = m == ClayTile ? 1.9 : 0;
						constexpr int Steps = 4;
						const int steps = arch > 0 ? Steps : 1;
						for (int row2 = 0; row2 < 2; ++row2)
							for (int c = 0; c <= steps; ++c)
							{
								const double x = (double)c / steps, bend = arch * (1 - (2 * x - 1) * (2 * x - 1)), turn = arch * (2 * x - 1) * 4 / wide;
								put(u0 + g + (wide - 2 * g) * x, row2 ? v1 : v0 + 0.3, (row2 ? 0.15 : lift + skew * (x - 0.5)) + bend, (n + P.U * turn - P.V * (-lift / tall)).unit());
							}
						for (int c = 0; c < steps; ++c) { const uint32_t o = first + c, t = o + steps + 1; tri(o, o + 1, t + 1); tri(o, t + 1, t); }
						// its lower edge
						const uint32_t lip = (uint32_t)out.vertices.size();
						const V3 down = (P.V * -1 + n * 0.25).unit();
						for (int row2 = 0; row2 < 2; ++row2)
							for (int c = 0; c <= steps; ++c)
							{
								const double x = (double)c / steps, bend = arch * (1 - (2 * x - 1) * (2 * x - 1));
								put(u0 + g + (wide - 2 * g) * x, v0 + 0.3, row2 ? lift + skew * (x - 0.5) + bend : -0.2, down);
							}
						for (int c = 0; c < steps; ++c) { const uint32_t o = lip + c, t = o + steps + 1; tri(o, o + 1, t + 1); tri(o, t + 1, t); }
						// and its sides
						for (const bool right : { false, true })
						{
							const uint32_t o = (uint32_t)out.vertices.size();
							const V3 way = (P.U * (right ? 1 : -1) + n * 0.25).unit();
							const double u = right ? u1 - g : u0 + g;
							put(u, v0 + 0.3, -0.2, way); put(u, v1, -0.2, way); put(u, v1, 0.15, way); put(u, v0 + 0.3, lift + skew * (right ? 0.5 : -0.5), way);
							if (right) { tri(o, o + 1, o + 2); tri(o, o + 2, o + 3); } else { tri(o, o + 2, o + 1); tri(o, o + 3, o + 2); }
						}
						continue;
					}
					const double stand = how.out * (0.45 + 1.1 * chance(1)) * (l == 2 ? 0.8 : 1), slope = 0.45 + 0.75 * stand;
					const auto gap = [&](bool end, int which) { return end ? 0.15 : how.joint * (0.6 + 0.8 * chance(which)); };
					const double x0 = u0 + gap(endL, 2), x1 = u1 - gap(endR, 3), y0 = v0 + gap(endB, 4), y1 = v1 - gap(endT, 5);
					if (x1 - x0 < 2 * slope + 2.5 || y1 - y0 < 2 * slope + 1.8) continue;
					// It leans a little, as nobody lays two alike.
					const double leanU = (chance(6) - 0.5) * 0.5 * stand / (x1 - x0), leanV = (chance(7) - 0.5) * 0.7 * stand / (y1 - y0);
					const V3 top = (n - P.U * leanU - P.V * leanV).unit();
					const double um = 0.5 * (x0 + x1), vm = 0.5 * (y0 + y1);
					V2 rim[8]; int count = 0;
					const double worn = how.round * std::min(x1 - x0, y1 - y0);
					const V2 at[4] = { { x0, y0 }, { x1, y0 }, { x1, y1 }, { x0, y1 } };
					const bool cut[4] = { endL || endB, endR || endB, endR || endT, endL || endT };
					for (int c = 0; c < 4; ++c)
					{
						const V2 p2 = at[c], before = at[(c + 3) % 4], after = at[(c + 1) % 4];
						if (worn < 0.4 || cut[c]) { rim[count++] = p2; continue; }
						const double r = worn * (0.5 + chance(8 + c)), t = worn * (0.5 + chance(12 + c));
						rim[count++] = p2 + (before - p2).unit() * r;
						rim[count++] = p2 + (after - p2).unit() * t;
					}
					for (int ring = 0; ring < 2; ++ring)
						for (int c = 0; c < count; ++c)
						{
							const V2 p2 = rim[c], in{ um - p2.x, vm - p2.y };
							const V2 side = V2{ -in.x / (x1 - x0), -in.y / (y1 - y0) }.unit();
							if (!ring) { put(p2.x, p2.y, -0.15, (P.U * side.x + P.V * side.y + n * 0.45).unit()); continue; }
							const double x = p2.x + clamp(in.x, -slope, slope), y = p2.y + clamp(in.y, -slope, slope);
							put(x, y, stand + leanU * (x - um) + leanV * (y - vm), (top + (P.U * side.x + P.V * side.y) * 0.22).unit());
						}
					const uint32_t upper = first + count;
					for (int c = 0; c < count; ++c) { const uint32_t o = first + c, e = first + (c + 1) % count; tri(o, e, e + count); tri(o, e + count, o + count); }
					for (int c = 1; c + 1 < count; ++c) tri(upper, upper + c, upper + c + 1);
				}
			}
		}
	}

	void Slab::boxes(std::vector<BoxShape>& out, int most) const
	{
		for (int step = 1; step <= 16; step *= 2)
		{
			out.clear();
			const int cw = (w + step - 1) / step, ch = (h + step - 1) / step;
			std::vector<uint8_t> full((size_t)cw * ch, 0);
			for (int j = 0; j < ch; ++j)
				for (int i = 0; i < cw; ++i)
				{
					int n = 0, all = 0;
					for (int b = j * step; b < std::min(h, (j + 1) * step); ++b) for (int a = i * step; a < std::min(w, (i + 1) * step); ++a) { ++all; n += solid(a, b); }
					full[(size_t)j * cw + i] = 2 * n >= all;
				}
			for (int j = 0; j < ch; ++j)
				for (int i = 0; i < cw; ++i)
				{
					if (!full[(size_t)j * cw + i]) continue;
					int i1 = i + 1, j1 = j + 1;
					while (i1 < cw && full[(size_t)j * cw + i1]) ++i1;
					for (; j1 < ch; ++j1)
					{
						bool row = true;
						for (int a = i; a < i1 && row; ++a) row = full[(size_t)j1 * cw + a] != 0;
						if (!row) break;
					}
					for (int b = j; b < j1; ++b) for (int a = i; a < i1; ++a) full[(size_t)b * cw + a] = 0;
					out.push_back({ (i * step + oi) * Cell, (j * step + oj) * Cell, (std::min(w, i1 * step) + oi) * Cell, (std::min(h, j1 * step) + oj) * Cell });
				}
			if ((int)out.size() <= most) return;
		}
	}

	/** Divides the cells that have a label into `n` parts that hang together, along weak lines.  `quick`: for great parts of which
	 *  many fall at once; a border then keeps to the joints where there are any and wanders by chance where there are none, without
	 *  asking for the strength of every cell.  Returns how many labels there are, which is more than `n` where cells hang together
	 *  with no part, unless these go with the first (`asOne`). */
	int Slab::partition(std::vector<int>& label, int n, Random& r, bool quick, bool asOne) const
	{
		std::vector<int> all;
		for (int c = 0; c < w * h; ++c) if (label[c] >= 0) { all.push_back(c); label[c] = -2; }
		const int asked = n;
		const auto islands = [&](int next)                                       // cells that no part reached, by those that touch
		{
			if (asOne) { for (const int c : all) if (label[c] == -2) label[c] = 0; return asked; }
			std::vector<int> rim;
			for (const int from : all)
			{
				if (label[from] != -2) continue;
				label[from] = next; rim.push_back(from);
				while (!rim.empty())
				{
					const int c = rim.back(), i = c % w, j = c / w; rim.pop_back();
					for (int k = 0; k < 4; ++k)
					{
						const int a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3), o = b * w + a;
						if (a >= 0 && b >= 0 && a < w && b < h && label[o] == -2) { label[o] = next; rim.push_back(o); }
					}
				}
				++next;
			}
			return std::max(asked, next);
		};
		if (n < 2) return islands(0);
		if (all.empty()) return asked;
		n = std::min(n, (int)all.size());
		using Entry = std::pair<double, int>;
		std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
		std::vector<double> cost(cell.size(), 1e18);
		// Seeds, each the furthest of a few tries from the others.
		std::vector<int> seeds;
		for (int k = 0; k < n; ++k)
		{
			int best = all[r.pick((int)all.size())]; double far = -1;
			for (int t = 0; t < 6; ++t)
			{
				const int c = all[r.pick((int)all.size())]; double d = 1e18;
				for (const int s : seeds) d = std::min(d, std::hypot((double)(c % w - s % w), (double)(c / w - s / w)));
				if (d > far) { far = d; best = c; }
			}
			seeds.push_back(best);
			if (cost[best] > 0) { cost[best] = 0; label[best] = k; open.push({ 0, best }); }
		}
		if (quick)
		{
			// Each cell goes to the nearest seed, as seen through a map that chance has bent a little; of a brick or a stone all goes
			// where most of it does.  Then what does not hang together with its seed joins a neighbour.
			constexpr int Grid = 12;
			const int gw = w / Grid + 2, gh = h / Grid + 2;
			const uint64_t chance = hashOf(salt, 61, (uint64_t)all.size());
			std::vector<float> bend((size_t)gw * gh * 2);
			for (size_t k = 0; k < bend.size(); ++k) bend[k] = (float)((double)(hashOf(chance, k) & 4095) / 4095 - 0.5) * 1.5f * Grid;
			for (const int c : all)
			{
				const double x = (double)(c % w) / Grid, y = (double)(c / w) / Grid;
				const int gx = (int)x, gy = (int)y;
				const double fx = x - gx, fy = y - gy;
				const auto at = [&](int k) { const size_t o = ((size_t)gy * gw + gx) * 2 + k; return (bend[o] * (1 - fx) + bend[o + 2] * fx) * (1 - fy) + (bend[o + 2 * gw] * (1 - fx) + bend[o + 2 * gw + 2] * fx) * fy; };
				const double px = c % w + at(0), py = c / w + at(1);
				double near = 1e18;
				for (int k = 0; k < n; ++k)
				{
					const double dx = px - seeds[k] % w, dy = py - seeds[k] / w, d = dx * dx + dy * dy;
					if (d < near) { near = d; label[c] = k; }
				}
			}
			const Stuff& stuff = stuffOf(bulkOf(*panel));
			if (stuff.across || stuff.down)
			{
				std::vector<std::pair<int64_t, int>> units;
				units.reserve(all.size());
				for (const int c : all) units.push_back({ unitOf(c % w, c / w), c });
				std::sort(units.begin(), units.end());
				for (size_t a = 0; a < units.size();)
				{
					size_t b = a; int votes[16] = {};
					for (; b < units.size() && units[b].first == units[a].first; ++b) ++votes[label[units[b].second] & 15];
					const int most = (int)(std::max_element(votes, votes + 16) - votes);
					for (size_t k = a; k < b; ++k) label[units[k].second] = most;
					a = b;
				}
			}
			std::vector<uint8_t> joined(cell.size(), 0);
			std::vector<int> rim;
			for (int k = 0; k < n; ++k) if (label[seeds[k]] == k && !joined[seeds[k]]) { joined[seeds[k]] = 1; rim.push_back(seeds[k]); }
			const auto grow = [&](bool same)
			{
				for (size_t next = 0; next < rim.size(); ++next)
				{
					const int c = rim[next], i = c % w, j = c / w;
					for (int k = 0; k < 4; ++k)
					{
						const int a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3), o = b * w + a;
						if (a < 0 || b < 0 || a >= w || b >= h || label[o] < 0 || joined[o] || (same && label[o] != label[c])) continue;
						joined[o] = 1; label[o] = label[c]; rim.push_back(o);
					}
				}
			};
			grow(true);
			grow(false);                                                         // islands, and parts whose seed a unit's vote took away
			for (const int c : all) if (!joined[c]) label[c] = -2;                 // cut off from every seed
			return islands(n);
		}
		while (!open.empty())
		{
			const auto [d, c] = open.top(); open.pop();
			if (d > cost[c]) continue;
			const int i = c % w, j = c / w;
			for (int k = 0; k < 4; ++k)
			{
				const int a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3), o = b * w + a;
				if (a < 0 || b < 0 || a >= w || b >= h || label[o] == -1) continue;
				const double s = k == 0 ? strength(i, j, false) : k == 1 ? strength(a, b, false) : k == 2 ? strength(i, j, true) : strength(a, b, true);
				const double next = d + 0.12 + std::pow(1 / (s + 0.02), 1.3);              // a weak border is far to cross, so parts end there
				if (next < cost[o]) { cost[o] = next; label[o] = label[c]; open.push({ next, o }); }
			}
		}
		return islands(n);
	}

	// ---- The whole village ------------------------------------------------------------------------------------------

	void Structure::make(const Plan& p, const ForEach& each)
	{
		plan = &p;
		joints.make(p.seed);
		slabs.resize(p.panels.size());
		each((int)p.panels.size(), [&](int k) { slabs[k].make(p.panels[k], joints); });
		links.assign(p.panels.size(), {});
		for (const Contact& c : p.contacts)
		{
			links[c.held].push_back({ c.by, c.onHeld, c.onBy, true });
			links[c.by].push_back({ c.held, c.onBy, c.onHeld, false });
		}
	}

	double Structure::grip(Tool tool, Family f)
	{
		static const double Table[3][7] = {
			/* hammer  */ { 1.0, 0.8, 1.2, 1.3, 0.8, 1.1, 0.3 },
			/* pickaxe */ { 1.5, 1.6, 1.3, 1.1, 0.55, 0.9, 0.6 },
			/* axe     */ { 0.22, 0.12, 0.6, 0.6, 2.2, 1.8, 0.2 } };
		return Table[(int)tool][(int)f];
	}

	void Structure::heldCells(int panel, std::vector<uint8_t>& held) const
	{
		const Slab& s = slabs[panel];
		held.assign(s.cell.size(), 0);
		const bool cast = s.cast();
		const auto near = [](const Slab& q, V2 at, auto&& what)
		{
			const int ci = (int)std::floor(at.x / Cell), cj = (int)std::floor(at.y / Cell);
			for (int j = cj - 1; j <= cj + 1; ++j) for (int i = ci - 1; i <= ci + 1; ++i) if (q.solid(i, j)) what(j * q.w + i);
		};
		for (const Link& l : links[panel])
		{
			if (s.panel->kind == Kind::Floor)
			{                                                             // what stands on a floor does not hold it, and one on the ground is held at its rim at most
				const int i = (int)std::floor(l.here.x / Cell), j = (int)std::floor(l.here.y / Cell);
				if (!l.rests || (s.panel->grounded && i > 3 && j > 3 && i < s.w - 4 && j < s.h - 4)) continue;
			}
			if (cast && !l.rests) continue;                                // nor does a slab hold the beam it lies on, or a beam its column
			bool there = false;
			near(slabs[l.other], l.there, [&](int) { there = true; });
			if (there) near(s, l.here, [&](int c) { held[c] = 1; });
		}
		if (s.panel->grounded) for (int j = 0; j < std::min(3, s.h); ++j) for (int i = 0; i < s.w; ++i) if (s.solid(i, j) && s.onGround(i, j)) held[(size_t)j * s.w + i] = 1;
	}

	void Structure::features(int panel, double u, double v, Tool tool, double angle, double power, float* out, int& i0, int& j0) const
	{
		const Slab& s = slabs[panel];
		const Family fam = stuffOf(bulkOf(*s.panel)).family;
		i0 = (int)std::lround(u / Cell) - Patch / 2;
		j0 = (int)std::lround(v / Cell) - Patch / 2;
		std::vector<uint8_t> held;
		heldCells(panel, held);
		std::memset(out, 0, sizeof(float) * Channels * Patch * Patch);
		// In points of 2 cm, as the simulation counts; no thicker than what it was trained on.
		const double most = fam == Family::Stone ? 14 : fam == Family::Tile ? 4 : grained(fam) ? 3.5 : 11, least = fam == Family::Stone ? 6 : fam == Family::Brick ? 4 : fam == Family::Tile ? 2 : 1.6;
		const double thick = clamp(s.panel->thick / 2, least, most), spread = 0.4 * thick + 1.5 * std::min(power, 2.5), f = spread * spread;
		const double ca = std::cos(angle), sa = std::sin(angle);
		const auto push = [&](double x, double y)
		{
			const double a = x * ca + y * sa, b = -x * sa + y * ca;
			const auto bell = [&](double su, double sv) { return std::exp(-0.5 * (a * a / (su * su + f) + b * b / (sv * sv + f))); };
			const double hammer = bell(2.2, 2.2);
			if (tool == Tool::Hammer) return hammer;
			if (tool == Tool::Pickaxe) return 1.5 * std::exp(-0.5 * (x * x + y * y) / (0.81 + 0.12 * f)) + 0.25 * hammer;
			return 1.4 * std::exp(-0.5 * (a * a / (12.96 + 0.3 * f) + b * b / (0.64 + 0.05 * f))) + 0.2 * hammer;
		};
		const float flat = (float)std::log2(thick / 5.0);
		const double mu = u / 2 - i0 * 2, mv = v / 2 - j0 * 2;                 // the blow, in points from the patch's corner
		for (int r = 0; r < Patch; ++r)
			for (int c = 0; c < Patch; ++c)
			{
				const int i = i0 + c, j = j0 + Patch - 1 - r, o = r * Patch + c;      // the first row is the top one
				out[6 * Patch * Patch + o] = flat;
				if (!s.solid(i, j)) continue;
				if (c + 1 < Patch && s.solid(i + 1, j)) out[o] = (float)(0.5 * std::log(std::max(1e-3, s.strength(i, j, false))));
				if (r + 1 < Patch && s.solid(i, j - 1)) out[Patch * Patch + o] = (float)(0.5 * std::log(std::max(1e-3, s.strength(i, j - 1, true))));
				out[2 * Patch * Patch + o] = 1;
				const bool rim = (c == 0 && s.solid(i - 1, j)) || (c == Patch - 1 && s.solid(i + 1, j)) || (r == 0 && s.solid(i, j + 1)) || (r == Patch - 1 && s.solid(i, j - 1));
				out[3 * Patch * Patch + o] = held[(size_t)j * s.w + i] || rim ? 1.0f : 0.0f;
				double p = 0;
				for (int k = 0; k < 4; ++k) p += 0.25 * push(2 * c + (k & 1) + 0.5 - mu, 2 * (Patch - 1 - r) + (k >> 1) + 0.5 - mv);
				p *= power;
				out[4 * Patch * Patch + o] = (float)std::log1p(4 * p);
				out[5 * Patch * Patch + o] = (float)std::min(3.0, p / 2);
			}
	}

	/** Takes labelled cells off a slab: each label becomes a piece. */
	void Structure::take(int panel, const std::vector<int>& label, int count, const std::vector<double>& speed, Outcome& out, bool shatter, Random& r, uint8_t leaf)
	{
		Slab& s = slabs[panel];
		std::vector<std::array<int, 5>> box(count, { 1 << 30, 1 << 30, -1, -1, 0 });
		for (int j = 0; j < s.h; ++j)
			for (int i = 0; i < s.w; ++i)
			{
				const int l = label[(size_t)j * s.w + i];
				if (l < 0) continue;
				auto& b = box[l];
				b = { std::min(b[0], i), std::min(b[1], j), std::max(b[2], i), std::max(b[3], j), b[4] + 1 };
			}
		const Material mat = bulkOf(*s.panel);
		for (int l = 0; l < count; ++l)
		{
			const auto& b = box[l];
			if (!b[4]) continue;
			if (!leaf) out.gone += b[4];
			if (b[4] < 3 || (shatter && b[4] < 6 && r.chance(0.5)))
			{                                                             // too small for a body of its own
				for (int j = b[1]; j <= b[3]; ++j)
					for (int i = b[0]; i <= b[2]; ++i)
						if (label[(size_t)j * s.w + i] == l) out.crumbs.push_back({ s.panel->at((i + s.oi + 0.5) * Cell, (j + s.oj + 0.5) * Cell, s.panel->thick * r.unit()), {}, (float)r.range(1.5, 3.8), (uint8_t)mat });
				continue;
			}
			auto part = std::make_shared<Slab>();
			constexpr int Margin = 4;
			part->panel = s.panel; part->joints = s.joints; part->salt = s.salt;
			part->oi = s.oi + b[0] - Margin; part->oj = s.oj + b[1] - Margin;
			part->w = b[2] - b[0] + 1 + 2 * Margin; part->h = b[3] - b[1] + 1 + 2 * Margin;
			part->cell.assign((size_t)part->w * part->h, 0);
			part->crackRight.assign(part->cell.size(), 0); part->crackUp.assign(part->cell.size(), 0);
			for (int j = 0; j < part->h; ++j)
				for (int i = 0; i < part->w; ++i)
				{
					const int a = i + b[0] - Margin, c = j + b[1] - Margin;
					if (a < 0 || c < 0 || a >= s.w || c >= s.h) continue;
					const size_t from = (size_t)c * s.w + a;
					part->cell[(size_t)j * part->w + i] = (uint8_t)((s.cell[from] & ~Slab::Solid) | (label[from] == l ? Slab::Solid | (leaf ? leaf ^ (Slab::HalfFront | Slab::HalfBack) : 0) : 0));
				}
			part->solids = b[4]; part->touched = true; part->loose = true;
			Piece p;
			p.slab = part; p.panel = panel; p.speed = l < (int)speed.size() ? speed[l] : 0; p.middle = part->middle();
			out.pieces.push_back(std::move(p));
		}
		for (size_t c = 0; c < label.size(); ++c)
			if (label[c] >= 0 && (s.cell[c] & Slab::Solid)) { if (leaf) s.cell[c] |= leaf; else { s.cell[c] &= ~Slab::Solid; --s.solids; } }
		// Plaster does not end where the bricks do: around a hole it has let go in flakes.
		for (const bool back : { false, true })
		{
			if ((leaf && (leaf == Slab::HalfBack) != back) || !s.layered(back) || stuffOf(s.layer(back)).family != Family::Plaster) continue;
			const uint8_t bare = back ? Slab::BareBack : Slab::BareFront;
			for (int c = 0; c < (int)label.size(); ++c)
			{
				if (label[c] < 0) continue;
				const int i = c % s.w, j = c / s.w;
				bool rim = false;
				for (int k = 0; k < 4 && !rim; ++k) { const int a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3); rim = s.solid(a, b) && label[(size_t)b * s.w + a] < 0; }
				if (!rim) continue;
				for (int b = std::max(0, j - 4); b <= std::min(s.h - 1, j + 4); ++b)
					for (int a = std::max(0, i - 4); a <= std::min(s.w - 1, i + 4); ++a)
					{
						uint8_t& q = s.cell[(size_t)b * s.w + a];
						if (!(q & Slab::Solid) || (q & bare)) continue;
						if (std::hypot((double)a - i, (double)b - j) < 2.3 + 2.1 * noise(s.salt + 53 + back, a / 3.1, b / 3.1)) q |= bare;
					}
			}
		}
		s.slideTiles();
		s.touched = true;
		out.changed.push_back(panel);
	}

	namespace
	{
		struct Union
		{
			std::vector<int> up;
			explicit Union(size_t n) : up(n) { for (size_t k = 0; k < n; ++k) up[k] = (int)k; }
			int find(int a) { while (up[a] != a) a = up[a] = up[up[a]]; return a; }
			void join(int a, int b) { up[find(a)] = find(b); }
		};
	}

	void Structure::strike(int panel, double u, double v, bool back, Tool tool, double angle, double power, uint64_t salt, const Network& net, Outcome& out)
	{
		Slab& s = slabs[panel];
		const Panel& P = *s.panel;
		Random r(hashOf(salt, 11, panel));
		const Material mat = bulkOf(P);
		const Family fam = stuffOf(mat).family;
		const double force = power * grip(tool, fam);
		const V3 out3 = back ? P.N * -1 : P.N;                                 // towards whoever strikes
		const V3 spot = P.at(u, v, back ? P.thick : 0);
		const auto dust = [&](int n, Material m, double big)
		{
			for (int k = 0; k < n; ++k)
			{
				const double a = r.range(0, Pi2), d = r.range(0, 9);
				const V3 side = P.U * std::cos(a) + P.V * std::sin(a);
				out.crumbs.push_back({ spot + side * d + out3 * 2, out3 * r.range(60, 260) + side * r.range(20, 170) + V3{ 0, 0, r.range(0, 120) }, (float)r.range(0.6, big), (uint8_t)m });
			}
		};
		if ((P.fixed && !s.leaves()) || !s.solids) { dust(4, P.front, 1.6); return; }
		if (P.kind == Kind::Door) { s.shaken += power; if (!s.hung(s.solids)) out.changed.push_back(panel); }      // see settle
		// Glass does not chip.  A tap leaves it whole; a blow takes all of the pane, in shards of which the small ones are lost.
		if (mat == Glass)
		{
			if (force < 0.3) { dust(3, Glass, 1.2); return; }
			std::vector<int> label(s.cell.size(), -1);
			for (size_t c = 0; c < label.size(); ++c) if (s.cell[c] & Slab::Solid) label[c] = 0;
			const int count = s.partition(label, (int)clamp(s.solids / 90.0, 3, 14), r);
			take(panel, label, count, std::vector<double>(count, 140.0 * std::min(force, 2.0)), out, true, r);
			dust(16, Glass, 2.2);
			return;
		}

		// The face first: plaster lets go of the wall, tiles slide off their boards.
		const int hi = (int)std::floor(u / Cell), hj = (int)std::floor(v / Cell);
		if (s.layered(back))
		{
			const Material skin = s.layer(back);
			const Family sf = stuffOf(skin).family;
			const double reach = (3.0 + 4.0 * std::min(1.6, power * grip(tool, sf))) * (sf == Family::Tile ? 0.9 : 1.15);
			const uint8_t bare = back ? Slab::BareBack : Slab::BareFront;
			int fell = 0;
			const int n = (int)std::ceil(reach * 1.5);
			std::vector<int64_t> units;
			for (int j = std::max(0, hj - n); j <= std::min(s.h - 1, hj + n); ++j)
				for (int i = std::max(0, hi - n); i <= std::min(s.w - 1, hi + n); ++i)
				{
					uint8_t& c = s.cell[(size_t)j * s.w + i];
					if (!(c & Slab::Solid) || (c & bare)) continue;
					const double d = std::hypot((double)i - hi, (double)j - hj) / reach;
					if (sf != Family::Tile) { if (d < 1 + 0.45 * noise(s.salt + 51, i / 3.5, j / 3.5)) { c |= bare; ++fell; } }
					else if (d < 0.8) units.push_back(s.unitOf(i, j, skin));
				}
			if (sf == Family::Tile)
			{
				std::sort(units.begin(), units.end());
				for (int j = std::max(0, hj - n - 8); j <= std::min(s.h - 1, hj + n + 8); ++j)
					for (int i = std::max(0, hi - n - 8); i <= std::min(s.w - 1, hi + n + 8); ++i)
					{
						uint8_t& c = s.cell[(size_t)j * s.w + i];
						if (!(c & Slab::Solid) || (c & bare) || !std::binary_search(units.begin(), units.end(), s.unitOf(i, j, skin))) continue;
						c |= bare; ++fell;
					}
			}
			if (fell) { s.touched = true; out.changed.push_back(panel); dust(std::min(26, 6 + fell / 4), skin, sf == Family::Tile ? 4.5 : 3.5); }
		}

		// What the network says about the cracks.
		static thread_local std::vector<float> in, answer;
		in.resize(Channels * Patch * Patch); answer.assign(3 * Patch * Patch, 0);
		int i0, j0;
		features(panel, u, v, tool, angle, force, in.data(), i0, j0);
		const bool known = net && net(in.data(), answer.data());
		const auto index = [](int c, int rr) { return rr * Patch + c; };
		// Cut borders, in cells of the slab: on the right of a cell, and above it.
		std::vector<float> cutR(s.cell.size(), 0), cutU(s.cell.size(), 0);
		std::vector<uint8_t> reach(s.cell.size(), 0);
		std::vector<int> queue;
		const float* heldIn = in.data() + 3 * Patch * Patch;
		const float* solidIn = in.data() + 2 * Patch * Patch;
		if (known)
		{
			const auto chance = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
			for (int rr = 0; rr < Patch; ++rr)
				for (int c = 0; c < Patch; ++c)
				{
					const int o = index(c, rr), i = i0 + c, j = j0 + Patch - 1 - rr;
					if (solidIn[o] < 0.5f) continue;
					if (c + 1 < Patch && s.solid(i + 1, j)) cutR[(size_t)j * s.w + i] = chance(answer[o]);
					if (rr + 1 < Patch && s.solid(i, j - 1)) cutU[(size_t)(j - 1) * s.w + i] = chance(answer[Patch * Patch + o]);
				}
		}
		else
		{
			// Without the network: what is nearest to the blow through the stone, by a budget of force.
			using Entry = std::pair<double, int>;
			std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
			std::vector<double> cost(s.cell.size(), 1e18);
			const double budget = 7.0 * std::sqrt(force);
			if (s.solid(hi, hj)) { cost[(size_t)hj * s.w + hi] = 0; open.push({ 0, hj * s.w + hi }); }
			while (!open.empty())
			{
				const auto [d, c] = open.top(); open.pop();
				if (d > cost[c]) continue;
				for (int k = 0; k < 4; ++k)
				{
					const int i = c % s.w, j = c / s.w, a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3);
					if (!s.solid(a, b)) continue;
					const double q = k == 0 ? s.strength(i, j, false) : k == 1 ? s.strength(a, b, false) : k == 2 ? s.strength(i, j, true) : s.strength(a, b, true);
					const double next = d + 0.5 + 0.5 / (q + 0.15);
					if (next < budget && next < cost[(size_t)b * s.w + a]) { cost[(size_t)b * s.w + a] = next; open.push({ next, b * s.w + a }); }
				}
			}
			for (int c = 0; c < s.w * s.h; ++c)
			{
				const int i = c % s.w, j = c / s.w;
				if (s.solid(i, j) && s.solid(i + 1, j) && (cost[c] < 1e17) != (cost[c + 1] < 1e17)) cutR[c] = 0.9f;
				if (s.solid(i, j) && s.solid(i, j + 1) && (cost[c] < 1e17) != (cost[c + s.w] < 1e17)) cutU[c] = 0.9f;
			}
		}
		// What the cracks cut off from all that holds it is loose.
		const auto isCut = [&](int i, int j, bool up) { const size_t c = (size_t)j * s.w + i; return (up ? cutU : cutR)[c] > 0.5f || (up ? s.crackUp : s.crackRight)[c]; };
		int lo = std::max(0, i0), hiI = std::min(s.w - 1, i0 + Patch - 1), loJ = std::max(0, j0), hiJ = std::min(s.h - 1, j0 + Patch - 1);
		for (int j = loJ; j <= hiJ; ++j)
			for (int i = lo; i <= hiI; ++i)
				if (s.solid(i, j) && heldIn[index(i - i0, Patch - 1 - (j - j0))] > 0.5f) { reach[(size_t)j * s.w + i] = 1; queue.push_back(j * s.w + i); }
		const bool anythingHeld = !queue.empty();
		while (!queue.empty())
		{
			const int c = queue.back(), i = c % s.w, j = c / s.w; queue.pop_back();
			for (int k = 0; k < 4; ++k)
			{
				const int a = i + (k == 0) - (k == 1), b = j + (k == 2) - (k == 3);
				if (a < lo || a > hiI || b < loJ || b > hiJ || !s.solid(a, b) || reach[(size_t)b * s.w + a]) continue;
				if (k == 0 ? isCut(i, j, false) : k == 1 ? isCut(a, b, false) : k == 2 ? isCut(i, j, true) : isCut(a, b, true)) continue;
				reach[(size_t)b * s.w + a] = 1; queue.push_back(b * s.w + a);
			}
		}
		std::vector<int> label(s.cell.size(), -1);
		std::vector<int> loose;
		for (int j = loJ; j <= hiJ; ++j) for (int i = lo; i <= hiI; ++i) { const int c = j * s.w + i; if (s.solid(i, j) && !reach[c]) { label[c] = 0; loose.push_back(c); } }
		if (!anythingHeld && (int)loose.size() > 40 && !(P.kind == Kind::Floor && P.grounded)) { loose.clear(); std::fill(label.begin(), label.end(), -1); }      // settle brings it down whole

		// Masonry and tiles go mostly by whole units, which leaves the wall in steps.
		const Stuff& stuff = stuffOf(mat);
		// Concrete that was cast thick, a column, a beam or a kerb, has no joints for a crack to run along, and steel in it.  A blow
		// knocks a bowl out of its face, a hand or two across and half as deep as the part is thick, and nothing beyond that: a column
		// is cut by many blows, not by one.  How many, by the tool and the arm: a light hammer leaves dust, a pickaxe swung hard gets
		// through in a few dozen (Tests/office_test.cpp counts them).
		const bool cast = s.cast();
		if (cast && !loose.empty())
		{
			const double bowl = 0.6 + 0.62 * std::min(force, 8.0);
			std::vector<int> near;
			for (const int c : loose)
				if (std::hypot(c % s.w - hi, c / s.w - hj) < bowl * (1 + 0.3 * noise(s.salt + 57, (c % s.w) / 2.5, (c / s.w) / 2.5))) near.push_back(c);
				else label[c] = -1;
			loose.swap(near);
		}
		if (blocky(fam) && (stuff.across || stuff.down) && !loose.empty())
		{
			std::vector<std::pair<int64_t, int>> units;
			const int pad = (int)std::ceil(stuff.tile / std::max(1, std::min(stuff.across ? stuff.across : 99, stuff.down ? stuff.down : 99)) * (1 + 2 * stuff.vary) / Cell) + 1;
			int a0 = s.w, a1 = 0, b0 = s.h, b1 = 0;
			for (const int c : loose) { a0 = std::min(a0, c % s.w); a1 = std::max(a1, c % s.w); b0 = std::min(b0, c / s.w); b1 = std::max(b1, c / s.w); }
			for (int j = std::max(0, b0 - pad); j <= std::min(s.h - 1, b1 + pad); ++j) for (int i = std::max(0, a0 - pad); i <= std::min(s.w - 1, a1 + pad); ++i) if (s.solid(i, j)) units.push_back({ s.unitOf(i, j), j * s.w + i });
			std::sort(units.begin(), units.end());
			const double through = clamp((fam == Family::Tile ? 0.35 : fam == Family::Rotten ? 0.2 : fam == Family::Brick ? 0.42 : 0.16) + 0.12 * force + (tool == Tool::Pickaxe ? 0.1 : 0), 0, 0.72);     // how often a unit breaks in two
			std::vector<std::pair<size_t, size_t>> snaps;
			const int64_t struck = s.solid(hi, hj) ? s.unitOf(hi, hj) : -1;
			for (size_t a = 0; a < units.size();)
			{
				size_t b = a; int n = 0;
				while (b < units.size() && units[b].first == units[a].first) n += label[units[b++].second] == 0;
				const double share = (double)n / (double)(b - a);
				const bool whole = unitHash(hashOf(salt, 12, (uint64_t)units[a].first)) > through;
				if (fam != Family::Rotten && !whole && units[a].first != struck)
				{
					// It snaps: the half on the side of the hole goes, the other stays in the wall.  One that only touches the hole
					// may snap too.
					bool beside = n > 0;
					for (size_t k = a; k < b && !beside; ++k)
					{
						const int c = units[k].second, i = c % s.w;
						beside = (i > 0 && label[c - 1] == 0) || (i + 1 < s.w && label[c + 1] == 0);
					}
					if (beside && (n || unitHash(hashOf(salt, 14, (uint64_t)units[a].first)) < 0.5)) snaps.push_back({ a, b });
				}
				else if (n && whole)
				{
					const bool go = share > 0.42 || units[a].first == struck;
					for (size_t k = a; k < b; ++k) label[units[k].second] = go ? 0 : -1;
				}
				a = b;
			}
			for (const auto& q : snaps)
				snapUnit(units, q.first, q.second, s.w, salt, [&](int c)
				{
					const int i = c % s.w;
					return label[c] == 0 || (i > 0 && label[c - 1] == 0) || (i + 1 < s.w && label[c + 1] == 0);
				}, [&](int c, bool off) { label[c] = off ? 0 : -1; });
			// What hangs on by a corner comes along, and no brick goes that lies apart from the hole.
			for (int round = 0; round < 2; ++round)
				for (size_t a = 0; a < units.size();)
				{
					size_t b = a; int open = 0, held = 0;
					for (; b < units.size() && units[b].first == units[a].first; ++b)
					{
						const int c = units[b].second, i = c % s.w, j = c / s.w;
						if (label[c] == 0) continue;
						const auto side = [&](int x, int y) { if (x < 0 || y < 0 || x >= s.w || y >= s.h) { ++held; return; } const int d = y * s.w + x; if (label[d] == 0 || !s.solid(x, y)) ++open; else if (s.unitOf(x, y) != units[a].first) ++held; };
						side(i - 1, j); side(i + 1, j); side(i, j - 1); side(i, j + 1);
					}
					if (open && held < 0.38 * (open + held)) for (size_t k = a; k < b; ++k) label[units[k].second] = 0;
					a = b;
				}
			std::vector<int> group(label.size(), -1), todo;
			std::vector<std::pair<int, bool>> groups;                                   // how many cells, and whether it reaches an opening
			for (const auto& q : units)
			{
				if (label[q.second] != 0 || group[q.second] >= 0) continue;
				const int id = (int)groups.size();
				groups.push_back({ 0, false });
				todo.assign(1, q.second); group[q.second] = id;
				while (!todo.empty())
				{
					const int c = todo.back(), i = c % s.w, j = c / s.w; todo.pop_back(); ++groups[id].first;
					const auto step = [&](int x, int y) { if (x < 0 || y < 0 || x >= s.w || y >= s.h) return; const int d = y * s.w + x; if (!s.solid(x, y)) groups[id].second = true; else if (label[d] == 0 && group[d] < 0) { group[d] = id; todo.push_back(d); } };
					step(i - 1, j); step(i + 1, j); step(i, j - 1); step(i, j + 1);
				}
			}
			int most = 0;
			for (const auto& g : groups) most = std::max(most, g.first);
			for (const auto& q : units) if (label[q.second] == 0 && !groups[group[q.second]].second && groups[group[q.second]].first < most) label[q.second] = -1;
			loose.clear();
			for (int c = 0; c < (int)label.size(); ++c) if (label[c] == 0) loose.push_back(c);
		}
		// Rotten wood crumbles further than it cracks.
		if (fam == Family::Rotten && !loose.empty())
		{
			std::vector<int> more;
			for (const int c : loose)
				for (int k = 0; k < 4; ++k)
				{
					const int a = c % s.w + (k == 0) - (k == 1), b = c / s.w + (k == 2) - (k == 3);
					if (s.solid(a, b) && label[(size_t)b * s.w + a] < 0 && s.strength(a, b, false) < 0.33) { label[(size_t)b * s.w + a] = 0; more.push_back(b * s.w + a); }
				}
			loose.insert(loose.end(), more.begin(), more.end());
		}

		// The cracks stay in what still stands, and make the next blow count for more.
		int cracks = 0;
		for (int j = loJ; j <= hiJ; ++j)
			for (int i = lo; i <= hiI; ++i)
			{
				const size_t c = (size_t)j * s.w + i;
				if (label[c] == 0 || !s.solid(i, j)) continue;
				if (cutR[c] > 0.5f && s.solid(i + 1, j) && label[c + 1] < 0 && !s.crackRight[c]) { s.crackRight[c] = 1; ++cracks; }
				if (cutU[c] > 0.5f && s.solid(i, j + 1) && label[c + s.w] < 0 && !s.crackUp[c]) { s.crackUp[c] = 1; ++cracks; }
			}
		if (cracks) { s.touched = true; out.cracked = true; out.changed.push_back(panel); }

		if (!loose.empty())
		{
			// Into pieces, each material in its own way.
			const int n = (int)loose.size();
			int count = 0;
			if (blocky(fam) && (stuff.across || stuff.down))
			{
				std::vector<std::pair<int64_t, int>> units;
				for (const int c : loose) units.push_back({ s.unitOf(c % s.w, c / s.w), c });
				std::sort(units.begin(), units.end());
				Union group(units.size());
				std::vector<int> place(s.cell.size(), -1);
				std::vector<int> unitIndex(units.size());
				int k = -1;
				for (size_t a = 0; a < units.size(); ++a) { if (!a || units[a].first != units[a - 1].first) ++k; unitIndex[a] = k; place[units[a].second] = k; }
				const double stick = fam == Family::Tile ? 0.08 : fam == Family::Stone ? 0.10 : fam == Family::Rotten ? 0.35 : 0.30;       // mortar that held
				for (size_t a = 0; a < units.size(); ++a)
					for (const int o : { units[a].second + 1, units[a].second + s.w })
						if (o < (int)place.size() && place[o] >= 0 && place[o] != unitIndex[a] && (o != units[a].second + 1 || o % s.w)
							&& unitHash(hashOf(salt, 13, (uint64_t)std::min(place[o], unitIndex[a]), (uint64_t)std::max(place[o], unitIndex[a]))) < stick) group.join(place[o], unitIndex[a]);
				std::vector<int> number(k + 1, -1);
				for (size_t a = 0; a < units.size(); ++a)
				{
					int& q = number[group.find(unitIndex[a])];
					if (q < 0) q = count++;
					label[units[a].second] = q;
				}
				if (count > 16)
				{                                                            // a lot at once: in fewer, larger lumps
					for (const int c : loose) label[c] = 0;
					count = s.partition(label, 16, r);
				}
				else if (fam == Family::Stone && force > 1.2)
				{                                                            // a hard blow goes through the blocks nearest to it
					std::vector<int> part(s.cell.size(), -1);
					const int near = s.solid(hi, hj) && label[(size_t)hj * s.w + hi] >= 0 ? label[(size_t)hj * s.w + hi] : -1;
					if (near >= 0)
					{
						for (const int c : loose) if (label[c] == near) part[c] = 0;
						s.partition(part, 2 + r.pick(3), r);
						int top = 0;
						for (const int c : loose) if (part[c] > 0) { label[c] = count + part[c] - 1; top = std::max(top, part[c]); }
						count += top;
					}
				}
			}
			else
			{
				const double size = fam == Family::Wood ? 13 : fam == Family::Rotten ? 7 : 22;          // cells to a piece
				count = s.partition(label, (int)clamp(std::round(n / size), 1, fam == Family::Rotten ? 18 : 14), r);
			}
			// Speeds: what the network says, but at least enough to leave the hole.
			std::vector<double> speed(count, 0), near(count, 1e18);
			for (const int c : loose)
			{
				const double d = std::hypot((c % s.w + 0.5) * Cell - u, (c / s.w + 0.5) * Cell - v);
				near[label[c]] = std::min(near[label[c]], d);
			}
			for (int k = 0; k < count; ++k) speed[k] = (120 + 230 * std::min(force, 2.5)) * std::exp(-near[k] / 38) * r.range(0.7, 1.2) + 25;
			if (s.leaves() || cast)
			{
				// Through the wall only right behind the blow; around it the near leaf comes off, which leaves a crater.
				const uint8_t half = back ? Slab::HalfBack : Slab::HalfFront, any = Slab::HalfFront | Slab::HalfBack;
				const double through = cast ? 0 : 12 * (force - 0.55) + (tool == Tool::Pickaxe ? 3 : 0);       // cast concrete: only where its face is gone already
				std::vector<uint8_t> goes(count, 0);
				std::vector<int> open(count, 0), all(count, 0);
				for (const int c : loose) { ++all[label[c]]; open[label[c]] += (s.cell[c] & any) != 0; }
				for (int k = 0; k < count; ++k) goes[k] = !P.fixed && (near[k] < through || 2 * open[k] > all[k]);
				std::vector<int> leaf(label.size(), -1);
				bool some = false;
				for (const int c : loose)
					if (!goes[label[c]] && !(s.cell[c] & any)) { leaf[c] = label[c]; label[c] = -1; some = true; }
					else if (P.fixed) label[c] = -1;
				bool rest = false;
				for (const int c : loose) rest |= label[c] >= 0;
				if (rest) take(panel, label, count, speed, out, false, r);
				if (some) take(panel, leaf, count, speed, out, false, r, half);
			}
			else take(panel, label, count, speed, out, fam == Family::Rotten, r);
		}
		const int crumbs = fam == Family::Rotten ? 16 : fam == Family::Stone ? 9 : fam == Family::Wood ? 7 : 11;
		dust((int)(crumbs * clamp(force, 0.3, 1.6)), P.core == Rock && P.front == Ashlar ? Ashlar : P.core, fam == Family::Wood ? 1.8 : 2.6);
	}

	void Structure::split(Slab& piece, double u, double v, Tool tool, double power, uint64_t salt, Outcome& out)
	{
		const Family fam = stuffOf(bulkOf(*piece.panel)).family;
		const double force = power * grip(tool, fam);
		Random r(hashOf(salt, 14));
		const V3 spot = piece.panel->at(u, v, piece.panel->thick / 2);
		const Material mat = bulkOf(*piece.panel);
		for (int k = 0; k < (fam == Family::Rotten ? 12 : 6); ++k)
			out.crumbs.push_back({ spot, V3{ r.range(-140, 140), r.range(-140, 140), r.range(60, 260) }, (float)r.range(0.6, 2.2), (uint8_t)mat });
		if (force < 0.45 || piece.solids < 8) return;
		std::vector<int> label(piece.cell.size(), -1);
		for (size_t c = 0; c < label.size(); ++c) if (piece.cell[c] & Slab::Solid) label[c] = 0;
		const int count = piece.partition(label, (int)clamp(2 + std::floor(force) + (piece.solids > 60), 2, fam == Family::Rotten ? 7 : 5), r);
		Structure one;                                                       // the same way pieces leave a wall
		one.slabs.push_back(piece);
		std::vector<double> speed(count, 40 + 60 * force);
		one.take(0, label, count, speed, out, fam == Family::Rotten, r);
		out.changed.clear();
		for (Piece& p : out.pieces) p.panel = -1;
	}

	void Structure::chip(const Slab& piece, double u, double v, Tool tool, double power, uint64_t salt, Outcome& out, bool& stands)
	{
		stands = false;
		const Panel& p = *piece.panel;
		const Family fam = stuffOf(bulkOf(p)).family;
		const double force = power * grip(tool, fam);
		Random r(hashOf(salt, 15));
		const V3 spot = p.at(u, v, p.thick / 2);
		for (int k = 0; k < 6; ++k) out.crumbs.push_back({ spot, V3{ r.range(-140, 140), r.range(-140, 140), r.range(60, 260) }, (float)r.range(0.6, 2.2), (uint8_t)bulkOf(p) });
		if (force < 0.45 || piece.solids < 8) return;
		// What is struck: a rough round, further along the rows than across them.
		const int size = piece.w * piece.h;
		const double wide = 13 + 13 * std::min(force, 2.5);
		std::vector<int> label(size, -1);
		const auto at = [&](int c) { return V2{ (c % piece.w + piece.oi + 0.5) * Cell, (c / piece.w + piece.oj + 0.5) * Cell }; };
		int struck = 0;
		for (int c = 0; c < size; ++c)
			if (piece.cell[c] & Slab::Solid)
			{
				const V2 q = at(c);
				if (std::hypot((q.x - u) / 1.25, q.y - v) < wide * r.range(0.82, 1.12)) { label[c] = 0; ++struck; }
			}
		if (!struck) return;
		// What is left hangs together in some parts; one of them may stand.
		std::vector<int> part(size, -1), many;
		std::vector<uint8_t> foot;
		for (int c = 0; c < size; ++c)
		{
			if (part[c] >= 0 || label[c] >= 0 || !(piece.cell[c] & Slab::Solid)) continue;
			std::vector<int> open{ c };
			part[c] = (int)many.size(); many.push_back(0); foot.push_back(0);
			while (!open.empty())
			{
				const int a = open.back(); open.pop_back();
				++many[part[a]];
				const int i = a % piece.w, j = a / piece.w;
				if (j + piece.oj == 0) foot[part[a]] = 1;
				for (int k = 0; k < 4; ++k)
				{
					const int x = i + (k == 0) - (k == 1), y = j + (k == 2) - (k == 3), b = y * piece.w + x;
					if (x < 0 || y < 0 || x >= piece.w || y >= piece.h || part[b] >= 0 || label[b] >= 0 || !(piece.cell[b] & Slab::Solid)) continue;
					part[b] = part[c]; open.push_back(b);
				}
			}
		}
		int stays = -1;
		for (int k = 0; k < (int)many.size(); ++k) if ((p.kind != Kind::Wall || foot[k]) && (stays < 0 || many[k] > many[stays])) stays = k;
		if (stays >= 0)
		{
			// Its middle has to be over its foot, and enough of it there.
			double sum = 0, low = 1e9, high = -1e9; int feet = 0;
			for (int c = 0; c < size; ++c) if (part[c] == stays) { const double x = at(c).x; sum += x; if (c / piece.w + piece.oj == 0) { low = std::min(low, x); high = std::max(high, x); ++feet; } }
			const double middle = sum / many[stays];
			if (many[stays] < 0.12 * p.width * p.height / (Cell * Cell) || (p.kind == Kind::Wall && (feet < 3 || middle < low - 4 || middle > high + 4))) stays = -1;
		}
		if (stays < 0) { Slab all = piece; const size_t crumbs = out.crumbs.size(); split(all, u, v, tool, std::max(power, 0.6), salt, out); if (out.crumbs.size() > crumbs + 8) out.crumbs.resize(crumbs + 8); return; }
		piece.partition(label, struck > 30 ? 2 + (int)std::min(force, 2.0) : 1 + (struck > 10), r);
		int count = 0;
		for (const int l : label) count = std::max(count, l + 1);
		for (int k = 0; k < (int)many.size(); ++k) if (k != stays) { for (int c = 0; c < size; ++c) if (part[c] == k) label[c] = count; ++count; }
		Structure one;
		one.slabs.push_back(piece);
		one.take(0, label, count, std::vector<double>(count, 40 + 60 * force), out, fam == Family::Rotten, r);
		out.changed.clear();
		for (Piece& q : out.pieces) q.panel = -1;
		Piece rest;
		rest.slab = std::make_shared<Slab>(one.slabs[0]);
		rest.slab->touched = true;
		rest.middle = rest.slab->middle();
		out.pieces.push_back(std::move(rest));
		stands = true;
	}

	void Structure::blast(const V3& at, double radius, uint64_t salt, int most, Outcome& out)
	{
		struct Torn { int panel; std::vector<int> label; int count; };
		std::vector<Torn> all;
		int total = 0;
		for (int k = 0; k < (int)slabs.size(); ++k)
		{
			const Slab& s = slabs[k];
			const Panel& p = *s.panel;
			if (p.fixed || !s.solids) continue;
			const V3 in = at - p.origin;
			const double w = in.dot(p.N), off = w > 0 ? w : std::max(0.0, -p.thick - w), u = in.dot(p.U), v = in.dot(p.V);
			// Thick walls take more, the floor on the ground gives way downwards.
			const double far = radius * (1.06 - 0.3 * std::min(1.0, p.thick / 70)) * (p.grounded && p.kind == Kind::Floor ? 0.55 : 1.0);
			if (off >= far || u < -far || v < -far || u > p.width + far || v > p.height + far) continue;
			const double wide = std::sqrt(far * far - off * off);
			Torn t{ k, std::vector<int>(s.cell.size(), -1), 0 };
			for (int j = std::max(0, (int)((v - 1.2 * wide) / Cell)); j < std::min(s.h, (int)((v + 1.2 * wide) / Cell) + 1); ++j)
				for (int i = std::max(0, (int)((u - 1.2 * wide) / Cell)); i < std::min(s.w, (int)((u + 1.2 * wide) / Cell) + 1); ++i)
				{
					const size_t c = (size_t)j * s.w + i;
					if (!(s.cell[c] & Slab::Solid)) continue;
					const double d = std::hypot((i + 0.5) * Cell - u, (j + 0.5) * Cell - v);
					if (d < wide * (0.95 + 0.2 * noise((uint32_t)(salt + k * 7), i / 5.0, j / 5.0))) { t.label[c] = 0; ++t.count; }
				}
			if (!t.count) continue;
			total += t.count;
			all.push_back(std::move(t));
		}
		for (Torn& t : all)
		{
			Random r(hashOf(salt, 71, t.panel));
			slabs[t.panel].partition(t.label, std::max(1, std::min(14, (int)std::lround((double)most * t.count / total))), r);
			int count = 0;
			for (const int l : t.label) count = std::max(count, l + 1);
			take(t.panel, t.label, count, std::vector<double>(count, 200.0), out, true, r);
		}
		// Many small ones are only seen as crumbs.
		std::stable_sort(out.pieces.begin(), out.pieces.end(), [](const Piece& a, const Piece& b) { return a.slab->volume() > b.slab->volume(); });
		Random r(hashOf(salt, 72));
		while ((int)out.pieces.size() > most)
		{
			const Piece& q = out.pieces.back();
			for (int k = 0; k < 3; ++k) out.crumbs.push_back({ q.slab->panel->at(q.middle.x, q.middle.y, 0), {}, (float)r.range(2.0, 5.0), (uint8_t)bulkOf(*q.slab->panel) });
			out.pieces.pop_back();
		}
	}

	std::vector<int> Structure::neighbours(const std::vector<int>& panels) const
	{
		std::vector<int> all;
		for (const int p : panels) { all.push_back(p); for (const Link& l : links[p]) all.push_back(l.other); }
		std::sort(all.begin(), all.end());
		all.erase(std::unique(all.begin(), all.end()), all.end());
		return all;
	}

	namespace
	{
		/** How far masonry reaches over nothing, in cells: to one side, and between two sides that both stand. */
		struct Reach { int one, two; };
		Reach reachOf(const Panel& p)
		{
			if (p.kind == Kind::Garden) return { 9, 22 };                        // dry: no mortar holds a stone
			return stuffOf(bulkOf(p)).family == Family::Brick ? Reach{ 17, 70 } : Reach{ 14, 62 };
		}

		/**
		 * The cells of one part of a wall that stick out too far.  From every cell that something carries, the load is followed
		 * upwards for nothing, sideways for one a cell, and downwards, where only mortar holds, for two; once to the right and
		 * once to the left.  Going back costs four, so that odd shapes are reached without counting as held from both sides.
		 */
		std::vector<int> overhang(const Slab& s, const std::vector<int>& label, int part, const std::vector<int>& carried, Reach reach)
		{
			constexpr int Far = 1 << 20;
			std::vector<int> cost[2];
			for (int side = 0; side < 2; ++side)
			{
				std::vector<int>& d = cost[side];
				d.assign(s.cell.size(), Far);
				std::vector<std::vector<int>> ring(reach.two + 5);
				for (const int c : carried) { d[c] = 0; ring[0].push_back(c); }
				for (int r = 0; r <= reach.two; ++r)
					for (size_t n = 0; n < ring[r].size(); ++n)                      // it grows: upwards costs nothing
					{
						const int c = ring[r][n];
						if (d[c] != r) continue;
						const int i = c % s.w, j = c / s.w;
						const int steps[4][3] = { { i, j + 1, 0 }, { i, j - 1, 2 }, { i + 1, j, side ? 4 : 1 }, { i - 1, j, side ? 1 : 4 } };
						for (const auto& q : steps)
						{
							if (!s.solid(q[0], q[1])) continue;
							const int o = q[1] * s.w + q[0], next = r + q[2];
							if (label[o] != part || next >= d[o]) continue;
							d[o] = next;
							if (next <= reach.two) ring[next].push_back(o);
						}
					}
			}
			// Whole bricks and stones come, never half of one; what was cast in one piece has none, and crumbles where it sticks out.
			// (Rock, the one stuff of a village without joints, goes on falling as it did: whole or not at all.)
			const Stuff& bulk = stuffOf(bulkOf(*s.panel));
			const bool laid = bulk.across || bulk.down || bulkOf(*s.panel) < NumVillageMaterials;
			std::vector<std::pair<int64_t, int>> units;
			for (int c = 0; c < s.w * s.h; ++c) if (label[c] == part && (s.cell[c] & Slab::Solid)) units.push_back({ laid ? s.unitOf(c % s.w, c / s.w) : (int64_t)c, c });
			std::sort(units.begin(), units.end());
			std::vector<int> falls;
			for (size_t a = 0; a < units.size();)
			{
				size_t b = a; int n = 0;
				for (; b < units.size() && units[b].first == units[a].first; ++b)
				{
					const int l = cost[0][units[b].second], r = cost[1][units[b].second];
					n += std::min(l, r) > reach.one && l + r > reach.two;
				}
				if (2 * n > (int)(b - a)) for (size_t k = a; k < b; ++k) falls.push_back(units[k].second);
				a = b;
			}
			return falls;
		}
	}

	double Structure::pull(int panel, double u, double v, bool back, double most, uint64_t salt, Outcome* out)
	{
		Slab& s = slabs[panel];
		const Panel& P = *s.panel;
		if ((P.fixed && !s.leaves()) || !s.solids) return 0;
		int ci = (int)std::floor(u / Cell), cj = (int)std::floor(v / Cell);
		if (!s.solid(ci, cj))
		{
			double best = 1e9; const int i0 = ci, j0 = cj;
			for (int j = j0 - 2; j <= j0 + 2; ++j) for (int i = i0 - 2; i <= i0 + 2; ++i)
				if (const double d = std::hypot(u - (i + 0.5) * Cell, v - (j + 0.5) * Cell); s.solid(i, j) && d < best) { best = d; ci = i; cj = j; }
			if (best > 1e8) return 0;
		}
		const Material m = bulkOf(P);
		const double each = Cell * Cell * P.thick / 1000 * stuffOf(P.core).density;       // kg of a cell
		const bool board = !P.grounded && (P.kind == Kind::Prop || P.kind == Kind::Trim || P.kind == Kind::Fence || P.kind == Kind::Beam) && s.solids * each <= most;
		if (!board && ((P.kind != Kind::Wall && P.kind != Kind::Garden && P.kind != Kind::Chimney) || !built(stuffOf(m).family) || !stuffOf(m).across)) return 0;
		const int64_t unit = board ? 0 : s.unitOf(ci, cj);
		std::vector<int> label(s.cell.size(), -1), cells{ cj * s.w + ci };
		label[cells[0]] = 0;
		const uint8_t near = back ? Slab::HalfBack : Slab::HalfFront;
		double free = 0; int rim = 0;
		for (size_t k = 0; k < cells.size(); ++k)
		{
			const int c = cells[k], i = c % s.w, j = c / s.w;
			for (int d = 0; d < 4; ++d)
			{
				const int x = i + (d == 0) - (d == 1), y = j + (d == 2) - (d == 3);
				if (s.solid(x, y) && (board || s.unitOf(x, y) == unit)) { if (int& l = label[(size_t)y * s.w + x]; l < 0) { l = 0; cells.push_back(y * s.w + x); } continue; }
				++rim;
				if (!s.shape(x, y)) free += d == 2 ? 1 : 0.2;                   // nothing lies on the top course; a window's edge was built to hold
				else if (!s.solid(x, y) || (s.cell[(size_t)y * s.w + x] & near)) free += 1;
				else if (d == 0 ? s.crackRight[c] : d == 1 ? s.crackRight[c - 1] : d == 2 ? s.crackUp[c] : s.crackUp[c - s.w]) free += 0.7;
			}
		}
		if (!board && free < 0.33 * rim) return 0;
		const bool halved = (s.cell[cells[0]] & (Slab::HalfFront | Slab::HalfBack)) != 0, half = !board && s.leaves() && !halved;
		if (P.fixed && !half) return 0;
		const double weight = cells.size() * each * (half || halved ? 0.5 : 1);
		if (!out || weight > most) return weight;
		Random r(hashOf(s.salt, 17, salt));
		take(panel, label, 1, {}, *out, false, r, half ? near : 0);
		return weight;
	}

	void Structure::settle(const std::vector<int>& panels, Outcome& out, bool longAgo)
	{
		const size_t before = out.pieces.size();
		bool blocks = false;                                                  // something of an office block falls
		// Whole buildings: a beam may lose its last support two rooms away.
		std::vector<int> todo;
		for (const int p : panels)
		{
			const int b = plan->panels[p].building;
			if (b < 0)
			{                                                                 // a fence as far as its rails reach
				size_t next = todo.size();
				todo.push_back(p);
				for (; next < todo.size(); ++next)
					for (const Link& l : links[todo[next]]) if (std::find(todo.begin(), todo.end(), l.other) == todo.end()) todo.push_back(l.other);
				continue;
			}
			for (int k = 0; k < plan->buildings[b].numPanels; ++k) todo.push_back(plan->buildings[b].firstPanel + k);
		}
		std::sort(todo.begin(), todo.end());
		todo.erase(std::unique(todo.begin(), todo.end()), todo.end());

		struct Part { int panel, label, cells = 0; double u = 0, v = 0, u0 = 1e18, u1 = -1e18, v0 = 1e18, v1 = -1e18; int ground = 0; bool stands = false; };
		std::vector<Part> parts;
		std::vector<int> first(slabs.size(), -1), counts(slabs.size(), 0);
		std::vector<std::vector<int>> labels(todo.size());
		std::vector<int> slot(slabs.size(), -1);
		for (size_t t = 0; t < todo.size(); ++t)
		{
			const int p = todo[t];
			const Slab& s = slabs[p];
			slot[p] = (int)t;
			first[p] = (int)parts.size();
			if (!s.solids) continue;
			if (!s.touched)
			{                                                                 // whole: one part, without looking at its cells
				Part q; q.panel = p; q.label = 0; q.cells = s.solids;
				q.u0 = 0; q.v0 = 0; q.u1 = s.panel->width; q.v1 = s.panel->height; q.u = q.u1 / 2; q.v = q.v1 / 2; q.ground = s.panel->grounded ? s.w : 0;
				parts.push_back(q); counts[p] = 1;
				continue;
			}
			const bool cracksCut = s.panel->kind != Kind::Wall && s.panel->kind != Kind::Chimney && s.panel->kind != Kind::Garden && !s.cast();      // the steel in a cast beam holds across a crack
			std::vector<int>& label = labels[t];
			label.assign(s.cell.size(), -1);
			std::vector<int> stack;
			for (int c = 0; c < s.w * s.h; ++c)
			{
				if (label[c] >= 0 || !(s.cell[c] & Slab::Solid)) continue;
				Part q; q.panel = p; q.label = counts[p]++;
				label[c] = q.label; stack.push_back(c);
				while (!stack.empty())
				{
					const int a = stack.back(), i = a % s.w, j = a / s.w; stack.pop_back();
					const double u = (i + 0.5) * Cell, v = (j + 0.5) * Cell;
					++q.cells; q.u += u; q.v += v; q.u0 = std::min(q.u0, u); q.u1 = std::max(q.u1, u); q.v0 = std::min(q.v0, v); q.v1 = std::max(q.v1, v);
					if (s.onGround(i, j)) ++q.ground;
					for (int k = 0; k < 4; ++k)
					{
						const int x = i + (k == 0) - (k == 1), y = j + (k == 2) - (k == 3);
						if (!s.solid(x, y) || label[(size_t)y * s.w + x] >= 0) continue;
						if (cracksCut && (k == 0 ? s.crackRight[a] : k == 1 ? s.crackRight[a - 1] : k == 2 ? s.crackUp[a] : s.crackUp[a - s.w])) continue;
						label[(size_t)y * s.w + x] = q.label; stack.push_back(y * s.w + x);
					}
				}
				q.u /= q.cells; q.v /= q.cells;
				parts.push_back(q);
			}
		}
		const auto partAt = [&](int panel, V2 at)
		{
			if (slot[panel] < 0) return -1;
			const Slab& s = slabs[panel];
			if (!s.solids) return -1;
			if (!s.touched) return first[panel];
			const int ci = (int)std::floor(at.x / Cell), cj = (int)std::floor(at.y / Cell);
			const std::vector<int>& label = labels[slot[panel]];
			for (int ring = 0; ring <= 1; ++ring)
				for (int j = cj - ring; j <= cj + ring; ++j) for (int i = ci - ring; i <= ci + ring; ++i) if (s.solid(i, j)) return first[panel] + label[(size_t)j * s.w + i];
			return -1;
		};
		struct Hold { int by; V2 at; bool below; };
		std::vector<std::vector<Hold>> holds(parts.size());
		for (const int p : todo)
			for (const Link& l : links[p])
			{
				if (!l.rests) continue;
				const int a = partAt(p, l.here), b = partAt(l.other, l.there);
				if (a < 0 || b < 0) continue;
				const Part& q = parts[a];
				const V3 at = slabs[p].panel->at(l.here.x, l.here.y), middle = slabs[p].panel->at(q.u, q.v);
				holds[a].push_back({ b, l.here, at.z <= middle.z + 5 });
			}
		// Where a sill, a lintel or a board really lies against what holds it, cell by cell.  Only asked for what is broken or lies on
		// something broken: the few touching points of the plan say too little there.
		struct Touch { int by; double u, v; };
		std::vector<std::vector<Touch>> touches(parts.size());
		std::vector<uint8_t> asked(parts.size(), 0);                          // 1: the plan's touching points are enough, 2: `touches` counts
		const auto ask = [&](size_t k)
		{
			const Part& q = parts[k];
			const Slab& s = slabs[q.panel];
			const Panel& P = *s.panel;
			std::vector<int> on;
			bool broken = s.touched;
			for (const Link& l : links[q.panel])
				if (l.rests && std::find(on.begin(), on.end(), l.other) == on.end()) { on.push_back(l.other); broken |= slabs[l.other].touched; }
			asked[k] = broken ? 2 : 1;
			if (!broken) return;
			for (int c = 0; c < s.w * s.h; ++c)
			{
				if (!(s.cell[c] & Slab::Solid) || (s.touched && labels[slot[q.panel]][c] != q.label)) continue;
				const double u = (c % s.w + 0.5) * Cell, v = (c / s.w + 0.5) * Cell;
				for (const int o : on)
				{
					const Slab& t = slabs[o];
					const Panel& Q = *t.panel;
					if (!t.solids || slot[o] < 0) continue;
					const auto partOf = [&](double a, double b, double w)
					{
						const V3 d = P.at(a, b, w) - Q.origin;
						const double deep = -d.dot(Q.N);
						if (deep < -1 || deep > Q.thick + 1) return -1;
						const int i = (int)std::floor(d.dot(Q.U) / Cell), j = (int)std::floor(d.dot(Q.V) / Cell);
						return t.solid(i, j) ? first[o] + (t.touched ? labels[slot[o]][(size_t)j * t.w + i] : 0) : -1;
					};
					const V3 d = P.at(u, v, 0.5 * P.thick) - Q.origin;
					const double far = 0.9 * P.thick + 6, x = d.dot(Q.U), y = d.dot(Q.V), z = -d.dot(Q.N);
					if (x < -far || y < -far || z < -far || x > Q.width + far || y > t.h * Cell + far || z > Q.thick + far) continue;
					int by = -1;
					for (const double w : { -1.0, 0.25 * P.thick, 0.5 * P.thick, 0.75 * P.thick, P.thick + 1 })
						for (const V2 side : { V2{ 0, 0 }, V2{ -3, 0 }, V2{ 3, 0 }, V2{ 0, -3 }, V2{ 0, 3 } })
							if (by < 0) by = partOf(u + side.x, v + side.y, w);
					if (by >= 0) touches[k].push_back({ by, u, v });
				}
			}
		};
		/** Whether what it lies against holds it: on both sides of its middle, or with about half of its length built in. */
		const auto gripped = [&](size_t k)
		{
			const Part& q = parts[k];
			double u0 = 1e18, u1 = -1e18, v0 = 1e18, v1 = -1e18; int n = 0;
			for (const Touch& t : touches[k])
				if (parts[t.by].stands) { ++n; u0 = std::min(u0, t.u); u1 = std::max(u1, t.u); v0 = std::min(v0, t.v); v1 = std::max(v1, t.v); }
			if (!n || q.u < u0 - 3 || q.u > u1 + 3) return false;
			const double mv = 0.1 * (q.v1 - q.v0) + 3;
			return slabs[q.panel].panel->N.z < 0.9 || (q.v > v0 - mv && q.v < v1 + mv);
		};
		const auto stands = [&](size_t k)
		{
			const Part& q = parts[k];
			const Panel& P = *slabs[q.panel].panel;
			if (P.fixed) return true;
			const double area = q.cells * Cell * Cell / 10000;                 // square metres
			double load = 0; int n = 0;
			double u0 = 1e18, u1 = -1e18, v0 = 1e18, v1 = -1e18;
			bool foot = false;                                                  // a floor lies under it, as the plan gives one to what fills a frame
			for (const Hold& h : holds[k])
			{
				if (!parts[h.by].stands) continue;
				load += h.below ? 1.6 : 0.45; ++n;
				if (const Kind by = slabs[parts[h.by].panel].panel->kind; by == Kind::Floor || by == Kind::Roof) foot = true;
				u0 = std::min(u0, h.at.x); u1 = std::max(u1, h.at.x); v0 = std::min(v0, h.at.y); v1 = std::max(v1, h.at.y);
			}
			if (P.kind == Kind::Floor && P.grounded) return true;                // it lies on the earth
			if (P.kind == Kind::Trim || (P.kind == Kind::Prop && !q.ground))
			{
				if (!asked[k]) ask(k);
				if (asked[k] == 2) return gripped(k);
			}
			switch (P.kind)
			{
			case Kind::Wall: case Kind::Chimney: case Kind::Garden:
				if (load * 0.6 + q.ground * 0.5 < area) return false;
				// What fills a frame hangs between two columns or stands on the floor at its foot.  A column at one side alone does
				// not carry a panel: with the column at its other side and the floor under it gone, it goes too.  Only what is no
				// wider than masonry reaches over nothing clings to the one column (and `overhang`, below, trims that).
				if (P.kind == Kind::Wall && !P.frame && !q.ground && !foot && P.building >= 0 && plan->buildings[P.building].type == BuildingType::Office)
				{
					const double reach = reachOf(P).one * Cell;
					return n > 0 && q.u > u0 - reach && q.u < u1 + reach;
				}
				return true;
			case Kind::Beam: case Kind::Floor: case Kind::Roof:
			{
				if (q.ground > 1 && P.kind == Kind::Beam) return true;
				if (!n || load * 1.2 < area) return false;
				const double mu = 0.14 * (q.u1 - q.u0) + 3, mv = 0.14 * (q.v1 - q.v0) + 3;
				return q.u > u0 - mu && q.u < u1 + mu && q.v > v0 - mv && q.v < v1 + mv;
			}
			case Kind::Door:
				// Two hinges carry it: they tear out when a third of it is gone, or after a few hard blows.
				return slabs[q.panel].hung(q.cells) && (n > 0 || q.ground > 0);
			case Kind::Prop:
				// A board that lies on others needs them on both sides of its middle.
				if (P.N.z > 0.9 && !q.ground) return n > 0 && q.u > u0 - 0.1 * P.width - 3 && q.u < u1 + 0.1 * P.width + 3 && q.v > v0 - 0.1 * P.height - 3 && q.v < v1 + 0.1 * P.height + 3;
				return n > 0 || q.ground > 0;
			case Kind::Fence:
				// A rail needs a post on either side of its middle; a short end hangs on by its nails.
				return q.ground > 0 || (n && ((q.u > u0 - 12 && q.u < u1 + 12) || std::min(std::fabs(q.u - u0), std::fabs(q.u - u1)) < 34));
			default: return n > 0 || q.ground > 0;
			}
		};
		for (bool more = true; more;)
		{
			more = false;
			for (size_t k = 0; k < parts.size(); ++k) if (!parts[k].stands && stands(k)) parts[k].stands = more = true;
		}
		// A block of offices comes down in few large parts, for whole storeys fall at once there: the more falls, the less each
		// part is divided, and of a great fall the many small things are only seen as dust, chairs and shards among slabs and beams.
		const auto inBlock = [&](const Part& q) { const int b = plan->panels[q.panel].building; return b >= 0 && plan->buildings[b].type == BuildingType::Office; };
		const auto volumeOf = [&](const Part& q) { return q.cells * plan->panels[q.panel].thick; };
		int falling = 0; double least = 0;
		{
			std::vector<double> volumes;
			for (const Part& q : parts) if (!q.stands && inBlock(q)) volumes.push_back(volumeOf(q));
			falling = (int)volumes.size();
			if (falling > MostFall) { std::nth_element(volumes.begin(), volumes.end() - MostFall, volumes.end()); least = volumes[volumes.size() - MostFall]; }
		}
		for (size_t k = 0; k < parts.size(); ++k)
		{
			const Part& q = parts[k];
			Slab& s = slabs[q.panel];
			std::vector<int> label;
			int cells = q.cells;
			if (q.stands)
			{                                                                 // it stands, but some of it may stick out too far
				if (!s.touched || !s.leaves() || s.panel->fixed) continue;
				const std::vector<int>& mine = labels[slot[q.panel]];
				std::vector<int> carried;
				if (s.panel->grounded) for (int c = 0; c < std::min(3, s.h) * s.w; ++c) if (mine[c] == q.label && (s.cell[c] & Slab::Solid)) carried.push_back(c);
				for (const Hold& h : holds[k])
				{
					if (!parts[h.by].stands) continue;
					const int ci = (int)std::floor(h.at.x / Cell), cj = (int)std::floor(h.at.y / Cell);
					for (int j = cj - 1; j <= cj + 1; ++j) for (int i = ci - 1; i <= ci + 1; ++i) if (s.solid(i, j) && mine[(size_t)j * s.w + i] == q.label) carried.push_back(j * s.w + i);
				}
				const std::vector<int> falls = overhang(s, mine, q.label, carried, reachOf(*s.panel));
				if (falls.size() < 12) continue;
				label.assign(s.cell.size(), -1);
				for (const int c : falls) label[c] = 0;
				cells = (int)falls.size();
			}
			else
			{
				label.assign(s.cell.size(), -1);
				for (size_t c = 0; c < label.size(); ++c) if ((s.cell[c] & Slab::Solid) && (!s.touched || labels[slot[q.panel]][c] == q.label)) label[c] = 0;
			}
			Random r(hashOf(s.salt, 15, (uint64_t)s.solids, (uint64_t)q.label));
			const double area = cells * Cell * Cell / 10000;
			int count = 1;
			const bool block = inBlock(q);
			if (block && !q.stands && volumeOf(q) < least)
			{                                                                 // dust
				Random d(hashOf(s.salt, 16, (uint64_t)s.solids, (uint64_t)q.label));
				for (size_t c = 0; c < label.size(); ++c)
				{
					if (label[c] < 0) continue;
					s.cell[c] &= ~Slab::Solid; --s.solids;
					if (d.chance(4.0 / cells)) out.crumbs.push_back({ s.panel->at((c % s.w + 0.5) * Cell, (c / s.w + 0.5) * Cell, s.panel->thick * d.unit()), {}, (float)d.range(2.0, 5.0), (uint8_t)bulkOf(*s.panel) });
				}
				out.gone += cells; s.touched = true; out.changed.push_back(q.panel);
				continue;
			}
			if (block)
			{
				blocks = true;
				const int most = falling > MostFall / 2 ? 1 : falling > MostFall / 5 ? 2 : 4;
				if (s.panel->kind == Kind::Wall) count = (int)clamp(std::round(area / 2.5), 1, std::min(3, most));
				else if (s.panel->kind == Kind::Roof || s.panel->kind == Kind::Floor) count = (int)clamp(std::round(area / 6), 1, most);
			}
			else if (s.panel->kind == Kind::Wall || s.panel->kind == Kind::Chimney || s.panel->kind == Kind::Garden) count = (int)clamp(std::round(area / 0.35), 1, 9);
			else if (s.panel->kind == Kind::Roof || s.panel->kind == Kind::Floor) count = (int)clamp(std::round(area / 1.1), 1, 10);
			else if (std::max(q.u1 - q.u0, q.v1 - q.v0) > 260) count = 2;
			count = s.partition(label, count, r, block, longAgo);
			const bool was = s.touched;
			take(q.panel, label, count, {}, out, false, r);
			if (!was && !s.solids) s.touched = true;
			// Parts of one slab are told apart by the labels made above, so its other parts stay valid.
		}
		// The last word on how much one step may throw down.
		if (blocks && out.pieces.size() > before + MostFall)
		{
			std::stable_sort(out.pieces.begin() + before, out.pieces.end(), [](const Piece& a, const Piece& b) { return a.slab->volume() > b.slab->volume(); });
			while (out.pieces.size() > before + MostFall)
			{
				const Piece& q = out.pieces.back();
				Random r(hashOf(q.slab->salt, 16, (uint64_t)q.slab->solids));
				for (int k = 0; k < 3; ++k) out.crumbs.push_back({ q.slab->panel->at(q.middle.x, q.middle.y, q.slab->panel->thick * r.unit()), {}, (float)r.range(2.0, 5.0), (uint8_t)bulkOf(*q.slab->panel) });
				out.pieces.pop_back();
			}
		}
	}
}
