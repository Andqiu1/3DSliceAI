// How a golem looks.  Everything is put together from one shape, the lump: a cube blown up towards a ball as far as one likes, bent
// and roughened.  A brick is one, and so are a boulder, a slate, a tile and a board.
#include "VillageGolem.h"
#include "VillageDraw.h"

#include <cstring>
#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

namespace village
{
	using namespace draw;

	const char* nameOf(Stock s)
	{
		static const char* Names[] = { "Old brick", "Red brick", "White brick", "Sandstone", "Field stone", "Grey stone", "Slate", "Clay tile", "Plaster", "Timber", "Rotten wood" };
		static_assert((int)(sizeof(Names) / sizeof(Names[0])) == NumStocks, "a name for every account");
		return s < Stock::Count ? Names[(int)s] : "Earth";
	}
	Stock stockOf(Material m)
	{
		// A row for every material, in their order.  The stuffs of the other kinds of places get no accounts of their own (the golems'
		// networks know eleven): each goes to the account it is most like, or to none, and is then worth nothing.
		constexpr Stock None = Stock::Count;
		static const Stock Of[] = {
			/* OldBrick, RedBrick, Ashlar, ClayPlaster          */ Stock::OldBrick, Stock::RedBrick, Stock::Sandstone, Stock::Plaster,
			/* GreyPlaster, ClayTile, SlateTile, Cobble         */ Stock::Plaster, Stock::ClayTile, Stock::Slate, Stock::FieldStone,
			/* FloorPlanks, PaintedPlanks, Pine, RottenWood     */ Stock::Timber, Stock::Timber, Stock::Timber, Stock::RottenWood,
			/* Trail, Soil, DryGrass, Rock                      */ None, None, None, Stock::FieldStone,
			/* MossyStone, MossyAshlar, FieldStone, GreyStone   */ Stock::OldBrick, Stock::Sandstone, Stock::FieldStone, Stock::GreyStone,
			/* MossyBrick, WhiteBrick                           */ Stock::RedBrick, Stock::WhiteBrick,
			/* Concrete, StainedConcrete, PaintedConcrete       */ Stock::GreyStone, Stock::GreyStone, Stock::GreyStone,
			/* Asphalt, Paving, WarmPlaster                     */ None, Stock::GreyStone, Stock::Plaster,
			/* Carpet, Linoleum, Terrazzo, FloorTile            */ None, None, Stock::GreyStone, Stock::GreyStone,
			/* Laminate, Veneer, GreyVeneer, Leather            */ Stock::Timber, Stock::Timber, Stock::Timber, None,
			/* SheetMetal, CorrugatedIron, RustyMetal, Glass    */ None, None, None, None };
		static_assert((int)(sizeof(Of) / sizeof(Of[0])) == NumMaterials, "an account, or none, for every material");
		return m < NumMaterials ? Of[m] : None;
	}
	Material skinOf(Stock s)
	{
		static const Material Skins[] = { OldBrick, RedBrick, WhiteBrick, Ashlar, FieldStone, GreyStone, SlateTile, ClayTile, ClayPlaster, Pine, RottenWood };
		static_assert((int)(sizeof(Skins) / sizeof(Skins[0])) == NumStocks, "a look for every account");
		return Skins[s < Stock::Count ? (int)s : 0];
	}
	Material mainStuff(const Slab& p)
	{
		if (!p.panel) return Soil;
		if (p.panel->kind == Kind::Roof)
		{
			// The roof of a frame is a slab with a skin of roofing on it: a piece of it is its concrete, as a piece of the floor under
			// its carpet is, and not the asphalt, which no account takes.
			if (p.panel->frame) return p.panel->core;
			int tiled = 0;
			for (const uint8_t c : p.cell) tiled += (c & Slab::Solid) && !(c & Slab::BareFront);
			return 2 * tiled >= p.solids ? p.panel->front : p.panel->back;
		}
		if (p.layered(false) || p.layered(true))
		{
			// Plaster, if most of what can be seen of it is that.
			int plaster = 0;
			for (const uint8_t c : p.cell) if (c & Slab::Solid) plaster += (p.layered(false) && p.level(c, false) == 0) + (p.layered(true) && p.level(c, true) == 0);
			if (plaster > 1.2 * p.solids) return p.layered(false) ? p.panel->front : p.panel->back;
		}
		return p.panel->core == Rock ? p.panel->front : p.panel->core;      // cut stone has rock inside
	}
	Material mainStuff(const Panel& p)
	{
		if (p.kind == Kind::Roof) return p.front;
		if (p.kind == Kind::Wall && stuffOf(p.front).family == Family::Plaster && stuffOf(p.back).family == Family::Plaster) return p.front;
		return p.core == Rock ? p.front : p.core;
	}

	namespace
	{
		/** What the painted parts are made of: the squares of Art/golem_paint.png, which scripts/make_golem_paint.py draws. */
		struct Made { enum : int { Mineral, Iron, Brass, Leather, Cloth, Rope, Wood, Leaf, Petal, Moss, Fungus, Glow, Bark, Glass, Steel, Lichen }; };
		constexpr double PaintTile = 6.4;             // cm that one square covers
		struct Color { double r, g, b; int made = Made::Mineral; };
		/** The material of the paint reads the square out of the fourth number of a vertex. */
		uint8_t squareOf(const Color& c) { return (uint8_t)(c.made * 16 + 8); }

		struct Turn
		{
			V3 x{ 1, 0, 0 }, y{ 0, 1, 0 }, z{ 0, 0, 1 };
			V3 of(V3 p) const { return x * p.x + y * p.y + z * p.z; }
		};
		/** Turned about Z by `yaw`, then tipped about Y by `pitch` (nose up) and X by `roll`, in radians. */
		Turn turned(double yaw, double pitch = 0, double roll = 0)
		{
			const auto spin = [&](V3 p)
			{
				p = { p.x, p.y * std::cos(roll) - p.z * std::sin(roll), p.y * std::sin(roll) + p.z * std::cos(roll) };
				p = { p.x * std::cos(pitch) - p.z * std::sin(pitch), p.y, p.x * std::sin(pitch) + p.z * std::cos(pitch) };
				return V3{ p.x * std::cos(yaw) - p.y * std::sin(yaw), p.x * std::sin(yaw) + p.y * std::cos(yaw), p.z };
			};
			return { spin({ 1, 0, 0 }), spin({ 0, 1, 0 }), spin({ 0, 0, 1 }) };
		}

		struct Lump
		{
			V3 at, half;
			Turn turn;
			Material m = OldBrick;
			double square = 9;                        // 2 a ball, 5 a worn stone, 12 a sharp block
			double rough = 0.03;                      // how uneven, as a part of its size
			int grain = 1;                            // the axis its long side or its fibres run along
			double moss = 0;                          // 0 to 0.75
			double broken = 0;
			int fine = 0;                             // extra rows of points, for round and bent ones
			double bow = 0;                           // cm its middle rises above its ends, along the grain (a tile is bowed across it)
			double taper = 0;                         // how much narrower its top is
			double shade = 1;
			bool thin = false;                        // a sheet: its rims need no points of their own
			int chips = -1;                           // corners that are knocked off; -1: as many as suit it
			double close = 1;                         // how large the texture is drawn: 1 as on a wall
		};

		class Sculptor
		{
		public:
			Sculptor(GolemBody& b, const Joints& j, uint64_t salt, bool far, bool works) : body(b), joints(j), r(salt), coarse(far), worker(works) {}
			GolemBody& body;
			const Joints& joints;
			Random r;
			bool coarse = false, worker = false;      // as it is drawn from further off; whether its right hand holds a tool
			Limb limb = Limb::Pelvis;
			struct Solid { V3 at, half; Turn turn; };
			std::vector<Solid> solids[NumLimbs];
			struct Range { size_t from, to; int solid; };
			std::vector<Range> ranges[NumLimbs];

			double jit(double k) { return r.range(-k, k); }
			Mesh& skin() { return body.skin[(int)limb]; }
			Mesh& paint() { return body.paint[(int)limb]; }

			/** All places are given from the ground between the feet; the part they belong to takes them about its joint. */
			void lump(const Lump& l, const Color* color = nullptr)
			{
				Mesh& m = color ? paint() : skin();
				const V3 joint = body.joint[(int)limb];
				const uint64_t salt = r.next();
				std::vector<double> rows;
				const double edge = l.square >= 7 ? 0.84 : 0.62;
				const int fine = coarse ? l.fine / 2 : l.fine;
				rows = { -1, -edge };
				for (int k = 1; k <= fine; ++k) rows.push_back(-edge + 2 * edge * k / (fine + 1));
				rows.push_back(edge); rows.push_back(1);
				const double big = std::max(l.half.x, std::max(l.half.y, l.half.z));
				if (l.square < 7) { if (big > (coarse ? 6.0 : 1.0)) { rows.insert(rows.begin() + 1, -0.84); rows.insert(rows.end() - 1, 0.84); } }      // nobody sees how round a nail is
				else if (coarse && !fine && l.bow == 0 && big < 5.0) rows = { -1, 1 };
				else if (!coarse && !l.thin && big > 1.6) { rows = { -1, -0.91, -0.62, 0.62, 0.91, 1 }; for (int k = 1; k <= l.fine; ++k) rows.insert(rows.end() - 3, -0.62 + 1.24 * k / (l.fine + 1)); }
				// Flat cuts where corners have come off.
				struct Cut { V3 way; double at; };
				std::vector<Cut> cuts;
				if (!coarse && l.square >= 7 && !l.thin && l.rough > 0)
				{
					Random c(hashOf(salt, 77));
					const int many = l.chips >= 0 ? l.chips : l.half.x * l.half.y * l.half.z > 14 ? c.pick(4) : 0;
					for (int k = 0; k < many; ++k)
					{
						const V3 w{ (c.chance(0.5) ? 1 : -1) * c.range(0.35, 1), (c.chance(0.5) ? 1 : -1) * c.range(0.35, 1), (c.chance(0.5) ? 1 : -1) * c.range(0.35, 1) };
						const double all = std::fabs(w.x) + std::fabs(w.y) + std::fabs(w.z), len = w.length();
						cuts.push_back({ w * (1 / len), all / len * c.range(0.80, 0.91) });
					}
				}
				const std::vector<double> rim{ -1, 1 };
				const auto place = [&](V3 q)
				{
					const double p = l.square, k = std::pow(std::pow(std::fabs(q.x), p) + std::pow(std::fabs(q.y), p) + std::pow(std::fabs(q.z), p), -1 / p);
					q = q * k;
					for (const Cut& c : cuts) if (const double over = q.dot(c.way) - c.at; over > 0) q = q - c.way * over;
					V3 o{ q.x * l.half.x, q.y * l.half.y, q.z * l.half.z };
					if (l.taper != 0) { const double t = 1 - l.taper * 0.5 * (q.z + 1); o.x *= t; o.y *= t; }
					if (l.rough > 0)
					{
						// Three slices of flat noise make it uneven all round.
						const double f = 1.1, d = noise(salt, o.x / big * f + 3.1, o.y / big * f) + noise(salt + 1, o.y / big * f, o.z / big * f + 1.7) + noise(salt + 2, o.z / big * f + 5.3, o.x / big * f);
						const double g = 3.7, e = noise(salt + 3, o.x / big * g, o.y / big * g + 2.0) + noise(salt + 4, o.y / big * g + 4.4, o.z / big * g);
						const double much = 1 + l.rough * (d + 0.3 * e);
						o = o * much;
					}
					if (l.bow != 0)                        // along the grain for a board, across it for a tile
					{
						const double t = l.grain == 0 ? q.y : q.x;
						o.z += l.bow * (1 - t * t);
					}
					return l.at + l.turn.of(o) - joint;
				};
				// One stone of the texture for this lump, or any place in those without joints.
				const Stuff& s = stuffOf(l.m);
				const Joints& j = joints;
				double cu, cv, hu = 0.5, hv = 0.5;
				const int across = std::max(1, s.across), down = std::max(1, s.down);
				if (s.across && s.down)
				{
					const int row = r.pick(down), unit = r.pick(across);
					const double bond = row * s.bond - std::floor(row * s.bond);
					const double a = (unit + 0.5 - j.shiftU[l.m] - bond) / s.across, b = (row + 0.5 - j.shiftV[l.m]) / s.down;
					cu = s.upright ? b : a; cv = s.upright ? a : b;
					const double ha = (0.44 - s.vary) / s.across, hb = (0.44 - 0.6 * s.vary) / s.down;
					hu = s.upright ? hb : ha; hv = s.upright ? ha : hb;
				}
				else { cu = r.unit(); cv = r.unit(); }
				const bool celled = s.across && s.down;
				const bool longX = celled ? hu >= hv : s.grainAlongX;
				static const int Axes[3][2] = { { 1, 2 }, { 0, 2 }, { 0, 1 } };
				const double half[3] = { l.half.x, l.half.y, l.half.z };
				const Range range{ m.vertices.size(), 0, (int)solids[(int)limb].size() };
				for (int f = 0; f < 6; ++f)
				{
					const int out = f / 2, sign = f % 2 ? 1 : -1;
					int e0 = Axes[out][0], e1 = Axes[out][1];
					if (l.grain == e1 || (l.grain == out && half[e1] > half[e0])) std::swap(e0, e1);       // e0: the long way of this face
					// The rims of a sheet, and across: two rows of points do.
					const std::vector<double>& ra = l.thin && e0 == 2 ? rim : rows, & rb = l.thin && e1 == 2 ? rim : rows;
					const int na = (int)ra.size(), nb = (int)rb.size();
					const auto cube = [&](double a, double b) { double q[3]; q[out] = sign; q[e0] = a; q[e1] = b; return V3{ q[0], q[1], q[2] }; };
					// As large as on a wall, or smaller if the stone in the texture is too small for the face.
					double k = l.close / s.tile;
					const double most0 = longX ? hu : hv, most1 = longX ? hv : hu;
					if (celled) k = std::min(k, std::min(most0 / half[e0], most1 / half[e1]));
					const double fu = r.chance(0.5) ? 1 : -1, slide = celled ? 0 : r.unit();
					const double pu = 0.37 * f + cu, pv = 0.61 * f + cv;
					const bool inwards = ((e0 + 1) % 3 == e1) != (sign > 0);              // of this face's two ways, the first across the second
					const uint32_t first = (uint32_t)m.vertices.size();
					for (int b = 0; b < nb; ++b)
						for (int a = 0; a < na; ++a)
						{
							const V3 p = place(cube(ra[a], rb[b]));
							const double h = 0.01;
							const V3 pa = place(cube(ra[a] + h, rb[b])) - place(cube(ra[a] - h, rb[b])), pb = place(cube(ra[a], rb[b] + h)) - place(cube(ra[a], rb[b] - h));
							V3 nn = pa.cross(pb).unit();
							if (inwards) nn = nn * -1;
							const double x = ra[a] * half[e0] * k * fu, y = rb[b] * half[e1] * k;
							const V3 A = (pa * fu - nn * (pa * fu).dot(nn)).unit(), B0 = pb - nn * pb.dot(nn), B = B0.unit();
							const double light = 0.82 + 0.18 * nn.z;
							if (color) put(m, p, nn, A, B, pu + ra[a] * half[e0] * fu / PaintTile, pv + rb[b] * half[e1] / PaintTile, byteOf(color->r * l.shade), byteOf(color->g * l.shade), byteOf(color->b * l.shade), squareOf(*color));
							else if (longX) put(m, p, nn, A, B, cu + slide + x, cv + y, l.m, byteOf(light * l.shade), byteOf(l.broken), 0);
							else put(m, p, nn, B, A, cu + y, cv + slide + x, l.m, byteOf(light * l.shade), byteOf(l.broken), 0);
							if (!color && l.moss > 0) m.vertices.back().spare = byteOf(std::min(0.78, std::max(0.0, l.moss * (0.55 + 0.45 * nn.z) + 0.12 * noise(salt + 9, p.x / 9, p.y / 9 + p.z / 7))));
						}
					for (int b = 0; b + 1 < nb; ++b)
						for (int a = 0; a + 1 < na; ++a)
						{
							const uint32_t p0 = first + (uint32_t)(b * na + a), p1 = p0 + 1, p2 = p0 + (uint32_t)na, p3 = p2 + 1;
							const Vertex& v0 = m.vertices[p0]; const Vertex& v3 = m.vertices[p3];
							const V3 nn = (V3{ v0.nx, v0.ny, v0.nz } + V3{ v3.nx, v3.ny, v3.nz }).unit();
							face(m, p0, p1, p3, nn);
							face(m, p0, p3, p2, nn);
						}
				}
				if (!color)
				{
					solids[(int)limb].push_back({ l.at - joint, l.half, l.turn });
					ranges[(int)limb].push_back({ range.from, m.vertices.size(), range.solid });
				}
			}

			/** Gaps between the stones are dark: what lies close before a point takes its light. */
			void shade()
			{
				for (int p = 0; p < NumLimbs; ++p)
					for (const Range& g : ranges[p])
						for (size_t i = g.from; i < g.to; ++i)
						{
							Vertex& v = body.skin[p].vertices[i];
							double open = 1;
							for (const double far : { 0.9, 2.6, 5.5 })
							{
								const V3 at = V3{ v.x, v.y, v.z } + V3{ v.nx, v.ny, v.nz } * far;
								for (int k = 0; k < (int)solids[p].size(); ++k)
								{
									if (k == g.solid) continue;
									const Solid& s = solids[p][k];
									const V3 d = at - s.at;
									const double x = std::fabs(d.dot(s.turn.x)) / s.half.x, y = std::fabs(d.dot(s.turn.y)) / s.half.y, z = std::fabs(d.dot(s.turn.z)) / s.half.z;
									if (x < 1 && y < 1 && z < 1) { open *= far < 1 ? 0.55 : far < 3 ? 0.74 : 0.86; break; }
								}
							}
							v.light = (uint8_t)std::lround(v.light * open);
						}
				// What is painted has no number for the light, so its colour takes it.  Metal keeps some more.
				for (int p = 0; p < NumLimbs; ++p)
					for (Vertex& v : body.paint[p].vertices)
					{
						const V3 at = V3{ v.x, v.y, v.z } + V3{ v.nx, v.ny, v.nz } * 1.8;
						for (const Solid& s : solids[p])
						{
							const V3 d = at - s.at;
							if (std::fabs(d.dot(s.turn.x)) >= s.half.x || std::fabs(d.dot(s.turn.y)) >= s.half.y || std::fabs(d.dot(s.turn.z)) >= s.half.z) continue;
							for (uint8_t* c : { &v.material, &v.light, &v.broken }) *c = (uint8_t)std::lround(*c * 0.62);
							break;
						}
					}
			}

			/** A stem through some places, in the skin or in a colour. */
			void stem(const std::vector<V3>& at, const std::vector<double>& wide, Material mat, const Color* color = nullptr, double moss = 0)
			{
				Mesh& m = color ? paint() : skin();
				const V3 joint = body.joint[(int)limb];
				const Stuff& s = stuffOf(mat);
				const int N = coarse ? 5 : 9, R = (int)at.size();
				const double u0 = r.unit(), v0 = r.unit();
				double along = 0;
				const double laps = std::max(1.0, std::round(2 * Pi * wide[R / 2] / PaintTile));       // whole squares round it
				const uint32_t first = (uint32_t)m.vertices.size();
				for (int i = 0; i < R; ++i)
				{
					if (i) along += (at[i] - at[i - 1]).length();
					const V3 way = (at[std::min(i + 1, R - 1)] - at[std::max(i - 1, 0)]).unit();
					const V3 side = way.cross(std::fabs(way.z) < 0.9 ? V3{ 0, 0, 1 } : V3{ 1, 0, 0 }).unit(), up = way.cross(side);
					for (int k = 0; k <= N; ++k)
					{
						const double a = 2 * Pi * k / N;
						const V3 n = side * std::cos(a) + up * std::sin(a), t = up * std::cos(a) - side * std::sin(a);
						const V3 p = at[i] + n * (wide[i] * (1 + 0.10 * std::sin(3 * a + i))) - joint;
						const double g = along / s.tile + u0, c = a * wide[i] / s.tile + v0;
						if (color) put(m, p, n, way, t, along / PaintTile + u0, laps * k / N + v0, byteOf(color->r), byteOf(color->g), byteOf(color->b), squareOf(*color));
						else if (s.grainAlongX) put(m, p, n, way, t, g, c, mat, byteOf(0.82 + 0.18 * n.z), 0, byteOf(moss));
						else put(m, p, n, t, way, c, g, mat, byteOf(0.82 + 0.18 * n.z), 0, byteOf(moss));
					}
				}
				for (int i = 0; i + 1 < R; ++i)
					for (int k = 0; k < N; ++k)
					{
						const uint32_t a = first + (uint32_t)(i * (N + 1) + k), b = a + 1, c = a + N + 1, d = c + 1;
						const Vertex& v = m.vertices[a], & w = m.vertices[d];
						const V3 n{ (double)v.nx + w.nx, (double)v.ny + w.ny, (double)v.nz + w.nz };
						face(m, a, b, d, n);
						face(m, a, d, c, n);
					}
			}
			/** A leaf, seen from both sides. */
			void leaf(V3 from, V3 way, V3 up, double size, Color c)
			{
				Mesh& m = paint();
				if (c.made == Made::Mineral) c.made = Made::Leaf;
				const V3 joint = body.joint[(int)limb], side = way.cross(up).unit();
				static const double Shape[][2] = { { 0, 0 }, { 0.22, 0.30 }, { 0.55, 0.36 }, { 1.0, 0 }, { 0.55, -0.36 }, { 0.22, -0.30 } };
				for (const double s : { 1.0, -1.0 })
				{
					const uint32_t a = (uint32_t)m.vertices.size();
					for (const auto& q : Shape)
					{
						const V3 p = from + way * (q[0] * size) + side * (q[1] * size) + up * (0.25 * size * q[0] * (1 - q[0]) - 0.35 * std::fabs(q[1]) * size * 0.4) - joint;
						put(m, p, (up * s + side * (q[1] * 0.8)).unit(), way, side, q[0], 0.5 + 1.3 * q[1], byteOf(c.r * (0.8 + 0.4 * q[0])), byteOf(c.g * (0.8 + 0.4 * q[0])), byteOf(c.b), squareOf(c));
					}
					for (uint32_t k = 1; k + 1 < 6; ++k) face(m, a, a + k, a + k + 1, up * s);
				}
			}

			/** The eyes: two lights deep in dark sockets.  `front`: how far forward the face lies there; `fitted`: about, it is looked up. */
			void eyes(double front, double apart, double z, double w, double h, Color glow, double tip = 0, bool fitted = false)
			{
				limb = Limb::Head;
				glow.made = Made::Glow;
				const double about = front;
				for (const double side : { -1.0, 1.0 })
				{
					if (fitted)                            // an uneven face: as far forward as it is just there
					{
						double most = about - 1.2;
						for (const Vertex& v : skin().vertices)
							if (const V3 q = V3{ v.x, v.y, v.z } + body.joint[(int)limb]; std::fabs(q.y - side * apart) < w + 0.5 && std::fabs(q.z - z) < h + 0.3 && q.x < about + 3) most = std::max(most, q.x);
						front = most + 0.15;
					}
					const Color dark{ 0.012, 0.010, 0.009 };
					Lump socket; socket.at = { front - 0.8, side * apart, z }; socket.half = { 1.2, w + 0.9, h + 0.9 }; socket.square = 6; socket.rough = 0.02;
					socket.turn = turned(0, 0, side * tip);
					lump(socket, &dark);
					Mesh keep = std::move(paint());
					paint() = Mesh();
					Lump eye = socket; eye.at.x = front + 0.05; eye.half = { 0.9, w, h }; eye.square = 4; eye.rough = 0; eye.fine = 2;
					const Color rim{ glow.r * 0.42, glow.g * 0.34, glow.b * 0.30, Made::Glow };
					lump(eye, &rim);
					Lump core = eye; core.at.x += 0.22; core.half = { 0.9, 0.70 * w, 0.72 * h }; lump(core, &glow);
					Lump spark = eye; spark.at = core.at + V3{ 0.25, -0.30 * w, 0.32 * h }; spark.half = { 0.9, 0.20 * w, 0.20 * h }; spark.fine = 0; const Color white{ 1, 1, 0.96, Made::Glow }; lump(spark, &white);
					const uint32_t base = (uint32_t)body.eyes.vertices.size();
					body.eyes.vertices.insert(body.eyes.vertices.end(), paint().vertices.begin(), paint().vertices.end());
					for (const uint32_t i : paint().indices) body.eyes.indices.push_back(base + i);
					paint() = std::move(keep);
					body.eye[side > 0] = V3{ front + 1, side * apart, z } - body.joint[(int)Limb::Head];
				}
			}

			// ---- joints ----------------------------------------------------------------------------------------------

			/** What follows belongs to the left or the right one of a pair. */
			void on(Limb left, double side0) { limb = (Limb)((int)left + (side0 > 0)); }
			/** A ball in a joint, so that nothing gapes when it bends. */
			void ball(Material m, V3 at, V3 half, double rough = 0.02, double shade0 = 0.8, double square = 2.3)
			{
				Lump b; b.m = m; b.at = at; b.half = half; b.square = square; b.rough = rough; b.fine = 1; b.shade = shade0; b.grain = 1; lump(b);
			}
			/** A pin through a joint, from side to side. */
			void pin(V3 at, double long0, double wide, Color c)
			{
				Lump b; b.at = at; b.half = { wide, long0, wide }; b.square = 3; b.rough = 0; b.fine = 1; lump(b, &c);
			}
			static constexpr double Knee = 13.2, Elbow = 31.8, Wrist = 21.8;

			// ---- small things ----------------------------------------------------------------------------------------

			/** How far forward this part reaches at a place on its front. */
			double frontAt(double y, double z, double wide, double other)
			{
				double most = -1e9;
				const V3 j = body.joint[(int)limb];
				for (const Vertex& v : skin().vertices) if (std::fabs(v.y + j.y - y) < wide && std::fabs(v.z + j.z - z) < wide) most = std::max(most, (double)v.x + j.x);
				return most > -1e8 ? most : other;
			}
			/** A hand: a palm, three fingers of two pieces and a thumb.  The palm looks at the body, and a fist closes about what it holds. */
			void hand(Material m, double y, double s, double square, double rough, double moss = 0, double size = 1)
			{
				const bool fist = worker && s > 0;
				const auto bit = [&](V3 at, V3 half, Turn t, int grain = 2, int fine = 1) { Lump b; b.m = m; b.at = at; b.half = half * size; b.turn = t; b.square = square; b.rough = rough; b.moss = moss; b.grain = grain; b.fine = fine; b.shade = r.range(0.92, 1); lump(b); };
				const auto down = [&](double c) { return V3{ 0, -s * std::sin(c), -std::cos(c) }; };
				bit({ 0.7, y + s * (fist ? 2.0 : 0.3), 18.9 }, { 4.6, fist ? 2.2 : 3.1, 3.0 }, turned(jit(0.04)), 0);
				for (int k = 0; k < 3; ++k)
				{
					const double c1 = (fist ? 0.95 : 0.12 + 0.05 * k), c2 = (fist ? 2.45 : 0.50 + 0.10 * k), len = k == 1 ? 1.08 : 0.98;
					const V3 k1{ -2.35 + 3.0 * k, y + s * (fist ? 2.2 : 0.7), 16.9 }, k2 = k1 + down(c1) * (3.3 * len);
					bit(k1 + down(c1) * (1.6 * len), { 1.38, 1.5, 1.95 * len }, turned(jit(0.05), jit(0.05), -s * c1));
					bit(k2 + down(c2) * (1.4 * len), { 1.28, 1.35, 1.75 * len }, turned(jit(0.05), jit(0.05), -s * c2));
				}
				bit({ 4.2, y - s * 2.3, 18.9 }, { 1.6, 1.5, 2.0 }, turned(0, -0.75, s * 0.35)); bit(fist ? V3{ 3.4, y - s * 3.0, 16.6 } : V3{ 5.7, y - s * 3.1, 16.7 }, { 1.4, 1.3, 1.75 }, turned(0, fist ? 0.5 : -0.35, s * 0.25));
			}
			/** A mouth: a dark slit, bent up at its ends for a smile, and a lip below if `lip` is the stuff of one. */
			void mouth(double z, double w, double h, double about, double smile, Material lip, double square = 8, bool teeth = false)
			{
				const Color dark{ 0.014, 0.010, 0.008 };
				const int n = 5;
				double most = -1e9;
				for (int k = -2; k <= 2; ++k) most = std::max(most, frontAt(k * w / 2.5, z, 2.2, about));
				for (int k = 0; k < n; ++k)
				{
					const double t = 2 * (k + 0.5) / n - 1, y = t * w, up = smile * t * t, x = frontAt(y, z + up, 2.0, most);
					Lump b; b.at = { x - 0.25, y, z + up }; b.half = { 0.5, 1.12 * w / n, h * (1 - 0.35 * t * t) }; b.turn = turned(0, 0, 2 * smile * t / w); b.square = 6; b.rough = 0; lump(b, &dark);
					if (teeth && k % 2) { Lump q; q.m = lip; q.at = { x + 0.1, y, z + up + 0.45 * h }; q.half = { 0.6, 0.62, 0.55 * h }; q.square = 7; q.grain = 2; lump(q); }
				}
				if (lip < NumMaterials) for (int k = 0; k < 3; ++k) { const double t = k - 1.0; Lump b; b.m = lip; b.at = { frontAt(0.62 * w * t, z - h - 1.2, 2.0, most) + 0.5, 0.66 * w * t, z - h - 1.05 + smile * 0.5 * t * t }; b.half = { 1.2, 0.33 * w, 1.05 }; b.turn = turned(-0.06 * t, 0, 1.2 * smile * t / w); b.square = square; b.grain = 1; lump(b); }
			}
			/** A crack that wanders over the front of this part. */
			void crack(V2 from, V2 to, double about, double wide = 0.26, bool forks = true)
			{
				const Color dark{ 0.030, 0.024, 0.019 };
				std::vector<V3> at; std::vector<double> w;
				const int n = 7;
				for (int k = 0; k <= n; ++k)
				{
					const double t = k / (double)n;
					V2 q = from * (1 - t) + to * t;
					if (k && k < n) { q.x += jit(0.10) * (to - from).length(); q.y += jit(0.06) * (to - from).length(); }
					at.push_back({ frontAt(q.x, q.y, 1.7, about) - 0.5 * wide, q.x, q.y }); w.push_back(wide * (0.35 + std::sin(Pi * (0.12 + 0.76 * t))));
				}
				stem(at, w, OldBrick, &dark);
				if (forks) crack(V2{ at[3].y, at[3].z }, V2{ at[3].y + jit(1) * 5, at[3].z + (to.y > from.y ? 3.5 : -3.5) }, about, 0.7 * wide, false);
			}
			/** Ivy along some places, with its leaves turned outward. */
			void ivy(const std::vector<V3>& at, double size, double dense = 1)
			{
				const Color bark{ 0.10, 0.065, 0.035, Made::Bark };
				std::vector<double> w; for (size_t k = 0; k < at.size(); ++k) w.push_back(0.42 - 0.26 * k / at.size());
				stem(at, w, RottenWood, &bark);
				if (coarse) dense *= 0.6;
				for (size_t k = 0; k + 1 < at.size(); ++k)
				{
					const V3 d = at[k + 1] - at[k];
					const int n = std::max(1, (int)std::lround(d.length() * 0.62 * dense));
					for (int i = 0; i < n; ++i)
					{
						const V3 q = at[k] + d * ((i + r.unit()) / n);
						const V3 out = V3{ q.x / 100.0, (q.y - (std::fabs(q.y) > 14.5 ? (q.y > 0 ? 17 : -17) : 0)) / 130.0, 0 }.unit(), side = V3{ 0, 0, 1 }.cross(out);
						const double a = jit(1.3);
						leaf(q + out * 0.25, (side * std::sin(a) + V3{ 0, 0, -std::cos(a) } + out * 0.35).unit(), (out + V3{ 0, 0, 0.3 }).unit(), size * r.range(0.75, 1.25), { 0.05 + 0.04 * r.unit(), 0.13 + 0.09 * r.unit(), 0.028 });
					}
				}
			}
			void tuft(V3 at, int blades, double high, Color c)
			{
				if (coarse) blades = std::max(3, blades / 2);
				for (int k = 0; k < blades; ++k) { const double a = 2 * Pi * k / blades + jit(0.4), o = r.range(0.2, 0.7); leaf(at + V3{ jit(0.8), jit(0.8), 0 }, V3{ o * std::cos(a), o * std::sin(a), 1 }.unit(), V3{ std::cos(a + 1.3), std::sin(a + 1.3), 0.2 }.unit(), high * r.range(0.65, 1.2), { c.r * r.range(0.8, 1.3), c.g * r.range(0.8, 1.2), c.b }); }
			}
			void flower(V3 at, double high, Color petal)
			{
				petal.made = Made::Petal;
				const Color green{ 0.09, 0.20, 0.04, Made::Leaf }, heart{ 0.75, 0.50, 0.08, Made::Petal };
				const V3 top = at + V3{ jit(0.8), jit(0.8), high };
				stem({ at, (at + top) * 0.5 + V3{ jit(0.3), jit(0.3), 0 }, top }, { 0.2, 0.17, 0.14 }, Pine, &green);
				leaf(at + V3{ 0, 0, 0.3 * high }, V3{ 0.7, jit(0.8), 0.6 }.unit(), V3{ -0.5, 0, 1 }.unit(), 0.5 * high, green);
				for (int k = 0; k < 6; ++k) { const double a = 2 * Pi * k / 6; leaf(top, V3{ std::cos(a), std::sin(a), 0.35 }.unit(), V3{ -0.3 * std::cos(a), -0.3 * std::sin(a), 1 }.unit(), 1.7, petal); }
				Lump h; h.at = top + V3{ 0, 0, 0.25 }; h.half = { 0.45, 0.45, 0.35 }; h.square = 2.2; h.rough = 0; lump(h, &heart);
			}
			/** A strap of iron with nails, on the front or a side of this part. */
			void strap(V3 at, V3 half, Turn t = Turn())
			{
				const Color iron{ 0.050, 0.046, 0.043, Made::Iron }, head{ 0.085, 0.078, 0.072, Made::Iron };
				Lump b; b.at = at; b.half = half; b.turn = t; b.square = 12; b.rough = 0.01; lump(b, &iron);
				const V3 way = half.y > half.z ? t.y * half.y : t.z * half.z, out = half.x < std::min(half.y, half.z) ? t.x * half.x : t.y * half.y;
				for (const double e : { -0.72, 0.0, 0.72 }) for (const double q : { -1.0, 1.0 }) { Lump n; n.at = at + way * e + out * q; n.half = { 0.42, 0.42, 0.42 }; n.square = 2.2; n.rough = 0; lump(n, &head); }
			}

			// ---- laid in courses ------------------------------------------------------------------------------------

			/** Bricks round a rectangle, course on course, each shifted by half a brick against the one below.  `open` leaves places free. */
			void courses(Material m, double cx, double z0, double hx, double hy, int n, double high, double deep, double lean, double moss, const std::function<bool(double, double, double)>& open = nullptr, double size = 9.5)
			{
				Lump core; core.m = GreyPlaster; core.at = { cx, 0, z0 + 0.5 * n * high }; core.half = { hx - 0.35 * deep, hy - 0.35 * deep, 0.5 * n * high - 0.4 }; core.square = 14; core.rough = 0.015; core.shade = 0.62; core.taper = 2 * lean / hy * 0.8;
				lump(core);
				for (int c = 0; c < n; ++c)
				{
					const double z = z0 + (c + 0.5) * high, ax = hx - lean * (c + 0.5) / n, ay = hy - lean * (c + 0.5) / n;
					for (int f = 0; f < 4; ++f)
					{
						// The front and back run through on even courses, the sides on odd ones.
						const bool longWay = f < 2;
						const double run = longWay ? ay : ax, out = longWay ? ax : ay;
						const bool through = (c % 2 == 0) == longWay;
						const double reach = through ? run : run - deep;
						const int many = std::max(1, (int)std::lround(2 * reach / size + (through ? 0 : 0.35)));
						for (int k = 0; k < many; ++k)
						{
							const double a = -reach + 2 * reach * (k + 0.5) / many;
							const double sign = f % 2 ? 1 : -1;
							const V3 at = longWay ? V3{ cx - sign * (out - 0.5 * deep), a, z } : V3{ cx + a, sign * (out - 0.5 * deep), z };
							if (open && f == 0 && open(a, z, reach / many)) continue;
							Lump b; b.m = m; b.at = at + V3{ jit(0.18), jit(0.18), jit(0.12) };
							const double l = reach / many - 0.28;
							b.half = { longWay ? 0.5 * deep + r.range(0, 0.35) : l, longWay ? l : 0.5 * deep + r.range(0, 0.35), 0.5 * high - 0.26 };
							b.grain = longWay ? 1 : 0;
							b.turn = turned(jit(0.035), jit(0.02), jit(0.025));
							b.square = r.range(8, 13); b.rough = r.range(0.015, 0.05); b.moss = moss * std::max(0.0, 1 - z / 40) * r.range(0.6, 1.3);
							b.shade = r.range(0.92, 1.0);
							lump(b);
						}
					}
				}
			}
			/** Bricks laid flat on top. */
			void lid(Material m, double cx, double z, double hx, double hy, double high, int across)
			{
				for (int k = 0; k < across; ++k)
					for (int e = -1; e <= 1; e += 2)
					{
						Lump b; b.m = m; const double l = hy / across;
						b.at = { cx + e * 0.5 * hx, -hy + (2 * k + 1) * l, z + jit(0.2) }; b.half = { 0.5 * hx - 0.25, l - 0.25, 0.5 * high };
						b.grain = 0; b.turn = turned(jit(0.04), jit(0.02), jit(0.02)); b.rough = 0.03;
						lump(b);
					}
			}

			void brickGolem(Stock stock)
			{
				const Material m = skinOf(stock);
				const double wide = r.range(0.95, 1.05);
				const double moss = stock == Stock::OldBrick ? 0.75 : stock == Stock::RedBrick ? 0.35 : 0.1;
				for (const double s : { -1.0, 1.0 })
				{
					const auto brick = [&](V3 at, V3 half, int grain) { Lump b; b.m = m; b.at = at; b.half = half; b.grain = grain; b.moss = moss * 0.7; b.turn = turned(jit(0.08)); lump(b); };
					on(Limb::FootL, s);
					Lump foot; foot.m = m; foot.at = { 1.5, s * 6.7, 2.3 }; foot.half = { 7.6, 5.0, 2.2 }; foot.grain = 0; foot.moss = moss; foot.turn = turned(s * 0.04); foot.rough = 0.035; lump(foot);
					on(Limb::ShinL, s);
					ball(GreyPlaster, { 0, s * 6.8, 5.4 }, { 3.6, 3.7, 2.6 });
					brick({ 0, s * 6.8, 7.3 }, { 4.2, 4.8, 1.75 }, 1); brick({ 0.2, s * 6.8, 11.0 }, { 4.7, 4.3, 1.75 }, 0);
					on(Limb::ThighL, s);
					ball(GreyPlaster, { 0, s * 6.8, Knee }, { 4.0, 4.1, 3.0 });
					brick({ 0, s * 6.8, 15.8 }, { 4.4, 4.9, 1.75 }, 1); brick({ 0, s * 6.7, 19.5 }, { 5.0, 4.6, 1.75 }, 0); ball(GreyPlaster, { 0, s * 6.6, 22 }, { 4.6, 4.8, 3.6 });
				}
				limb = Limb::Pelvis;
				courses(m, 0, 19.4, 9.4, 13.0 * wide, 2, 4.4, 5.0, 0.1, moss);
				ball(GreyPlaster, { 0, 0, 28.5 }, { 8.0, 11.2 * wide, 6.5 }, 0.015, 0.6, 3);                    // seen at the back when it bends
				limb = Limb::Chest;
				courses(m, 0, 28.8, 9.7, 13.5 * wide, 3, 5.1, 5.0, 0.6, 0.6 * moss);
				lid(m, 0, 45.0, 8.7, 12.3 * wide, 2.4, 3);
				ball(GreyPlaster, { 0.5, 0, 47.4 }, { 7.4, 9.0, 3.6 }, 0.01, 0.8, 3);                            // the neck
				// A keystone on the breast tells the kinds of brick apart.
				if (stock == Stock::WhiteBrick) for (int k = -1; k <= 1; ++k) { Lump b; b.m = m; b.at = { 9.3, k * 4.3, 36.4 + (k ? 0 : 1.2) }; b.half = { 1.4, 1.85, 4.4 }; b.grain = 2; b.turn = turned(0, 0, -k * 0.16); lump(b); }
				if (stock == Stock::RedBrick) { Lump b; b.m = m; b.at = { 9.4, 0, 36.6 }; b.half = { 1.3, 4.2, 4.2 }; b.grain = 1; b.turn = turned(0, 0, Pi / 4); lump(b); }
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 17.8;
					const auto brick = [&](V3 at, V3 half, int grain) { Lump b; b.m = m; b.at = at; b.half = half; b.grain = grain; b.turn = turned(jit(0.10)); lump(b); };
					on(Limb::ArmL, s);
					Lump top; top.m = m; top.at = { 0, y - s * 0.2, 43.2 }; top.half = { 5.2, 4.3, 2.6 }; top.grain = 0; top.turn = turned(jit(0.05), 0, -s * 0.10); lump(top);
					brick({ 0, y, 38.6 }, { 3.5, 4.0, 1.85 }, 1); brick({ 0, y, 34.7 }, { 4.1, 3.4, 1.85 }, 0);
					ball(GreyPlaster, { 0, y, Elbow }, { 3.2, 3.2, 2.7 });
					on(Limb::ForeL, s);
					brick({ 0.1, y, 28.9 }, { 3.6, 4.0, 1.85 }, 1); brick({ 0.2, y, 25.0 }, { 4.3, 3.5, 1.85 }, 0);
					ball(GreyPlaster, { 0.1, y, Wrist }, { 2.9, 2.8, 2.0 });
					on(Limb::HandL, s);
					hand(m, y, s, 8, 0.03, 0.3 * moss);
				}
				if (stock == Stock::OldBrick)
				{
					// A small round-headed window in its breast, leaded, behind a sill.
					limb = Limb::Chest;
					const Color night{ 0.020, 0.024, 0.030, Made::Glass }, lead{ 0.10, 0.10, 0.105, Made::Iron };
					const auto bit = [&](V3 at, V3 half, const Color& c, double roll = 0, double square = 9) { Lump b; b.at = at; b.half = half; b.square = square; b.rough = 0; b.turn = turned(0, 0, roll); lump(b, &c); };
					bit({ 9.6, 0, 36.2 }, { 0.5, 2.7, 3.8 }, night); bit({ 9.6, 0, 39.6 }, { 0.5, 2.7, 2.7 }, night, 0, 2.3);
					for (const double k : { -0.9, 0.9 }) bit({ 10.2, k, 37.4 }, { 0.16, 0.16, 4.6 }, lead);
					for (int k = 0; k < 3; ++k) bit({ 10.2, 0, 34.4 + 2.4 * k }, { 0.16, 2.6, 0.16 }, lead);
					for (int k = 0; k < 7; ++k) { const double a = Pi * (k + 0.5) / 7; Lump b; b.m = m; b.at = { 10.0, 3.9 * std::cos(a), 39.4 + 3.9 * std::sin(a) }; b.half = { 1.15, 0.80, 1.35 }; b.grain = 2; b.turn = turned(0, 0, a - 0.5 * Pi); lump(b); }
					Lump sill; sill.m = Ashlar; sill.at = { 10.6, 0, 31.8 }; sill.half = { 1.7, 4.8, 0.8 }; sill.grain = 1; lump(sill);
					for (const double e : { -1.0, 1.0 }) for (int k = 0; k < 3; ++k) { Lump b; b.m = m; b.at = { 9.9, e * 3.9, 33.6 + 2.1 * k }; b.half = { 1.1, 0.95 + 0.3 * (k % 2), 0.95 }; b.grain = 1; lump(b); }
				}
				if (stock != Stock::WhiteBrick)                                                                // irons that hold the walls together
				{
					limb = Limb::Chest;
					for (const double e : { -1.0, 1.0 }) for (const double q : { -1.0, 1.0 }) { const Color iron{ 0.050, 0.046, 0.043, Made::Iron }; Lump b; b.at = { -10.6, e * 6.6, 38 }; b.half = { 0.5, 0.55, 3.8 }; b.square = 10; b.rough = 0; b.turn = turned(0, 0, q * 0.75); lump(b, &iron); }
				}
				limb = Limb::Head;
				const double hy = 15.0 * wide, z0 = 47.5, high = 5.0;
				courses(m, 1, z0, 12.2, hy, 5, high, 4.6, 0.5, 0, [&](double a, double z, double) { return z > z0 + 2 * high && z < z0 + 3 * high && std::fabs(std::fabs(a) - 7.2) < 3.6; });
				// The brow: bricks on end, a little frown or a raised one; and the nose.
				for (int k = 0; k < 6; ++k) { const double y = (k - 2.5) * 0.325 * hy; limb = y < 0 ? Limb::BrowL : Limb::BrowR; Lump b; b.m = m; b.at = { 13.0, y, z0 + 3.62 * high + 0.35 * std::fabs(k - 2.5) }; b.half = { 2.2, 0.152 * hy, 2.35 }; b.grain = 2; b.turn = turned(0, 0.06, jit(0.05)); lump(b); }
				limb = Limb::Head;
				{ Lump b; b.m = m; b.at = { 14.6, 0, z0 + 2.0 * high }; b.half = { 2.9, 2.1, 4.8 }; b.grain = 2; b.turn = turned(jit(0.04), -0.10); b.rough = 0.05; lump(b); }
				lid(m, 1, z0 + 5 * high + 1.2, 12.8, hy + 0.6, 2.5, 3);
				const double top = z0 + 5 * high + 2.4;
				if (stock != Stock::WhiteBrick)
				{
					// A chimney, with its pot.
					const double cx = -3, cy = r.chance(0.5) ? 5.5 : -5.5;
					courses(m, cx, top - 0.4, 4.3, 4.3, 2, 2.6, 2.4, 0, 0, nullptr, 5.0);
					shiftLast(cy);
					Lump pot; pot.m = ClayTile; pot.at = { cx, cy, top + 6.4 }; pot.half = { 2.3, 2.3, 1.9 }; pot.square = 3.2; pot.grain = 2; pot.fine = 2; lump(pot);
					const Color soot{ 0.02, 0.018, 0.016 };
					Lump hole; hole.at = { cx, cy, top + 8.1 }; hole.half = { 1.5, 1.5, 0.35 }; hole.square = 2.6; lump(hole, &soot);
				}
				else
				{
					for (int k = 0; k < 2; ++k) { Lump b; b.m = m; b.at = { 0.5, 0, top + 0.9 + 2.3 * k }; b.half = { 9.5 - 3.4 * k, 10.5 - 4.2 * k, 1.1 }; b.grain = 1; b.turn = turned(jit(0.03)); lump(b); }
				}
				// A row of brick ends under the eaves, and a mouth.
				for (int f = 0; f < 4; ++f) for (int k = 0; k < (f < 2 ? 7 : 6); ++k)
				{
					const double e = f % 2 ? 1 : -1, t = (k + 0.5) / (f < 2 ? 7 : 6) * 2 - 1;
					if (f == 0) continue;
					Lump b; b.m = m; b.at = f < 2 ? V3{ 1 - e * 12.6, t * (hy - 0.6), z0 + 4.72 * high } : V3{ 1 + t * 11.4, e * (hy - 0.2), z0 + 4.72 * high }; b.half = { 1.15, 1.15, 1.05 }; b.grain = 2; b.shade = r.range(0.85, 1); lump(b);
				}
				mouth(z0 + 0.72 * high, 4.6, 0.62, 13.0, stock == Stock::RedBrick ? 1.1 : stock == Stock::WhiteBrick ? 0.7 : 0.35, m);
				if (stock == Stock::OldBrick)
				{
					const double e = r.chance(0.5) ? 1 : -1;
					ivy({ { -4, e * 15.4, 48 }, { 2, e * 15.9, 54 }, { 6, e * 15.9, 60 }, { 5, e * 15.8, 66 }, { 2, e * 15.6, 71.5 }, { 3, e * 11, 74.6 }, { 7, e * 5, 74.9 } }, 3.0, 1.2); ivy({ { 5, e * 15.8, 65 }, { 13.2, e * 13.6, 69.5 }, { 14.1, e * 11, 66.4 } }, 2.6, 1.1);
					limb = Limb::Chest;
					ivy({ { -6, e * 13.2, 30 }, { 2, e * 13.8, 35 }, { 8, e * 12.4, 40 }, { 10.4, e * 9, 43.4 }, { 10.9, e * 6.4, 41 } }, 2.6, 1.2);
					limb = Limb::Head;
				}
				if (stock == Stock::RedBrick) { crack({ 11, z0 + 3 }, { 8.6, z0 + 13 }, 13.2); tuft({ 8, r.chance(0.5) ? 9.0 : -9.0, z0 + 5 * high + 2.2 }, 7, 4.0, { 0.16, 0.22, 0.05 }); }
				if (stock == Stock::WhiteBrick)                                                                 // a box of flowers under the brim
				{
					Lump b; b.m = Pine; b.at = { 6.8, 0, z0 + 5 * high + 3.6 }; b.half = { 1.7, 7.6, 1.3 }; b.grain = 1; b.shade = 0.8; lump(b);
					for (int k = 0; k < 9; ++k) { const double y = -6.4 + 1.6 * k; if (k % 2 == 0 || !coarse) flower({ 6.8 + jit(0.6), y, z0 + 5 * high + 4.6 }, r.range(2.4, 4.2), k % 3 == 0 ? Color{ 0.62, 0.10, 0.09 } : k % 3 == 1 ? Color{ 0.80, 0.56, 0.12 } : Color{ 0.36, 0.22, 0.60 }); tuft({ 6.8, y + 0.7, z0 + 5 * high + 4.6 }, 4, 2.4, { 0.09, 0.20, 0.04 }); }
				}
				limb = Limb::Head;
				eyes(11.0, 7.2, z0 + 2.5 * high, 2.1, 1.7, stock == Stock::RedBrick ? Color{ 1.0, 0.48, 0.12 } : stock == Stock::OldBrick ? Color{ 1.0, 0.70, 0.25 } : Color{ 0.55, 0.85, 1.0 });
			}
			/** The last courses laid were round the middle: moves them sideways. */
			void shiftLast(double dy)
			{
				const int p = (int)limb;
				Mesh& m = body.skin[p];
				size_t from = m.vertices.size();
				for (size_t k = ranges[p].size(); k-- > 0;)
				{
					if (ranges[p][k].to != from) break;
					Solid& s = solids[p][ranges[p][k].solid];
					if (s.at.z + body.joint[p].z < 74.0) break;
					s.at.y += dy;
					from = ranges[p][k].from;
				}
				for (size_t i = from; i < m.vertices.size(); ++i) m.vertices[i].y += (float)dy;
			}

			// ---- cut stone ------------------------------------------------------------------------------------------

			void block(V3 at, V3 half, double yaw = 0, double taper = 0, double square = 11, double moss = 0, double rough = 0.022, int grain = 1, Material m = Ashlar, double pitch = 0, double roll = 0)
			{
				Lump b; b.m = m; b.at = at; b.half = half; b.turn = turned(yaw, pitch, roll); b.taper = taper; b.square = square; b.moss = moss; b.rough = rough; b.grain = grain; b.fine = 1;
				lump(b);
			}
			void sandstoneGolem()
			{
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s);
					block({ 1.2, s * 7, 2.4 }, { 8.2, 5.6, 2.35 }, 0, 0.05, 12, 0.3, 0.02, 0);
					on(Limb::ShinL, s);
					ball(Ashlar, { 0, s * 7, 5.2 }, { 4.2, 4.2, 2.4 }, 0.01, 0.8, 2.6);
					block({ 0, s * 7, 7.0 }, { 5.0, 4.8, 1.0 }, 0, 0.10, 6, 0.1, 0.012, 0); block({ 0, s * 7, 10.2 }, { 4.2, 4.0, 2.7 }, 0, -0.08, 5, 0, 0.012, 2);
					on(Limb::ThighL, s);
					ball(Ashlar, { 0, s * 7, Knee }, { 4.3, 4.3, 2.9 }, 0.01, 0.85); block({ 4.0, s * 7, Knee }, { 1.0, 2.3, 2.3 }, 0, 0, 2.4, 0, 0.01, 1);      // a round boss on the knee
					block({ 0, s * 7, 18.0 }, { 5.0, 4.7, 3.6 }, 0, -0.06, 6, 0, 0.012, 2);
				}
				limb = Limb::Pelvis;
				block({ 0, 0, 21.8 }, { 10.4, 13.6, 2.4 }, 0, 0.0, 12); block({ 0, 0, 25.6 }, { 8.4, 11.4, 1.5 }, 0, 0.0, 7);
				ball(Ashlar, { 0, 0, 28.6 }, { 7.8, 10.6, 5.0 }, 0.01, 0.7, 3);
				limb = Limb::Chest;
				block({ 0, 0, 35.0 }, { 9.0, 12.2, 6.2 }, 0, -0.12, 10);
				block({ 0, 0, 43.0 }, { 10.8, 14.4, 2.6 }, 0, 0.03, 12);
				// A round boss on the breast, as over a door, and pilasters at its sides.
				block({ 9.8, 0, 35 }, { 1.5, 4.4, 4.4 }, 0, 0, 2.4, 0, 0.01, 1);
				block({ 11.4, 0, 35 }, { 1.0, 1.5, 1.5 }, 0, 0, 2.2, 0, 0.01, 1);
				for (int k = 0; k < 8; ++k) { const double a = 2 * Pi * k / 8; Lump b; b.m = Ashlar; b.at = { 11.1, 2.75 * std::sin(a), 35 + 2.75 * std::cos(a) }; b.half = { 0.55, 0.85, 1.45 }; b.square = 2.4; b.rough = 0; b.fine = 1; b.grain = 2; b.turn = turned(0, 0, -a); lump(b); }      // its petals
				for (const double s : { -1.0, 1.0 }) for (int k = -1; k <= 1; ++k) block({ 10.5, s * 9.8 + 0.85 * k, 35.0 }, { 0.32, 0.26, 4.7 }, 0, 0, 3, 0, 0, 2);        // flutes
				for (int k = 0; k < 9; ++k) block({ 11.0, -12.4 + 3.1 * k, 41.0 }, { 0.8, 0.95, 0.9 }, 0, 0, 10, 0, 0.01, 1);                                            // a row of teeth under the cornice
				crack({ 13.4, 45 }, { 7.6, 39 }, 10.4);
				for (const double s : { -1.0, 1.0 }) block({ 9.3, s * 9.8, 35.0 }, { 1.1, 1.5, 5.6 }, 0, 0, 10, 0, 0.01, 2);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 19.3;
					on(Limb::ArmL, s);
					block({ 0, y, 43.0 }, { 5.8, 4.9, 3.2 }, 0, 0.12, 7, 0, 0.02, 0);
					block({ 0, y, 36.6 }, { 3.6, 3.6, 3.8 }, 0, 0, 3.4, 0, 0.012, 2);
					ball(Ashlar, { 0, y, Elbow }, { 3.7, 3.7, 3.1 }, 0.01, 0.85); block({ 0, y + s * 3.4, Elbow }, { 1.8, 0.8, 1.8 }, 0, 0, 2.4, 0, 0.01, 0);
					on(Limb::ForeL, s);
					block({ 0.1, y, 28.4 }, { 4.2, 4.0, 0.95 }, 0, 0, 3.6, 0, 0.01, 0); block({ 0.1, y, 25.0 }, { 3.8, 3.7, 2.8 }, 0, -0.06, 3.6, 0, 0.012, 2);
					ball(Ashlar, { 0.1, y, Wrist }, { 3.1, 3.0, 2.1 }, 0.01, 0.8);
					on(Limb::HandL, s);
					hand(Ashlar, y, s, 6, 0.015, 0, 1.04);
				}
				limb = Limb::Head;
				block({ 0.4, 0, 47.2 }, { 8.2, 10.0, 1.7 }, 0, 0, 10);
				block({ 0.6, 0, 58.2 }, { 11.4, 14.2, 9.6 }, 0, 0.02, 9);
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); block({ 11.8, s * 7.3, 63.4 }, { 2.7, 5.4, 1.5 }, 0, 0, 7, 0, 0.015); block({ 13.6, s * 7.3, 64.3 }, { 1.2, 5.6, 0.7 }, 0, 0, 7, 0, 0.01); }
				limb = Limb::Head;
				block({ 13.2, 0, 57.4 }, { 2.5, 2.0, 5.4 }, 0, 0.35, 7, 0, 0.02, 2);                       // nose
				for (const double s : { -1.0, 1.0 }) { block({ 13.4, s * 2.0, 52.2 }, { 1.3, 2.4, 1.2 }, 0, 0, 4, 0, 0.01, 1, Ashlar, 0, -s * 0.18); block({ 12.9, s * 5.4, 51.5 }, { 1.2, 2.0, 0.9 }, 0, 0, 4, 0, 0.01, 1, Ashlar, 0, s * 0.35); }      // a carved moustache
				mouth(50.2, 3.4, 0.5, 11.9, 0.1, NumMaterials);
				for (int k = -2; k <= 2; ++k) block({ 12.0 + 0.4 * (2 - std::abs(k)), 2.5 * k, 47.4 - 0.9 * (2 - std::abs(k)) }, { 1.5, 1.15, 2.6 + 0.5 * (2 - std::abs(k)) }, 0, 0, 4.5, 0, 0.01, 2);      // and a beard in locks
				for (int k = 0; k < 9; ++k) for (const double e : { -1.0, 1.0 }) if (e > 0 || k % 2 == 0) block({ e > 0 ? 12.9 : -11.6, -13.2 + 3.3 * k, 67.0 }, { 0.8, 1.0, 0.85 }, 0, 0, 10, 0, 0.01, 1);
				block({ 13.6, 0, 65.6 }, { 1.5, 2.0, 2.7 }, 0, -0.25, 10, 0, 0.01, 2);                      // the keystone
				for (const double s : { -1.0, 1.0 }) block({ 0.6, s * 14.6, 57 }, { 3.8, 1.4, 4.4 }, 0, 0, 6, 0, 0.02, 2);      // ears
				block({ 0.6, 0, 69.6 }, { 13.2, 16.0, 1.8 }, 0, 0, 12);                                     // cornice
				for (int k = 0; k < 8; ++k)                                                                // battlements all round
				{
					const double a = 2 * Pi * k / 8, x = 9.4 * std::max(-1.0, std::min(1.0, 1.42 * std::cos(a))), y = 12.4 * std::max(-1.0, std::min(1.0, 1.42 * std::sin(a)));
					if (r.chance(0.10)) continue;                                                           // one or the other has fallen
					block({ 0.6 + x, y, 73.9 }, { 2.7, 2.9, 3.0 }, jit(0.03), 0.04, 10, 0, 0.03);
				}
				crack({ -9, 69 }, { -11.6, 58 }, 12.0); tuft({ -5, 8, 71.2 }, 6, 3.6, { 0.17, 0.21, 0.06 });
				eyes(12.0, 6.6, 58.8, 2.7, 1.5, { 1.0, 0.86, 0.42 });
			}

			void fieldStoneGolem()
			{
				const Material m = FieldStone;
				const auto stone = [&](V3 at, V3 half, double moss = 0) { Lump b; b.m = m; b.at = at; b.half = half; b.turn = turned(r.range(0, 0.5), jit(0.15), jit(0.15)); b.square = r.range(2.5, 3.3); b.rough = 0.10; b.moss = moss; b.fine = 2; b.grain = half.y > half.x ? 1 : 0; b.shade = r.range(0.9, 1); lump(b); };
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); stone({ 1.6, s * 7.6, 3.4 }, { 8.4, 6.3, 3.7 }, 0.7);
					on(Limb::ShinL, s); stone({ 0, s * 7.2, 8.8 }, { 5.0, 5.0, 4.4 }, 0.3);
					on(Limb::ThighL, s); stone({ 0.6, s * 7.0, 13.6 }, { 4.4, 4.5, 3.6 }); stone({ 0, s * 6.9, 18.6 }, { 6.0, 5.6, 4.8 }, 0.35);
				}
				limb = Limb::Pelvis;
				stone({ 0, 0, 25.0 }, { 10.2, 12.8, 6.2 });
				for (int k = 0; k < 7; ++k) { const double a = 2 * Pi * k / 7 + jit(0.2), h = 0.95; stone({ 8.6 * h * std::cos(a), 10.8 * h * std::sin(a), 24.4 + jit(1.4) }, { r.range(3.8, 5.0), r.range(4.2, 5.8), r.range(3.2, 4.4) }, 0.6 * r.unit()); }
				limb = Limb::Chest;
				stone({ 0, 0, 35.5 }, { 10.4, 13.2, 9.0 });
				for (int k = 0; k < 9; ++k) { const double a = 2 * Pi * k / 5.2 + jit(0.2), z = 31.5 + 1.15 * k + jit(0.7), h = std::sqrt(std::max(0.2, 1 - std::pow((z - 33) / 17, 2.0))); stone({ 9.4 * h * std::cos(a), 11.8 * h * std::sin(a), z }, { r.range(3.8, 5.2), r.range(4.2, 6.0), r.range(3.2, 4.6) }, 0.5 * r.unit()); }
				stone({ -1, 0, 43 }, { 8.8, 11.5, 3.8 }, 0.5);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 18.6;
					on(Limb::ArmL, s); stone({ -0.5, y, 42.2 }, { 6.6, 5.8, 5.4 }, 0.75); stone({ 0, y + s * 0.4, 35.4 }, { 4.4, 4.3, 4.2 }); stone({ 0, y + s * 0.4, Elbow }, { 3.6, 3.6, 3.2 });
					on(Limb::ForeL, s); stone({ 0.2, y + s * 0.4, 26.4 }, { 5.0, 4.7, 4.8 }, 0.1);
					on(Limb::HandL, s); stone({ 0.6, y + s * 1.0, 19.4 }, { 5.6, 4.2, 3.6 }, 0.2); hand(m, y + s * 0.4, s, 2.9, 0.09, 0.15, 1.22);
				}
				limb = Limb::Head;
				{ Lump b; b.m = m; b.at = { 0.2, 0, 58.5 }; b.half = { 13.0, 15.8, 12.6 }; b.square = 2.7; b.rough = 0.035; b.moss = 0.55; b.fine = 3; lump(b); }      // of one shape, so that the face fits it
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); stone({ 10.6, s * 6.7, 65.5 }, { 3.8, 6.0, 2.4 }, 0.4); }
				limb = Limb::Head;
				stone({ 14.0, 0, 57.4 }, { 3.6, 3.0, 4.2 });
				stone({ 10.6, -8, 51.2 }, { 3.4, 4.6, 3.0 }); stone({ 10.6, 8, 51.0 }, { 3.4, 4.6, 3.0 }); stone({ 12.2, 0, 49.8 }, { 3.0, 4.4, 2.6 });
				stone({ -3, r.range(-4, 4), 70.8 }, { 7.6, 8.4, 3.4 }, 0.9);
				for (int k = 0; k < 22; ++k)                                                               // grass has taken root on its head
				{
					const double a = r.range(0, 2 * Pi), d = r.range(0, 5.2);
					const V3 from{ -3 + d * std::cos(a), d * std::sin(a) * 1.1, 73.2 - 0.06 * d * d };
					leaf(from, V3{ 0.35 * std::cos(a), 0.35 * std::sin(a), 1 }.unit(), V3{ std::cos(a + 1.2), std::sin(a + 1.2), 0.2 }.unit(), r.range(4.0, 8.0), { 0.10 + 0.06 * r.unit(), 0.15, 0.032 });
				}
				// Pebbles where the big ones leave room, lichen, and a beard of moss.
				limb = Limb::Chest;
				for (int k = 0; k < 16; ++k) { const double a = 2 * Pi * k / 16 + jit(0.15), z = r.range(29, 43), h = std::sqrt(std::max(0.2, 1 - std::pow((z - 34) / 16, 2.0))); stone({ 11.6 * h * std::cos(a), 14.4 * h * std::sin(a), z }, { r.range(1.2, 2.2), r.range(1.3, 2.4), r.range(1.1, 1.9) }, 0.3 * r.unit()); }
				limb = Limb::Head;
				const Color lichen[] = { { 0.55, 0.40, 0.07, Made::Lichen }, { 0.42, 0.46, 0.33, Made::Lichen } };
				for (int k = 0; k < 14; ++k) { const double y = r.range(-13, 13), z = r.range(53, 67); if (std::fabs(std::fabs(y) - 6.4) < 4.6 && std::fabs(z - 59) < 4.6) continue; Lump b; const double w = r.range(0.7, 1.6); b.at = { frontAt(y, z, 1.8, 10) - 0.15, y, z }; b.half = { 0.28, w, w * r.range(0.7, 1.1) }; b.square = 2.3; b.rough = 0.16; b.fine = 1; lump(b, &lichen[k % 2]); }
				for (int k = 0; k < (coarse ? 16 : 34); ++k) { const double y = r.range(-7.5, 7.5); leaf({ 12.8 - 0.03 * y * y + jit(0.5), y, 49.6 - 0.05 * std::fabs(y) + jit(0.8) }, V3{ 0.25, 0.10 * jit(1), -1 }.unit(), V3{ 1, jit(0.4), 0.2 }.unit(), r.range(3.4, 6.4) * (1 - 0.05 * std::fabs(y)), { 0.065 + 0.03 * r.unit(), 0.095 + 0.03 * r.unit(), 0.022, Made::Moss }); }
				flower({ -1, 3, 73.2 }, 6.0, { 0.72, 0.70, 0.62 }); flower({ -5, -3, 73.0 }, 5.0, { 0.72, 0.70, 0.62 });
				eyes(12.9, 6.4, 59.0, 2.1, 2.0, { 0.62, 1.0, 0.45 }, 0, true);
			}

			void greyStoneGolem()
			{
				const Material m = GreyStone;
				const auto flat = [&](V3 at, V3 half, double yaw = 0, double square = 4.6) { Lump b; b.m = m; b.at = at; b.half = half; b.turn = turned(yaw + jit(0.18), jit(0.05), jit(0.06)); b.square = square; b.rough = 0.085; b.fine = 1; b.grain = half.y > half.x ? 1 : 0; b.shade = r.range(0.9, 1); b.moss = 0.1; lump(b); };
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); flat({ 1.6, s * 7.2, 2.5 }, { 8.2, 5.8, 2.6 });
					on(Limb::ShinL, s); ball(m, { 0, s * 7, 5.6 }, { 4.0, 4.0, 2.4 }, 0.05); flat({ 0, s * 7, 8.0 }, { 5.2, 4.9, 1.9 }, 0.4); flat({ 0, s * 6.9, 11.4 }, { 4.6, 4.6, 1.8 }, 1.0);
					on(Limb::ThighL, s); ball(m, { 0, s * 6.9, Knee }, { 4.0, 4.0, 2.6 }, 0.05); flat({ 0, s * 6.9, 16.0 }, { 5.2, 4.9, 2.0 }, 0.7); flat({ 0, s * 6.7, 19.8 }, { 5.6, 5.0, 2.2 }, 0.2);
				}
				static const double Wide[] = { 0.90, 0.98, 0.84, 1.0, 0.92, 1.08, 0.88 };                    // a cairn: flat stones, one on the other, wider above
				limb = Limb::Pelvis;
				for (int k = 0; k < 2; ++k) flat({ jit(0.8), jit(1.0), 21.4 + 3.9 * k }, { 10.4 * Wide[k], 13.6 * Wide[k], 2.2 }, jit(0.10));
				ball(m, { 0, 0, 28.8 }, { 7.6, 10.6, 5.0 }, 0.05, 0.7, 3);
				limb = Limb::Chest;
				for (int k = 2; k < 7; ++k) flat({ jit(0.8), jit(1.0), 21.6 + 3.9 * k }, { 10.4 * Wide[k], 13.6 * Wide[k], 2.2 }, jit(0.10));
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 18.8;
					on(Limb::ArmL, s); flat({ 0, y, 43.8 }, { 6.8, 5.8, 2.7 }, 0, 4.2); flat({ 0, y, 39.4 }, { 4.4, 4.1, 2.0 }, 0.7); flat({ 0, y, 35.6 }, { 4.8, 4.2, 2.0 }, 1.5); ball(m, { 0, y, Elbow }, { 3.4, 3.4, 2.7 }, 0.05);
					on(Limb::ForeL, s); flat({ 0.1, y, 28.8 }, { 4.4, 4.2, 2.0 }, 0.4); flat({ 0.1, y, 25.0 }, { 5.0, 4.4, 2.1 }, 1.2); ball(m, { 0.1, y, Wrist }, { 3.0, 3.0, 2.2 }, 0.05);
					on(Limb::HandL, s); hand(m, y, s, 4.2, 0.06, 0.05, 1.14);
				}
				limb = Limb::Head;
				flat({ 0, 0, 48.6 }, { 9.6, 11.6, 2.3 });
				flat({ 0.6, 0, 53.2 }, { 11.8, 14.4, 2.7 });
				flat({ -1.6, 0, 58.8 }, { 10.6, 13.6, 3.4 }, 0, 5.5);                                       // the eyes lie in this course, further back
				flat({ 1.6, 0, 64.8 }, { 14.4, 16.4, 3.0 });                                                // the brow hangs over them
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); flat({ 11.4, s * 6.9, 62.2 }, { 2.6, 5.6, 1.3 }, 0, 4.0); }
				limb = Limb::Head;
				flat({ 0, 0, 69.6 }, { 10.4, 12.6, 2.4 }, 0.2);
				flat({ 13.0, 0, 57.4 }, { 3.0, 2.5, 5.0 }, 0, 4.0);
				Lump shard; shard.m = m; shard.at = { -1.5, r.range(-3.5, 3.5), 76.2 }; shard.half = { 2.6, 3.8, 5.8 }; shard.turn = turned(jit(0.5), jit(0.12), jit(0.16)); shard.taper = 0.65; shard.square = 5; shard.rough = 0.09; shard.grain = 2; shard.fine = 1; lump(shard);
				// Chinks wedged with small stones, a mouth between two courses, and signs cut into its breast.
				for (int p = 0; p < 2; ++p)
				{
					limb = p ? Limb::Head : Limb::Chest;
					for (int k = 0; k < 14; ++k) { const double a = 2 * Pi * k / 14 + jit(0.2), z = p ? r.pick(2) * 5.4 + 51.0 : 31.4 + 3.9 * r.pick(3); if (p && std::cos(a) > 0.5) continue; const double x = p ? 11.0 : 9.6, y = p ? 13.6 : 12.6; Lump b; b.m = m; b.at = { x * std::cos(a), y * std::sin(a), z + jit(0.3) }; b.half = { r.range(1.0, 1.7), r.range(1.3, 2.2), 0.75 }; b.turn = turned(a + jit(0.3), jit(0.2), jit(0.2)); b.square = 5; b.rough = 0.08; lump(b); }
				}
				mouth(50.8, 5.4, 0.7, 11.6, 0.15, m, 5, true);
				limb = Limb::Chest;
				{
					const Color cut{ 0.10, 0.17, 0.21, Made::Glass };
					static const double Signs[][4] = { { -4.5, 33, -4.5, 40 }, { -4.5, 40, -2.2, 38 }, { -4.5, 37, -2.2, 35 }, { 0, 33, 0, 40 }, { 0, 40, 1.8, 37.8 }, { 0, 40, -1.4, 37.8 }, { 4.4, 33, 4.4, 40 }, { 4.4, 38.5, 6.4, 36.5 }, { 6.4, 36.5, 4.4, 34.5 } };
					for (const auto& q : Signs) { std::vector<V3> at; for (int k = 0; k <= 4; ++k) { const double y = q[0] + (q[2] - q[0]) * k / 4, z = q[1] + (q[3] - q[1]) * k / 4; at.push_back({ frontAt(y, z, 2.0, 9.6) - 0.05, y, z }); } stem(at, { 0.22, 0.34, 0.36, 0.34, 0.2 }, m, &cut); }
				}
				limb = Limb::Head;
				tuft({ 5, 7.5, 71.4 }, 8, 4.4, { 0.15, 0.21, 0.07 }); tuft({ -6, -8, 71.4 }, 6, 3.6, { 0.19, 0.20, 0.07 });
				eyes(9.4, 6.8, 59.0, 2.9, 1.2, { 0.55, 0.78, 1.0 });
			}

			void slateGolem()
			{
				const Material m = SlateTile;
				const auto plate = [&](V3 at, V3 half, double yaw = 0, double pitch = 0, double roll = 0, int grain = 1) { Lump b; b.m = m; b.at = at; b.half = half; b.turn = turned(yaw, pitch, roll); b.square = r.range(7, 11); b.rough = 0.05; b.grain = grain; b.shade = r.range(0.72, 1); b.close = 1; b.moss = r.chance(0.22) ? r.range(0.2, 0.42) : 0.05; b.broken = r.chance(0.2) ? r.range(0.3, 0.8) : 0; lump(b); };
				const Color iron{ 0.055, 0.05, 0.046, Made::Iron };
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); for (int k = 0; k < 2; ++k) plate({ 1.6 - 0.4 * k, s * 6.8, 1.0 + 2.0 * k }, { 7.4 - 0.7 * k, 5.4 - 0.2 * k, 0.92 }, jit(0.10));
					on(Limb::ShinL, s); ball(m, { 0, s * 6.8, 5.4 }, { 3.4, 3.4, 2.6 }, 0.03, 0.7); for (int k = 0; k < 3; ++k) plate({ 0, s * 6.8, 7.2 + 2.05 * k }, { 4.7 - 0.2 * k, 4.6, 0.92 }, jit(0.18));
					on(Limb::ThighL, s); ball(m, { 0, s * 6.8, Knee }, { 3.5, 3.6, 2.9 }, 0.03, 0.7); pin({ 0, s * 6.8, Knee }, 4.6, 1.2, iron); for (int k = 0; k < 3; ++k) plate({ 0, s * 6.8, 16.0 + 2.05 * k }, { 4.9 + 0.2 * k, 4.8, 0.92 }, jit(0.18));
				}
				const auto wideAt = [&](int k) { return 0.82 + 0.24 * std::sin(Pi * (k + 2) / 15.0) + jit(0.03); };
				limb = Limb::Pelvis;
				for (int k = 0; k < 4; ++k) { const double w = wideAt(k); plate({ jit(0.4), jit(0.5), 20.2 + 2.05 * k }, { 9.6 * w, 13.0 * w, 0.95 }, jit(0.09)); }
				ball(m, { 0, 0, 28.4 }, { 7.6, 10.4, 5.4 }, 0.02, 0.6, 3);
				limb = Limb::Chest;
				for (int k = 4; k < 12; ++k) { const double w = wideAt(k); plate({ jit(0.4), jit(0.5), 21.0 + 2.05 * k }, { 9.6 * w, 13.0 * w, 0.95 }, jit(0.09)); }
				for (int k = -1; k <= 1; ++k) plate({ 10.6, k * 5.4, 31.5 + 0.8 * std::abs(k) }, { 0.7, 3.0, 5.0 }, 0, 0.10, k * 0.10, 2);              // an apron of slates
				for (int k = 0; k < 2; ++k) plate({ 11.4, k * 5.4 - 2.7, 37.6 }, { 0.7, 3.0, 4.6 }, 0, 0.12, 0, 2);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 18.2;
					on(Limb::ArmL, s);
					for (int k = 0; k < 3; ++k) plate({ 0, y + s * (0.2 + 1.1 * k), 46.0 - 1.9 * k }, { 6.8 - 0.4 * k, 5.4, 0.8 }, 0, 0, -s * (0.34 + 0.10 * k), 0);       // pauldrons
					for (int k = 0; k < 4; ++k) plate({ 0, y, 41.0 - 2.05 * k }, { 3.9 + 0.5 * (k % 2), 3.6 + 0.4 * ((k + 1) % 2), 0.95 }, jit(0.3), 0, 0, 0);
					ball(m, { 0, y, Elbow }, { 2.9, 2.9, 2.6 }, 0.03, 0.7); pin({ 0, y, Elbow }, 3.9, 1.1, iron);
					on(Limb::ForeL, s);
					for (int k = 0; k < 4; ++k) plate({ 0.1, y, 29.4 - 2.05 * k }, { 3.9 + 0.5 * (k % 2), 3.6 + 0.4 * ((k + 1) % 2), 0.95 }, jit(0.3), 0, 0, 0);
					ball(m, { 0.1, y, Wrist }, { 2.5, 2.5, 2.0 }, 0.03, 0.7);
					on(Limb::HandL, s);
					for (int k = 0; k < 3; ++k) plate({ 1.8, y - 2.6 * s + 2.6 * s * k, 17.0 }, { 4.8, 1.05, 4.0 }, jit(0.05), -0.06, 0, 2);            // a hand of three slates
					plate({ 2.6, y - s * 4.8, 19.4 }, { 3.0, 0.9, 1.9 }, -s * 0.5, 0, 0, 0);
				}
				limb = Limb::Head;
				for (int k = 0; k < 11; ++k)
				{
					const double z = 47.4 + 2.15 * k, w = 0.86 + 0.16 * std::sin(Pi * (k + 1) / 12.0);
					const bool eyes = k == 5 || k == 6, brow = k == 7;
					plate({ (eyes ? -2.6 : brow ? 1.8 : 0.4) + jit(0.4), jit(0.4), z }, { (eyes ? 10.0 : 12.0) * w, 15.0 * w, 1.0 }, jit(0.06));
				}
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); plate({ 10.8, s * 7.2, 61.3 }, { 3.4, 6.6, 0.85 }, -s * 0.10); }
				limb = Limb::Head;
				plate({ 13.0, 0, 56.6 }, { 2.4, 1.1, 5.2 }, 0, -0.18, 0, 2);
				for (int k = 0; k < 6; ++k) plate({ 8.2 - 3.6 * k, jit(0.3), 73.6 + 2.0 * std::sin(Pi * (k + 0.6) / 6.0) }, { 2.7, 0.75, 4.6 + 2.0 * std::sin(Pi * (k + 0.6) / 6.0) }, jit(0.05), 0.42, jit(0.05), 2);       // a crest
				// Copper nails in what is hung on it, a chain of office, a collar and a narrow mouth.
				const Color copper{ 0.42, 0.17, 0.075, Made::Brass }, green{ 0.12, 0.30, 0.24, Made::Brass };
				const auto nail = [&](V3 at, double size, const Color& c) { Lump b; b.at = at; b.half = { size, size, size }; b.square = 2.2; b.rough = 0; b.fine = coarse ? 0 : 1; lump(b, &c); };
				for (const double s : { -1.0, 1.0 }) { nail({ 14.6, s * 7.4, 62.6 }, 0.6, copper); nail({ 13.7, s * 3.4, 62.5 }, 0.5, copper); }
				mouth(50.6, 4.4, 0.5, 11.6, -0.25, NumMaterials);
				for (const double s : { -1.0, 1.0 }) plate({ 12.0, s * 2.4, 47.6 }, { 0.8, 1.9, 3.2 }, 0, 0.12, s * 0.10, 2);         // a beard of two slates
				limb = Limb::Chest;
				for (int k = -1; k <= 1; ++k) nail({ 11.9, k * 5.4, 35.0 }, 0.55, k ? copper : green); for (int k = 0; k < 2; ++k) nail({ 12.6, k * 5.4 - 2.7, 40.6 }, 0.55, copper);
				for (int k = 0; k <= 16; ++k) { const double t = k / 8.0 - 1; Lump b; b.at = { 12.5 - 2.6 * std::pow(std::fabs(t), 3.0), 10.2 * t, 38.6 + 6.0 * t * t }; b.half = { 0.35, 0.72, 0.42 }; b.square = 2.6; b.rough = 0; b.turn = turned(0, 0, k % 2 ? 1.2 * t : 1.2 * t + 0.9); lump(b, &copper); }
				{ Lump b; b.at = { 12.9, 0, 36.6 }; b.half = { 0.5, 1.9, 1.9 }; b.square = 2.3; b.rough = 0; b.fine = 1; lump(b, &copper); b.at.x += 0.4; b.half = { 0.4, 1.0, 1.0 }; lump(b, &green); }
				for (const double s : { -1.0, 1.0 }) { on(Limb::ArmL, s); nail({ 3.4, s * 18.6, 47.2 }, 0.6, copper); nail({ -3.4, s * 18.6, 47.2 }, 0.6, copper); }
				limb = Limb::Head;
				eyes(9.0, 6.4, 59.2, 3.0, 1.0, { 0.40, 1.0, 0.92 }, -0.10);
			}

			/** Tiles hung round a shape like scales, row over row: the upper covers the head of the lower. */
			void scales(Material m, double cx, double z0, double z1, double x0, double y0, double x1, double y1, int rows, double wide, double flare)
			{
				for (int k = 0; k < rows; ++k)
				{
					const double f = (k + 0.5) / rows, hx = x0 + (x1 - x0) * f, hy = y0 + (y1 - y0) * f, z = z0 + (z1 - z0) * f, high = (z1 - z0) / rows;
					const double round = Pi * (3 * (hx + hy) - std::sqrt((3 * hx + hy) * (hx + 3 * hy)));
					const int n = std::max(6, (int)std::lround(round / wide));
					for (int i = 0; i < n; ++i)
					{
						const double a = 2 * Pi * (i + 0.5 * (k % 2)) / n;
						const V3 out = V3{ std::cos(a) / hx, std::sin(a) / hy, 0 }.unit();
						Lump t; t.m = m; t.at = V3{ cx + hx * std::cos(a), hy * std::sin(a), z } + out * 0.4;
						t.half = { 0.5 * round / n + 0.35, 0.62 * high + 0.6, 0.7 }; t.grain = 1; t.bow = 1.5; t.square = 8; t.rough = 0.03; t.fine = 1; t.thin = true; t.shade = r.range(0.88, 1);
						// Its length hangs down, its bowed face looks out.
						const V3 down = (V3{ 0, 0, -1 } + out * (flare + jit(0.05))).unit(), side = down.cross(out).unit(), face0 = side.cross(down).unit();
						t.turn = { side, down, face0.dot(out) > 0 ? face0 : face0 * -1 };
						if (t.turn.x.cross(t.turn.y).dot(t.turn.z) < 0) t.turn.x = t.turn.x * -1;
						lump(t);
					}
				}
			}
			void clayTileGolem()
			{
				const Material m = ClayTile;
				const auto clay = [&](V3 at, V3 half, double square = 3.4, int grain = 2, double yaw = 0, double pitch = 0, double roll = 0) { Lump b; b.m = m; b.at = at; b.half = half; b.square = square; b.rough = 0.02; b.grain = grain; b.fine = 2; b.turn = turned(yaw, pitch, roll); lump(b); };
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); clay({ 1.8, s * 6.8, 2.6 }, { 7.4, 5.2, 2.7 }, 3.2, 0);
					on(Limb::ShinL, s); clay({ 0, s * 6.8, 9.2 }, { 4.0, 4.0, 4.6 }, 3.0); clay({ 0, s * 6.8, 6.4 }, { 4.6, 4.6, 1.1 }, 3.0, 0);
					on(Limb::ThighL, s); clay({ 0, s * 6.8, Knee }, { 4.3, 4.3, 3.0 }, 2.3, 0); clay({ 0, s * 6.7, 18.0 }, { 4.6, 4.5, 4.6 }, 3.2);
				}
				limb = Limb::Pelvis;
				clay({ 0, 0, 25.0 }, { 8.6, 11.6, 6.6 }, 3.0); clay({ 0, 0, 29.5 }, { 7.6, 10.4, 5.0 }, 3.0);
				scales(m, 0, 17.5, 29.5, 11.0, 14.0, 9.4, 12.4, 2, 6.6, 0.22);
				limb = Limb::Chest;
				clay({ 0, 0, 37.0 }, { 8.2, 11.2, 8.4 }, 3.2);
				scales(m, 0, 27.5, 43.4, 10.6, 13.6, 8.6, 11.4, 3, 6.6, 0.24);
				clay({ 0, 0, 44.2 }, { 9.0, 12.0, 2.8 }, 2.8, 1); clay({ 0, 0, 46.8 }, { 6.4, 7.6, 2.2 }, 2.6, 1);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 17.6;
					const auto tile = [&](double z, double wide, double out)
					{
						Lump t; t.m = m; t.at = { 0, y + s * out, z }; t.half = { wide, 4.0, 0.75 }; t.bow = 2.2; t.fine = 2; t.square = 8; t.grain = 1; t.rough = 0.02;
						t.turn.y = V3{ 0, s * 0.30, -1 }.unit(); t.turn.z = V3{ 0, s, 0.30 }.unit(); t.turn.x = t.turn.y.cross(t.turn.z); lump(t);
					};
					on(Limb::ArmL, s); clay({ 0, y, 43.0 }, { 4.2, 3.9, 3.7 }, 2.4, 0); clay({ 0, y, 37.0 }, { 3.2, 3.2, 5.2 }, 3.0); clay({ 0, y, Elbow }, { 3.2, 3.2, 2.8 }, 2.2, 0); tile(43.0, 4.9, 2.6); tile(37.6, 4.6, 2.8);
					on(Limb::ForeL, s); clay({ 0.1, y, 26.6 }, { 3.2, 3.2, 4.8 }, 3.0); tile(28.6, 4.3, 2.6); tile(24.0, 4.2, 2.8);
					on(Limb::HandL, s); clay({ 0, y, Wrist }, { 2.6, 2.6, 2.0 }, 2.2, 0); hand(m, y, s, 2.9, 0.012);
				}
				limb = Limb::Head;                                                                           // its hat is a roof
				clay({ 0.6, 0, 55.4 }, { 11.4, 13.6, 9.4 }, 4.2);
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); clay({ 12.0, s * 6.2, 60.6 }, { 1.7, 3.8, 1.0 }, 3.0, 1); }
				limb = Limb::Head;
				clay({ 12.6, 0, 54.6 }, { 2.8, 2.5, 3.2 }, 2.4);
				scales(m, 0.4, 60.5, 75.0, 15.0, 17.6, 3.0, 4.2, 4, 6.4, 0.95);
				clay({ 0.4, 0, 75.4 }, { 3.6, 4.4, 2.2 }, 2.6); clay({ 0.4, 0, 78.4 }, { 1.7, 1.7, 2.3 }, 2.2);
				// A moustache of two tiles, ridge tiles down its hat, rings on the wrists, and a vane on top.
				for (const double s : { -1.0, 1.0 }) { Lump t; t.m = m; t.at = { 13.2, s * 3.3, 50.9 }; t.half = { 1.0, 3.4, 1.15 }; t.square = 2.6; t.fine = 3; t.bow = 1.0; t.grain = 0; t.rough = 0.01; t.turn = turned(-s * 0.16, 0, -s * 0.22); lump(t); }
				mouth(48.7, 2.4, 0.5, 11.2, 0.3, NumMaterials);
				for (int q = 0; q < 4; ++q) for (int k = 0; k < 5; ++k)
				{
					const double a = 0.25 * Pi + 0.5 * Pi * q, f = (k + 0.5) / 5, x = 15.6 + (3.2 - 15.6) * f, y = 18.2 + (4.4 - 18.2) * f, z = 60.6 + 14.6 * f;
					Lump t; t.m = m; t.at = { 0.4 + x * std::cos(a), y * std::sin(a), z + 1.4 }; t.half = { 1.5, 2.6, 0.7 }; t.bow = 0.9; t.grain = 1; t.fine = 1; t.square = 6; t.rough = 0.015; t.thin = true;
					const V3 up = V3{ -12.4 * std::cos(a), -13.8 * std::sin(a), 14.6 }.unit(), out = V3{ std::cos(a), std::sin(a), 0.9 }.unit(); t.turn.y = up; t.turn.x = up.cross(out).unit(); t.turn.z = t.turn.x.cross(up); lump(t);
				}
				const Color iron{ 0.050, 0.046, 0.043, Made::Iron }, gold{ 0.55, 0.36, 0.09, Made::Brass };
				stem({ { 0.4, 0, 79.6 }, { 0.4, 0, 82 }, { 0.4, 0, 85.2 } }, { 0.3, 0.26, 0.2 }, m, &iron);
				{ const auto bit = [&](V3 at, V3 half, double pitch, double square = 6) { Lump b; b.at = at; b.half = half; b.square = square; b.rough = 0; b.fine = 1; b.turn = turned(0.5, pitch); lump(b, &gold); }; bit({ 0.4, 0, 83.6 }, { 2.7, 0.22, 0.24 }, 0); bit({ 2.7, 1.3, 83.6 }, { 0.8, 0.2, 0.8 }, 0.78, 9); bit({ 0.2, -0.1, 85.4 }, { 1.4, 0.35, 0.8 }, 0.15, 2.5); bit({ 1.3, 0.5, 86.3 }, { 0.55, 0.32, 0.55 }, 0, 2.3); bit({ -1.2, -0.9, 86.2 }, { 0.5, 0.22, 1.0 }, 0.5, 3); }      // a cock
				for (const double s : { -1.0, 1.0 }) { on(Limb::ForeL, s); clay({ 0.1, s * 17.6, 22.6 }, { 3.7, 3.7, 0.8 }, 2.6, 0); on(Limb::ShinL, s); clay({ 0, s * 6.8, 11.4 }, { 4.5, 4.5, 0.7 }, 2.6, 0); }
				limb = Limb::Head;
				eyes(11.6, 6.0, 56.6, 1.9, 2.3, { 1.0, 0.62, 0.18 }, 0, true);
			}

			void plasterGolem()
			{
				const Material m = ClayPlaster;
				const auto soft = [&](V3 at, V3 half, double square = 2.8, double taper = 0, Material of = ClayPlaster) { Lump b; b.m = of; b.at = at; b.half = half; b.square = square; b.taper = taper; b.rough = 0.035; b.fine = 3; b.grain = 2; b.shade = 1; b.close = 1.8; lump(b); };
				const auto brick = [&](V3 at, V3 half, double yaw, int grain = 1) { Lump b; b.m = OldBrick; b.at = at; b.half = half; b.grain = grain; b.turn = turned(yaw + jit(0.05), 0, jit(0.05)); b.rough = 0.04; lump(b); };
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); soft({ 1.8, s * 7, 2.9 }, { 7.8, 5.7, 3.1 }, 2.8, 0, GreyPlaster);
					on(Limb::ShinL, s); soft({ 0, s * 6.9, 9.0 }, { 4.6, 4.6, 5.0 }, 2.8);
					on(Limb::ThighL, s); soft({ 0, s * 6.9, 17.2 }, { 5.3, 5.1, 6.8 }, 2.7);
				}
				limb = Limb::Pelvis;
				soft({ 0, 0, 26.2 }, { 11.4, 14.0, 7.4 }, 2.6);
				limb = Limb::Chest;
				soft({ 0, 0, 36.2 }, { 10.6, 13.8, 10.4 }, 2.7, 0.10);
				// Where it has fallen off, the bricks show.
				const double side = r.chance(0.5) ? 1 : -1;
				for (int k = 0; k < 3; ++k) for (int e = 0; e < (k == 1 ? 3 : 2); ++e) brick({ 9.6 - 0.7 * std::abs(k - 1), side * (4.4 + 4.6 * (e - (k == 1 ? 1.0 : 0.5))), 32.4 + 3.4 * k }, { 1.9, 2.15, 1.5 }, 0);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 18.0;
					on(Limb::ArmL, s); soft({ 0, y - s * 0.6, 42.2 }, { 5.2, 4.9, 4.8 }, 2.4); soft({ 0, y, 36.4 }, { 3.9, 3.8, 6.2 }, 2.6);
					on(Limb::ForeL, s); soft({ 0.1, y, 26.8 }, { 4.0, 3.9, 6.6 }, 2.6);
					on(Limb::HandL, s); hand(GreyPlaster, y, s, 2.6, 0.03, 0, 1.08);
				}
				limb = Limb::Head;
				soft({ 0, 0, 46 }, { 7.2, 8.6, 4.2 }, 2.6, 0, GreyPlaster);
				soft({ 0.4, 0, 60 }, { 13.4, 16.0, 14.0 }, 2.7, 0.06);
				soft({ 13.4, 0, 57.6 }, { 3.1, 3.0, 3.1 }, 2.2);
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); Lump b; b.m = GreyPlaster; b.at = { 12.2, s * 6.8, 65.6 }; b.half = { 2.0, 4.4, 1.2 }; b.square = 2.8; b.turn = turned(s * 0.35, 0, -s * 0.20); b.rough = 0.03; b.fine = 1; lump(b); }      // gentle, worried brows
				limb = Limb::Head;
				for (int k = 0; k < 2; ++k) brick({ -4.0 + 0.4 * k, -side * (13.6 - 0.9 * k), 65 + 3.3 * k }, { 3.4, 1.9, 1.45 }, 0, 0);
				for (int k = 0; k < 5; ++k)                                                                   // laths stick out at the top like hair
				{
					Lump b; b.m = Pine; b.at = { -2 + 1.6 * jit(1), (k - 2) * 2.3, 74.6 + jit(0.6) }; b.half = { 0.42, 0.95, r.range(3.4, 5.6) }; b.grain = 2; b.turn = turned(jit(0.3), jit(0.30), -(k - 2) * 0.17); b.square = 10; lump(b);
				}
				mouth(51.6, 4.2, 0.55, 12.4, 1.0, NumMaterials);
				crack({ -side * 3.0, 72.5 }, { -side * 10.5, 65.6 }, 11.5, 0.3); crack({ side * 12.2, 61.5 }, { side * 11.4, 52 }, 9.5, 0.26);
				// A frame of old beams holds it together, pegged at the corners.
				limb = Limb::Chest;
				const auto soften = [&](double y, double z) { const double p = 2.7, k = 1 - std::pow(std::fabs(y) / 13.6, p) - std::pow(std::fabs(z - 36.2) / 10.6, p); return std::max(1.0, 10.4 * std::pow(std::max(0.02, k), 1 / p)) + 0.1; };
				const auto beam = [&](V2 a, V2 b, double w)
				{
					// Along the round of the belly, in pieces.
					const int n = std::max(1, (int)std::lround((b - a).length() / 4.6));
					std::vector<V3> at;
					for (int k = 0; k <= n; ++k) { const V2 q = a + (b - a) * (k / (double)n); at.push_back({ soften(q.x, q.y), q.x, q.y }); }
					for (int k = 0; k < n; ++k)
					{
						const V3 d = at[k + 1] - at[k];
						Lump l; l.m = RottenWood; l.at = (at[k] + at[k + 1]) * 0.5; l.half = { 0.95, w, 0.5 * d.length() + 0.25 };
						l.turn.z = d.unit(); l.turn.y = l.turn.z.cross(V3{ 1, 0, 0 }).unit(); l.turn.x = l.turn.y.cross(l.turn.z); l.grain = 2; l.square = 10; l.rough = 0.02; l.chips = 0; lump(l);
					}
				};
				beam({ -side * 1.2, 29.6 }, { -side * 1.2, 43.4 }, 1.05); beam({ -side * 9.8, 30.2 }, { -side * 9.8, 42.2 }, 1.0); beam({ -side * 9.4, 31.2 }, { -side * 1.8, 41.6 }, 0.85); beam({ -12.2, 42.6 }, { 12.2, 42.6 }, 1.1); beam({ -12.2, 30.0 }, { 12.2, 30.0 }, 1.05);
				for (const V2 q : { V2{ -side * 1.2, 42.6 }, V2{ -side * 9.8, 42.6 }, V2{ -side * 1.2, 30.0 }, V2{ -side * 9.8, 30.0 } }) { Lump b; b.m = Pine; b.at = { soften(q.x, q.y) + 1.0, q.x, q.y }; b.half = { 0.5, 0.5, 0.5 }; b.square = 2.5; b.grain = 0; lump(b); }
				crack({ side * 9.5, 41.5 }, { side * 3.0, 41.0 }, 10, 0.24);
				for (const double s : { -1.0, 1.0 }) { on(Limb::ShinL, s); if (s * side > 0) for (int k = 0; k < 2; ++k) brick({ 3.9, s * 6.9 + jit(0.3), 7.4 + 3.0 * k }, { 1.2, 2.0, 1.3 }, 0); on(Limb::ArmL, s); if (s * side < 0) for (int k = 0; k < 2; ++k) brick({ 3.6 - 0.3 * k, s * 18, 37.6 - 3.0 * k }, { 1.1, 1.8, 1.3 }, 0); }
				limb = Limb::Head;
				eyes(12.2, 6.2, 60.4, 2.3, 2.7, { 1.0, 0.90, 0.66 }, 0, true);
			}

			void timberGolem()
			{
				const auto board = [&](V3 at, V3 half, int grain, Turn t = Turn(), Material m = Pine, double fresh = 0, double bow = 0) { Lump b; b.m = m; b.at = at; b.half = half; b.grain = grain; b.turn = t; b.square = 11; b.rough = 0.02; b.broken = fresh; b.shade = r.range(0.9, 1); b.bow = bow; if (bow) b.fine = 2; lump(b); };
				const Color iron{ 0.055, 0.05, 0.046, Made::Iron }, green{ 0.16, 0.30, 0.055, Made::Leaf };
				const auto nail = [&](V3 at, double size = 0.75) { Lump b; b.at = at; b.half = { size, size, size }; b.square = 2.2; b.rough = 0; if (coarse) b.fine = 0; lump(b, &iron); };
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); board({ 1.8, s * 6.8, 2.1 }, { 7.8, 5.0, 2.1 }, 0, turned(s * 0.03));
					on(Limb::ShinL, s); ball(Pine, { 0, s * 6.8, 5.2 }, { 3.0, 3.0, 2.2 }, 0.01); for (const double e : { -1.0, 1.0 }) board({ 0, s * 6.8 + e * 2.9, 9.6 }, { 3.2, 0.9, 5.0 }, 2); pin({ 0, s * 6.8, 5.4 }, 4.4, 0.9, iron);       // two laths with the knee between them
					on(Limb::ThighL, s); ball(Pine, { 0, s * 6.8, Knee }, { 3.4, 1.9, 3.2 }, 0.0, 0.9, 2.6); pin({ 0, s * 6.8, Knee }, 4.6, 1.1, iron); stem({ { 0, s * 6.8, 13.5 }, { 0, s * 6.8, 17 }, { 0, s * 6.7, 22.5 } }, { 2.6, 3.8, 4.2 }, Pine);
				}
				limb = Limb::Pelvis;                                                                         // the lower part of a barrel, and the upper one turning on it
				const auto barrel = [&](double z, double high, double x, double y, Material inner)
				{
					{ Lump b; b.m = inner; b.at = { 0, 0, z }; b.half = { x - 0.8, y - 1.0, high - 0.6 }; b.square = 3; b.grain = 2; b.shade = 0.5; b.rough = 0.0; lump(b); }
					const int n = 15;
					for (int k = 0; k < n; ++k)
					{
						const double a = 2 * Pi * k / n;
						const V3 out = V3{ std::cos(a) / x, std::sin(a) / y, 0 }.unit();
						Lump b; b.m = k % 4 == 1 ? FloorPlanks : Pine; b.at = V3{ x * std::cos(a), y * std::sin(a), z + jit(0.4) }; b.half = { 2.42 * y / 12.6, high + jit(0.3), 0.95 }; b.grain = 1; b.square = 11; b.rough = 0.012; b.thin = true; b.shade = r.range(0.85, 1);
						b.turn.y = { 0, 0, -1 }; b.turn.z = out; b.turn.x = b.turn.y.cross(b.turn.z); lump(b);
					}
				};
				const auto hoop = [&](double z, double x, double y)
				{
					for (int k = 0; k < 26; ++k)
					{
						const double a = 2 * Pi * (k + 0.5) / 26; Lump b; b.at = { x * std::cos(a), y * std::sin(a), z }; b.half = { 0.35, 1.72, 1.05 };
						const V3 out = V3{ std::cos(a) / x, std::sin(a) / y, 0 }.unit(); b.turn = { out, V3{ -out.y, out.x, 0 }, { 0, 0, 1 } }; b.square = 12; b.rough = 0; lump(b, &iron);
						if (k % 4 == 0) nail(V3{ (x + 0.35) * std::cos(a), (y + 0.35) * std::sin(a), z }, 0.55);
					}
				};
				barrel(23.4, 4.6, 8.8, 12.0, RottenWood); hoop(23.6, 10.0, 13.2); ball(RottenWood, { 0, 0, 28.6 }, { 7.2, 10.2, 5.0 }, 0.0, 0.5, 3);
				limb = Limb::Chest;
				barrel(37.0, 8.4, 9.4, 12.6, RottenWood); hoop(32.0, 10.6, 13.8); hoop(42.0, 10.6, 13.8);
				board({ 0, 0, 45.6 }, { 8.4, 11.6, 0.9 }, 1);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 18.2;
					on(Limb::ArmL, s);
					Lump peg; peg.m = Pine; peg.at = { 0, y, 42.6 }; peg.half = { 4.4, 4.0, 4.2 }; peg.square = 2.9; peg.fine = 2; peg.grain = 1; lump(peg); nail({ 0, y + s * 4.0, 42.6 }, 1.2);
					stem({ { 0, y, 42 }, { 0, y, 37 }, { 0, y, 33.0 } }, { 2.9, 2.7, 1.9 }, Pine); ball(Pine, { 0, y, Elbow }, { 2.8, 1.5, 2.8 }, 0.0, 0.9, 2.6); pin({ 0, y, Elbow }, 3.7, 1.0, iron);
					on(Limb::ForeL, s);
					for (const double e : { -1.0, 1.0 }) board({ 0, y + e * 2.2, 28.4 }, { 2.4, 0.7, 4.8 }, 2); board({ 0.1, y, 24.6 }, { 2.9, 2.6, 2.6 }, 2, turned(0, 0), FloorPlanks);
					on(Limb::HandL, s);
					ball(Pine, { 0, y, Wrist }, { 2.4, 2.4, 1.8 }, 0.0, 0.9); board({ 0.8, y, 18.8 }, { 1.6, 3.6, 1.9 }, 1, turned(0, -0.10));
					for (int k = 0; k < 3; ++k) board({ 1.6, y - 2.5 + 2.5 * k, 15.2 }, { 1.3, 1.05, 2.9 }, 2, turned(0, -0.22)); board({ 3.0, y - s * 3.4, 18.4 }, { 1.2, 1.0, 2.4 }, 2, turned(0, -0.7));
				}
				limb = Limb::Head;                                                                           // a chest of boards, with a sprig that would not die
				{ Lump b; b.m = RottenWood; b.at = { 0.4, 0, 59.5 }; b.half = { 10.6, 13.4, 11.6 }; b.square = 12; b.grain = 1; b.shade = 0.4; b.rough = 0; lump(b); }
				for (int k = 0; k < 4; ++k)
				{
					const double z = 50.2 + 6.1 * k;
					for (const double s : { -1.0, 1.0 }) { board({ 0.4, s * 14.0, z }, { 11.6, 0.95, 2.9 }, 0, turned(jit(0.012), jit(0.02)), k == 1 ? FloorPlanks : Pine); if (k != 2 || s < 0) continue; }
					board({ -11.2, 0, z }, { 0.95, 14.8, 2.9 }, 1);
					if (k == 2) { board({ 12.0, 0, z }, { 0.95, 3.1, 2.9 }, 1); for (const double s : { -1.0, 1.0 }) board({ 12.0, s * 12.6, z }, { 0.95, 2.2, 2.9 }, 1); }
					else board({ 12.0, 0, z }, { 0.95, 14.8, 2.9 }, 1, turned(0, 0, jit(0.015)));
					if (k != 2) for (const double s : { -1.0, 1.0 }) nail({ 13.0, s * 13.0, z + jit(0.6) });
				}
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); board({ 13.8, s * 6.6, 66.2 }, { 1.3, 5.6, 1.4 }, 1, Turn(), RottenWood); }
				limb = Limb::Head;
				board({ 14.4, 0, 58.0 }, { 2.1, 1.7, 4.8 }, 2, turned(0, -0.10));
				for (int k = 0; k < 4; ++k) board({ 0.4, -11.6 + 7.7 * k, 72.4 + jit(0.2) }, { 13.2, 3.7, 0.95 }, 0, turned(jit(0.02)), k == 2 ? FloorPlanks : Pine);
				const double ty = r.range(-5, 5);
				stem({ { -2, ty, 72.5 }, { -1.6, ty + 0.5, 76 }, { -2.2, ty + 0.2, 80 } }, { 0.75, 0.55, 0.3 }, RottenWood);
				for (int k = 0; k < 5; ++k) { const double a = 2.4 * k + jit(0.3); leaf({ -2 + 0.2 * k, ty + 0.3, 75.6 + 1.05 * k }, V3{ std::cos(a), std::sin(a), 0.55 }.unit(), V3{ -0.5 * std::cos(a), -0.5 * std::sin(a), 1 }.unit(), 5.6 - 0.45 * k, { green.r + 0.05 * r.unit(), green.g + 0.06 * r.unit(), green.b }); }
				// The chest it was: iron at its corners, hinges behind, a lock for a mouth, and knots in the boards.
				for (const double s : { -1.0, 1.0 })
				{
					for (const double x : { -11.9, 12.7 }) { strap({ x + (x > 0 ? 0.5 : -0.5), s * 13.6, 70.6 }, { 0.3, 1.7, 1.2 }); strap({ x + (x > 0 ? 0.5 : -0.5), s * 14.2, 49.8 }, { 0.3, 1.1, 2.4 }); }
					strap({ 10.6, s * 15.1, 50 }, { 1.9, 0.3, 2.5 }); strap({ 10.6, s * 15.1, 69 }, { 1.9, 0.3, 2.0 }); strap({ -12.4, s * 7, 70.2 }, { 0.3, 1.1, 3.0 }); strap({ -8, s * 7, 73.5 }, { 4.6, 1.1, 0.3 }, turned(0));
				}
				strap({ 13.2, 0, 50.4 }, { 0.3, 5.4, 2.5 });
				{ const Color dark{ 0.010, 0.009, 0.008 }, brass{ 0.50, 0.34, 0.10, Made::Brass }; const auto bit = [&](V3 at, V3 half, const Color& c, double square) { Lump b; b.at = at; b.half = half; b.square = square; b.rough = 0; b.fine = 1; lump(b, &c); }; bit({ 13.6, 0, 50.6 }, { 0.35, 3.7, 1.35 }, brass, 5); bit({ 13.9, 0, 50.6 }, { 0.3, 3.0, 0.65 }, dark, 6); }
				for (int k = 0; k < 7; ++k) { const double y = r.range(-13, 13), z = 50.2 + 6.1 * (k % 2 ? 1 : 3) + jit(1.6); const Color knot{ 0.10, 0.052, 0.024, Made::Wood }; Lump b; b.at = { frontAt(y, z, 3.0, 12.9) - 0.32, y, z }; b.half = { 0.42, r.range(0.5, 1.0), r.range(0.4, 0.7) }; b.square = 2.2; b.rough = 0.05; b.fine = 1; lump(b, &knot); }
				limb = Limb::Pelvis;                                                                            // a rope for a belt, with its knot
				{ const Color rope{ 0.40, 0.29, 0.15, Made::Rope }; std::vector<V3> at; std::vector<double> w; for (int k = 0; k <= 30; ++k) { const double a = 2 * Pi * k / 30; at.push_back({ 10.5 * std::cos(a), 13.7 * std::sin(a), 27.0 + 0.5 * std::sin(3 * a) }); w.push_back(0.68 + 0.10 * (k % 2)); } stem(at, w, Pine, &rope); if (!worker) { stem({ { 11.0, 3, 27.2 }, { 11.6, 3.5, 24 }, { 11.2, 3.2, 20.4 } }, { 0.6, 0.55, 0.75 }, Pine, &rope); stem({ { 11.0, 3, 27.2 }, { 11.5, 2.0, 24.6 }, { 11.3, 1.6, 22.0 } }, { 0.6, 0.55, 0.75 }, Pine, &rope); Lump b; b.at = { 11.2, 3, 27.1 }; b.half = { 1.0, 1.4, 1.3 }; b.square = 2.4; b.fine = 1; b.rough = 0.05; lump(b, &rope); } }
				limb = Limb::Head;
				eyes(10.7, 7.0, 62.4, 2.3, 2.0, { 1.0, 0.80, 0.34 });
			}

			void rottenGolem()
			{
				const Material m = RottenWood;
				const auto wood = [&](V3 at, V3 half, double square, double moss = 0, double taper = 0, double rough = 0.09, Turn t = Turn()) { Lump b; b.m = m; b.at = at; b.half = half; b.square = square; b.moss = moss; b.taper = taper; b.rough = rough; b.grain = 2; b.fine = 3; b.turn = t; lump(b); };
				const auto splinter = [&](V3 at, V3 way, double size) { Lump b; b.m = m; b.at = at + way * size; b.half = { 1.25, 1.9, size }; b.taper = 0.9; b.square = 5; b.grain = 2; b.rough = 0.05; b.fine = 1; b.broken = r.chance(0.35) ? 1 : 0; b.turn.z = way; b.turn.x = way.cross(V3{ 0.3, 1, 0 }).unit(); b.turn.y = b.turn.z.cross(b.turn.x); lump(b); };
				const auto mushroom = [&](V3 at, V3 way, double size)
				{
					const Color stalk{ 0.50, 0.44, 0.33, Made::Fungus }, cap{ 0.42 + 0.12 * r.unit(), 0.17, 0.055, Made::Fungus };
					stem({ at, at + way * (0.6 * size), at + way * size + V3{ 0, 0, 0.35 * size } }, { 0.22 * size, 0.18 * size, 0.2 * size }, m, &stalk);
					Lump c; c.at = at + way * size + V3{ 0, 0, 0.42 * size }; c.half = { 0.75 * size, 0.75 * size, 0.38 * size }; c.square = 2.2; c.fine = 2; c.taper = 0.35; c.rough = 0.03; lump(c, &cap);
				};
				for (const double s : { -1.0, 1.0 })
				{
					on(Limb::FootL, s); wood({ 0.4, s * 6.8, 3.4 }, { 4.6, 4.2, 3.0 }, 2.6, 0.6);
					for (int k = 0; k < 4; ++k) { const double a = -0.9 + 0.6 * k; stem({ { 1, s * 6.8, 4 }, { 5.0 * std::cos(a) + 2, s * 6.8 + 4.0 * std::sin(a), 2.3 }, { 8.4 * std::cos(a) + 1, s * 6.8 + 5.8 * std::sin(a), 0.9 } }, { 2.4, 1.8, 0.7 }, m, nullptr, 0.4); }      // roots for feet
					on(Limb::ShinL, s); wood({ 0, s * 6.8, 9.0 }, { 3.5, 3.5, 4.6 }, 3.0, 0.4, -0.15);
					on(Limb::ThighL, s); wood({ 0.5, s * 6.8, Knee }, { 4.1, 4.0, 3.1 }, 2.2, 0.2); wood({ 0, s * 6.8, 18.2 }, { 4.6, 4.7, 5.0 }, 2.8, 0.3, -0.1);
				}
				limb = Limb::Pelvis;
				wood({ 0, 0, 25.6 }, { 9.6, 12.4, 7.4 }, 2.7, 0.55, 0, 0.12);
				limb = Limb::Chest;
				wood({ 0, 0, 36.4 }, { 10.2, 13.2, 9.8 }, 2.9, 0.55, 0.04, 0.12);
				{ const Color dark{ 0.02, 0.014, 0.01 }; Lump b; b.at = { 9.7, r.range(-3, 3), 36 }; b.half = { 1.0, 2.6, 3.6 }; b.square = 2.4; b.rough = 0.1; b.fine = 1; lump(b, &dark); wood({ 9.2, b.at.y, 36 }, { 1.2, 3.9, 5.0 }, 2.3, 0, 0, 0.12); }      // a knot-hole
				for (int k = 0; k < 9; ++k) { const double a = 2 * Pi * k / 9 + jit(0.2); splinter({ 7.6 * std::cos(a), 10.2 * std::sin(a), 42 }, V3{ 0.25 * std::cos(a), 0.25 * std::sin(a), 1 }.unit(), r.range(1.8, 4.0)); }
				const double side = r.chance(0.5) ? 1 : -1;
				for (int k = 0; k < 3; ++k) mushroom({ 6.6 - 2.4 * k, side * (10.4 + 0.5 * k), 31.0 + 3.8 * k }, V3{ 0.35, side, 0.15 }.unit(), 3.6 - 0.5 * k);
				for (const double s : { -1.0, 1.0 })
				{
					const double y = s * 17.0;
					on(Limb::ArmL, s); wood({ 0, y, 42.6 }, { 4.8, 4.4, 4.4 }, 2.5, 0.75); stem({ { 0, y, 42 }, { 0.3, y + s * 0.9, 37 }, { 0, y + s * 0.8, Elbow } }, { 3.4, 2.7, 2.9 }, m, nullptr, 0.2); wood({ -0.4, y + s * 0.8, Elbow }, { 3.3, 3.1, 2.9 }, 2.2, 0.2);
					stem({ { -0.6, y + s * 1.6, 33.5 }, { -2.4, y + s * 4.0, 35.6 }, { -2.8, y + s * 5.4, 38.4 } }, { 1.1, 0.7, 0.25 }, m);
					on(Limb::ForeL, s); stem({ { 0, y + s * 0.8, Elbow }, { 0.3, y + s * 1.0, 26.5 }, { 0, y + s * 0.8, 21.6 } }, { 2.7, 2.4, 2.8 }, m, nullptr, 0.1);
					on(Limb::HandL, s); wood({ 0.3, y + s * 0.8, 20.2 }, { 3.0, 3.2, 2.6 }, 2.4);
					for (int k = 0; k < 4; ++k) { const double t = (k - 1.5) * 1.5; stem({ { 0.4, y + s * 0.8 + 0.7 * t, 19.6 }, { 1.4 + 0.3 * k, y + s * 0.8 + t, 16.2 }, { 3.0, y + s * 0.8 + 1.4 * t, 12.6 + 0.5 * std::fabs(t) } }, { 1.5, 1.1, 0.35 }, m); }
				}
				limb = Limb::Head;
				wood({ 0, 0, 46 }, { 6.4, 7.6, 5.0 }, 3.0, 0.2);
				wood({ 0.2, 0, 58 }, { 12.6, 14.8, 12.6 }, 3.1, 0.6, 0.05, 0.13);
				for (const double s : { -1.0, 1.0 }) { on(Limb::BrowL, s); wood({ 12.0, s * 6.8, 64.0 }, { 2.6, 5.4, 1.9 }, 3, 0.4, 0, 0.12, turned(0, 0, s * 0.30)); }            // a mischievous frown
				limb = Limb::Head;
				stem({ { 11.6, 0, 59.5 }, { 14.6, 0.3, 57.4 }, { 18.2, 0.9, 57.8 } }, { 2.5, 1.9, 0.8 }, m);                                              // a twig for a nose
				for (int k = 0; k < 8; ++k) { const double a = 2 * Pi * k / 8 + jit(0.25); splinter({ 8.0 * std::cos(a), 9.8 * std::sin(a), 67.5 }, V3{ 0.3 * std::cos(a), 0.3 * std::sin(a), 1 }.unit(), r.range(1.6, 4.4)); }
				for (const double s : { -1.0, 1.0 })
				{
					const double w = r.range(0.85, 1.1);
					stem({ { -1, s * 7, 66 }, { -2, s * 9.6 * w, 72 }, { -1.4, s * 13 * w, 77 * std::min(w, 1.0) }, { -2, s * 13.6 * w, 82 * std::min(w, 1.0) } }, { 1.8, 1.2, 0.8, 0.25 }, m); stem({ { -2, s * 9.6 * w, 72 }, { 1.2, s * 10.2 * w, 75.6 }, { 1.8, s * 9.6 * w, 79 } }, { 0.9, 0.6, 0.22 }, m);
				}
				mushroom({ -5.5, side * 6.5, 68.5 }, V3{ -0.15, side * 0.3, 1 }.unit(), 3.2);
				mouth(51.4, 5.4, 0.95, 11.8, 1.2, m, 8, false);
				for (int k = 0; k < 5; ++k) { const double y = -4.2 + 2.1 * k; Lump b; b.m = m; b.at = { frontAt(y, 52, 2.0, 12) + 0.1, y, 51.9 + 0.055 * y * y + (k % 2 ? 0.5 : -0.5) }; b.half = { 0.5, 0.62, 0.95 }; b.taper = k % 2 ? 0 : 0.8; b.square = 6; b.grain = 2; b.broken = 1; if (k % 2) b.turn = turned(0, Pi); lump(b); }      // teeth of splinters
				// Shelves of fungus up its back, bark that comes off, moss hanging from its arms and brow.
				for (int k = 0; k < 5; ++k) { const double z = 53 + 3.6 * k; const Color shelf{ 0.46, 0.30 + 0.05 * jit(1), 0.14, Made::Fungus }, edge{ 0.62, 0.52, 0.36, Made::Fungus }; Lump b; b.at = { -12.0 + 0.25 * std::fabs(k - 2.0), side * (3.0 - 1.6 * k), z }; b.half = { 2.8, 3.5 - 0.35 * k, 0.75 }; b.square = 2.5; b.fine = 1; b.rough = 0.06; lump(b, &shelf); b.at.z -= 0.55; b.at.x += 0.3; b.half.z = 0.4; lump(b, &edge); }
				for (int p = 0; p < 2; ++p)
				{
					limb = p ? Limb::Chest : Limb::Head;
					for (int k = 0; k < 10; ++k) { const double a = 0.9 + (2 * Pi - 1.8) * (k + 0.5) / 10, z = p ? r.range(32, 42) : r.range(51, 66); Lump b; b.m = m; const double x = p ? 10.6 : 12.4, y = p ? 13.4 : 14.8; b.at = { x * std::cos(a), y * std::sin(a), z }; b.half = { 0.55, r.range(1.6, 2.6), r.range(2.6, 4.2) }; b.turn = turned(std::atan2(std::sin(a) / y, std::cos(a) / x), -0.12 + jit(0.08), jit(0.1)); b.square = 7; b.grain = 2; b.rough = 0.12; b.fine = 1; b.shade = 0.8; b.moss = 0.4 * r.unit(); lump(b); }
				}
				const Color moss{ 0.075, 0.105, 0.024, Made::Moss };
				const auto hang = [&](V3 at, int n, double wide, double len) { if (coarse) n /= 2; for (int k = 0; k < n; ++k) leaf(at + V3{ jit(1.0), jit(wide), jit(0.4) }, V3{ jit(0.18), jit(0.18), -1 }.unit(), V3{ 1, jit(0.7), 0.1 }.unit(), len * r.range(0.6, 1.3), { moss.r * r.range(0.8, 1.2), moss.g * r.range(0.8, 1.2), moss.b, moss.made }); };
				for (const double s : { -1.0, 1.0 }) { on(Limb::ArmL, s); hang({ 1.5, s * 18.4, 40.4 }, 10, 2.6, 4.6); on(Limb::ForeL, s); hang({ 0, s * 17.8, 26.4 }, 7, 1.4, 4.0); }
				limb = Limb::Pelvis; hang({ 9.4, 0, 24.6 }, 14, 7.0, 4.2);
				limb = Limb::Head; hang({ 11.6, 0, 49.0 }, 16, 5.0, 4.6);
				eyes(11.9, 6.2, 59.2, 1.9, 2.0, { 0.78, 1.0, 0.24 }, 0.25, true);
			}

			/** A cloth rolled round the neck, with a corner that hangs down before the chest in folds, and a knot behind. */
			void neckerchief(double front, const Color& cloth)
			{
				const auto unit01 = [](double x) { return std::min(1.0, std::max(0.0, x)); };
				std::vector<V3> at; std::vector<double> wide;
				const int n = coarse ? 10 : 22;
				for (int k = 0; k <= n; ++k) { const double a = 2 * Pi * k / n; at.push_back({ 9.7 * std::cos(a), 11.5 * std::sin(a), 46.0 + 0.5 * std::cos(a) + 0.2 * std::sin(7 * a) }); wide.push_back(1.45 + 0.16 * std::sin(5 * a)); }
				stem(at, wide, Pine, &cloth);
				const int across = coarse ? 6 : 16, down = coarse ? 4 : 11;
				const auto place = [&](double u, double t)
				{
					const double w = 9.4 * (1 - t) + 0.5, hang = unit01(t / 0.22), a = 0.78 * u;
					const double fold = 0.55 * std::sin(Pi * unit01(1.6 * t)) * std::cos(2.5 * Pi * u + 0.6) + 0.5 * t * (1 - u * u);
					const V3 top{ 10.4 * std::cos(a), 12.2 * std::sin(a), 46.2 };
					const V3 low{ front + 0.7 + fold, w * u + 0.5 * t * t, 46.2 - 12.4 * t - 0.6 * (1 - std::fabs(u)) * std::sin(Pi * t) };
					const double q = hang * hang * (3 - 2 * hang);
					return V3{ top.x + (low.x - top.x) * q, top.y + (low.y - top.y) * hang, low.z };
				};
				Mesh& m = paint();
				const V3 joint = body.joint[(int)limb];
				for (const double e : { 1.0, -1.0 })
				{
					const uint32_t first = (uint32_t)m.vertices.size();
					for (int i = 0; i <= down; ++i)
						for (int k = 0; k <= across; ++k)
						{
							const double t = i / (double)down, u = 2.0 * k / across - 1, h = 0.02;
							const V3 side = (place(u + h, t) - place(u - h, t)).unit(), along = (place(u, t + h) - place(u, t - h)).unit(), n1 = side.cross(along * -1.0).unit() * e;
							const V3 q = place(u, t) + n1 * (e > 0 ? 0.0 : 0.35) - joint;
							const double hem = std::fabs(u) > 0.86 || i == down ? 1.45 : 1.0, crease = 0.80 + 0.20 * std::cos(2.5 * Pi * u + 0.6), c = hem * crease * (e > 0 ? 1.0 : 0.6);
							put(m, q, n1, side, along, q.y / PaintTile, q.z / PaintTile, byteOf(std::min(1.0, cloth.r * c)), byteOf(cloth.g * c), byteOf(cloth.b * c), squareOf(cloth));
						}
					for (int i = 0; i < down; ++i)
						for (int k = 0; k < across; ++k)
						{
							const uint32_t a = first + (uint32_t)(i * (across + 1) + k), b = a + 1, c = a + (uint32_t)across + 1, d = c + 1;
							const Vertex& v = m.vertices[a], & w = m.vertices[d];
							const V3 way{ (double)v.nx + w.nx, (double)v.ny + w.ny, (double)v.nz + w.nz };
							face(m, a, b, d, way); face(m, a, d, c, way);
						}
				}
				// The knot, and the two ends of it.
				const auto bit = [&](V3 where, V3 half, double square, Turn t, double taper) { Lump b; b.at = where; b.half = half; b.square = square; b.turn = t; b.rough = 0.02; b.fine = coarse ? 0 : 1; b.taper = taper; lump(b, &cloth); };
				bit({ -11.4, 0, 45.6 }, { 1.3, 1.7, 1.5 }, 2.8, Turn(), 0);
				for (const double e : { -1.0, 1.0 }) bit({ -12.0, 2.0 * e, 42.6 }, { 0.4, 1.3, 2.9 }, 4, turned(0, 0.10, -0.42 * e), -0.35);
			}
			/** What a worker wears and carries: a belt with a pouch, a red cloth round its neck, and its tool. */
			void workerThings(GolemTool tool)
			{
				const Color leather{ 0.150, 0.075, 0.032, Made::Leather }, brass{ 0.62, 0.42, 0.12, Made::Brass }, cloth{ 0.47, 0.055, 0.035, Made::Cloth }, steel{ 0.25, 0.26, 0.28, Made::Steel }, bright{ 0.52, 0.53, 0.55, Made::Steel }, haft{ 0.36, 0.21, 0.095, Made::Wood }, wrap{ 0.09, 0.06, 0.04, Made::Leather };
				const auto part = [&](V3 at, V3 half, const Color& c, double square = 9, Turn t = Turn(), int fine = 0, double taper = 0) { Lump b; b.at = at; b.half = half; b.square = square; b.turn = t; b.rough = 0.02; b.fine = fine; b.taper = taper; lump(b, &c); };
				const auto ring = [&](double x, double y, double z, double high, double thick, const Color& c, int n)
				{
					for (int k = 0; k < n; ++k)
					{
						const double a = 2 * Pi * (k + 0.5) / n; const V3 out = V3{ std::cos(a) / x, std::sin(a) / y, 0 }.unit();
						const double wide = Pi * std::sqrt(0.5 * (x * x + y * y)) / n * 1.16; Turn t; t.x = out; t.y = { -out.y, out.x, 0 };
						part({ x * std::cos(a), y * std::sin(a), z + 0.25 * std::sin(5 * a) }, { thick, wide, high }, c, 10, t);
					}
				};
				double x = 0, y = 0;                                                  // the belt goes round what is there
				limb = Limb::Pelvis;
				for (const Vertex& v : skin().vertices) if (const double z = v.z + body.joint[(int)limb].z; z > 22.5 && z < 29) { x = std::max(x, (double)std::fabs(v.x)); y = std::max(y, (double)std::fabs(v.y)); }
				x = std::min(12.5, x + 0.3); y = std::min(15.5, y + 0.3);
				ring(x, y, 26.2, 1.7, 0.7, leather, 20);
				part({ x + 0.7, 0, 26.2 }, { 0.6, 2.3, 2.1 }, brass, 8); part({ x + 1.1, 0, 26.2 }, { 0.5, 1.3, 1.1 }, leather, 8);
				part({ 3.0, -(y + 1.2), 23.6 }, { 3.2, 1.8, 3.2 }, leather, 5, Turn(), 1); part({ 3.0, -(y + 2.2), 25.2 }, { 3.4, 1.2, 1.7 }, wrap, 6); part({ 3.0, -(y + 3.4), 24.2 }, { 0.6, 0.4, 0.6 }, brass, 3);
				limb = Limb::Chest;
				double front = 0; for (const Mesh* on : { &skin(), &paint() }) for (const Vertex& v : on->vertices) if (const double z = v.z + body.joint[(int)limb].z; z > 34 && z < 45 && std::fabs(v.y) < 8 * (z - 32) / 13) front = std::max(front, (double)v.x);
				neckerchief(front, cloth);
				// The tool, in its right hand.
				limb = Limb::HandR;
				Mesh kept; std::swap(kept, paint());
				const V3 o = body.joint[(int)limb];
				const auto rod = [&](double from, double to, double r0, double r1, const Color& c) { stem({ o + V3{ from, 0, 0 }, o + V3{ 0.5 * (from + to), 0, 0.12 }, o + V3{ to, 0, 0 } }, { r0, 0.5 * (r0 + r1), r1 }, Pine, &c); };
				if (tool == GolemTool::Hammer)
				{
					rod(-7.5, 24, 1.15, 0.95, haft); rod(-7.9, 1.5, 1.32, 1.28, wrap);
					part(o + V3{ 22.8, 0, -0.6 }, { 2.7, 2.7, 6.0 }, steel, 7); part(o + V3{ 22.8, 0, -7.0 }, { 3.0, 3.0, 0.9 }, bright, 8); part(o + V3{ 22.8, 0, 5.8 }, { 2.9, 2.9, 0.8 }, bright, 8); part(o + V3{ 25.4, 0, 0 }, { 0.6, 1.2, 1.3 }, haft, 6);
				}
				else if (tool == GolemTool::Pickaxe)
				{
					rod(-9.5, 27, 1.15, 1.0, haft); rod(-9.9, 0.5, 1.3, 1.26, wrap);
					part(o + V3{ 26.0, 0, 0 }, { 2.0, 1.9, 2.4 }, steel, 6);
					stem({ o + V3{ 26.4, 0, -1.0 }, o + V3{ 25.8, 0, -7.0 }, o + V3{ 23.6, 0, -12.0 }, o + V3{ 20.4, 0, -15.6 } }, { 1.7, 1.45, 1.05, 0.2 }, Pine, &steel);
					stem({ o + V3{ 26.4, 0, 1.0 }, o + V3{ 25.9, 0, 6.0 }, o + V3{ 24.0, 0, 11.0 } }, { 1.7, 1.45, 1.2 }, Pine, &steel); part(o + V3{ 23.6, 0, 11.6 }, { 0.8, 2.6, 1.6 }, bright, 9, turned(0, 0.4));
				}
				else
				{
					rod(-9.5, 26, 1.15, 1.0, haft); rod(-9.9, 0.5, 1.3, 1.26, wrap);
					part(o + V3{ 23.6, 0, 0.4 }, { 2.5, 1.45, 2.5 }, steel, 7);
					// The blade: thin towards its edge, and longer there.
					{
						const V3 at = o - body.joint[(int)limb];
						const int n = 9;
						for (const double e : { -1.0, 1.0 })
						{
							const uint32_t first = (uint32_t)paint().vertices.size();
							for (int k = 0; k <= n; ++k)
							{
								const double t = k / (double)n, z = -1.4 - 8.0 * t, thick = 1.25 * (1 - t) + 0.05, x0 = 21.4 - 2.6 * t * t - 0.4 * t, x1 = 25.6 + 1.7 * t * t;
								const Color& c = t > 0.8 ? bright : steel;
								for (int q = 0; q <= 4; ++q) { const double u = q / 4.0; const V3 a{ x0 + (x1 - x0) * u, e * thick * (1 - 0.25 * std::pow(2 * u - 1, 2.0)), z - (t > 0.9 ? 0.9 * (1 - std::pow(2 * u - 1, 2.0)) : 0) }; put(paint(), at + a, V3{ 0, e, -0.12 }.unit(), V3{ 1, 0, 0 }, V3{ 0, 0, 1 }, a.x / PaintTile, a.z / PaintTile, byteOf(c.r), byteOf(c.g), byteOf(c.b), squareOf(c)); }
							}
							for (int k = 0; k < n; ++k) for (int q = 0; q < 4; ++q) { const uint32_t a = first + (uint32_t)(k * 5 + q); face(paint(), a, a + 1, a + 6, V3{ 0, e, 0 }); face(paint(), a, a + 6, a + 5, V3{ 0, e, 0 }); }
						}
						part(o + V3{ 21.0, 0, -5 }, { 0.5, 0.5, 3.6 }, steel, 6, turned(0, 0.26)); part(o + V3{ 26.2, 0, -5 }, { 0.5, 0.5, 3.6 }, steel, 6, turned(0, -0.20));
					}
				}
				body.tool = std::move(paint());
				std::swap(kept, paint());
			}
		};
	}

	void makeGolem(Stock stock, uint64_t salt, const Joints& joints, GolemBody& out, bool worker, bool far)
	{
		out = GolemBody();
		const double arm = stock == Stock::Sandstone ? 19.3 : 17.9;
		const auto pair = [&](Limb left, double x, double y, double z) { out.joint[(int)left] = { x, -y, z }; out.joint[(int)left + 1] = { x, y, z }; };
		out.joint[(int)Limb::Pelvis] = { 0, 0, 22 };
		out.joint[(int)Limb::Chest] = { 0, 0, 28.6 };
		out.joint[(int)Limb::Head] = { 0, 0, 47 };
		pair(Limb::BrowL, 11, 6.7, stock == Stock::Slate || stock == Stock::ClayTile ? 61 : stock == Stock::GreyStone ? 62 : stock == Stock::Timber ? 66 : 64.5);
		pair(Limb::ArmL, 0, arm, 43);
		pair(Limb::ForeL, 0, arm, Sculptor::Elbow);
		pair(Limb::HandL, 0, arm, Sculptor::Wrist);
		pair(Limb::ThighL, 0, 6.8, 22);
		pair(Limb::ShinL, 0, 6.8, Sculptor::Knee);
		pair(Limb::FootL, 0, 6.8, 5.2);
		Sculptor s(out, joints, hashOf(salt, 911, (uint64_t)stock), far, worker);
		switch (stock)
		{
		case Stock::Sandstone: s.sandstoneGolem(); break;
		case Stock::FieldStone: s.fieldStoneGolem(); break;
		case Stock::GreyStone: s.greyStoneGolem(); break;
		case Stock::Slate: s.slateGolem(); break;
		case Stock::ClayTile: s.clayTileGolem(); break;
		case Stock::Plaster: s.plasterGolem(); break;
		case Stock::Timber: s.timberGolem(); break;
		case Stock::RottenWood: s.rottenGolem(); break;
		default: s.brickGolem(stock);
		}
		if (worker) s.workerThings(toolOf(stock));
		s.shade();
		for (int p = 0; p < NumLimbs; ++p)
			for (const Mesh* m : { &out.skin[p], &out.paint[p] })
				for (const Vertex& v : m->vertices) out.tall = std::max(out.tall, v.z + out.joint[p].z);
	}
}
