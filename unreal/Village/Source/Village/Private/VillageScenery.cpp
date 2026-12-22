#include "VillageScenery.h"

#include <algorithm>

namespace village
{
	namespace
	{
		constexpr double Pi = 3.14159265358979323846;
		uint8_t byteOf(double v) { return (uint8_t)std::lround(std::min(1.0, std::max(0.0, v)) * 255); }
		struct Color { double r, g, b; };

		/** Adds a triangle so that it is seen from the side its normal points to. */
		void face(Mesh& m, uint32_t a, uint32_t b, uint32_t c, V3 n)
		{
			const auto at = [&](uint32_t i) { const Vertex& v = m.vertices[i]; return V3{ v.x, v.y, v.z }; };
			const bool turn = (at(b) - at(a)).cross(at(c) - at(a)).dot(n) > 0;
			m.indices.push_back(a);
			m.indices.push_back(turn ? c : b);
			m.indices.push_back(turn ? b : c);
		}
		uint32_t put(Mesh& m, V3 p, V3 n, V3 a, V3 b, double s, double t, uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3)
		{
			Vertex v;
			v.x = (float)p.x; v.y = (float)p.y; v.z = (float)p.z;
			v.nx = (float)n.x; v.ny = (float)n.y; v.nz = (float)n.z;
			v.ax = (float)a.x; v.ay = (float)a.y; v.az = (float)a.z;
			v.bx = (float)b.x; v.by = (float)b.y; v.bz = (float)b.z;
			v.s = (float)s; v.t = (float)t;
			v.material = c0; v.light = c1; v.broken = c2; v.spare = c3;
			m.vertices.push_back(v);
			return (uint32_t)m.vertices.size() - 1;
		}

		/** A tapered tube from a to b.  `turns`: how often the texture goes round. */
		void tube(Mesh& m, V3 a, V3 b, double ra, double rb, int sides, Material bark, double turn)
		{
			const V3 way = (b - a).unit(), x = way.cross(std::fabs(way.z) > 0.9 ? V3{ 1, 0, 0 } : V3{ 0, 0, 1 }).unit(), y = way.cross(x);
			const double tile = stuffOf(bark).tile, round = std::max(0.12, 2 * Pi * ra / tile);
			const uint32_t first = (uint32_t)m.vertices.size();
			for (int k = 0; k <= sides; ++k)
			{
				const double f = (double)k / sides, w = 2 * Pi * f;
				const V3 n = x * std::cos(w) + y * std::sin(w), along = y * std::cos(w) - x * std::sin(w);
				for (int e = 0; e < 2; ++e)
				{
					const V3 p = e ? b + n * rb : a + n * ra;
					// The bark's furrows run along the branch: the texture's x does, as the grain of wood lies.
					put(m, p, n, way, along, (e ? (b - a).length() : 0) / tile + turn, f * round + turn, (uint8_t)bark, 235, 0, 0);
				}
			}
			for (int k = 0; k < sides; ++k)
			{
				const uint32_t i = first + 2 * k;
				const double w = 2 * Pi * (k + 0.5) / sides;
				const V3 n = x * std::cos(w) + y * std::sin(w);
				face(m, i, i + 1, i + 2, n);
				face(m, i + 2, i + 1, i + 3, n);
			}
		}

		void leaf(Mesh& m, V3 p, V3 way, V3 up, double size, Color c, double sway)
		{
			const V3 side = way.cross(up).unit(), n = (up + V3{ 0, 0, 0.8 }).unit();
			const auto one = [&](V3 q, double shade) { return put(m, q, n, way, side, 0, 0, byteOf(c.r * shade), byteOf(c.g * shade), byteOf(c.b * shade), byteOf(sway)); };
			const uint32_t a = one(p, 0.7), b = one(p + way * (0.55 * size) + side * (0.34 * size), 1), d = one(p + way * size, 1.1), e = one(p + way * (0.55 * size) - side * (0.34 * size), 1);
			face(m, a, b, d, up);
			face(m, a, d, e, up);
		}

		void branch(Mesh& wood, Mesh& leaves, V3 from, V3 way, double length, double radius, int depth, bool leafy, bool plain, Color color, Random& r)
		{
			const int parts = depth == 0 ? 4 : depth == 1 ? 3 : 2;
			V3 p = from, w = way;
			double rad = radius;
			for (int k = 0; k < parts; ++k)
			{
				const double bend = depth == 0 ? 0.16 : 0.34;
				w = (w + V3{ r.range(-bend, bend), r.range(-bend, bend), depth == 0 ? 0.08 : r.range(-0.12, 0.26) }).unit();
				const V3 q = p + w * (length / parts);
				const double next = radius * (1 - 0.72 * (k + 1.0) / parts);
				tube(wood, p, q, rad, next, depth == 0 ? 8 : depth == 1 ? 5 : 3, RottenWood, r.unit());
				if (depth < (plain ? 1 : 2))
				{
					const int count = depth == 0 ? (k == 0 ? 0 : 3) : 2;
					for (int c = 0; c < count; ++c)
					{
						const double a = r.range(0, 2 * Pi), lift = r.range(0.25, 0.9);
						const V3 x = w.cross(V3{ 0.3, 0.1, 1 }).unit(), y = w.cross(x);
						const V3 out = (x * std::cos(a) + y * std::sin(a) + w * lift).unit();
						const double f = r.unit();
						branch(wood, leaves, p + (q - p) * f, out, length * r.range(0.32, 0.55), (rad + (next - rad) * f) * 0.55, depth + 1, leafy, plain, color, r);
					}
				}
				if (leafy && depth > 0)
					for (int c = 0; c < (plain ? 7 : depth == 1 ? 3 : 5); ++c)
					{
						const V3 out = V3{ r.range(-1, 1), r.range(-1, 1), r.range(-0.6, 0.7) }.unit();
						const double shade = r.range(0.65, 1.15);
						leaf(leaves, p + (q - p) * r.unit(), out, V3{ r.range(-0.7, 0.7), r.range(-0.7, 0.7), 1 }.unit(), r.range(15, 30) * (plain ? 2.2 : 1.0), { color.r * shade, color.g * shade, color.b * shade }, 0.5);
					}
				p = q;
				rad = next;
			}
		}

		void tuft(Mesh& m, V3 p, V3 ground, double size, Color c, int blades, Random& r)
		{
			for (int k = 0; k < blades; ++k)
			{
				const double a = r.range(0, 2 * Pi), lean = r.range(0.12, 0.65), h = size * r.range(0.6, 1.15), wide = r.range(0.35, 0.8) * (0.4 + size / 40);
				const V3 out{ std::cos(a), std::sin(a), 0 }, side{ -out.y, out.x, 0 }, foot = p + out * r.range(0, 11);
				const double shade = r.range(0.75, 1.2);
				const V3 n = (ground + out * 0.25).unit();
				const auto one = [&](V3 q, double s, double sway) { return put(m, q, n, side, out, 0, 0, byteOf(c.r * s * shade), byteOf(c.g * s * shade), byteOf(c.b * s * shade), byteOf(sway)); };
				const uint32_t i = one(foot - side * wide - V3{ 0, 0, 3 }, 0.45, 0), j = one(foot + side * wide - V3{ 0, 0, 3 }, 0.45, 0), t = one(foot + out * (h * lean) + V3{ 0, 0, h }, 1.1, 0.35);
				face(m, i, j, t, out);
			}
		}

		void box(Mesh& m, V3 low, V3 high, Color c, double metal, double taperX = 1, double taperY = 1)
		{
			// The upper end (Z) may be smaller than the lower one.
			const V3 mid = (low + high) * 0.5, half = (high - low) * 0.5;
			const auto corner = [&](int i) { const double tx = i & 4 ? taperX : 1, ty = i & 4 ? taperY : 1; return V3{ mid.x + (i & 1 ? 1 : -1) * half.x * tx, mid.y + (i & 2 ? 1 : -1) * half.y * ty, i & 4 ? high.z : low.z }; };
			static const int sides[6][4] = { { 0, 2, 4, 6 }, { 1, 3, 5, 7 }, { 0, 1, 4, 5 }, { 2, 3, 6, 7 }, { 0, 1, 2, 3 }, { 4, 5, 6, 7 } };
			for (const int* s : sides)
			{
				const V3 a = corner(s[0]), b = corner(s[1]), d = corner(s[2]), e = corner(s[3]);
				V3 n = (b - a).cross(d - a).unit();
				if (n.dot((a + b + d + e) * 0.25 - mid) < 0) n = n * -1;
				uint32_t i[4];
				const V3 p[4] = { a, b, d, e };
				for (int k = 0; k < 4; ++k) i[k] = put(m, p[k], n, (b - a).unit(), (d - a).unit(), 0, 0, byteOf(c.r), byteOf(c.g), byteOf(c.b), byteOf(metal));
				face(m, i[0], i[1], i[2], n);
				face(m, i[2], i[1], i[3], n);
			}
		}
		/** A bar from a to b with a rectangular section that changes from one end to the other. */
		void bar(Mesh& m, V3 a, V3 b, V3 side, double wa, double ha, double wb, double hb, Color c, double metal)
		{
			const V3 way = (b - a).unit(), s = (side - way * side.dot(way)).unit(), u = way.cross(s);
			V3 p[8];
			for (int k = 0; k < 8; ++k)
			{
				const bool end = k & 4;
				p[k] = (end ? b : a) + s * ((k & 1 ? 1 : -1) * (end ? wb : wa)) + u * ((k & 2 ? 1 : -1) * (end ? hb : ha));
			}
			const V3 mid = (a + b) * 0.5;
			static const int sides[6][4] = { { 0, 2, 4, 6 }, { 1, 3, 5, 7 }, { 0, 1, 4, 5 }, { 2, 3, 6, 7 }, { 0, 1, 2, 3 }, { 4, 5, 6, 7 } };
			for (const int* q : sides)
			{
				V3 n = (p[q[1]] - p[q[0]]).cross(p[q[2]] - p[q[0]]);
				if (n.length() < 1e-6) n = (p[q[3]] - p[q[1]]).cross(p[q[3]] - p[q[2]]);
				n = n.unit();
				if (n.dot((p[q[0]] + p[q[3]]) * 0.5 - mid) < 0) n = n * -1;
				uint32_t i[4];
				for (int k = 0; k < 4; ++k) i[k] = put(m, p[q[k]], n, way, s, 0, 0, byteOf(c.r), byteOf(c.g), byteOf(c.b), byteOf(metal));
				face(m, i[0], i[1], i[2], n);
				face(m, i[2], i[1], i[3], n);
			}
		}
	}

	V3 makeGround(const Plan& plan, int x0, int y0, int step, Mesh& ground, Mesh& wood, Mesh& leaves, Mesh& grass)
	{
		constexpr int N = Plan::Nodes;
		constexpr double S = Plan::Spacing;
		const auto high = [&](int i, int j) { return (double)plan.height[(size_t)std::min(N - 1, std::max(0, j)) * N + std::min(N - 1, std::max(0, i))]; };
		const V3 origin{ (x0 + 0.5 * step) * S - Plan::Half, (y0 + 0.5 * step) * S - Plan::Half, high(x0 + step / 2, y0 + step / 2) };
		for (int j = 0; j <= step; ++j)
			for (int i = 0; i <= step; ++i)
			{
				const int a = x0 + i, b = y0 + j;
				const V3 p{ a * S - Plan::Half, b * S - Plan::Half, high(a, b) };
				const V3 n = V3{ high(a - 1, b) - high(a + 1, b), high(a, b - 1) - high(a, b + 1), 2 * S }.unit();
				const V3 tx = V3{ n.z, 0, -n.x }.unit();
				const auto& c = plan.cover[(size_t)b * N + a];
				put(ground, p - origin, n, tx, n.cross(tx), p.x / 100, p.y / 100, c[0], c[1], c[2], c[3]);
			}
		for (int j = 0; j < step; ++j)
			for (int i = 0; i < step; ++i)
			{
				// Cut along the same diagonal as Plan::groundAt, so things stand on the ground that is seen.
				const uint32_t a = (uint32_t)(j * (step + 1) + i), b = a + 1, c = a + step + 1, d = c + 1;
				face(ground, a, b, c, { 0, 0, 1 });
				face(ground, b, d, c, { 0, 0, 1 });
			}

		// Trees and bushes that stand here.
		const V3 low{ x0 * S - Plan::Half, y0 * S - Plan::Half, 0 };
		static const Color autumn[4] = { { 0.33, 0.24, 0.07 }, { 0.30, 0.16, 0.05 }, { 0.22, 0.22, 0.08 }, { 0.36, 0.29, 0.11 } };
		for (const Plant& t : plan.plants)
		{
			if (t.at.x < low.x || t.at.y < low.y || t.at.x >= low.x + step * S || t.at.y >= low.y + step * S) continue;
			Random r(hashOf(plan.seed, 120, t.salt));
			const V3 at = t.at - origin - V3{ 0, 0, 12 };
			const Color c = autumn[r.pick(4)];
			if (t.type == PlantType::Bush)
			{
				for (int k = 0, n = 5 + r.pick(4); k < n; ++k)
				{
					const double a = r.range(0, 2 * Pi);
					branch(wood, leaves, at + V3{ r.range(-9, 9), r.range(-9, 9), 0 }, V3{ std::cos(a) * r.range(0.2, 0.9), std::sin(a) * r.range(0.2, 0.9), 1 }.unit(), t.height * r.range(0.6, 1.05), r.range(0.8, 1.6), 1, r.chance(0.8), false, c, r);
				}
				continue;
			}
			const double lean = r.range(0, 0.22), a = r.range(0, 2 * Pi);
			double near = 1e9;                                            // far from every house a tree has fewer twigs and larger leaves
			for (const Building& b : plan.buildings) near = std::min(near, (b.middle - V2{ t.at.x, t.at.y }).length());
			const bool plain = near > 2300;
			branch(wood, leaves, at, V3{ lean * std::cos(a), lean * std::sin(a), 1 }.unit(), t.height * 0.86, 0.02 * t.height + 2, 0, t.type == PlantType::Tree, plain, c, r);
		}

		// Grass: thick beside the lanes and houses, where one walks; farther off fewer and larger tufts do.
		Random r(hashOf(plan.seed, 130, (uint64_t)x0, (uint64_t)y0));
		for (int j = 0; j < step; ++j)
			for (int i = 0; i < step; ++i)
			{
				const auto& c = plan.cover[(size_t)(y0 + j) * N + x0 + i];
				const double much = c[2] / 255.0, soil = std::max(0.0, 1 - (c[0] + c[1] + c[2] + c[3]) / 255.0);
				const V2 mid{ low.x + (i + 0.5) * S, low.y + (j + 0.5) * S };
				double half = 0;
				const double lane = plan.distanceToLane(mid, &half) - half;
				const bool wall = c[0] < 120 && plan.insideBuilding(mid, 120), near = lane < 1100 || wall || plan.insideBuilding(mid, 700);
				double want = (near ? 4.2 : 1.15) * much + (near ? 0.9 : 0.25) * soil;
				if (wall) want = std::max(want, 3.0);
				if (c[0] > 90) want = 0.12;                          // between the cobbles, here and there
				for (int k = 0, most = (int)want + r.chance(want - (int)want); k < most; ++k)
				{
					const V2 p{ mid.x + r.range(-0.5, 0.5) * S, mid.y + r.range(-0.5, 0.5) * S };
					if (plan.insideBuilding(p, 4)) continue;
					const double patch = 0.5 + 0.5 * noise(plan.seed + 77, p.x / 700, p.y / 700), dry = std::min(1.0, std::max(0.0, 0.6 + 0.8 * noise(plan.seed + 78, p.x / 2600, p.y / 2600) + r.range(-0.2, 0.2)));
					const Color green{ 0.120, 0.135, 0.040 }, straw{ 0.33, 0.265, 0.125 };
					const Color mixed{ green.r + (straw.r - green.r) * dry, green.g + (straw.g - green.g) * dry, green.b + (straw.b - green.b) * dry };
					const int a = std::min(N - 2, x0 + i), b = std::min(N - 2, y0 + j);
					const V3 n = V3{ high(a, b) - high(a + 1, b), high(a, b) - high(a, b + 1), S }.unit();
					tuft(grass, V3{ p.x, p.y, plan.groundAt(p) } - origin, n, (c[0] > 90 ? 9 : 13 + 21 * patch) * r.range(0.8, 1.3) * (near ? 1.0 : 1.25), mixed, near ? 7 : 6, r);
				}
			}
		return origin;
	}

	void makeCountry(const Plan& plan, Mesh& out)
	{
		static const double rings[] = { Plan::Half - 120, Plan::Half + 100, Plan::Half + 350, Plan::Half + 750, Plan::Half + 1400, Plan::Half + 4000, Plan::Half + 9000, Plan::Half + 19000, Plan::Half + 40000, Plan::Half + 90000 };
		constexpr int Side = 128, Round = 4 * Side, Count = sizeof(rings) / sizeof(rings[0]);
		const auto place = [&](int k, int ring)
		{
			const double f = 2.0 * (k % Side) / Side - 1, d = rings[ring];
			switch ((k / Side) % 4) { case 0: return V2{ f * d, -d }; case 1: return V2{ d, f * d }; case 2: return V2{ -f * d, d }; default: return V2{ -d, -f * d }; }
		};
		const auto high = [&](V2 p, int ring) { return plan.groundAt(p) - (ring == 0 ? 45.0 : 0.0); };
		for (int ring = 0; ring < Count; ++ring)
			for (int k = 0; k < Round; ++k)
			{
				const V2 p = place(k, ring);
				const double e = ring < 4 ? 100 : 0.02 * rings[ring];
				const V3 n = V3{ high({ p.x - e, p.y }, 1) - high({ p.x + e, p.y }, 1), high({ p.x, p.y - e }, 1) - high({ p.x, p.y + e }, 1), 2 * e }.unit();
				const V3 tx = V3{ n.z, 0, -n.x }.unit();
				// Near the map its own patches of bare soil go on; farther out they are too small to see.
				const double fine = plan.wildGrass(p), far = 0.80 + 0.12 * fractal(plan.seed + 63, p.x / 5200, p.y / 5200, 2), f = std::min(1.0, ring / 5.0);
				const double grass = fine + (far - fine) * f, rock = Plan::bareRock(std::sqrt(std::max(0.0, 1 - n.z * n.z)) / n.z);
				double trail = 0;
				for (const Lane& l : plan.lanes)
					if (l.mainLane)
					{
						const V2 end = l.points.back().p, way = (end - l.points[l.points.size() - std::min<size_t>(l.points.size(), 20)].p).unit(), d = p - end;
						if (d.dot(way) > -300) trail = std::max(trail, std::min(1.0, std::max(0.0, 1.5 - std::fabs(d.dot(way.side())) / (260.0 + 0.02 * d.length()))));
					}
				put(out, { p.x, p.y, high(p, ring) }, n, tx, n.cross(tx), p.x / 100, p.y / 100, 0, byteOf(trail * (ring < 7 ? 1 : 0)), byteOf(grass * (1 - rock) * (1 - trail)), byteOf(rock * (1 - trail)));
			}
		for (int ring = 0; ring + 1 < Count; ++ring)
			for (int k = 0; k < Round; ++k)
			{
				const uint32_t a = (uint32_t)(ring * Round + k), b = (uint32_t)(ring * Round + (k + 1) % Round), c = a + Round, d = b + Round;
				face(out, a, b, c, { 0, 0, 1 });
				face(out, b, d, c, { 0, 0, 1 });
			}
	}

	void makeTool(Tool tool, Mesh& m)
	{
		const Color wood{ 0.22, 0.135, 0.07 }, worn{ 0.29, 0.195, 0.11 }, iron{ 0.105, 0.10, 0.095 }, edge{ 0.42, 0.41, 0.39 };
		const V3 y{ 0, 1, 0 };
		if (tool == Tool::Hammer)
		{
			bar(m, { 0, 0, -16 }, { 0, 0, 22 }, y, 1.5, 1.9, 1.35, 1.7, worn, 0);
			bar(m, { 0, 0, 22 }, { 0, 0, 52 }, y, 1.35, 1.7, 1.2, 1.5, wood, 0);
			bar(m, { -6.5, 0, 49 }, { 5.5, 0, 49 }, y, 3.1, 3.1, 3.1, 3.1, iron, 0.8);
			bar(m, { 5.5, 0, 49 }, { 8.2, 0, 49 }, y, 3.1, 3.1, 2.6, 2.6, edge, 0.9);
			bar(m, { -6.5, 0, 49 }, { -9.2, 0, 49 }, y, 3.1, 3.1, 2.6, 2.6, edge, 0.9);
		}
		else if (tool == Tool::Pickaxe)
		{
			bar(m, { 0, 0, -18 }, { 0, 0, 20 }, y, 1.6, 2.1, 1.4, 1.8, worn, 0);
			bar(m, { 0, 0, 20 }, { 0, 0, 62 }, y, 1.4, 1.8, 1.6, 2.1, wood, 0);
			bar(m, { -4, 0, 59.5 }, { 4, 0, 59.5 }, y, 2.5, 2.6, 2.5, 2.6, iron, 0.8);
			bar(m, { 4, 0, 59.5 }, { 15, 0, 57.5 }, y, 2.0, 2.0, 1.5, 1.6, iron, 0.8);           // the point curves down
			bar(m, { 15, 0, 57.5 }, { 27, 0, 52 }, y, 1.5, 1.6, 0.25, 0.3, edge, 0.85);
			bar(m, { -4, 0, 59.5 }, { -14, 0, 58 }, y, 2.0, 2.0, 2.4, 1.2, iron, 0.8);           // and the flat end
			bar(m, { -14, 0, 58 }, { -24, 0, 53.5 }, y, 2.4, 1.2, 3.2, 0.3, edge, 0.85);
		}
		else
		{
			bar(m, { 0, 0, -18 }, { 1, 0, 18 }, y, 1.4, 2.1, 1.2, 1.7, worn, 0);
			bar(m, { 1, 0, 18 }, { 0, 0, 58 }, y, 1.2, 1.7, 1.3, 1.9, wood, 0);
			bar(m, { -4.5, 0, 53 }, { 3, 0, 53 }, y, 1.9, 3.6, 1.7, 3.6, iron, 0.8);
			bar(m, { 3, 0, 53 }, { 11, 0, 52 }, y, 1.6, 3.6, 0.9, 6.0, iron, 0.8);               // the blade widens towards its edge
			bar(m, { 11, 0, 52 }, { 15.5, 0, 51.5 }, y, 0.9, 6.0, 0.08, 8.2, edge, 0.9);
		}
	}
}
