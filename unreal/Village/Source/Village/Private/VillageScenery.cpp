#include "VillageScenery.h"

#include <algorithm>

namespace village
{
	namespace
	{
		constexpr double Pi = 3.14159265358979323846;
		uint8_t byteOf(double v) { return (uint8_t)std::lround(std::min(1.0, std::max(0.0, v)) * 255); }
		double smoothstep(double a, double b, double x) { const double t = std::min(1.0, std::max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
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
					// The bark's furrows run along the branch, as the grain does up this texture.  8: grown, not made of boards.
					put(m, p, n, along, way, f * round + turn, (e ? (b - a).length() : 0) / tile + turn, (uint8_t)bark, 235, 8, 0);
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

		/** Two triangles on which the plant material draws a tuft of grass (kind 0) or a twig with leaves (kind 2).  p: the middle of its foot. */
		void card(Mesh& m, V3 p, V3 wide, V3 tall, V3 n, V3 seen, Color c, double low, double top, int kind, int which)
		{
			const auto one = [&](double x, double y, double sway) { return put(m, p + wide * (x - 0.5) + tall * y, n, wide.unit(), tall.unit(), which + 0.001 + 0.998 * x, kind + y, byteOf(c.r), byteOf(c.g), byteOf(c.b), byteOf(sway)); };
			const uint32_t a = one(0, 0, low), b = one(1, 0, low), d = one(1, 1, top), e = one(0, 1, top);
			face(m, a, b, d, seen);
			face(m, a, d, e, seen);
		}

		/** A twig with leaves. */
		void leaf(Mesh& m, V3 p, V3 way, V3 up, double size, Color c, double sway)
		{
			const V3 side = way.cross(up).unit(), n = (up + V3{ 0, 0, 0.8 }).unit();
			card(m, p, side * size, way * size, n, up, c, sway, sway, 2, Random(hashOf((uint64_t)(int64_t)(p.x * 100), (uint64_t)(int64_t)(p.y * 100))).pick(40));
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
					for (int c = 0; c < (plain ? 6 : depth == 1 ? 3 : 4); ++c)
					{
						const V3 out = V3{ r.range(-1, 1), r.range(-1, 1), r.range(-0.6, 0.7) }.unit();
						const double shade = r.range(0.65, 1.15);
						leaf(leaves, p + (q - p) * r.unit(), out, V3{ r.range(-0.7, 0.7), r.range(-0.7, 0.7), 1 }.unit(), r.range(24, 46) * (plain ? 1.9 : 1.0), { color.r * shade, color.g * shade, color.b * shade }, 0.5);
					}
				p = q;
				rad = next;
			}
		}

		void tuft(Mesh& m, V3 p, V3 ground, double size, Color c, int cards, Random& r)
		{
			const double turn = r.range(0, Pi);
			for (int k = 0; k < cards; ++k)
			{
				const double a = turn + Pi * k / cards, h = size * r.range(0.85, 1.15);
				const V3 side{ std::cos(a), std::sin(a), 0 }, out{ -side.y, side.x, 0 };
				card(m, p + out * r.range(-0.12, 0.12) * size - V3{ 0, 0, 2 }, side * (1.35 * h), V3{ 0, 0, h } + out * (r.range(-0.2, 0.2) * h), ground, out, c, 0, 0.35, 0, r.pick(40));
			}
		}

		/** Nettles and docks: a few twigs that rise from one place. */
		void weed(Mesh& m, V3 p, V3 ground, double size, Color c, Random& r)
		{
			const double turn = r.range(0, 2 * Pi);
			for (int k = 0, n = 3 + r.pick(3); k < n; ++k)
			{
				const double a = turn + 2 * Pi * k / n + r.range(-0.4, 0.4), h = size * r.range(0.6, 1.15);
				const V3 out{ std::cos(a), std::sin(a), 0 }, way = (out * r.range(0.15, 0.75) + V3{ 0, 0, 1 }).unit(), side = V3{ -out.y, out.x, 0 };
				card(m, p + out * 3 - V3{ 0, 0, 2 }, side * h, way * h, (ground + out * 0.35).unit(), V3{ 0, 0, 1 }, c, 0, 0.25, 2, r.pick(40));
			}
		}

		/** One cross-section of a tool: its middle, its half width and half height, how far it bulges forward, its colour. */
		struct Ring { V3 at; double w, h; Color color; double metal = 0, bow = 0; };

		/** A tool's part through its cross-sections: oval like a handle, or with flat sides and cut corners like a forged head. */
		void forge(Mesh& m, const std::vector<Ring>& given, V3 side, bool oval, uint64_t salt)
		{
			constexpr int N = 16;
			std::vector<Ring> rings;
			for (size_t r = 0; r + 1 < given.size(); ++r)
			{
				const Ring &a = given[r], &b = given[r + 1];
				const int parts = std::max(1, (int)std::ceil((b.at - a.at).length() / 2.5));
				for (int k = 0; k < parts; ++k)
				{
					const double f = (double)k / parts, g = 1 - f;
					rings.push_back({ a.at * g + b.at * f, a.w * g + b.w * f, a.h * g + b.h * f, { a.color.r * g + b.color.r * f, a.color.g * g + b.color.g * f, a.color.b * g + b.color.b * f }, a.metal * g + b.metal * f, a.bow * g + b.bow * f });
				}
			}
			rings.push_back(given.back());
			const int R = (int)rings.size();
			std::vector<V3> at((size_t)R * N), flat((size_t)(R - 1) * N), ways(R);
			std::vector<double> along(R, 0);
			for (int r = 0; r < R; ++r)
			{
				const Ring& q = rings[r];
				if (r) along[r] = along[r - 1] + (q.at - rings[r - 1].at).length();
				const V3 way = ways[r] = (rings[std::min(r + 1, R - 1)].at - rings[std::max(r - 1, 0)].at).unit(), s = (side - way * side.dot(way)).unit(), u = way.cross(s);
				const double cut = 0.3 * std::min(q.w, q.h);
				for (int k = 0; k < N; ++k)
				{
					double x, y;
					if (oval) { x = q.w * std::cos(2 * Pi * k / N); y = q.h * std::sin(2 * Pi * k / N); }
					else
					{
						const int e = k % 8;                                    // six points up one side, two across the top, and the same back
						const double way2 = k < 8 ? 1 : -1;
						x = way2 * (e < 6 ? q.w : e == 6 ? q.w - cut : cut - q.w);
						y = way2 * (e < 6 ? (q.h - cut) * (e / 2.5 - 1) : q.h);
					}
					at[(size_t)r * N + k] = q.at + s * x + u * y + way * (q.bow * (1 - (y / q.h) * (y / q.h)));
				}
			}
			for (int r = 0; r + 1 < R; ++r)
				for (int k = 0; k < N; ++k)
				{
					const V3 a = at[(size_t)r * N + k], b = at[(size_t)r * N + (k + 1) % N], c = at[(size_t)(r + 1) * N + k], d = at[(size_t)(r + 1) * N + (k + 1) % N];
					V3 n = (d - a).cross(c - b).unit();
					if (n.dot((a + b + c + d) * 0.25 - (rings[r].at + rings[r + 1].at) * 0.5) < 0) n = n * -1;
					flat[(size_t)r * N + k] = n;
				}
			const auto corner = [&](int r, int k, const V3& n)
			{
				const Ring& q = rings[r];
				Color c = q.color;
				double metal = q.metal;
				k %= N;
				if (metal > 0)                                                  // rust in patches, scratches where it is bare
				{
					const double rust = std::min(1.0, std::max(0.0, 0.42 + 1.1 * noise(salt, along[r] / 4.5, k / 2.7))) * std::min(1.0, std::max(0.0, 1.4 - 3.2 * c.r)), shade = 0.9 + 0.3 * noise(salt + 1, along[r] / 1.7, k / 1.3);
					c = { (c.r + (0.115 - c.r) * rust) * shade, (c.g + (0.058 - c.g) * rust) * shade, (c.b + (0.030 - c.b) * rust) * shade };
					metal *= 1 - 0.7 * rust;
				}
				else                                                            // fibres along the handle
				{
					const double shade = 0.92 + 0.34 * noise(salt + 2, along[r] / 17.0, k * 0.9) + 0.12 * noise(salt + 3, along[r] / 5.0, k / 3.0);
					c = { c.r * shade, c.g * shade, c.b * shade };
				}
				return put(m, at[(size_t)r * N + k], n, ways[r], n.cross(ways[r]), 0, 0, byteOf(c.r), byteOf(c.g), byteOf(c.b), byteOf(metal));
			};
			// Faces that meet at a shallow angle are shaded as one round one, the others keep a sharp edge.
			const auto smooth = [&](int r, int k, const V3& own)
			{
				V3 sum = own * 1e-3;
				for (const int a : { r - 1, r })
					for (const int b : { k - 1, k })
						if (a >= 0 && a < R - 1)
							if (const V3& n = flat[(size_t)a * N + (b + N) % N]; n.dot(own) > 0.78) sum = sum + n;
				return sum.unit();
			};
			for (int r = 0; r + 1 < R; ++r)
				for (int k = 0; k < N; ++k)
				{
					const V3 n = flat[(size_t)r * N + k];
					const uint32_t a = corner(r, k, smooth(r, k, n)), b = corner(r, k + 1, smooth(r, k + 1, n)), c = corner(r + 1, k, smooth(r + 1, k, n)), d = corner(r + 1, k + 1, smooth(r + 1, k + 1, n));
					face(m, a, b, c, n);
					face(m, c, b, d, n);
				}
			for (const int r : { 0, R - 1 })
			{
				const V3 n = ways[r] * (r ? 1 : -1);
				const uint32_t first = corner(r, 0, n);
				for (int k = 1; k < N; ++k) corner(r, k, n);
				for (int k = 1; k + 1 < N; ++k) face(m, first, first + k, first + k + 1, n);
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
				const bool wall = plan.insideBuilding(mid, 95), near = lane < 1100 || wall || plan.insideBuilding(mid, 700);
				double want = (near ? 4.0 : 1.2) * much + (near ? 1.2 : 0.3) * soil;
				if (c[0] > 90) want = 0.65 * smoothstep(0.35, 0.75, 0.5 + 0.5 * noise(plan.seed + 79, mid.x / 420, mid.y / 420));      // between the cobbles, in patches
				if (wall) want = std::max(want, c[0] > 90 ? 2.2 : 3.4);      // weeds stand along every wall
				for (int k = 0, most = (int)want + r.chance(want - (int)want); k < most; ++k)
				{
					const V2 p{ mid.x + r.range(-0.5, 0.5) * S, mid.y + r.range(-0.5, 0.5) * S };
					if (plan.insideBuilding(p, 4)) continue;
					const double patch = 0.5 + 0.5 * noise(plan.seed + 77, p.x / 700, p.y / 700), dry = std::min(1.0, std::max(0.0, 0.34 + 0.8 * noise(plan.seed + 78, p.x / 2600, p.y / 2600) + r.range(-0.2, 0.2)));
					const Color green{ 0.082, 0.125, 0.030 }, straw{ 0.30, 0.265, 0.120 };
					const Color mixed{ green.r + (straw.r - green.r) * dry, green.g + (straw.g - green.g) * dry, green.b + (straw.b - green.b) * dry };
					const int a = std::min(N - 2, x0 + i), b = std::min(N - 2, y0 + j);
					const V3 n = V3{ high(a, b) - high(a + 1, b), high(a, b) - high(a, b + 1), S }.unit();
					if (r.chance(wall ? 0.28 : 0.05 * much)) { const double lush = r.range(0.75, 1.15); weed(grass, V3{ p.x, p.y, plan.groundAt(p) } - origin, n, r.range(24, wall ? 62 : 44), { 0.066 * lush, 0.118 * lush, 0.028 * lush }, r); }
					else tuft(grass, V3{ p.x, p.y, plan.groundAt(p) } - origin, n, (c[0] > 90 ? (wall ? 16 : 10) : 15 + 22 * patch) * r.range(0.8, 1.3) * (near ? 1.0 : 1.3), mixed, near ? 3 : 2, r);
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
						// Nobody has come this way for years: the track narrows and is lost in the grass.
						const double lost = std::min(1.0, std::max(0.0, d.length() / 3000.0));
						if (d.dot(way) > -300) trail = std::max(trail, (1 - lost) * std::min(1.0, std::max(0.0, 1.5 - std::fabs(d.dot(way.side())) / (230.0 - 90.0 * lost))));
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
		const Color wood{ 0.235, 0.145, 0.075 }, worn{ 0.33, 0.225, 0.13 }, dirty{ 0.13, 0.085, 0.05 }, iron{ 0.105, 0.10, 0.095 }, bright{ 0.40, 0.39, 0.37 };
		const V3 y{ 0, 1, 0 };
		if (tool == Tool::Hammer)
		{
			forge(m, { { { 0, 0, -17 }, 1.45, 1.9, dirty }, { { 0, 0, -16 }, 1.7, 2.15, worn }, { { 0, 0, -10 }, 1.45, 1.85, worn }, { { 0, 0, 12 }, 1.35, 1.7, worn }, { { 0, 0, 24 }, 1.25, 1.6, wood }, { { 0, 0, 42 }, 1.3, 1.6, dirty }, { { 0, 0, 52.7 }, 1.35, 1.7, dirty } }, y, true, 11);
			std::vector<Ring> head;
			static const double shape[][3] = { { -9.0, 2.35, 1 }, { -8.5, 2.75, 1 }, { -6.3, 2.95, 0.5 }, { -5.2, 2.7, 0 }, { -2.6, 2.6, 0 }, { -2.0, 2.95, 0 }, { 2.0, 2.95, 0 }, { 2.6, 2.6, 0 }, { 5.2, 2.7, 0 }, { 6.3, 2.95, 0.5 }, { 8.5, 2.75, 1 }, { 9.0, 2.35, 1 } };
			for (const auto& q : shape) head.push_back({ { q[0], 0, 48.5 }, q[1], q[1], { iron.r + (bright.r - iron.r) * q[2], iron.g + (bright.g - iron.g) * q[2], iron.b + (bright.b - iron.b) * q[2] }, 0.8 + 0.1 * q[2] });
			forge(m, head, y, false, 12);
		}
		else if (tool == Tool::Pickaxe)
		{
			forge(m, { { { 0, 0, -19 }, 1.5, 2.0, dirty }, { { 0, 0, -18 }, 1.75, 2.3, worn }, { { 0, 0, -11 }, 1.5, 2.0, worn }, { { 0, 0, 16 }, 1.35, 1.75, worn }, { { 0, 0, 30 }, 1.4, 1.8, wood }, { { 0, 0, 50 }, 1.7, 2.3, wood }, { { 0, 0, 63 }, 1.95, 2.6, dirty } }, y, true, 21);
			const auto arm = [&](double x) { return V3{ x, 0, 59.5 - 0.0112 * x * x }; };
			forge(m, { { arm(0), 2.7, 2.6, iron, 0.8 }, { arm(3.2), 2.6, 2.4, iron, 0.8 }, { arm(4.4), 1.7, 1.8, iron, 0.8 }, { arm(10), 1.55, 1.65, iron, 0.8 }, { arm(16), 1.3, 1.4, iron, 0.8 }, { arm(21), 0.95, 1.05, bright, 0.85 }, { arm(25.5), 0.5, 0.55, bright, 0.9 }, { arm(28), 0.12, 0.14, bright, 0.9 } }, y, false, 22);
			forge(m, { { arm(0), 2.7, 2.6, iron, 0.8 }, { arm(-3.2), 2.6, 2.4, iron, 0.8 }, { arm(-4.4), 1.8, 1.6, iron, 0.8 }, { arm(-11), 2.1, 1.2, iron, 0.8 }, { arm(-17), 2.7, 0.8, iron, 0.8 }, { arm(-21.5), 3.3, 0.45, bright, 0.85 }, { arm(-24), 3.6, 0.1, bright, 0.9 } }, y, false, 23);
		}
		else
		{
			// The handle bends a little and ends in a knob, so that it does not slip out of the hand.
			forge(m, { { { -3.2, 0, -19 }, 1.2, 2.2, dirty }, { { -2.6, 0, -17.8 }, 1.45, 2.7, worn }, { { -1.2, 0, -13 }, 1.3, 2.0, worn }, { { 0.4, 0, -4 }, 1.2, 1.75, worn }, { { 1.3, 0, 10 }, 1.15, 1.7, worn }, { { 1.3, 0, 26 }, 1.15, 1.75, wood }, { { 0.5, 0, 42 }, 1.25, 1.95, wood }, { { 0, 0, 57.5 }, 1.3, 2.1, dirty } }, y, true, 31);
			forge(m, { { { -5.0, 0, 53 }, 1.75, 2.9, iron, 0.8 }, { { -4.4, 0, 53 }, 2.0, 3.2, iron, 0.8 }, { { 2.4, 0, 53 }, 1.95, 3.1, iron, 0.8 }, { { 5.0, 0, 52.9 }, 1.25, 3.2, iron, 0.8, 0.1 }, { { 9.0, 0, 52.4 }, 0.85, 4.4, iron, 0.8, 0.5 }, { { 12.4, 0, 51.7 }, 0.55, 6.1, iron, 0.85, 1.1 }, { { 13.4, 0, 51.5 }, 0.42, 6.7, bright, 0.9, 1.4 }, { { 15.2, 0, 51.1 }, 0.05, 7.5, bright, 0.9, 1.8 } }, y, false, 32);
		}
	}
}
