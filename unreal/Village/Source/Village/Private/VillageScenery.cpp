#include "VillageScenery.h"

#include "VillageDraw.h"
#include "VillageTree.h"

#include <algorithm>
#include <cstring>

namespace village
{
	using namespace draw;

	namespace
	{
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

		const V3 low{ x0 * S - Plan::Half, y0 * S - Plan::Half, 0 };
		growPlants(plan, x0, y0, step, origin, nullptr, wood, leaves);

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

	void growPlants(const Plan& plan, int x0, int y0, int step, const V3& origin, const std::vector<uint8_t>* felled, Mesh& wood, Mesh& leaves)
	{
		constexpr double S = Plan::Spacing;
		const V3 low{ x0 * S - Plan::Half, y0 * S - Plan::Half, 0 };
		for (size_t k = 0; k < plan.plants.size(); ++k)
		{
			const Plant& t = plan.plants[k];
			if (t.at.x < low.x || t.at.y < low.y || t.at.x >= low.x + step * S || t.at.y >= low.y + step * S || (felled && (*felled)[k])) continue;
			growPlant(plan, (int)k, t.at - origin, nullptr, &wood, &leaves, nullptr);
		}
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

	bool HandScan::read(const uint8_t* bytes, size_t count)
	{
		uint32_t head[4];
		if (count < sizeof(head)) return false;
		std::memcpy(head, bytes, sizeof(head));
		const size_t n = head[1], t = head[2], k = head[3];
		if (head[0] != 0x31444E48 || n > 65535 || k < Poses || count != sizeof(head) + 3 * n + 6 * t + k * 9 * n) return false;
		size_t from = sizeof(head);
		const auto take = [&](auto& to, size_t many) { to.resize(many); std::memcpy(to.data(), bytes + from, many * sizeof(to[0])); from += many * sizeof(to[0]); };
		take(colors, 3 * n);
		take(faces, 3 * t);
		for (int p = 0; p < Poses; ++p) { take(at[p], 3 * n); take(normal[p], 3 * n); }
		for (const uint16_t f : faces) if (f >= n) { colors.clear(); return false; }
		return true;
	}

	void makeHand(const HandScan& scan, bool left, const double (&share)[HandScan::Poses], Mesh& m)
	{
		// The scan is of a left hand; the right one is its mirror image.
		const double side = left ? 1 : -1;
		const size_t n = scan.colors.size() / 3;
		m.vertices.reserve(n + 2000);
		m.indices.reserve(scan.faces.size() + 6000);
		for (size_t i = 0; i < n; ++i)
		{
			V3 p{ 0, 0, 0 }, q{ 0, 0, 0 };
			for (int k = 0; k < HandScan::Poses; ++k)
				if (share[k] > 0)
				{
					const int16_t* a = &scan.at[k][3 * i];
					const int8_t* b = &scan.normal[k][3 * i];
					p = p + V3{ (double)a[0], (double)a[1], (double)a[2] } * (share[k] / 1000);
					q = q + V3{ (double)b[0], (double)b[1], (double)b[2] } * share[k];
				}
			p.y *= side; q.y *= side;
			q = (q + V3{ 0, 0, 1e-6 }).unit();
			const V3 along = (V3{ 1, 0, 0 } - q * q.x + V3{ 0, 1e-5, 0 }).unit();
			const auto color = [&](int c) { return (uint8_t)std::lround(scan.colors[3 * i + c] * 0.6); };
			put(m, p, q, along, q.cross(along), 0, 0, color(0), color(1), color(2), 0);
		}
		for (size_t f = 0; f + 2 < scan.faces.size(); f += 3)
		{
			const uint32_t a = scan.faces[f], b = scan.faces[f + 1], c = scan.faces[f + 2];
			const Vertex& u = m.vertices[a], & v = m.vertices[b], & w = m.vertices[c];
			face(m, a, b, c, { (double)u.nx + v.nx + w.nx, (double)u.ny + v.ny + w.ny, (double)u.nz + v.nz + w.nz });
		}
		// The sleeve of a coat over the wrist, where the scan ends.
		const Color cloth{ 0.082, 0.092, 0.080 }, hem{ 0.055, 0.062, 0.055 };
		const double y = -0.85 * side;
		forge(m, { { { -36, 0.4 * y, -1.2 }, 5.6, 5.2, cloth }, { { -21, 0.7 * y, 0.1 }, 5.0, 4.6, cloth }, { { -10, 0.95 * y, 0.95 }, 4.3, 3.8, cloth }, { { -4.6, y, 1.1 }, 3.85, 3.2, cloth },
			{ { -4.3, y, 1.1 }, 4.0, 3.35, hem }, { { -2.9, y, 1.1 }, 3.9, 3.25, hem }, { { -2.6, y, 1.1 }, 3.6, 2.95, hem } }, { 0, 1, 0 }, true, left ? 61 : 41);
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
