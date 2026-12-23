#include "VillagePlan.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <queue>

// The engine defines these; the plan is also built on its own.
#ifdef PI
#undef PI
#endif

namespace village
{
	namespace
	{
		constexpr double Pi = 3.14159265358979323846;
		constexpr int LaneCells = 128;                      // the lane search grid: 2 m cells
		constexpr double LaneCell = 200.0;
		const V3 Up{ 0, 0, 1 };

		double clamp(double v, double a, double b) { return v < a ? a : v > b ? b : v; }
		double lerp(double a, double b, double t) { return a + (b - a) * t; }
		double smooth(double t) { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }
		double smoothstep(double a, double b, double x) { return smooth((x - a) / (b - a)); }
		double cells(double v) { return std::round(v / 4.0) * 4.0; }          // lengths fit the 4 cm grid that things break on
		V3 up3(V2 p, double z) { return { p.x, p.y, z }; }
		V3 flat(V2 d) { return { d.x, d.y, 0 }; }

		/** -1 at `least` and below, 1 at `best`, falling slowly to 0 at `most` (company of others). */
		double company(double d, double least, double best, double most)
		{
			if (d <= least) return -1;
			if (d < best) return lerp(-1, 1, smooth((d - least) / (best - least)));
			return d < most ? 1 - smooth((d - best) / (most - best)) : 0;
		}
		/** 1 at `best`, -1 at both ends and outside. */
		double around(double d, double least, double best, double most)
		{
			if (d <= least || d >= most) return -1;
			return d < best ? lerp(-1, 1, smooth((d - least) / (best - least))) : lerp(1, -1, smooth((d - best) / (most - best)));
		}

		struct Box { V2 middle, right; double hw, hd; };
		Box boxOf(const Building& b, double grow) { return { b.middle, b.right, b.width / 2 + grow, b.depth / 2 + grow }; }
		double distanceToBox(const Box& b, V2 p)
		{
			const V2 d = p - b.middle;
			const double x = std::fabs(d.dot(b.right)) - b.hw, y = std::fabs(d.dot(b.right.side())) - b.hd;
			return x > 0 && y > 0 ? std::sqrt(x * x + y * y) : std::max(x, y);
		}
		bool overlap(const Box& a, const Box& b)
		{
			const V2 d = b.middle - a.middle;
			for (const V2 n : { a.right, a.right.side(), b.right, b.right.side() })
			{
				const double ra = a.hw * std::fabs(a.right.dot(n)) + a.hd * std::fabs(a.right.side().dot(n));
				const double rb = b.hw * std::fabs(b.right.dot(n)) + b.hd * std::fabs(b.right.side().dot(n));
				if (std::fabs(d.dot(n)) > ra + rb) return false;
			}
			return true;
		}
	}

	uint64_t mix(uint64_t z)
	{
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31);
	}
	uint64_t hashOf(uint64_t seed, uint64_t a, uint64_t b, uint64_t c)
	{
		uint64_t h = mix(seed + 0x9E3779B97F4A7C15ull);
		for (const uint64_t k : { a, b, c }) h = mix(h ^ mix(k * 0x9E3779B97F4A7C15ull + 0xD6E8FEB86659FD93ull));
		return h;
	}
	double noise(uint64_t seed, double x, double y)
	{
		const double fx = std::floor(x), fy = std::floor(y);
		const int64_t ix = (int64_t)fx, iy = (int64_t)fy;
		const double tx = x - fx, ty = y - fy;
		static const std::array<V2, 32> ways = []
		{
			std::array<V2, 32> w;
			for (int k = 0; k < 32; ++k) w[k] = { std::cos((k + 0.5) * Pi / 16), std::sin((k + 0.5) * Pi / 16) };
			return w;
		}();
		const auto corner = [&](int dx, int dy)
		{
			const uint64_t h = mix(seed + (uint64_t)(ix + dx) * 0x9E3779B97F4A7C15ull + (uint64_t)(iy + dy) * 0xD6E8FEB86659FD93ull);
			const V2 way = ways[h >> 59];
			return way.x * (tx - dx) + way.y * (ty - dy);
		};
		const double u = tx * tx * tx * (tx * (tx * 6 - 15) + 10), v = ty * ty * ty * (ty * (ty * 6 - 15) + 10);
		return 1.5 * lerp(lerp(corner(0, 0), corner(1, 0), u), lerp(corner(0, 1), corner(1, 1), u), v);
	}
	double fractal(uint64_t seed, double x, double y, int octaves, double gain)
	{
		double sum = 0, size = 1, total = 0;
		for (int o = 0; o < octaves; ++o, size *= gain, x = x * 2.03 + 17.3, y = y * 2.03 - 9.1)
		{
			sum += size * noise(seed + (uint64_t)o * 7919, x, y);
			total += size;
		}
		return sum / total;
	}

	double Panel::topAt(double u) const
	{
		if (top.empty()) return height;
		if (u <= top.front().x) return top.front().y;
		for (size_t i = 1; i < top.size(); ++i)
			if (u <= top[i].x)
			{
				const V2 a = top[i - 1], b = top[i];
				return b.x - a.x < 1e-9 ? b.y : lerp(a.y, b.y, (u - a.x) / (b.x - a.x));
			}
		return top.back().y;
	}

	int Plan::add(Panel p)
	{
		p.width = std::max(4.0, cells(p.width));
		p.height = std::max(4.0, cells(p.height));
		if (p.building >= 0) ++buildings[p.building].numPanels;
		p.salt = (uint32_t)(hashOf(seed, 91, panels.size()) >> 32);
		panels.push_back(std::move(p));
		return (int)panels.size() - 1;
	}

	// ---- The land ---------------------------------------------------------------------------------------------------

	double Plan::rawHeight(V2 p) const
	{
		const double r = p.length();
		const V2 way{ std::cos(shape.turn), std::sin(shape.turn) };
		double z = shape.slope * p.dot(way);
		z += shape.hills * fractal(seed + 11, p.x / 13000, p.y / 13000, 3);
		z += 90 * noise(seed + 12, p.x / 2400, p.y / 2400) + 14 * noise(seed + 13, p.x / 620, p.y / 620);
		z += shape.bowl * smoothstep(9000, 26000, r) * (0.8 + 0.6 * noise(seed + 14, p.x / 9000, p.y / 9000));
		return z;
	}
	void Plan::makeOf(uint64_t s, const std::vector<Panel>& parts, bool indoors, double ground)
	{
		*this = Plan();
		seed = s;
		V3 low{ 1e18, 1e18, 1e18 }, high{ -1e18, -1e18, -1e18 };
		for (const Panel& p : parts)
			for (int k = 0; k < 8; ++k)
			{
				const V3 c = p.at(k & 1 ? p.width : 0, k & 2 ? p.height : 0, k & 4 ? p.thick : 0);
				low = { std::min(low.x, c.x), std::min(low.y, c.y), std::min(low.z, c.z) };
				high = { std::max(high.x, c.x), std::max(high.y, c.y), std::max(high.z, c.z) };
			}
		if (parts.empty()) low = high = V3{ 0, 0, 0 };
		Building b;
		b.middle = { 0.5 * (low.x + high.x), 0.5 * (low.y + high.y) };
		b.right = { 1, 0 };
		b.width = high.x - low.x; b.depth = high.y - low.y;
		b.floor = b.base = low.z;
		level = ground;
		buildings.push_back(b);
		for (Panel p : parts) { p.building = 0; add(std::move(p)); }
		if (!indoors)
			for (Panel& p : panels) p.building = -1;           // they still count as one building's when it is asked what touches what
		findContacts();
	}
	std::vector<Panel> Plan::partsOf(int index) const
	{
		std::vector<Panel> out;
		if (index < 0 || index >= (int)buildings.size()) return out;
		const Building& b = buildings[index];
		const V2 along = b.right, in = b.right.side(), front = b.middle - in * (0.5 * b.depth);
		const V3 zero{ front.x, front.y, groundAt(b.door) };
		const auto turn = [&](V3 d) { return V3{ d.x * along.x + d.y * along.y, d.x * in.x + d.y * in.y, d.z }; };
		for (int k = 0; k < b.numPanels; ++k)
		{
			Panel p = panels[b.firstPanel + k];
			p.origin = turn(p.origin - zero);
			p.U = turn(p.U); p.V = turn(p.V); p.N = turn(p.N); p.shut = turn(p.shut); p.swing = turn(p.swing);
			p.building = 0;
			out.push_back(std::move(p));
		}
		return out;
	}
	double Plan::groundAt(V2 p) const
	{
		if (height.empty()) return level;
		const double gx = (p.x + Half) / Spacing, gy = (p.y + Half) / Spacing;
		if (gx < 0 || gy < 0 || gx >= Nodes - 1 || gy >= Nodes - 1) return rawHeight(p);
		const int i = (int)gx, j = (int)gy;
		const double u = gx - i, v = gy - j;
		const auto at = [&](int a, int b) { return (double)height[(size_t)b * Nodes + a]; };
		// The two triangles the mesh draws, so that things stand on the ground that is seen.
		return u + v <= 1 ? at(i, j) + u * (at(i + 1, j) - at(i, j)) + v * (at(i, j + 1) - at(i, j))
			: at(i + 1, j + 1) + (1 - u) * (at(i, j + 1) - at(i + 1, j + 1)) + (1 - v) * (at(i + 1, j) - at(i + 1, j + 1));
	}
	void Plan::shapeLand()
	{
		Random r(hashOf(seed, 1));
		shape.slope = r.range(0.035, 0.15);
		shape.turn = r.range(0, 2 * Pi);
		shape.hills = r.range(550, 1250);
		shape.bowl = r.range(1500, 3200);
		height.assign((size_t)Nodes * Nodes, 0.0f);
		lock.assign((size_t)Nodes * Nodes, 0.0f);
		for (int j = 0; j < Nodes; ++j)
			for (int i = 0; i < Nodes; ++i) height[(size_t)j * Nodes + i] = (float)rawHeight({ i * Spacing - Half, j * Spacing - Half });
		blocked.assign(LaneCells * LaneCells, 0);
		laneCell.assign(LaneCells * LaneCells, -1);
		wander.resize(LaneCells * LaneCells);
		for (int c = 0; c < LaneCells * LaneCells; ++c)
			wander[c] = (float)(1 + 0.45 * noise(seed + 21, ((c % LaneCells + 0.5) * LaneCell - Half) / 1700, ((c / LaneCells + 0.5) * LaneCell - Half) / 1700));
	}
	void Plan::carve(V2 p, double z, double inner, double outer, double strength)
	{
		const int i0 = std::max(0, (int)((p.x - outer + Half) / Spacing)), i1 = std::min(Nodes - 1, (int)((p.x + outer + Half) / Spacing) + 1);
		const int j0 = std::max(0, (int)((p.y - outer + Half) / Spacing)), j1 = std::min(Nodes - 1, (int)((p.y + outer + Half) / Spacing) + 1);
		for (int j = j0; j <= j1; ++j)
			for (int i = i0; i <= i1; ++i)
			{
				const double d = (V2{ i * Spacing - Half, j * Spacing - Half } - p).length();
				const size_t n = (size_t)j * Nodes + i;
				const double w = strength * (1 - smooth((d - inner) / (outer - inner))) * (1 - lock[n]);
				height[n] = (float)lerp(height[n], z, w);
				if (d <= inner) lock[n] = 1.0f;
			}
	}
	void Plan::placeSquare()
	{
		Random r(hashOf(seed, 2));
		squareRadius = r.range(880, 1250);
		double best = 1e18;
		for (int t = 0; t < 80; ++t)
		{
			const double a = r.range(0, 2 * Pi), d = 3000 * std::sqrt(r.unit());
			const V2 p{ d * std::cos(a), d * std::sin(a) };
			double low = 1e18, high = -1e18;
			for (int k = 0; k < 16; ++k)
			{
				const double b = k * Pi / 8, z = groundAt(p + V2{ std::cos(b), std::sin(b) } * (squareRadius * (k & 1 ? 1.0 : 0.6)));
				low = std::min(low, z); high = std::max(high, z);
			}
			const double cost = high - low + 0.02 * d;
			if (cost < best) { best = cost; square = p; squareHeight = 0.5 * (low + high); }
		}
		carve(square, squareHeight, squareRadius + 60, squareRadius + 900, 1.0);
		for (int j = 0; j < LaneCells; ++j)
			for (int i = 0; i < LaneCells; ++i)
				if ((V2{ (i + 0.5) * LaneCell - Half, (j + 0.5) * LaneCell - Half } - square).length() < squareRadius - 100) laneCell[(size_t)j * LaneCells + i] = 0;
	}

	// ---- Lanes ------------------------------------------------------------------------------------------------------

	bool Plan::joinToLanes(V2 from, bool mainLane, double half)
	{
		struct Step { int di, dj; double length; };
		static const std::vector<Step> Steps = []
		{
			std::vector<Step> s;
			const std::function<int(int, int)> gcd = [&](int a, int b) { return b ? gcd(b, a % b) : a; };
			for (int dj = -3; dj <= 3; ++dj)
				for (int di = -3; di <= 3; ++di)
					if ((di || dj) && gcd(std::abs(di), std::abs(dj)) == 1) s.push_back({ di, dj, std::sqrt((double)(di * di + dj * dj)) });
			return s;
		}();
		const auto middle = [](int c) { return V2{ (c % LaneCells + 0.5) * LaneCell - Half, (c / LaneCells + 0.5) * LaneCell - Half }; };
		const auto cellAt = [](V2 p)
		{
			const int i = (int)std::floor((p.x + Half) / LaneCell), j = (int)std::floor((p.y + Half) / LaneCell);
			return i < 0 || j < 0 || i >= LaneCells || j >= LaneCells ? -1 : j * LaneCells + i;
		};
		const int first = cellAt(from);
		if (first < 0) return false;
		std::vector<double> cost(LaneCells * LaneCells, std::numeric_limits<double>::max());
		std::vector<int> came(LaneCells * LaneCells, -1);
		std::vector<float> z(LaneCells * LaneCells);
		for (int c = 0; c < LaneCells * LaneCells; ++c) z[c] = (float)groundAt(middle(c));
		using Entry = std::pair<double, int>;
		std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
		cost[first] = 0;
		open.push({ 0, first });
		int reached = -1;
		while (!open.empty())
		{
			const auto [c0, at] = open.top();
			open.pop();
			if (c0 > cost[at]) continue;
			if (laneCell[at] >= 0) { reached = at; break; }
			const int i = at % LaneCells, j = at / LaneCells;
			for (const Step& s : Steps)
			{
				const int ni = i + s.di, nj = j + s.dj;
				if (ni < 0 || nj < 0 || ni >= LaneCells || nj >= LaneCells) continue;
				const int to = nj * LaneCells + ni;
				// A long step looks at the cells it passes, so it cannot jump a house or a bank.
				double worst = 0, last = z[at];
				bool shut = blocked[to] != 0;
				const int parts = (int)std::ceil(s.length);
				for (int k = 1; k <= parts && !shut; ++k)
				{
					const int mi = i + (int)std::lround((double)s.di * k / parts), mj = j + (int)std::lround((double)s.dj * k / parts), m = mj * LaneCells + mi;
					shut = blocked[m] != 0 && m != at;
					worst = std::max(worst, std::fabs(z[m] - last) / (s.length / parts * LaneCell));
					last = z[m];
				}
				if (shut || worst > 0.95) continue;
				const double way = worst < 0.26 ? 1 + 10 * (worst / 0.16) * (worst / 0.16) : 1e9;
				const double stairs = (2.4 + 5 * (worst / 0.6) * (worst / 0.6)) * (mainLane ? 2.2 : 1.0);     // carts rather go round
				const double next = c0 + s.length * std::min(way, stairs) * wander[to];
				if (next < cost[to]) { cost[to] = next; came[to] = at; open.push({ next, to }); }
			}
		}
		if (reached < 0) return false;
		std::vector<V2> path;
		for (int c = reached; c >= 0; c = came[c]) path.push_back(middle(c));
		path.back() = from;                                            // in the order from the older lane to the new end
		// It ends on the older lane itself, not at the middle of the cell that touches it.
		double best = 1e18; V2 meet = path.front();
		for (const Lane& l : lanes)
			for (const LanePoint& q : l.points)
				if ((q.p - path.front()).length() < best) { best = (q.p - path.front()).length(); meet = q.p; }
		bool clear = best < 400 && (path.front() - square).length() > squareRadius;
		for (int k = 0; k <= 8 && clear; ++k) clear = !insideBuilding(path.front() + (meet - path.front()) * (k / 8.0), half + 10);
		if (clear) path.insert(path.begin(), meet);
		layLane(path, mainLane, half);
		return true;
	}
	void Plan::layLane(const std::vector<V2>& path, bool mainLane, double half)
	{
		// Points every half metre, then smoothed; a smoothed lane that would touch a house keeps more of its corners.
		std::vector<V2> raw;
		for (size_t i = 0; i + 1 < path.size(); ++i)
		{
			const V2 d = path[i + 1] - path[i];
			const int n = std::max(1, (int)std::ceil(d.length() / 50));
			for (int k = 0; k < n; ++k) raw.push_back(path[i] + d * ((double)k / n));
		}
		raw.push_back(path.back());
		std::vector<V2> p;
		for (int rounds = 60; ; rounds /= 3)
		{
			p = raw;
			for (int k = 0; k < rounds; ++k)
			{
				std::vector<V2> q = p;
				for (size_t i = 1; i + 1 < p.size(); ++i) q[i] = p[i] * 0.4 + (p[i - 1] + p[i + 1]) * 0.3;
				p = q;
			}
			bool clear = true;
			for (const V2& a : p) if (insideBuilding(a, half + 25)) { clear = false; break; }
			if (clear || rounds == 0) break;
		}
		const size_t n = p.size();
		std::vector<double> z(n);
		for (size_t i = 0; i < n; ++i) z[i] = groundAt(p[i]);
		for (int k = 0; k < 160; ++k)
		{
			std::vector<double> q = z;
			for (size_t i = 1; i + 1 < n; ++i) q[i] = 0.4 * z[i] + 0.3 * (z[i - 1] + z[i + 1]);
			z = q;
		}
		std::vector<double> along(n, 0.0);
		for (size_t i = 1; i < n; ++i) along[i] = along[i - 1] + (p[i] - p[i - 1]).length();
		Lane lane;
		lane.mainLane = mainLane;
		lane.points.resize(n);
		for (size_t i = 0; i < n; ++i)
		{
			const size_t a = i >= 2 ? i - 2 : 0, b = std::min(n - 1, i + 2);
			const double slope = along[b] - along[a] > 1 ? std::fabs(z[b] - z[a]) / (along[b] - along[a]) : 0;
			double steepest = 0;
			for (size_t k = std::max<size_t>(i, 1); k <= std::min(n - 1, i + 1); ++k)
				if (along[k] - along[k - 1] > 5) steepest = std::max(steepest, std::fabs(z[k] - z[k - 1]) / (along[k] - along[k - 1]));
			lane.points[i] = { p[i], z[i], half, slope > 0.24 || steepest > 0.42 };
		}
		// A flight of stairs is at least 1.2 m long, and a gap between two flights at least 1.5 m.
		const auto runs = [&](bool what, size_t least)
		{
			for (size_t i = 0; i < n;)
			{
				size_t j = i;
				while (j < n && lane.points[j].stairs == what) ++j;
				if (j > i && j - i < least && i > 0 && j < n)
				{
					if (!what) for (size_t k = i; k < j; ++k) lane.points[k].stairs = true;
					else { lane.points[i - 1].stairs = true; lane.points[j].stairs = true; ++j; }
				}
				i = std::max(j, i + 1);
			}
		};
		runs(true, 3);
		runs(false, 3);
		// The ground takes the lane's height, and blends back within a few metres.
		std::vector<float> away((size_t)Nodes * Nodes, 1e9f), level((size_t)Nodes * Nodes, 0.0f);
		const double fall = 320;
		for (const LanePoint& l : lane.points)
		{
			const double reach = l.half + 40 + fall;
			const int i0 = std::max(0, (int)((l.p.x - reach + Half) / Spacing)), i1 = std::min(Nodes - 1, (int)((l.p.x + reach + Half) / Spacing) + 1);
			const int j0 = std::max(0, (int)((l.p.y - reach + Half) / Spacing)), j1 = std::min(Nodes - 1, (int)((l.p.y + reach + Half) / Spacing) + 1);
			for (int j = j0; j <= j1; ++j)
				for (int i = i0; i <= i1; ++i)
				{
					const float d = (float)((V2{ i * Spacing - Half, j * Spacing - Half } - l.p).length() - l.half - 40);
					const size_t c = (size_t)j * Nodes + i;
					if (d < away[c]) { away[c] = d; level[c] = (float)(l.z - (l.stairs ? 16 : 0)); }
				}
		}
		for (size_t c = 0; c < away.size(); ++c)
			if (away[c] < fall)
			{
				const double w = (1 - smooth(away[c] / fall)) * (1 - lock[c]);
				height[c] = (float)lerp(height[c], level[c], w);
				if (away[c] <= 60) lock[c] = std::max(lock[c], (float)(1 - clamp(away[c] / 60, 0, 1) * 0.4));
			}
		const int index = (int)lanes.size() + 1;
		for (const LanePoint& l : lane.points)
		{
			const int i = (int)std::floor((l.p.x + Half) / LaneCell), j = (int)std::floor((l.p.y + Half) / LaneCell);
			if (i >= 0 && j >= 0 && i < LaneCells && j < LaneCells && laneCell[(size_t)j * LaneCells + i] < 0) laneCell[(size_t)j * LaneCells + i] = index;
		}
		lanes.push_back(std::move(lane));
	}
	/** Stepped paths straight up the slope between lanes that lie above each other, as hill villages have them. */
	void Plan::addShortcuts()
	{
		Random r(hashOf(seed, 45));
		struct End { V2 p; double z; int lane; double along; };
		std::vector<End> ends;
		for (size_t l = 0; l < lanes.size(); ++l)
		{
			double along = 0;
			for (size_t i = 0; i < lanes[l].points.size(); ++i)
			{
				if (i) along += (lanes[l].points[i].p - lanes[l].points[i - 1].p).length();
				if (i % 5 == 2 && !lanes[l].points[i].stairs && lanes[l].points[i].p.length() < 9500) ends.push_back({ lanes[l].points[i].p, lanes[l].points[i].z, (int)l, along });
			}
		}
		for (int k = 0; k < 24; ++k)
		{
			const double a = k * Pi / 12;
			ends.push_back({ square + V2{ std::cos(a), std::sin(a) } * (squareRadius + 40), squareHeight, -1, a * 1e6 });
		}
		std::vector<std::pair<V2, V2>> taken;
		for (int round = 0; round < 4; ++round)
		{
			double best = 0; V2 from, to;
			for (size_t i = 0; i < ends.size(); ++i)
				for (size_t j = i + 1; j < ends.size(); ++j)
				{
					const End &a = ends[i], &b = ends[j];
					const double climb = std::fabs(a.z - b.z), d = (a.p - b.p).length();
					if (d < 1000 || d > 4200 || climb < 240 || climb / d < 0.15 || climb / d > 0.62) continue;
					if (a.lane == b.lane && (a.lane < 0 || std::fabs(a.along - b.along) < 1.8 * d)) continue;
					const double worth = climb * (0.8 + 0.4 * (double)(hashOf(seed, 46, i, j) >> 40) / 16777216.0);
					if (worth <= best) continue;
					bool clear = true;
					for (const auto& t : taken) if (std::min((t.first - a.p).length(), (t.second - a.p).length()) < 1800 || std::min((t.first - b.p).length(), (t.second - b.p).length()) < 1800) { clear = false; break; }
					const int n = (int)(d / 80);
					for (int k = 1; k < n && clear; ++k)
					{
						const V2 p = a.p + (b.p - a.p) * ((double)k / n);
						double half = 0;
						if (insideBuilding(p, 210)) clear = false;
						else if (k * 80 > 450 && (n - k) * 80 > 450 && distanceToLane(p, &half) < half + 260) clear = false;
					}
					if (clear) { best = worth; from = a.p; to = b.p; }
				}
			if (best <= 0) break;
			taken.push_back({ from, to });
			std::vector<V2> path;
			const V2 d = to - from;
			for (int k = 0; k <= 6; ++k) path.push_back(from + d * (k / 6.0) + d.unit().side() * (k % 6 ? r.range(-70, 70) : 0));
			layLane(path, false, r.range(80, 110));
		}
	}
	double Plan::distanceToLane(V2 p, double* half) const
	{
		double best = std::max(0.0, (p - square).length() - squareRadius);
		if (half) *half = 0;
		for (const Lane& l : lanes)
			for (size_t i = 0; i < l.points.size(); i += 2)
			{
				const double d = (l.points[i].p - p).length();
				if (d < best) { best = d; if (half) *half = l.points[i].half; }
			}
		return best;
	}

	// ---- Where the buildings go -------------------------------------------------------------------------------------

	bool Plan::insideBuilding(V2 p, double margin) const
	{
		for (const Building& b : buildings) if (distanceToBox(boxOf(b, 0), p) < margin) return true;
		return false;
	}
	bool Plan::fits(const Building& b, double margin) const
	{
		if (b.middle.length() > 9600) return false;
		const Box grown = boxOf(b, margin), box = boxOf(b, 0);
		for (const Building& o : buildings) if (overlap(grown, boxOf(o, 0))) return false;
		if (distanceToBox(box, square) < squareRadius + 60) return false;
		for (const Lane& l : lanes)
			for (size_t i = 0; i < l.points.size(); i += 2)
				if (distanceToBox(box, l.points[i].p) < l.points[i].half + 55) return false;
		return true;
	}
	void Plan::sizeOf(Building& b, Random& r)
	{
		const auto size = [&](double a0, double a1, double d0, double d1, int storeys)
		{
			b.width = std::round(r.range(a0, a1) / 20) * 20; b.depth = std::round(r.range(d0, d1) / 20) * 20; b.storeys = storeys;
		};
		switch (b.type)
		{
		case BuildingType::Cottage: size(560, 780, 460, 560, 1); break;
		case BuildingType::House: size(660, 880, 520, 640, 2); break;
		case BuildingType::LongHouse: size(1000, 1300, 540, 640, r.chance(0.45) ? 2 : 1); break;
		case BuildingType::Barn: size(900, 1200, 640, 760, 1); break;
		case BuildingType::Hall: size(1280, 1580, 760, 900, 2); break;
		case BuildingType::Shed: size(320, 440, 280, 340, 1); break;
		}
	}
	void Plan::makeHouse(uint64_t s, BuildingType type, double decay)
	{
		*this = Plan();
		seed = s;
		Random r(hashOf(seed, 40, 0));
		Building b;
		b.type = type;
		sizeOf(b, r);
		b.right = { 1, 0 };
		b.floor = 22;
		b.decay = clamp(decay, 0, 1);
		b.door = b.middle - b.right.side() * (b.depth / 2 + 130);
		buildings.push_back(b);
		raise(0);
	}
	bool Plan::placeBuilding(BuildingType type, int index)
	{
		Random r(hashOf(seed, 40, (uint64_t)index));
		Building b;
		b.type = type;
		sizeOf(b, r);
		const bool big = type == BuildingType::Hall;
		const double reach = big ? squareRadius + 1500 : 2800 + 5400 * std::sqrt(clamp(index / 26.0, 0, 1));
		Building best;
		double bestInterest = 0;
		bool taken = false;
		for (int t = 0; t < 340 && !taken; ++t)
		{
			V2 face;                                       // the way the front looks
			if (!lanes.empty() && r.chance(big ? 0.0 : 0.8))
			{
				const Lane& l = lanes[r.pick((int)lanes.size())];
				if (l.points.size() < 6) continue;
				const size_t k = 2 + r.pick((int)l.points.size() - 4);
				const V2 along = (l.points[k + 2].p - l.points[k - 2].p).unit();
				face = r.chance(0.5) ? along.side() : along.side() * -1;
				b.middle = l.points[k].p - face * (l.points[k].half + r.range(100, 420) + b.depth / 2);
			}
			else
			{
				const double a = r.range(0, 2 * Pi), d = big ? squareRadius + 120 + b.depth / 2 + r.range(0, 250) : reach * std::sqrt(r.unit());
				b.middle = square + V2{ std::cos(a), std::sin(a) } * d;
				face = (square - b.middle).unit();
				if (!big)
				{                                          // out on its own it looks to the nearest lane
					double near = 1e18;
					for (const Lane& l : lanes) for (const LanePoint& q : l.points) if ((q.p - b.middle).length() < near) { near = (q.p - b.middle).length(); face = (q.p - b.middle).unit(); }
				}
			}
			if (!big && (b.middle - square).length() > reach) continue;
			b.right = { -face.y, face.x };
			if (!fits(b, type == BuildingType::Shed ? 90 : 170)) continue;
			b.door = b.middle - b.right.side() * (b.depth / 2 + 130);
			bool shut = false;                             // nobody builds in front of a door
			for (const Building& o : buildings) shut |= distanceToBox(boxOf(o, 0), b.door) < 170 || distanceToBox(boxOf(b, 0), o.door) < 170;
			if (shut) continue;
			double low = 1e18, high = -1e18;
			for (int k = 0; k < 9; ++k)
			{
				const double z = groundAt(b.middle + b.right * (b.width * 0.5 * (k % 3 - 1)) + b.right.side() * (b.depth * 0.5 * (k / 3 - 1)));
				low = std::min(low, z); high = std::max(high, z);
			}
			const double slope = (high - low) / std::max(b.width, b.depth);
			if (slope > 0.34) continue;
			double social = 0; int near = 0;
			for (const Building& o : buildings)
			{
				const double d = (o.middle - b.middle).length() - 0.5 * (o.width + b.width) * 0.7;
				if (d < 4000) { social += company(d, 60, 420, 4000); ++near; }
			}
			social = near ? clamp(social / std::sqrt((double)near), -1, 1) : 0;
			const double lane = distanceToLane(b.middle) - b.depth / 2;
			const double fLane = around(lane, 40, 330, 3600), fSlope = 1 - 2 * smooth(slope / 0.34), fMiddle = 1 - 2 * smooth((b.middle - square).length() / 8800);
			if (fLane <= -1 && !big) continue;
			const double interest = std::max(0.0, 0.3 * social + 0.25 * fLane + 0.3 * fSlope + 0.25 * fMiddle);
			if (interest > bestInterest) { bestInterest = interest; best = b; }
			taken = t > 25 && r.chance(interest * interest * 0.35);
			if (taken) best = b;
		}
		if (bestInterest <= 0) return false;
		best.decay = clamp(0.45 + 0.42 * noise(seed + 31, best.middle.x / 2600, best.middle.y / 2600) + r.range(-0.28, 0.34), 0.05, 1);
		if (big) best.decay = std::min(best.decay, 0.6);
		seat(best);
		buildings.push_back(best);
		for (int j = 0; j < LaneCells; ++j)
			for (int i = 0; i < LaneCells; ++i)
				if (distanceToBox(boxOf(best, 0), { (i + 0.5) * LaneCell - Half, (j + 0.5) * LaneCell - Half }) < 95) blocked[(size_t)j * LaneCells + i] = 1;
		const double width = type == BuildingType::Barn || big ? 110 : 75;
		double half = 0;
		if (distanceToLane(best.door, &half) > half + 60 && !joinToLanes(best.door, false, width) && distanceToLane(best.door) > 500)
		{
			buildings.pop_back();                              // no way to it: the place stays empty
			return false;
		}
		return true;
	}
	void Plan::seat(Building& b)
	{
		double front = 0, all = 0;
		const V2 in = b.right.side();
		for (int k = 0; k < 5; ++k) front += groundAt(b.middle + b.right * (b.width * (k - 2) * 0.2) - in * (b.depth / 2 + 90)) / 5;
		for (int k = 0; k < 25; ++k) all += groundAt(b.middle + b.right * (b.width * (k % 5 - 2) * 0.24) + in * (b.depth * (k / 5 - 2) * 0.24)) / 25;
		b.floor = std::max(0.7 * front + 0.3 * all + 22, groundAt(b.door) - 12);      // never down a bank from the lane at its door
		for (int k = -2; k <= 2; ++k) b.floor = std::max(b.floor, groundAt(b.door + b.right * (b.width * k * 0.2)) - 30);      // the door may be in any bay
		// The ground is levelled for the house, and falls or rises back to the land around it.
		const double level = b.floor - 16, fall = 380;
		const Box box = boxOf(b, 70);
		const double reach = 0.5 * std::sqrt(b.width * b.width + b.depth * b.depth) + 70 + fall;
		const int i0 = std::max(0, (int)((b.middle.x - reach + Half) / Spacing)), i1 = std::min(Nodes - 1, (int)((b.middle.x + reach + Half) / Spacing) + 1);
		const int j0 = std::max(0, (int)((b.middle.y - reach + Half) / Spacing)), j1 = std::min(Nodes - 1, (int)((b.middle.y + reach + Half) / Spacing) + 1);
		for (int j = j0; j <= j1; ++j)
			for (int i = i0; i <= i1; ++i)
			{
				const double d = distanceToBox(box, { i * Spacing - Half, j * Spacing - Half });
				if (d >= fall) continue;
				const size_t c = (size_t)j * Nodes + i;
				const double w = (1 - smooth(d / fall)) * (d <= 40 ? 1 : 1 - lock[c]);
				height[c] = (float)lerp(height[c], level, w);
				// What is built later leaves this ground alone, and the strip along the front, where the door will be.
				const V2 from = V2{ i * Spacing - Half, j * Spacing - Half } - b.door;
				if (d <= 40 || (std::fabs(from.dot(b.right)) < b.width / 2 && std::fabs(from.dot(in)) < 90)) lock[c] = 1.0f;
			}
	}

	// ---- Building them ----------------------------------------------------------------------------------------------

	void Plan::raise(int index)
	{
		Random r(hashOf(seed, 50, (uint64_t)index));
		// The village has a taste of its own: one wall and one roof that most of its houses share.
		Random taste(hashOf(seed, 51));
		static const Material WallKinds[] = { OldBrick, RedBrick, ClayPlaster, GreyPlaster, Ashlar, GreyStone, FieldStone, WhiteBrick, OldBrick };
		const Material usual = WallKinds[taste.pick(9)], second = WallKinds[taste.pick(9)];
		const Material usualRoof = taste.chance(0.65) ? ClayTile : SlateTile;

		buildings[index].firstPanel = (int)panels.size();
		const Building b = buildings[index];
		const V2 right = b.right, in = b.right.side();
		const V2 corner = b.middle - right * (b.width / 2) - in * (b.depth / 2);
		const auto at = [&](double a, double d, double z) { const V2 p = corner + right * a + in * d; return V3{ p.x, p.y, b.floor + z }; };
		const V3 R = flat(right), I = flat(in);
		const double W = b.width, D = b.depth, decay = b.decay;
		const bool ruin = decay > 0.86 && b.type != BuildingType::Hall;
		const bool timber = b.type == BuildingType::Barn || b.type == BuildingType::Shed;
		const auto wood = [&](double p) { return r.chance(p) ? RottenWood : Pine; };

		Material wall = r.chance(0.62) ? usual : r.chance(0.6) ? second : WallKinds[r.pick(9)];
		if (b.type == BuildingType::Hall) wall = Ashlar;
		if (timber) wall = decay > 0.5 || r.chance(0.5) ? RottenWood : PaintedPlanks;
		const bool plaster = wall == ClayPlaster || wall == GreyPlaster;
		const Material core = plaster ? OldBrick : wall == Ashlar ? Rock : wall == PaintedPlanks ? Pine : wall;
		const Material inside = timber ? wall : wall == Ashlar && (b.type == BuildingType::Hall || r.chance(0.3)) ? Ashlar : r.chance(0.6) ? GreyPlaster : ClayPlaster;
		const Material roof = timber && r.chance(0.55) ? RottenWood : r.chance(0.85) ? usualRoof : ClayTile;
		const bool stony = wall == Ashlar || wall == GreyStone || wall == FieldStone;
		const double T = timber ? 8 : stony ? 44 : r.chance(0.5) ? 32 : 36;
		const double storey = b.type == BuildingType::Barn ? 340 : b.type == BuildingType::Hall ? 320 : b.type == BuildingType::Shed ? 220 : 268;
		const double loft = b.storeys == 1 && !timber && !ruin && r.chance(0.3) ? 60 : 0;                 // a knee wall
		const double H = storey * b.storeys + loft + (b.storeys == 2 ? 0 : 0);
		const double pitch = (b.type == BuildingType::Hall ? r.range(42, 50) : timber ? r.range(30, 40) : r.range(36, 47)) * Pi / 180;
		const double tanP = std::tan(pitch), cosP = std::cos(pitch), sinP = std::sin(pitch);

		// Foundations: from the floor down into the lowest ground around the house.  The earth is packed behind them: only their near half breaks off.
		double base = 1e18;
		for (int k = 0; k <= 24; ++k)
			for (const V2 p : { corner + right * (W * k / 24), corner + right * (W * k / 24) + in * D, corner + in * (D * k / 24), corner + in * (D * k / 24) + right * W })
				base = std::min(base, groundAt(p));
		buildings[index].base = base;
		// The ground beside it may still give way to a lane (easeLanes), so they reach as deep as the land a few steps out.
		double low = base;
		for (int k = 0; k <= 12; ++k)
			for (const V2 p : { corner + right * (W * k / 12) - in * 150, corner + right * (W * k / 12) + in * (D + 150), corner + in * (D * k / 12) - right * 150, corner + in * (D * k / 12) + right * (W + 150) })
				low = std::min(low, groundAt(p));
		const double deep = b.floor - low + 40, F = std::max(T + 10, 26.0), rim = F - 6;      // rim: how far they reach into the house
		const auto footing = [&](V3 o, V3 u, V3 n, double width)
		{
			Panel p; p.kind = Kind::Wall; p.building = index; p.origin = o; p.U = u; p.V = Up; p.N = n;
			p.width = width; p.height = deep; p.thick = F; p.front = p.back = p.core = stony ? wall : Cobble; p.fixed = p.grounded = true;
			add(p);
		};
		footing(at(-6, -6, -deep), R, I * -1, W + 12);
		footing(at(-6, D + 6, -deep), R, I, W + 12);
		// All tops lie at the height of the floor, so no two of them, and no floor, may lie over each other: that flickers.
		footing(at(-6, rim, -deep), I, R * -1, D - 2 * rim);
		footing(at(W + 6, rim, -deep), I, R, D - 2 * rim);
		{
			Panel p; p.kind = Kind::Floor; p.building = index; p.origin = at(rim, rim, 0); p.U = R; p.V = I; p.N = Up;
			p.width = W - 2 * rim; p.height = D - 2 * rim; p.thick = 12; p.grounded = true;
			p.front = timber ? Soil : b.type == BuildingType::Hall ? Ashlar : r.chance(0.7) ? FloorPlanks : Cobble; p.back = p.core = p.front;
			p.fixed = p.front == Soil;
			add(p);
			if (!p.fixed)
			{                                                                 // the bare earth it is laid on
				p.origin = at(rim, rim, -12); p.thick = 10; p.fixed = true; p.front = p.back = p.core = Soil;
				add(p);
			}
		}

		// Openings: the front has a door and windows in regular bays, the other sides a few windows.
		struct Window { int wall; Rect at; bool door; };
		std::vector<Window> windows;
		const double doorWide = b.type == BuildingType::Barn ? 240 : b.type == BuildingType::Hall ? 180 : b.type == BuildingType::Shed ? 92 : 104;
		const double doorTall = b.type == BuildingType::Barn ? 272 : b.type == BuildingType::Hall ? 248 : b.type == BuildingType::Shed ? 192 : 208;
		const int bays = std::max(1, (int)((W - 120) / (b.type == BuildingType::Hall ? 260 : 215)));
		const int doorBay = b.type == BuildingType::Hall || b.type == BuildingType::Barn ? bays / 2 : r.pick(bays);
		const double bay = (W - 120) / bays;
		double doorAt = 0;
		for (int s = 0; s < b.storeys; ++s)
			for (int k = 0; k < bays; ++k)
			{
				const double mid = cells(60 + bay * (k + 0.5));
				if (s == 0 && k == doorBay)
				{
					doorAt = mid;
					windows.push_back({ 0, { mid - doorWide / 2, 0, mid + doorWide / 2, doorTall }, true });
				}
				else if (!timber && r.chance(0.86))
				{
					const double w = b.type == BuildingType::Hall ? 104 : 88, h = b.type == BuildingType::Hall ? 168 : s ? 100 : 116, sill = cells(s * storey + (s ? 88 : 92));
					windows.push_back({ 0, { mid - w / 2, sill, mid + w / 2, sill + h }, false });
				}
			}
		const auto sideWindows = [&](int which, double length, double chance)
		{
			for (int s = 0; s < b.storeys; ++s)
			{
				const int n = std::max(1, (int)(length / 300));
				for (int k = 0; k < n; ++k)
					if (r.chance(chance))
					{
						const double mid = cells(length * (k + 0.5) / n + r.range(-20, 20)), sill = cells(s * storey + 96), w = timber ? 72 : 80, h = timber ? 72 : 100;
						if (mid - w / 2 > 48 && mid + w / 2 < length - 48) windows.push_back({ which, { mid - w / 2, sill, mid + w / 2, sill + h }, false });
					}
			}
		};
		sideWindows(1, W, timber ? 0.15 : 0.4);
		const int chimneySide = r.chance(0.5) ? 2 : 3;
		const bool chimney = !timber;
		sideWindows(chimneySide == 2 ? 3 : 2, D - 2 * T, timber ? 0.1 : 0.55);

		// The walls.  The side walls carry the gables; the front and back go up into the thickness of the roof.
		const auto decayed = [&](Panel& p, double chance, double least, double most, int tries)
		{
			for (int k = 0; k < tries; ++k)
				if (r.chance(chance))
				{
					const bool atTop = p.kind == Kind::Wall && r.chance(0.7);
					const double u = r.range(0, p.width), v = atTop ? p.topAt(u) - r.range(-10, 60) : r.range(0, p.height);
					p.holes.push_back({ u, v, r.range(least, most) });
				}
		};
		const double thick = roof == RottenWood ? 8 : roof == SlateTile ? 7 : 10;      // of the roof: tiles on boards
		const double rise = ruin ? 0.55 * T * tanP : std::min(0.55 * T * tanP, thick / cosP - 5);      // never out of it; a ruin has none, and its rafters lean on the wall alone
		int walls[4];
		for (int k = 0; k < 4; ++k)
		{
			Panel p; p.kind = Kind::Wall; p.building = index; p.V = Up; p.thick = T; p.front = wall; p.back = inside; p.core = core; p.grounded = true;
			p.grainAlongU = 0;                                       // boards of a timber wall stand upright
			if (k < 2)
			{
				p.origin = k == 0 ? at(0, 0, 0) : at(0, D, 0); p.U = R; p.N = k == 0 ? I * -1 : I; p.width = W; p.height = cells(H + rise);
			}
			else
			{
				p.origin = k == 2 ? at(0, T, 0) : at(W, T, 0); p.U = I; p.N = k == 2 ? R * -1 : R; p.width = D - 2 * T;
				const double low = H + T * tanP, peak = H + D / 2 * tanP;
				p.height = cells(peak);
				p.top = { { 0, low }, { (D - 2 * T) / 2, peak }, { D - 2 * T, low } };
			}
			for (const Window& w : windows) if (w.wall == k) p.openings.push_back(w.at);
			if (ruin) p.raggedTop = r.range(90, 0.62 * H);
			else if (decay > 0.62 && r.chance(0.35)) p.raggedTop = r.range(10, 50);
			decayed(p, 0.30 * decay * decay, 28, 80, 2);
			walls[k] = add(p);
		}
		(void)walls;

		// Doors, shutters, sills and lintels.
		for (const Window& w : windows)
		{
			const V3 out = w.wall == 0 ? I * -1 : w.wall == 1 ? I : w.wall == 2 ? R * -1 : R;
			const V3 along = w.wall < 2 ? R : I;
			const V3 o = w.wall == 0 ? at(0, 0, 0) : w.wall == 1 ? at(0, D, 0) : w.wall == 2 ? at(0, T, 0) : at(W, T, 0);
			const double wide = w.at.u1 - w.at.u0, tall = w.at.v1 - w.at.v0;
			const Material trim = stony || r.chance(0.25) ? Ashlar : wood(decay * 0.8);
			if (!timber)
			{
				Panel p; p.kind = Kind::Trim; p.building = index; p.U = along; p.V = Up; p.N = out; p.front = p.back = p.core = trim;
				p.origin = o + along * (w.at.u0 - 16) + Up * w.at.v1 + out * 3; p.width = wide + 32; p.height = 20; p.thick = std::min(T, 14.0);
				if (!ruin || w.at.v1 < 230) add(p);
				if (!w.door)
				{
					p.origin = o + along * (w.at.u0 - 8) + Up * (w.at.v0 - 8) + out * 7; p.width = wide + 16; p.height = 8; p.thick = std::min(T + 7, 26.0);
					add(p);
				}
			}
			const bool two = !w.door || wide > 150;
			for (int side = 0; side < (two ? 2 : 1); ++side)
			{
				if (r.chance(w.door ? 0.1 + 0.35 * decay : 0.3 + 0.5 * decay) || (timber && !w.door)) continue;   // fallen off long ago
				Panel p; p.kind = Kind::Door; p.building = index; p.V = Up; p.grainAlongU = 0;
				p.front = p.back = decay > 0.6 && r.chance(0.6) ? RottenWood : PaintedPlanks; p.core = p.front == RottenWood ? RottenWood : Pine;
				p.width = two ? wide / 2 - 2 : wide - 4; p.height = tall - (w.door ? 4 : 2); p.thick = w.door ? 6 : 4;
				const bool left = side == 0;
				// A door opens inwards, shutters open outwards; some stand ajar, some were left shut.
				const double open = (w.door ? (r.chance(0.14) ? 0 : 72 + 0.9 * (r.range(72, 112) - 72)) : (r.chance(0.12) ? 0 : 120 + 0.875 * (r.range(120, 176) - 120))) * Pi / 180;
				// A door hangs at the inner face of the wall and a shutter before the outer one, clear of the stones that stand out of it
				// (Slab::raise, up to 4.2 cm): neither reaches into the wall when it is open.
				const V3 hinge = o + along * (left ? w.at.u0 + 2 : w.at.u1 - 2) + Up * (w.at.v0 + 2) + out * (w.door ? -T - 1 : 4.5);
				const V3 way = along * (left ? 1 : -1), swing = w.door ? out * -1 : out;
				p.origin = hinge;
				p.shut = way; p.swing = swing; p.openTo(open);
				add(p);
			}
		}

		// The roof: two slopes that meet at the ridge, on rafters and a ridge beam.
		const double eave = timber ? 28 : 36, verge = 26;
		const Material beam = wood(decay);
		const bool roofed = !ruin;
		const double ridge = H + D / 2 * tanP;
		if (roofed || r.chance(0.6))
		{
			Panel p; p.kind = Kind::Beam; p.building = index; p.front = p.back = p.core = beam;
			p.origin = at(T * 0.4, D / 2 - 8, ridge - 26); p.U = R; p.V = Up; p.N = I * -1; p.width = W - 0.8 * T; p.height = 20; p.thick = 16;
			add(p);
		}
		const int rafters = std::max(3, (int)((W - 2 * T) / 135) + 1);
		for (int k = 0; k < rafters; ++k)
			for (int s = 0; s < 2; ++s)
			{
				if (r.chance(ruin ? 0.55 : 0.12 * decay)) continue;
				const double a = T + 8 + (W - 2 * T - 16) * k / (rafters - 1.0) - 5 + s;      // a pair crosses at the ridge: not in one plane
				const V3 up = (s == 0 ? I : I * -1) * cosP + Up * sinP, n = Up * cosP - (s == 0 ? I : I * -1) * sinP;
				Panel p; p.kind = Kind::Beam; p.building = index; p.front = p.back = p.core = beam;
				// under the slope: from the wall's top to the ridge
				p.origin = at(a, s == 0 ? T * 0.5 : D - T * 0.5, H + T * 0.5 * tanP) - n * 0.5; p.U = R; p.V = up; p.N = n;
				p.width = 12; p.height = (D / 2 - T * 0.5) / cosP - 6; p.thick = 14; p.grainAlongU = 0;
				add(p);
			}
		if (roofed)
			for (int s = 0; s < 2; ++s)
			{
				const V3 slope = s == 0 ? I : I * -1;
				Panel p; p.kind = Kind::Roof; p.building = index; p.U = R; p.V = slope * cosP + Up * sinP; p.N = Up * cosP - slope * sinP;
				p.front = roof; p.back = p.core = roof == RottenWood ? RottenWood : FloorPlanks;      // tiles, nailed to boards
				p.thick = thick; p.width = W + 2 * verge; p.height = (D / 2 + eave) / cosP + thick * std::min(tanP, 1.0) * 0.8;
				p.origin = at(-verge + s, s == 0 ? -eave : D + eave, H - eave * tanP) + p.N * thick;      // 1 cm along, so that their ends are not in one plane
				p.grainAlongU = roof == RottenWood ? 0 : 1;                      // the boards lie across the rafters
				decayed(p, clamp(0.15 + 0.85 * decay, 0, 0.9), 34, 60 + 110 * decay, 3);
				if (decay > 0.45 && r.chance(0.5)) p.raggedTop = r.range(10, 70) * decay;
				add(p);
			}
		if (roofed && roof != RottenWood)
		{
			Panel p; p.kind = Kind::Trim; p.building = index; p.front = p.back = p.core = roof == SlateTile ? SlateTile : ClayTile;
			const double z = ridge + thick / cosP - 5;
			p.origin = at(-verge, D / 2 - 11, z); p.U = R; p.V = Up; p.N = I * -1; p.width = W + 2 * verge; p.height = 12; p.thick = 22;
			if (decay < 0.75) add(p);
		}

		// Where nothing may stand, as boxes in (along the front, into the house): on which storey, or -1 for all of them.
		struct Zone { double a0, d0, a1, d1; };
		std::vector<Zone> zones{ { doorAt - doorWide / 2 - 34, 0, doorAt + doorWide / 2 + 34, T + doorWide + 96 } };
		std::vector<int> freeOn{ 0 };
		bool upstairs = false;
		// Upper floors on beams, and stairs up to them along the back wall.
		for (int s = 1; s < b.storeys && !(ruin && r.chance(0.7)); ++s)
		{
			const double z = s * storey, rail = 92, steps = std::ceil(storey / 19.0), riseEach = storey / steps, run = 27, length = steps * run;
			const double well = std::min(length - 16, (212 / riseEach) * run + 40);      // the head of someone climbing stays clear of the floor above
			const bool stairs = W - 2 * T > length + 130;
			const bool toRight = r.chance(0.5);
			const double a0 = toRight ? W - T - 40 - length : T + 40 + length;          // foot of the stairs
			const double way = toRight ? 1 : -1;
			Panel p; p.kind = Kind::Floor; p.building = index; p.origin = at(T, T, z); p.U = R; p.V = I; p.N = Up;
			p.width = W - 2 * T; p.height = D - 2 * T; p.thick = 6; p.front = p.back = FloorPlanks; p.core = Pine; p.grainAlongU = 1;
			if (stairs)
			{
				const double e = a0 + way * length, f = a0 + way * (length - well);
				p.openings.push_back({ cells(std::min(e, f) - T), cells(D - 2 * T - rail - 8), cells(std::max(e, f) - T), D - 2 * T });
			}
			decayed(p, 0.25 + 0.5 * decay, 30, 55 + 70 * decay, 2);
			add(p);
			const int joists = std::max(2, (int)((W - 2 * T) / 115));
			for (int k = 0; k < joists; ++k)
			{
				Panel j; j.kind = Kind::Beam; j.building = index; j.front = j.back = j.core = wood(decay * 0.7);
				const double a = T + (W - 2 * T) * (k + 0.5) / joists;
				double far = D - 1.4 * T;
				if (stairs)
				{
					const double e = a0 + way * length, f = a0 + way * (length - well);
					if (a > std::min(e, f) - 10 && a < std::max(e, f) + 10) far = D - T - rail - 10;     // stops at the stair well
				}
				j.origin = at(a - 6, 0.4 * T, z - 6); j.U = I; j.V = Up * -1; j.N = R * -1; j.width = far; j.height = 18; j.thick = 12;
				add(j);
			}
			if (stairs)
			{
				upstairs = true;
				const double e = a0 + way * length;
				zones.push_back({ std::min(a0 - way * 110, e), D - T - rail - 14, std::max(a0 - way * 110, e), D }); freeOn.push_back(s - 1);
				zones.push_back({ std::min(a0, e + way * 100), D - T - rail - 90, std::max(a0, e + way * 100), D }); freeOn.push_back(s);
				const Material tread = wood(decay * 0.6);
				for (int side = 0; side < 2; ++side)
				{
					const V3 up = (R * (way * run) + Up * riseEach).unit(), n = (Up * run - R * (way * riseEach)).unit();
					Panel q; q.kind = Kind::Beam; q.building = index; q.front = q.back = q.core = tread; q.grounded = true;
					q.U = up; q.V = n; q.N = side == 0 ? I * -1 : I; q.width = std::sqrt(length * length + storey * storey) - 8; q.height = 24; q.thick = 5;
					q.origin = at(a0, side == 0 ? D - T - rail : D - T - 6, 0) - n * 16; add(q);
				}
				bool missing = false;                                          // never two in a row: it can still be climbed
				for (int k = 1; k <= (int)steps; ++k)
				{
					missing = !missing && k < (int)steps && r.chance(0.16 * decay);
					if (missing) continue;
					Panel q; q.kind = Kind::Step; q.building = index; q.front = q.back = q.core = tread; q.U = I; q.V = R * way; q.N = Up; q.grainAlongU = 1;
					q.origin = at(a0 + way * (k - 1) * run, D - T - rail + 3, k * riseEach); q.width = rail - 8; q.height = k < (int)steps ? run + 5 : run - 2; q.thick = 5;      // the last one ends at the floor
					add(q);
				}
			}
		}

		// A wall between two rooms.
		if (!timber && W > 700 && !ruin)
		{
			const double a = cells(W * r.range(0.4, 0.62)), len = D - 2 * T, gap = cells(r.range(40, len - 260));
			const bool clashes = std::fabs(a - doorAt) < doorWide / 2 + 24 || b.storeys > 1;            // the stairs need the room
			if (!clashes)
			{
				Panel p; p.kind = Kind::Wall; p.building = index; p.origin = at(a, T, 0); p.U = I; p.V = Up; p.N = R * -1; p.width = len; p.thick = 14;
				p.height = std::min(storey, H); p.front = p.back = GreyPlaster; p.core = RedBrick; p.grounded = true;
				p.openings.push_back({ gap, 0, gap + 92, 204 });
				decayed(p, 0.5 * decay, 30, 80, 2);
				add(p);
				zones.push_back({ a - 8, 0, a + 22, D }); freeOn.push_back(0);
				zones.push_back({ a - 100, T + gap - 8, a + 114, T + gap + 100 }); freeOn.push_back(0);
			}
		}
		// Posts of a timber building.
		if (timber)
			for (int k = 0; k < 6; ++k)
			{
				const double a = k % 3 == 0 ? T : k % 3 == 1 ? W / 2 - 8 : W - T - 16, d = k < 3 ? T : D - T - 16;
				if (k == 1) continue;                                                            // the door is there
				zones.push_back({ a - 2, d - 2, a + 18, d + 18 }); freeOn.push_back(0);
				Panel p; p.kind = Kind::Beam; p.building = index; p.front = p.back = p.core = wood(decay); p.origin = at(a, d, 0); p.U = R; p.V = Up; p.N = I * -1;
				p.width = 16; p.height = H - 4; p.thick = 16; p.grounded = true; p.grainAlongU = 0; add(p);
			}
		if (chimney)
		{
			const double wide = 84, out = 44, tall = ridge + r.range(60, 110);
			Panel p; p.kind = Kind::Chimney; p.building = index; p.U = I; p.V = Up; p.N = chimneySide == 2 ? R * -1 : R;
			p.origin = at(chimneySide == 2 ? -out : W + out, D / 2 - wide / 2, 4 - deep); p.width = wide; p.height = tall + deep - 4; p.thick = out;
			p.front = p.back = p.core = wall == Ashlar || r.chance(0.4) ? Ashlar : plaster ? OldBrick : wall; p.grounded = true;
			if (ruin || r.chance(decay * 0.7)) p.raggedTop = r.range(20, 160) * (ruin ? 1.8 : 1);
			add(p);
		}

		buildings[index].door = corner + right * doorAt - in * 130;                                     // the doorway itself, not the middle of the front

		// Steps up to the door where the ground lies lower.
		const double ground = groundAt(corner + right * doorAt - in * 60), up = b.floor - ground;
		if (up > 24)
		{
			const int n = (int)std::ceil(up / 18.0);
			for (int k = 0; k < n; ++k)
			{
				Panel p; p.kind = Kind::Step; p.building = index; p.U = R; p.V = I * -1; p.N = Up; p.grounded = true;
				p.origin = at(doorAt - doorWide / 2 - 16, -7 - k * 30, -up * k / n - (k ? 0 : 2)); p.width = doorWide + 32; p.height = 32; p.thick = std::max(20.0, up - up * k / n + 16);
				p.front = p.back = p.core = wall == Ashlar ? Ashlar : Cobble;
				add(p);
			}
		}
		// What was left behind.  Everything is made of boards and stones that break like the house itself, and stands on
		// the floor below it: with the floor it goes too.  Ways stay free, and Tests/plan_test.cpp walks them.
		Random f(hashOf(seed, 52, (uint64_t)index));
		using Spot = Zone;
		const size_t ways = zones.size();
		std::vector<Spot> taken = zones;
		const auto place = [&](Spot q, int storeyNo, double gap)
		{
			if (q.a0 < T + 5 || q.d0 < T + 5 || q.a1 > W - T - 5 || q.d1 > D - T - 5) return false;
			for (size_t k = 0; k < taken.size(); ++k)
			{
				if (freeOn[k] != storeyNo && freeOn[k] >= 0) continue;
				const Spot& o = taken[k];
				const double g = k < ways ? 6 : gap;
				if (q.a0 < o.a1 + g && o.a0 < q.a1 + g && q.d0 < o.d1 + g && o.d0 < q.d1 + g) return false;
			}
			taken.push_back(q); freeOn.push_back(storeyNo);
			return true;
		};
		const auto part = [&](V3 origin, V3 U, V3 V, V3 N, double width, double height, double thick, Material m, double along, bool onGround)
		{
			Panel p; p.kind = Kind::Prop; p.building = index; p.origin = origin; p.U = U; p.V = V; p.N = N;
			p.width = width; p.height = height; p.thick = thick; p.front = p.back = p.core = m; p.grainAlongU = along; p.grounded = onGround;
			add(p);
		};
		const auto old = [&] { return f.chance(0.15 + 0.6 * decay) ? RottenWood : Pine; };
		const auto lost = [&](double k = 1) { return f.chance(k * (0.03 + 0.30 * decay * decay)); };
		// A thing `wide` along X and `deep` along Y, whose near left corner stands at (a, d) of a storey.
		struct Frame { V3 o, X, Y; bool low; };
		const auto from = [&](const Frame& q, double x, double y, double z) { return q.o + q.X * x + q.Y * y + Up * z; };
		const auto flatBoard = [&](const Frame& q, double x, double y, double top, double wide, double deep, double thick, Material m) { part(from(q, x, y, top), q.X, q.Y, Up, wide, deep, thick, m, 1, false); };
		const auto post = [&](const Frame& q, double x, double y, double tall, double size, Material m) { part(from(q, x, y, 0), q.X, Up, q.Y * -1, size, tall, size, m, 0, q.low); };
		const auto endBoard = [&](const Frame& q, double x, double y, double deep, double tall, double thick, Material m) { part(from(q, x, y, 0), q.Y, Up, q.X * -1, deep, tall, thick, m, 0, q.low); };

		const auto bench = [&](const Frame& q, double wide, bool withBack)
		{
			const Material m = old();
			endBoard(q, 8, 0, 32, 40, 5, m); endBoard(q, wide - 13, 0, 32, 40, 5, m);
			flatBoard(q, 0, 0, 45, wide, 32, 5, m);
			if (withBack) { endBoard(q, 0, 32, 4, 88, 4, m); endBoard(q, wide - 4, 32, 4, 88, 4, m); part(from(q, 4, 32, 60), q.X, Up, q.Y * -1, wide - 8, 24, 4, m, 1, false); }
		};
		const auto table = [&](const Frame& q, double wide, double deep)
		{
			const Material m = old();
			for (int k = 0; k < 4; ++k) if (!lost(0.5)) post(q, k & 1 ? wide - 16 : 8, k & 2 ? deep - 16 : 8, 72, 8, m);
			flatBoard(q, 0, 0, 77, wide, deep, 5, m);
		};
		const auto bed = [&](const Frame& q)
		{
			const Material m = old();
			endBoard(q, 0, 0, 92, 96, 5, m); endBoard(q, 195, 0, 92, 60, 5, m);
			flatBoard(q, 5, 0, 40, 188, 92, 5, m);
			if (!lost()) part(from(q, 6, 6, 52), q.X, q.Y, Up, 184, 80, 12, DryGrass, 1, false);         // a straw mattress
		};
		const auto shelf = [&](const Frame& q)
		{
			const Material m = old();
			endBoard(q, 0, 0, 32, 184, 4, m); endBoard(q, 112, 0, 32, 184, 4, m);
			for (int k = 0; k < 5; ++k) if (!lost(1.6)) flatBoard(q, 4, 0, 14 + 41 * k, 108, 32, 3, m);
		};
		const auto barrel = [&](const Frame& q)
		{
			const Material m = old();
			const double radius = 26;
			for (int k = 0; k < 8; ++k)
			{
				if (lost(0.7)) continue;
				const double a = k * Pi / 4;
				const V3 n = q.X * std::cos(a) + q.Y * std::sin(a), u = q.Y * std::cos(a) - q.X * std::sin(a);
				part(from(q, radius, radius, 0) + n * radius - u * 10.4, u, Up, n, 20.8, 84, 3, m, 0, q.low);
			}
			if (!lost(1.5)) flatBoard(q, radius - 18, radius - 18, 76, 36, 36, 3, m);
		};
		const auto crate = [&](const Frame& q, double s) { part(q.o, q.X, Up, q.Y * -1, s, s, s, old(), 1, q.low); };
		const auto bale = [&](const Frame& q, double z) { part(from(q, 0, 0, z), q.X, Up, q.Y * -1, 104, 44, 52, DryGrass, 1, z < 1); };

		// Tries a spot along a wall (with its back to it) or free in the room.  Returns the frame it stands in.
		const auto settleDown = [&](double wide, double deep, int storeyNo, bool atWall, double gap, Frame& out)
		{
			for (int k = 0; k < 14; ++k)
			{
				const int side = atWall ? f.pick(4) : 0;
				const bool turned = atWall ? side > 1 : f.chance(0.35);
				const double A = turned ? deep : wide, B = turned ? wide : deep;                       // along the front, into the house
				double a = f.range(T + 8, std::max(T + 8, W - T - 8 - A)), d = f.range(T + 8, std::max(T + 8, D - T - 8 - B));
				if (atWall) { if (side == 0) d = T + 7; if (side == 1) d = D - T - 7 - B; if (side == 2) a = T + 7; if (side == 3) a = W - T - 7 - A; }
				if (!place({ a, d, a + A, d + B }, storeyNo, gap)) continue;
				// its far side (Y) towards the wall
				const V3 X = turned ? I : R, Y = turned ? (side == 2 ? R * -1 : R) : (atWall && side == 0 ? I * -1 : I);
				out = { at(turned && side == 2 ? a + A : a, !turned && atWall && side == 0 ? d + B : d, storeyNo * storey), X, Y, storeyNo == 0 };
				return true;
			}
			return false;
		};

		const double kept = ruin ? 0.35 : 1 - 0.45 * decay;                    // how much of it is still there
		Frame q;
		if (!timber && chimney && !ruin)
		{
			// The hearth, at the foot of the chimney.
			const bool left = chimneySide == 2;
			const double mid = D / 2, face = left ? T : W - T;
			if (place(left ? Spot{ T + 5, mid - 72, T + 70, mid + 72 } : Spot{ W - T - 70, mid - 72, W - T - 5, mid + 72 }, 0, 40))
			{
				const V3 N = left ? R : R * -1;
				const Material m = wall == RedBrick ? RedBrick : Ashlar;
				const auto hearth = [&](double d, double z, double wide, double tall, double deep, Material what) { part(at(face, d, z) + N * deep, I, Up, N, wide, tall, deep, what, 1, z < 1); };
				hearth(mid - 68, 0, 24, 108, 36, m); hearth(mid + 44, 0, 24, 108, 36, m);
				hearth(mid - 72, 108, 144, 28, 42, Ashlar);
			}
		}
		if (b.type == BuildingType::Hall)
		{
			// Benches in rows, and a long table at the far end.
			const double middle = W / 2;
			for (int row = 0; row < 7; ++row)
				for (const int side : { -1, 1 })
				{
					const double wide = std::min(190.0, middle - T - 80), d = T + 250 + row * 104, a = side < 0 ? middle - 62 - wide : middle + 62;
					if (wide < 90 || d + 36 > D - T - 190 || !f.chance(0.35 + 0.65 * kept)) continue;
					if (place({ a, d, a + wide, d + 36 }, 0, 30)) bench({ at(a, d, 0) + R * wide + I * 36, R * -1, I * -1, true }, wide, true);
				}
			if (place({ middle - 110, D - T - 150, middle + 110, D - T - 70 }, 0, 30)) table({ at(middle - 110, D - T - 150, 0), R, I, true }, 220, 80);
		}
		else if (timber)
		{
			for (int k = 0, n = b.type == BuildingType::Barn ? 2 + f.pick(4) : f.pick(2); k < n; ++k)
				if (settleDown(212, 54, 0, true, 34, q))
				{
					bale(q, 0);
					Frame other = q; other.o = q.o + q.X * 106; bale(other, 0);
					if (f.chance(0.6)) { Frame top = q; top.o = q.o + q.X * 50; bale(top, 44); }
				}
			if (f.chance(kept) && settleDown(120, 34, 0, true, 60, q)) shelf(q);
		}
		else
		{
			for (int s = 0; s < b.storeys && !(ruin && s); ++s)
			{
				if (s ? !upstairs : false) break;
				const bool sleeps = s > 0 || b.storeys == 1;
				if (s == 0 && f.chance(kept) && settleDown(160, 152, 0, false, 62, q))
				{
					Frame t = q; t.o = from(q, 0, 38, 0); table(t, 160, 76);
					if (!lost(1.5)) bench({ from(q, 144, 34, 0), q.X * -1, q.Y * -1, true }, 128, false);
					if (!lost(1.5)) bench({ from(q, 16, 118, 0), q.X, q.Y, true }, 128, false);
				}
				for (int k = 0, n = sleeps ? 1 + f.pick(b.storeys > 1 ? 3 : 2) : 0; k < n; ++k)
					if (f.chance(kept) && settleDown(200, 94, s, true, 62, q)) bed(q);
				for (int k = 0; k < 2; ++k)
					if (f.chance(0.75 * kept) && settleDown(120, 34, s, true, 60, q)) shelf(q);
			}
		}
		for (int k = 0, n = f.pick(b.type == BuildingType::Hall ? 2 : 4); k < n; ++k)
			if (f.chance(0.5 + 0.5 * kept) && settleDown(54, 54, 0, true, k ? 8 : 40, q)) barrel(q);
		for (int k = 0, n = f.pick(4); k < n; ++k)
		{
			const double s = 4 * std::round(f.range(44, 72) / 4);
			if (settleDown(s, s, 0, true, 10, q)) crate(q, s);
		}
	}

	/** A lane may pass ground that a house had taken first, at another height: there a wedge of earth stood in the lane.
	 *  The land around such a place relaxes into a gentle ramp; the ground at walls, doors and stairs stays. */
	void Plan::easeLanes()
	{
		std::vector<uint8_t> kind((size_t)Nodes * Nodes, 0);                     // 1 may move, 2 stays
		const auto mark = [&](V2 p, double reach, const auto& what)
		{
			for (int j = std::max(1, (int)((p.y - reach + Half) / Spacing)); j <= std::min(Nodes - 2, (int)((p.y + reach + Half) / Spacing) + 1); ++j)
				for (int i = std::max(1, (int)((p.x - reach + Half) / Spacing)); i <= std::min(Nodes - 2, (int)((p.x + reach + Half) / Spacing) + 1); ++i)
					what(kind[(size_t)j * Nodes + i], V2{ i * Spacing - Half, j * Spacing - Half });
		};
		std::vector<LanePoint*> off;
		for (Lane& l : lanes)
			for (LanePoint& q : l.points)
				if (!q.stairs && std::max(std::fabs(q.p.x), std::fabs(q.p.y)) < Half - 300 && std::fabs(groundAt(q.p) - q.z) > 15)
				{
					off.push_back(&q);
					mark(q.p, 600, [&](uint8_t& k, V2 at) { if ((at - q.p).length() < 600) k = 1; });
				}
		if (off.empty()) return;
		for (const Lane& l : lanes)
			for (const LanePoint& q : l.points)
				if (q.stairs) mark(q.p, q.half + 110, [&](uint8_t& k, V2 at) { if ((at - q.p).length() < q.half + 110) k = 2; });
		for (const Building& b : buildings)
		{
			const Box walls = boxOf(b, 0);
			const V2 in = b.right.side();
			mark(b.middle, 0.5 * std::hypot(b.width, b.depth) + 300, [&](uint8_t& k, V2 at)
			{
				const V2 from = at - b.door;
				if (distanceToBox(walls, at) < 60 || (std::fabs(from.dot(b.right)) < 130 && std::fabs(from.dot(in)) < 100)) k = 2;
			});
		}
		for (int turn = 0; turn < 150; ++turn)
			for (int j = 1; j + 1 < Nodes; ++j)
				for (int i = 1; i + 1 < Nodes; ++i)
				{
					const size_t c = (size_t)j * Nodes + i;
					if (kind[c] == 1) height[c] = 0.25f * (height[c - 1] + height[c + 1] + height[c - Nodes] + height[c + Nodes]);
				}
		for (Lane& l : lanes)
			for (LanePoint& q : l.points)
			{
				const int i = (int)std::lround((q.p.x + Half) / Spacing), j = (int)std::lround((q.p.y + Half) / Spacing);
				if (!q.stairs && i >= 0 && j >= 0 && i < Nodes && j < Nodes && kind[(size_t)j * Nodes + i]) q.z = groundAt(q.p);
			}
	}

	void Plan::addStairs()
	{
		Random r(hashOf(seed, 60));
		const Material stone = r.chance(0.5) ? Cobble : Ashlar;
		for (const Lane& l : lanes)
		{
			const size_t n = l.points.size();
			for (size_t i = 0; i < n;)
			{
				if (!l.points[i].stairs) { ++i; continue; }
				size_t j = i;
				while (j + 1 < n && l.points[j + 1].stairs) ++j;
				// A step each time the profile has gone up or down by the height of one.
				const double way = l.points[j].z >= l.points[i].z ? 1 : -1, total = std::fabs(l.points[j].z - l.points[i].z);
				const int count = std::max(1, (int)std::round(total / 17.0));
				const double each = total / count;
				size_t from = i;
				for (int k = 1; k <= count; ++k)
				{
					size_t to = from + 1;
					while (to < j && (l.points[to].z - l.points[i].z) * way < each * k - 1e-6) ++to;
					to = std::min(to, j);
					const V2 a = l.points[from].p, b = l.points[to].p, along = (b - a).unit();
					const double run = (b - a).length();
					if (run < 8) { from = to; continue; }
					const double high = l.points[i].z + way * each * (way > 0 ? k : k - 1);
					Panel p; p.kind = Kind::Step; p.U = flat(along.side()); p.V = flat(along); p.N = Up; p.grounded = true;
					const double wide = 2 * l.points[from].half;
					const V2 o = a - along.side() * (wide / 2) - along * 3;
					p.origin = up3(o, high); p.width = wide; p.height = run + 10; p.thick = 34; p.front = p.back = p.core = stone;
					if (r.chance(0.12)) p.holes.push_back({ r.chance(0.5) ? 0 : wide, r.range(0, run), r.range(16, 34) });
					add(p);
					from = to;
				}
				i = j + 1;
			}
		}
	}

	void Plan::addGardens()
	{
		const int count = (int)buildings.size();
		for (int index = 0; index < count; ++index)
		{
			const Building b = buildings[index];
			Random r(hashOf(seed, 70, (uint64_t)index));
			if (b.type == BuildingType::Hall || !r.chance(0.62)) continue;
			const bool fence = r.chance(0.45);
			const double side = r.range(60, 420), back = r.range(420, 900);
			const V2 in = b.right.side(), c = b.middle + in * (b.depth / 2);
			const V2 corners[4] = { c - b.right * (b.width / 2 + side), c - b.right * (b.width / 2 + side) + in * back, c + b.right * (b.width / 2 + side) + in * back, c + b.right * (b.width / 2 + side) };
			static const Material Dry[] = { Cobble, FieldStone, OldBrick, FieldStone, GreyStone, GreyStone };
			const Material stone = Dry[r.pick(6)];
			std::vector<V2> posts;
			for (int e = 0; e < 3; ++e)
			{
				const V2 a = corners[e], d = corners[e + 1] - a, way = d.unit();
				const int parts = std::max(1, (int)std::round(d.length() / (fence ? 220 : 250)));
				const double each = d.length() / parts;
				for (int k = 0; k < parts; ++k)
				{
					const V2 p0 = a + way * (each * k), p1 = a + way * (each * (k + 1)), m = (p0 + p1) * 0.5;
					double half = 0;
					if (r.chance(0.16 + 0.2 * b.decay)) continue;
					if (insideBuilding(p0, 30) || insideBuilding(p1, 30) || insideBuilding(m, 30) || m.length() > 11500) continue;
					if (bars(p0, p1) || distanceToLane(m, &half) < half + 130 || distanceToLane(p0, &half) < half + 50 || distanceToLane(p1, &half) < half + 50) continue;
					const double z0 = groundAt(p0), z1 = groundAt(p1), low = std::min(z0, z1), high = std::max(z0, z1);
					if (high - low > 130) continue;
					if (fence)
					{
						// A post at either end, unless one stands there already: rails hang on them and on nothing else.
						for (const bool far : { false, true })
						{
							const V2 at = far ? p1 : p0;
							bool there = false;
							for (const V2 q : posts) there |= (q - at).length() < 20;
							if (there) continue;
							posts.push_back(at);
							Panel post; post.kind = Kind::Fence; post.U = flat(way); post.V = Up; post.N = flat(way.side()) * -1; post.grounded = true; post.grainAlongU = 0;
							post.front = post.back = post.core = RottenWood; post.origin = up3(at, (far ? z1 : z0) - 30); post.width = 12; post.height = 150; post.thick = 12;
							add(post);
						}
						const V3 slope = (up3(p1, z1) - up3(p0, z0)).unit();
						for (int s = 0; s < 2; ++s)
						{
							if (r.chance(0.22)) continue;
							Panel rail; rail.kind = Kind::Fence; rail.U = slope; rail.N = flat(way.side()) * -1; rail.V = V3{ -slope.x * slope.z, -slope.y * slope.z, 1 - slope.z * slope.z }.unit();
							rail.front = rail.back = rail.core = RottenWood;
							rail.origin = up3(p0, z0 + 42 + 44 * s) + rail.N * 4; rail.width = each + 10; rail.height = 12; rail.thick = 4;
							add(rail);
						}
					}
					else
					{
						Panel p; p.kind = Kind::Garden; p.U = flat(way); p.V = Up; p.N = flat(way.side()) * -1; p.grounded = true;
						p.front = p.back = p.core = stone; p.origin = up3(p0, low - 30) + p.N * 16; p.width = each + 2; p.height = high - low + 30 + cells(r.range(76, 104)); p.thick = 32;
						p.raggedTop = r.range(6, 46);
						add(p);
					}
				}
			}
		}
	}

	void Plan::addWell()
	{
		Random r(hashOf(seed, 80));
		const double a = r.range(0, 2 * Pi), z = squareHeight;
		const V2 c = square + V2{ std::cos(a), std::sin(a) } * r.range(0, squareRadius * 0.3);
		const double inner = 62, thick = 22, side = 2 * (inner + thick) * std::tan(Pi / 8);
		for (int k = 0; k < 8; ++k)
		{
			const V2 n{ std::cos(k * Pi / 4), std::sin(k * Pi / 4) }, t = n.side();
			Panel p; p.kind = Kind::Garden; p.U = flat(t); p.V = Up; p.N = flat(n); p.grounded = true; p.front = p.back = p.core = Ashlar;
			p.origin = up3(c + n * (inner + thick) - t * (side / 2), z - 30); p.width = side; p.height = 116; p.thick = thick;
			if (r.chance(0.3)) p.raggedTop = r.range(8, 30);
			add(p);
		}
		const V2 t{ 1, 0 };
		for (int s = 0; s < 2; ++s)
		{
			Panel p; p.kind = Kind::Fence; p.U = flat(t); p.V = Up; p.N = flat(t.side()) * -1; p.grounded = true; p.grainAlongU = 0; p.front = p.back = p.core = Pine;
			p.origin = up3(c + t * (s ? inner + 4 : -inner - 18) - t.side() * 7, z - 20); p.width = 14; p.height = 236; p.thick = 14;
			add(p);
		}
		Panel p; p.kind = Kind::Fence; p.U = flat(t); p.V = Up; p.N = flat(t.side()) * -1; p.front = p.back = p.core = Pine;
		p.origin = up3(c - t * (inner + 30) - t.side() * 6, z + 210); p.width = 2 * inner + 60; p.height = 12; p.thick = 12;
		add(p);
	}

	/** Meadows outside the village, with what is left of the dry stone walls around them. */
	void Plan::addFields()
	{
		Random r(hashOf(seed, 85));
		const Material stone = r.chance(0.55) ? GreyStone : FieldStone;
		for (int t = 0; t < 400 && fields.size() < 4; ++t)
		{
			const Lane& l = lanes[r.pick((int)lanes.size())];
			if (!l.mainLane || l.points.size() < 60) continue;
			const size_t k = l.points.size() / 3 + r.pick((int)(l.points.size() * 0.55));
			const V2 along = (l.points[std::min(l.points.size() - 1, k + 12)].p - l.points[k - 12].p).unit();
			Field f;
			f.right = along;
			f.width = r.range(2000, 4000); f.depth = r.range(1600, 3200);
			const double sign = r.chance(0.5) ? 1 : -1;
			f.middle = l.points[k].p + along.side() * (sign * (f.depth / 2 + l.points[k].half + 160));
			if (f.middle.length() + 0.35 * (f.width + f.depth) > 12400) continue;
			const Box box{ f.middle, f.right, f.width / 2, f.depth / 2 };
			bool free = true;
			for (const Building& b : buildings) if (overlap(box, boxOf(b, 200))) { free = false; break; }
			for (const Field& o : fields) if (overlap(box, { o.middle, o.right, o.width / 2 + 200, o.depth / 2 + 200 })) free = false;
			for (const Lane& o : lanes) for (size_t i = 0; i < o.points.size() && free; i += 3) if (distanceToBox(box, o.points[i].p) < o.points[i].half + 40) free = false;
			if (!free) continue;
			fields.push_back(f);
			const V2 a = f.right * (f.width / 2), d = f.right.side() * (f.depth / 2);
			const V2 corners[5] = { f.middle - a - d, f.middle + a - d, f.middle + a + d, f.middle - a + d, f.middle - a - d };
			const int gate = r.pick(4);
			for (int e = 0; e < 4; ++e)
			{
				const V2 side = corners[e + 1] - corners[e], way = side.unit();
				const int parts = std::max(1, (int)std::round(side.length() / 380));
				const double each = side.length() / parts;
				for (int q = 0; q < parts; ++q)
				{
					const V2 p0 = corners[e] + way * (each * q), p1 = p0 + way * each;
					const double z0 = groundAt(p0), z1 = groundAt(p1), low = std::min(z0, z1), high = std::max(z0, z1);
					if ((e == gate && q == parts / 2) || bars(p0, p1) || high - low > 150 || fractal(seed + 87, p0.x / 1500, p0.y / 1500, 2) > 0.22) continue;       // the gate, and where it has gone
					Panel p; p.kind = Kind::Garden; p.U = flat(way); p.V = Up; p.N = flat(way.side()) * -1; p.grounded = true;
					p.front = p.back = p.core = stone; p.origin = up3(p0, low - 40) + p.N * 18; p.width = each + 2; p.height = high - low + 40 + cells(r.range(70, 96)); p.thick = 36;
					p.raggedTop = r.range(14, 60);
					add(p);
				}
			}
		}
	}
	/** Whether a wall from a to b would stand in front of somebody's door. */
	bool Plan::bars(V2 a, V2 b) const
	{
		const V2 d = b - a;
		for (const Building& o : buildings)
			for (const double out : { 0.0, 110.0, 220.0 })
			{
				const V2 p = o.door - o.right.side() * out;
				const double f = clamp((p - a).dot(d) / std::max(1.0, d.dot(d)), 0, 1);
				if ((a + d * f - p).length() < 175) return true;
			}
		return false;
	}
	bool Plan::insideField(V2 p, double margin) const
	{
		for (const Field& f : fields)
		{
			const V2 d = p - f.middle;
			if (std::fabs(d.dot(f.right)) < f.width / 2 + margin && std::fabs(d.dot(f.right.side())) < f.depth / 2 + margin) return true;
		}
		return false;
	}

	/** Orchards in rows behind some houses, woods where the village ends, and a few trees and bushes in between. */
	void Plan::addPlants()
	{
		Random r(hashOf(seed, 90));
		const auto stands = [&](V2 p, PlantType type, double apart)
		{
			double half = 0;
			const bool bush = type == PlantType::Bush;
			const double lane = distanceToLane(p, &half) - half;
			if (p.length() > 12700 || lane < (bush ? 60 : 170) || insideBuilding(p, bush ? 45 : 260) || insideField(p, 60)) return false;
			for (const Plant& o : plants) if ((V2{ o.at.x, o.at.y } - p).length() < apart) return false;
			return true;
		};
		const auto put = [&](PlantType type, V2 p, double height) { plants.push_back({ type, up3(p, groundAt(p)), height, (uint32_t)(r.next() >> 32) }); };
		int orchards = 0;
		for (const Building& b : buildings)
		{
			if (orchards >= 2 || b.type == BuildingType::Hall || b.type == BuildingType::Shed || !r.chance(0.3)) continue;
			const V2 in = b.right.side(), first = b.middle + in * (b.depth / 2 + 420) - b.right * 700;
			std::vector<V2> places;
			for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) { const V2 p = first + b.right * (i * 470.0 + r.range(-35, 35)) + in * (j * 470.0 + r.range(-35, 35)); if (stands(p, PlantType::Tree, 300)) places.push_back(p); }
			if (places.size() < 11) continue;
			++orchards;
			for (const V2 p : places) if (!r.chance(0.18)) put(r.chance(0.3) ? PlantType::DeadTree : PlantType::Tree, p, r.range(330, 460));
		}
		for (int k = 0; k < 2600 && plants.size() < 330; ++k)
		{
			const double a = r.range(0, 2 * Pi), d = 12700 * std::sqrt(r.unit());
			const V2 p{ d * std::cos(a), d * std::sin(a) };
			double near = 1e9;
			for (const Building& b : buildings) near = std::min(near, distanceToBox(boxOf(b, 0), p));
			// A wood keeps its distance from the houses and has an edge; in the village a tree here and there.
			const double wood = fractal(seed + 41, p.x / 4200, p.y / 4200, 2) + 0.5 * smoothstep(1500, 6000, near) - 0.42;
			const bool woods = wood > 0 && near > 1400;
			if (!woods && !r.chance(0.10)) continue;
			const PlantType type = r.chance(woods ? 0.25 : 0.5) ? PlantType::Bush : r.chance(0.35) ? PlantType::DeadTree : PlantType::Tree;
			if (!stands(p, type, type == PlantType::Bush ? 150 : woods ? 290 : 380)) continue;
			put(type, p, type == PlantType::Bush ? r.range(60, 150) : r.range(480, 950));
		}
	}

	double Plan::wildGrass(V2 p) const { return smoothstep(0.26, 0.70, 0.30 + 0.75 * (0.5 + 0.5 * fractal(seed + 61, p.x / 900, p.y / 900, 2))); }
	double Plan::bareRock(double slope) { return smoothstep(0.55, 0.95, slope); }

	void Plan::paintGround()
	{
		cover.assign((size_t)Nodes * Nodes, { 0, 0, 0, 0 });
		std::vector<float> away((size_t)Nodes * Nodes, 1e9f), mainAway = away;
		for (const Lane& l : lanes)
			for (size_t k = 0; k < l.points.size(); ++k)
			{
				const LanePoint& q = l.points[k];
				const double reach = q.half + 500;
				const int i0 = std::max(0, (int)((q.p.x - reach + Half) / Spacing)), i1 = std::min(Nodes - 1, (int)((q.p.x + reach + Half) / Spacing) + 1);
				const int j0 = std::max(0, (int)((q.p.y - reach + Half) / Spacing)), j1 = std::min(Nodes - 1, (int)((q.p.y + reach + Half) / Spacing) + 1);
				for (int j = j0; j <= j1; ++j)
					for (int i = i0; i <= i1; ++i)
					{
						const float d = (float)((V2{ i * Spacing - Half, j * Spacing - Half } - q.p).length() - q.half);
						float& a = (l.mainLane ? mainAway : away)[(size_t)j * Nodes + i];
						a = std::min(a, d);
					}
			}
		for (int j = 0; j < Nodes; ++j)
			for (int i = 0; i < Nodes; ++i)
			{
				const V2 p{ i * Spacing - Half, j * Spacing - Half };
				const size_t c = (size_t)j * Nodes + i;
				const double wear = 0.5 + 0.5 * fractal(seed + 61, p.x / 900, p.y / 900, 2);
				const double plaza = (p - square).length() - squareRadius, paved = std::min<double>(mainAway[c], plaza);
				// Out of the village the stones are lost under dirt, before the map ends.
				const double kept = 1 - smoothstep(Half - 3000, Half - 700, std::max(std::fabs(p.x), std::fabs(p.y)) + 500 * noise(seed + 64, p.x / 500, p.y / 500));
				const double cobble = kept * (1 - smoothstep(-40, 90, paved)) * (paved < -200 ? 1 : 0.55 + 0.45 * smoothstep(0.2, 0.55, wear));
				const double trail = (1 - smoothstep(-20, 160, std::min<double>(away[c], paved))) * (1 - cobble);
				double yard = 1e9;
				for (const Building& b : buildings)
					if ((b.middle - p).length() < 1400) yard = std::min(yard, distanceToBox(boxOf(b, 0), p));
				const double worn = std::max(trail, 0.35 * (1 - smoothstep(40, 260, yard)));
				const double meadow = insideField(p, 0) ? 1 : 0;
				const double grass = clamp((1 - cobble) * (1 - worn) * std::max(0.96 * meadow, wildGrass(p)), 0, 1);
				const int i0 = std::max(i - 1, 0), i1 = std::min(i + 1, Nodes - 1), j0 = std::max(j - 1, 0), j1 = std::min(j + 1, Nodes - 1);
				const double sx = (height[(size_t)j * Nodes + i1] - height[(size_t)j * Nodes + i0]) / ((i1 - i0) * Spacing), sy = (height[(size_t)j1 * Nodes + i] - height[(size_t)j0 * Nodes + i]) / ((j1 - j0) * Spacing);
				const double rock = bareRock(std::sqrt(sx * sx + sy * sy)) * (1 - cobble);
				const auto byte = [](double v) { return (uint8_t)std::lround(clamp(v, 0, 1) * 255); };
				cover[c] = { byte(cobble), byte(trail * (1 - rock)), byte(grass * (1 - rock)), byte(rock) };
			}
	}

	// ---- What rests on what -----------------------------------------------------------------------------------------

	void Plan::findContacts()
	{
		const auto rank = [](Kind k)
		{
			switch (k)
			{
			case Kind::Wall: case Kind::Chimney: return 0;
			case Kind::Beam: return 1;
			case Kind::Floor: return 2;
			case Kind::Roof: return 3;
			default: return 4;
			}
		};
		struct Extent { V3 low, high; };
		const auto extent = [](const Panel& p)
		{
			Extent e{ { 1e18, 1e18, 1e18 }, { -1e18, -1e18, -1e18 } };
			for (int k = 0; k < 8; ++k)
			{
				const V3 c = p.at(k & 1 ? p.width : 0, k & 2 ? p.height : 0, k & 4 ? p.thick : 0);
				e.low = { std::min(e.low.x, c.x), std::min(e.low.y, c.y), std::min(e.low.z, c.z) };
				e.high = { std::max(e.high.x, c.x), std::max(e.high.y, c.y), std::max(e.high.z, c.z) };
			}
			return e;
		};
		// Out of doors: the rails of a fence, and the beam over the well, hang on their posts.
		for (size_t i = 0; i < panels.size(); ++i)
		{
			const Panel& p = panels[i];
			if (p.kind != Kind::Fence || p.building >= 0 || p.grounded) continue;
			for (size_t k = 0; k < panels.size(); ++k)
			{
				const Panel& q = panels[k];
				if (q.kind != Kind::Fence || q.building >= 0 || !q.grounded || (q.origin - p.origin).length() > p.width + q.height + 40) continue;
				double u0 = 1e18, u1 = -1e18; V2 on;
				for (double u = 2; u < p.width; u += 2)
				{
					const V3 d = p.at(u, 0.5 * p.height, 0.5 * p.thick) - q.origin;
					const double a = d.dot(q.U), v = d.dot(q.V), t = -d.dot(q.N);
					if (a < -8 || a > q.width + 8 || v < 0 || v > q.height + 0.5 * p.height || t < -8 || t > q.thick + 8) continue;
					u0 = std::min(u0, u); u1 = std::max(u1, u); on = { clamp(a, 1, q.width - 1), clamp(v, 1, q.height - 1) };
				}
				if (u1 >= u0) contacts.push_back({ (int)i, (int)k, { 0.5 * (u0 + u1), 0.5 * p.height }, on });
			}
		}
		for (Building& b : buildings)
		{
			std::vector<Extent> box(b.numPanels);
			b.low = { 1e18, 1e18, 1e18 }; b.high = { -1e18, -1e18, -1e18 };
			for (int k = 0; k < b.numPanels; ++k)
			{
				box[k] = extent(panels[b.firstPanel + k]);
				b.low = { std::min(b.low.x, box[k].low.x), std::min(b.low.y, box[k].low.y), std::min(b.low.z, box[k].low.z) };
				b.high = { std::max(b.high.x, box[k].high.x), std::max(b.high.y, box[k].high.y), std::max(b.high.z, box[k].high.z) };
			}
			// Doors and shutters hang on two hinges in the wall beside their opening, and on nothing else they may touch.
			std::vector<char> hinged(b.numPanels, 0);
			for (int k = 0; k < b.numPanels; ++k)
			{
				const Panel& p = panels[b.firstPanel + k];
				if (p.kind != Kind::Door || p.swing.length() < 0.5) continue;
				for (int m = 0; m < b.numPanels; ++m)
				{
					const Panel& q = panels[b.firstPanel + m];
					if (q.kind != Kind::Wall || q.fixed || std::fabs(q.N.dot(p.swing)) < 0.9) continue;
					for (const double share : { 0.15, 0.85 })
					{
						const V3 d = p.at(0, share * p.height) - p.shut * 6 - q.origin;
						const double u = d.dot(q.U), v = d.dot(q.V), t = -d.dot(q.N);
						if (u < 0 || v < 0 || t < -12 || u > q.width || t > q.thick + 12 || v > q.topAt(u)) continue;
						bool gap = false;
						for (const Rect& o : q.openings) if (u > o.u0 && u < o.u1 && v > o.v0 && v < o.v1) gap = true;
						if (gap) continue;
						contacts.push_back({ b.firstPanel + k, b.firstPanel + m, { 2, share * p.height }, { u, v } });
						hinged[k] = 1;
					}
				}
			}
			for (int k = 0; k < b.numPanels; ++k)
			{
				if (hinged[k]) continue;
				const Panel& p = panels[b.firstPanel + k];
				// Places along the edges, a little outside, in the middle of the thickness and near both faces.
				struct Place { double u, v, ou, ov; };
				std::vector<Place> edge;
				const int nu = std::max(2, (int)std::ceil(p.width / 40)), nv = std::max(2, (int)std::ceil(p.height / 40));
				for (int i = 0; i <= nu; ++i)
				{
					const double u = clamp(p.width * i / nu, 2, p.width - 2);
					edge.push_back({ u, 2, 0, -7 });
					edge.push_back({ u, p.topAt(u) - 2, 0, 7 });
				}
				for (int i = 1; i < nv; ++i)
				{
					const double v = p.height * i / nv;
					if (v < p.topAt(0)) edge.push_back({ 2, v, -7, 0 });
					if (v < p.topAt(p.width)) edge.push_back({ p.width - 2, v, 7, 0 });
				}
				for (int m = 0; m < b.numPanels; ++m)
				{
					if (m == k || hinged[m]) continue;
					const Panel& q = panels[b.firstPanel + m];
					const Extent &A = box[k], &B = box[m];
					if (A.low.x > B.high.x + 10 || B.low.x > A.high.x + 10 || A.low.y > B.high.y + 10 || B.low.y > A.high.y + 10 || A.low.z > B.high.z + 10 || B.low.z > A.high.z + 10) continue;
					const int rp = rank(p.kind), rq = rank(q.kind);
					for (const Place& e : edge)
					{
						bool touch = false; V2 on;
						for (const double w : { 0.5, 0.12, 0.88 })
						{
							const V3 d = p.at(e.u + e.ou, e.v + e.ov, p.thick * w) - q.origin;
							const double u = d.dot(q.U), v = d.dot(q.V), t = -d.dot(q.N);
							if (u < -3 || v < -3 || t < -4 || u > q.width + 3 || t > q.thick + 4 || v > q.topAt(u) + 3) continue;
							bool gap = false;
							for (const Rect& o : q.openings) if (u > o.u0 + 2 && u < o.u1 - 2 && v > o.v0 + 2 && v < o.v1 - 2) gap = true;
							if (gap) continue;
							touch = true; on = { clamp(u, 1, q.width - 1), clamp(v, 1, q.topAt(u) - 1) };
							break;
						}
						if (!touch) continue;
						const V2 here{ e.u, e.v };
						const int ip = b.firstPanel + k, iq = b.firstPanel + m;
						// Steps, sills and doors do not carry each other; the boards of a table do.
						const bool both = rq == 4 && rp == 4 && !(p.kind == Kind::Prop && q.kind == Kind::Prop);
						if (rq <= rp && !both) contacts.push_back({ ip, iq, here, on });
						if (rp <= rq && !both) contacts.push_back({ iq, ip, on, here });
					}
				}
			}
		}
	}

	/** Moss likes damp and shade: the sides turned away from the sun, the foot of a wall, old slates. */
	void Plan::growMoss()
	{
		static const V2 Sun{ -0.788, -0.616 };                                  // where it stands (SUN in unreal/setup_village.py)
		const double damp = Random(hashOf(seed, 95)).range(0.7, 1.05);
		for (size_t i = 0; i < panels.size(); ++i)
		{
			Panel& p = panels[i];
			const double own = Random(hashOf(seed, 96, p.building >= 0 ? (uint64_t)p.building : 9000 + i / 9)).range(0, 1);
			const double shade = 0.5 * (1 - (p.N.x * Sun.x + p.N.y * Sun.y)), old = p.building >= 0 ? buildings[p.building].decay : 0.7;
			p.moss = clamp(damp * (0.05 + 0.5 * own + 0.42 * shade + 0.25 * old), 0, 1);
		}
	}

	void Plan::make(uint64_t inSeed, const Settings& settings)
	{
		*this = Plan();
		seed = inSeed;
		{
			Random r(hashOf(seed, 3));
			static const char* First[] = { "Ash", "Bram", "Cold", "Dun", "Elder", "Fen", "Grey", "Holl", "Kest", "Lang", "Mor", "Nether", "Old", "Raven", "Stan", "Thorn", "Wick", "Yar" };
			static const char* Last[] = { "bourne", "by", "combe", "cote", "den", "fell", "ford", "garth", "ham", "holt", "ley", "mere", "stead", "stow", "thwaite", "ton", "wick", "worth" };
			name = std::string(First[r.pick(18)]) + Last[r.pick(18)];
		}
		shapeLand();
		placeSquare();
		Random r(hashOf(seed, 4));
		const int ways = 2 + r.pick(3);
		const double turn = r.range(0, 2 * Pi);
		for (int k = 0; k < ways; ++k)
		{
			const double a = turn + 2 * Pi * (k + r.range(-0.22, 0.22)) / ways;
			joinToLanes(V2{ std::cos(a), std::sin(a) } * 12650, true, r.range(135, 185));       // on past the rim of the map
		}
		placeBuilding(BuildingType::Hall, 1000);
		int barns = 0;
		for (int k = 0; k < settings.houses; ++k)
		{
			Random q(hashOf(seed, 5, (uint64_t)k));
			BuildingType type = q.chance(0.42) ? BuildingType::Cottage : q.chance(0.55) ? BuildingType::House : q.chance(0.45) ? BuildingType::LongHouse : q.chance(0.55) ? BuildingType::Barn : BuildingType::Shed;
			if (type == BuildingType::Barn && ++barns > 3) type = BuildingType::Cottage;
			placeBuilding(type, k);
		}
		addShortcuts();
		// A lane laid after a house may have lifted the ground beside it: none of it comes up through the floor.
		for (const Building& b : buildings)
		{
			const Box box = boxOf(b, 72);
			const double reach = 0.5 * std::hypot(b.width, b.depth) + 100;
			for (int j = std::max(0, (int)((b.middle.y - reach + Half) / Spacing)); j <= std::min(Nodes - 1, (int)((b.middle.y + reach + Half) / Spacing) + 1); ++j)
				for (int i = std::max(0, (int)((b.middle.x - reach + Half) / Spacing)); i <= std::min(Nodes - 1, (int)((b.middle.x + reach + Half) / Spacing) + 1); ++i)
				{
					float& z = height[(size_t)j * Nodes + i];
					if (distanceToBox(box, { i * Spacing - Half, j * Spacing - Half }) <= 0) z = std::min(z, (float)(b.floor - 15));
				}
		}
		for (int k = 0; k < (int)buildings.size(); ++k) raise(k);
		easeLanes();
		addStairs();
		addGardens();
		addWell();
		addFields();
		growMoss();
		addPlants();
		paintGround();
		findContacts();

		// The player comes in along the first main lane and sees the square ahead.
		start = square + V2{ squareRadius * 0.6, 0 };
		for (const Lane& l : lanes)
			if (l.mainLane)
			{
				double best = 1e18;
				for (size_t i = 0; i < l.points.size(); ++i)
				{
					const double d = std::fabs((l.points[i].p - square).length() - squareRadius - 2300);
					if (d < best && !l.points[i].stairs) { best = d; start = l.points[i].p; }
				}
				break;
			}
		const V2 look = (square - start).unit();
		startYaw = std::atan2(look.y, look.x) * 180 / Pi;
	}
}
