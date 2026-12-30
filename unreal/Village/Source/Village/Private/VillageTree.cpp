#include "VillageTree.h"

#include "VillageDraw.h"

namespace village
{
	using namespace draw;

	namespace
	{
		constexpr double Foot = 12;                       // the foot is this far below the ground
		constexpr uint8_t Grown = 8;                      // "broken": not made of boards

		/** The uneven face of a cut, seen from the trunk's middle: low on the side it was cut from, with splinters.  Both halves have the same one. */
		double cutHeight(const V3& p, const V3& from, double radius, uint64_t salt)
		{
			return -0.42 * p.dot(from) + 0.20 * radius * noise(salt + 7, (p.x + 0.4 * p.z) / 2.6, (p.y - 0.3 * p.z) / 2.6);
		}

		struct Growing
		{
			const TreePart* part = nullptr;
			Timber* shape = nullptr;
			bool leafy = false, plain = false;
			Color color{ 0, 0, 0 };
			uint64_t salt = 0;
			Random& r;
			int leaves = 0;                               // so many so far, drawn or not
		};

		/** A stretch of round wood, from f0 to f1 of the way from a to b.  Its ends may be cut faces, and it may be notched. */
		struct Stretch
		{
			V3 a, b, way, x, y;
			double ra, rb, length, turn, s0, s1;          // s0, s1: where on the trunk its ends are
			int sides;
			double radius(double s) const { return ra + (rb - ra) * (s - s0) / (s1 - s0); }
			V3 middle(double s) const { return a + (b - a) * ((s - s0) / (s1 - s0)); }
		};
		V3 across(const V3& way, double turn)
		{
			const V3 d{ std::cos(turn), std::sin(turn), 0 }, e = d - way * d.dot(way);
			return e.length() > 0.05 ? e.unit() : way.cross({ 0, 1, 0 }).unit();
		}

		void bark(Mesh& m, const Stretch& t, double from, double to, const Notch* cut, double half, const TreePart* part, uint64_t salt)
		{
			const double tile = stuffOf(RottenWood).tile, round = std::max(0.12, 2 * Pi * t.ra / tile);
			const V3 open = cut ? across(t.way, cut->turn) : V3{ 0, 0, 0 };
			struct Point { V3 p, n; bool bare; };
			const auto point = [&](double s, int k)
			{
				const double w = 2 * Pi * k / t.sides, full = t.radius(s);
				const V3 n = t.x * std::cos(w) + t.y * std::sin(w);
				double r = full, up = 0;
				if (cut)
				{
					const double c = n.dot(open), left = std::max(0.12 * full, full - cut->depth * std::max(0.0, 1 - std::fabs(s - cut->at) / half));
					if (c > 1e-3) r = std::min(r, left / c);
				}
				if (part && part->from > 0 && s <= part->from) up = cutHeight(n * full, across(t.way, part->fromTurn), full, salt);
				if (part && part->to < 1 && s >= part->to) up = cutHeight(n * full, across(t.way, part->toTurn), full, salt);
				return Point{ t.middle(s) + n * r + t.way * up, n, r < 0.985 * full };
			};
			for (int k = 0; k < t.sides; ++k)
			{
				const Point q[4] = { point(from, k), point(from, k + 1), point(to, k), point(to, k + 1) };
				const bool bare = q[0].bare || q[1].bare || q[2].bare || q[3].bare;
				const Material of = bare ? Pine : RottenWood;
				V3 flat = (q[1].p - q[0].p).cross(q[2].p - q[0].p) + (q[3].p - q[1].p).cross(q[2].p - q[1].p);
				if (flat.length() < 1e-6) continue;
				flat = flat.unit();
				if (flat.dot(q[0].n + q[1].n) < 0) flat = flat * -1;
				uint32_t at[4];
				for (int e = 0; e < 4; ++e)
				{
					const int c = k + (e & 1);
					const double w = 2 * Pi * c / t.sides, s = e < 2 ? from : to;
					// The bark's furrows run along the branch, as the grain does up this texture.
					at[e] = put(m, q[e].p, bare ? flat : q[e].n, t.y * std::cos(w) - t.x * std::sin(w), t.way, (double)c / t.sides * round + t.turn, (s - t.s0) / (t.s1 - t.s0) * t.length / tile + t.turn, (uint8_t)of, 235, Grown, 0);
				}
				face(m, at[0], at[1], at[2], flat);
				face(m, at[1], at[3], at[2], flat);
			}
		}

		/** The end grain where it was cut. */
		void endOf(Mesh& m, const V3& middle, const V3& way, const V3& x, const V3& y, double radius, int sides, const V3& from, bool upper, uint64_t salt)
		{
			const double tile = stuffOf(Pine).tile;
			const auto at = [&](double rho, int k)
			{
				const V3 p = (x * std::cos(2 * Pi * k / sides) + y * std::sin(2 * Pi * k / sides)) * (radius * rho);
				return p + way * cutHeight(p, from, radius, salt);
			};
			const auto flat = [&](const V3& a, const V3& b, const V3& c)
			{
				V3 n = (b - a).cross(c - a);
				if (n.length() < 1e-9) return;
				n = n.unit();
				if ((n.dot(way) > 0) != upper) n = n * -1;
				uint32_t i[3]; int e = 0;
				for (const V3& p : { a, b, c }) i[e++] = put(m, middle + p, n, x, y, p.dot(x) / tile, p.dot(y) / tile, (uint8_t)Pine, 235, Grown, 0);
				face(m, i[0], i[1], i[2], n);
			};
			for (int k = 0; k < sides; ++k)
			{
				flat(at(0, 0), at(0.55, k), at(0.55, k + 1));
				flat(at(0.55, k), at(1, k), at(1, k + 1));
				flat(at(0.55, k), at(1, k + 1), at(0.55, k + 1));
			}
		}

		/** A twig with leaves. */
		void leaf(Mesh& m, V3 p, V3 way, V3 up, double size, Color c, double sway, uint64_t salt)
		{
			const V3 side = way.cross(up).unit(), n = (up + V3{ 0, 0, 0.8 }).unit();
			card(m, p, side * size, way * size, n, up, c, sway, sway, 2, Random(salt).pick(40));
		}

		/** `part`: this is the trunk (or a stem of a bush), of which only that is wanted.  `bones` gets its middle line. */
		void branch(Growing& g, Mesh* wood, Mesh* leaves, V3 from, V3 way, double length, double radius, int depth, bool trunk, std::vector<Timber::Bone>* bones)
		{
			Random& r = g.r;
			const TreePart* part = trunk ? g.part : nullptr;
			const double c0 = part ? part->from : 0, c1 = part ? part->to : 1;
			const int parts = depth == 0 ? 4 : depth == 1 ? 3 : 2;
			V3 p = from, w = way;
			double rad = radius;
			for (int k = 0; k < parts; ++k)
			{
				const double bend = depth == 0 ? 0.16 : 0.34;
				w = (w + V3{ r.range(-bend, bend), r.range(-bend, bend), depth == 0 ? 0.08 : r.range(-0.12, 0.26) }).unit();
				const V3 q = p + w * (length / parts);
				const double next = radius * (1 - 0.72 * (k + 1.0) / parts), turn = r.unit();
				if (bones) bones->push_back({ p, q, rad, next });
				Stretch t;
				t.a = p; t.b = q; t.way = w; t.ra = rad; t.rb = next; t.length = length / parts; t.turn = turn;
				t.x = w.cross(std::fabs(w.z) > 0.9 ? V3{ 1, 0, 0 } : V3{ 0, 0, 1 }).unit(); t.y = w.cross(t.x);
				t.s0 = (double)k / parts; t.s1 = (k + 1.0) / parts;
				t.sides = part && depth == 0 ? 14 : depth == 0 ? 8 : depth == 1 ? 5 : 3;
				const double a = std::max(t.s0, c0), b = std::min(t.s1, c1);
				if (wood && a < b && !(part && part->limb >= 0))
				{
					std::vector<double> stops{ a, b };
					const auto half = [&](const Notch& n) { return (0.75 * n.depth + 1.5) / length; };
					if (part && depth == 0)
						for (const Notch& n : part->notches)
							for (const double s : { n.at - half(n), n.at, n.at + half(n) }) if (s > a + 1e-4 && s < b - 1e-4) stops.push_back(s);
					std::sort(stops.begin(), stops.end());
					for (size_t e = 0; e + 1 < stops.size(); ++e)
					{
						const double mid = 0.5 * (stops[e] + stops[e + 1]);
						const Notch* in = nullptr;
						if (part && depth == 0) for (const Notch& n : part->notches) if (std::fabs(mid - n.at) < half(n)) in = &n;
						bark(*wood, t, stops[e], stops[e + 1], in, in ? half(*in) : 1, part, g.salt);
					}
					if (part && c0 > 0 && a == c0) endOf(*wood, t.middle(a), w, t.x, t.y, t.radius(a), t.sides, across(w, part->fromTurn), false, g.salt);
					if (part && c1 < 1 && b == c1) endOf(*wood, t.middle(b), w, t.x, t.y, t.radius(b), t.sides, across(w, part->toTurn), true, g.salt);
				}
				if (depth < (g.plain ? 1 : 2))
				{
					const int count = depth == 0 ? (k == 0 ? 0 : 3) : 2;
					for (int c = 0; c < count; ++c)
					{
						const double around = r.range(0, 2 * Pi), lift = r.range(0.25, 0.9);
						const V3 x = w.cross(V3{ 0.3, 0.1, 1 }).unit(), y = w.cross(x);
						const V3 out = (x * std::cos(around) + y * std::sin(around) + w * lift).unit();
						const double f = r.unit(), at = (k + f) / parts, far = length * r.range(0.32, 0.55), thick = (rad + (next - rad) * f) * 0.55;
						const V3 base = p + (q - p) * f;
						bool here = !part || (at >= c0 && at < c1);
						std::vector<Timber::Bone>* own = nullptr;
						if (depth == 0)
						{
							const int limb = c + 3 * (k - 1);
							if (g.shape) { g.shape->limbs.push_back({ at, {} }); own = &g.shape->limbs.back().bones; }
							if (part)
							{
								const bool off = (part->gone >> limb & 1) != 0;
								if (off && here && wood && part->limb < 0)
								{                                                 // a stub is left of it
									Stretch s;
									s.a = base; s.way = out; s.length = thick + 5; s.b = base + out * s.length; s.ra = thick; s.rb = 0.94 * thick; s.turn = 0; s.s0 = 0; s.s1 = 1; s.sides = 7;
									s.x = out.cross(std::fabs(out.z) > 0.9 ? V3{ 1, 0, 0 } : V3{ 0, 0, 1 }).unit(); s.y = out.cross(s.x);
									bark(*wood, s, 0, 1, nullptr, 1, nullptr, g.salt);
									endOf(*wood, s.b, out, s.x, s.y, s.rb, s.sides, s.x, true, g.salt + limb);
								}
								here = part->limb >= 0 ? part->limb == limb : here && !off;
								if (here && wood && part->limb >= 0)
								{
									const V3 e1 = out.cross(std::fabs(out.z) > 0.9 ? V3{ 1, 0, 0 } : V3{ 0, 0, 1 }).unit();
									endOf(*wood, base, out, e1, out.cross(e1), thick, 7, e1, false, g.salt + limb);
								}
							}
						}
						branch(g, here ? wood : nullptr, here ? leaves : nullptr, base, out, far, thick, depth + 1, false, own);
					}
				}
				if (g.leafy && depth > 0)
					for (int c = 0; c < (g.plain ? 6 : depth == 1 ? 3 : 4); ++c)
					{
						const V3 out = V3{ r.range(-1, 1), r.range(-1, 1), r.range(-0.6, 0.7) }.unit();
						const double shade = r.range(0.65, 1.15), f = r.unit(), lie = r.range(-0.7, 0.7), lean = r.range(-0.7, 0.7), size = r.range(24, 46) * (g.plain ? 1.9 : 1.0), at = (k + f) / parts;
						const int number = g.leaves++;                 // the same leaf has the same picture, whatever else is drawn
						if (leaves && at >= c0 && at < c1) leaf(*leaves, p + (q - p) * f, out, V3{ lie, lean, 1 }.unit(), size, { g.color.r * shade, g.color.g * shade, g.color.b * shade }, 0.5, hashOf(g.salt, 7, (uint64_t)number));
					}
				p = q;
				rad = next;
			}
		}
	}

	V3 Timber::middle(double at) const { const double s = std::min(0.999999, std::max(0.0, at)) * trunk.size(); const Bone& b = trunk[(size_t)s]; return b.a + (b.b - b.a) * (s - (int)s); }
	double Timber::radius(double at) const { const double s = std::min(0.999999, std::max(0.0, at)) * trunk.size(); const Bone& b = trunk[(size_t)s]; return b.ra + (b.rb - b.ra) * (s - (int)s); }
	V3 Timber::way(double at) const { const Bone& b = trunk[(size_t)(std::min(0.999999, std::max(0.0, at)) * trunk.size())]; return (b.b - b.a).unit(); }

	void growPlant(const Plan& plan, int plant, const V3& zero, const TreePart* part, Mesh* wood, Mesh* leaves, Timber* shape)
	{
		static const Color autumn[4] = { { 0.33, 0.24, 0.07 }, { 0.30, 0.16, 0.05 }, { 0.22, 0.22, 0.08 }, { 0.36, 0.29, 0.11 } };
		const Plant& t = plan.plants[plant];
		if (part && part->empty()) return;
		Random r(hashOf(plan.seed, 120, t.salt));
		const V3 at = zero - V3{ 0, 0, Foot };
		Growing g{ part, shape, false, false, autumn[r.pick(4)], hashOf(plan.seed, 121, t.salt), r };
		if (shape) *shape = Timber();
		if (t.type == PlantType::Bush)
		{
			for (int k = 0, n = 5 + r.pick(4); k < n; ++k)
			{
				const double a = r.range(0, 2 * Pi), x = r.range(-9, 9), y = r.range(-9, 9), u = r.range(0.2, 0.9), v = r.range(0.2, 0.9), length = t.height * r.range(0.6, 1.05), thick = r.range(0.8, 1.6);
				g.leafy = r.chance(0.8);
				if (shape) { shape->limbs.push_back({ 0, {} }); shape->length = std::max(shape->length, length); }
				branch(g, wood, leaves, at + V3{ x, y, 0 }, V3{ std::cos(a) * u, std::sin(a) * v, 1 }.unit(), length, thick, 1, true, shape ? &shape->limbs.back().bones : nullptr);
			}
			return;
		}
		const double lean = r.range(0, 0.22), a = r.range(0, 2 * Pi);
		double near = 1e9;                                                // far from every house a tree has fewer twigs and larger leaves
		for (const Building& b : plan.buildings) near = std::min(near, (b.middle - V2{ t.at.x, t.at.y }).length());
		g.plain = near > 2300;
		g.leafy = t.type == PlantType::Tree;
		if (shape) { shape->length = 0.86 * t.height; shape->limbs.reserve(16); }
		branch(g, wood, leaves, at, V3{ lean * std::cos(a), lean * std::sin(a), 1 }.unit(), t.height * 0.86, 0.02 * t.height + 2, 0, true, shape ? &shape->trunk : nullptr);
	}

	std::vector<Timber::Bone> bonesOf(const Timber& shape, const TreePart& part, bool limbs, double* volume)
	{
		std::vector<Timber::Bone> all;
		double sum = 0;
		const auto line = [&](const std::vector<Timber::Bone>& bones, double from, double to, bool wanted)
		{
			const double n = (double)bones.size();
			for (size_t k = 0; k < bones.size(); ++k)
			{
				const double a = std::max(from * n - k, 0.0), b = std::min(to * n - k, 1.0);
				if (a >= b) continue;
				const Timber::Bone& q = bones[k];
				const Timber::Bone o{ q.a + (q.b - q.a) * a, q.a + (q.b - q.a) * b, q.ra + (q.rb - q.ra) * a, q.ra + (q.rb - q.ra) * b };
				sum += Pi / 3 * (o.ra * o.ra + o.ra * o.rb + o.rb * o.rb) * (o.b - o.a).length();
				if (wanted) all.push_back(o);
			}
		};
		if (part.limb < 0) line(shape.trunk, part.from, part.to, true);
		for (size_t k = 0; k < shape.limbs.size(); ++k)
		{
			const Timber::Limb& l = shape.limbs[k];
			if (shape.trunk.empty()) line(l.bones, part.from, part.to, limbs);
			else if (part.limb >= 0 ? part.limb == (int)k : l.at >= part.from && l.at < part.to && !(part.gone >> k & 1)) line(l.bones, 0, 1, limbs || part.limb >= 0);
		}
		if (volume) *volume = sum;
		return all;
	}

	bool chop(const Plan& plan, TreePart& part, const V3& at, const V3& way, Tool tool, double power, uint64_t salt, std::vector<TreePart>& off, std::vector<Crumb>& crumbs)
	{
		Random r(hashOf(salt, 61));
		Timber shape;
		growPlant(plan, part.plant, { 0, 0, 0 }, nullptr, nullptr, nullptr, &shape);
		const double cut = 2.1 * power * Structure::grip(tool, Family::Wood) * (tool == Tool::Hammer ? 0.45 : 1);
		const auto chips = [&](int n, double big)
		{
			for (int k = 0; k < n; ++k)
				crumbs.push_back({ at + V3{ r.range(-3, 3), r.range(-3, 3), r.range(-3, 3) }, way * -r.range(40, 210) + V3{ r.range(-110, 110), r.range(-110, 110), r.range(-60, 150) }, (float)r.range(0.7, big), (uint8_t)(r.chance(0.65) ? Pine : RottenWood) });
		};
		const auto gap = [&](const Timber::Bone& b, double& f)
		{
			const V3 d = b.b - b.a;
			f = std::min(1.0, std::max(0.0, (at - b.a).dot(d) / std::max(1e-9, d.dot(d))));
			return (at - b.a - d * f).length() - (b.ra + (b.rb - b.ra) * f);
		};
		const double turn = std::atan2(-way.y, -way.x);
		part.hurt.resize(std::max<size_t>(shape.limbs.size() + 1, part.hurt.size()), 0.f);
		if (shape.trunk.empty())
		{                                                                 // a bush: one blow has it off the ground, a few more break it up
			chips(7, 1.8);
			if (part.from <= 0)
			{
				if (part.to < 0.5) return false;
				TreePart up = part;
				up.from = part.to = 0.08;
				up.fromTurn = part.toTurn = turn;
				off.push_back(up);
				return true;
			}
			if ((part.hurt[0] += (float)cut) < 6) return false;
			chips(16, 2.6);
			part.to = part.from;
			return true;
		}
		// What of it was hit: the trunk, or which limb?
		double best = 1e18, where = 0; int limb = -1;
		if (part.limb < 0)
			for (size_t k = 0; k < shape.trunk.size(); ++k)
			{
				double f; const double d = gap(shape.trunk[k], f), s = (k + f) / shape.trunk.size();
				if (s > part.from - 0.02 && s < part.to + 0.02 && d < best) { best = d; where = s; }
			}
		for (size_t k = 0; k < shape.limbs.size(); ++k)
		{
			const Timber::Limb& l = shape.limbs[k];
			if (part.limb >= 0 ? part.limb != (int)k : l.at < part.from || l.at >= part.to || (part.gone >> k & 1)) continue;
			for (const Timber::Bone& b : l.bones) { double f; const double d = gap(b, f); if (d < best - 0.5) { best = d; limb = (int)k; } }
		}
		if (limb >= 0)
		{
			chips(6, 1.7);
			const double need = 1.4 * shape.limbs[limb].bones[0].ra;
			if ((part.hurt[limb] += (float)cut) < need) return false;
			part.hurt[limb] = 0;
			if (part.limb >= 0) { chips(18, 2.8); part.limb = -1; part.to = part.from; return true; }      // broken up small
			TreePart one;
			one.plant = part.plant; one.limb = limb;
			off.push_back(one);
			part.gone |= 1ull << limb;
			return true;
		}
		chips(tool == Tool::Axe ? 11 : 5, 2.8);
		const double left = (part.to - part.from) * shape.length, rim = 13;
		if (left < 2 * rim + 4)
		{                                                                 // too short to cut across: it is split into sticks
			if ((part.hurt.back() += (float)cut) < 1.2 * shape.radius(0.5 * (part.from + part.to))) return false;
			chips(26, 3.8);
			part.to = part.from; part.notches.clear();
			return true;
		}
		where = std::min(part.to - rim / shape.length, std::max(part.from + (part.from > 0 ? rim : Foot + 9) / shape.length, where));
		Notch* in = nullptr;
		for (Notch& n : part.notches) if (std::fabs(n.at - where) * shape.length < 24 || (part.notches.size() > 3 && (!in || std::fabs(n.at - where) < std::fabs(in->at - where)))) in = &n;
		if (!in) { part.notches.push_back({ where, turn, 0 }); in = &part.notches.back(); }
		in->depth += cut;
		if (in->depth < 1.05 * shape.radius(in->at)) return true;
		const Notch through = *in;
		const std::vector<Notch> notches = part.notches;
		TreePart up = part;
		up.from = part.to = through.at;
		up.fromTurn = part.toTurn = through.turn;
		part.notches.clear(); up.notches.clear();
		for (const Notch& n : notches) if (n.at != through.at) (n.at < through.at ? part : up).notches.push_back(n);
		off.push_back(up);
		chips(9, 3.2);
		return true;
	}
}
