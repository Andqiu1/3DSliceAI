// Checks the trees without Unreal: every plant of a few villages is drawn whole and in parts, then felled and cut up blow by blow.
//
//   tree_test               villages 1 to 4
//   tree_test seed 3        one village
#include "../Source/Village/Public/VillageTree.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace village;

static int problems = 0;
static void check(bool good, const char* what, double a = 0, double b = 0)
{
	if (good) return;
	if (++problems <= 30) printf("  %s (%g, %g)\n", what, a, b);
}
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

/** Finite, turned to the side their normals point to, and near the bones. */
static void checkMesh(const Mesh& m, const std::vector<Timber::Bone>& bones, bool wood)
{
	int bad = 0, wrong = 0, far = 0;
	for (const Vertex& v : m.vertices) bad += !std::isfinite(v.x + v.y + v.z + v.nx + v.ny + v.nz + v.s + v.t + v.ax + v.bx);
	for (const uint32_t i : m.indices) bad += i >= m.vertices.size();
	check(!bad, "vertices that are not numbers", bad);
	if (bad || !wood) return;
	for (size_t k = 0; k + 2 < m.indices.size(); k += 3)
	{
		const Vertex &a = m.vertices[m.indices[k]], &b = m.vertices[m.indices[k + 1]], &c = m.vertices[m.indices[k + 2]];
		const V3 n = V3{ b.x - a.x, b.y - a.y, b.z - a.z }.cross(V3{ c.x - a.x, c.y - a.y, c.z - a.z });
		if (n.length() > 1e-2 && n.dot(V3{ a.nx + b.nx + c.nx, a.ny + b.ny + c.ny, a.nz + b.nz + c.nz }) > 0) ++wrong;
	}
	check(wrong * 50 <= (int)m.indices.size() / 3, "triangles turned the wrong way", wrong, m.indices.size() / 3.0);
	for (size_t k = 0; k < m.vertices.size(); k += 5)
	{
		const V3 p{ m.vertices[k].x, m.vertices[k].y, m.vertices[k].z };
		double best = 1e9;
		for (const Timber::Bone& b : bones) { const V3 d = b.b - b.a; const double f = std::min(1.0, std::max(0.0, (p - b.a).dot(d) / d.dot(d))); best = std::min(best, (p - b.a - d * f).length() - std::max(b.ra, b.rb)); }
		far += best > 260;
	}
	check(!far, "wood far from its bones", far, (double)m.vertices.size());
}

int main(int argc, char** argv)
{
	const int only = argc > 2 && !strcmp(argv[1], "seed") ? atoi(argv[2]) : 0;
	for (int seed = only ? only : 1; seed <= (only ? only : 4); ++seed)
	{
		Plan plan; plan.make(seed);
		Random r(seed * 31);
		int trees = 0, bushes = 0, limbsOff = 0; double blows = 0, slowest = 0, sum = 0, drawn = 0, heavy = 0, most = 0; size_t triangles = 0;
		for (int k = 0; k < (int)plan.plants.size(); ++k)
		{
			const Plant& t = plan.plants[k];
			Mesh wood, leaves; Timber shape;
			growPlant(plan, k, { 0, 0, 0 }, nullptr, &wood, &leaves, &shape);
			if (k % 9 == 0)
			{                                                                 // a leaf keeps its picture, wherever the plant is drawn from
				Mesh other, same; growPlant(plan, k, { 812.3, -3301.7, 55 }, nullptr, &other, &same, nullptr);
				int changed = same.vertices.size() != leaves.vertices.size();
				for (size_t v = 0; !changed && v < leaves.vertices.size(); ++v) changed += leaves.vertices[v].s != same.vertices[v].s || leaves.vertices[v].t != same.vertices[v].t;
				check(!changed, "leaves with other pictures when drawn from elsewhere", changed);
			}
			TreePart whole; whole.plant = k;
			double all = 0;
			const auto bones = bonesOf(shape, whole, true, &all);
			checkMesh(wood, bones, true); checkMesh(leaves, bones, false);
			if (t.type == PlantType::Bush)
			{
				++bushes;
				std::vector<TreePart> off; std::vector<Crumb> crumbs;
				check(chop(plan, whole, { 0, 0, 40 }, { 1, 0, 0 }, Tool::Axe, 1, k, off, crumbs) && off.size() == 1, "a bush that stays");
				if (off.size() != 1) continue;
				double low = 0, high = 0;
				bonesOf(shape, whole, true, &low); bonesOf(shape, off[0], true, &high);
				check(std::fabs(low + high - all) < 1e-6 * all, "wood lost from a bush", low + high, all);
				Mesh a, b; growPlant(plan, k, { 0, 0, 0 }, &off[0], &a, &b, nullptr); checkMesh(a, bones, true);
				check(b.vertices.size() * 10 >= leaves.vertices.size() * 6, "a bush without its leaves", (double)b.vertices.size(), (double)leaves.vertices.size());
				for (int n = 0; n < 9 && !off[0].empty(); ++n) { std::vector<TreePart> more; chop(plan, off[0], { 0, 0, 40 }, { 1, 0, 0 }, Tool::Axe, 1, n, more, crumbs); }
				check(off[0].empty(), "a bush that cannot be broken up");
				continue;
			}
			++trees;
			heavy += all * 0.0007; most = std::max(most, all * 0.0007);
			// Down it comes, struck at the height of a hip.
			const double angle = r.range(0, 6.28318);
			const V3 way{ std::cos(angle), std::sin(angle), 0 };
			std::vector<TreePart> off; std::vector<Crumb> crumbs;
			int n = 0;
			for (; n < 40 && off.empty(); ++n)
			{
				const double at = 95 / shape.length;
				chop(plan, whole, shape.middle(at) - way * shape.radius(at), way, Tool::Axe, 1, n, off, crumbs);
				if (!off.empty() && off[0].limb >= 0) off.clear();
				if (off.empty()) { Mesh m; growPlant(plan, k, { 0, 0, 0 }, &whole, &m, nullptr, nullptr); checkMesh(m, bones, true); }
			}
			blows += n; slowest = std::max(slowest, (double)n);
			check(off.size() == 1 && whole.notches.empty() && whole.to == off[0].from && whole.toTurn == off[0].fromTurn, "a tree that does not fall", n);
			if (off.size() != 1) continue;
			// Then into logs and limbs, until nothing is left of it.
			std::vector<TreePart> rest{ whole, off[0] };
			for (int b = 0; b < 900 && !rest.empty(); ++b)
			{
				const int which = r.pick((int)rest.size());
				double volume = 0;
				const auto own = bonesOf(shape, rest[which], true, &volume);
				if (own.empty()) { check(false, "a part without wood"); break; }
				const Timber::Bone& q = own[r.pick((int)own.size())];
				const V3 dir = V3{ r.range(-1, 1), r.range(-1, 1), r.range(-1, 1) }.unit(), side = (dir - (q.b - q.a).unit() * dir.dot((q.b - q.a).unit())).unit();
				std::vector<TreePart> more;
				const bool changed = chop(plan, rest[which], q.a + (q.b - q.a) * r.unit() - side * q.ra, side, r.chance(0.8) ? Tool::Axe : Tool::Pickaxe, r.range(0.5, 1.5), b, more, crumbs);
				double after = 0; bonesOf(shape, rest[which], true, &after);
				for (const TreePart& p : more) { double v; bonesOf(shape, p, true, &v); after += v; limbsOff += p.limb >= 0; }
				check(rest[which].empty() || std::fabs(after - volume) < 1e-6 * all, "wood lost", after, volume);
				if (changed && !rest[which].empty() && k % 4 == 0)
				{
					Mesh a, c; const double began = now(); growPlant(plan, k, { 0, 0, 0 }, &rest[which], &a, &c, nullptr); drawn += now() - began; sum += 1; triangles += a.indices.size() / 3;
					checkMesh(a, own, true);
				}
				for (const TreePart& p : more) rest.push_back(p);
				if (rest[which].empty()) rest.erase(rest.begin() + which);
				if (crumbs.size() > 5000) crumbs.clear();
			}
		}
		printf("seed %d: %d trees of %.0f kg (at most %.0f), %d bushes; %.1f blows with the axe to fell one (at most %.0f), %d limbs cut off; %.2f ms and %.0f triangles to draw a part; %d problems\n",
			seed, trees, heavy / std::max(1, trees), most, bushes, blows / std::max(1, trees), slowest, limbsOff, drawn / std::max(1.0, sum), triangles / std::max(1.0, sum), problems);
	}
	return problems != 0;
}
