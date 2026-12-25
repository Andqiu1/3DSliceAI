// Checks the golems without the engine.
//   g++ -std=c++17 -O2 -I../Source/Village/Public -I../Source/Village/Private golem_test.cpp ../Source/Village/Private/VillageGolemBody.cpp ../Source/Village/Private/VillageGolemMind.cpp ../Source/Village/Private/VillageGolemRig.cpp ../Source/Village/Private/VillageBreak.cpp ../Source/Village/Private/VillagePlan.cpp -o golem_test
//   golem_test bodies                     every kind, twenty of each: size, triangles, normals, places in the texture
//   golem_test moves BODYNET              every kind walks, runs, turns, climbs steps and makes every movement: feet, joints and hands
//   golem_test same MINDS BODYNET TRACE   the trace that tests/test_golems.py writes of the yard in src/texsynth/golems.py: the same senses,
//                                         answers and rules here?
//   golem_test live MINDS BODYNET [minutes]     fifteen golems on a lawn, four of them workers: what they do, as text
#include "VillageGolemRig.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>

using namespace village;

static int problems = 0;
static void check(bool ok, const char* what, double a = 0, double b = 0) { if (!ok && ++problems <= 30) std::printf("  PROBLEM %s: %.5f %.5f\n", what, a, b); }

static std::vector<uint8_t> bytesOf(const char* path)
{
	std::vector<uint8_t> b;
	if (FILE* f = std::fopen(path, "rb")) { std::fseek(f, 0, SEEK_END); b.resize((size_t)std::ftell(f)); std::fseek(f, 0, SEEK_SET); if (std::fread(b.data(), 1, b.size(), f) != b.size()) b.clear(); std::fclose(f); }
	return b;
}

static int bodies()
{
	Joints joints; joints.make(1);
	for (int k = 0; k < NumStocks; ++k)
	{
		double low = 1e9, high = 0, ms = 0; size_t most = 0, plain = 0; std::set<size_t> kinds;
		{ GolemBody b; makeGolem((Stock)k, 3, joints, b, true); check(b.tool.indices.size() > 0, "a worker without a tool", k); for (const Vertex& v : b.tool.vertices) check(std::fabs(v.x) < 34 && std::fabs(v.y) < 6 && std::fabs(v.z) < 18, "a tool of an odd size", v.x, v.z); }
		for (uint64_t salt = 0; salt < 20; ++salt)
		{
			GolemBody b, again;
			const auto t0 = std::chrono::steady_clock::now();
			makeGolem((Stock)k, salt, joints, b);
			ms = std::max(ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
			if (salt < 2) { makeGolem((Stock)k, salt, joints, again); for (int p = 0; p < NumLimbs; ++p) check(again.skin[p].vertices.size() == b.skin[p].vertices.size() && !std::memcmp(again.skin[p].vertices.data(), b.skin[p].vertices.data(), b.skin[p].vertices.size() * sizeof(Vertex)), "the same number gives another golem", k, salt); }
			low = std::min(low, b.tall); high = std::max(high, b.tall);
			size_t tris = b.eyes.indices.size() / 3; double foot = 1e9, sum = 0;
			check(b.eyes.indices.size() > 0, "no eyes", k);
			for (int p = 0; p < NumLimbs; ++p)
			{
				check(b.skin[p].indices.size() > 0, "a limb is missing", k, p);
				for (const Mesh* m : { &b.skin[p], &b.paint[p] })
				{
					tris += m->indices.size() / 3;
					for (const uint32_t i : m->indices) if (i >= m->vertices.size()) { check(false, "a triangle points nowhere", k, p); break; }
					for (const Vertex& v : m->vertices)
					{
						const double n = std::sqrt((double)v.nx * v.nx + v.ny * v.ny + v.nz * v.nz), a = std::sqrt((double)v.ax * v.ax + v.ay * v.ay + v.az * v.az);
						check(std::isfinite(v.x + v.y + v.z + v.s + v.t) && std::fabs(n - 1) < 0.02 && std::fabs(a - 1) < 0.05, "a bad vertex", n, a);
						foot = std::min(foot, v.z + b.joint[p].z);
						if (m == &b.skin[p]) check(v.material < NumMaterials && v.spare < 230, "a bad material or moss", v.material, v.spare);
					}
					for (size_t t = 0; m == &b.skin[p] && t + 2 < m->indices.size(); t += 3)        // does it look outwards?
					{
						const Vertex &u = m->vertices[m->indices[t]], &v = m->vertices[m->indices[t + 1]], &w = m->vertices[m->indices[t + 2]];
						const V3 c = V3{ v.x - u.x, v.y - u.y, v.z - u.z }.cross(V3{ w.x - u.x, w.y - u.y, w.z - u.z });
						sum += c.dot(V3{ (double)u.nx + v.nx + w.nx, (double)u.ny + v.ny + w.ny, (double)u.nz + v.nz + w.nz }) < 0 ? 1 : 0;
					}
				}
			}
			size_t all = 0; for (int p = 0; p < NumLimbs; ++p) all += b.skin[p].indices.size() / 3;
			check(sum > 0.97 * all, "triangles look inwards", k, sum / all);
			for (const V3& e : b.eye)                  // nothing of the face lies before an eye
			{
				int before = 0;
				for (const Vertex& v : b.skin[(int)Limb::Head].vertices) before += v.x > e.x + 0.1 && std::hypot(v.y - e.y, v.z - e.z) < 1.0;
				check(before == 0, "an eye is buried", k, before);
			}
			for (int p = 0; p < NumLimbs; ++p) check(p == 0 || (b.joint[p] - b.joint[(int)parentOf((Limb)p)]).length() > 1, "a joint lies in the one above", k, p);
			check(foot > -2 && foot < 1.5, "its feet are not on the ground", k, foot);
			most = std::max(most, tris);
			if (salt < 4)                              // the plainer one, and a worker of both kinds: whole, and light
			{
				GolemBody far[2], works; makeGolem((Stock)k, salt, joints, far[0], false, true); makeGolem((Stock)k, salt, joints, far[1], true, true); makeGolem((Stock)k, salt, joints, works, true, false);
				check(works.tool.indices.size() > 0 && far[1].tool.indices.size() > 0 && b.tool.indices.empty(), "a tool is missing, or too many", k);
				for (const GolemBody& f : far)
				{
					size_t n = 0;
					for (int p = 0; p < NumLimbs; ++p) { n += (f.skin[p].indices.size() + f.paint[p].indices.size()) / 3; check(f.skin[p].indices.size() > 0 && (f.joint[p] - b.joint[p]).length() < 1e-9, "the plain one is another", k, p); }
					plain = std::max(plain, n);
				}
				for (int p = 0; p < NumLimbs; ++p) for (const Vertex& v : works.paint[p].vertices) check(v.spare % 16 == 8, "a paint without a square of its texture", k, v.spare);
			}
			size_t shape = 0; for (const Vertex& v : b.skin[1].vertices) shape = shape * 31 + (size_t)(int64_t)(v.x * 100 + v.y * 7000);
			kinds.insert(shape);
		}
		check(low > 72 && high < 90, "not about 0.8 m tall", low, high);
		check(most < 76000 && plain < 26000, "too many triangles", (double)most, (double)plain);
		check(kinds.size() == 20, "two are alike", k, (double)kinds.size());
		std::printf("%-12s %.0f to %.0f cm, up to %zu triangles (%zu from far off), made in %.1f ms at most\n", nameOf((Stock)k), low, high, most, plain, ms);
	}
	// Earth is worth nothing, and so is what only lies on something: asphalt, carpet, linoleum, leather.  In the other kinds of places
	// metal and glass have no account either, for the golems' networks know the village's eleven.
	const auto worthless = [](Material m) { return stuffOf(m).family == Family::Earth || m == SheetMetal || m == CorrugatedIron || m == RustyMetal || m == Glass; };
	for (int m = 0; m < NumMaterials; ++m) check((stockOf((Material)m) == Stock::Count) == worthless((Material)m), "a material in the wrong account, or one without", m);
	return problems;
}

static const char* MoveNames[NumMoves] = { "ease", "hail", "talk", "heed", "laugh", "palms", "guard", "strike", "duck", "step", "whirl", "sit", "stoop", "bear", "cower", "point", "hug", "swing", "ponder", "cheer" };

/** Every kind walks, runs, turns, climbs, falls, is hit, makes every movement and changes between them, at 30, 60 and 144 pictures a second. */
static int moves(const char* bodyPath)
{
	GolemMotion motion;
	{ const std::vector<uint8_t> b = bytesOf(bodyPath); check(motion.read(b.data(), b.size()), "the body network cannot be read"); if (problems) return problems; }
	Joints joints; joints.make(1);
	double ms = 0; int frames = 0;
	std::map<std::string, double> worst;
	const auto most = [&](const std::string& what, double x) { double& w = worst[what]; w = std::max(w, x); };
	const int Plain = 12;
	for (int k = 0; k < NumStocks; ++k)
	{
		GolemBody b[2]; makeGolem((Stock)k, 5, joints, b[0]); makeGolem((Stock)k, 5, joints, b[1], true);
		for (int run = 0; run < Plain + NumMoves + 8; ++run)
		{
			const double dt = run % 3 == 0 ? 1 / 30.0 : run % 3 == 1 ? 1 / 60.0 : 1 / 144.0;
			const bool steps = run == 6 || run == 7, mixes = run >= Plain + NumMoves;
			const int move = run >= Plain && !mixes ? run - Plain : -1;
			const bool worker = move == (int)Move::Swing || (mixes && run % 2) || run == 2;
			const std::string name = move >= 0 ? MoveNames[move] : mixes ? "changing" : "run " + std::to_string(run);
			const auto ground = [&](const V3& p, double& z, V3& n) { z = steps ? (run == 6 ? 1 : -1) * 9 * std::floor(p.x / 24) : 0; n = V3{ 0, 0, 1 }; return true; };
			GolemRig rig; rig.set(b[worker], (Stock)k, 100 * run + k);
			Random r(hashOf(k, run));
			RigInput in; in.wants.kind = k; in.wants.worker = worker;
			for (double& x : in.wants.self) x = r.range(-1, 1);
			for (double& x : in.wants.tones) x = r.range(-1, 1);
			in.tempo = r.range(0.5, 1.8); if (worker) in.tempo = 0.8;
			rig.stand(in, ground);
			if (run == 11) rig.born();
			V3 was[NumLimbs], sole[2]; bool down[2] = {}, first = true; double palm = 1e9; int now = 0;
			double fast = 0; int fastest = 0;
			for (double t = 0; t < 5; t += dt)
			{
				double ties = 0;                                                       // as in the yard: who sits or strikes does not walk
				for (Move m : { Move::Sit, Move::Stoop, Move::Swing, Move::Step, Move::Whirl, Move::Hug }) ties = std::min(1.0, ties + in.wants.words[(int)m]);
				const double speed = run == 1 ? 30 : run == 2 ? 80 : run == 3 ? 150 : run == 4 ? 320 : run == 5 ? 100 : steps ? 70 : run == 8 ? (t < 2 ? 90 : 0) : mixes ? std::max(0.0, 90 * std::sin(1.3 * t + run)) * (1 - ties) : 0;
				in.turn = run == 5 ? 1.5 : run == 9 ? 3 : mixes ? 2 * std::sin(0.9 * t) : 0;
				in.yaw += in.turn * dt;
				in.v = Basis::turned(in.yaw).x * speed; in.p = in.p + in.v * dt; in.wants.speed = speed / 100;
				if (steps) { V3 n; ground(in.p, in.p.z, n); }
				in.holds = run == 10 || move == (int)Move::Bear;
				if (move >= 0) now = t > 1 && t < 4 ? move : 0;
				if (mixes && r.chance(dt / 0.6)) now = r.pick(NumMoves - (worker ? 0 : 0));
				if (!worker && now == (int)Move::Swing) now = 0;
				if (run == 10) now = (int)Move::Bear;
				for (int m = 0; m < NumMoves; ++m) in.wants.words[m] += ((m == now) - in.wants.words[m]) * (1 - std::exp(-dt / 0.13));
				in.wants.beat = std::fmod(in.wants.beat + 6.2831853 * in.tempo * dt, 6.2831853); in.wants.music = std::fmod(in.wants.music + 3.14159265 * dt / 0.48, 12.5663706);
				in.looks = run % 2; in.look = in.p + Basis::turned(in.yaw).of(V3{ 60, 20, 57 });
				in.seen = move >= 0 || mixes; in.aim = in.p + Basis::turned(in.yaw).of(move == (int)Move::Stoop ? V3{ 22, 4, 5 } : move == (int)Move::Palms ? V3{ 56, 0, 46 } : V3{ 46, 5, 40 });
				in.wants.fear = move == (int)Move::Cower;
				if (run == 0 && std::fabs(t - 1) < 0.5 * dt) rig.knock({ -220, 90, 0 }, 58);
				in.falls = run == 0 && t > 2 && t < 2.6;
				const auto t0 = std::chrono::steady_clock::now();
				rig.step(dt, in, motion, ground);
				ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++frames;
				const GolemPose& p = rig.pose();
				for (int l = 0; l < NumLimbs; ++l)
				{
					const Basis& u = p.turn[l];
					check(std::isfinite(p.at[l].x + p.at[l].y + p.at[l].z + u.x.x + u.y.y + u.z.z) && std::fabs(u.x.dot(u.y)) < 1e-6 && std::fabs(u.x.cross(u.y).dot(u.z) - 1) < 1e-6, "a part is bent out of shape", run, l);
					if (rig.whole() && l && l != (int)Limb::BrowL && l != (int)Limb::BrowR)            // every part hangs in its joint
					{
						const int o = (int)parentOf((Limb)l);
						const double gap = (p.at[l] - (p.at[o] + p.turn[o].of(b[worker].joint[l] - b[worker].joint[o]))).length();
						most("a joint comes apart (cm)", gap); check(gap < 0.6, "a joint comes apart", run * 100 + l, gap);
					}
					if (rig.whole() && !first && !steps)
					{
						const double v = (p.at[l] - was[l]).length() / dt; if (v > fast) { fast = v; fastest = l; }
						check(v < 1000, ("a part jumps, " + name + " to " + MoveNames[now] + " t " + std::to_string(t)).c_str(), l, v);
					}
					was[l] = p.at[l];
				}
				if (rig.whole())
				{
					for (int i = 0; i < 2; ++i)
					{
						if (p.footDown[i] && down[i] && !first) { const double d = (p.sole[i] - sole[i]).length(); most(run < 6 ? "a standing foot slides (cm a frame)" : "  the same, in movements and on steps", d); check(d < (steps ? 3 : 0.8), ("a standing foot slides, " + name + " to " + MoveNames[now] + " dt " + std::to_string(dt) + " up " + std::to_string(p.sole[i].z - sole[i].z) + " speed " + std::to_string(speed)).c_str(), i, d); }
						if (p.footDown[i]) { double z; V3 n; ground(p.sole[i], z, n); if (!steps) { most("a standing foot off the ground (cm)", std::fabs(p.sole[i].z - z)); check(std::fabs(p.sole[i].z - z) < 1, "a standing foot is not on the ground", run, p.sole[i].z - z); } }
						down[i] = p.footDown[i]; sole[i] = p.sole[i];
						// Knees bend forward, elbows back.
						const V3 shin = p.turn[(int)Limb::ShinL + i].z, leg = p.turn[(int)Limb::ThighL + i].z;
						check(p.turn[(int)Limb::ThighL + i].x.dot(shin) > -0.02, "a knee bends backwards", run, leg.dot(shin));
						check(p.turn[(int)Limb::ArmL + i].x.dot(p.turn[(int)Limb::ForeL + i].z) < 0.02, "an elbow bends backwards", run);
						for (const V3& e : { p.at[(int)Limb::ForeL + i], p.at[(int)Limb::HandL + i] }) check(e.z > -1, "an arm in the ground", run, e.z);
					}
					check(p.at[0].z > 2 && p.at[0].z < 36, "the hips are too low or too high", run, p.at[0].z);
					if (move == (int)Move::Palms && t > 1.5 && t < 4) palm = std::min(palm, std::fabs(std::max(p.at[(int)Limb::HandL].x, p.at[(int)Limb::HandR].x) - 26));
					if (move == (int)Move::Stoop && t > 1.5 && t < 4) palm = std::min(palm, (p.load - V3{ 22, 4, 5 }).length());
				}
				first = false;
			}
			most("fastest part (cm/s): " + name + ", at most", fast); (void)fastest;
			if (move == (int)Move::Palms) { most("palms from where they should meet (cm)", palm); check(palm < 9, "the palms do not meet", k, palm); }
			if (move == (int)Move::Stoop) { most("hands from the stone (cm)", palm); check(palm < 6, "the hands do not reach the stone", k, palm); }
		}
	}
	for (const auto& w : worst) std::printf("  %-52s %.2f\n", w.first.c_str(), w.second);
	std::printf("  %.4f ms a golem and frame\n", ms / frames);
	return problems;
}

/** Bodies on a lawn with walls and posts, as in src/texsynth/golems.py: the game leaves this to the engine. */
struct Lawn
{
	double half = 6; std::vector<V2> post; std::vector<double> wide;
	static constexpr double Body = 0.17;
	void move(GolemYard& y, double dt) const
	{
		std::vector<V2> to;
		for (Soul& s : y.souls)
		{
			s.v += (s.go - s.v) * (1 - std::exp(-dt / 0.16));
			s.h = std::remainder(s.h + s.turn * dt, 6.283185307179586);
			V2 p = s.p + V2{ std::cos(s.h), std::sin(s.h) } * (s.v * dt);
			p = { std::min(half - Body, std::max(Body - half, p.x)), std::min(half - Body, std::max(Body - half, p.y)) };
			V2 off; for (size_t k = 0; k < post.size(); ++k) { const V2 d = p - post[k]; const double l = std::max(1e-3, d.length()); off = off + d * (std::max(0.0, wide[k] + Body - l) / l); }
			to.push_back(p + off);
		}
		for (size_t i = 0; i < to.size(); ++i)
		{
			V2 off; for (size_t j = 0; j < to.size(); ++j) if (j != i) { const V2 d = to[i] - to[j]; const double l = std::max(1e-3, d.length()); off = off + d * (std::max(0.0, 0.46 - l) / l); }
			y.souls[i].p = to[i] + off * 0.5;
		}
	}
	void feel(GolemYard& y) const
	{
		for (Soul& s : y.souls)
			for (int k = 0; k < GolemFeelers; ++k)
			{
				const V2 w{ std::cos(s.h + FeelerAngles[k]), std::sin(s.h + FeelerAngles[k]) };
				const auto wall = [&](double c, double p) { return std::fabs(c) > 1e-6 ? ((c > 0 ? half : -half) - p) / c : 1e9; };
				double far = std::min(wall(w.x, s.p.x), wall(w.y, s.p.y));
				for (size_t q = 0; q < post.size(); ++q) { const V2 d = post[q] - s.p; const double along = d.dot(w), aside = d.dot(d) - along * along; if (wide[q] > 0 && along > 0 && aside < wide[q] * wide[q]) far = std::min(far, along - std::sqrt(wide[q] * wide[q] - aside)); }
				s.feel[k] = 1 - std::min(GolemFeels, std::max(0.0, far)) / GolemFeels;
			}
	}
};

/** The trace: floats of 32 bits all through.  First how many golems, stones, posts and moments, and how large the yard is. */
static int same(const char* mindsPath, const char* bodyPath, const char* tracePath)
{
	GolemMinds minds; GolemMotion motion;
	std::vector<uint8_t> b = bytesOf(mindsPath);
	check(minds.read(b.data(), b.size()), "the minds cannot be read");
	b = bytesOf(bodyPath); check(motion.read(b.data(), b.size()), "the body network cannot be read");
	b = bytesOf(tracePath);
	const float* f = (const float*)b.data();
	size_t at = 0;
	const size_t total = b.size() / 4;
	if (problems || total < 5) { check(false, "no trace"); return problems; }
	const int N = (int)f[at++], K = (int)f[at++], M = (int)f[at++], S = (int)f[at++];
	Lawn lawn; lawn.half = f[at++];
	constexpr size_t One = 2 + 2 + 3 + 5 + 2 + 20 + 20 + 4 + 4 + 2 + 6 * 4 + 2 + 1 + 3 + 2 + 6 + 3 + 1 + 3 + 2 + 3 + 7;
	const size_t state = N * One + (size_t)N * N * 7 + (size_t)K * 5 + 2 + 5 + 3 + 1 + (size_t)M * 3;
	check(total == 5 + (size_t)S * (2 * state + (size_t)N * (GolemInputs + 1 + 2 * GolemActions)), "the trace has another length", (double)total, (double)(5 + (size_t)S * (2 * state + (size_t)N * (GolemInputs + 1 + 2 * GolemActions))));
	if (problems) return problems;
	const auto next = [&] { return (double)f[at++]; };
	const auto readState = [&](GolemYard& y)
	{
		y = GolemYard(); y.blur = 0;
		std::vector<V2> means;
		for (int i = 0; i < N; ++i)
		{
			Soul s; const auto v2 = [&] { const double x = next(), z = next(); return V2{ x, z }; }; const auto v3 = [&] { const double x = next(), u = next(), z = next(); return V3{ x, u, z }; };
			s.p = v2(); means.push_back(v2()); s.h = next(); s.v = next(); s.turn = next();
			s.energy = next(); s.company = next(); s.play = next(); s.wander = next(); s.fear = next(); s.joy = next(); s.bored = next();
			for (double& x : s.words) x = next(); for (double& x : s.asks) x = next(); for (double& x : s.tones) x = next(); for (double& x : s.tasks) x = next();
			s.beat = next(); s.tempo = next();
			V3 palm[2], hand[2], fast[2];
			for (V3& x : s.shift) x = v3(); for (V3& x : palm) x = v3(); for (V3& x : hand) x = v3(); for (V3& x : fast) x = v3();
			for (double& x : s.idle) x = next();
			s.eye = (int)next(); for (int& x : s.others) x = (int)next(); s.loud = next(); s.fact = (int)next();
			for (V2& x : s.know) x = v2(); for (double& x : s.known) x = next();
			s.load = (int)next() - 1; s.hold = s.load >= 0; s.stun = next(); s.fondYou = next(); s.metYou = next(); s.worker = next() > 0; s.kind = (int)next();
			s.rock = v2(); s.rockHigh = next(); s.hasRock = s.worker; s.seeks = 100 + i;
			for (double& x : s.feel) x = next();
			y.add(s);
			Soul& t = y.souls.back();
			for (int k = 0; k < 2; ++k) { t.shift[k] = s.shift[k]; t.palm[k] = palm[k]; t.hand[k] = hand[k]; t.fast[k] = fast[k]; }
		}
		for (int i = 0; i < N; ++i) y.souls[i].mean = means[i];
		for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) { Bond& o = y.bond(i, j); o.fond = next(); o.met = next(); o.asked = next(); o.fived = next(); o.bout = next(); o.held = next(); o.heard = next(); }
		for (int k = 0; k < K; ++k) { GolemYard::Stone s; s.p.x = next(); s.p.y = next(); s.high = next(); const bool taken = next() > 0; const int owner = (int)next(); s.code = owner < 0 ? -1 : 100 + owner; s.id = k; if (!taken) y.stones.push_back(s); }
		y.heap.x = next(); y.heap.y = next(); y.hasHeap = true;
		y.you.p.x = next(); y.you.p.y = next(); y.you.look = next(); y.you.v = next(); y.you.swing = next(); y.you.here = true;
		GolemYard::Danger d; d.p.x = next(); d.p.y = next(); d.left = next(); if (d.left > 0) y.dangers.push_back(d);
		y.music = next();
		lawn.post.clear(); lawn.wide.clear();
		for (int k = 0; k < M; ++k) { V2 p; p.x = next(); p.y = next(); lawn.post.push_back(p); lawn.wide.push_back(next()); }
	};
	double worstIn = 0, worstOut = 0; int compared = 0, other = 0, unlike = 0, ties = 0; std::map<std::string, int> wrong, did;
	Random r(1);
	for (int step = 0; step < S; ++step)
	{
		GolemYard y, after;
		readState(y);
		std::vector<std::array<float, GolemActions>> acts(N);
		for (int i = 0; i < N; ++i)
		{
			float in[GolemInputs], out[GolemActions];
			y.observe(i, in);
			bool alike = true, tie = false;                                               // of two that are just as far off, either may come first
			std::vector<double> off; for (int j = 0; j < N; ++j) if (j != i) off.push_back((y.souls[j].p - y.souls[i].p).length());
			std::sort(off.begin(), off.end()); for (size_t j = 1; j < off.size() && j <= 3; ++j) tie |= off[j] - off[j - 1] < 1e-4;
			for (int k = 0; k < GolemInputs; ++k) { const double d = std::fabs(in[k] - f[at + k]); worstIn = std::max(worstIn, d); if (d > 3e-3 && alike) { alike = false; ++(tie ? ties : unlike); ++wrong["sense " + std::to_string(k)]; } }
			minds.think((int)f[at + GolemInputs], f + at, out);
			at += GolemInputs + 1;
			for (int k = 0; k < GolemActions; ++k) { const double d = std::fabs(out[k] - f[at + k]); worstOut = std::max(worstOut, d); if (d > 0.05) check(false, "answers", k, d); }
			at += GolemActions;
			for (int k = 0; k < GolemActions; ++k) acts[i][k] = f[at + k];
			at += GolemActions;
		}
		for (int i = 0; i < N; ++i) y.take(i, acts[i].data());
		std::vector<GolemEvent> events;
		for (int k = 0; k < 5; ++k) { y.stir(GolemBeat); lawn.move(y, GolemBeat); y.touch(motion, GolemBeat, events); }
		y.pass(r, events);
		readState(after);
		for (const GolemEvent& e : events) ++did[std::to_string((int)e.kind)];
		for (int i = 0; i < N; ++i)
		{
			const Soul &a = y.souls[i], &w = after.souls[i];
			bool ok = true;
			const auto near = [&](const char* what, double x, double z, double far) { if (std::fabs(x - z) > far) { ++wrong[what]; ok = false; } };
			near("place", (a.p - w.p).length(), 0, 0.01); near("heading", std::cos(a.h - w.h), 1, 1e-3); near("speed", a.v, w.v, 0.01); near("energy", a.energy, w.energy, 3e-3); near("company", a.company, w.company, 3e-3); near("play", a.play, w.play, 3e-3);
			near("wander", a.wander, w.wander, 3e-3); near("fear", a.fear, w.fear, 3e-3); near("joy", a.joy, w.joy, 4e-3); near("bored", a.bored, w.bored, 3e-3); near("beat", std::cos(a.beat - w.beat), 1, 1e-3); near("eye", a.eye, w.eye, 0); near("fact", a.fact, w.fact, 0);
			near("carries", a.load, w.load, 0); near("stun", a.stun, w.stun, 1e-3); near("met you", a.metYou, w.metYou, 1e-3);
			for (int k = 0; k < 2; ++k) { near("a hand", (a.palm[k] - w.palm[k]).length(), 0, 0.5); near("a hand's rest", a.idle[k], w.idle[k], 1e-3); }
			for (int k = 0; k < NumMoves; ++k) near("a movement", a.words[k], w.words[k], 2e-3);
			for (int k = 0; k < GolemFacts; ++k) { near("knowledge", a.known[k], w.known[k], 2e-3); if (w.known[k] > 0) near("known place", (a.know[k] - w.know[k]).length(), 0, 0.02); }
			for (int j = 0; j < N; ++j) if (i != j) { const Bond &p = y.bond(i, j), &q = after.bond(i, j); near("fond", p.fond, q.fond, 3e-3); near("met", p.met, q.met, 1e-3); near("asked", p.asked, q.asked, 1e-3); near("fived", p.fived, q.fived, 1e-3); near("bout", p.bout, q.bout, 3e-3); near("held", p.held, q.held, 1e-3); near("heard", p.heard, q.heard, 3e-3); }
			++compared; other += !ok;
		}
	}
	std::printf("%d moments of a golem compared: senses differed %d times (by %.5f at most), answers by %.5f; %d came out otherwise\n", compared, unlike, worstIn, worstOut, other);
	check(unlike <= compared / 2000 && ties <= compared / 50, "senses", unlike, ties);
	for (const auto& w : wrong) std::printf("  %-16s %d\n", w.first.c_str(), w.second);
	std::printf("  events:"); for (const auto& d : did) std::printf(" %s:%d", d.first.c_str(), d.second); std::printf("\n");
	check(other <= compared / 100, "too many came out otherwise", other, compared);      // a hand may just touch here and just miss there
	return problems;
}

static int live(const char* mindsPath, const char* bodyPath, double minutes)
{
	GolemMinds minds; GolemMotion motion;
	std::vector<uint8_t> b = bytesOf(mindsPath);
	if (!minds.read(b.data(), b.size())) { std::printf("no minds in %s\n", mindsPath); return 1; }
	b = bytesOf(bodyPath);
	if (!motion.read(b.data(), b.size())) { std::printf("no body network in %s\n", bodyPath); return 1; }
	Random r(5);
	GolemYard y;
	const int N = 15;                                  // one of each kind, and four workers
	static const int Workers[4] = { 1, 3, 6, 9 };
	for (int k = 0; k < N; ++k) { Soul s; s.worker = k >= NumStocks; s.kind = s.worker ? Workers[k - NumStocks] : k; s.mind = minds.first(s.kind, s.worker) + r.pick(minds.perKind(s.worker)); s.p = { r.range(-5, 5), r.range(-5, 5) }; s.h = r.range(-3, 3); s.seeks = 100 + k; if (s.worker) { s.hasRock = true; s.rock = { r.range(-6, 6), r.range(-6, 6) }; } y.add(s); }
	const auto spot = [&] { return V2{ r.range(-6.5, 6.5), r.range(-6.5, 6.5) }; };
	int id = 0;
	const auto strew = [&](V2 p, int code) { y.stones.push_back({ p, 5, code, id++ }); };
	for (int k = 0; k < 7; ++k) strew(spot(), -1);
	y.hasHeap = true; y.heap = { 0, 0 };
	y.you.here = true; y.you.p = { 3, 0 }; y.you.look = 3.1;
	Lawn lawn; lawn.half = 7;
	std::vector<std::array<int, GolemEvent::Count>> did(N); for (auto& d : did) d.fill(0);
	std::vector<std::array<double, NumMoves>> made(N); for (auto& d : made) d.fill(0);
	std::vector<double> walked(N, 0), spoke(N, 0); std::vector<int> whole(N, 2);
	double ms = 0;
	const int steps = (int)(minutes * 60 / GolemStep);
	for (int t = 0; t < steps; ++t)
	{
		lawn.feel(y);
		std::vector<GolemEvent> events;
		const auto t0 = std::chrono::steady_clock::now();
		y.decide(minds, r, 0.5);
		for (int k = 0; k < 5; ++k)
		{
			y.stir(GolemBeat);
			std::vector<V2> was; for (const Soul& s : y.souls) was.push_back(s.p);
			lawn.move(y, GolemBeat);
			for (int i = 0; i < N; ++i) walked[i] += (y.souls[i].p - was[i]).length();
			y.touch(motion, GolemBeat, events);
		}
		y.pass(r, events);
		ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		for (const GolemEvent& e : events)
		{
			++did[e.a][e.kind];
			if (e.kind == GolemEvent::Blow && --whole[e.a] <= 0) { Soul& s = y.souls[e.a]; whole[e.a] = 1 + r.pick(3); for (int k = 0; k < 2; ++k) strew(s.rock + V2{ r.range(-0.4, 0.4), r.range(-0.4, 0.4) }, s.seeks); s.rock = spot(); }
			if (e.kind == GolemEvent::Dropped) y.stones.push_back({ { e.at.x / 100, e.at.y / 100 }, 5, -1, e.b });
			if (e.kind == GolemEvent::Heaped) strew(spot(), -1);
		}
		for (int i = 0; i < N; ++i) { for (int k = 0; k < NumMoves; ++k) made[i][k] += y.souls[i].words[k]; spoke[i] += y.souls[i].loud > 0.15; }
	}
	std::printf("a minute      greet  tell  clap  hug  hit parry duck rude  lift heap drop give  blow hurt hail   m/min  speaks\n");
	for (int i = 0; i < N; ++i)
	{
		const auto& d = did[i]; const double m = minutes; const auto of = [&](GolemEvent::Kind k) { return d[k] / m; };
		std::printf("%-11s%s %5.2f %5.2f %5.2f %4.2f %4.1f %5.2f %4.2f %4.2f  %4.1f %4.1f %4.2f %4.2f  %4.1f %4.2f %4.2f   %5.1f  %4.0f%%\n", nameOf((Stock)y.souls[i].kind), y.souls[i].worker ? "*" : " ", of(GolemEvent::Greeted), of(GolemEvent::Told), of(GolemEvent::Clapped), of(GolemEvent::Hugged), of(GolemEvent::Hit), of(GolemEvent::Parried),
			of(GolemEvent::Ducked), of(GolemEvent::Rude), of(GolemEvent::Lifted), of(GolemEvent::Heaped), of(GolemEvent::Dropped), of(GolemEvent::Gave), of(GolemEvent::Blow), of(GolemEvent::Hurt), of(GolemEvent::Hailed), walked[i] / m, 100 * spoke[i] / steps);
	}
	std::printf("how much of every movement they make, in %%\n%-12s", "");
	for (const char* n : MoveNames) std::printf("%7s", n);
	for (int i = 0; i < N; ++i) { std::printf("\n%-11s%s", nameOf((Stock)y.souls[i].kind), y.souls[i].worker ? "*" : " "); for (const double w : made[i]) std::printf("%7.1f", 100 * w / steps); }
	std::printf("\n%d golems think, move their hands and act in %.3f ms a decision\nALL\n", N, ms / steps);
	static const char* Names[] = { "greeted", "told", "clapped", "hugged", "hit", "rude", "parried", "ducked", "lifted", "heaped", "dropped", "gave", "blow", "hurt", "hailed", "smacked" };
	for (int k = 0; k < GolemEvent::Count; ++k) { int sum = 0; for (const auto& d : did) sum += d[k]; std::printf("%s %d\n", Names[k], sum); }
	return 0;
}

/** Whether the stuff of every golem can be had: what the walls and roofs of a few villages give, by kind, and what a whole one weighs in as. */
static int stocks()
{
	size_t all[NumStocks] = {}, whole[NumStocks] = {};
	for (uint64_t seed = 1; seed <= 12; ++seed)
	{
		Plan plan; plan.make(seed);
		Structure s; s.make(plan);
		for (size_t k = 0; k < plan.panels.size(); ++k)
		{
			const Panel& p = plan.panels[k];
			if (p.fixed || (p.kind != Kind::Wall && p.kind != Kind::Roof && p.kind != Kind::Garden && p.kind != Kind::Fence)) continue;
			const Stock a = stockOf(mainStuff(p));
			if (a == Stock::Count) continue;
			++all[(int)a];
			whole[(int)a] += s.slabs[k].solids > 0 && stockOf(mainStuff(s.slabs[k])) == a;
		}
	}
	for (int k = 0; k < NumStocks; ++k)
	{
		std::printf("%-12s %zu walls and roofs in 12 villages, %zu of them weigh in as that\n", nameOf((Stock)k), all[k], whole[k]);
		check(all[k] > 0 && whole[k] > 0.5 * all[k], "a stuff that cannot be had", k, (double)all[k]);
	}
	return problems;
}

int main(int argc, char** argv)
{
	const std::string what = argc > 1 ? argv[1] : "bodies";
	if (what == "same" && argc > 4) same(argv[2], argv[3], argv[4]);
	else if (what == "live" && argc > 3) return live(argv[2], argv[3], argc > 4 ? std::atof(argv[4]) : 10);
	else if (what == "stocks") stocks();
	else if (what == "moves" && argc > 2) moves(argv[2]);
	else bodies();
	std::printf("%d problems\n", problems);
	return problems ? 1 : 0;
}
