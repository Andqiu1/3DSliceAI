// Draws the golems without the engine, to judge their shapes and how they move.
//   g++ -std=c++17 -O2 -I../Source/Village/Public -I../Source/Village/Private golem_view.cpp ../Source/Village/Private/VillageGolemBody.cpp ../Source/Village/Private/VillageGolemRig.cpp ../Source/Village/Private/VillageGolemMind.cpp ../Source/Village/Private/VillageBreak.cpp ../Source/Village/Private/VillagePlan.cpp -o golem_view
//   golem_view out.ppm all [salt] [first kind] [last kind] [worker]                   every kind, from the front and from the side
//   golem_view out.ppm film BODYNET <kind> <what> [salt] [from s] [to s] [pictures] [speed or tempo] [worker]
//                                      one of them at it: walk run turn stairs born knock, or one of the movements a mind blends (talk, guard,
//                                      strike, swing ...); with a + after it another stands opposite and does what answers it
#include "VillageGolemRig.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

using namespace village;

namespace
{
	constexpr int S = 2;
	const V3 Sun = V3{ 0.55, -0.55, 0.75 }.unit();
	double Color[NumMaterials][3] = { { .30, .25, .19 }, { .36, .15, .09 }, { .42, .34, .23 }, { .42, .36, .28 }, { .33, .32, .29 }, { .46, .20, .09 }, { .13, .14, .16 }, { .25, .25, .24 }, { .28, .20, .12 }, { .3, .33, .3 }, { .40, .28, .16 }, { .16, .105, .06 }, { .3, .25, .2 }, { .2, .15, .1 }, { .3, .3, .15 }, { .3, .3, .28 },
		{ .2, .22, .1 }, { .3, .3, .2 }, { .27, .26, .23 }, { .24, .245, .25 }, { .2, .2, .1 }, { .52, .50, .45 },
		// the stuffs of the other kinds of places, from concrete to glass
		{ .40, .40, .38 }, { .33, .32, .29 }, { .50, .52, .50 }, { .12, .12, .13 }, { .36, .35, .33 }, { .55, .48, .38 }, { .30, .22, .20 }, { .34, .36, .30 }, { .50, .47, .42 },
		{ .52, .50, .46 }, { .42, .30, .18 }, { .40, .31, .21 }, { .33, .31, .28 }, { .46, .44, .38 }, { .42, .44, .46 }, { .38, .40, .41 }, { .32, .18, .10 }, { .45, .58, .60 } };

	struct Picture
	{
		int w, h; std::vector<float> img, deep;
		Picture(int a, int b) : w(a * S), h(b * S), img((size_t)w * h * 3, 0.32f), deep((size_t)w * h, 1e9f) {}
		struct View { double yaw, tip, x, y, scale; int x0 = 0, x1 = 1 << 30; };
		void triangle(const View& c, const V3 p[3], const V3 n[3], const double col[3], const double ao[3], bool shines, bool twoSided)
		{
			const double cy = std::cos(c.yaw), sy = std::sin(c.yaw), ct = std::cos(c.tip), st = std::sin(c.tip);
			double px[3], py[3], pz[3];
			for (int k = 0; k < 3; ++k)
			{
				const double f = p[k].x * cy + p[k].y * sy, r = -p[k].x * sy + p[k].y * cy;
				px[k] = (c.x + r * c.scale) * S; py[k] = (c.y - (p[k].z * ct - f * st) * c.scale) * S; pz[k] = -f * ct - p[k].z * st;
			}
			const double area = (px[1] - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (py[1] - py[0]);
			if (std::fabs(area) < 1e-9) return;
			const int x0 = std::max(std::max(0, c.x0 * S), (int)std::min({ px[0], px[1], px[2] })), x1 = std::min(std::min(w - 1, c.x1 == 1 << 30 ? w - 1 : c.x1 * S - 1), (int)std::max({ px[0], px[1], px[2] }) + 1), y0 = std::max(0, (int)std::min({ py[0], py[1], py[2] })), y1 = std::min(h - 1, (int)std::max({ py[0], py[1], py[2] }) + 1);
			for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x)
			{
				const double w1 = ((x - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (y - py[0])) / area, w2 = ((px[1] - px[0]) * (y - py[0]) - (x - px[0]) * (py[1] - py[0])) / area, w0 = 1 - w1 - w2;
				if (w0 < 0 || w1 < 0 || w2 < 0) continue;
				const float z = (float)(w0 * pz[0] + w1 * pz[1] + w2 * pz[2]);
				const size_t i = (size_t)y * w + x;
				if (z >= deep[i]) continue;
				const V3 nn = (n[0] * w0 + n[1] * w1 + n[2] * w2).unit();
				if ((nn.x * cy + nn.y * sy) * ct + nn.z * st < -0.35 && !twoSided) continue;
				deep[i] = z;
				const double a = w0 * ao[0] + w1 * ao[1] + w2 * ao[2], lit = shines ? 3.0 : 0.34 * a * (0.7 + 0.3 * nn.z) + 0.95 * std::max(0.0, nn.dot(Sun)) * std::min(1.0, 0.25 + a);
				for (int k = 0; k < 3; ++k) img[i * 3 + k] = (float)(col[k] * lit * 1.5);
			}
		}
		void mesh(const View& c, const Mesh& m, V3 at, const Basis& t, int kind, V3 slide = {}, double tall = 1, double mid = 0)
		{
			for (size_t q = 0; q + 2 < m.indices.size(); q += 3)
			{
				V3 p[3], n[3]; double ao[3], col[3]; const Vertex* v[3];
				for (int k = 0; k < 3; ++k)
				{
					v[k] = &m.vertices[m.indices[q + k]];
					p[k] = at + t.of(V3{ v[k]->x, v[k]->y, mid + (v[k]->z - mid) * tall } + slide); n[k] = t.of(V3{ v[k]->nx, v[k]->ny, v[k]->nz }); ao[k] = kind == 0 ? v[k]->light / 255.0 : 0.9;
				}
				for (int k = 0; k < 3; ++k)
				{
					col[k] = kind == 0 ? Color[v[0]->material][k] : (k == 0 ? v[0]->material : k == 1 ? v[0]->light : v[0]->broken) / 255.0;
					if (kind == 0) { static const double g[3] = { .10, .13, .045 }; col[k] += (g[k] - col[k]) * std::max(0.0, std::min(1.0, 2.2 * v[0]->spare / 255.0 - 0.45)); if (v[0]->broken > 128) col[k] = col[k] * 1.25 + 0.03; }
				}
				triangle(c, p, n, col, ao, kind == 2, kind == 1);
			}
		}
		void golem(const View& c, const GolemBody& b, const GolemPose& p, V3 at = {}, const Basis& t = Basis())
		{
			for (int k = 0; k < NumLimbs; ++k) for (int e = 0; e < 2; ++e) mesh(c, e ? b.paint[k] : b.skin[k], at + t.of(p.at[k]), t.of(p.turn[k]), e);
			const int h = (int)Limb::Head;
			if (b.tool.indices.size()) mesh(c, b.tool, at + t.of(p.tool), t.of(p.toolTurn), 1);
			mesh(c, b.eyes, at + t.of(p.at[h]), t.of(p.turn[h]), 2, V3{ 0.15, p.gaze.x, p.gaze.y }, p.lids, b.eye[0].z);
		}
		void box(const View& c, V3 at, const Basis& t, V3 half, const double col[3])
		{
			for (int f = 0; f < 6; ++f)
			{
				const int o = f / 2, a = (o + 1) % 3, b = (o + 2) % 3; const double s = f % 2 ? 1 : -1;
				V3 q[4], n; double* N = &n.x; n = {}; N[o] = s;
				for (int k = 0; k < 4; ++k) { double* Q = &q[k].x; const double* H = &half.x; Q[o] = s * H[o]; Q[a] = (k == 1 || k == 2 ? 1 : -1) * H[a]; Q[b] = (k > 1 ? 1 : -1) * H[b]; q[k] = at + t.of(q[k]); }
				n = t.of(n); const V3 nn[3] = { n, n, n }; const double ao[3] = { 1, 1, 1 };
				const V3 u[3] = { q[0], q[1], q[2] }, w0[3] = { q[0], q[2], q[3] };
				triangle(c, u, nn, col, ao, false, true); triangle(c, w0, nn, col, ao, false, true);
			}
		}
		void save(const char* name) const
		{
			FILE* f = std::fopen(name, "wb");
			std::fprintf(f, "P6\n%d %d\n255\n", w / S, h / S);
			for (int y = 0; y < h; y += S) for (int x = 0; x < w; x += S) for (int c = 0; c < 3; ++c)
			{
				double a = 0; for (int j = 0; j < S; ++j) for (int i = 0; i < S; ++i) a += std::min(1.0f, img[((size_t)(y + j) * w + x + i) * 3 + c]);
				std::fputc((int)(255 * std::pow(a / (S * S), 1 / 2.2)), f);
			}
			std::fclose(f);
		}
	};
}

int main(int argc, char** argv)
{
	const auto num = [&](int k, double other) { return argc > k ? std::atof(argv[k]) : other; };
	const std::string mode = argc > 2 ? argv[2] : "all";
	Joints joints; joints.make(1);
	if (mode != "film")
	{
		const uint64_t salt = (uint64_t)num(3, 1);
		const int first = (int)num(4, 0), last = (int)num(5, NumStocks - 1), n = last - first + 1, across = std::min(6, n), rows = (n + across - 1) / across, W = 300, H = 330;
		Picture pic(across * W, rows * H * 2);
		for (int k = 0; k < n; ++k)
		{
			GolemBody b; makeGolem((Stock)(first + k), salt + k, joints, b, num(6, 0) > 0);
			GolemPose p; for (int l = 0; l < NumLimbs; ++l) p.at[l] = b.joint[l];
			p.tool = b.joint[(int)Limb::HandR] + V3{ 0.8, 0, -3.6 };
			size_t tris = 0; for (int l = 0; l < NumLimbs; ++l) tris += (b.skin[l].indices.size() + b.paint[l].indices.size()) / 3;
			for (int view = 0; view < 2; ++view) pic.golem({ view ? 1.15 : -0.32, 0.14, (k % across + 0.5) * W, ((k / across) * 2 + view + 0.90) * H, 3.3 }, b, p);
			std::printf("%-12s %.1f cm tall, %zu triangles\n", nameOf((Stock)(first + k)), b.tall, tris);
		}
		pic.save(argv[1]);
		return 0;
	}
	GolemMotion motion;
	{
		std::vector<uint8_t> b;
		if (FILE* f = std::fopen(argv[3], "rb")) { std::fseek(f, 0, SEEK_END); b.resize((size_t)std::ftell(f)); std::fseek(f, 0, SEEK_SET); if (std::fread(b.data(), 1, b.size(), f) != b.size()) b.clear(); std::fclose(f); }
		if (!motion.read(b.data(), b.size())) { std::printf("no body network in %s\n", argv[3]); return 1; }
	}
	const int kind = (int)num(4, 1);
	std::string what = argc > 5 ? argv[5] : "walk";
	const bool two = what.back() == '+';
	if (two) what.pop_back();
	const uint64_t salt = (uint64_t)num(6, 1);
	const double from = num(7, 0), to = num(8, 1.4);
	const int shots = (int)num(9, 14), across = std::min(7, shots), W = 250, H = 270;
	const double much = num(10, -1); const bool worker = num(11, 0) > 0;
	Picture pic(across * W, ((shots + across - 1) / across) * H);
	const auto ground = [&](const V3& p, double& z, V3& n) { z = what == "stairs" ? 9 * std::floor(p.x / 22) : 0; n = V3{ 0, 0, 1 }; return true; };
	static const char* Names[NumMoves] = { "ease", "hail", "talk", "heed", "laugh", "palms", "guard", "strike", "duck", "step", "whirl", "sit", "stoop", "bear", "cower", "point", "hug", "swing", "ponder", "cheer" };
	int move = -1;
	for (int k = 0; k < NumMoves; ++k) if (what == Names[k]) move = k;
	static const std::map<std::string, Move> Answers = { { "strike", Move::Guard }, { "talk", Move::Heed }, { "point", Move::Heed }, { "guard", Move::Strike }, { "duck", Move::Strike } };
	const double gap = what == "strike" || what == "guard" || what == "duck" || what == "hug" ? 44 : what == "talk" || what == "point" ? 85 : what == "hail" ? 130 : 56;
	const bool walks = what == "walk" || what == "run" || what == "stairs" || what == "turn", born = what == "born";
	GolemBody body[2]; GolemRig rig[2]; RigInput in[2];
	for (int g = 0; g < 1 + two; ++g)
	{
		const Stock of = (Stock)((kind + 3 * g) % NumStocks);
		makeGolem(of, salt + g, joints, body[g], worker);
		rig[g].set(body[g], of, salt + g);
		if (g) { in[1].p = { gap, 0, 0 }; in[1].yaw = 3.14159265; }
		in[g].wants.kind = (int)of; in[g].wants.worker = worker;
		Random r(hashOf(salt, 9, g)); for (double& x : in[g].wants.self) x = r.range(-1, 1);
		for (int k = 0; k < 4; ++k) in[g].wants.tones[k] = r.range(-0.8, 0.8);
		in[g].tempo = move >= 0 && much > 0 ? much : what == "strike" ? 1.5 : what == "swing" ? 0.75 : 1.1;
		rig[g].stand(in[g], ground);
		if (born) rig[g].born();
	}
	const double settle = born ? 0 : walks ? 1.0 : 0.9, dt = 1 / 60.0;
	int shot = 0;
	for (int f = 0; shot < shots; ++f)
	{
		const double t = f * dt - settle;
		for (int g = 0; g < 1 + two; ++g)
		{
			RigInput& q = in[g];
			const double speed = what == "walk" || what == "stairs" ? (much > 0 ? much : 70) : what == "run" ? (much > 0 ? much : 230) : what == "turn" && much > 0 ? much : 0;
			if (what == "turn") q.turn = t > -0.4 ? 2.4 : 0;
			q.yaw += q.turn * dt;
			const V3 v = Basis::turned(q.yaw).x * speed;
			q.v = v; q.p = q.p + v * dt; q.wants.speed = speed / 100;
			if (what == "stairs") { double z; V3 n; ground(q.p, z, n); q.p.z = z; }
			const auto other = Answers.find(what);
			const int now = t < 0 || move < 0 ? 0 : g && other != Answers.end() ? (int)other->second : move;
			for (int k = 0; k < NumMoves; ++k) q.wants.words[k] += ((k == now) - q.wants.words[k]) * (1 - std::exp(-dt / 0.13));
			q.wants.beat = std::fmod(q.wants.beat + 6.2831853 * q.tempo * dt, 6.2831853); q.wants.music = std::fmod(q.wants.music + 3.14159265 * dt / 0.48, 12.5663706);
			if (two) { q.looks = q.seen = true; q.look = in[1 - g].p + V3{ 0, 0, 57 }; q.aim = in[1 - g].p + V3{ 0, 0, 46 }; }
			if (what == "stoop") { q.seen = true; q.aim = { 22, 4, 5 }; }
			if (what == "swing") { q.seen = true; q.aim = { 46, 0, 22 }; }
			if (what == "point") { q.seen = true; q.aim = { 160, g ? 0.0 : 90.0, 5 }; if (g) q.aim = in[0].p; }
			q.holds = what == "bear"; q.loadWide = 7;
			if (what == "knock" && t >= 0 && t < dt) rig[g].knock({ -200, 80, 0 }, 58);
			rig[g].step(dt, q, motion, ground);
		}
		if (t + 1e-9 < from + (to - from) * shot / std::max(1, shots - 1)) continue;
		const int cx = shot % across, cy = shot / across;
		const V3 eye = two ? V3{ gap / 2, 0, 0 } : V3{ in[0].p.x, in[0].p.y, in[0].p.z };
		const bool aside = (walks && what != "turn") || two || what == "stoop" || what == "sit" || what == "swing";
		Picture::View v{ aside ? -1.05 : -0.45, 0.12, (cx + 0.5) * W, (cy + 0.88) * H, two ? 1.8 : 2.5, cx * W, (cx + 1) * W };
		for (int g = 0; g < 1 + two; ++g)
		{
			const Basis turn = Basis::turned(in[g].yaw);
			pic.golem(v, body[g], rig[g].pose(), in[g].p - eye, turn);
			static const double Stone[3] = { .30, .29, .27 }, Floor[3] = { .16, .17, .13 }, Line[3] = { .10, .105, .08 };
			if (in[g].holds) pic.box(v, in[g].p - eye + turn.of(rig[g].pose().load), turn.of(rig[g].pose().loadTurn), { 6, 7, 5 }, Stone);
			else if (what == "stoop") pic.box(v, in[g].aim - eye, Basis(), { 6, 7, 5 }, Stone);
			else if (what == "swing") pic.box(v, V3{ 56, 0, 11 } - eye, Basis(), { 9, 14, 11 }, Stone);
			if (!g) for (int k = -4; k < 5; ++k) { const double x = 22 * (std::floor(eye.x / 22) + k + 0.5); double z; V3 n; ground({ x, 0, 0 }, z, n); pic.box(v, V3{ x, eye.y, z - 1.0 } - eye, Basis(), { 11, 26, 1.0 }, (int)std::floor(x / 22) % 2 ? Floor : Line); }
		}
		++shot;
	}
	pic.save(argv[1]);
	return 0;
}
