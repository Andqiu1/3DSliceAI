// The minds of the golems, the network that moves them, and the rules they live by: the same as in src/texsynth/golems.py and golem_body.py.
#include "VillageGolem.h"

#include <algorithm>
#include <cstring>
#include <array>
#include <cmath>
#include <vector>

namespace village
{
	const double FeelerAngles[GolemFeelers] = { -1.57, -0.8, -0.35, 0.0, 0.35, 0.8, 1.57 };

	namespace
	{
		constexpr double Sees = 8.0, Hears = 3.5, Round = 6.283185307179586, Half = 0.5 * Round;
		double clamp1(double v) { return std::min(1.0, std::max(0.0, v)); }
		double inside(double v, double lo, double hi) { return std::min(hi, std::max(lo, v)); }

		struct Rel { double far, c, s; };
		Rel rel(V2 p, double h, V2 q)
		{
			const V2 d = q - p;
			const double a = std::atan2(d.y, d.x) - h;
			return { d.length(), std::cos(a), std::sin(a) };
		}
		double nearOf(double far) { return far < Sees ? 1.0 / (1.0 + far) : 0.0; }
		V3 turned(V3 v, double h) { const double c = std::cos(h), s = std::sin(h); return { v.x * c - v.y * s, v.x * s + v.y * c, v.z }; }
		const V3 Hang[2] = { { 2.0, -20.9, 22.0 }, { 2.0, 20.9, 22.0 } };

		/** A number of 16 bits as the file has them. */
		float half(uint16_t h)
		{
			const uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, f = h & 1023;
			if (e == 0) return (sign ? -1.0f : 1.0f) * (float)f * 5.9604644775390625e-8f;
			const uint32_t bits = sign | ((e == 31 ? 255 : e + 112) << 23) | (f << 13);
			float out; std::memcpy(&out, &bits, 4);
			return out;
		}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, off, push)           // or else it does these sums one at a time
#endif
		/** tanh, by a fraction that is off by a ten-thousandth at most, and without a branch, so that many go at once. */
		void bend(float* __restrict b, int m)
		{
			for (int j = 0; j < m; ++j)
			{
				float x = b[j];
				x = x < -4.97f ? -4.97f : x; x = x > 4.97f ? 4.97f : x;
				const float q = x * x;
				b[j] = x * (135135.0f + q * (17325.0f + q * (378.0f + q))) / (135135.0f + q * (62370.0f + q * (3150.0f + 28.0f * q)));
			}
		}
		/** One layer: numbers for every input's row, then what is added.  Four rows at a time, which compilers turn into wide sums. */
		const float* layer(const float* w, const float* a, int n, float* b0, int m, bool bends)
		{
			float* __restrict b = b0;
			std::copy(w + (size_t)n * m, w + (size_t)n * m + m, b);
			int rows[4], many = 0;
			const auto add = [&]
			{
				const float x0 = a[rows[0]], x1 = many > 1 ? a[rows[1]] : 0, x2 = many > 2 ? a[rows[2]] : 0, x3 = many > 3 ? a[rows[3]] : 0;
				const float* __restrict r0 = w + (size_t)rows[0] * m;
				const float* __restrict r1 = w + (size_t)rows[many > 1 ? 1 : 0] * m;
				const float* __restrict r2 = w + (size_t)rows[many > 2 ? 2 : 0] * m;
				const float* __restrict r3 = w + (size_t)rows[many > 3 ? 3 : 0] * m;
				int j = 0;
				for (; j + 4 <= m; j += 4)
				{
					b[j] += x0 * r0[j] + x1 * r1[j] + x2 * r2[j] + x3 * r3[j];
					b[j + 1] += x0 * r0[j + 1] + x1 * r1[j + 1] + x2 * r2[j + 1] + x3 * r3[j + 1];
					b[j + 2] += x0 * r0[j + 2] + x1 * r1[j + 2] + x2 * r2[j + 2] + x3 * r3[j + 2];
					b[j + 3] += x0 * r0[j + 3] + x1 * r1[j + 3] + x2 * r2[j + 3] + x3 * r3[j + 3];
				}
				for (; j < m; ++j) b[j] += x0 * r0[j] + x1 * r1[j] + x2 * r2[j] + x3 * r3[j];
				many = 0;
			};
			for (int i = 0; i < n; ++i) if (a[i] != 0.0f) { rows[many++] = i; if (many == 4) add(); }
			if (many) add();
			if (bends) bend(b, m);
			return w + (size_t)(n + 1) * m;
		}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif
	}

	GolemTool toolOf(Stock s)
	{
		switch (s)
		{
		case Stock::Sandstone: case Stock::FieldStone: case Stock::GreyStone: case Stock::Slate: return GolemTool::Pickaxe;
		case Stock::Timber: case Stock::RottenWood: return GolemTool::Axe;
		default: return GolemTool::Hammer;
		}
	}

	// ---- The networks -------------------------------------------------------------------------------------------------------

	bool GolemMotion::read(const uint8_t* bytes, size_t count)
	{
		numbers.clear();
		uint32_t head[6];
		if (count < sizeof(head)) return false;
		std::memcpy(head, bytes, sizeof(head));
		if (head[0] != 0x424C4F47 || head[1] != 4 || head[2] != (uint32_t)PoseInputs || head[5] != (uint32_t)PoseChannels || head[3] < 1 || head[4] < 1 || head[3] > 512 || head[4] > 512) return false;
		hidden[0] = (int)head[3]; hidden[1] = (int)head[4];
		const size_t n = (size_t)(PoseInputs + 1) * hidden[0] + (size_t)(hidden[0] + 1) * hidden[1] + (size_t)(hidden[1] + 1) * PoseChannels;
		if (count != sizeof(head) + 4 * n) return false;
		numbers.resize(n);
		std::memcpy(numbers.data(), bytes + sizeof(head), 4 * n);
		return true;
	}

	void GolemMotion::pose(const PoseInput& in, float* out) const
	{
		float x[PoseInputs], a[512], b[512];
		int at = 0;
		const auto put = [&](double v) { x[at++] = (float)v; };
		for (const double w : in.words) put(w);
		for (const double t : in.tones) put(t);
		put(std::sin(in.beat)); put(std::cos(in.beat)); put(std::sin(2 * in.beat)); put(std::cos(2 * in.beat));
		put(std::sin(in.music)); put(std::cos(in.music)); put(std::sin(0.5 * in.music)); put(std::cos(0.5 * in.music));
		if (in.seen) { put(inside(in.aim.x / 50, -2, 2)); put(inside(in.aim.y / 50, -2, 2)); put(inside(in.aim.z / 50, -2, 2)); put(1); } else for (int k = 0; k < 4; ++k) put(0);
		put(in.speed / 1.4); put(in.turn / 3.0); put(in.holds); put(in.tired); put(in.fear); put(std::sin(in.breath)); put(std::cos(in.breath));
		for (int k = 0; k < NumStocks; ++k) put(k == in.kind);
		put(in.worker);
		for (const double s : in.self) put(s);
		const float* w = layer(numbers.data(), x, PoseInputs, a, hidden[0], true);
		w = layer(w, a, hidden[0], b, hidden[1], true);
		layer(w, b, hidden[1], out, PoseChannels, false);
	}

	bool GolemMinds::read(const uint8_t* bytes, size_t count)
	{
		numbers.clear(); layers.clear(); size = 0;
		uint32_t head[9];
		if (count < sizeof(head)) return false;
		std::memcpy(head, bytes, sizeof(head));
		if (head[0] != 0x4E4C4F47 || head[1] != (uint32_t)NumStocks || head[2] < 1 || head[2] > 64 || head[3] < 1 || head[3] > 64 || head[4] != 4 || head[5] != (uint32_t)GolemInputs || head[8] != (uint32_t)GolemActions || head[6] > 256 || head[7] > 256) return false;
		kinds = (int)head[1]; each = (int)head[2]; workers = (int)head[3];
		for (int k = 5; k < 9; ++k) layers.push_back((int)head[k]);
		for (int k = 0; k < 3; ++k) size += (layers[k] + 1) * layers[k + 1];
		size += GolemActions;
		const size_t n = (size_t)size * this->count();
		if (count != sizeof(head) + 2 * n) return false;
		numbers.resize(n);
		for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, bytes + sizeof(head) + 2 * i, 2); numbers[i] = half(h); }
		return true;
	}

	void GolemMinds::think(int which, const float* in, float* out) const
	{
		float a[256], b[256];
		const float* w = layer(numbers.data() + (size_t)size * which, in, layers[0], a, layers[1], true);
		w = layer(w, a, layers[1], b, layers[2], true);
		layer(w, b, layers[2], out, GolemActions, false);
	}

	// ---- Who is there --------------------------------------------------------------------------------------------------------

	void GolemYard::hang(Soul& s) { for (int k = 0; k < 2; ++k) { s.palm[k] = Hang[k]; s.hand[k] = turned(Hang[k], s.h) + V3{ 100 * s.p.x, 100 * s.p.y, 0 }; s.fast[k] = {}; s.shift[k] = {}; } }

	int GolemYard::add(const Soul& s)
	{
		const size_t n = souls.size();
		std::vector<Bond> wider((n + 1) * (n + 1));
		for (size_t a = 0; a < n; ++a) for (size_t b = 0; b < n; ++b) wider[a * (n + 1) + b] = bonds[a * n + b];
		bonds = std::move(wider);
		souls.push_back(s);
		souls.back().mean = s.p;
		hang(souls.back());
		return (int)n;
	}
	void GolemYard::remove(int i)
	{
		const int n = (int)souls.size();
		if (i < 0 || i >= n) return;
		std::vector<Bond> fewer;
		for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) if (a != i && b != i) fewer.push_back(bonds[(size_t)a * n + b]);
		bonds = std::move(fewer);
		souls.erase(souls.begin() + i);
		for (Soul& s : souls) for (int& o : s.others) if (o == i) o = -1; else if (o > i) --o;
	}

	int GolemYard::lies(int i, double& far) const
	{
		int best = -1; far = 1e9;
		for (int k = 0; k < (int)stones.size(); ++k)
		{
			const Stone& s = stones[k];
			if (souls[i].worker ? s.code != souls[i].seeks || souls[i].digs : s.code >= 100) continue;
			if (std::find(souls[i].shuns.begin(), souls[i].shuns.end(), s.id) != souls[i].shuns.end()) continue;
			if (const double d = (s.p - souls[i].p).length(); d < far) { far = d; best = k; }
		}
		return best;
	}

	bool GolemYard::lacks(int i, int j, int f) const
	{
		const Soul &a = souls[i], &b = souls[j];
		return i != j && a.known[f] > 0.15 && (b.known[f] < 0.15 || ((a.know[f] - b.know[f]).length() > 1.5 && a.known[f] > b.known[f] + 0.1));
	}

	bool GolemYard::aim(int i, int which, V2& p, double& high) const
	{
		const Soul& s = souls[i];
		bool there = false;
		if (which < GolemNear) { if (s.others[which] >= 0 && s.others[which] < (int)souls.size()) { p = souls[s.others[which]].p; high = 46; there = true; } }
		else if (which == 3) { p = you.p; high = 110; there = you.here; }
		else if (which == 4) { double far; const int k = lies(i, far); if (k >= 0) { p = stones[k].p; high = stones[k].high; there = true; } }
		else if (which == 5) { p = heap; high = 10; there = hasHeap; }
		else { p = s.rock; high = s.rockHigh; return s.worker && s.hasRock; }
		return there && (p - s.p).length() < Sees;
	}

	// ---- What one feels and sees ----------------------------------------------------------------------------------------------

	void GolemYard::observe(int i, float* out)
	{
		Soul& me = souls[i];
		const int n = (int)souls.size();
		int at = 0;
		const auto put = [&](double v) { out[at++] = (float)v; };
		const auto none = [&](int k) { while (k--) put(0); };
		put(me.v / 1.4); put(me.turn / 3.0);
		put(me.energy); put(me.company); put(me.play); put(me.wander); put(me.fear);
		put(me.joy); put(me.bored); put(me.hold);
		for (const double w : me.words) put(w);
		put(std::sin(me.beat)); put(std::cos(me.beat)); put(std::sin(music)); put(std::cos(music)); put(me.stun > 0);
		for (const V3& p : me.palm) { put(p.x / 50); put(p.y / 50); put(p.z / 50); }
		double says = 0, hears = 0;
		for (int j = 0; j < n; ++j) { says = std::max(says, bond(i, j).heard); hears = std::max(hears, bond(j, i).heard); }
		put(says); put(hears); put(me.worker);
		// The three nearest others.
		double far[GolemNear] = { 1e9, 1e9, 1e9 };
		for (int& o : me.others) o = -1;
		for (int j = 0; j < n; ++j)
		{
			if (j == i) continue;
			double d = (souls[j].p - me.p).length(); int who = j;
			for (int k = 0; k < GolemNear; ++k) if (d < far[k]) { std::swap(d, far[k]); std::swap(who, me.others[k]); }
		}
		for (int k = 0; k < GolemNear; ++k)
		{
			const int j = me.others[k];
			if (j < 0 || far[k] >= Sees) { none(8 + NumMoves + 6 + 9); continue; }
			const Soul& o = souls[j];
			const Rel a = rel(me.p, me.h, o.p), b = rel(o.p, o.h, me.p);
			put(1); put(nearOf(a.far)); put(a.c); put(a.s); put(b.c); put(b.s); put(o.v / 1.4); put(o.hold);
			for (const double w : o.words) put(w);
			for (const V3& hand : o.hand)
			{
				const V3 q = turned(hand - V3{ 100 * me.p.x, 100 * me.p.y, 0 }, -me.h);
				for (const double x : { q.x, q.y, q.z }) put(far[k] < 1.5 ? inside(x / 50, -2, 2) : 0);
			}
			const Bond& f = bond(i, j);
			bool news = false;
			for (int q = 0; q < GolemFacts; ++q) news |= lacks(i, j, q);
			put(f.fond); put(f.met <= 0); put(bond(j, i).asked > 0); put(o.loud); put(o.fear); put(o.worker); put(f.fived <= 0); put(news); put(f.bout);
		}
		const Rel y = rel(me.p, me.h, you.p);
		if (you.here && y.far < Sees) { put(nearOf(y.far)); put(y.c); put(y.s); put(you.v / 3.0); put(rel(you.p, you.look, me.p).c); put(you.swing > 0); put(me.fondYou); put(me.metYou <= 0); }
		else none(8);
		const auto spot = [&](bool there, V2 p, bool any)
		{
			const Rel a = rel(me.p, me.h, p);
			if (!there || (!any && a.far >= Sees)) none(3); else { put(any ? 1 / (1 + a.far) : nearOf(a.far)); put(a.c); put(a.s); }
		};
		double sd; const int k = lies(i, sd);
		spot(k >= 0, k >= 0 ? stones[k].p : V2(), false); put(k >= 0 && sd < Sees ? stones[k].high / 50 : 0);
		spot(hasHeap, heap, false);
		const bool rock = me.worker && me.hasRock;
		spot(rock, me.rock, true); put(rock ? me.rockHigh / 50 : 0); put(me.worker);
		V2 bad; double best = 1e9;
		for (const Danger& d : dangers) if (const double f = (d.p - me.p).length(); d.left > 0 && f < best) { best = f; bad = d.p; }
		spot(best < 1e9, bad, false);
		for (const double f : me.feel) put(f);
		const Rel m = rel(me.p, me.h, me.mean);
		const double md = std::min(m.far, 3.0) / 3.0;
		put(md); put(m.c * md); put(m.s * md);
		for (int f = 0; f < GolemFacts; ++f) { put(me.known[f]); spot(me.known[f] > 0, me.know[f], true); }
		for (int e = 0; e < 7; ++e) put(e == me.eye);
	}

	void GolemYard::take(int i, const float* a)
	{
		Soul& s = souls[i];
		s.wantTurn = 3.2 * std::tanh((double)a[0]);
		s.want = 1.5 * std::max(0.0, std::tanh((double)a[1]));
		double most = -1e9, sum = 0, l[NumMoves];
		for (int k = 0; k < NumMoves; ++k) { l[k] = k == (int)Move::Swing && !s.worker ? -50.0 : 4.0 * a[2 + k]; most = std::max(most, l[k]); }
		for (double& x : l) sum += x = std::exp(x - most);
		for (int k = 0; k < NumMoves; ++k) s.asks[k] = l[k] / sum;
		const float* b = a + 2 + NumMoves;
		for (int k = 0; k < 4; ++k) s.tasks[k] = std::tanh((double)b[k]);
		s.tempo = 0.35 + 1.75 / (1 + std::exp(-1.5 * b[4]));
		for (int k = 0; k < 2; ++k) s.shift[k] = { 9 * std::tanh((double)b[5 + 3 * k]), 9 * std::tanh((double)b[6 + 3 * k]), 9 * std::tanh((double)b[7 + 3 * k]) };
		most = -1e30; s.eye = 0;
		for (int k = 0; k < 7; ++k) { V2 p; double z; if (aim(i, k, p, z) && b[11 + k] > most) { most = b[11 + k]; s.eye = k; } }
		s.loud = std::max(0.0, std::tanh((double)b[18]));
		most = -1e30; s.fact = 0;
		for (int k = 0; k < GolemFacts; ++k) if (s.known[k] > 0.15 && b[19 + k] > most) { most = b[19 + k]; s.fact = k; }
	}

	void GolemYard::decide(const GolemMinds& minds, Random& r, double waver)
	{
		const int n = (int)souls.size();
		std::vector<float> all((size_t)n * GolemActions);
		float in[GolemInputs];
		for (int i = 0; i < n; ++i)
		{
			observe(i, in);
			float* a = all.data() + (size_t)i * GolemActions;
			minds.think(souls[i].mind, in, a);
			const float* s = minds.spread(souls[i].mind);
			for (int k = 0; k < GolemActions; ++k) { const double u = std::max(1e-12, r.unit()), v = r.unit(); a[k] += (float)(waver * s[k] * std::sqrt(-2 * std::log(u)) * std::cos(Round * v)); }
		}
		for (int i = 0; i < n; ++i) take(i, all.data() + (size_t)i * GolemActions);
	}

	// ---- Bodies and hands -------------------------------------------------------------------------------------------------------

	void GolemYard::stir(double dt)
	{
		const double a = 1 - std::exp(-dt / 0.13), b = 1 - std::exp(-dt / 0.18), c = 1 - std::exp(-dt / 0.08);
		for (Soul& s : souls)
		{
			for (int k = 0; k < NumMoves; ++k) s.words[k] += (s.asks[k] - s.words[k]) * a;
			for (int k = 0; k < 4; ++k) s.tones[k] += (s.tasks[k] - s.tones[k]) * b;
			const double was = s.beat;
			s.beat += Round * s.tempo * (1 - 0.5 * s.word(Move::Swing)) * dt;
			s.lands = was < Lands && s.beat >= Lands;
			if (s.beat >= Round) s.beat -= Round;
			const double ties = clamp1(s.word(Move::Sit) + s.word(Move::Stoop) + s.word(Move::Swing) + s.word(Move::Step) + s.word(Move::Whirl) + s.word(Move::Hug)
				+ 0.6 * (s.word(Move::Strike) + s.word(Move::Guard) + s.word(Move::Duck) + s.word(Move::Cower)) + 0.35 * (s.word(Move::Palms) + s.word(Move::Hail)));
			s.go = s.want * (1 - ties) * (s.stun <= 0) * (s.hold ? 0.65 : 1.0) * (s.energy > 0.08 ? 1.0 : 0.45);
			s.turn += (s.wantTurn * (s.stun <= 0) * (1 - 0.9 * s.word(Move::Sit)) - s.turn) * c;
		}
		music = std::fmod(music + Half * dt / 0.48, 2 * Round);
	}

	void GolemYard::touch(const GolemMotion& motion, double dt, std::vector<GolemEvent>& events)
	{
		const int n = (int)souls.size();
		// Where the hands are: where the body network puts them, moved by the mind, as far as the arms go.
		for (int i = 0; i < n; ++i)
		{
			Soul& s = souls[i];
			float o[PoseChannels] = {};
			if (motion.valid())
			{
				PoseInput q;
				std::copy(s.words, s.words + NumMoves, q.words); std::copy(s.tones, s.tones + 4, q.tones);
				q.beat = s.beat; q.music = music; q.speed = s.v; q.turn = s.turn; q.holds = s.hold; q.fear = s.fear; q.kind = s.kind; q.worker = s.worker;
				V2 p; double z = 0;
				q.seen = aim(i, s.eye, p, z);
				if (q.seen) { q.aim = turned(V3{ 100 * (p.x - s.p.x), 100 * (p.y - s.p.y), 0 }, -s.h); q.aim.z = z; }
				motion.pose(q, o);
			}
			const V3 hips{ 20.0 * o[0], 20.0 * o[1], 20.0 * o[2] };
			const double yaw = o[6], lean = -14.4 * std::sin((double)o[7]);
			for (int k = 0; k < 2; ++k)
			{
				const float* arm = o + 13 + 5 * k;
				const double much = clamp1(arm[3]), side = k ? 17.9 : -17.9;
				V3 to = Hang[k] + (V3{ 20.0 * arm[0], 20.0 * arm[1], 20.0 * arm[2] } + s.shift[k] - Hang[k]) * much;
				const V3 sh{ hips.x + lean * std::cos(yaw) - side * std::sin(yaw), hips.y + lean * std::sin(yaw) + side * std::cos(yaw), 28.6 + hips.z + 14.4 * std::cos((double)o[7]) };
				const V3 q = to - sh;
				to = sh + q * std::min(1.0, 21.0 / std::max(1e-3, q.length()));
				s.palm[k] = s.palm[k] + (to - s.palm[k]) * (1 - std::exp(-dt / 0.05));
				const V3 now = turned(s.palm[k], s.h) + V3{ 100 * s.p.x, 100 * s.p.y, 0 };
				s.fast[k] = (now - s.hand[k]) * (1 / dt);
				s.hand[k] = now;
				s.idle[k] = std::max(0.0, s.idle[k] - dt);
			}
			s.stun = std::max(0.0, s.stun - dt);
		}
		const auto tell = [&](GolemEvent::Kind k, int a, int b, int hand = 1) { events.push_back({ k, a, b, souls[a].hand[hand], souls[a].fast[hand] }); };
		std::vector<uint8_t> ready(n), fives((size_t)n * n, 0), stunned(n);
		std::vector<V2> pushed(n);
		std::vector<std::array<uint8_t, 2>> spent(n, std::array<uint8_t, 2>{ 0, 0 });
		for (int i = 0; i < n; ++i) { ready[i] = souls[i].word(Move::Guard) + souls[i].word(Move::Strike) + souls[i].word(Move::Duck) > 0.4; stunned[i] = 0; }
		// Hands against bodies.
		for (int i = 0; i < n; ++i)
		{
			const Soul& s = souls[i];
			for (int j = 0; j < n; ++j)
			{
				if (i == j || (s.p - souls[j].p).length() > 1.2) continue;
				const Soul& o = souls[j];
				const double top = o.word(Move::Duck) > 0.5 ? 44.0 : 74.0;
				bool hit = false, parried = false, under = false, held = s.word(Move::Hug) > 0.4; int with = 1;
				for (int a = 0; a < 2; ++a)
				{
					const V3 &h = s.hand[a], &f = s.fast[a];
					const V2 to{ 100 * o.p.x - h.x, 100 * o.p.y - h.y };
					const double far = std::max(1e-3, to.length()), close = (f.x * to.x + f.y * to.y) / far;
					held = held && far < 26 && std::hypot(f.x, f.y) < 60 && h.z > 18 && h.z < 74;
					if (far >= 22 || h.z <= 18 || close <= 75 || s.word(Move::Strike) <= 0.35 || s.idle[a] > 0 || s.stun > 0 || h.z >= 80) continue;
					spent[i][a] = 1;
					if (h.z >= top) { under = true; with = a; continue; }
					bool shield = false;
					for (int b = 0; b < 2; ++b) shield |= o.words[(int)Move::Guard] > 0.3 && (h - o.hand[b]).length() < 11 && o.palm[b].x > 9;
					(shield ? parried : hit) = true; with = a;
				}
				if (hit)
				{
					tell(ready[j] ? GolemEvent::Hit : GolemEvent::Rude, i, j, with);
					const V2 d = o.p - s.p;
					pushed[j] = pushed[j] + d * (0.07 / std::max(0.1, d.length())); stunned[j] = 1;
				}
				else { if (parried) tell(GolemEvent::Parried, i, j, with); if (under) tell(GolemEvent::Ducked, i, j, with); }
				// Two slow hands on another's back.
				Bond& b = bond(i, j);
				b.held = held ? b.held + dt : 0;
				if (held && b.held >= 0.58 && b.held < 0.58 + dt) tell(GolemEvent::Hugged, i, j);
				// Palms that meet half way.
				if (j > i && s.word(Move::Palms) > 0.4 && o.word(Move::Palms) > 0.4 && b.fived <= 0)
					for (int a = 0; a < 2; ++a) for (int q = 0; q < 2; ++q)
					{
						const V3 gap = o.hand[q] - s.hand[a]; const double l = std::max(1e-3, gap.length());
						if (l < 10 && (s.fast[a] - o.fast[q]).dot(gap) / l > 12 && s.palm[a].x > 17 && o.palm[q].x > 17) fives[(size_t)i * n + j] = 1;
					}
			}
			if (you.here && s.word(Move::Strike) > 0.35)
				for (int a = 0; a < 2; ++a) { const V2 d{ 100 * you.p.x - s.hand[a].x, 100 * you.p.y - s.hand[a].y }; if (d.length() < 28 && (s.fast[a].x * d.x + s.fast[a].y * d.y) / std::max(1e-3, d.length()) > 75) { tell(GolemEvent::Smacked, i, -1, a); break; } }
		}
		for (int i = 0; i < n; ++i)
		{
			Soul& s = souls[i];
			for (int a = 0; a < 2; ++a) if (spent[i][a]) s.idle[a] = 0.3;
			s.p = s.p + V2{ inside(pushed[i].x, -0.1, 0.1), inside(pushed[i].y, -0.1, 0.1) };
			if (stunned[i]) s.stun = 0.45;
			for (int j = i + 1; j < n; ++j) if (fives[(size_t)i * n + j]) { bond(i, j).fived = bond(j, i).fived = 25; tell(GolemEvent::Clapped, i, j); }
		}
		// Stones: two hands about one have it.
		std::vector<int> grabs(n, -1);
		std::vector<uint8_t> gone(stones.size(), 0);
		for (int i = 0; i < n; ++i)
		{
			const Soul& s = souls[i];
			double far; const int k = lies(i, far);
			if (k < 0 || s.hold || s.word(Move::Stoop) <= 0.35) continue;
			bool about = true;
			for (const V3& h : s.hand) about &= std::hypot(h.x - 100 * stones[k].p.x, h.y - 100 * stones[k].p.y) < 21 && std::fabs(h.z - stones[k].high) < 13;
			if (about && !gone[k]) { gone[k] = 1; grabs[i] = stones[k].id; }
		}
		for (int k = (int)stones.size() - 1; k >= 0; --k) if (gone[k]) stones.erase(stones.begin() + k);
		for (int i = 0; i < n; ++i) if (grabs[i] >= 0) { if (!souls[i].worker) { souls[i].hold = true; souls[i].load = grabs[i]; } tell(GolemEvent::Lifted, i, grabs[i]); }
		// Hands that no longer hold it let go.
		const auto bears = [&](int i) { return souls[i].word(Move::Bear) + souls[i].word(Move::Stoop); };
		const auto middle = [&](int i) { return (souls[i].hand[0] + souls[i].hand[1]) * 0.5; };
		std::vector<uint8_t> lets(n), offers((size_t)n * n, 0);
		std::vector<int> gets(n, -1), loads(n);
		for (int i = 0; i < n; ++i) { lets[i] = souls[i].hold && grabs[i] < 0 && bears(i) < 0.35; loads[i] = souls[i].load; }
		for (int i = 0; i < n; ++i) for (int j = 0; lets[i] && j < n; ++j)
			offers[(size_t)i * n + j] = i != j && !souls[j].hold && !souls[j].worker && bears(j) > 0.35 && 0.5 * (souls[j].palm[0].x + souls[j].palm[1].x) > 12 && (middle(i) - middle(j)).length() < 24;
		for (int i = 0; i < n; ++i)
		{
			if (!lets[i]) continue;
			int to = -1;
			for (int j = 0; j < n && to < 0; ++j) if (offers[(size_t)i * n + j]) to = j;
			for (int o = 0; o < i && to >= 0; ++o) if (offers[(size_t)o * n + to]) to = -1;             // another gives to that one first
			souls[i].hold = false; souls[i].load = -1;
			if (to >= 0) { gets[to] = loads[i]; tell(GolemEvent::Gave, i, to); continue; }
			const V3 m = middle(i);
			const bool home = hasHeap && std::hypot(m.x - 100 * heap.x, m.y - 100 * heap.y) < 75;
			events.push_back({ home ? GolemEvent::Heaped : GolemEvent::Dropped, i, loads[i], m, (souls[i].fast[0] + souls[i].fast[1]) * 0.5 });
		}
		for (int i = 0; i < n; ++i) if (gets[i] >= 0) { souls[i].hold = true; souls[i].load = gets[i]; }
		// A tool comes down.
		for (int i = 0; i < n; ++i)
		{
			const Soul& s = souls[i];
			if (!s.lands || !s.worker || s.word(Move::Swing) <= 0.5 || s.stun > 0) continue;
			const Rel r = rel(s.p, s.h, s.rock);
			if (s.hasRock && r.far > 0.2 && r.far < 0.78 && r.c > 0.85) tell(GolemEvent::Blow, i, -1);
			for (int j = 0; j < n; ++j) if (j != i) if (const Rel q = rel(s.p, s.h, souls[j].p); q.far < 0.75 && q.c > 0.8) tell(GolemEvent::Hurt, i, j);
		}
	}

	// ---- What comes of it ----------------------------------------------------------------------------------------------------

	void GolemYard::pass(Random& r, std::vector<GolemEvent>& events)
	{
		const int n = (int)souls.size();
		const auto id = [n](int i, int j) { return (size_t)i * n + j; };
		std::vector<double> hit((size_t)n * n, 0), rude(hit), thrown(hit), five(hit), hug(hit), gave(hit), hurt(hit);
		for (const GolemEvent& e : events)
			switch (e.kind)
			{
			case GolemEvent::Hit: ++hit[id(e.a, e.b)]; ++thrown[id(e.a, e.b)]; break;
			case GolemEvent::Parried: case GolemEvent::Ducked: ++thrown[id(e.a, e.b)]; break;
			case GolemEvent::Rude: ++rude[id(e.a, e.b)]; break;
			case GolemEvent::Clapped: five[id(e.a, e.b)] = five[id(e.b, e.a)] = 1; break;
			case GolemEvent::Hugged: ++hug[id(e.a, e.b)]; break;
			case GolemEvent::Gave: ++gave[id(e.a, e.b)]; break;
			case GolemEvent::Hurt: ++hurt[id(e.a, e.b)]; break;
			default: break;
			}
		struct Pair { double far = 1e9, c = 0; };
		std::vector<Pair> pairs((size_t)n * n);
		for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (i != j) { const Rel a = rel(souls[i].p, souls[i].h, souls[j].p); pairs[id(i, j)] = { a.far, a.c }; }
		const auto far = [&](int i, int j) { return pairs[id(i, j)].far; };
		const auto cosine = [&](int i, int j) { return pairs[id(i, j)].c; };
		const auto both = [&](int i, int j) { return cosine(i, j) > 0.6 && cosine(j, i) > 0.6; };
		const auto across = [&](const std::vector<double>& m, int i) { double s = 0; for (int j = 0; j < n; ++j) s += m[id(i, j)]; return s; };
		const auto down = [&](const std::vector<double>& m, int j) { double s = 0; for (int i = 0; i < n; ++i) s += m[id(i, j)]; return s; };
		const auto most = [&](const std::vector<double>& m, int k, bool over) { double s = 0; for (int q = 0; q < n; ++q) s = std::max(s, over ? m[id(q, k)] : m[id(k, q)]); return s; };
		for (Bond& b : bonds) { b.met = std::max(0.0, b.met - GolemStep); b.asked = std::max(0.0, b.asked - GolemStep); b.fived = std::max(0.0, b.fived - GolemStep); }
		std::vector<double> joy(n, 0);
		std::vector<uint8_t> ready(n), greeted((size_t)n * n, 0);
		for (int i = 0; i < n; ++i) ready[i] = souls[i].word(Move::Guard) + souls[i].word(Move::Strike) + souls[i].word(Move::Duck) > 0.4;
		for (int i = 0; i < n; ++i)
		{
			Soul& s = souls[i];
			s.metYou = std::max(0.0, s.metYou - GolemStep);
			// Sparring tires the wish to play; whoever is hit without having been ready is afraid.
			bool spar = false;
			for (int j = 0; j < n; ++j) spar |= i != j && ready[i] && ready[j] && both(i, j) && far(i, j) < 0.9;
			s.play = std::max(0.0, s.play - 0.05 * (across(thrown, i) + down(thrown, i)) - (spar ? GolemStep * 0.03 : 0.0));
			s.fear = std::min(1.0, s.fear + 0.5 * down(rude, i));
			s.play = std::max(0.0, s.play - 0.25 * across(rude, i));
			joy[i] += 0.25 * down(thrown, i) + 0.2 * across(thrown, i);
		}
		for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { Bond& b = bond(i, j); b.bout = std::min(1.0, b.bout + 0.12 * (thrown[id(i, j)] + thrown[id(j, i)])) * (1 - GolemStep / 25); }
		// Waving: whoever sees it may wave back within a few seconds.
		const auto hails = [&](int i, int j) { return i != j && souls[i].word(Move::Hail) > 0.45 && far(i, j) < 4.5 && cosine(i, j) > 0.6; };
		for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (hails(i, j) && bond(j, i).asked > 0 && bond(i, j).met <= 0) greeted[id(i, j)] = greeted[id(j, i)] = 1;
		for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (hails(i, j) && cosine(j, i) > 0) bond(i, j).asked = 3;
		for (int i = 0; i < n; ++i)
		{
			Soul& s = souls[i];
			bool any = false;
			for (int j = 0; j < n; ++j) if (greeted[id(i, j)]) { any = true; bond(i, j).met = 60; bond(i, j).asked = 0; if (i < j) events.push_back({ GolemEvent::Greeted, i, j, s.hand[1], {} }); }
			if (any) s.company = std::max(0.0, s.company - 0.25);
			s.play = std::max(0.0, s.play - 0.25 * most(five, i, false));
			joy[i] += 0.8 * most(five, i, false);
			s.company = std::max(0.0, s.company - 0.25 * most(hug, i, false) - 0.25 * most(hug, i, true));
			s.fear = std::max(0.0, s.fear - 0.5 * most(hug, i, true));
			joy[i] += 0.3 * (most(hug, i, false) + most(hug, i, true));
		}
		for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) bond(i, j).bout *= 1 - std::min(1.0, std::max({ five[id(i, j)], hug[id(i, j)], hug[id(j, i)] }));
		// Dancing and sitting, better together.
		const auto dance = [&](int i) { return souls[i].word(Move::Step) + souls[i].word(Move::Whirl); };
		for (int i = 0; i < n; ++i)
		{
			int dancers = 0, sitters = 0;
			for (int j = 0; j < n; ++j) if (i != j) { dancers += dance(j) > 0.5 && far(i, j) < 3.0; sitters += souls[j].word(Move::Sit) > 0.5 && far(i, j) < 1.6; }
			if (dance(i) > 0.5) souls[i].play = std::max(0.0, souls[i].play - GolemStep * 0.07 * (1 + std::min(3, dancers)));
			if (souls[i].word(Move::Sit) > 0.5) souls[i].company = std::max(0.0, souls[i].company - GolemStep * 0.03 * std::min(2, sitters));
		}
		// Conversations: what comes through of what is said, one speaker at a time.
		std::vector<int> toldBy(n, -1);
		std::vector<uint8_t> tells(n, 0), done((size_t)n * n, 0);
		for (int j = 0; j < n; ++j)
		{
			const Soul& o = souls[j];
			const auto near = [&](int i) { return i != j && far(i, j) < Hears ? clamp1(1.15 - far(i, j) / Hears) : 0.0; };
			double voices = 0;
			for (int i = 0; i < n; ++i) voices += souls[i].loud * near(i);
			for (int i = 0; i < n; ++i)
			{
				if (i == j) continue;
				const Soul& s = souls[i];
				const double says = s.loud * (0.35 + 0.65 * std::min(1.0, s.word(Move::Talk) + s.word(Move::Point))) * (s.known[s.fact] > 0.15);
				const double noise = std::max(0.0, voices - s.loud * near(i)) + 1.2 * o.loud, ears = cosine(j, i) > 0.3 ? 0.3 + 0.7 * o.word(Move::Heed) : 0.0;
				const bool to = s.eye < GolemNear && s.others[s.eye] == j;
				const double clear = to && lacks(i, j, s.fact) ? says * near(i) * ears * std::max(0.0, 1 - noise) : 0.0;
				Bond& b = bond(i, j);
				b.heard = clear > 0.02 ? b.heard + GolemStep * clear : std::max(0.0, b.heard - GolemStep * 0.4);
				if (b.heard >= 0.35) { b.heard = 0; if (toldBy[j] < 0) toldBy[j] = i; }
			}
		}
		for (int j = 0; j < n; ++j) if (toldBy[j] >= 0) tells[toldBy[j]] = 1;
		const std::vector<Soul> before = souls;
		for (int j = 0; j < n; ++j)
		{
			Soul& s = souls[j];
			s.company = std::max(0.0, s.company - 0.12 * tells[j] - (toldBy[j] >= 0 ? 0.12 : 0.0));
			if (toldBy[j] < 0) continue;
			const Soul& o = before[toldBy[j]];
			s.know[o.fact] = o.know[o.fact] + V2{ blur * r.range(-1.5, 1.5), blur * r.range(-1.5, 1.5) };
			s.known[o.fact] = o.known[o.fact] - 0.05;
			joy[j] += 0.1;
			done[id(toldBy[j], j)] = 1;
			events.push_back({ GolemEvent::Told, toldBy[j], j, {}, {} });
		}
		// Giving, and being hurt.
		std::vector<uint8_t> warm((size_t)n * n, 0);
		for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (gave[id(i, j)] > 0 && bond(i, j).fived <= 0) warm[id(i, j)] = warm[id(j, i)] = 1;
		for (int i = 0; i < n; ++i)
		{
			Soul& s = souls[i];
			s.company = std::max(0.0, s.company - 0.3 * (most(gave, i, false) + most(gave, i, true)));
			s.fear = std::min(1.0, s.fear + 0.4 * down(hurt, i));
		}
		for (int i = 0; i < n; ++i)
			for (int j = 0; j < n; ++j)
			{
				if (i == j) continue;
				if (warm[id(i, j)]) bond(i, j).fived = 25;
				double& f = bond(i, j).fond;
				const auto grow = [&](double much, double x) { f += much * std::min(1.0, x) * (1 - f); };
				grow(0.3, greeted[id(i, j)]); grow(0.35, five[id(i, j)]); grow(0.3, gave[id(i, j)] + gave[id(j, i)]); grow(0.12, done[id(i, j)] + done[id(j, i)]); grow(0.3, hug[id(i, j)]); grow(0.02, thrown[id(i, j)] + thrown[id(j, i)]);
				f = clamp1(f - 0.4 * rude[id(j, i)] - 0.2 * hurt[id(j, i)]);
			}
		for (int i = 0; i < n; ++i)
		{
			Soul& s = souls[i];
			// The person.
			const Rel y = rel(s.p, s.h, you.p);
			if (you.here && s.word(Move::Hail) > 0.45 && y.far < 5.0 && y.c > 0.6 && s.metYou <= 0) { s.metYou = 30; events.push_back({ GolemEvent::Hailed, i, -1, s.hand[1], {} }); }
			if (you.here && y.far > 1.0 && y.far < 3.2 && y.c > 0.3 && you.swing <= 0 && !s.worker) s.company = std::max(0.0, s.company - GolemStep * 0.02);
			bool risk = you.here && you.swing > 0 && y.far < 2.4;
			for (const Danger& d : dangers) risk |= d.left > 0 && (d.p - s.p).length() < 1.5;
			s.fear = risk ? std::min(1.0, s.fear + GolemStep * 2.5) : std::max(0.0, s.fear - GolemStep * 0.25);
			// Needs grow, memories fade.
			const bool sits = s.word(Move::Sit) > 0.5;
			s.joy = clamp1(s.joy * (1 - GolemStep / 2.0) + joy[i]);
			s.bored = clamp1(s.bored + GolemStep * (0.03 - 0.25 * s.word(Move::Ponder) - 0.05 * (1 - s.word(Move::Ease))));
			const double lead = std::min(3.0, (s.p - s.mean).length()) / 3.0;
			s.wander = clamp1(s.wander + GolemStep * (0.02 - 0.09 * lead));
			s.mean = s.mean + (s.p - s.mean) * (GolemStep / 9.0);
			const double hard = dance(i) + s.word(Move::Strike) + 0.6 * s.word(Move::Swing) + 0.5 * s.word(Move::Cheer);
			s.energy = clamp1(s.energy - GolemStep * (0.004 + 0.014 * s.v + 0.018 * hard) + (sits ? GolemStep * 0.12 : 0.0));
			s.company = std::min(1.0, s.company + GolemStep * 0.022);
			s.play = std::min(1.0, s.play + GolemStep * 0.022);
			// What it sees for itself it knows.
			for (double& k : s.known) k = std::max(0.0, k - GolemStep / 45);
			const auto sees = [&](int f, V2 p, double within) { if ((p - s.p).length() < within) { s.know[f] = p; s.known[f] = 1; return true; } return false; };
			double best = 1e9; const Stone* stone = nullptr;
			for (const Stone& k : stones) if (const double d = (k.p - s.p).length(); k.code < 100 && d < best) { best = d; stone = &k; }
			if (stone) sees(0, stone->p, 3.0);
			const Danger* bad = nullptr; best = 1e9;
			for (const Danger& d : dangers) if (const double f = (d.p - s.p).length(); d.left > 0 && f < best) { best = f; bad = &d; }
			if (!(bad && sees(1, bad->p, 5.0)) && you.here && you.swing > 0) sees(1, you.p, 4.0);
			const Soul* rock = nullptr; best = 1e9;
			for (const Soul& o : souls) if (o.worker && o.hasRock) if (const double d = (o.rock - s.p).length(); d < best) { best = d; rock = &o; }
			if (rock && sees(2, rock->rock, 3.0)) continue;
			const V2* sight = nullptr; best = 2.6;
			for (const V2& q : sights) if (const double d = (q - s.p).length(); d < best) { best = d; sight = &q; }
			if (sight) sees(2, *sight, 2.7);
		}
	}
}
