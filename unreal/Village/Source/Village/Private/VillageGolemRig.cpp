#include "VillageGolemRig.h"

#include <algorithm>
#include <cmath>

namespace village
{
	namespace
	{
		constexpr double HalfTurn = 3.14159265358979323846, FullTurn = 2 * HalfTurn;
		const V3 Up{ 0, 0, 1 };
		double within(double a, double lo, double hi) { return std::max(lo, std::min(hi, a)); }
		double ease(double t) { t = within(t, 0, 1); return t * t * (3 - 2 * t); }
		double mixed(double a, double b, double t) { return a + (b - a) * t; }
		V3 mixed(V3 a, V3 b, double t) { return a + (b - a) * t; }
		double around(double a) { return a - FullTurn * std::floor((a + HalfTurn) / FullTurn); }
		double frac(double a) { return a - std::floor(a); }
		int L(Limb l) { return (int)l; }
		int L(Limb left, int i) { return (int)left + i; }
		Basis nearer(const Basis& a, const Basis& b, double t)      // from a to b, for angles that are not large, or roughly
		{
			Basis o;
			o.z = mixed(a.z, b.z, t).unit();
			V3 x = mixed(a.x, b.x, t); x = x - o.z * x.dot(o.z);
			if (x.length() < 1e-3) { x = a.y.cross(o.z); }
			o.x = x.unit();
			o.y = o.z.cross(o.x);
			return o;
		}
	}

	Basis Basis::turned(double yaw, double pitch, double roll)
	{
		const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch), cr = std::cos(roll), sr = std::sin(roll);
		const auto spin = [&](V3 p)
		{
			p = { p.x, p.y * cr - p.z * sr, p.y * sr + p.z * cr };
			p = { p.x * cp - p.z * sp, p.y, p.x * sp + p.z * cp };
			return V3{ p.x * cy - p.y * sy, p.x * sy + p.y * cy, p.z };
		};
		return { spin({ 1, 0, 0 }), spin({ 0, 1, 0 }), spin({ 0, 0, 1 }) };
	}

	void Spring::to(double goal, double hertz, double damp, double dt)
	{
		const double w = FullTurn * hertz, f = 1 + 2 * dt * damp * w, k = dt * w * w, kk = dt * k, det = 1 / (f + kk), was = x;
		x = (f * x + dt * v + kk * goal) * det;
		v = (v + k * (goal - was)) * det;
	}

	void GolemRig::bend(V3 from, V3 to, V3 pole, double upper, double lower, bool knee, V3& middle, V3& end, Basis& a, Basis& b)
	{
		V3 u = to - from;
		double d = u.length();
		u = d > 1e-6 ? u * (1 / d) : V3{ 0, 0, -1 };
		d = within(d, std::fabs(upper - lower) + 0.6, (upper + lower) * 0.9995);
		V3 p = pole - u * pole.dot(u);
		if (p.length() < 1e-4) p = u.cross(V3{ 0, 1, 0 }) * (knee ? -1.0 : 1.0);
		p = p.unit();
		const double c = within((upper * upper + d * d - lower * lower) / (2 * upper * d), -1, 1);
		middle = from + u * (upper * c) + p * (upper * std::sqrt(std::max(0.0, 1 - c * c)));
		end = from + u * d;
		// Both bones turn about one axis, as a hinge does: that points right for a leg or an arm that hangs.
		const V3 y = knee ? p.cross(u) : u.cross(p);
		a.z = (from - middle).unit(); a.y = y; a.x = a.y.cross(a.z);
		b.z = (middle - end).unit(); b.y = y; b.x = b.y.cross(b.z);
	}

	// ---- What the body tries to do ------------------------------------------------------------------------------------------

	struct GolemRig::Goal
	{
		V3 hips;                                      // away from where they are when it stands
		double pel[3] = {}, che[3] = {}, hea[3] = {}; // yaw, pitch, roll about its own forward; not one on top of the other
		struct Arm { double swing = 0, spread = 0.16, bend = 0.32, wrist = 0; V3 goal; double weight = 0; } arm[2];
		struct Leg { bool placed = false, lifted = false; V3 at; double yaw = 0, pitch = 0; } leg[2];
		double lift[2] = {}, frown = 0, lids = 1, quick = 1, hop = 0, free = 1;      // free: how far it looks where it likes
		V2 gaze;
	};

	void GolemRig::set(const GolemBody& body, Stock stock, uint64_t s)
	{
		kind = stock; salt = s; dice = Random(hashOf(s, 515));
		for (int k = 0; k < NumLimbs; ++k) { joint[k] = body.joint[k]; rest[k] = joint[k] - (k ? joint[L(parentOf((Limb)k))] : V3{}); }
		hip = joint[L(Limb::ThighL)].z; side = std::fabs(joint[L(Limb::ThighL)].y); ankle = joint[L(Limb::FootL)].z;
		thigh = rest[L(Limb::ShinL)].length(); shin = rest[L(Limb::FootL)].length();
		upper = rest[L(Limb::ForeL)].length(); fore = rest[L(Limb::HandL)].length();
		bias = dice.range(-1, 1);
		clock = dice.range(0, 50);
		blink = clock + dice.range(1, 4);
		// What it is made of shows in how it moves.
		style = Style();
		switch (stock)
		{
		case Stock::OldBrick:    style = { 4.2, 0.60, 0.9, 1.0, 0.06, 0.9, 1.0, 0.4 }; break;       // old, a little bent, steady
		case Stock::RedBrick:    style = { 5.0, 0.55, 1.0, 1.0, 0.00, 1.1, 1.0, 0.0 }; break;       // brisk
		case Stock::WhiteBrick:  style = { 5.2, 0.70, 0.7, 0.6, -0.05, 0.8, 1.1, -0.3 }; break;     // upright, neat steps
		case Stock::Sandstone:   style = { 4.4, 0.75, 0.6, 0.7, -0.07, 0.8, 1.0, 0.2 }; break;      // stately
		case Stock::FieldStone:  style = { 3.4, 0.50, 1.5, 1.7, 0.08, 1.2, 0.8, 1.0 }; break;       // heavy: rolls from foot to foot
		case Stock::GreyStone:   style = { 3.6, 0.55, 1.2, 1.3, 0.05, 1.0, 0.9, 0.6 }; break;
		case Stock::Slate:       style = { 7.0, 0.60, 0.7, 0.6, 0.02, 1.1, 1.3, -0.2 }; break;      // quick and sharp
		case Stock::ClayTile:    style = { 5.6, 0.42, 1.5, 1.2, 0.00, 1.3, 1.3, 0.0 }; break;       // light, it skips
		case Stock::Plaster:     style = { 3.6, 0.36, 1.5, 1.3, 0.04, 1.4, 0.9, 0.3 }; break;       // soft: everything swings after
		case Stock::Timber:      style = { 6.0, 0.45, 1.0, 0.8, 0.00, 1.3, 1.5, 0.0 }; break;       // like a puppet: lifts its knees
		default:                 style = { 4.6, 0.45, 1.1, 1.2, 0.20, 1.2, 1.2, 0.3 }; break;       // stooped, it creeps
		}
		style.hertz *= dice.range(0.92, 1.08); style.sway *= dice.range(0.85, 1.15); style.swing *= dice.range(0.85, 1.15);
		static const double Turns[NumLimbs] = { 0.50, 0.75, 1.42, 1.72, 1.78, 0.95, 1.02, 1.08, 1.15, 1.22, 1.30, 0.30, 0.36, 0.15, 0.20, 0.0, 0.05 };
		for (int k = 0; k < NumLimbs; ++k)
		{
			const double a = dice.range(0, FullTurn), far = dice.range(26, 52);
			pieces[k] = { V3{ far * std::cos(a), far * std::sin(a), k <= 2 ? 9.0 : 4.5 }, Basis::turned(dice.range(-3, 3), dice.range(-1.4, 1.4), dice.range(-1.4, 1.4)), Turns[k] };
		}
	}

	V3 GolemRig::home(const RigInput& in, const Goal& g, int i, double ahead) const
	{
		const double y = in.yaw + in.turn * ahead, s = i ? 1 : -1;
		const Basis r = Basis::turned(y);
		return in.p + in.v * ahead + r.of(g.leg[i].placed ? V3{ g.leg[i].at.x, g.leg[i].at.y, 0 } : V3{ 0.4, s * (side + 0.5 + 0.7 * style.wide), 0 });
	}

	void GolemRig::stand(const RigInput& in, const Ground& ground)
	{
		for (int i = 0; i < 2; ++i)
		{
			Foot& f = feet[i];
			f = Foot();
			f.at = home(in, Goal(), i, 0); f.yaw = in.yaw + (i ? 0.12 : -0.12);
			if (!ground(f.at, f.at.z, f.n)) { f.at.z = in.p.z; f.n = Up; }
			hand[i].set(joint[L(Limb::HandL, i)]); poles[i] = V3{ -1, i ? 0.3 : -0.3, -0.2 }.unit();
			brow[i] = frown[i] = wrist[i] = Spring();
		}
		hips.set({ 0, 0, hip - 0.8 });
		for (Spring* s : { pel, che, hea }) for (int k = 0; k < 3; ++k) s[k] = Spring();
		gazeX = gazeY = Spring(); lids = Spring(); lids.x = 1;
		walks = false; phase = 0; wasV = in.v; toe[0] = toe[1] = 0;
		out = GolemPose();
		wasP = in.p; wasYaw = in.yaw;
		now = in.wants; seen = 0; for (V3& d : shift) d = {};
	}

	// ---- The feet -----------------------------------------------------------------------------------------------------------

	void GolemRig::walk(double dt, const RigInput& in, const Ground& ground, const Goal& g)
	{
		const double speed = std::hypot(in.v.x, in.v.y);
		const Basis r = Basis::turned(in.yaw);
		const auto stands = [&](Foot& f, V3 at)                       // the ground there, if it is within a step
		{
			double z = in.p.z; V3 n = Up;
			if (!ground(at, z, n) || z < in.p.z - 11 || z > in.p.z + 15) { z = within(z, in.p.z - 5, in.p.z + 5); n = Up; }
			at.z = z; f.n = mixed(f.n, n, 1 - std::exp(-18 * dt)).unit();
			return at;
		};
		if (in.falls)                                                  // legs dangle
		{
			for (int i = 0; i < 2; ++i)
			{
				Foot& f = feet[i];
				const double s = i ? 1 : -1, kick = in.carried ? 1.6 * std::sin(3.1 * clock + 2.4 * i) : 2.5 * std::sin(9 * clock + 2.4 * i);
				const V3 to = in.p + r.of(V3{ 1.5 + s * bias * 2 + kick, s * (side + 1.5), 1.5 + 0.6 * kick });
				f.at = mixed(f.at, to, 1 - std::exp(-22 * dt)); f.yaw = in.yaw; f.pitch = -0.4; f.air = true; f.dragged = true; f.n = Up;
			}
			walks = false;
			return;
		}
		// How often it steps, and how much of the time a foot is on the ground; when it runs both are in the air in between.
		const double stretch = 0.93 * std::sqrt(std::max(1.0, (thigh + shin) * (thigh + shin) - (hip - ankle - 2.2) * (hip - ankle - 2.2)));
		const double length = std::min(9 + 0.13 * speed, 21.0) * std::sqrt(style.lift);
		const double f0 = within(speed / (2 * length), 0.7, 4.3), duty = within(2 * (stretch + 1.5) * f0 / std::max(speed, 1.0), 0.24, 0.62), swing = 1 - duty;
		const bool goes = speed > (walks ? 5 : 9) && !g.leg[0].lifted && !g.leg[1].lifted;
		if (goes && !walks)
		{
			// The foot that is further behind goes first.
			const V3 way = in.v * (1 / speed);
			phase = (feet[0].at - in.p).dot(way) < (feet[1].at - in.p).dot(way) ? 0 : 0.5;
		}
		walks = goes;
		if (walks) phase = frac(phase + f0 * dt);
		for (int i = 0; i < 2; ++i)
		{
			Foot& f = feet[i];
			const double s = i ? 1 : -1, out0 = 0.12 * s;
			if (g.leg[i].lifted)
			{
				const Goal::Leg& l = g.leg[i];
				const V3 to = in.p + r.of(l.at);
				const double k = 1 - std::exp(-26 * dt);
				f.at = mixed(f.at, to, k); f.yaw += around(in.yaw + l.yaw + out0 - f.yaw) * k; f.pitch += (l.pitch - f.pitch) * k; f.n = mixed(f.n, Up, k).unit();
				f.air = true; f.dragged = true;
				continue;
			}
			if (f.dragged) { f.dragged = false; f.air = true; f.t = 0; f.from = f.at; f.yawFrom = f.yaw; f.rate = 5; }
			const double p = frac(phase + 0.5 * i);
			if (walks)
			{
				if (!f.air && p < 0.55 * swing) { f.air = true; f.from = f.at; f.yawFrom = f.yaw; f.t = p / swing; }
				if (f.air) f.rate = f0 / swing;
			}
			else if (!f.air && !feet[1 - i].air)
			{
				// Standing: a foot that is no longer where it belongs is set anew, the worse one first.
				const auto off = [&](int j) { const V3 d = feet[j].at - home(in, g, j, 0); return std::hypot(d.x, d.y) / 4.0 + std::fabs(around(feet[j].yaw - in.yaw - g.leg[j].yaw - (j ? 0.12 : -0.12))) / 0.42 + (std::fabs(d.z) > 14 ? 2.0 : 0.0); };
				if (off(i) > 1 && off(i) >= off(1 - i)) { f.air = true; f.t = 0; f.from = f.at; f.yawFrom = f.yaw; f.rate = 4.2 + 0.5 * std::fabs(in.turn); }
			}
			if (f.air)
			{
				f.t += f.rate * dt;
				const double left = std::max(0.0, 1 - f.t) / f.rate, ahead = left + (walks ? 0.5 * duty / f0 : 0.0);
				const V3 goal = stands(f, home(in, g, i, ahead));
				// Where it will come down changes when the golem turns or stops: the foot follows that, but does not jump.
				if (f.t <= 1.5 * f.rate * dt) f.to = goal; else f.to = mixed(f.to, goal, 1 - std::exp(-16 * dt));
				const V3 to = f.to;
				const double yaw = in.yaw + in.turn * ahead + out0 + g.leg[i].yaw, t = std::min(1.0, f.t), k = ease(t);
				const double high = (2.8 + 0.018 * speed) * style.lift + std::max(0.0, to.z - f.from.z) * 0.35;
				f.at = mixed(f.from, to, k);
				f.at.z += high * std::pow(std::sin(HalfTurn * t), 0.9);
				f.yaw = f.yawFrom + around(yaw - f.yawFrom) * k;
				// Rolls off over the toes and comes down on the heel.
				const double fast = std::min(1.0, speed / 60);
				f.pitch = fast * (t < 0.55 ? mixed(-0.65, 0.18, ease(t / 0.55)) : mixed(0.18, 0.12, t)) * (0.6 + 0.4 * style.lift);
				if (f.t >= 1) { f.air = false; f.at = to; f.yaw = yaw; hips.a[2].v -= (3 + 0.06 * speed) * style.bounce; }
			}
			else f.pitch += ((walks ? 0.0 : g.leg[i].pitch) - f.pitch) * (1 - std::exp(-22 * dt));
		}
	}

	// ---- What it wants -------------------------------------------------------------------------------------------------------

	/** The mind answers five times a second, and its answers reach the body smoothly; the body network makes a posture of them. */
	void GolemRig::perform(const RigInput& in, const GolemMotion& motion, Goal& g, double dt)
	{
		const double k = 1 - std::exp(-dt / 0.05), slow = 1 - std::exp(-dt / 0.12);
		for (int m = 0; m < NumMoves; ++m) now.words[m] += (in.wants.words[m] - now.words[m]) * k;
		for (int m = 0; m < 4; ++m) now.tones[m] += (in.wants.tones[m] - now.tones[m]) * k;
		for (int i = 0; i < 2; ++i) shift[i] = mixed(shift[i], in.shift[i], k);
		now.beat += FullTurn * in.tempo * dt; now.beat += around(in.wants.beat - now.beat) * k;
		now.music += HalfTurn * dt / 0.48; now.music += 2 * around(0.5 * (in.wants.music - now.music)) * k;
		now.breath = 1.7 * clock;
		now.speed += (in.wants.speed - now.speed) * k; now.turn += (in.turn - now.turn) * k; now.holds += ((in.holds ? 1.0 : 0.0) - now.holds) * k;
		now.tired += (in.wants.tired - now.tired) * slow; now.fear += (in.wants.fear - now.fear) * slow;
		now.kind = in.wants.kind; now.worker = in.wants.worker;
		for (int m = 0; m < 3; ++m) now.self[m] = in.wants.self[m];
		// What it turns its attention to: its eye goes there, it does not jump.
		const V3 at = Basis::turned(in.yaw).into(in.aim - in.p);
		if (in.seen) aim = seen < 0.02 ? at : mixed(aim, at, 1 - std::exp(-dt / 0.09));
		seen += ((in.seen ? 1.0 : 0.0) - seen) * slow;
		if (!motion.valid()) return;
		float o[PoseChannels], u[PoseChannels];
		now.aim = aim; now.seen = seen > 0.02;
		motion.pose(now, o);
		if (now.seen && seen < 0.98) { now.seen = false; motion.pose(now, u); for (int c = 0; c < PoseChannels; ++c) o[c] = (float)mixed(u[c], o[c], seen); }

		g.hips = g.hips + V3{ 20.0 * o[0], 20.0 * o[1], 20.0 * o[2] };
		for (int c = 0; c < 3; ++c) { g.pel[c] += o[3 + c]; g.che[c] += o[6 + c]; g.hea[c] += o[9 + c]; }
		g.free = within(o[12], 0, 1);
		g.hop = std::max(0.0, 20.0 * o[35] - 0.15);
		const double bear = now.words[(int)Move::Bear];
		for (int i = 0; i < 2; ++i)
		{
			const float* a = o + 13 + 5 * i; const float* l = o + 23 + 6 * i;
			const double much = ease((a[3] - 0.03) / 0.9), s = i ? 1 : -1;
			V3 to = V3{ 20.0 * a[0], 20.0 * a[1], 20.0 * a[2] + g.hop } + shift[i] * within(a[3], 0, 1);
			if (in.holds) to.y += s * bear * (within(in.loadWide, 3, 11) + 3.4 - 9.8);                      // about the stone as it is
			g.arm[i].goal = to; g.arm[i].weight = much; g.arm[i].wrist = much * a[4];
			if (l[3] > 0.3)
			{
				Goal::Leg& leg = g.leg[i];
				const double q = ease((l[3] - 0.3) / 0.35);
				const V3 stand{ 0.4, s * (side + 0.5 + 0.7 * style.wide), 0 };
				leg.placed = true; leg.at = mixed(stand, V3{ 20.0 * l[0], 20.0 * l[1], std::max(0.0, 20.0 * l[2]) }, q); leg.pitch = q * l[4]; leg.yaw = q * l[5];
				leg.lifted = leg.at.z > 0.9;
			}
		}
		g.lift[0] = o[36]; g.lift[1] = o[37]; g.frown = o[38] + 0.05 * bias; g.lids = o[39]; g.quick = within(o[40], 0.7, 2.6);
	}

	void GolemRig::knock(V3 push, double high)
	{
		// What is hit goes along, and the rest hangs on to it: only the springs know of it.
		const V3 d = Basis::turned(wasYaw).into(push) * (1 / 200.0);
		const double up = within((high - 28) / 30, 0, 1);
		che[1].v -= 9 * d.x * (0.4 + 0.6 * up); che[2].v -= 8 * d.y * (0.4 + 0.6 * up); che[0].v += 4 * d.y;
		hea[1].v -= 14 * d.x * up; hea[2].v -= 11 * d.y * up;
		hips.a[0].v += 55 * d.x; hips.a[1].v += 55 * d.y; hips.a[2].v -= 25;
		lids.v += 9;
		for (int i = 0; i < 2; ++i) { brow[i].v += 18; hand[i].a[0].v -= 60 * d.x; hand[i].a[2].v += 70; }
	}

	// ---- One moment ---------------------------------------------------------------------------------------------------------

	void GolemRig::step(double dt, const RigInput& in, const GolemMotion& motion, const Ground& ground)
	{
		if (dt <= 0) return;
		dt = std::min(dt, 0.1);
		clock += dt; age += dt;
		if ((in.p - wasP).length() > 70) stand(in, ground);
		// A step in the ground lifts the whole of it at once: the body follows more gently.
		if (const double dz = in.p.z - wasP.z; !in.falls && std::fabs(dz) > 0.01) { hips.a[2].x -= dz; for (Spring3& h : hand) h.a[2].x -= dz; }
		else if (in.falls && !in.carried) fell = std::min(fell, in.v.z);
		if (!in.falls && fell < -60) { hips.a[2].v += 0.45 * std::max(fell, -400.0); fell = 0; }
		wasP = in.p; wasYaw = in.yaw;

		const double speed = std::hypot(in.v.x, in.v.y), go = within(speed / 60, 0, 1), run = within((speed - 130) / 90, 0, 1);
		const Basis r = Basis::turned(in.yaw);
		Goal g;
		// Standing and walking: breath, waddle, arms against legs, and a lean into where it goes.
		{
			const V3 gain = r.into(in.v - wasV) * (1 / dt); wasV = in.v;
			lean.to(within(0.0007 * gain.x, -0.16, 0.16), 2.2, 0.8, dt);
			const V3 fl = r.into(feet[0].at - in.p), fr = r.into(feet[1].at - in.p);
			const double open = within(fl.x - fr.x, -26, 26);
			const double over = (feet[0].air && !feet[1].air ? 1 : feet[1].air && !feet[0].air ? -1 : 0) * (feet[0].dragged || feet[1].dragged ? 0.4 : 1);
			g.hips = { 0, over * mixed(2.1, 1.0, go) * style.sway, -0.3 - 0.9 * run + 0.18 * std::sin(1.7 * clock) + go * (1 - run) * style.bounce * (0.9 * std::fabs(std::sin(FullTurn * phase)) - 0.6) };
			g.pel[0] = 0.013 * open; g.pel[1] = -0.05 * go - 0.12 * run; g.pel[2] = 0.055 * over * style.sway;
			g.che[0] = -0.011 * open + 0.05 * in.turn; g.che[1] = -0.03 - 0.06 * go - 0.22 * run - lean.x ; g.che[2] = -0.06 * over * style.sway - 0.0006 * within(in.turn, -4, 4) * std::min(speed, 250.0);
			for (int i = 0; i < 2; ++i)
			{
				const double s = i ? 1 : -1;
				g.arm[i].swing = -0.021 * -s * open * style.swing + 0.03 * std::sin(1.3 * clock + i) + 0.25 * run + 0.6 * style.stoop;
				g.arm[i].spread = 0.15 + 0.03 * std::sin(1.7 * clock) + 0.05 * go;
				g.arm[i].bend = 0.30 + 0.25 * go + 0.75 * run + 0.10 * std::max(0.0, g.arm[i].swing);
			}
		}
		if (whole()) perform(in, motion, g, dt);
		if (in.falls && !in.carried) for (int i = 0; i < 2; ++i) if (!in.holds) { const V3 to{ 3, (i ? 1 : -1) * 32.0, 55 + 3 * std::sin(17 * clock + 2 * i) }; g.arm[i].goal = mixed(g.arm[i].goal, to, g.arm[i].weight > 0 ? 0.8 : 1.0); g.arm[i].weight = std::max(g.arm[i].weight, 0.8); }
		if (g.hop > 0.3)
			for (int i = 0; i < 2; ++i)
			{
				Goal::Leg& l = g.leg[i];
				if (!l.placed) l.at = V3{ 0.4, (i ? 1 : -1) * (side + 0.5 + 0.7 * style.wide), 0 };
				l.placed = l.lifted = true; l.at.z += g.hop; l.pitch -= 0.05 * g.hop;
			}
		g.hips.z += g.hop;

		// Its head: towards whom it looks at, or here and there for a while.
		{
			const uint64_t n = (uint64_t)std::floor(clock / 1.9 + 3 * bias + 10);
			const double sleepy = in.wants.tired > 0.6 && now.words[(int)Move::Sit] > 0.5 ? 0 : 1;
			double yaw = sleepy * ((double)(hashOf(salt, 71, n) % 1000) / 999 - 0.5) * 1.2, pitch = sleepy * ((double)(hashOf(salt, 72, n) % 1000) / 999 - 0.55) * 0.35;
			if (go > 0.2) { yaw = 0.35 * yaw * (1 - run) + 0.16 * in.turn; pitch = 0; }
			if (in.looks)
			{
				const V3 d = r.into(in.look - in.p) - V3{ hips.a[0].x + 6, hips.a[1].x, hips.a[2].x + joint[L(Limb::Head)].z - hip + 11 };
				const double side0 = std::atan2(d.y, d.x);
				if (std::fabs(side0) < 2.0) { yaw = within(side0, -1.25, 1.25); pitch = within(std::atan2(d.z, std::hypot(d.x, d.y)), -0.6, 0.65); }
			}
			yaw *= g.free; pitch *= g.free;
			g.gaze = { within(1.6 * (g.hea[0] + yaw - hea[0].x), -0.7, 0.7), within(1.4 * (g.hea[1] + pitch - hea[1].x), -0.4, 0.4) };
			g.hea[0] += yaw + 0.4 * (1 - g.free) * g.che[0]; g.hea[1] += pitch;
			g.che[0] += 0.25 * yaw * (1 - go);
		}
		g.hea[1] += 0.25 * g.che[1] + 0.25 * style.stoop;
		g.hea[2] += -0.5 * g.che[2];

		walk(dt, in, ground, g);
		solve(in, g, dt);
	}

	void GolemRig::solve(const RigInput& in, const Goal& g, double dt)
	{
		const double hz = style.hertz * g.quick;
		const Basis r = Basis::turned(in.yaw);
		// ---- the body, on its springs
		V3 goal = V3{ 0, 0, hip } + g.hips;
		goal.z = std::min(goal.z, reachable - 0.15);                                                  // it bends its knees in time for a long step
		hips.a[0].to(goal.x, 0.7 * hz, 0.8, dt); hips.a[1].to(goal.y, 0.6 * hz, 0.8, dt); hips.a[2].to(goal.z, mixed(1.1 * hz, now.words[(int)Move::Sit] > 0.5 ? 3.2 : 9.0, now.words[(int)Move::Sit] > 0.5 ? 1.0 : within(g.hop / 1.5, 0, 1)), style.damp + 0.1, dt);
		// However low it crouches, its legs do not fold up altogether: a knee would not know where to point.
		const double lowest = (ankle + 0.52 * (thigh + shin) - rest[L(Limb::ThighL)].z) * (1 - std::min(1.0, 2 * now.words[(int)Move::Sit]));
		if (hips.a[2].x < lowest && !in.falls) { hips.a[2].x = std::min(lowest, hips.a[2].x + 90 * dt); hips.a[2].v = std::max(hips.a[2].v, 0.0); }
		for (int k = 0; k < 3; ++k) { pel[k].to(g.pel[k], 0.9 * hz, style.damp + 0.2, dt); che[k].to(g.che[k], 0.75 * hz, style.damp, dt); hea[k].to(within(g.hea[k], k ? -0.95 : g.che[0] - 1.2, k ? 0.8 : g.che[0] + 1.2), k ? 0.62 * hz : 0.52 * hz, 0.72, dt); }
		const Basis P = Basis::turned(pel[0].x, pel[1].x, pel[2].x), C = Basis::turned(che[0].x, che[1].x, che[2].x), H = Basis::turned(hea[0].x, hea[1].x, hea[2].x);

		// ---- where its feet are, and so how high its hips can be
		// A foot that stands does not slide: before it would, the hips come along.
		for (int round = 0; round < 2; ++round)
			for (int i = 0; i < 2; ++i)
			{
				if (feet[i].air) continue;
				const V3 a = r.into(feet[i].at - in.p) + V3{ 0, 0, ankle } - hips.at() - P.of(rest[L(Limb::ThighL, i)]);
				const double flat = std::hypot(a.x, a.y), can = 0.86 * (thigh + shin);
				if (flat <= can) continue;
				if (flat > 0.89 * (thigh + shin)) strained[i] = true;            // too far off
				const double k = std::min(flat - can, 110 * dt) / flat;
				hips.a[0].x += a.x * k; hips.a[1].x += a.y * k; hips.a[0].v *= 0.8; hips.a[1].v *= 0.8;
			}
		// A leg that is stretched all the way takes its foot along: that foot is no longer standing but on its way to a better place.
		for (int i = 0; i < 2; ++i)
		{
			if (strained[i] && !feet[i].air) { Foot& f = feet[i]; f.air = true; f.t = 0; f.from = f.at; f.yawFrom = f.yaw; f.rate = std::max(f.rate, 5.5); }
			strained[i] = false;
		}
		V3 ankles[2], pivots[2]; Basis sole[2], flats[2];
		double most = 1e9, soon = 1e9; V3 feetAt[2];
		for (int i = 0; i < 2; ++i)
		{
			const Foot& f = feet[i];
			const V3 at = r.into(f.at - in.p), hipAt = hips.at() + P.of(rest[L(Limb::ThighL, i)]);
			double want = f.pitch;
			if (!f.air) want = std::min(want, -within((hipAt.x - at.x - 3.0) * 0.085, 0, 0.8));             // its heel comes up when it is left behind
			toe[i] += (want - toe[i]) * (1 - std::exp(-(f.air ? 40 : 26) * dt));
			const double yaw = around(f.yaw - in.yaw);
			V3 n = r.into(f.n); n = V3{ within(n.x, -0.5, 0.5), within(n.y, -0.5, 0.5), std::max(n.z, 0.6) }.unit();
			Basis flat; flat.z = n; flat.x = V3{ std::cos(yaw), std::sin(yaw), 0 }; flat.x = (flat.x - n * flat.x.dot(n)).unit(); flat.y = flat.z.cross(flat.x);
			const Basis t = flat.of(Basis::turned(0, toe[i]));
			feetAt[i] = at; flats[i] = flat;
			const auto put = [&]
			{
				const Basis t = flat.of(Basis::turned(0, toe[i]));
				pivots[i] = { toe[i] < 0 ? 6.0 : -4.5, 0, 0 };
				ankles[i] = at + flat.of(pivots[i]) + t.of(V3{ 0, 0, ankle } - pivots[i]);
				sole[i] = t;
				const V3 d = ankles[i] - hipAt;
				const double reach = (thigh + shin) * 0.997, flat2 = d.x * d.x + d.y * d.y;
				return flat2 < reach * reach ? ankles[i].z + std::sqrt(reach * reach - flat2) - P.of(rest[L(Limb::ThighL, i)]).z : ankles[i].z - P.of(rest[L(Limb::ThighL, i)]).z;
			};
			double can = put();
			if (!f.air) while (can < hips.a[2].x && toe[i] > -0.95 && hipAt.x > at.x) { toe[i] -= 0.03; can = put(); }      // the heel comes up as far as it has to
			if (!f.air) most = std::min(most, can);
			if (!f.air || (f.t > 0.5 && !f.dragged)) soon = std::min(soon, can);
		}
		reachable = std::max(soon, 0.62 * hip);
		if (most < 1e8 && hips.a[2].x > most) { hips.a[2].x = std::max(most, 5.0); hips.a[2].v = std::min(hips.a[2].v, 0.0); }

		V3 at[NumLimbs]; Basis t[NumLimbs];
		at[0] = hips.at(); t[0] = P;
		at[L(Limb::Chest)] = at[0] + P.of(rest[L(Limb::Chest)]); t[L(Limb::Chest)] = C;
		at[L(Limb::Head)] = at[L(Limb::Chest)] + C.of(rest[L(Limb::Head)]); t[L(Limb::Head)] = H;
		for (int i = 1; i >= 0; --i)
		{
			const double s = i ? 1 : -1;
			// ---- a leg
			const int T = L(Limb::ThighL, i), S = L(Limb::ShinL, i), F = L(Limb::FootL, i);
			at[T] = at[0] + P.of(rest[T]);
			// Its knee points where its toes do, and up when it sits with its legs before it: always across the leg, so it cannot snap over.
			V3 across = sole[i].y; across.z = 0; across = mixed(across.unit(), P.y, 0.4).unit();
			const V3 leg = (ankles[i] - at[T]).unit(), ahead = leg.cross(across) + V3{ 0, 0.10 * s, 0 };
			bend(at[T], ankles[i], ahead, thigh, shin, true, at[S], at[F], t[T], t[S]);
			t[F] = sole[i];
			// ---- an arm: it hangs and swings, or reaches for something
			const int A = L(Limb::ArmL, i), O = L(Limb::ForeL, i), N = L(Limb::HandL, i);
			const Goal::Arm& arm = g.arm[i];
			at[A] = at[L(Limb::Chest)] + C.of(rest[A]);
			const Basis U = Basis::turned(0, arm.swing, s * arm.spread), W = U.of(Basis::turned(0, arm.bend));
			const V3 hang = at[A] + C.of(U.of(V3{ 0, 0, -upper }) + W.of(V3{ 0, 0, -fore }));
			V3 to = mixed(hang, arm.goal, arm.weight);
			{
				// Not through its own belly.
				const V3 q = P.into(to - at[L(Limb::Chest)]);
				const double k = std::hypot(q.x / 12.5, q.y / 15.0);
				if (q.z > -13 && q.z < 15 && k < 1 && k > 1e-6) to = at[L(Limb::Chest)] + P.of(V3{ q.x / k, q.y / k, q.z });
			}
			// Two hands on the shaft of a pickaxe or an axe while it swings.
			if (const double w = now.worker && !i && toolOf(kind) != GolemTool::Hammer ? ease((now.words[(int)Move::Swing] - 0.3) / 0.35) : 0; w > 0) to = mixed(to, out.tool + out.toolTurn.x * 8.5, w);
			hand[i].to(to, 1.25 * hz, style.damp + 0.18, dt);
			// Not into its own shoulder: there an elbow would not know which way to point.
			V3 h = hand[i].at();
			{
				V3 d = h - at[A]; const double l = d.length(), least = 8.0;
				if (l < least) { d = l > 1e-3 ? d * (1 / l) : C.x; h = at[A] + (d + C.x * (0.8 * (1 - l / least))).unit() * least; for (int c = 0; c < 3; ++c) hand[i].a[c].x = c == 0 ? h.x : c == 1 ? h.y : h.z; }
			}
			const double high = ease((h.z - at[A].z + 9) / 15), fwd = ease((h.x - at[A].x - 4) / 12);
			const V3 aside = (V3{ mixed(-1, -0.25, high), s * mixed(0.30, 1.0, high), mixed(mixed(-0.2, -1.0, fwd), -0.55, high) }).unit();
			// The elbow keeps to the side it was on: what it points to is carried along as the arm turns, and only then drawn to where it is easy.
			{
				const V3 u = (h - at[A]).unit(), ease0 = C.of(aside);
				V3 keep = C.of(poles[i]); keep = keep - u * keep.dot(u);
				V3 want = ease0 - u * ease0.dot(u);
				const double sure = within(want.length() / 0.35, 0, 1);
				if (keep.length() < 0.05) keep = want.length() > 1e-3 ? want : u.cross(C.y);
				keep = keep.unit(); want = want.length() > 1e-3 ? want.unit() : keep;
				// About the arm, at most so fast.
				const double off = std::atan2(keep.cross(want).dot(u), keep.dot(want)), turn = within(off * (1 - std::exp(-9 * dt)) * sure, -9 * dt, 9 * dt);
				keep = keep * std::cos(turn) + u.cross(keep) * std::sin(turn);
				poles[i] = C.into(keep);
			}
			const V3 pole = C.of(poles[i]);
			bend(at[A], h, pole, upper, fore, false, at[O], at[N], t[A], t[O]);
			wrist[i].to(arm.wrist, 1.2 * hz, 0.7, dt);
			t[N] = t[O].of(Basis::turned(0, within(wrist[i].x, -1.2, 1.4)));
			if (i) { out.toolTurn = t[N]; out.tool = at[N] + t[N].of(V3{ 0.8, 0, -3.6 }); }
			// ---- a brow
			const int B = L(Limb::BrowL, i);
			brow[i].to(g.lift[i], 4.5, 0.7, dt); frown[i].to(g.frown, 4.5, 0.7, dt);
			at[B] = at[L(Limb::Head)] + H.of(rest[B] + V3{ 0, 0, within(brow[i].x, -1.0, 1.8) });
			t[B] = H.of(Basis::turned(0, 0, s * within(frown[i].x, -0.5, 0.5)));
		}
		// ---- what it carries
		{
			const V3 a = at[L(Limb::HandL)] + t[L(Limb::HandL)].of(V3{ 1.5, 0, -3 }), b = at[L(Limb::HandR)] + t[L(Limb::HandR)].of(V3{ 1.5, 0, -3 });
			out.load = mixed(a, b, 0.5);
			V3 across = b - a; across.z *= 0.6; across = across.length() > 1 ? across.unit() : C.y;
			Basis l; l.y = across; l.z = (Up - across * across.z).unit(); l.x = l.y.cross(l.z);
			out.loadTurn = l;
		}
		// ---- its eyes
		gazeX.to(g.gaze.x, 6, 0.8, dt); gazeY.to(g.gaze.y, 6, 0.8, dt);
		out.gaze = { gazeX.x, gazeY.x };
		lids.to(whole() ? g.lids : age < 1.7 ? 0.04 : 0.5, 7, 0.8, dt);
		out.lids = within(lids.x, 0.04, 1.35);
		if (clock > blink) { if (clock < blink + 0.12) out.lids = 0.05; else blink = clock + (dice.chance(0.15) ? 0.12 : dice.range(1.4, 5.5)); }

		for (int k = 0; k < NumLimbs; ++k) { out.at[k] = at[k]; out.turn[k] = t[k]; }
		for (int i = 0; i < 2; ++i)
		{
			const int F = L(Limb::FootL, i);
			out.footDown[i] = !feet[i].air && age > BornTook;
			out.sole[i] = in.p + r.of(at[F] + sole[i].of(pivots[i] - V3{ 0, 0, ankle }) - flats[i].of(pivots[i]));
		}
		if (!whole()) scatter();
	}

	/** Its pieces lie about, tremble, and fly together one by one: first the feet, at last the brows. */
	void GolemRig::scatter()
	{
		for (int k = 0; k < NumLimbs; ++k)
		{
			const Piece& p = pieces[k];
			const double t = (age - p.from) / 0.62, u = within(t, 0, 1) - 1, q = t <= 0 ? 0 : 1 + 2.0 * u * u * u + u * u;      // out past the end and back a little
			if (t >= 1) continue;
			const double wait = within(1 + (age - p.from) / 0.25, 0, 1) * (t <= 0 ? 1 : 0), high = t > 0 ? 24 * std::sin(HalfTurn * within(t, 0, 1)) : 0, about = 1.3 * (1 - within(q, 0, 1));
			const V3 from = p.off + V3{ 0.5 * wait * std::sin(61 * age + k), 0.5 * wait * std::sin(53 * age + 2 * k), 0.8 * wait * std::fabs(std::sin(47 * age + k)) };
			const V3 way = Basis::turned(t > 0 ? about : 1.3).of(from);
			out.at[k] = mixed(way, out.at[k], q) + V3{ 0, 0, high };
			out.turn[k] = nearer(p.turn, out.turn[k], within(q, 0, 1));
		}
	}
}
