// How a golem moves: its joints, and what they do from moment to moment.
//   the feet    stand still on the real ground, step by step, whatever the body does above them
//   the limbs   legs and arms of two bones each, bent by inverse kinematics so that feet and hands are where they have to be
//   the body    hangs on springs: it bobs, sways, leans into what it does, and swings on a little when it stops
//   the posture comes from a network (GolemMotion): how the hips, the back and the head are held, and where hands and feet are to be, for
//               whatever its mind wants at this moment.  Nothing here knows of dancing or waving
//
// Plain C++ without the engine: unreal/Village/Tests/golem_test.cpp checks it, golem_view.cpp draws it.
// Centimetres, radians, seconds; X forward, Y right, Z up.
#pragma once

#include "VillageGolem.h"

#include <functional>

namespace village
{
	/** The way something is turned: its own three axes. */
	struct Basis
	{
		V3 x{ 1, 0, 0 }, y{ 0, 1, 0 }, z{ 0, 0, 1 };
		V3 of(V3 p) const { return x * p.x + y * p.y + z * p.z; }
		V3 into(V3 p) const { return { p.dot(x), p.dot(y), p.dot(z) }; }
		Basis of(const Basis& b) const { return { of(b.x), of(b.y), of(b.z) }; }
		/** Yaw turns forward to the right, pitch lifts what is in front, roll lifts the right side. */
		static Basis turned(double yaw, double pitch = 0, double roll = 0);
	};

	/** Follows a goal like a weight on a damped spring; steady at any step of time. */
	struct Spring
	{
		double x = 0, v = 0;
		void to(double goal, double hertz, double damp, double dt);
	};
	struct Spring3
	{
		Spring a[3];
		V3 at() const { return { a[0].x, a[1].x, a[2].x }; }
		void set(V3 p) { a[0] = { p.x, 0 }; a[1] = { p.y, 0 }; a[2] = { p.z, 0 }; }
		void to(V3 g, double hertz, double damp, double dt) { a[0].to(g.x, hertz, damp, dt); a[1].to(g.y, hertz, damp, dt); a[2].to(g.z, hertz, damp, dt); }
	};

	/** What it feels and what it wants, at one moment. */
	struct RigInput
	{
		V3 p; double yaw = 0;                         // the ground between its feet, and which way it faces
		V3 v; double turn = 0;                        // how it moves and turns
		bool falls = false;
		bool carried = false;                         // someone holds it up: its legs dangle, its arms do what it likes
		PoseInput wants;                              // for the body network; `aim` is not read:
		bool seen = false; V3 aim;                    // what it attends to, in the world
		double tempo = 1;                             // how fast its rhythm runs, a second; `wants.beat` is where it is now
		V3 shift[2];                                  // how its mind moves its hands beyond that
		bool holds = false; double loadWide = 6;      // a stone in its hands, half as wide as this
		bool looks = false; V3 look;                  // the face of whom it looks at
	};

	/** Where all its parts are: about the ground between its feet, turned with it. */
	struct GolemPose
	{
		V3 at[NumLimbs]; Basis turn[NumLimbs];
		V2 gaze;                                      // cm its eyes are moved aside and up
		double lids = 1;                              // how far they are open
		V3 load; Basis loadTurn;                      // where a stone in its hands is
		V3 tool; Basis toolTurn;                      // where a worker holds its tool: X along the shaft
		bool footDown[2] = {};
		V3 sole[2];                                   // for tests: where each foot stands, in the world; it may roll about its heel or toes there
	};

	class VILLAGE_API GolemRig
	{
	public:
		/** Height of the ground near a place of the world, and which way it faces; false if there is none within a step. */
		using Ground = std::function<bool(const V3& near, double& z, V3& normal)>;

		void set(const GolemBody& body, Stock stock, uint64_t salt);
		/** Stands at once where it is told to, with no memory of before. */
		void stand(const RigInput& in, const Ground& ground);
		/** Its pieces come together; `apart` seconds ago they lay about. */
		void born() { age = 0; }
		void step(double dt, const RigInput& in, const GolemMotion& motion, const Ground& ground);
		/** Something has hit it: how fast that came (cm/s), and how high above the ground. */
		void knock(V3 push, double high);
		const GolemPose& pose() const { return out; }
		bool whole() const { return age > BornTook; }
		static constexpr double BornTook = 2.42;

		/** Bends two bones from `from` so that they end at `to`, the joint between them towards `pole`. */
		static void bend(V3 from, V3 to, V3 pole, double upper, double lower, bool knee, V3& middle, V3& end, Basis& a, Basis& b);

	private:
		struct Style { double hertz = 5, damp = 0.55, bounce = 1, sway = 1, stoop = 0, swing = 1, lift = 1, wide = 0; } style;
		struct Foot { V3 at, from, to; double yaw = 0, yawFrom = 0, t = 0, rate = 4, pitch = 0; bool air = false, dragged = false; V3 n{ 0, 0, 1 }; } feet[2];
		bool strained[2] = {};                        // a leg that cannot reach its foot any more
		struct Goal;                                  // what the body tries to do
		void walk(double dt, const RigInput& in, const Ground& ground, const Goal& g);
		void perform(const RigInput& in, const GolemMotion& motion, Goal& g, double dt);
		void solve(const RigInput& in, const Goal& g, double dt);
		void scatter();
		V3 home(const RigInput& in, const Goal& g, int i, double ahead) const;

		V3 joint[NumLimbs];
		V3 rest[NumLimbs];                            // from the joint above
		Stock kind = Stock::OldBrick;
		uint64_t salt = 0;
		Random dice{ 1 };
		double hip = 22, ankle = 5, thigh = 9, shin = 8, upper = 11, fore = 10, side = 6.8, bias = 0;
		double clock = 0, age = 100, phase = 0;
		V3 wasV, wasP; double wasYaw = 0;
		PoseInput now;                                // what it wants, a little smoother; the mind answers only now and then
		V3 aim, shift[2]; double seen = 0;
		Spring lean;
		double fell = 0;                              // how fast it came down
		bool walks = false;
		Spring3 hips, hand[2];
		Spring pel[3], che[3], hea[3], brow[2], frown[2], wrist[2], gazeX, gazeY, lids;
		double blink = 2;
		double toe[2] = {}, reachable = 1e9;
		V3 poles[2];                                  // where its elbows point
		struct Piece { V3 off; Basis turn; double from = 0; } pieces[NumLimbs];
		GolemPose out;
	};
}
