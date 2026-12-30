// Golems: small helpers made of what was salvaged.  100 kg of one stuff make one of them.
//   the bank    what a broken piece is made of and what it is worth (four fifths of its weight)
//   the body    about 0.8 m high, laid of bricks, stones, slates, tiles or boards in the village's own textures: no two are alike
//   the mind    a network of its own for each golem (src/texsynth/golems.py, trained by scripts/train/train_golems.py).  There are no states:
//               it answers with how much of each movement it makes, how it walks, where its hands go, whom it attends to and what it says,
//               and what comes of that follows from where hands and bodies are
//   the motion  one more network turns that into the posture of the body (src/texsynth/golem_body.py)
//   workers     cost five times as much, carry a hammer, a pickaxe or an axe, and look for their own stuff
//
// Plain C++ without the engine, checked by unreal/Village/Tests/golem_test.cpp.
#pragma once

#include "VillageBreak.h"
#include <vector>

namespace village
{
	/** What a golem can be made of; also the accounts of the bank.  In the order of KINDS in src/texsynth/golems.py. */
	enum class Stock : uint8_t { OldBrick, RedBrick, WhiteBrick, Sandstone, FieldStone, GreyStone, Slate, ClayTile, Plaster, Timber, RottenWood, Count };
	constexpr int NumStocks = (int)Stock::Count;
	constexpr double GolemKg = 100.0;                 // what one costs,
	constexpr double WorkerKg = 500.0;                // and what a worker does
	constexpr double Salvaged = 0.8;                  // what is left of a thing's weight when it is taken into the bank

	VILLAGE_API const char* nameOf(Stock s);
	/** The account a material belongs to; Count for what is worth nothing: earth, and in other kinds of places asphalt, floor coverings, metal and glass. */
	VILLAGE_API Stock stockOf(Material m);
	/** What a broken piece mostly is: the tiles of a roof while they lie on it, and else what is inside. */
	VILLAGE_API Material mainStuff(const Slab& piece);
	/** What comes of a wall or a roof that is broken. */
	VILLAGE_API Material mainStuff(const Panel& panel);
	VILLAGE_API Material skinOf(Stock s);

	/** Its parts, each a stiff piece that turns about a joint; the left one of a pair comes first. */
	enum class Limb : uint8_t { Pelvis, Chest, Head, BrowL, BrowR, ArmL, ArmR, ForeL, ForeR, HandL, HandR, ThighL, ThighR, ShinL, ShinR, FootL, FootR, Count };
	constexpr int NumLimbs = (int)Limb::Count;
	/** What a part hangs on; the pelvis on itself. */
	inline Limb parentOf(Limb l)
	{
		static constexpr Limb Of[NumLimbs] = { Limb::Pelvis, Limb::Pelvis, Limb::Chest, Limb::Head, Limb::Head, Limb::Chest, Limb::Chest, Limb::ArmL, Limb::ArmR, Limb::ForeL, Limb::ForeR, Limb::Pelvis, Limb::Pelvis, Limb::ThighL, Limb::ThighR, Limb::ShinL, Limb::ShinR };
		return Of[(int)l];
	}

	enum class GolemTool : uint8_t { Hammer, Pickaxe, Axe };
	/** What a worker breaks its own stuff with. */
	VILLAGE_API GolemTool toolOf(Stock s);

	/** One golem's body.  Every part is a mesh around the joint it turns about; X is forward, Y right, Z up, centimetres. */
	struct GolemBody
	{
		Mesh skin[NumLimbs];                          // in the village's textures
		Mesh paint[NumLimbs];                         // small things in colours of their own: leaves, mushrooms, sockets
		Mesh eyes;                                    // about the head's joint; they shine
		Mesh tool;                                    // a worker's, about where its right hand holds it: X along the shaft, the head strikes along -Z
		V3 joint[NumLimbs];                           // where each part hangs, from the ground between the feet, as it stands straight
		V3 eye[2];                                    // about the head's joint
		double tall = 0;
	};
	VILLAGE_API void makeGolem(Stock stock, uint64_t salt, const Joints& joints, GolemBody& out, bool worker = false, bool far = false);

	// ---- How they move and what they want.  The same as in src/texsynth/golem_body.py and golems.py, where the networks were trained: change
	// both together.  The ground in metres, hands and heights in centimetres, radians and seconds.

	/** The movements a mind blends: none of them is a state, every one is a weight. */
	enum class Move : uint8_t { Ease, Hail, Talk, Heed, Laugh, Palms, Guard, Strike, Duck, Step, Whirl, Sit, Stoop, Bear, Cower, Point, Hug, Swing, Ponder, Cheer, Count };
	constexpr int NumMoves = (int)Move::Count;
	constexpr int PoseInputs = 58, PoseChannels = 41;
	/** The phase of its rhythm at which a tool comes down. */
	constexpr double Lands = 1.5 * 3.14159265358979323846;

	/** What the body network reads. */
	struct PoseInput
	{
		double words[NumMoves] = { 1 }, tones[4] = {};
		double beat = 0, music = 0, breath = 0;
		V3 aim; bool seen = false;                    // what it attends to, about itself
		double speed = 0, turn = 0, holds = 0, tired = 0, fear = 0;
		int kind = 0; bool worker = false;
		double self[3] = {};                          // what sets it apart from others of its kind, -1 to 1
	};

	/** The body network: what a mind wants, turned into the posture of the whole body (golem_body.py: CHANNELS). */
	class VILLAGE_API GolemMotion
	{
	public:
		bool read(const uint8_t* bytes, size_t count);
		bool valid() const { return numbers.size() > 0; }
		void pose(const PoseInput& in, float* out) const;
	private:
		int hidden[2] = {};
		std::vector<float> numbers;
	};

	constexpr int GolemInputs = 225, GolemActions = 45, GolemFeelers = 7, GolemFacts = 3, GolemNear = 3;
	constexpr double GolemStep = 0.2;                 // seconds between two decisions,
	constexpr double GolemBeat = 0.04;                // and between two looks at where the hands are
	constexpr double GolemFeels = 2.0;                // how far the feelers reach
	extern VILLAGE_API const double FeelerAngles[GolemFeelers];

	/** The minds, one for every golem there can be, and for the workers more: small networks of one shape. */
	class VILLAGE_API GolemMinds
	{
	public:
		bool read(const uint8_t* bytes, size_t count);
		bool valid() const { return numbers.size() > 0; }
		int count() const { return kinds * (each + workers); }
		int perKind(bool worker) const { return worker ? workers : each; }
		int first(int kind, bool worker) const { return worker ? kinds * each + kind * workers : kind * each; }
		void think(int which, const float* in, float* out) const;
		/** How much it wavers in each of its answers. */
		const float* spread(int which) const { return numbers.data() + (size_t)size * which + size - GolemActions; }
	private:
		int kinds = 0, each = 0, workers = 0, size = 0;
		std::vector<int> layers;
		std::vector<float> numbers;
	};

	/** What a golem's mind knows of itself, and what it is doing with its body. */
	struct Soul
	{
		int mind = 0, kind = 0; bool worker = false;
		V2 p, mean;                                   // where it is, and has been of late
		double h = 0, v = 0;                          // which way it looks and how fast it walks
		double turn = 0, wantTurn = 0, want = 0, go = 0;      // how fast it turns, would like to, would like to walk, and can
		double energy = 0.8, company = 0.5, play = 0.5, wander = 0.5, fear = 0, joy = 0, bored = 0.3;
		double words[NumMoves] = { 1 }, asks[NumMoves] = { 1 }, tones[4] = {}, tasks[4] = {};
		double beat = 0, tempo = 1;
		V3 shift[2], palm[2], hand[2], fast[2];       // its hands: moved by the mind; about itself; in the yard, cm; and their speed
		double idle[2] = {};
		int eye = 0, others[GolemNear] = { -1, -1, -1 };      // what it attends to: another, the person, a stone, the heap, its rock
		double loud = 0; int fact = 0;
		V2 know[GolemFacts]; double known[GolemFacts] = {};   // a stone, a danger, a worker's rock: where, and how fresh that is
		bool hold = false; int load = -1;             // carries a stone, and which
		double stun = 0;
		double fondYou = 0.5, metYou = 0;
		double feel[GolemFeelers] = {};               // from the game: 1 touching, 0 nothing near
		int seeks = -1;                               // workers take only stones of this code
		bool digs = false;                            // from the game: it is at its rock now, and has no eyes for loose stones
		std::vector<int> shuns;                       // from the game: stones that it could not get hold of
		bool hasRock = false; V2 rock; double rockHigh = 20;  // what a worker is after
		bool lands = false;                           // its tool has just come down
		double word(Move m) const { return words[(int)m]; }
	};
	/** Between two of them: how much a likes b; seconds until they greet or clap again and that b remembers a's wave; how much they have sparred; how long a has held b, and how far what a says has come through. */
	struct Bond { double fond = 0.4, met = 0, asked = 0, fived = 0, bout = 0, held = 0, heard = 0; };
	struct GolemEvent
	{
		enum Kind : uint8_t { Greeted, Told, Clapped, Hugged, Hit, Rude, Parried, Ducked, Lifted, Heaped, Dropped, Gave, Blow, Hurt, Hailed, Smacked, Count } kind;
		int a, b;                                     // who; and whom, or which stone (its id)
		V3 at, way;                                   // where a hand was, and how fast
	};

	class VILLAGE_API GolemYard
	{
	public:
		std::vector<Soul> souls;
		struct Stone { V2 p; double high = 5; int code = -1, id = -1; };
		int lies(int i, double& far) const;           // the nearest stone it could take
		std::vector<Stone> stones;                    // loose ones they could take; codes from 100 are for one worker alone
		V2 heap; bool hasHeap = false;                // where they carry them
		struct Person { V2 p; double look = 0, v = 0, swing = 0; bool here = false; } you;
		struct Danger { V2 p; double left = 0; };
		std::vector<Danger> dangers;                  // where something comes down
		std::vector<V2> sights;                       // small things to be seen, a bird's nest or a beetle: news like a worker's find
		double music = 0;                             // the phase of the beat they all dance to
		double blur = 0.25;                           // how far off the places are that one is told

		int add(const Soul& s);
		void remove(int i);
		Bond& bond(int a, int b) { return bonds[(size_t)a * souls.size() + b]; }
		const Bond& bond(int a, int b) const { return bonds[(size_t)a * souls.size() + b]; }

		void observe(int i, float* out);
		/** Everyone thinks, and wavers a little (`waver` times as much as when they learnt). */
		void decide(const GolemMinds& minds, Random& r, double waver);
		/** Takes over what a network answered. */
		void take(int i, const float* a);
		/** What it attends to: where, how high (cm), and whether it is there. */
		bool aim(int i, int which, V2& p, double& high) const;
		/** A moment (GolemBeat) of all bodies: first what they do (`go` and `turn` say how to move them), then, when they have moved, what their hands meet. */
		void stir(double dt);
		void touch(const GolemMotion& motion, double dt, std::vector<GolemEvent>& events);
		/** After five moments: what they have seen, said and heard; needs grow, memories fade. */
		void pass(Random& r, std::vector<GolemEvent>& events);
		/** For the hands of one that has just come: they hang. */
		static void hang(Soul& s);
	private:
		std::vector<Bond> bonds;
		bool lacks(int i, int j, int f) const;        // i knows something that j does not
	};
}
