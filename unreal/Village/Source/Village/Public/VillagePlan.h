// The plan of an abandoned village, made from one 64-bit seed: the lie of the land, lanes with stairs where they are
// steep, houses, a hall, barns and garden walls, and how far each has decayed.  The same seed gives the same village.
//
// The layout grows as in Emilien et al. 2012, "Procedural Generation of Villages on Arbitrary Terrains": building after
// building tries random places, a place's interest (near others but not too near, close to a lane, on gentle ground)
// decides how likely it is taken, and each new building is joined to the lanes at once, so the next one sees them.
// Lanes are cheapest paths over the ground as in Galin et al. 2010, "Procedural Generation of Roads": steep ground is
// dear, stairs are the dearer way to go steeply, and the ground is dug to the lane's profile.
//
// The same code makes other kinds of places (Place): an abandoned office park is land that is nearly level, a grid of
// streets about a plaza, and blocks with a frame of concrete, each storey of which stands on the one below.
//
// Plain C++ without the engine, so unreal/Village/Tests/plan_test.cpp checks hundreds of seeds in seconds.
// Lengths are in centimetres, as in Unreal: X forward, Y right, Z up.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifndef VILLAGE_API
#define VILLAGE_API                                // Unreal's build sets it, for what other modules may call
#elif defined(__has_include)
#if __has_include("HAL/Platform.h")
#include "HAL/Platform.h"                          // what Unreal sets it to is a word from there: a file built without a
#endif                                             // precompiled header would not know it (the plain files include nothing else of Unreal)
#endif

namespace village
{
	struct V2
	{
		double x = 0, y = 0;
		V2 operator+(V2 o) const { return { x + o.x, y + o.y }; }
		V2 operator-(V2 o) const { return { x - o.x, y - o.y }; }
		V2 operator*(double k) const { return { x * k, y * k }; }
		double dot(V2 o) const { return x * o.x + y * o.y; }
		double length() const { return std::sqrt(x * x + y * y); }
		V2 unit() const { const double l = length(); return l > 1e-9 ? V2{ x / l, y / l } : V2{ 1, 0 }; }
		V2 side() const { return { -y, x }; }
	};
	struct V3
	{
		double x = 0, y = 0, z = 0;
		V3 operator+(V3 o) const { return { x + o.x, y + o.y, z + o.z }; }
		V3 operator-(V3 o) const { return { x - o.x, y - o.y, z - o.z }; }
		V3 operator*(double k) const { return { x * k, y * k, z * k }; }
		double dot(V3 o) const { return x * o.x + y * o.y + z * o.z; }
		V3 cross(V3 o) const { return { y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x }; }
		double length() const { return std::sqrt(dot(*this)); }
		V3 unit() const { const double l = length(); return l > 1e-9 ? V3{ x / l, y / l, z / l } : V3{ 0, 0, 1 }; }
	};

	/** Numbers from a hash, so that a thing's numbers depend only on its name and the seed, not on what came before. */
	uint64_t mix(uint64_t z);
	VILLAGE_API uint64_t hashOf(uint64_t seed, uint64_t a, uint64_t b = 0, uint64_t c = 0);
	class Random
	{
	public:
		explicit Random(uint64_t s) : state(mix(s ^ 0x9E3779B97F4A7C15ull)) {}
		uint64_t next() { state += 0x9E3779B97F4A7C15ull; return mix(state); }
		double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
		double range(double a, double b) { return a + (b - a) * unit(); }
		int pick(int n) { return n > 0 ? (int)(unit() * n) : 0; }
		bool chance(double p) { return unit() < p; }
	private:
		uint64_t state;
	};
	/** Smooth noise in about [-1, 1], one bump per unit of x and y. */
	double noise(uint64_t seed, double x, double y);
	double fractal(uint64_t seed, double x, double y, int octaves, double gain = 0.5);

	/** The materials, in the order of the texture arrays (and of scripts/train/train_village.py).  The village's come first and keep
	 *  their numbers; after them the stuffs of the other kinds of places (TOWN in that script), and glass, which has no photograph. */
	enum Material : uint8_t
	{
		OldBrick, RedBrick, Ashlar, ClayPlaster, GreyPlaster, ClayTile, SlateTile, Cobble,
		FloorPlanks, PaintedPlanks, Pine, RottenWood, Trail, Soil, DryGrass, Rock,
		MossyStone, MossyAshlar, FieldStone, GreyStone, MossyBrick, WhiteBrick,
		Concrete, StainedConcrete, PaintedConcrete, Asphalt, Paving, WarmPlaster, Carpet, Linoleum, Terrazzo, FloorTile,
		Laminate, Veneer, GreyVeneer, Leather, SheetMetal, CorrugatedIron, RustyMetal, Glass, NumMaterials
	};
	constexpr int NumVillageMaterials = WhiteBrick + 1;
	VILLAGE_API const char* nameOf(Material material);          // as a person would say it: "old brick", "sheet metal"

	enum class Kind : uint8_t { Wall, Roof, Floor, Beam, Door, Step, Chimney, Garden, Fence, Prop, Trim };

	struct Rect { double u0, v0, u1, v1; };
	struct Hole { double u, v, r; };       // a place that has crumbled away: middle and radius

	/** A flat slab: a wall, a roof slope, a floor, a beam, a step.  Everything that can be broken is one of these.
	 *  It fills origin + U u + V v - N w for u in [0, width], v in [0, height] (up to `top`), w in [0, thick]. */
	struct Panel
	{
		Kind kind = Kind::Wall;
		int building = -1;                     // -1: stands on its own (garden walls, stairs of a lane)
		V3 origin, U, V, N;                    // N points out of the front face
		double width = 0, height = 0, thick = 0;
		Material front = OldBrick, back = OldBrick, core = OldBrick;    // core: what a break shows
		std::vector<Rect> openings;            // doors, windows, stair wells
		std::vector<V2> top;                   // a gable: the upper edge as (u, v) points from left to right; empty: straight
		double grainAlongU = 1.0;              // wood: 1 if its fibres run along U, 0 along V
		std::vector<Hole> holes;               // decay from before the player came
		double raggedTop = 0;                  // how far the upper edge has crumbled down, at most
		double moss = 0;                       // how damp it is at its foot, 0 to 1: moss grows there, less towards the top
		bool grounded = false;                 // stands on the ground or on a foundation along v = 0
		bool frame = false;                    // a column, beam or slab of a frame: only the frame carries it (see Plan::findContacts)
		bool inner = false;                    // both its faces look into rooms: no face of it sees the sky
		bool fixed = false;                    // the earth is behind it: only its near half can be broken off (foundations, what floors lie on)
		uint32_t salt = 0;                     // its own random number, for the texture's offset and flaws
		V3 shut, swing;                        // a door or shutter hangs on its origin: where U points when it is shut, and the way it opens
		double open = 0;                       // how far it stands open, in radians

		V3 at(double u, double v, double w = 0) const { return origin + U * u + V * v - N * w; }
		VILLAGE_API double topAt(double u) const;
		/** A door or shutter stands open by `a`.  Its hinge line runs along the face that looks at the wall when it is open, so that it
		 *  never reaches into the wall it swings against. */
		void openTo(double a) { open = a; U = shut * std::cos(a) + swing * std::sin(a); N = swing * std::cos(a) - shut * std::sin(a); }
	};

	/** Panel `held` rests on panel `by` at a place given in both panels' (u, v). */
	struct Contact { int held, by; V2 onHeld, onBy; };

	enum class BuildingType : uint8_t { Cottage, House, LongHouse, Barn, Hall, Shed, Office };
	/** What kind of place a seed is made into. */
	enum class Place : uint8_t { Village, Offices, Count };
	VILLAGE_API const char* nameOf(Place place);                // "village", "offices": for files and the command line
	struct Building
	{
		BuildingType type = BuildingType::Cottage;
		V2 middle, right;                      // right: unit vector along the front; the depth runs along right.side()
		double width = 0, depth = 0, floor = 0, base = 0;   // floor: height of the ground floor; base: the lowest ground beneath
		int storeys = 1;
		double storey = 268;                   // from one floor to the next
		double decay = 0;                      // 0 kept, 1 a ruin
		V2 door;                               // the spot in front of the door
		int firstPanel = 0, numPanels = 0;
		V3 low, high;                          // its box in the world
	};

	struct LanePoint { V2 p; double z = 0; double half = 0; bool stairs = false; };
	struct Lane { std::vector<LanePoint> points; bool mainLane = false; };

	enum class PlantType : uint8_t { DeadTree, Tree, Bush };
	struct Field { V2 middle, right; double width = 0, depth = 0; };
	struct Plant { PlantType type; V3 at; double height; uint32_t salt; };

	struct Settings
	{
		int houses = 26;
		Place place = Place::Village;
	};

	class Plan
	{
	public:
		static constexpr int Nodes = 257;              // of the height grid, 1 m apart
		static constexpr double Spacing = 100.0;
		static constexpr double Half = 0.5 * (Nodes - 1) * Spacing;

		void make(uint64_t seed, const Settings& settings = Settings());
		/** No village, only these parts, which hold each other up where they touch: one building without any land.  `indoors`: their backs
		 *  look into a room, where it is darker and dry. */
		VILLAGE_API void makeOf(uint64_t seed, const std::vector<Panel>& parts, bool indoors, double level);
		/** One house on level ground at height 0, for partsOf(0). */
		VILLAGE_API void makeHouse(uint64_t seed, BuildingType type, double decay);
		/** The parts of one of the houses, moved so that the ground at the middle of its front lies at zero and the front looks along -Y. */
		VILLAGE_API std::vector<Panel> partsOf(int building) const;

		uint64_t seed = 0;
		Place place = Place::Village;
		std::string name;                              // a made-up name for the place
		std::vector<float> height;                     // Nodes x Nodes, row by row along Y; empty without land
		double level = 0;                              // how high the ground is where there is no land
		std::vector<std::array<uint8_t, 4>> cover;     // per node: how much cobble, trail, grass and bare rock (0..255); among offices asphalt, paving, grass and bare rock
		std::vector<Building> buildings;
		std::vector<Panel> panels;
		std::vector<Contact> contacts;
		std::vector<Lane> lanes;
		int court = -1;                                // which of them is no street but the car park of a place with streets; -1: none
		std::vector<Plant> plants;
		std::vector<Field> fields;                     // meadows outside, with old walls around them
		V2 square;                                     // the middle of the village square
		double squareRadius = 0, squareHeight = 0;
		V2 start; double startYaw = 0;                 // where the player begins, and which way they look (degrees)

		/** Height of the finished ground.  Outside the grid it is the raw land. */
		double groundAt(V2 p) const;
		double rawHeight(V2 p) const;
		/** Whether a place on the ground is covered by a building (grown by a margin). */
		bool insideBuilding(V2 p, double margin) const;
		double distanceToLane(V2 p, double* half = nullptr) const;
		bool insideField(V2 p, double margin) const;
		/** How much grass grows on open land there, and how much rock shows on a slope. */
		double wildGrass(V2 p) const;
		static double bareRock(double slope);

	private:
		struct Shape { double slope = 0, turn = 0, hills = 0, bowl = 0, rough = 1; } shape;
		std::vector<float> lock;                       // how far a node is already spoken for by a lane or a house
		std::vector<uint8_t> blocked;                  // lane search cells (2 m) under buildings
		std::vector<int> laneCell;                     // lane search cells on a lane, or -1
		std::vector<float> wander;                     // how a lane search cell makes lanes bend, for no other reason

		void shapeLand();
		void layLand();
		void placeSquare(double reach = 3000, double least = 880, double most = 1250);
		void underFloors();
		void chooseStart();
		void makeOffices();
		void raiseOffice(int index);
		void addStreetThings();
		void paintTown();
		void carve(V2 p, double z, double inner, double outer, double strength);
		bool joinToLanes(V2 from, bool mainLane, double half);
		void layLane(const std::vector<V2>& path, bool mainLane, double half);
		void addShortcuts();
		bool placeBuilding(BuildingType type, int index);
		static void sizeOf(Building& b, class Random& r);
		bool fits(const Building& b, double margin) const;
		bool bars(V2 a, V2 b) const;
		void seat(Building& b);
		void raise(int index);
		void easeLanes();
		void addStairs();
		void addGardens();
		void growMoss();
		void addWell();
		void addFields();
		void addPlants();
		void paintGround();
		void findContacts();
		int add(Panel p);
	};
}
