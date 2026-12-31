// How the parts of a village break: walls, roofs, floors and beams as slabs of 4 cm cells.
//
// A blow is read by a small network (src/texsynth/panelnet.py, trained on the simulation in src/texsynth/panel.py): it
// says how likely a crack is along every cell border around the blow.  What the cracks cut off from everything that
// holds it comes away.  Each material then breaks in its own way:
//   brick          steps along its mortar joints, mostly whole bricks; a thick wall loses its near leaf round the hole
//   cut stone      whole blocks, and angular pieces through a block when hit hard
//   plaster        a rounded patch wider than the hole falls off the brick behind it
//   roof tiles     tile by tile, off the boards they lie on
//   sound wood     long splinters along the grain, with ends like spikes
//   rotten wood    small blocks, square across the grain (brown rot), and a lot of crumbs
// The joints are those the texture draws, since both come from the same few numbers (Frame).  A piece and the hole it
// leaves share their outline point for point.
//
// Structure keeps what every slab has left and what rests on what; what loses its support comes down.
//
// Plain C++ without the engine, checked by unreal/Village/Tests/break_test.cpp.  Lengths in centimetres.
#pragma once

#include "VillagePlan.h"

#include <functional>
#include <memory>

namespace village
{
	constexpr double Cell = 4.0;          // cm
	constexpr int Patch = 64;             // cells a side the network reads
	constexpr int Channels = 7;           // numbers per cell it reads
	constexpr int MostFall = 90;          // pieces from one step of an office block's fall: the smaller ones are left out
	constexpr bool WindingOut = true;     // which way round a triangle is seen from the front, as Unreal draws them
	/** A vertex's material is a Material, or one of these: what a break shows where it is not what the weathered face shows
	 *  (SKIN in unreal/setup_village.py): rock in the colour of sandstone, baked clay full of grit, the grey stone of the oldest walls. */
	constexpr uint8_t ShownSandstone = 253, ShownClay = 254, ShownGreyStone = 255;

	enum class Family : uint8_t { Brick, Stone, Plaster, Tile, Wood, Rotten, Earth };
	enum class Tool : uint8_t { Hammer, Pickaxe, Axe };

	/** How a material looks and stands. */
	struct Stuff
	{
		Family family;
		double tile;                      // cm of wall one texture of 1024 pixels covers
		int across, down;                 // units along a row and rows in one texture (0: no joints that way)
		double bond;                      // how far each row is shifted against the last, in units
		bool upright;                     // the rows run up and down
		bool grainAlongX;                 // wood: its fibres run along the texture's x
		double strength, joint;           // of a unit (1: brick), and what a joint leaves of it
		double along, over;               // wood: strength along the fibres and across them
		double flaws;                     // how uneven the strength is
		double density;                   // kg per litre
		double vary = 0;                  // how much longer or shorter than the others a stone may be, at each end, in units
	};
	/** Where a joint lies between its two neighbours, -1 to 1, by its number and its row in the texture: the same in Joints, in
	 *  FVillageTextures::Lay and in CELL of unreal/setup_village.py.  The joints below the rows have the number LevelJoint. */
	inline double jointShift(int unit, int row)
	{
		uint32_t h = (uint32_t)unit * 374761393u + (uint32_t)row * 668265263u + 1013904223u;
		h = (h ^ (h >> 13)) * 1274126177u;
		h ^= h >> 16;
		return (double)(h & 65535u) / 32767.5 - 1.0;
	}
	constexpr int LevelJoint = 7777;
	constexpr double LevelVary = 0.55;    // of vary: how much the heights of the rows differ
	const Stuff& stuffOf(Material m);

	/** Where a material's texture lies on a slab: its place in textures (1 = one texture) for a point (u, v). */
	struct Frame
	{
		Material material = OldBrick;
		bool turned = false;              // the texture's x runs along v
		double u0 = 0, v0 = 0;            // offset in textures
		V2 at(double u, double v) const
		{
			const double k = 1.0 / stuffOf(material).tile;
			return turned ? V2{ v * k + u0, u * k + v0 } : V2{ u * k + u0, -v * k + v0 };
		}
	};

	/** Where the joints of the textures lie: a shift per material, the one the textures are made with. */
	struct Joints
	{
		uint64_t seed = 0;
		std::array<double, NumMaterials> shiftU{}, shiftV{};    // in units and in rows
		void make(uint64_t seed);
		/** Row and unit a point of the texture lies in. */
		void unitAt(Material m, double x, double y, int64_t& row, int64_t& unit) const;
		/** A place counted in rows, and in units of a row; and where the joint before one of them lies, counted the same way. */
		double rowAt(Material m, double x, double y) const;
		double alongAt(Material m, double x, double y, int64_t row) const;
		double levelOf(Material m, int64_t row) const;
		double jointOf(Material m, int64_t row, int64_t unit) const;
	};

	/** A corner of an outline.  Of the edge that starts here: the cell inside it, the one across (-1: none), and what lies there. */
	struct Point { double u = 0, v = 0; int cell = 0, other = -1; uint8_t side = 0, loose = 0; };
	enum Side : uint8_t { Made = 0, Broken = 1, Layer = 2 };     // an edge it was built with, a break, the end of a front layer
	struct Loop { std::vector<Point> points; double area = 0; };

	struct Vertex
	{
		float x, y, z, nx, ny, nz;        // place (from the mesh's origin) and normal
		float ax, ay, az, bx, by, bz;     // directions in which the texture's x and y grow
		float s, t;                       // place in the texture
		uint8_t material, light, broken, spare;    // light: how much sky it sees; broken: 255 on a fresh break
	};
	struct Mesh
	{
		std::vector<Vertex> vertices;
		std::vector<uint32_t> indices;
		void clear() { vertices.clear(); indices.clear(); }
	};
	struct BoxShape { double u0, v0, u1, v1; };

	/** What is left of a panel (or of a piece that came off it). */
	class Slab
	{
	public:
		enum : uint8_t { Shape = 1, Solid = 2, BareFront = 4, BareBack = 8,        // plaster or tiles gone
			HalfFront = 16, HalfBack = 32 };                                    // the near (far) leaf of a thick wall gone

		void make(const Panel& panel, const Joints& joints);
		const Panel* panel = nullptr;
		const Joints* joints = nullptr;
		int w = 0, h = 0;                                // cells
		int oi = 0, oj = 0;                              // where they start on the panel's grid (a piece keeps only its own part)
		std::vector<uint8_t> cell, crackRight, crackUp;  // state; cracks along the right and the upper border of a cell
		int solids = 0;
		bool touched = false;                            // anything missing or cracked
		bool loose = false;                              // a piece that lies about: nothing holds it
		double shaken = 0;                               // the blows a door has had: they work its hinges loose
		bool hung(int left) const { return left >= (0.62 + 0.045 * shaken) * w * h; }      // whether the hinges still hold what is left of it

		bool solid(int i, int j) const { return i >= 0 && j >= 0 && i < w && j < h && (cell[(size_t)j * w + i] & Solid); }
		bool shape(int i, int j) const { return i >= 0 && j >= 0 && i < w && j < h && (cell[(size_t)j * w + i] & Shape); }
		Material layer(bool back) const { return back ? panel->back : panel->front; }
		Material under() const { return panel->kind == Kind::Roof ? panel->back : panel->core; }   // what a fallen front layer shows
		bool layered(bool back) const;
		bool leaves() const;                             // a masonry wall thick enough to lose one half first
		bool cast() const;                               // concrete cast thick, with steel in it: a column, a wall, a beam of a frame
		int level(uint8_t state, bool back) const;       // 0 whole, 1 its layer is gone, 2 its leaf is
		double depth(int level) const;                   // how far behind the face a level lies
		Frame frame(Material m, bool back) const;
		int64_t unitOf(int i, int j, Material m) const;  // the same in a layer of some material, such as the tiles on a roof
		void slideTiles();                               // tiles that have lost part of what they lay on are gone too
		int64_t unitOf(int i, int j) const;              // the brick, block, tile or plank a cell belongs to

		/** Strength across the border to the next cell on the right (or above). */
		double strength(int i, int j, bool up) const;

		/** The outlines of the cells `in` picks, warped to joints, splinters and rough breaks. */
		void outline(const std::function<bool(int, int)>& in, std::vector<Loop>& out) const;
		/** Its surface, with `origin` at zero. */
		void mesh(const V3& origin, bool inside, Mesh& out) const;
		/** For whoever stands close by: every whole stone, brick and tile of one of its faces as a shape of its own, which stands out of
		 *  the surface above, some more and some less.  What is cut through or cracked stays flush. */
		void raise(const V3& origin, bool inside, bool back, Mesh& out) const;
		bool raises(bool back) const;                    // whether that face has any
		/** Upright boxes over its solid cells, for collision. */
		void boxes(std::vector<BoxShape>& out, int most) const;
		/** Splits a set of cells into about n parts along weak borders.  label: -1 outside the set.  `asOne`: what no part reaches
		 *  goes with the first part, and does not become parts of its own. */
		int partition(std::vector<int>& label, int n, Random& r, bool quick = false, bool asOne = false) const;
		V2 middle() const;                               // of its solid cells
		double volume() const { return solids * Cell * Cell * panel->thick; }   // cubic cm
	private:
		friend class Structure;
		void lights(bool inside, uint8_t& front, uint8_t& back) const;      // how much sky its two sides see
		bool onGround(int i, int j) const;               // whether a cell stands on the ground
		uint8_t damp(double v) const;                    // moss at this height: thick at the foot of a wall, thinner above; on a roof it is the eaves that stay wet.  255 is kept for cracks
		Family family() const { return stuffOf(panel->core == Rock ? panel->front : panel->core).family; }
		uint64_t salt = 0;
		double flaw(double u, double v) const;
		V2 warp(double u, double v) const;
		double lineU(int i, int j) const;                // where the border left of cell (i, j) really runs
		double lineV(int i, int j) const;                // and the one below it
		bool jointU(int i, int j) const;                 // whether the border left of a cell lies in a joint
		bool jointV(int i, int j) const;
		V2 node(int i, int j, bool soft, bool& free) const;   // soft: on the edge of a layer, which no joint guides; free: may be smoothed
		void between(int i, int j, bool upright, bool soft, V2 a, V2 b, std::vector<V2>& out, bool& free) const;
		static int clampIndex(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
	};

	/** Something that came off. */
	struct Piece
	{
		std::shared_ptr<Slab> slab;
		int panel = -1;
		double speed = 0;                                // how hard it is thrown, along the blow
		V2 middle;                                       // in the panel's (u, v)
	};
	struct Crumb { V3 at; V3 way; float size; uint8_t material; };
	struct Outcome
	{
		std::vector<Piece> pieces;
		std::vector<Crumb> crumbs;
		std::vector<int> changed;                        // panels whose shape is different now
		int gone = 0;                                    // cells that came off
		bool cracked = false;
	};

	/** The network: reads Channels x Patch x Patch numbers, writes 3 x Patch x Patch.  False when there is none. */
	using Network = std::function<bool(const float*, float*)>;

	class Structure
	{
	public:
		/** `each` runs a job for 0 to n - 1, on as many threads as it likes. */
		using ForEach = std::function<void(int, const std::function<void(int)>&)>;
		void make(const Plan& plan, const ForEach& each = [](int n, const std::function<void(int)>& job) { for (int k = 0; k < n; ++k) job(k); });
		const Plan* plan = nullptr;
		Joints joints;
		std::vector<Slab> slabs;                          // one per panel

		/** A blow on a panel at (u, v).  `back`: from behind.  `angle`: of an axe's edge against U.
		 *  `power`: 1 is a firm blow.  Pieces go along the blow. */
		void strike(int panel, double u, double v, bool back, Tool tool, double angle, double power, uint64_t salt, const Network& net, Outcome& out);
		/** A blow on a piece that lies about: it splits along its weak lines.  Gives the parts, or nothing if it holds. */
		void split(Slab& piece, double u, double v, Tool tool, double power, uint64_t salt, Outcome& out);
		/** A blow on something that was built and stands by itself: what is struck comes off, with all that then has no way down to its foot
		 *  (a floor keeps its largest part).  What stays is the last of the parts, and `stands` is true; if it cannot stand, all of it falls. */
		void chip(const Slab& piece, double u, double v, Tool tool, double power, uint64_t salt, Outcome& out, bool& stands);
		/** Powder: everything within `radius` of a place is torn out of the panels, in at most about `most` pieces.  How they fly is up to the caller. */
		void blast(const V3& at, double radius, uint64_t salt, int most, Outcome& out);
		/** What bare hands can take at (u, v): a brick or stone of which a good part of the rim is free (the near half of a thick wall
		 *  first), or a light board, sill or rail as a whole.  Gives its weight in kg, 0 if it holds fast.  With `out` it comes off,
		 *  unless it weighs more than `most`. */
		double pull(int panel, double u, double v, bool back, double most, uint64_t salt, Outcome* out);
		/** What is left without support, one step of it: call again until nothing comes.  `longAgo`: it fell before anybody came, and
		 *  lies about as old rubble.  Its pieces are cut as they always were (`asOne` in partition), since one piece more or less
		 *  would lay all the rubble after it anew, and the village of a number has to stay the same. */
		void settle(const std::vector<int>& panels, Outcome& out, bool longAgo = false);
		/** Panels that touch these, for settle. */
		std::vector<int> neighbours(const std::vector<int>& panels) const;
		/** What the network reads for a blow (for tests and for the exporter's check). */
		void features(int panel, double u, double v, Tool tool, double angle, double power, float* out, int& i0, int& j0) const;
		static double grip(Tool tool, Family family);     // how well a tool works on a material

	private:
		struct Link { int other; V2 here, there; bool rests; };   // rests: this panel rests on the other
		std::vector<std::vector<Link>> links;
		void take(int panel, const std::vector<int>& label, int count, const std::vector<double>& speed, Outcome& out, bool shatter, Random& r, uint8_t leaf = 0);
		void heldCells(int panel, std::vector<uint8_t>& held) const;
	};

	/** Cuts a polygon with holes into triangles.  `loops[0]` runs counter-clockwise, holes clockwise. */
	void triangulate(const std::vector<const Loop*>& loops, std::vector<V2>& points, std::vector<uint32_t>& triangles);
}
