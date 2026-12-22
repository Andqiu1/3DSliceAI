// The cutting and breaking sim of pages/assets/cut.js, without its drawing.
//
// A block is a box of voxels (color, and the stored relief in alpha) whose longest side spans -1..1 in block
// units.  Its frame is the browser's: x right, y up, z towards the viewer.  The record of an object is the list
// of operations made on it (saw cuts, hammer blows, deleted pieces, scored lines); the pieces follow from that
// record the same way every time.  A surface is a plane and, for a crack, heights over a window of it.  A piece is
// the block on one chosen side of every surface that bounds it.  A scored line changes no piece: it is a groove in
// the block's voxels.
#pragma once

#include "CoreMinimal.h"
#include "SliceFractureNet.h"

class FSliceCrackNet;

/** A 3 x 3 matrix by rows, for the motions of the pieces. */
struct SLICESIM_API FSliceRot
{
	FVector3d R[3] = { FVector3d(1, 0, 0), FVector3d(0, 1, 0), FVector3d(0, 0, 1) };
	FVector3d Apply(const FVector3d& V) const { return FVector3d(R[0].Dot(V), R[1].Dot(V), R[2].Dot(V)); }
	FSliceRot operator*(const FSliceRot& B) const;
	/** Rodrigues: a turn by Angle (radians) about the unit Axis. */
	static FSliceRot Rotation(const FVector3d& Axis, double Angle);
};

struct SLICESIM_API FSliceSurface
{
	FVector3d N = FVector3d::ZeroVector, T1 = FVector3d::ZeroVector, T2 = FVector3d::ZeroVector;
	double D = 0.0;       // offset of the plane along N
	double Range = 0.0;   // twice the largest height, a little more; 0 for a flat cut
	int32 U0 = 0, V0 = 0, W = 0, H = 0;   // the window of heights on the plane, in voxels
	TArray<float> Data;   // the heights over the plane, in block units, row by row
	int32 Part = 0;       // for the further cracks of a blow: the part of the blow it splits
	TArray<float> Shape;  // while a blow is worked out: the crack's path over the plane (cut.js shapeOf)
	int32 Version = 0;    // one more each time its heights are refined, so the meshes of its pieces are made again

	/** A break first worked out at a coarser step: what it takes to work it out in full (FSliceSim::Refined). */
	struct FRefine
	{
		TArray<uint8> Color;   // the face's colour, W x H RGBA
		TArray<float> Path;    // the crack's path over the plane, per column, in block units
		TArray<float> Slab;    // the fracture network's slab of log toughness, D x H x W
		FString Material;
		int64 Seed = 0;
		FVector3d Strike = FVector3d::ZeroVector;
		int32 Polish = -1;
	};
	TSharedPtr<FRefine, ESPMode::ThreadSafe> Refine;   // set while only the coarse break is in Data

	bool HasData() const { return Data.Num() > 0; }
	/** cut.js offsetAt: negative on the first side, positive on the second, with the nearest height. */
	double OffsetNearest(const FVector3d& P, double Vox) const;
	/** The shader's cutH, in block units: the height at P with linear filtering between heights. */
	double HeightLinear(const FVector3d& P, double Vox) const;
	/** The shader's surf: the offset of P from the surface. */
	double Offset(const FVector3d& P, double Vox) const { const double U = N.Dot(P) - D; return HasData() ? U - HeightLinear(P, Vox) : U; }
	double ShapeAt(double U) const;
	static FSliceSurface Frame(const FVector3d& InN, const FVector3d& InT1, const FVector3d& Through);
};
using FSliceSurfaceRef = TSharedPtr<FSliceSurface, ESPMode::ThreadSafe>;

/** A point of a scored line: on the surface of a piece, with the way into the stone there. */
struct SLICESIM_API FSliceScorePoint
{
	FVector3d Point = FVector3d::ZeroVector, Inward = FVector3d::ZeroVector;
	bool bJoined = false;   // the line runs on from the point before this one
	int32 Piece = -1;       // the piece it was drawn on: the groove takes stone of that piece only
};

enum class ESliceTool : uint8 { Saw, Hammer, Chip, Delete, Score };

struct SLICESIM_API FSliceOp
{
	ESliceTool Tool = ESliceTool::Saw;
	int32 Target = 0;
	// A saw cut: tilt and turn of the plane in degrees, and its place between the ends of the piece (-100..100).
	double Tilt = 0.0, Turn = 0.0, Pos = 0.0;
	FSliceSurfaceRef Cut;
	// A blow.
	FVector3d Point = FVector3d::ZeroVector, Inward = FVector3d::ZeroVector, Far = FVector3d::ZeroVector;
	double Power = 1.0, Depth = 0.0;
	int64 Seed = 0;
	TArray<FSliceSurfaceRef> Cracks;
	TArray<FVector3d> Away;   // the way each part of the blow falls
	double Grow = 1.0;        // 0 to 1 while the pieces of a blow come apart
	bool bOff = false;        // a chip that has fallen away: its piece is gone
	// A scored line: its points, the voxels it changed with the four bytes each held before (for undo), the
	// voxels it counts as scored, and the box of voxels it changed (ScoreMax is one past the last).
	TArray<FSliceScorePoint> Line;
	TArray<int32> Scored, Marks;
	TArray<uint32> Before;
	FIntVector ScoreMin = FIntVector::ZeroValue, ScoreMax = FIntVector::ZeroValue;
};
using FSliceOpRef = TSharedPtr<FSliceOp, ESPMode::ThreadSafe>;

struct SLICESIM_API FSlicePiece
{
	int32 Id = 0;
	TArray<TPair<int32, int32>> Sides;   // (surface, side): the surfaces that bound the piece, -1 or +1
	TArray<TPair<int32, int32>> Path;    // (operation, part): how it moves when the block is opened
	bool bGone = false;
	int32 Count = 0;                     // points of the coarse grid inside it
	TArray<FVector3d> Points;            // filled by FSliceSim::PointsIn
	bool bHasPoints = false;
	bool bFine = false;                  // Points are of the fine grid: the piece holds under 200 of the coarse one
};

struct SLICESIM_API FSliceLayout
{
	TArray<FSliceSurfaceRef> Geo;
	TArray<FSlicePiece> Pieces;
};

struct SLICESIM_API FSliceBlock
{
	FString Name, Label;
	FIntVector Size = FIntVector::ZeroValue;   // voxels along x, y, z
	double Relief = 16.0;                      // the deepest stored relief, in voxels
	bool bGrain = false;                       // wood: the fibres run along x
	TArray<uint8> Voxels;                      // RGBA (a = stored height), x fastest, then y (rows, downwards), then z
};

/** What a ray meets: the piece, the point and the ray in block units, and the way into the face. */
struct SLICESIM_API FSliceHit
{
	int32 Piece = -1;
	double T = 0.0;
	FVector3d Point = FVector3d::ZeroVector, Ray = FVector3d::ZeroVector, Inward = FVector3d::ZeroVector;
};

struct SLICESIM_API FSliceStrikeResult
{
	bool bBroke = false;
	FString Message;
	FSliceOpRef Op;
	double Seconds = 0.0;
	FString Times;   // where the time went, for the log
};

/** The outline and depth of a chip over the struck face: along L it reaches Left and Right voxels from the point,
 * across it Wide; Depth(a, side) is how deep it goes at a voxels along L on one side, Most the deepest. */
struct SLICESIM_API FSliceChipShape
{
	FVector3d L = FVector3d(1, 0, 0);
	double Left = 1.0, Right = 1.0, Wide = 1.0, Most = 1.0;
	bool bLearned = false;           // drawn by the crack network, not the bowl
	double BowlDepth = 0.0;
	TArray<float> CurveRight, CurveLeft;   // depth at whole voxels along L, from the network's cracks
	double ScaleRight = 1.0, ScaleLeft = 1.0;
	double Depth(double A, double Ext, int32 Side) const;
};

class SLICESIM_API FSliceSim
{
public:
	static constexpr int32 MaxSurfaces = 256;   // the browser's shader allows 24 and 14; here the CPU meshes them
	static constexpr int32 MaxPieces = 256;
	static constexpr int32 Grid = 12;
	static constexpr int32 FineGrid = 40;
	static constexpr int32 Inset = 14;
	static constexpr int32 Arms = 5;
	static constexpr int32 Window = 512;
	static constexpr int32 Margin = 24;
	static constexpr double Steepest = 2.0;
	static constexpr double StonePredicted = 1.0 / 3.0;
	static constexpr double StoneStored = 0.6;
	static constexpr double ReliefCap = 0.24;

	void SetBlock(FSliceBlock&& InBlock);
	/** The block's toughness (FSliceFractureNet::MakeToughness), which breaks then read their slabs from.  Set it
	 * when nothing else reads the sim; SetBlock drops it. */
	void SetToughness(const TSharedPtr<const FSliceToughness, ESPMode::ThreadSafe>& InToughness) { Toughness = InToughness; }
	bool HasToughness() const { return Toughness.IsValid(); }
	const FSliceBlock& GetBlock() const { return Block; }
	/** Voxels of depth a stored height of 1 stands for: on a break that keeps the stored relief, and on the outer faces. */
	double StoredDeep() const;
	FVector3d Half() const { return HalfSize; }
	double Vox() const { return VoxSize; }

	// ---- the record ----------------------------------------------------------------------------------
	const TArray<FSliceOpRef>& Ops() const { return Record; }
	/** The pieces after every operation.  Call on one thread; the result stays until the record changes. */
	const FSliceLayout& Layout();
	const FSliceLayout& CachedLayout() const { check(bLaidOut); return Laid; }
	TArray<int32> Alive();
	int32 Room();
	/** How many more pieces and surfaces a layout has room for: the smaller of the two. */
	static int32 RoomIn(const FSliceLayout& L);
	int32 BiggestPiece();

	/** A saw cut through a piece (or the biggest, for -1).  Tilt and turn as cut.js PLANES, in degrees. */
	void Saw(int32 Target, double Tilt, double Turn, double Pos);
	/** One of cut.js's six saw planes, in turn. */
	void SawNext(int32 Target, double Pos = 0.0);
	void Delete(int32 Target);
	/**
	 * Score a line into the stone: a groove HalfWidth voxels to each side of the line and Depth voxels deep.  Its
	 * voxels get the brightness DarkLuminance (0..1, that of the material's darkest veins or less) and a lower
	 * stored height, so the groove shows.  Nothing else records it for the networks: they read dark stone as weak,
	 * as they do for veins, and so find a line of weak stone there.  A line scored over an older one goes deeper
	 * by Depth.  The groove takes only voxels of the piece each point was drawn on (FSliceScorePoint::Piece), so a
	 * line on a broken face leaves the face of the piece lying against it as it was.  Returns the operation, or
	 * nothing when the line changed no voxel.  It changes the block's voxels:
	 * call it on the thread that owns the record, while no blow is being worked out.
	 */
	FSliceOpRef Score(const TArray<FSliceScorePoint>& Line, double HalfWidth, double Depth, double DarkLuminance);
	/** The point of a scored line nearest to P and no further than Reach voxels from it.  With a piece, only of
	 * the lines scored into that piece. */
	bool NearestScore(const FVector3d& P, double Reach, FVector3d& Out, int32 Piece = -1) const;
	/**
	 * How much of the scored lines around a blow its cracks run along: the share of the lines' points on the struck
	 * piece and within Reach voxels of the blow that are no more than Near voxels from a crack.  OutPoints is how
	 * many points that was.  Call it before the blow is committed.
	 */
	double ScoreFollowed(const FSliceOp& Blow, int32& OutPoints, double Reach = 100.0, double Near = 5.0) const;
	bool Undo();
	void Reset();
	void Commit(const FSliceOpRef& Op);
	/** Lay the pieces out again after an op of the record was changed in place (a chip that fell away). */
	void Refresh() { Changed(); }

	/**
	 * One blow at a point of a piece, seen along Ray; Into points straight into the face that is hit.  Works the
	 * blow out without changing the record: Commit the op it returns.  Runs the crack network, and the fracture
	 * network where it has learned the material.  Call Layout() and PointsIn(target) first; then this is safe
	 * on a worker thread while the record does not change.  A crack whose face has more than PreviewPixels pixels
	 * (0 for no limit) gets a coarse break first, with its Refine set: see Refined.
	 */
	FSliceStrikeResult Strike(int32 Target, const FVector3d& Point, const FVector3d& Into, const FVector3d& Ray, double Power,
		const FSliceCrackNet& Cracks, const FSliceFractureNet* Net, double PolishSteps = -1, int32 PreviewPixels = 0) const;
	/**
	 * The heights and range of a surface whose break was first worked out at a coarser step (its Refine is set),
	 * worked out in full: what Strike would have made with PreviewPixels 0.  Does not change the surface, so it
	 * is safe on a worker thread; put the result in on the game thread when nothing else reads the sim.
	 */
	bool Refined(const FSliceSurface& G, const FSliceFractureNet& Net, TArray<float>& OutData, double& OutRange,
		FSliceNetTimes& OutTimes, FString& OutNote) const;
	/**
	 * A chisel: a small flake comes off under the point and never splits the piece.  It runs the way the chisel
	 * is pushed along the face.  Same rules as Strike for threads.
	 */
	FSliceStrikeResult Chisel(int32 Target, const FVector3d& Point, const FVector3d& Into, const FVector3d& Ray, double Power,
		const FSliceCrackNet* Cracks, const FSliceFractureNet* Net, double PolishSteps = -1) const;

	/** Chips: radius in voxels per unit of energy, and how deep a chip goes for its radius. */
	static constexpr double ChipRadius = 18.0;
	static constexpr double ChiselRadius = 12.0;
	static constexpr double ChipDepth = 0.4;
	static constexpr double ChipRelief = 0.5;
	static constexpr double ChipSliver = 0.004;   // the crack network's chisel section: the smallest chip it keeps,
	static constexpr double ChiselEdge = 6.0;     // half the chisel's edge, in voxels,
	static constexpr double ChipBack = 5.0;       // how near the face a crack ends that came back to it,
	static constexpr double ChipWide = 0.4;       // and half the chip's width across, as a share of its length
	static constexpr double ScoreGroove = 2.0;    // how many voxels lower a scored line's stored height is

	/**
	 * A form the block starts as in place of the whole box, such as a statue.  It is one more thing a point of a
	 * piece has to be inside, like the box itself: `Depths` says how deep inside the form every voxel of a grid
	 * is, in counts of `Unit` voxels (negative outside), laid out as the block's voxels are.  The grid stands in
	 * the middle of the block's floor.  False when it does not fit in the block.  Starts the record again.
	 */
	bool SetForm(TArray<int8>&& Depths, const FIntVector& Dim, double Unit);
	void ClearForm();
	bool HasForm() const { return Form.Num() > 0; }
	/** Half the size of the stone the block starts as: the block's own, or the box around its form. */
	FVector3d StoneHalf() const
	{
		if (!Form.Num()) return HalfSize;
		return FVector3d(FMath::Min(HalfSize.X, 0.5 * FormDim.X * VoxSize), HalfSize.Y, FMath::Min(HalfSize.Z, 0.5 * FormDim.Z * VoxSize));
	}
	/** How deep inside the form a point is, in block units, negative outside; very deep when there is no form. */
	double FormDepth(const FVector3d& P) const;
	/** The way into the form at a point near its surface, or zero where it cannot be told. */
	FVector3d FormInward(const FVector3d& P) const;

	// ---- geometry ------------------------------------------------------------------------------------
	bool InPiece(const TArray<TPair<int32, int32>>& Sides, const FVector3d& P) const;
	/** The shader's within(): how far P is inside the piece across its nearest bounding surface, negative outside.
	 * The outer faces of the block are not counted. */
	double Within(const FSlicePiece& Piece, const FVector3d& P) const;
	/** Whether the surface of the piece nearest P is one of its breaks or cuts (not an outer face of the block, nor its
	 * form), and if so which way that surface faces there, into the piece, with the slope of its heights. */
	bool BreakSlope(const FSlicePiece& Piece, const FVector3d& P, FVector3d& Inward) const;
	/** What Within takes the least of: for each surface that bounds the piece, how far inside it P is, and the way
	 * that grows (the surface's own normal, turned into the piece).  The block's outer faces and the form are not
	 * among them.  An edge of the piece is where two of these are zero at once. */
	void SideDepths(const FSlicePiece& Piece, const FVector3d& P, TArray<double, TInlineAllocator<16>>& Depths, TArray<FVector3d, TInlineAllocator<16>>& Inward) const;
	/** The shader's trace(): the first point of the piece along a ray (block units, the piece's own frame). */
	bool Trace(const FSlicePiece& Piece, const FVector3d& Ro, const FVector3d& Rd, FSliceHit& Out) const;
	/** Points of the piece: those of the coarse grid, or of a fine one where the piece is too small for that. */
	const TArray<FVector3d>& PointsIn(int32 PieceId);
	/** Where a piece sits when the block is opened by Open (0..100, the browser's slider): x -> Rot x + Move.
	 * Without bTurn the pieces slide apart and do not turn. */
	void PieceMotion(const FSlicePiece& Piece, double Open, FSliceRot& OutRot, FVector3d& OutMove, bool bTurn = true) const;
	/** The share of the coarse grid's points inside a piece: about how much of the block it is. */
	/** A piece's share of the stone it started as: the whole block, or the form the block starts as. */
	double ShareOf(const FSlicePiece& Piece) const
	{
		const int32 All = Form.Num() ? FormPoints : GridPoints.Num();
		return All ? (double)Piece.Count / All : 0.0;
	}
	/** The operation that made a piece what it is and which of its parts the piece is, or false for the whole block. */
	bool MadeBy(const FSlicePiece& Piece, int32& OutOp, int32& OutPart) const;
	int32 VoxelIndex(const FVector3d& P) const;

private:
	FSliceBlock Block;
	TSharedPtr<const FSliceToughness, ESPMode::ThreadSafe> Toughness;
	/** Points a fracture network's slab for a face of plane G, from (U0, V0), into the toughness grid, if there is one. */
	void OnGrid(const FSliceSurface& G, int32 U0, int32 V0, FSliceFractureNet::FArgs& A) const;
	FVector3d HalfSize = FVector3d(1, 1, 1);
	double VoxSize = 1.0;
	TArray<FVector3d> GridPoints;
	TArray<FSliceOpRef> Record;
	TBitArray<> Marked;   // the voxels that are part of a scored line
	TArray<int8> Form;    // the form the block starts as, if any
	FIntVector FormDim = FIntVector::ZeroValue, FormAt = FIntVector::ZeroValue;   // its grid, and where that starts in the block's voxels
	double FormUnit = 0.0;
	int32 FormPoints = 0;   // how many of the grid's points are inside the form
	void Unscore(const FSliceOp& Op);
	void Remark();
	FSliceLayout Laid;
	bool bLaidOut = false;

	void Changed() { bLaidOut = false; }
	bool InPieceGeo(const TArray<TPair<int32, int32>>& Sides, const TArray<FSliceSurfaceRef>& Geo, const FVector3d& P) const;
	bool Through(const FVector3d& P, const FVector3d& D, const TArray<TPair<int32, int32>>& Sides, FVector3d& Out) const;
	void Motion(const FSliceOp& Op, int32 O, int32 B, double Open, bool bTurn, FSliceRot& Rot, FVector3d& About, FVector3d& Shift) const;
	void BuildCracks(FSliceOp& Op, const TArray<TArray<FVector2d>>& Paths, const FVector3d& E1, const FVector3d& E2) const;
	FSliceChipShape Bowl(const FVector3d& Into, double Radius, const FVector3d& Lean) const;
	bool LearnedChip(int32 Target, const FVector3d& Point, const FVector3d& Into, const FVector3d& Lean, double Power, double Radius,
		const FSliceCrackNet& Cracks, FSliceChipShape& Out) const;
	FSliceOpRef MakeChip(int32 Target, const FVector3d& Point, const FVector3d& Into, double Power, const FSliceChipShape& Shape,
		const FSliceFractureNet* Net, double PolishSteps, FSliceNetTimes& OutTimes, FString& OutNote) const;
	FSliceOpRef AnyChip(int32 Target, const FVector3d& Point, const FVector3d& Into, double Power, double Radius, const FVector3d& Lean,
		const FSliceCrackNet* Cracks, const FSliceFractureNet* Net, double PolishSteps, FSliceNetTimes& OutTimes, FString& OutNote) const;
	void BreakAlong(const FSliceOp& Op, FSliceSurface& G, const TArray<FVector3d>& Points, int64 Seed, const FSliceFractureNet* Net,
		double PolishSteps, int32 PreviewPixels, FSliceNetTimes& OutTimes, FString& OutNote) const;
};
