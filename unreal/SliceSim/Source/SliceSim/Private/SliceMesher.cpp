#include "SliceMesher.h"
#include "SliceSimCore.h"
#include "Async/ParallelFor.h"
#include "CompGeom/ConvexHull3.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformTime.h"
#include "DynamicMesh/DynamicMeshAttributeSet.h"
#include "DynamicMesh/MeshNormals.h"
#include "MeshSimplification.h"

using namespace UE::Geometry;

static TAutoConsoleVariable<int32> CVarSliceSharpEdges(TEXT("slice.SharpEdges"), 1,
	TEXT("1: a vertex on an edge or corner of a piece is put on it, and the light breaks there. 0: plain surface nets, to compare. For meshes made from then on."));

static TAutoConsoleVariable<int32> CVarSliceCheckMeshes(TEXT("slice.CheckMeshes"), 0,
	TEXT("1: count, for each mesh made, the edges of its surface that an odd number of triangles meet at. A closed surface has none. For tests."));

static TAutoConsoleVariable<float> CVarSliceBluntThin(TEXT("slice.BluntThin"), 1.25f,
	TEXT("Stone thinner than this many mesh cells between two nearly parallel faces is left out, so a feathered rim ends in a clean blunt edge. 0: off. For meshes made from then on."));

namespace
{
	// A vertex on an edge or a corner of the piece: the faces that meet there, by their outward normals (in the
	// block's frame), and whether each is a break (the others are outer faces of the block).
	struct FCrease
	{
		int32 Num = 0;
		FVector3f Out[3] = { FVector3f::ZeroVector, FVector3f::ZeroVector, FVector3f::ZeroVector };
		bool bBreak[3] = { false, false, false };
	};

	// L with M L = D, for a symmetric 3 x 3 M; false when M is close to singular.
	bool Solve3(const double M[3][3], const double D[3], double L[3])
	{
		const double Det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
			+ M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
		if (FMath::Abs(Det) < 1e-4) return false;
		L[0] = (D[0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (D[1] * M[2][2] - M[1][2] * D[2]) + M[0][2] * (D[1] * M[2][1] - M[1][1] * D[2])) / Det;
		L[1] = (M[0][0] * (D[1] * M[2][2] - M[1][2] * D[2]) - D[0] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * D[2] - D[1] * M[2][0])) / Det;
		L[2] = (M[0][0] * (M[1][1] * D[2] - D[1] * M[2][1]) - M[0][1] * (M[1][0] * D[2] - D[1] * M[2][0]) + D[0] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / Det;
		return true;
	}

	// Directions spread evenly over the sphere (a Fibonacci spiral).
	const TArray<FVector3d>& HullDirections()
	{
		static const TArray<FVector3d> Directions = []()
		{
			TArray<FVector3d> D;
			const int32 N = 40;
			const double Turn = PI * (3.0 - FMath::Sqrt(5.0));
			for (int32 I = 0; I < N; ++I)
			{
				const double Z = 1.0 - (I + 0.5) * 2.0 / N, R = FMath::Sqrt(FMath::Max(0.0, 1.0 - Z * Z));
				D.Add(FVector3d(R * FMath::Cos(Turn * I), R * FMath::Sin(Turn * I), Z));
			}
			return D;
		}();
		return Directions;
	}

	// The points of a convex part around these points, or none when they are flat.  A hull around thousands of
	// surface points keeps hundreds of them, which are slow to make into a body on the game thread and slow in
	// every contact; so it keeps only the farthest point along each of 40 directions (at most 40 points, a
	// little inside the full hull).  Each point then moves Inset towards the middle of the part, so the parts of
	// pieces that fit together, across a rough crack, overlap less and do not push each other about.
	TArray<FVector> HullOf(TArrayView<const FVector3d> Points, double Inset)
	{
		TArray<FVector> Out;
		FConvexHull3d Hull;
		if (Points.Num() < 4 || !Hull.Solve(Points)) return Out;
		TSet<int32> Used;
		Hull.GetTriangles([&Used](FIndex3i T) { Used.Add(T.A); Used.Add(T.B); Used.Add(T.C); });
		TSet<int32> Keep;
		if (Used.Num() <= HullDirections().Num()) Keep = Used;
		else
		{
			for (const FVector3d& D : HullDirections())
			{
				int32 Best = INDEX_NONE;
				double Far = -TNumericLimits<double>::Max();
				for (const int32 I : Used)
				{
					const double T = Points[I].Dot(D);
					if (T > Far) { Far = T; Best = I; }
				}
				Keep.Add(Best);
			}
		}
		if (Keep.Num() < 4) return Out;
		FVector3d Mid(0.0);
		for (const int32 I : Keep) Mid += Points[I];
		Mid /= Keep.Num();
		for (const int32 I : Keep)
		{
			const FVector3d To = Mid - Points[I];
			const double Length = To.Length();
			Out.Add(FVector(Points[I] + (Length > 2.0 * Inset ? To * (Inset / Length) : To * 0.5)));
		}
		return Out;
	}
}

void SliceMesher::BuildPiece(const FSliceSim& Sim, const FSlicePiece& Piece, double Scale, double CellVoxels,
	int32 MaxTriangles, int32 CollisionParts, FSlicePieceMesh& Out)
{
	const double Start = FPlatformTime::Seconds();
	Out.PieceId = Piece.Id;
	Out.Mesh.Clear();
	Out.Hulls.Reset();
	const FVector3d Half = Sim.Half();
	const double Cell = FMath::Max(0.5, CellVoxels) * Sim.Vox();

	// Where the piece can be: around its points, by one spacing of the grid they came from.
	FVector3d Lo = -Half, Hi = Half;
	if (Piece.bHasPoints && Piece.Points.Num())
	{
		const FVector3d Spacing = Half * (2.0 / (Piece.bFine ? FSliceSim::FineGrid : FSliceSim::Grid));
		Lo = FVector3d(1e9);
		Hi = FVector3d(-1e9);
		for (const FVector3d& P : Piece.Points)
		{
			Lo = FVector3d(FMath::Min(Lo.X, P.X), FMath::Min(Lo.Y, P.Y), FMath::Min(Lo.Z, P.Z));
			Hi = FVector3d(FMath::Max(Hi.X, P.X), FMath::Max(Hi.Y, P.Y), FMath::Max(Hi.Z, P.Z));
		}
		Lo -= Spacing;
		Hi += Spacing;
	}
	for (int32 A = 0; A < 3; ++A)   // past the outer faces by a cell or two, so the surface closes there
	{
		Lo[A] = FMath::Max(Lo[A], -Half[A] - 1.5 * Cell);
		Hi[A] = FMath::Min(Hi[A], Half[A] + 1.5 * Cell);
	}

	// The inside test once at every node of a grid of cells of Cell, in parallel; negative inside.  The grid
	// reaches past the piece, so its outer nodes are all outside.
	const auto Field = [&Sim, &Piece, Half](const FVector3d& B) -> float
	{
		const double Box = FMath::Min3(Half.X - FMath::Abs(B.X), Half.Y - FMath::Abs(B.Y), Half.Z - FMath::Abs(B.Z));
		return (float)-FMath::Min(Sim.Within(Piece, B), Box);
	};
	// The points the box came from are far apart, a twelfth of the block for a big piece, so a thin part of the
	// piece can reach well past them.  Where a node on a side of the grid is inside, the piece goes on beyond that
	// side: the box grows that way and the test is made again, until the outer nodes are all outside or the block
	// ends.  Without this the mesh ended at the box in a straight edge, and one saw through the hole.
	int32 Nx = 0, Ny = 0, Nz = 0, Mx = 0, My = 0, Mz = 0;
	TArray<float> Value;
	for (int32 Pass = 0; ; ++Pass)
	{
		Nx = FMath::Max(2, (int32)FMath::CeilToDouble((Hi.X - Lo.X) / Cell));
		Ny = FMath::Max(2, (int32)FMath::CeilToDouble((Hi.Y - Lo.Y) / Cell));
		Nz = FMath::Max(2, (int32)FMath::CeilToDouble((Hi.Z - Lo.Z) / Cell));   // cells; nodes are one more each way
		Mx = Nx + 1;
		My = Ny + 1;
		Mz = Nz + 1;
		Value.SetNumUninitialized((int64)Mx * My * Mz);
		ParallelFor(Mz, [&](int32 K)
		{
			for (int32 J = 0; J < My; ++J)
				for (int32 I = 0; I < Mx; ++I) Value[((int64)K * My + J) * Mx + I] = Field(Lo + FVector3d(I, J, K) * Cell);
		});
		bool bLow[3] = { false, false, false }, bHigh[3] = { false, false, false };
		for (int32 K = 0; K < Mz; ++K)
			for (int32 J = 0; J < My; ++J)
			{
				const float* Row = &Value[((int64)K * My + J) * Mx];
				const bool bSide = K == 0 || K == Mz - 1 || J == 0 || J == My - 1;
				for (int32 I = 0; I < Mx; I += (bSide ? 1 : Mx - 1))
				{
					if (Row[I] >= 0.0f) continue;
					bLow[0] |= I == 0;
					bHigh[0] |= I == Mx - 1;
					bLow[1] |= J == 0;
					bHigh[1] |= J == My - 1;
					bLow[2] |= K == 0;
					bHigh[2] |= K == Mz - 1;
				}
			}
		bool bGrow = false;
		for (int32 A = 0; A < 3; ++A)
		{
			const double More = FMath::Max(8.0 * Cell, 0.5 * (Hi[A] - Lo[A])), Ends = Half[A] + 1.5 * Cell;
			if (bLow[A] && Lo[A] > -Ends + 1e-9) { Lo[A] = FMath::Max(Lo[A] - More, -Ends); bGrow = true; }
			if (bHigh[A] && Hi[A] < Ends - 1e-9) { Hi[A] = FMath::Min(Hi[A] + More, Ends); bGrow = true; }
		}
		if (!bGrow || Pass >= 8) break;
		++Out.Grown;
	}
	auto NodeAt = [&](int32 I, int32 J, int32 K) { return Lo + FVector3d(I, J, K) * Cell; };
	auto NodeIndex = [Mx, My](int32 I, int32 J, int32 K) { return ((int64)K * My + J) * Mx + I; };

	// The feathered rim of a shard.  Where two faces of the piece run nearly parallel and close in on each other,
	// the stone between them gets thinner than a cell, and the grid shows it only where a node happens to fall
	// inside: the rim came out in teeth and diamonds, the grid's own pattern.  So stone thinner than Blunt between
	// two such faces counts as outside.  How thick the stone is does not depend on the grid, so the rim is now a
	// clean line, blunt, a cell and a quarter high.  Faces at a wider angle are not touched: their edge is made
	// sharp further down.  A piece that would lose all of its stone this way, a thin chip, keeps it.
	const double Blunt = FMath::Max(0.0, (double)CVarSliceBluntThin.GetValueOnAnyThread()) * Cell;
	if (Blunt > 0.0)
	{
		TArray<TArray<TPair<int64, float>>> Was;
		Was.SetNum(Mz);
		int32 InsideBefore = 0;
		for (const float V : Value) InsideBefore += V < 0.0f;
		ParallelFor(Mz, [&](int32 K)
		{
			TArray<double, TInlineAllocator<16>> Depth;
			TArray<FVector3d, TInlineAllocator<16>> Inward;
			for (int32 J = 0; J < My; ++J)
				for (int32 I = 0; I < Mx; ++I)
				{
					const int64 At = NodeIndex(I, J, K);
					if (Value[At] >= 0.0f || Value[At] < -Blunt) continue;   // only stone this near a face can be this thin
					const FVector3d B = NodeAt(I, J, K);
					Sim.SideDepths(Piece, B, Depth, Inward);
					for (int32 A = 0; A < 3; ++A)   // and the nearer outer face of the block each way
					{
						FVector3d N = FVector3d::ZeroVector;
						N[A] = B[A] >= 0.0 ? -1.0 : 1.0;
						Depth.Add(Half[A] - FMath::Abs(B[A]));
						Inward.Add(N);
					}
					double Least = -Value[At];
					for (int32 P = 0; P < Depth.Num(); ++P)
						for (int32 Q = P + 1; Q < Depth.Num(); ++Q)
						{
							// Faces that look at each other: fully at 18 degrees between them and under, not at all from 32.
							const double Facing = FMath::Clamp((-Inward[P].Dot(Inward[Q]) - 0.85) / 0.1, 0.0, 1.0);
							if (Facing > 0.0) Least = FMath::Min(Least, 0.5 * (Depth[P] + Depth[Q] - Facing * Blunt));
						}
					if (Least < -Value[At]) { Was[K].Add(TPair<int64, float>(At, Value[At])); Value[At] = (float)-Least; }
				}
		});
		int32 InsideAfter = 0;
		for (const float V : Value) InsideAfter += V < 0.0f;
		if (InsideAfter == 0 && InsideBefore > 0)
		{
			for (const TArray<TPair<int64, float>>& Slab : Was)
				for (const TPair<int64, float>& Node : Slab) Value[Node.Key] = Node.Value;
		}
		else Out.Blunted = InsideBefore - InsideAfter;
	}

	// Stone too thin for the grid to show.  Where a piece thins out to less than a cell, at the feathered rim of
	// a shard, single nodes fall inside it here and there, and each made a little diamond of its own or a tooth on
	// the rim.  A node inside with at most one of its six neighbours inside is such a one and counts as outside
	// (three rounds, so a row of them goes), and so does a clump of fewer than 12 nodes apart from the rest.
	// A piece of only a few nodes, a chip, is left as it is: it could go altogether.
	const float Gone = (float)(0.1 * Cell);
	int32 NodesInside = 0;
	for (const float V : Value) NodesInside += V < 0.0f;
	const bool bTrim = NodesInside >= 60;
	for (int32 Round = 0; bTrim && Round < 3; ++Round)
	{
		TArray<TArray<int64>> Thin;
		Thin.SetNum(Mz);
		ParallelFor(Mz, [&](int32 K)
		{
			for (int32 J = 0; J < My; ++J)
				for (int32 I = 0; I < Mx; ++I)
				{
					const int64 At = NodeIndex(I, J, K);
					if (Value[At] >= 0.0f) continue;
					const int32 Beside = (I > 0 && Value[At - 1] < 0.0f) + (I + 1 < Mx && Value[At + 1] < 0.0f)
						+ (J > 0 && Value[At - Mx] < 0.0f) + (J + 1 < My && Value[At + Mx] < 0.0f)
						+ (K > 0 && Value[At - (int64)Mx * My] < 0.0f) + (K + 1 < Mz && Value[At + (int64)Mx * My] < 0.0f);
					if (Beside <= 1) Thin[K].Add(At);
				}
		});
		int32 Dropped = 0;
		for (const TArray<int64>& Slab : Thin)
		{
			for (const int64 At : Slab) Value[At] = Gone;
			Dropped += Slab.Num();
		}
		Out.Trimmed += Dropped;
		if (!Dropped) break;
	}
	if (bTrim)
	{
		TArray<int32> Clump;   // which clump of inside nodes a node belongs to, 0 for none yet
		Clump.SetNumZeroed((int64)Mx * My * Mz);
		TArray<TArray<int64>> Clumps;
		TArray<int64> Open;
		int32 Largest = 0;
		for (int64 Seed = 0; Seed < Clump.Num(); ++Seed)
		{
			if (Value[Seed] >= 0.0f || Clump[Seed]) continue;
			TArray<int64>& Nodes = Clumps.AddDefaulted_GetRef();
			const int32 Name = Clumps.Num();
			Open.Reset();
			Open.Add(Seed);
			Clump[Seed] = Name;
			while (Open.Num())
			{
				const int64 At = Open.Pop(EAllowShrinking::No);
				Nodes.Add(At);
				const int32 I = (int32)(At % Mx), J = (int32)((At / Mx) % My), K = (int32)(At / ((int64)Mx * My));
				const int64 Next[6] = { I > 0 ? At - 1 : -1, I + 1 < Mx ? At + 1 : -1, J > 0 ? At - Mx : -1, J + 1 < My ? At + Mx : -1,
					K > 0 ? At - (int64)Mx * My : -1, K + 1 < Mz ? At + (int64)Mx * My : -1 };
				for (const int64 To : Next)
					if (To >= 0 && Value[To] < 0.0f && !Clump[To]) { Clump[To] = Name; Open.Add(To); }
			}
			Largest = FMath::Max(Largest, Nodes.Num());
		}
		for (const TArray<int64>& Nodes : Clumps)
		{
			if (Nodes.Num() >= 12 || Nodes.Num() == Largest) continue;   // the piece itself stays, however small
			for (const int64 At : Nodes) Value[At] = Gone;
			Out.Trimmed += Nodes.Num();
		}
	}

	// Surface nets (below) put a cell's vertex at the mean of where the surface crosses the cell's edges.  In a
	// cell that holds an edge or a corner of the piece that mean lies inside the corner, so every edge came out
	// cut off by up to a cell, and looked rounded.  The piece is what lies inside all of its surfaces, its breaks
	// and the block's faces, so an edge is where two of them are met at once and a corner where three are.  A
	// vertex with two or three surfaces within three quarters of a cell is moved to where they meet (Newton
	// steps, each surface's own normal for its slope), if that is in the vertex's own cell and on the piece, and
	// the surfaces are not nearly parallel there: the feathered rim of a thin shard is left as it is.
	const bool bSharp = CVarSliceSharpEdges.GetValueOnAnyThread() != 0;
	const double CreaseReach = 0.75 * Cell;
	const auto DepthsAt = [&Sim, &Piece, Half](const FVector3d& X, const int32 Face[3], TArray<double, TInlineAllocator<16>>& Depth, TArray<FVector3d, TInlineAllocator<16>>& Inward)
	{
		Sim.SideDepths(Piece, X, Depth, Inward);
		for (int32 A = 0; A < 3; ++A)   // then the nearer outer face of the block each way
		{
			FVector3d N = FVector3d::ZeroVector;
			N[A] = -Face[A];
			Depth.Add(Half[A] - Face[A] * X[A]);
			Inward.Add(N);
		}
	};
	const auto Sharpen = [&DepthsAt, Cell, CreaseReach](FVector3d& P, const FVector3d& CellLo, FCrease& Crease)
	{
		const int32 Face[3] = { P.X >= 0.0 ? 1 : -1, P.Y >= 0.0 ? 1 : -1, P.Z >= 0.0 ? 1 : -1 };
		TArray<double, TInlineAllocator<16>> Depth;
		TArray<FVector3d, TInlineAllocator<16>> Inward;
		DepthsAt(P, Face, Depth, Inward);
		const int32 Breaks = Depth.Num() - 3;
		int32 Pick[3] = { -1, -1, -1 }, Num = 0;
		while (Num < 3)   // the nearest surfaces first
		{
			int32 Best = -1;
			for (int32 S = 0; S < Depth.Num(); ++S)
			{
				if (FMath::Abs(Depth[S]) > CreaseReach || (Best >= 0 && FMath::Abs(Depth[S]) >= FMath::Abs(Depth[Best]))) continue;
				bool bFree = true;
				for (int32 Q = 0; Q < Num; ++Q) bFree = bFree && Pick[Q] != S && FMath::Abs(Inward[S].Dot(Inward[Pick[Q]])) < 0.9;
				if (bFree) Best = S;
			}
			if (Best < 0) break;
			Pick[Num++] = Best;
		}
		for (; Num >= 2; --Num)   // the corner of all three, or else the edge of the nearest two
		{
			FVector3d X = P;
			bool bOk = true;
			for (int32 Round = 0; Round < 4 && bOk; ++Round)
			{
				DepthsAt(X, Face, Depth, Inward);
				// The least move that puts X on all of them: minus G^T (G G^T)^-1 d, G the normals and d the depths.
				double M[3][3] = { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } }, D[3] = { 0.0, 0.0, 0.0 }, L[3] = { 0.0, 0.0, 0.0 };
				for (int32 A = 0; A < Num; ++A)
				{
					D[A] = Depth[Pick[A]];
					for (int32 B = 0; B < Num; ++B) M[A][B] = Inward[Pick[A]].Dot(Inward[Pick[B]]);
				}
				bOk = Solve3(M, D, L);
				for (int32 A = 0; bOk && A < Num; ++A) X -= Inward[Pick[A]] * L[A];
			}
			if (bOk)
			{
				DepthsAt(X, Face, Depth, Inward);
				for (int32 A = 0; A < Num; ++A) bOk = bOk && FMath::Abs(Depth[Pick[A]]) < 0.2 * Cell;
				for (const double Other : Depth) bOk = bOk && Other > -0.3 * Cell;
				for (int32 A = 0; A < 3; ++A) bOk = bOk && X[A] > CellLo[A] - 0.25 * Cell && X[A] < CellLo[A] + 1.25 * Cell;
			}
			if (!bOk) continue;
			P = X;
			Crease.Num = Num;
			for (int32 A = 0; A < Num; ++A)
			{
				Crease.Out[A] = FVector3f(-Inward[Pick[A]]);
				Crease.bBreak[A] = Pick[A] < Breaks;
			}
			return;
		}
	};

	// The creases inside a break, where two of its flat facets meet.  Each place where the surface crosses an edge of
	// the cell lies on some facet, and the facet's plane there is known.  The vertex goes where it is nearest to
	// all of those planes (dual contouring): on a flat part that is anywhere on it, so a weak pull to the mean
	// keeps it in the middle; on a crease it is a point of the crease.  Kept inside its cell.
	const auto OnCrease = [&Sim, &Piece, Lo, Cell](FVector3d& P, const FVector3d& At, const FVector3d* Crossings, int32 Count, const FVector3d& Mean)
	{
		constexpr double Pull = 0.015;
		double M[3][3] = { { Pull * Count, 0.0, 0.0 }, { 0.0, Pull * Count, 0.0 }, { 0.0, 0.0, Pull * Count } }, D[3] = { 0.0, 0.0, 0.0 }, L[3];
		for (int32 C = 0; C < Count; ++C)
		{
			FVector3d N;
			if (!Sim.BreakSlope(Piece, Lo + (At + Crossings[C]) * Cell, N)) return;
			const double Off = N.Dot(Crossings[C] - Mean);
			for (int32 A = 0; A < 3; ++A)
			{
				D[A] += N[A] * Off;
				for (int32 B = 0; B < 3; ++B) M[A][B] += N[A] * N[B];
			}
		}
		if (!Solve3(M, D, L)) return;
		FVector3d To = Mean + FVector3d(L[0], L[1], L[2]);
		for (int32 A = 0; A < 3; ++A) To[A] = FMath::Clamp(To[A], 0.02, 0.98);
		P = Lo + (At + To) * Cell;
	};

	// Surface nets: a vertex in every cell the surface passes through, at the mean of the points where the
	// surface crosses the cell's edges (the test is close to a distance, so linear in between); its normal is
	// the gradient of the test across the cell.  Each grid edge the surface crosses then joins the vertices
	// of the four cells around it into a quad.
	static const int32 EdgeEnds[12][2] = { {0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7} };
	TArray<int32> VertexOf;
	VertexOf.Init(-1, Nx * Ny * Nz);
	TArray<TArray<FVector3d>> SlabPoints, SlabNormals;
	TArray<TArray<FCrease>> SlabCreases;
	SlabPoints.SetNum(Nz);
	SlabNormals.SetNum(Nz);
	SlabCreases.SetNum(Nz);
	ParallelFor(Nz, [&](int32 K)
	{
		for (int32 J = 0; J < Ny; ++J)
			for (int32 I = 0; I < Nx; ++I)
			{
				float V[8];
				int32 Mask = 0;
				for (int32 C = 0; C < 8; ++C)
				{
					V[C] = Value[NodeIndex(I + (C & 1), J + ((C >> 1) & 1), K + ((C >> 2) & 1))];
					Mask |= (V[C] < 0.0f) << C;
				}
				if (Mask == 0 || Mask == 255) continue;
				FVector3d Sum(0.0), Crossings[12];
				int32 Count = 0;
				for (const int32* E : EdgeEnds)
				{
					const float A = V[E[0]], B = V[E[1]];
					if ((A < 0.0f) == (B < 0.0f)) continue;
					const double T = A / (A - B);
					const FVector3d Pa((E[0] & 1), (E[0] >> 1) & 1, (E[0] >> 2) & 1), Pb((E[1] & 1), (E[1] >> 1) & 1, (E[1] >> 2) & 1);
					Crossings[Count] = Pa + (Pb - Pa) * T;
					Sum += Crossings[Count];
					++Count;
				}
				const FVector3d Gradient(
					(V[1] + V[3] + V[5] + V[7]) - (V[0] + V[2] + V[4] + V[6]),
					(V[2] + V[3] + V[6] + V[7]) - (V[0] + V[1] + V[4] + V[5]),
					(V[4] + V[5] + V[6] + V[7]) - (V[0] + V[1] + V[2] + V[3]));
				VertexOf[((int64)K * Ny + J) * Nx + I] = SlabPoints[K].Num();
				FVector3d Point = Lo + (FVector3d(I, J, K) + Sum / Count) * Cell;
				FCrease Crease;
				if (bSharp) Sharpen(Point, Lo + FVector3d(I, J, K) * Cell, Crease);
				if (bSharp && Crease.Num < 2) OnCrease(Point, FVector3d(I, J, K), Crossings, Count, Sum / Count);
				SlabPoints[K].Add(Point);
				SlabNormals[K].Add(Gradient.GetSafeNormal());
				SlabCreases[K].Add(Crease);
			}
	});
	TArray<int32> First;
	First.SetNumZeroed(Nz + 1);
	for (int32 K = 0; K < Nz; ++K) First[K + 1] = First[K] + SlabPoints[K].Num();
	TArray<FCrease> Creases;
	TArray<FVector3f> Slopes;   // each vertex's normal, for the choice of a quad's diagonal
	Creases.SetNum(First[Nz]);
	Slopes.SetNumUninitialized(First[Nz]);
	ParallelFor(Nz, [&](int32 K)
	{
		for (int32 C = K * Nx * Ny; C < (K + 1) * Nx * Ny; ++C) if (VertexOf[C] >= 0) VertexOf[C] += First[K];
		for (int32 V = 0; V < SlabCreases[K].Num(); ++V)
		{
			Creases[First[K] + V] = SlabCreases[K][V];
			Slopes[First[K] + V] = FVector3f(SlabNormals[K][V]);
		}
	});
	auto CellVertex = [&](int32 I, int32 J, int32 K) { return VertexOf[((int64)K * Ny + J) * Nx + I]; };
	TArray<TArray<FIndex3i>> SlabTriangles;
	SlabTriangles.SetNum(Mz);
	ParallelFor(Mz, [&](int32 K)
	{
		TArray<FIndex3i>& Tris = SlabTriangles[K];
		auto Quad = [&](int32 A, int32 B, int32 C, int32 D, bool bFlip)   // A B C D round the edge
		{
			if (A < 0 || B < 0 || C < 0 || D < 0) return;
			if (bFlip) Swap(B, D);
			// A quad folded over an edge of the piece is cut along the edge, not across it.  So is one over a
			// crease in a break, between two of its facets: the two vertices on the crease have much the same
			// normal, the two beside it do not, and a cut across the crease would bevel it.
			const bool bEdgeBD = Creases[B].Num >= 2 && Creases[D].Num >= 2, bEdgeAC = Creases[A].Num >= 2 && Creases[C].Num >= 2;
			if (bEdgeBD != bEdgeAC ? bEdgeBD : Slopes[B].Dot(Slopes[D]) > Slopes[A].Dot(Slopes[C]) + 1e-4f)
			{
				Tris.Add(FIndex3i(A, B, D));
				Tris.Add(FIndex3i(B, C, D));
				return;
			}
			Tris.Add(FIndex3i(A, B, C));
			Tris.Add(FIndex3i(A, C, D));
		};
		for (int32 J = 0; J < My; ++J)
			for (int32 I = 0; I < Mx; ++I)
			{
				const bool bIn = Value[NodeIndex(I, J, K)] < 0.0f;
				// Along x: the cells round the edge in y and z, counter-clockwise seen from +x.
				if (I + 1 < Mx && J > 0 && K > 0 && J < Ny && K < Nz && (Value[NodeIndex(I + 1, J, K)] < 0.0f) != bIn)
					Quad(CellVertex(I, J - 1, K - 1), CellVertex(I, J, K - 1), CellVertex(I, J, K), CellVertex(I, J - 1, K), !bIn);
				if (J + 1 < My && I > 0 && K > 0 && I < Nx && K < Nz && (Value[NodeIndex(I, J + 1, K)] < 0.0f) != bIn)
					Quad(CellVertex(I - 1, J, K - 1), CellVertex(I - 1, J, K), CellVertex(I, J, K), CellVertex(I, J, K - 1), !bIn);
				if (K + 1 < Mz && I > 0 && J > 0 && I < Nx && J < Ny && (Value[NodeIndex(I, J, K + 1)] < 0.0f) != bIn)
					Quad(CellVertex(I - 1, J - 1, K), CellVertex(I, J - 1, K), CellVertex(I, J, K), CellVertex(I - 1, J, K), !bIn);
			}
	});

	// Into a mesh, in Unreal's frame.  The frame swaps two axes, which turns the winding round; the signed
	// volume decides, so the triangles face out whatever the tables above did.
	FDynamicMesh3 Mesh;
	TArray<FVector3f> Normals;
	Normals.Reserve(First[Nz]);
	for (int32 K = 0; K < Nz; ++K)
		for (int32 V = 0; V < SlabPoints[K].Num(); ++V)
		{
			Mesh.AppendVertex(ToUnreal(SlabPoints[K][V], Scale));
			Normals.Add(FVector3f(ToUnreal(SlabNormals[K][V], 1.0)));
		}
	double Volume = 0.0;
	for (const TArray<FIndex3i>& Tris : SlabTriangles)
		for (const FIndex3i& T : Tris)
		{
			if (T.A == T.B || T.B == T.C || T.A == T.C) continue;
			if (Mesh.AppendTriangle(T) < 0)
			{
				// The mesh takes no third triangle on an edge.  Where stone is about a cell thick the two sheets of
				// its surface share the cell's vertex, and that asks for one: left out, it was a hole in the piece.
				// It goes in on vertices of its own, at the same places.
				const FIndex3i Own(Mesh.AppendVertex(Mesh.GetVertex(T.A)), Mesh.AppendVertex(Mesh.GetVertex(T.B)), Mesh.AppendVertex(Mesh.GetVertex(T.C)));
				for (const int32 V : { T.A, T.B, T.C }) { Normals.Add(FVector3f(Normals[V])); Creases.Add(FCrease(Creases[V])); }
				if (Mesh.AppendTriangle(Own) < 0) continue;
				++Out.Patched;
			}
			Volume += Mesh.GetVertex(T.A).Dot(Mesh.GetVertex(T.B).Cross(Mesh.GetVertex(T.C)));
		}
	if (CVarSliceCheckMeshes.GetValueOnAnyThread() != 0)
	{
		// Counted on the mesh itself, after every triangle went in or was refused.  A vertex made for a refused
		// triangle lies exactly where the one it stands for does, so vertices are told apart by their places.  A
		// surface is closed when every edge has an even number of triangles: two, or four where two sheets touch.
		TMap<FVector3d, int32> Places;
		TMap<uint64, int32> Uses;
		for (const int32 T : Mesh.TriangleIndicesItr())
		{
			const FIndex3i Tri = Mesh.GetTriangle(T);
			int32 At[3];
			for (int32 C = 0; C < 3; ++C) At[C] = Places.FindOrAdd(Mesh.GetVertex(Tri[C]), Places.Num());
			for (int32 C = 0; C < 3; ++C)
			{
				const uint32 A = (uint32)FMath::Min(At[C], At[(C + 1) % 3]), B = (uint32)FMath::Max(At[C], At[(C + 1) % 3]);
				if (A != B) ++Uses.FindOrAdd(((uint64)A << 32) | B);
			}
		}
		Out.Open = 0;
		for (const TPair<uint64, int32>& Use : Uses) Out.Open += Use.Value & 1;
	}
	if (Mesh.TriangleCount() == 0) return;
	// Unreal draws the side a triangle winds clockwise to (left-handed): with Cross(B - A, C - A) pointing out the
	// signed volume is positive, and that is the inside.
	if (Volume > 0.0) Mesh.ReverseOrientation();
	const double Marched = FPlatformTime::Seconds();
	Out.MarchMs = (Marched - Start) * 1000.0;

	bool bSimplified = false;
	if (MaxTriangles > 0 && Mesh.TriangleCount() > MaxTriangles)
	{
		FQEMSimplification Simplifier(&Mesh);
		Simplifier.SimplifyToTriangleCount(MaxTriangles);
		bSimplified = true;
	}
	if (bSimplified) Mesh.CompactInPlace();

	// The place of every vertex in the block's volume texture, as the browser's tc(p).
	Mesh.EnableAttributes();
	FDynamicMeshAttributeSet* Attributes = Mesh.Attributes();
	Attributes->SetNumUVLayers(2);
	FDynamicMeshUVOverlay* UV0 = Attributes->GetUVLayer(0);
	FDynamicMeshUVOverlay* UV1 = Attributes->GetUVLayer(1);
	FDynamicMeshNormalOverlay* NormalLayer = Attributes->PrimaryNormals();
	UV0->ClearElements();
	UV1->ClearElements();
	NormalLayer->ClearElements();
	// The normals.  On an outer face and on the skin of a form a vertex has one, the slope of the test there.  On an
	// edge of the piece each face that meets there gets its own.  And on a break the triangles round a vertex are
	// sorted into groups that face much the same way (within 20 degrees), each group with the mean of its own: a
	// flat or gently curved part is lit smoothly, and at a crease between two facets the light breaks.  With one
	// normal a vertex, every crease of a break looked rounded.  The texture coordinates go by the same elements,
	// since a break and an outer face that meet at a vertex read the volume at different places (below).
	struct FElement { int32 Vertex; int32 Slot; };   // Slot: which face of an edge vertex, or -1
	TArray<FElement> Elements;
	const auto InBox = [Half](const FVector3d& B) { return FMath::Min3(Half.X - FMath::Abs(B.X), Half.Y - FMath::Abs(B.Y), Half.Z - FMath::Abs(B.Z)); };
	const int32 NumV = Mesh.MaxVertexID(), NumT = Mesh.MaxTriangleID();
	if (!bSharp || bSimplified || Creases.Num() < NumV)   // simplifying renumbers the vertices
	{
		TArray<int32> En;
		En.Init(-1, NumV);
		for (const int32 V : Mesh.VertexIndicesItr())
		{
			En[V] = NormalLayer->AppendElement(bSimplified ? FVector3f::UpVector : Normals[V]);
			Elements.Add(FElement{ V, -1 });
		}
		for (const int32 T : Mesh.TriangleIndicesItr())
		{
			const FIndex3i Tri = Mesh.GetTriangle(T);
			NormalLayer->SetTriangle(T, FIndex3i(En[Tri.A], En[Tri.B], En[Tri.C]));
		}
	}
	else
	{
		// The way each triangle faces, out of the piece, as long as its area, and the corners at each vertex.
		TArray<FVector3d> Facing;
		TArray<int32> CornerFrom, Corner, GroupOf, Groups, SlotOf;
		TArray<FVector3f> GroupNormal;
		Facing.SetNumUninitialized(NumT);
		ParallelFor(NumT, [&](int32 T)
		{
			const FIndex3i Tri = Mesh.GetTriangle(T);
			FVector3d Face = (Mesh.GetVertex(Tri.B) - Mesh.GetVertex(Tri.A)).Cross(Mesh.GetVertex(Tri.C) - Mesh.GetVertex(Tri.A));
			if (Face.Dot(FVector3d(Normals[Tri.A] + Normals[Tri.B] + Normals[Tri.C])) < 0.0) Face = -Face;
			Facing[T] = Face;
		}, NumT < 4096);
		CornerFrom.SetNumZeroed(NumV + 1);
		for (int32 T = 0; T < NumT; ++T) { const FIndex3i Tri = Mesh.GetTriangle(T); for (int32 C = 0; C < 3; ++C) ++CornerFrom[Tri[C] + 1]; }
		for (int32 V = 0; V < NumV; ++V) CornerFrom[V + 1] += CornerFrom[V];
		Corner.SetNumUninitialized(3 * NumT);
		{
			TArray<int32> Next = CornerFrom;
			for (int32 T = 0; T < NumT; ++T) { const FIndex3i Tri = Mesh.GetTriangle(T); for (int32 C = 0; C < 3; ++C) Corner[Next[Tri[C]]++] = 3 * T + C; }
		}
		GroupOf.SetNumZeroed(3 * NumT);        // by corner: its group among the vertex's
		SlotOf.SetNumUninitialized(3 * NumT);  // by place in Corner: the slot and the normal of the vertex's groups
		GroupNormal.SetNumUninitialized(3 * NumT);
		Groups.SetNumZeroed(NumV);
		constexpr double Alike = 0.985;   // cos 10 degrees: neighbouring facets of a break often differ by no more than 15
		ParallelFor(NumV, [&](int32 V)
		{
			const int32 From = CornerFrom[V], Num = CornerFrom[V + 1] - From;
			if (!Num) return;
			const FCrease& Crease = Creases[V];
			const FVector3d B = ToBlock(Mesh.GetVertex(V), Scale);
			bool bSort = false;   // a break in the middle, away from the edges of the piece
			if (Crease.Num < 2)
			{
				const double Inside = Sim.Within(Piece, B);
				bSort = Inside < InBox(B) && (!Sim.HasForm() || Sim.FormDepth(B) > Inside + 1e-9);
			}
			TArray<int32, TInlineAllocator<16>> Order;
			for (int32 C = 0; C < Num; ++C) Order.Add(Corner[From + C]);
			Order.Sort([&Facing](int32 L, int32 R) { return Facing[L / 3].SquaredLength() > Facing[R / 3].SquaredLength(); });
			const double Largest = Facing[Order[0] / 3].Length();
			TArray<FVector3d, TInlineAllocator<8>> Seed, Sum;   // each group's largest triangle's direction, and all of them
			int32& Count = Groups[V];
			for (const int32 At : Order)
			{
				const FVector3d& Face = Facing[At / 3];
				const double Area = Face.Length();
				int32 Slot = -1;
				bool bGrouped = bSort;
				if (Crease.Num >= 2)
				{
					double Best = -1e18;
					for (int32 S = 0; S < Crease.Num; ++S)
					{
						const double Along = Face.Dot(ToUnreal(FVector3d(Crease.Out[S]), 1.0));
						if (Along > Best) { Best = Along; Slot = S; }
					}
					bGrouped = Crease.bBreak[Slot];
				}
				int32 Into = -1;
				double Close = Area < 0.08 * Largest ? -2.0 : Alike;   // a sliver's direction means little: it joins the nearest
				for (int32 Q = 0; Q < Count; ++Q)
				{
					if (SlotOf[From + Q] != Slot) continue;
					if (!bGrouped) { Into = Q; break; }
					const double Like = Area > 0.0 ? Seed[Q].Dot(Face) / Area : 1.0;
					if (Like > Close) { Close = Like; Into = Q; }
				}
				if (Into < 0)
				{
					Into = Count++;
					SlotOf[From + Into] = Slot;
					Seed.Add(Area > 0.0 ? Face / Area : FVector3d(Normals[V]));
					Sum.Add(FVector3d::ZeroVector);
					// An outer face of the block has its own normal, and a vertex that is not on a break the slope there.
					GroupNormal[From + Into] = bGrouped ? FVector3f::ZeroVector : Slot >= 0 ? FVector3f(ToUnreal(FVector3d(Crease.Out[Slot]), 1.0)) : Normals[V];
				}
				Sum[Into] += Face;
				GroupOf[At] = Into;
			}
			for (int32 Q = 0; Q < Count; ++Q)
				if (GroupNormal[From + Q].IsZero()) GroupNormal[From + Q] = Sum[Q].SquaredLength() > 0.0 ? FVector3f(Sum[Q].GetSafeNormal()) : Normals[V];
		}, NumV < 2048);
		TArray<int32> FirstOf;
		FirstOf.SetNumUninitialized(NumV);
		for (int32 V = 0; V < NumV; ++V)
		{
			FirstOf[V] = Elements.Num();
			for (int32 Q = 0; Q < Groups[V]; ++Q)
			{
				NormalLayer->AppendElement(GroupNormal[CornerFrom[V] + Q]);
				Elements.Add(FElement{ V, SlotOf[CornerFrom[V] + Q] });
			}
		}
		for (int32 T = 0; T < NumT; ++T)
		{
			const FIndex3i Tri = Mesh.GetTriangle(T);
			NormalLayer->SetTriangle(T, FIndex3i(FirstOf[Tri.A] + GroupOf[3 * T], FirstOf[Tri.B] + GroupOf[3 * T + 1], FirstOf[Tri.C] + GroupOf[3 * T + 2]));
		}
	}
	for (int32 E = 0; E < Elements.Num(); ++E)
	{
		UV0->AppendElement(FVector2f::ZeroVector);
		UV1->AppendElement(FVector2f::ZeroVector);
	}
	for (const int32 T : Mesh.TriangleIndicesItr())
	{
		const FIndex3i El = NormalLayer->GetTriangle(T);
		UV0->SetTriangle(T, El);
		UV1->SetTriangle(T, El);
	}
	if (bSimplified) FMeshNormals::QuickRecomputeOverlayNormals(Mesh);
	// An outer face of the block reads the volume where it is.  A broken face reads it a voxel and a half inside
	// its own piece: the two faces of a break lie at the same place in the block, and so each takes its color from
	// its own stone.  That is what keeps a line scored into one of them off the other.
	const double TextureInset = 1.5 * Sim.Vox();
	ParallelFor(Elements.Num(), [&](int32 E)
	{
		const int32 V = Elements[E].Vertex, Slot = Elements[E].Slot;
		FVector3d B = ToBlock(Mesh.GetVertex(V), Scale);
		// A break, or the form the block started as, is nearer than the box; on an edge the face says which it is.
		const double Inside = Sim.Within(Piece, B);
		const bool bBroken = Slot >= 0 ? Creases[V].bBreak[Slot] : Inside < InBox(B);
		// The second number of the second pair tells the material a break from the faces the object began with (its
		// outer faces and its form): the stone's grain stands out on a break, and a statue's skin stays smooth.
		const bool bBreak = bBroken && (Slot >= 0 || !Sim.HasForm() || Sim.FormDepth(B) > Inside + 1e-9);
		if (bBroken)
		{
			const FVector3d Outward = ToBlock(FVector3d(NormalLayer->GetElement(E)), 1.0);
			const FVector3d In = B - Outward.GetSafeNormal() * TextureInset;
			// A sliver too thin for that keeps its own place.  On an edge with an outer face the point lies in that face.
			if (Sim.Within(Piece, In) > 0.0 && InBox(In) > -0.25 * Sim.Vox()) B = In;
		}
		UV0->SetElement(E, FVector2f((float)(B.X / Half.X * 0.5 + 0.5), (float)(-B.Y / Half.Y * 0.5 + 0.5)));
		UV1->SetElement(E, FVector2f((float)(B.Z / Half.Z * 0.5 + 0.5), bBreak ? 1.0f : 0.0f));
	});
	const double Simplified = FPlatformTime::Seconds();
	Out.SimplifyMs = (Simplified - Marched) * 1000.0;

	// Points inside the piece on a grid three cells apart, for the collision below.
	const FVector3d Size = Hi - Lo;
	const bool bBig = FMath::Min3(Size.X, Size.Y, Size.Z) > 12.0 * Cell;
	TArray<FVector3d> Inside;
	if (bBig)
		for (int32 K = 1; K < Mz; K += 3)
			for (int32 J = 1; J < My; J += 3)
				for (int32 I = 1; I < Mx; I += 3)
					if (Value[NodeIndex(I, J, K)] < 0.0f) Inside.Add(ToUnreal(NodeAt(I, J, K), Scale));

	// Collision.  One hull around a broken piece stands out over the hollows of its broken face, into the piece
	// that fits there, so pieces that lie together push each other away.  So a bigger piece is cut into a few
	// compact parts: k-means over points inside it on a coarse grid, then each part's hull around its inside
	// points and the surface vertices nearest to it.  The parts are cells of one Voronoi split, so they do not
	// overlap each other.  A small piece gets the one hull.
	const double Inset = 0.75 * Sim.Vox() * Scale;   // the parts sit this far inside the surface
	if (CollisionParts > 1 && bBig)
	{
		const int32 Parts = CollisionParts, N = Inside.Num();
		if (N >= 8 * Parts)
		{
			// Seeds far apart (the first the farthest from the middle), then a few rounds of Lloyd's moves.
			FVector3d Mean(0.0);
			for (const FVector3d& P : Inside) Mean += P;
			Mean /= N;
			TArray<FVector3d> Centers;
			TArray<double> Near;
			Near.Init(TNumericLimits<double>::Max(), N);
			int32 Far = 0;
			for (int32 I = 1; I < N; ++I) if (FVector3d::DistSquared(Inside[I], Mean) > FVector3d::DistSquared(Inside[Far], Mean)) Far = I;
			Centers.Add(Inside[Far]);
			while (Centers.Num() < Parts)
			{
				Far = 0;
				for (int32 I = 0; I < N; ++I)
				{
					Near[I] = FMath::Min(Near[I], FVector3d::DistSquared(Inside[I], Centers.Last()));
					if (Near[I] > Near[Far]) Far = I;
				}
				Centers.Add(Inside[Far]);
			}
			auto Nearest = [&Centers](const FVector3d& P)
			{
				int32 Best = 0;
				for (int32 C = 1; C < Centers.Num(); ++C) if (FVector3d::DistSquared(P, Centers[C]) < FVector3d::DistSquared(P, Centers[Best])) Best = C;
				return Best;
			};
			TArray<int32> Label;
			Label.SetNumUninitialized(N);
			for (int32 Round = 0; Round < 8; ++Round)
			{
				ParallelFor(N, [&](int32 I) { Label[I] = Nearest(Inside[I]); });
				TArray<FVector3d> Sum;
				TArray<int32> Count;
				Sum.Init(FVector3d(0.0), Parts);
				Count.Init(0, Parts);
				for (int32 I = 0; I < N; ++I) { Sum[Label[I]] += Inside[I]; ++Count[Label[I]]; }
				for (int32 C = 0; C < Parts; ++C) if (Count[C]) Centers[C] = Sum[C] / Count[C];
			}
			TArray<TArray<FVector3d>> Groups;
			Groups.SetNum(Parts);
			for (const FVector3d& P : Inside) Groups[Nearest(P)].Add(P);
			const int32 Every = FMath::Max(1, Mesh.VertexCount() / 12000);   // enough surface points for the hulls
			int32 Seen = 0;
			for (const int32 V : Mesh.VertexIndicesItr())
			{
				if (Seen++ % Every) continue;
				const FVector3d P = Mesh.GetVertex(V);
				Groups[Nearest(P)].Add(P);
			}
			TArray<TArray<FVector>> Hulls;
			Hulls.SetNum(Parts);
			ParallelFor(Parts, [&](int32 C) { Hulls[C] = HullOf(Groups[C], Inset); });
			for (TArray<FVector>& Hull : Hulls) if (Hull.Num() >= 4) Out.Hulls.Add(MoveTemp(Hull));
		}
	}
	if (!Out.Hulls.Num())
	{
		TArray<FVector3d> Points;
		for (const int32 V : Mesh.VertexIndicesItr()) Points.Add(Mesh.GetVertex(V));
		TArray<FVector> Hull = HullOf(Points, Inset);
		if (Hull.Num() >= 4) Out.Hulls.Add(MoveTemp(Hull));
	}
	Out.CollisionMs = (FPlatformTime::Seconds() - Simplified) * 1000.0;
	Out.Triangles = Mesh.TriangleCount();
	Out.Mesh = MoveTemp(Mesh);
}
