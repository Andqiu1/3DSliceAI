#include "SliceMesher.h"
#include "SliceSimCore.h"
#include "Async/ParallelFor.h"
#include "CompGeom/ConvexHull3.h"
#include "HAL/PlatformTime.h"
#include "DynamicMesh/DynamicMeshAttributeSet.h"
#include "DynamicMesh/MeshNormals.h"
#include "MeshSimplification.h"

using namespace UE::Geometry;

namespace
{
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
	const int32 Nx = FMath::Max(2, (int32)FMath::CeilToDouble((Hi.X - Lo.X) / Cell)), Ny = FMath::Max(2, (int32)FMath::CeilToDouble((Hi.Y - Lo.Y) / Cell)),
		Nz = FMath::Max(2, (int32)FMath::CeilToDouble((Hi.Z - Lo.Z) / Cell));   // cells; nodes are one more each way
	const int32 Mx = Nx + 1, My = Ny + 1, Mz = Nz + 1;
	auto NodeAt = [&](int32 I, int32 J, int32 K) { return Lo + FVector3d(I, J, K) * Cell; };
	auto NodeIndex = [Mx, My](int32 I, int32 J, int32 K) { return ((int64)K * My + J) * Mx + I; };
	TArray<float> Value;
	Value.SetNumUninitialized((int64)Mx * My * Mz);
	ParallelFor(Mz, [&](int32 K)
	{
		for (int32 J = 0; J < My; ++J)
			for (int32 I = 0; I < Mx; ++I) Value[NodeIndex(I, J, K)] = Field(NodeAt(I, J, K));
	});

	// Surface nets: a vertex in every cell the surface passes through, at the mean of the points where the
	// surface crosses the cell's edges (the test is close to a distance, so linear in between); its normal is
	// the gradient of the test across the cell.  Each grid edge the surface crosses then joins the vertices
	// of the four cells around it into a quad.
	static const int32 EdgeEnds[12][2] = { {0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7} };
	TArray<int32> VertexOf;
	VertexOf.Init(-1, Nx * Ny * Nz);
	TArray<TArray<FVector3d>> SlabPoints, SlabNormals;
	SlabPoints.SetNum(Nz);
	SlabNormals.SetNum(Nz);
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
				FVector3d Sum(0.0);
				int32 Count = 0;
				for (const int32* E : EdgeEnds)
				{
					const float A = V[E[0]], B = V[E[1]];
					if ((A < 0.0f) == (B < 0.0f)) continue;
					const double T = A / (A - B);
					const FVector3d Pa((E[0] & 1), (E[0] >> 1) & 1, (E[0] >> 2) & 1), Pb((E[1] & 1), (E[1] >> 1) & 1, (E[1] >> 2) & 1);
					Sum += Pa + (Pb - Pa) * T;
					++Count;
				}
				const FVector3d Gradient(
					(V[1] + V[3] + V[5] + V[7]) - (V[0] + V[2] + V[4] + V[6]),
					(V[2] + V[3] + V[6] + V[7]) - (V[0] + V[1] + V[4] + V[5]),
					(V[4] + V[5] + V[6] + V[7]) - (V[0] + V[1] + V[2] + V[3]));
				VertexOf[((int64)K * Ny + J) * Nx + I] = SlabPoints[K].Num();
				SlabPoints[K].Add(Lo + (FVector3d(I, J, K) + Sum / Count) * Cell);
				SlabNormals[K].Add(Gradient.GetSafeNormal());
			}
	});
	TArray<int32> First;
	First.SetNumZeroed(Nz + 1);
	for (int32 K = 0; K < Nz; ++K) First[K + 1] = First[K] + SlabPoints[K].Num();
	ParallelFor(Nz, [&](int32 K)
	{
		for (int32 C = K * Nx * Ny; C < (K + 1) * Nx * Ny; ++C) if (VertexOf[C] >= 0) VertexOf[C] += First[K];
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
			if (Mesh.AppendTriangle(T) >= 0)
				Volume += Mesh.GetVertex(T.A).Dot(Mesh.GetVertex(T.B).Cross(Mesh.GetVertex(T.C)));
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
	TArray<int32> E0, E1, En;
	E0.Init(-1, Mesh.MaxVertexID());
	E1.Init(-1, Mesh.MaxVertexID());
	En.Init(-1, Mesh.MaxVertexID());
	for (const int32 V : Mesh.VertexIndicesItr())
	{
		E0[V] = UV0->AppendElement(FVector2f::ZeroVector);
		E1[V] = UV1->AppendElement(FVector2f::ZeroVector);
		En[V] = NormalLayer->AppendElement(bSimplified ? FVector3f::UpVector : Normals[V]);
	}
	for (const int32 T : Mesh.TriangleIndicesItr())
	{
		const FIndex3i Tri = Mesh.GetTriangle(T);
		UV0->SetTriangle(T, FIndex3i(E0[Tri.A], E0[Tri.B], E0[Tri.C]));
		UV1->SetTriangle(T, FIndex3i(E1[Tri.A], E1[Tri.B], E1[Tri.C]));
		NormalLayer->SetTriangle(T, FIndex3i(En[Tri.A], En[Tri.B], En[Tri.C]));
	}
	if (bSimplified) FMeshNormals::QuickRecomputeOverlayNormals(Mesh);
	// An outer face of the block reads the volume where it is.  A broken face reads it a voxel and a half inside
	// its own piece: the two faces of a break lie at the same place in the block, and so each takes its color from
	// its own stone.  That is what keeps a line scored into one of them off the other.
	const double TextureInset = 1.5 * Sim.Vox();
	const auto InBox = [Half](const FVector3d& B) { return FMath::Min3(Half.X - FMath::Abs(B.X), Half.Y - FMath::Abs(B.Y), Half.Z - FMath::Abs(B.Z)); };
	ParallelFor(Mesh.MaxVertexID(), [&](int32 V)
	{
		if (!Mesh.IsVertex(V)) return;
		FVector3d B = ToBlock(Mesh.GetVertex(V), Scale);
		if (Sim.Within(Piece, B) < InBox(B))   // a break, or the form the block started as, is nearer than the box
		{
			const FVector3d Outward = ToBlock(FVector3d(NormalLayer->GetElement(En[V])), 1.0);
			const FVector3d In = B - Outward.GetSafeNormal() * TextureInset;
			if (FMath::Min(Sim.Within(Piece, In), InBox(In)) > 0.0) B = In;   // a sliver too thin for that keeps its own place
		}
		UV0->SetElement(E0[V], FVector2f((float)(B.X / Half.X * 0.5 + 0.5), (float)(-B.Y / Half.Y * 0.5 + 0.5)));
		UV1->SetElement(E1[V], FVector2f((float)(B.Z / Half.Z * 0.5 + 0.5), 0.0f));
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
