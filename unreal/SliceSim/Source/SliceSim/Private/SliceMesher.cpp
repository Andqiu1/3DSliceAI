#include "SliceMesher.h"
#include "SliceSimCore.h"
#include "Async/ParallelFor.h"
#include "CompGeom/ConvexHull3.h"
#include "HAL/PlatformTime.h"
#include "DynamicMesh/DynamicMeshAttributeSet.h"
#include "DynamicMesh/MeshNormals.h"
#include "Generators/MarchingCubes.h"
#include "MeshSimplification.h"

using namespace UE::Geometry;

namespace
{
	// The points a convex hull of these points keeps, or none when they are flat.
	TArray<FVector> HullOf(TArrayView<const FVector3d> Points)
	{
		TArray<FVector> Out;
		FConvexHull3d Hull;
		if (Points.Num() >= 4 && Hull.Solve(Points))
		{
			TSet<int32> Used;
			Hull.GetTriangles([&Used](FIndex3i T) { Used.Add(T.A); Used.Add(T.B); Used.Add(T.C); });
			for (const int32 I : Used) Out.Add(FVector(Points[I]));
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
		const FVector3d Spacing = Half * (2.0 / (Piece.Points.Num() >= 200 ? FSliceSim::Grid : FSliceSim::FineGrid));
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

	FMarchingCubes MC;
	MC.Bounds = FAxisAlignedBox3d(ToUnreal(Lo, Scale), ToUnreal(Hi, Scale));
	MC.CubeSize = Cell * Scale;
	MC.IsoValue = 0.0;
	MC.RootMode = ERootfindingModes::Bisection;
	MC.RootModeSteps = 3;   // a sixteenth of a cell: finer than the triangles show
	MC.bParallelCompute = true;
	MC.Implicit = [&Sim, &Piece, Half, Scale](TVector<double> P) -> double
	{
		const FVector3d B = ToBlock(P, Scale);
		const double Box = FMath::Min3(Half.X - FMath::Abs(B.X), Half.Y - FMath::Abs(B.Y), Half.Z - FMath::Abs(B.Z));
		return -FMath::Min(Sim.Within(Piece, B), Box);   // negative inside
	};

	// The inside test on a coarse grid first.  Where it changes between two neighbours the surface passes, and a
	// point found there by bisection is a seed: marching cubes then follows the surface out from the seeds instead
	// of testing every cell of the box.  The inside points also make the collision below.
	const FVector3d Size = Hi - Lo;
	const double Coarse = 3.0 * Cell;
	const bool bBig = FMath::Min3(Size.X, Size.Y, Size.Z) > 4.0 * Coarse;
	const int32 Nx = FMath::Max(2, (int32)(Size.X / Coarse)), Ny = FMath::Max(2, (int32)(Size.Y / Coarse)), Nz = FMath::Max(2, (int32)(Size.Z / Coarse));
	auto Node = [&](int32 I, int32 J, int32 K) { return ToUnreal(Lo + FVector3d((I + 0.5) * Size.X / Nx, (J + 0.5) * Size.Y / Ny, (K + 0.5) * Size.Z / Nz), Scale); };
	TArray<uint8> In;
	TArray<FVector3d> Inside, Seeds;
	if (bBig)
	{
		In.SetNumZeroed(Nx * Ny * Nz);
		ParallelFor(Nz, [&](int32 K)
		{
			for (int32 J = 0; J < Ny; ++J)
				for (int32 I = 0; I < Nx; ++I) In[(K * Ny + J) * Nx + I] = MC.Implicit(Node(I, J, K)) < 0.0;
		});
		TArray<TArray<FVector3d>> InRows, SeedRows;
		InRows.SetNum(Nz);
		SeedRows.SetNum(Nz);
		ParallelFor(Nz, [&](int32 K)
		{
			for (int32 J = 0; J < Ny; ++J)
				for (int32 I = 0; I < Nx; ++I)
				{
					const bool bIn = In[(K * Ny + J) * Nx + I] != 0;
					if (bIn) InRows[K].Add(Node(I, J, K));
					const FIntVector Next[3] = { FIntVector(I + 1, J, K), FIntVector(I, J + 1, K), FIntVector(I, J, K + 1) };
					for (const FIntVector& O : Next)
					{
						if (O.X >= Nx || O.Y >= Ny || O.Z >= Nz || (In[(O.Z * Ny + O.Y) * Nx + O.X] != 0) == bIn) continue;
						FVector3d A = Node(I, J, K), B = Node(O.X, O.Y, O.Z);
						if (!bIn) Swap(A, B);   // A inside, B outside
						for (int32 Step = 0; Step < 6; ++Step)
						{
							const FVector3d M = 0.5 * (A + B);
							(MC.Implicit(M) < 0.0 ? A : B) = M;
						}
						SeedRows[K].Add(0.5 * (A + B));
					}
				}
		});
		for (int32 K = 0; K < Nz; ++K) { Inside.Append(InRows[K]); Seeds.Append(SeedRows[K]); }
	}
	if (Seeds.Num()) MC.GenerateContinuation(Seeds);
	if (!Seeds.Num() || MC.Triangles.Num() == 0) MC.Generate();
	FDynamicMesh3 Mesh(&MC);
	if (Mesh.TriangleCount() == 0) return;
	Mesh.ReverseOrientation();   // marching cubes winds its triangles the other way round from what Unreal draws as front
	const double Marched = FPlatformTime::Seconds();
	Out.MarchMs = (Marched - Start) * 1000.0;

	if (MaxTriangles > 0 && Mesh.TriangleCount() > MaxTriangles)
	{
		FQEMSimplification Simplifier(&Mesh);
		Simplifier.SimplifyToTriangleCount(MaxTriangles);
	}
	Mesh.CompactInPlace();

	// The place of every vertex in the block's volume texture, as the browser's tc(p).
	Mesh.EnableAttributes();
	FDynamicMeshAttributeSet* Attributes = Mesh.Attributes();
	Attributes->SetNumUVLayers(2);
	FDynamicMeshUVOverlay* UV0 = Attributes->GetUVLayer(0);
	FDynamicMeshUVOverlay* UV1 = Attributes->GetUVLayer(1);
	UV0->ClearElements();
	UV1->ClearElements();
	TArray<int32> E0, E1;
	E0.Init(-1, Mesh.MaxVertexID());
	E1.Init(-1, Mesh.MaxVertexID());
	for (const int32 V : Mesh.VertexIndicesItr())
	{
		const FVector3d B = ToBlock(Mesh.GetVertex(V), Scale);
		E0[V] = UV0->AppendElement(FVector2f((float)(B.X / Half.X * 0.5 + 0.5), (float)(-B.Y / Half.Y * 0.5 + 0.5)));
		E1[V] = UV1->AppendElement(FVector2f((float)(B.Z / Half.Z * 0.5 + 0.5), 0.0f));
	}
	for (const int32 T : Mesh.TriangleIndicesItr())
	{
		const FIndex3i Tri = Mesh.GetTriangle(T);
		UV0->SetTriangle(T, FIndex3i(E0[Tri.A], E0[Tri.B], E0[Tri.C]));
		UV1->SetTriangle(T, FIndex3i(E1[Tri.A], E1[Tri.B], E1[Tri.C]));
	}
	FMeshNormals::InitializeOverlayTopologyFromOpeningAngle(&Mesh, Attributes->PrimaryNormals(), 60.0);
	FMeshNormals::QuickRecomputeOverlayNormals(Mesh);
	const double Simplified = FPlatformTime::Seconds();
	Out.SimplifyMs = (Simplified - Marched) * 1000.0;

	// Collision.  One hull around a broken piece stands out over the hollows of its broken face, into the piece
	// that fits there, so pieces that lie together push each other away.  So a bigger piece is cut into a few
	// compact parts: k-means over points inside it on a coarse grid, then each part's hull around its inside
	// points and the surface vertices nearest to it.  The parts are cells of one Voronoi split, so they do not
	// overlap each other.  A small piece gets the one hull.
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
			for (const int32 V : Mesh.VertexIndicesItr())
			{
				const FVector3d P = Mesh.GetVertex(V);
				Groups[Nearest(P)].Add(P);
			}
			TArray<TArray<FVector>> Hulls;
			Hulls.SetNum(Parts);
			ParallelFor(Parts, [&](int32 C) { Hulls[C] = HullOf(Groups[C]); });
			for (TArray<FVector>& Hull : Hulls) if (Hull.Num() >= 4) Out.Hulls.Add(MoveTemp(Hull));
		}
	}
	if (!Out.Hulls.Num())
	{
		TArray<FVector3d> Points;
		for (const int32 V : Mesh.VertexIndicesItr()) Points.Add(Mesh.GetVertex(V));
		TArray<FVector> Hull = HullOf(Points);
		if (Hull.Num() >= 4) Out.Hulls.Add(MoveTemp(Hull));
	}
	Out.CollisionMs = (FPlatformTime::Seconds() - Simplified) * 1000.0;
	Out.Triangles = Mesh.TriangleCount();
	Out.Mesh = MoveTemp(Mesh);
}
