#include "SliceMesher.h"
#include "SliceSimCore.h"
#include "CompGeom/ConvexHull3.h"
#include "DynamicMesh/DynamicMeshAttributeSet.h"
#include "DynamicMesh/MeshNormals.h"
#include "Generators/MarchingCubes.h"
#include "MeshSimplification.h"

using namespace UE::Geometry;

void SliceMesher::BuildPiece(const FSliceSim& Sim, const FSlicePiece& Piece, double Scale, double CellVoxels,
	int32 MaxTriangles, FSlicePieceMesh& Out)
{
	Out.PieceId = Piece.Id;
	Out.Mesh.Clear();
	Out.Hull.Reset();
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
	MC.RootModeSteps = 5;
	MC.bParallelCompute = true;
	MC.Implicit = [&Sim, &Piece, Half, Scale](TVector<double> P) -> double
	{
		const FVector3d B = ToBlock(P, Scale);
		const double Box = FMath::Min3(Half.X - FMath::Abs(B.X), Half.Y - FMath::Abs(B.Y), Half.Z - FMath::Abs(B.Z));
		return -FMath::Min(Sim.Within(Piece, B), Box);   // negative inside
	};
	MC.Generate();
	FDynamicMesh3 Mesh(&MC);
	if (Mesh.TriangleCount() == 0) return;
	Mesh.ReverseOrientation();   // marching cubes winds its triangles the other way round from what Unreal draws as front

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

	TArray<FVector3d> Points;
	for (const int32 V : Mesh.VertexIndicesItr()) Points.Add(Mesh.GetVertex(V));
	FConvexHull3d Hull;
	if (Hull.Solve(TArrayView<const FVector3d>(Points)))
	{
		TSet<int32> Used;
		Hull.GetTriangles([&Used](FIndex3i T) { Used.Add(T.A); Used.Add(T.B); Used.Add(T.C); });
		for (const int32 I : Used) Out.Hull.Add(FVector(Points[I]));
	}
	Out.Mesh = MoveTemp(Mesh);
}
