// Turns a piece of the sim into a mesh.  The browser ray casts the pieces; a game needs triangles for
// lighting, shadows and physics, so each piece is polygonized from the same inside test (surface nets on a grid).
//
// Unreal frame: X = block x, Y = block z, Z = block y (up), scaled by UnitsPerBlock.  The mesh stays in the
// block's frame, so a piece moves by its component's transform and its texture moves with it.  UV0 and UV1.x
// hold the point's place in the block's volume texture (u, v, w), so the material only samples the volume.
#pragma once

#include "CoreMinimal.h"
#include "DynamicMesh/DynamicMesh3.h"

class FSliceSim;
struct FSlicePiece;

struct SLICESIM_API FSlicePieceMesh
{
	int32 PieceId = -1;
	UE::Geometry::FDynamicMesh3 Mesh;
	TArray<TArray<FVector>> Hulls;   // the points of each convex part, for simple collision (and physics)
	int32 Triangles = 0;
	double MarchMs = 0.0, SimplifyMs = 0.0, CollisionMs = 0.0;
	// What it took to close the surface: times the grid had to grow past where the piece was looked for,
	// triangles that went in on vertices of their own, and grid nodes of stone too thin to show that were dropped.
	int32 Grown = 0, Patched = 0, Trimmed = 0, Blunted = 0;
	int32 Open = -1;   // with slice.CheckMeshes: the edges of the surface with an odd number of triangles, 0 for a closed one
};

namespace SliceMesher
{
	inline FVector3d ToUnreal(const FVector3d& P, double Scale) { return FVector3d(P.X, P.Z, P.Y) * Scale; }
	inline FVector3d ToBlock(const FVector3d& P, double Scale) { return FVector3d(P.X, P.Z, P.Y) / Scale; }

	/** Polygonize one piece: cells of CellVoxels voxels, then at most MaxTriangles (0 for no limit).  Its collision
	 * is up to CollisionParts convex parts that follow a broken face; 1 is one hull around the whole piece. */
	SLICESIM_API void BuildPiece(const FSliceSim& Sim, const FSlicePiece& Piece, double UnitsPerBlock, double CellVoxels,
		int32 MaxTriangles, int32 CollisionParts, FSlicePieceMesh& Out);
}
