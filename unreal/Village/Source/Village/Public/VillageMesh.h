// How the village is drawn and touched.
//
// UVillageMeshComponent draws triangles made at run time the way the engine draws a static mesh: its buffers are filled
// on a worker thread, and its draw calls are kept from frame to frame.  A whole house is one of them, so a village is
// some sixty draw calls.  It can also be a body of a few boxes that falls (a broken piece), or a floor to walk on.
//
// UVillageBody is only touched, never drawn: the boxes of one wall, roof or floor.  A blow finds out from it what it hit.
#pragma once

#include "CoreMinimal.h"
#include "Components/MeshComponent.h"
#include "Interfaces/Interface_CollisionDataProvider.h"
#include "VillageBreak.h"
#include "VillageMesh.generated.h"

class UBodySetup;
class FVillageBuffers;

/** Triangles ready for the graphics card.  Made on any thread, then handed over. */
struct VILLAGE_API FVillageMeshData
{
	TSharedPtr<FVillageBuffers, ESPMode::ThreadSafe> Buffers;
	FBox Bounds = FBox(ForceInit);
	int32 NumVertices = 0, NumTriangles = 0;

	static TSharedPtr<FVillageMeshData, ESPMode::ThreadSafe> From(const village::Mesh& Mesh);
	static TSharedPtr<FVillageMeshData, ESPMode::ThreadSafe> From(const TArray<const village::Mesh*>& Meshes);
};
using FVillageMeshPtr = TSharedPtr<FVillageMeshData, ESPMode::ThreadSafe>;

struct FVillageBox
{
	FVector Center = FVector::ZeroVector, Half = FVector::OneVector;
	FQuat Turn = FQuat::Identity;
};

UCLASS()
class VILLAGE_API UVillageMeshComponent : public UMeshComponent, public IInterface_CollisionDataProvider
{
	GENERATED_BODY()
public:
	UVillageMeshComponent();

	void SetMesh(const FVillageMeshPtr& InMesh);
	const FVillageMeshPtr& GetMesh() const { return Mesh; }
	/** Makes it a body of boxes (in its own axes). */
	void SetBoxes(const TArray<FVillageBox>& Boxes);
	/** Makes it a floor: these triangles are what one walks on. */
	void SetFloor(TArray<FVector3f>&& Vertices, TArray<uint32>&& Indices);

	int32 Debris = INDEX_NONE;                 // its place among the village's broken pieces
	int32 Plant = INDEX_NONE;                  // the tree it is what still stands of

	virtual FPrimitiveSceneProxy* CreateSceneProxy() override;
	virtual FBoxSphereBounds CalcBounds(const FTransform& LocalToWorld) const override;
	virtual UBodySetup* GetBodySetup() override { return Body; }
	virtual int32 GetNumMaterials() const override { return 1; }
	virtual bool GetPhysicsTriMeshData(FTriMeshCollisionData* CollisionData, bool InUseAllTriData) override;
	virtual bool ContainsPhysicsTriMeshData(bool InUseAllTriData) const override { return FloorIndices.Num() > 0; }

private:
	FVillageMeshPtr Mesh;
	UPROPERTY(Transient) TObjectPtr<UBodySetup> Body;
	TArray<FVector3f> FloorVertices;
	TArray<uint32> FloorIndices;
};

UCLASS()
class VILLAGE_API UVillageBody : public UPrimitiveComponent
{
	GENERATED_BODY()
public:
	UVillageBody();
	int32 Panel = INDEX_NONE;
	int32 Rest = INDEX_NONE;                   // or its place among what fell long before the player came
	void SetBoxes(const TArray<FVillageBox>& Boxes);
	virtual UBodySetup* GetBodySetup() override { return Body; }
	virtual FBoxSphereBounds CalcBounds(const FTransform& LocalToWorld) const override;
private:
	UPROPERTY(Transient) TObjectPtr<UBodySetup> Body;
	FBox Bounds3 = FBox(ForceInit);
};
