#include "VillageMesh.h"

#include "DynamicMeshBuilder.h"
#include "Engine/CollisionProfile.h"
#include "Interfaces/Interface_CollisionDataProvider.h"
#include "LocalVertexFactory.h"
#include "MaterialDomain.h"
#include "Materials/Material.h"
#include "Materials/MaterialRenderProxy.h"
#include "PhysicsEngine/BodySetup.h"
#include "PrimitiveSceneProxy.h"
#include "PrimitiveViewRelevance.h"
#include "RenderingThread.h"
#include "SceneInterface.h"
#include "StaticMeshResources.h"

/** The buffers of a mesh.  They are filled before the graphics card sees them, and let go on the render thread. */
class FVillageBuffers
{
public:
	FStaticMeshVertexBuffers Vertices;
	FDynamicMeshIndexBuffer32 Indices;
	bool bUploaded = false;                // render thread only

	void Upload(FRHICommandListBase& RHICmdList)
	{
		if (bUploaded) return;
		bUploaded = true;
		Vertices.PositionVertexBuffer.InitResource(RHICmdList);
		Vertices.StaticMeshVertexBuffer.InitResource(RHICmdList);
		Vertices.ColorVertexBuffer.InitResource(RHICmdList);
		Indices.InitResource(RHICmdList);
	}
	void Release()
	{
		Vertices.PositionVertexBuffer.ReleaseResource();
		Vertices.StaticMeshVertexBuffer.ReleaseResource();
		Vertices.ColorVertexBuffer.ReleaseResource();
		Indices.ReleaseResource();
	}
	static void Free(FVillageBuffers* B)
	{
		ENQUEUE_RENDER_COMMAND(FreeVillageBuffers)([B](FRHICommandListImmediate&) { B->Release(); delete B; });
	}
};

FVillageMeshPtr FVillageMeshData::From(const village::Mesh& Mesh) { return From(TArray<const village::Mesh*>{ &Mesh }); }

FVillageMeshPtr FVillageMeshData::From(const TArray<const village::Mesh*>& Meshes)
{
	FVillageMeshPtr Out = MakeShared<FVillageMeshData, ESPMode::ThreadSafe>();
	int32 NumV = 0, NumI = 0;
	for (const village::Mesh* M : Meshes) { NumV += (int32)M->vertices.size(); NumI += (int32)M->indices.size(); }
	Out->NumVertices = NumV;
	Out->NumTriangles = NumI / 3;
	if (!NumI) return Out;
	Out->Buffers = TSharedPtr<FVillageBuffers, ESPMode::ThreadSafe>(new FVillageBuffers, [](FVillageBuffers* B) { FVillageBuffers::Free(B); });
	FStaticMeshVertexBuffers& V = Out->Buffers->Vertices;
	V.PositionVertexBuffer.Init(NumV);
	V.StaticMeshVertexBuffer.SetUseFullPrecisionUVs(true);
	V.StaticMeshVertexBuffer.Init(NumV, 1);
	V.ColorVertexBuffer.Init(NumV);
	TArray<uint32>& Indices = Out->Buffers->Indices.Indices;
	Indices.SetNumUninitialized(NumI);
	int32 At = 0, Index = 0;
	for (const village::Mesh* M : Meshes)
	{
		for (const uint32 I : M->indices) Indices[Index++] = At + I;
		for (const village::Vertex& P : M->vertices)
		{
			const FVector3f Place(P.x, P.y, P.z);
			V.PositionVertexBuffer.VertexPosition(At) = Place;
			V.StaticMeshVertexBuffer.SetVertexTangents(At, FVector3f(P.ax, P.ay, P.az), FVector3f(P.bx, P.by, P.bz), FVector3f(P.nx, P.ny, P.nz));
			V.StaticMeshVertexBuffer.SetVertexUV(At, 0, FVector2f(P.s, P.t));
			V.ColorVertexBuffer.VertexColor(At) = FColor(P.material, P.light, P.broken, P.spare);
			Out->Bounds += FVector(Place);
			++At;
		}
	}
	return Out;
}

class FVillageMeshProxy final : public FPrimitiveSceneProxy
{
public:
	FVillageMeshProxy(UVillageMeshComponent* Component)
		: FPrimitiveSceneProxy(Component), Mesh(Component->GetMesh()), Factory(GetScene().GetFeatureLevel(), "VillageMesh")
		, Material(Component->GetMaterial(0) ? Component->GetMaterial(0) : UMaterial::GetDefaultMaterial(MD_Surface))
		, Relevance(Component->GetMaterialRelevance(GetScene().GetShaderPlatform()))
	{
		bVerifyUsedMaterials = false;
		// It is always drawn with its own numbers (see Fill), so when it moves only those change, and not how it is drawn.
		bStaticElementsAlwaysUseProxyPrimitiveUniformBuffer = true;
	}
	virtual ~FVillageMeshProxy() { Factory.ReleaseResource(); }

	virtual SIZE_T GetTypeHash() const override { static size_t Unique; return reinterpret_cast<size_t>(&Unique); }
	virtual uint32 GetMemoryFootprint() const override { return sizeof(*this) + FPrimitiveSceneProxy::GetAllocatedSize(); }

	virtual void CreateRenderThreadResources(FRHICommandListBase& RHICmdList) override
	{
		Mesh->Buffers->Upload(RHICmdList);
		FStaticMeshVertexBuffers& V = Mesh->Buffers->Vertices;
		FLocalVertexFactory::FDataType Data;
		V.PositionVertexBuffer.BindPositionVertexBuffer(&Factory, Data);
		V.StaticMeshVertexBuffer.BindTangentVertexBuffer(&Factory, Data);
		V.StaticMeshVertexBuffer.BindPackedTexCoordVertexBuffer(&Factory, Data);
		V.StaticMeshVertexBuffer.BindLightMapVertexBuffer(&Factory, Data, 0);
		V.ColorVertexBuffer.BindColorVertexBuffer(&Factory, Data);
		Factory.SetData(RHICmdList, Data);
		Factory.InitResource(RHICmdList);
	}

	void Fill(FMeshBatch& B) const
	{
		B.VertexFactory = &Factory;
		B.MaterialRenderProxy = Material->GetRenderProxy();
		B.ReverseCulling = IsLocalToWorldDeterminantNegative();
		B.Type = PT_TriangleList;
		B.DepthPriorityGroup = SDPG_World;
		B.LODIndex = 0;
		B.SegmentIndex = 0;
		B.CastShadow = true;
		B.bUseForDepthPass = true;
		B.bUseAsOccluder = ShouldUseAsOccluder();
		B.bCanApplyViewModeOverrides = false;
		FMeshBatchElement& E = B.Elements[0];
		E.IndexBuffer = &Mesh->Buffers->Indices;
		E.PrimitiveUniformBuffer = GetUniformBuffer();
		E.FirstIndex = 0;
		E.NumPrimitives = Mesh->NumTriangles;
		E.MinVertexIndex = 0;
		E.MaxVertexIndex = Mesh->NumVertices - 1;
	}
	virtual void DrawStaticElements(FStaticPrimitiveDrawInterface* PDI) override
	{
		FMeshBatch B;
		Fill(B);
		PDI->DrawMesh(B, FLT_MAX);
	}
	virtual void GetDynamicMeshElements(const TArray<const FSceneView*>& Views, const FSceneViewFamily&, uint32 VisibilityMap, FMeshElementCollector& Collector) const override
	{
		for (int32 I = 0; I < Views.Num(); ++I)
			if (VisibilityMap & (1 << I))
			{
				FMeshBatch& B = Collector.AllocateMesh();
				Fill(B);
				Collector.AddMesh(I, B);
			}
	}
	virtual FPrimitiveViewRelevance GetViewRelevance(const FSceneView* View) const override
	{
		FPrimitiveViewRelevance R;
		R.bDrawRelevance = IsShown(View);
		R.bShadowRelevance = IsShadowCast(View);
		// Views that recolour everything (wireframe and the like) draw it anew each frame.
		const bool bPlain = !View->Family->EngineShowFlags.Wireframe && !IsSelected();
		R.bStaticRelevance = bPlain;
		R.bDynamicRelevance = !bPlain;
		R.bRenderInMainPass = ShouldRenderInMainPass();
		R.bRenderInDepthPass = ShouldRenderInDepthPass();
		R.bUsesLightingChannels = GetLightingChannelMask() != GetDefaultLightingChannelMask();
		R.bRenderCustomDepth = ShouldRenderCustomDepth();
		Relevance.SetPrimitiveViewRelevance(R);
		R.bVelocityRelevance = DrawsVelocity() && R.bOpaque && R.bRenderInMainPass;
		return R;
	}
	virtual bool CanBeOccluded() const override { return !Relevance.bDisableDepthTest; }

private:
	FVillageMeshPtr Mesh;
	FLocalVertexFactory Factory;
	UMaterialInterface* Material;
	FMaterialRelevance Relevance;
};

UVillageMeshComponent::UVillageMeshComponent()
{
	PrimaryComponentTick.bCanEverTick = false;
	SetCollisionEnabled(ECollisionEnabled::NoCollision);
	SetGenerateOverlapEvents(false);
	bUseAsOccluder = true;
	CanCharacterStepUpOn = ECB_Yes;
}

void UVillageMeshComponent::SetMesh(const FVillageMeshPtr& InMesh)
{
	Mesh = InMesh;
	UpdateBounds();
	MarkRenderStateDirty();
}

namespace
{
	UBodySetup* MakeBody(UObject* Owner, const TArray<FVillageBox>& Boxes)
	{
		UBodySetup* S = NewObject<UBodySetup>(Owner, NAME_None, RF_Transient);
		S->BodySetupGuid = FGuid::NewGuid();
		S->bGenerateMirroredCollision = false;
		S->bDoubleSidedGeometry = true;
		S->CollisionTraceFlag = CTF_UseSimpleAsComplex;
		S->AggGeom.BoxElems.Reserve(Boxes.Num());
		for (const FVillageBox& B : Boxes)
		{
			FKBoxElem E(2.0f * B.Half.X, 2.0f * B.Half.Y, 2.0f * B.Half.Z);
			E.Center = B.Center;
			E.Rotation = B.Turn.Rotator();
			S->AggGeom.BoxElems.Add(E);
		}
		S->CreatePhysicsMeshes();
		return S;
	}
}

void UVillageMeshComponent::SetBoxes(const TArray<FVillageBox>& Boxes)
{
	Body = MakeBody(this, Boxes);
	RecreatePhysicsState();
}

void UVillageMeshComponent::SetFloor(TArray<FVector3f>&& Vertices, TArray<uint32>&& Indices)
{
	FloorVertices = MoveTemp(Vertices);
	FloorIndices = MoveTemp(Indices);
	Body = NewObject<UBodySetup>(this, NAME_None, RF_Transient);
	Body->BodySetupGuid = FGuid::NewGuid();
	Body->bGenerateMirroredCollision = false;
	Body->bDoubleSidedGeometry = true;
	Body->CollisionTraceFlag = CTF_UseComplexAsSimple;
	Body->bHasCookedCollisionData = true;
	Body->CreatePhysicsMeshes();
	SetCollisionProfileName(UCollisionProfile::BlockAll_ProfileName);
	RecreatePhysicsState();
}

bool UVillageMeshComponent::GetPhysicsTriMeshData(FTriMeshCollisionData* Data, bool)
{
	if (!FloorIndices.Num()) return false;
	Data->Vertices = FloorVertices;
	for (int32 I = 0; I + 2 < FloorIndices.Num(); I += 3)
	{
		FTriIndices T;
		// As they are drawn: turned over, the land would still carry a walker, but every loose piece would fall through it.
		T.v0 = FloorIndices[I]; T.v1 = FloorIndices[I + 1]; T.v2 = FloorIndices[I + 2];
		Data->Indices.Add(T);
		Data->MaterialIndices.Add(0);
	}
	Data->bFlipNormals = true;
	Data->bDeformableMesh = false;
	Data->bFastCook = true;
	return true;
}

FPrimitiveSceneProxy* UVillageMeshComponent::CreateSceneProxy()
{
	return Mesh.IsValid() && Mesh->Buffers.IsValid() ? new FVillageMeshProxy(this) : nullptr;
}

FBoxSphereBounds UVillageMeshComponent::CalcBounds(const FTransform& LocalToWorld) const
{
	if (!Mesh.IsValid() || !Mesh->Bounds.IsValid) return FBoxSphereBounds(LocalToWorld.GetLocation(), FVector(1.0), 1.0);
	return FBoxSphereBounds(Mesh->Bounds).TransformBy(LocalToWorld);
}

UVillageBody::UVillageBody()
{
	PrimaryComponentTick.bCanEverTick = false;
	SetGenerateOverlapEvents(false);
	SetCollisionProfileName(UCollisionProfile::BlockAll_ProfileName);
	SetHiddenInGame(true);
	CastShadow = false;
	CanCharacterStepUpOn = ECB_Yes;
}

void UVillageBody::SetBoxes(const TArray<FVillageBox>& Boxes)
{
	Bounds3 = FBox(ForceInit);
	for (const FVillageBox& B : Boxes) Bounds3 += FBox(-B.Half, B.Half).TransformBy(FTransform(B.Turn, B.Center));
	Body = Boxes.Num() ? MakeBody(this, Boxes) : nullptr;
	UpdateBounds();
	if (Boxes.Num()) RecreatePhysicsState();
	else DestroyPhysicsState();
}

FBoxSphereBounds UVillageBody::CalcBounds(const FTransform& LocalToWorld) const
{
	return Bounds3.IsValid ? FBoxSphereBounds(Bounds3).TransformBy(LocalToWorld) : FBoxSphereBounds(LocalToWorld.GetLocation(), FVector(1.0), 1.0);
}
