#include "SliceBlockActor.h"
#include "SliceFractureNet.h"
#include "SliceHash.h"
#include "Async/Async.h"
#include "Async/ParallelFor.h"
#include "Components/BoxComponent.h"
#include "Components/DynamicMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/CollisionProfile.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Engine/VolumeTexture.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/PlayerController.h"
#include "IImageWrapperModule.h"
#include "ImageCore.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "HAL/PlatformTime.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "PhysicsEngine/AggregateGeom.h"
#include "PhysicsEngine/PhysicsSettings.h"
#include "RenderingThread.h"
#include "RHICommandList.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "TextureResource.h"

ASliceBlockActor::ASliceBlockActor()
{
	PrimaryActorTick.bCanEverTick = true;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
}

ASliceBlockActor::~ASliceBlockActor() = default;

double ASliceBlockActor::Scale() const { return UnitsPerVoxel / Sim.Vox(); }

FVector ASliceBlockActor::GetBlockExtent() const
{
	return FVector(SliceMesher::ToUnreal(Sim.Half(), Scale()));
}

FVector ASliceBlockActor::GetStoneExtent() const
{
	return FVector(SliceMesher::ToUnreal(Sim.StoneHalf(), Scale()));
}

void ASliceBlockActor::Say(const FString& Message)
{
	Status = Message;
	UE_LOG(LogSliceSim, Log, TEXT("%s"), *Message);
	if (bPrintStatus && GEngine) GEngine->AddOnScreenDebugMessage(7301, 6.0f, FColor::White, Message);
	OnStatus.Broadcast(Message);
}

// ---- loading ---------------------------------------------------------------------------------------------

static bool ReadImage(const FString& Path, FImage& Out, FString& OutError)
{
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *Path)) { OutError = TEXT("cannot read ") + Path; return false; }
	IImageWrapperModule& Wrapper = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	FImage Image;
	if (!Wrapper.DecompressImage(Bytes.GetData(), Bytes.Num(), Image)) { OutError = TEXT("cannot decode ") + Path; return false; }
	Image.CopyTo(Out, ERawImageFormat::BGRA8, Image.GammaSpace);   // the same gamma: the bytes stay as stored
	return true;
}

bool ASliceBlockActor::LoadBlock(const FString& Dir, FString& OutError)
{
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *(Dir / TEXT("index.json")))) { OutError = TEXT("no index.json in ") + Dir; return false; }
	TSharedPtr<FJsonObject> Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid()) { OutError = TEXT("index.json does not parse"); return false; }
	const TArray<TSharedPtr<FJsonValue>>* Blocks = nullptr;
	if (!Root->TryGetArrayField(TEXT("blocks"), Blocks)) { OutError = TEXT("index.json lists no blocks"); return false; }
	TSharedPtr<FJsonObject> B;
	for (const TSharedPtr<FJsonValue>& V : *Blocks)
	{
		const TSharedPtr<FJsonObject> O = V->AsObject();
		if (O.IsValid() && O->GetStringField(TEXT("name")) == BlockName) B = O;
	}
	if (!B.IsValid()) { OutError = TEXT("index.json has no block ") + BlockName; return false; }
	const TArray<TSharedPtr<FJsonValue>>& Size = B->GetArrayField(TEXT("size"));
	FSliceBlock Block;
	Block.Name = BlockName;
	Block.Label = B->GetStringField(TEXT("label"));
	Block.Size = FIntVector((int32)Size[0]->AsNumber(), (int32)Size[1]->AsNumber(), (int32)Size[2]->AsNumber());
	double Relief = 16.0;
	Block.Relief = B->TryGetNumberField(TEXT("relief"), Relief) ? Relief : 16.0;
	Block.bGrain = BlockName == TEXT("pine");
	const int32 Cols = (int32)B->GetNumberField(TEXT("cols"));
	const int32 W = Block.Size.X, H = Block.Size.Y, D = Block.Size.Z;
	FImage Color, Height;
	if (!ReadImage(Dir / B->GetStringField(TEXT("color")), Color, OutError) || !ReadImage(Dir / B->GetStringField(TEXT("height")), Height, OutError)) return false;
	if (Color.SizeX < Cols * W || Height.SizeX != Color.SizeX || Height.SizeY != Color.SizeY) { OutError = TEXT("an atlas does not match the size in index.json"); return false; }
	const uint8* C = Color.RawData.GetData();
	const uint8* Hb = Height.RawData.GetData();
	Block.Voxels.SetNumUninitialized((int64)W * H * D * 4);
	ParallelFor(D, [&](int32 K)
	{
		const int32 Sx = (K % Cols) * W, Sy = (K / Cols) * H;
		for (int32 Y = 0; Y < H; ++Y)
			for (int32 X = 0; X < W; ++X)
			{
				const int64 From = 4 * ((int64)(Sy + Y) * Color.SizeX + Sx + X), To = 4 * (((int64)K * H + Y) * W + X);
				Block.Voxels[To] = C[From + 2];        // BGRA to RGBA
				Block.Voxels[To + 1] = C[From + 1];
				Block.Voxels[To + 2] = C[From];
				Block.Voxels[To + 3] = Hb[From + 2];   // the height's red byte
			}
	});
	Sim.SetBlock(MoveTemp(Block));
	return true;
}

FString ASliceBlockActor::DataFolder() const
{
	if (!DataDirectory.IsEmpty()) return DataDirectory;
	// In the project, or in the plugin that brought this code along (SliceKit).
	const FString Own = FPaths::ProjectDir() / TEXT("SliceData");
	if (FPaths::FileExists(Own / TEXT("cut/index.json"))) return Own;
	const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("SliceKit"));
	const FString Brought = Plugin.IsValid() ? Plugin->GetBaseDir() / TEXT("Data/SliceData") : Own;
	return FPaths::FileExists(Brought / TEXT("cut/index.json")) ? Brought : Own;
}

bool ASliceBlockActor::LoadAll(FString& OutError)
{
	const FString Dir = DataFolder();
	if (!LoadBlock(Dir / TEXT("cut"), OutError)) return false;
	if (!Cracks.Load(Dir / TEXT("cracks"), OutError)) { OutError = TEXT("crack network: ") + OutError; return false; }
	Fracture.Reset();
	if (bUseFractureNetwork)
	{
		const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Net = MakeShared<FSliceFractureNet, ESPMode::ThreadSafe>();
		FString Error;
		if (Net->Load(Dir / TEXT("fracture"), Dir / TEXT("fracture") / TEXT("fracture.onnx"), Error)) Fracture = Net;
		else UE_LOG(LogSliceSim, Warning, TEXT("Fracture network not loaded (%s); breaks keep the stored relief."), *Error);
		const FString PreviewDir = Dir / TEXT("fracture_preview");
		if (Fracture.IsValid() && FPaths::FileExists(PreviewDir / TEXT("fracture.onnx"))
			&& !Fracture->LoadPreview(PreviewDir, PreviewDir / TEXT("fracture.onnx"), Error))
			UE_LOG(LogSliceSim, Warning, TEXT("Preview fracture network not loaded (%s); first looks average the full slab."), *Error);
		const FString QuarterDir = Dir / TEXT("fracture_preview4");   // optional: a preview for big faces
		if (Fracture.IsValid() && FPaths::FileExists(QuarterDir / TEXT("fracture.onnx"))
			&& !Fracture->LoadPreview(QuarterDir, QuarterDir / TEXT("fracture.onnx"), Error, 4))
			UE_LOG(LogSliceSim, Warning, TEXT("Quarter-resolution preview network not loaded (%s)."), *Error);
	}
	return true;
}

void ASliceBlockActor::MakeVolume()
{
	const FSliceBlock& B = Sim.GetBlock();
	Volume = UVolumeTexture::CreateTransient(B.Size.X, B.Size.Y, B.Size.Z, PF_B8G8R8A8, TEXT("SliceVolume"));
	Volume->SRGB = true;
	Volume->AddressMode = TA_Clamp;
	Volume->Filter = TF_Bilinear;
	FTexture2DMipMap& Mip = Volume->GetPlatformData()->Mips[0];
	uint8* Out = static_cast<uint8*>(Mip.BulkData.Lock(LOCK_READ_WRITE));
	const int64 N = (int64)B.Size.X * B.Size.Y * B.Size.Z;
	for (int64 I = 0; I < N; ++I)
	{
		Out[4 * I] = B.Voxels[4 * I + 2];
		Out[4 * I + 1] = B.Voxels[4 * I + 1];
		Out[4 * I + 2] = B.Voxels[4 * I];
		Out[4 * I + 3] = B.Voxels[4 * I + 3];   // the stored height, which lights the outer faces
	}
	Mip.BulkData.Unlock();
	Volume->UpdateResource();
	if (!VolumeMaterial) return;
	auto Make = [this, &B](float Tint)
	{
		UMaterialInstanceDynamic* M = UMaterialInstanceDynamic::Create(VolumeMaterial, this);
		M->SetTextureParameterValue(TEXT("Volume"), Volume);
		M->SetScalarParameterValue(TEXT("Picked"), Tint);
		M->SetTextureParameterValue(TEXT("Heights"), Volume);   // what the outer faces need for their relief
		M->SetScalarParameterValue(TEXT("Relief"), (float)Sim.StoredDeep());
		M->SetVectorParameterValue(TEXT("Dim"), FLinearColor((float)B.Size.X, (float)B.Size.Y, (float)B.Size.Z, 0.0f));
		return M;
	};
	Material = Make(0.0f);
	HoverMaterial = Make(0.4f);
	PickedMaterial = Make(1.0f);
}

// The voxels of a box (Max is one past the last) as they are now, sent to the volume texture: a scored line, or
// one taken back.  Only that box is sent, so a line costs a few hundred kilobytes and not the whole block.
void ASliceBlockActor::UpdateVolume(const FIntVector& Min, const FIntVector& Max)
{
	FTextureResource* Resource = Volume ? Volume->GetResource() : nullptr;
	if (!Resource) return;
	const FSliceBlock& B = Sim.GetBlock();
	const FIntVector Lo(FMath::Max(Min.X, 0), FMath::Max(Min.Y, 0), FMath::Max(Min.Z, 0));
	const FIntVector Hi(FMath::Min(Max.X, B.Size.X), FMath::Min(Max.Y, B.Size.Y), FMath::Min(Max.Z, B.Size.Z));
	const FIntVector N = Hi - Lo;
	if (N.X <= 0 || N.Y <= 0 || N.Z <= 0) return;
	TArray<uint8> Data;
	Data.SetNumUninitialized((int64)N.X * N.Y * N.Z * 4);
	uint8* Out = Data.GetData();
	for (int32 Z = Lo.Z; Z < Hi.Z; ++Z)
	{
		for (int32 Y = Lo.Y; Y < Hi.Y; ++Y)
		{
			const uint8* In = &B.Voxels[4 * (((int64)Z * B.Size.Y + Y) * B.Size.X + Lo.X)];
			for (int32 X = 0; X < N.X; ++X, In += 4, Out += 4)
			{
				Out[0] = In[2];
				Out[1] = In[1];
				Out[2] = In[0];
				Out[3] = In[3];
			}
		}
	}
	const FUpdateTextureRegion3D Region(Lo.X, Lo.Y, Lo.Z, 0, 0, 0, N.X, N.Y, N.Z);
	ENQUEUE_RENDER_COMMAND(SliceUpdateVolume)([Resource, Region, Data = MoveTemp(Data)](FRHICommandListImmediate& RHICmdList)
	{
		if (FRHITexture* Texture = Resource->GetTexture3DRHI())
		{
			RHICmdList.UpdateTexture3D(Texture, 0, Region, Region.Width * 4, Region.Width * Region.Height * 4, Data.GetData());
		}
	});
}

void ASliceBlockActor::BeginPlay()
{
	Super::BeginPlay();
	FString Error;
	if (!LoadAll(Error))
	{
		Say(TEXT("The sim did not load: ") + Error + TEXT(". Run scripts/export_unreal_sim.py for this project."));
		return;
	}
	if (const double Stands = 2.0 * GetBlockExtent().Z; BlockHeight > 0.0 && Stands > 0.0) UnitsPerVoxel *= BlockHeight / Stands;
	bStatueFound = FPaths::FileExists(StatuePath());
	MakeVolume();
	bReady = true;
	if (bToughnessGrid && Fracture.IsValid() && Fracture->Handles(Sim.GetBlock().Name))
	{
		const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Net = Fracture;
		const FIntVector Size = Sim.GetBlock().Size;
		const double Vox = Sim.Vox();
		const int64 Seed = 7919 * (int64)GetTypeHash(Sim.GetBlock().Name) + 1;   // the same stone every time this block is made
		PendingToughness = Async(EAsyncExecution::Thread, [Net, Size, Vox, Seed]() { return Net->MakeToughness(Size, Vox, Seed); });
	}
	if (bPhysics && bRestOnFloor) RestOnFloor();
	ToolStart = FPlatformTime::Seconds();
	UE_LOG(LogSliceSim, Log, TEXT("Networks: crack network through %s; fracture network %s; preview network %s."),
		Cracks.RunsOnnx() ? TEXT("ONNX Runtime") : TEXT("the plugin's own loops"),
		Fracture.IsValid() ? *FString::Printf(TEXT("%d parameters"), Fracture->NumParams()) : TEXT("not loaded"),
		!Fracture.IsValid() || !Fracture->HasPreview() ? TEXT("none")
			: Fracture->HasQuarterPreview() ? TEXT("loaded, with its own for big faces") : TEXT("loaded"));
	if (bStartAsStatue && bStatueFound)
	{
		StartAgain(1, TEXT("A statue, of the same stone."));
		return;
	}
	Remesh();
	Say(FString::Printf(TEXT("%s, %d x %d x %d voxels. Crack network %d parameters%s."), *Sim.GetBlock().Label, Sim.GetBlock().Size.X,
		Sim.GetBlock().Size.Y, Sim.GetBlock().Size.Z, Cracks.NumParams(),
		Fracture.IsValid() ? *FString::Printf(TEXT(", fracture network %d"), Fracture->NumParams()) : TEXT(", no fracture network")));
}

// The block starts on whatever is under it.  With nothing there it gets a floor of its own, so pieces land.
void ASliceBlockActor::RestOnFloor()
{
	const FVector Extent = GetBlockExtent(), From = GetActorLocation();
	FHitResult Hit;
	const FCollisionQueryParams Params(SCENE_QUERY_STAT(SliceFloor), false, this);
	if (GetWorld() && GetWorld()->LineTraceSingleByChannel(Hit, From, From - FVector(0.0, 0.0, 100000.0), ECC_WorldStatic, Params))
	{
		SetActorLocation(FVector(From.X, From.Y, Hit.ImpactPoint.Z + Extent.Z + 0.5));
		return;
	}
	Ground = NewObject<UBoxComponent>(this, TEXT("Ground"));
	Ground->SetupAttachment(RootComponent);
	Ground->SetBoxExtent(FVector(5000.0, 5000.0, 10.0));
	Ground->SetRelativeLocation(FVector(0.0, 0.0, -Extent.Z - 10.0));
	Ground->SetCollisionProfileName(UCollisionProfile::BlockAll_ProfileName);
	Ground->RegisterComponent();
}

void ASliceBlockActor::EndPlay(const EEndPlayReason::Type Reason)
{
	if (PendingStrike.IsValid()) PendingStrike.Wait();   // the workers read the sim
	if (PendingMeshes.IsValid()) PendingMeshes.Wait();
	if (PendingRefine.IsValid()) PendingRefine.Wait();
	if (PendingToughness.IsValid()) PendingToughness.Wait();
	Super::EndPlay(Reason);
}

// ---- meshes ----------------------------------------------------------------------------------------------

FString ASliceBlockActor::KeyOf(const FSlicePiece& Piece) const
{
	FString Key;
	for (const TPair<int32, int32>& S : Piece.Sides)
	{
		const FSliceSurface* G = Sim.CachedLayout().Geo[S.Key].Get();
		Key += FString::Printf(TEXT("%p.%d%c"), G, G->Version, S.Value > 0 ? '+' : '-');
	}
	return Key;
}

UDynamicMeshComponent* ASliceBlockActor::MeshOf(int32 Piece) const
{
	return Meshes.IsValidIndex(Piece) ? Meshes[Piece].Get() : nullptr;
}

void ASliceBlockActor::Remesh()
{
	if (PendingMeshes.IsValid()) { bRemesh = true; return; }   // again once these are in
	bRemesh = false;
	const FSliceLayout& L = Sim.Layout();
	TArray<int32> Build;
	TArray<double> Cells;
	PendingKeys.Reset();
	for (const FSlicePiece& P : L.Pieces)
	{
		if (P.bGone) continue;
		const FString Key = KeyOf(P);
		if (MeshKeys.IsValidIndex(P.Id) && MeshKeys[P.Id] == Key && Meshes.IsValidIndex(P.Id) && Meshes[P.Id]) continue;
		Sim.PointsIn(P.Id);
		Build.Add(P.Id);
		PendingKeys.Add(Key);
		// A piece on a break that is still coarse gets cells twice as big: quicker, and it shows no less of it.
		const bool bCoarse = P.Sides.ContainsByPredicate([&L](const TPair<int32, int32>& S) { return L.Geo[S.Key]->Refine.IsValid(); });
		const double Cell = Sim.HasForm() ? StatueMeshCellVoxels : MeshCellVoxels;
		Cells.Add(bCoarse ? 2.0 * Cell : Cell);
	}
	PlacePieces();
	if (!Build.Num())
	{
		if (!PendingMessage.IsEmpty()) { Say(PendingMessage); PendingMessage.Empty(); }
		return;
	}
	const FSliceSim* S = &Sim;
	const double Units = Scale();
	const int32 Most = MaxTrianglesPerPiece, Parts = CollisionParts;   // also without gravity, so turning it on needs no new meshes
	MeshStart = FPlatformTime::Seconds();
	PendingMeshes = Async(EAsyncExecution::Thread, [S, Build, Cells, Units, Most, Parts]()
	{
		TArray<FSlicePieceMesh> Out;
		Out.SetNum(Build.Num());
		ParallelFor(Build.Num(), [&](int32 I) { SliceMesher::BuildPiece(*S, S->CachedLayout().Pieces[Build[I]], Units, Cells[I], Most, Parts, Out[I]); });
		return Out;
	});
}

void ASliceBlockActor::ApplyMeshes(TArray<FSlicePieceMesh>&& Built)
{
	const double Arrived = FPlatformTime::Seconds();
	double March = 0.0, Simplify = 0.0, Collide = 0.0, SetMs = 0.0, BodyMs = 0.0;
	int32 Grown = 0, Patched = 0, Trimmed = 0, Blunted = 0, OpenEdges = -1;
	int32 Triangles = 0, Hulls = 0, HullPoints = 0;
	TMap<int32, int32> CameFrom;   // pieces set where another is: they also take its motion, below
	for (int32 I = 0; I < Built.Num(); ++I)
	{
		FSlicePieceMesh& Piece = Built[I];
		const int32 Id = Piece.PieceId;
		if (Id < 0) continue;
		March = FMath::Max(March, Piece.MarchMs);
		Simplify = FMath::Max(Simplify, Piece.SimplifyMs);
		Collide = FMath::Max(Collide, Piece.CollisionMs);
		Grown += Piece.Grown;
		Patched += Piece.Patched;
		Trimmed += Piece.Trimmed;
		Blunted += Piece.Blunted;
		if (Piece.Open >= 0) OpenEdges = FMath::Max(OpenEdges, 0) + Piece.Open;
		Triangles += Piece.Triangles;
		Hulls += Piece.Hulls.Num();
		for (const TArray<FVector>& H : Piece.Hulls) HullPoints = FMath::Max(HullPoints, H.Num());
		if (Meshes.Num() <= Id) { Meshes.SetNum(Id + 1); MeshKeys.SetNum(Id + 1); }
		UDynamicMeshComponent* M = Meshes[Id];
		if (!M)
		{
			// A name of its own: an earlier piece of this number may have left a component that is not collected yet.
			M = NewObject<UDynamicMeshComponent>(this, MakeUniqueObjectName(this, UDynamicMeshComponent::StaticClass(), TEXT("Piece")));
			M->SetupAttachment(RootComponent);
			M->SetTangentsType(EDynamicMeshComponentTangentsMode::NoTangents);
			M->SetCollisionProfileName(UCollisionProfile::PhysicsActor_ProfileName);
			// Convex parts of pieces that lay together can overlap a little: they ease apart instead of jumping.
			M->BodyInstance.SetMaxDepenetrationVelocity(40.0f);
			M->SetLinearDamping(0.05f);
			M->SetAngularDamping(0.2f);
			M->SetCollisionEnabled(ECollisionEnabled::QueryOnly);
			M->SetDeferredCollisionUpdatesEnabled(true, false);   // one rebuild below, after the mesh and its parts are in
			M->RegisterComponent();
			Meshes[Id] = M;
		}
		if (const int32* Parent = StartFrom.Find(Id))   // a piece that comes out of another starts where that one is now
		{
			if (bPhysics)
			{
				const UDynamicMeshComponent* Of = MeshOf(*Parent);
				SetBody(M, false);
				M->SetWorldTransform(Of ? Of->GetComponentTransform() : GetActorTransform(), false, nullptr, ETeleportType::ResetPhysics);
				CameFrom.Add(Id, *Parent);
			}
			StartFrom.Remove(Id);
		}
		// New collision makes the body again, which would stop a piece where it is: it keeps its motion.
		const bool bMoving = M->IsSimulatingPhysics();
		const FVector Linear = bMoving ? M->GetPhysicsLinearVelocity() : FVector::ZeroVector;
		const FVector Angular = bMoving ? M->GetPhysicsAngularVelocityInDegrees() : FVector::ZeroVector;
		const double SetStart = FPlatformTime::Seconds();
		M->SetMesh(MoveTemp(Piece.Mesh));
		const double BodyStart = FPlatformTime::Seconds();
		SetMs += (BodyStart - SetStart) * 1000.0;
		FKAggregateGeom Shapes;
		for (const TArray<FVector>& Points : Piece.Hulls)
		{
			FKConvexElem Hull;
			Hull.VertexData = Points;
			Hull.UpdateElemBox();
			Shapes.ConvexElems.Add(MoveTemp(Hull));
		}
		M->SetSimpleCollisionShapes(Shapes, false);
		M->UpdateCollision(false);
		BodyMs += (FPlatformTime::Seconds() - BodyStart) * 1000.0;
		if (bMoving && M->IsSimulatingPhysics())
		{
			M->SetPhysicsLinearVelocity(Linear);
			M->SetPhysicsAngularVelocityInDegrees(Angular);
		}
		MeshKeys[Id] = PendingKeys.IsValidIndex(I) ? PendingKeys[I] : FString();
	}
	const double PlaceStart = FPlatformTime::Seconds();
	PlacePieces();   // bodies, what shows, and materials
	const double PlacedMs = (FPlatformTime::Seconds() - PlaceStart) * 1000.0;
	for (const FSlicePieceMesh& Piece : Built)
	{
		UDynamicMeshComponent* M = MeshOf(Piece.PieceId);
		const bool bMoves = M && M->IsSimulatingPhysics();
		const int32* Parent = CameFrom.Find(Piece.PieceId);
		const UDynamicMeshComponent* Of = Parent ? MeshOf(*Parent) : nullptr;
		if (bMoves && Of && Of->IsSimulatingPhysics())   // it was part of that piece until now, so it moves as that one does
		{
			M->SetPhysicsLinearVelocity(Of->GetPhysicsLinearVelocityAtPoint(M->GetCenterOfMass()));
			M->SetPhysicsAngularVelocityInDegrees(Of->GetPhysicsAngularVelocityInDegrees());
		}
		const FVector* Speed = Push.Find(Piece.PieceId);
		// A change of speed, whatever its mass, along the block's axes as the piece lies now.
		if (Speed && bMoves) M->AddImpulse(M->GetComponentTransform().TransformVectorNoScale(*Speed), NAME_None, true);
		Push.Remove(Piece.PieceId);
	}
	const double Now = FPlatformTime::Seconds();
	UE_LOG(LogSliceSim, Log, TEXT("Meshes: %d pieces in %.0f ms (slowest piece: grid and surface %.0f ms, simplify and normals %.0f ms, collision %.0f ms), %d triangles, %d convex parts of up to %d points; placing them %.0f ms (meshes %.0f, collision %.0f, bodies and materials %.0f); to close the surfaces: grids grown %d times, %d triangles on their own vertices, %d thin nodes dropped, %d nodes of feathered rim%s"),
		Built.Num(), (Arrived - MeshStart) * 1000.0, March, Simplify, Collide, Triangles, Hulls, HullPoints, (Now - Arrived) * 1000.0, SetMs, BodyMs, PlacedMs, Grown, Patched, Trimmed, Blunted,
		OpenEdges >= 0 ? *FString::Printf(TEXT(", %d open edges"), OpenEdges) : TEXT(""));
	if (bRefining)
	{
		bRefining = false;
		const bool bLatest = Sim.Ops().Num() && Sim.Ops().Last() == RefinedOp;
		Say(bLatest ? LastResult + FString::Printf(TEXT(" The full break followed %.1f seconds later."), Now - ToolStart - RefineSeconds)
			: Status + TEXT(" The full break of the blow before is in too."));
		RefinedOp.Reset();
	}
	if (!PendingMessage.IsEmpty())
	{
		RefineSeconds = Now - ToolStart;
		LastResult = PendingMessage + FString::Printf(TEXT(" %.1f seconds (networks %.1f, meshes %.1f)."), Now - ToolStart, NetworkSeconds, Now - MeshStart);
		Say(LastResult + (ToRefine.Num() ? TEXT(" Working out the full break...") : TEXT("")));
		PendingMessage.Empty();
	}
}

void ASliceBlockActor::SetBody(UDynamicMeshComponent* M, bool bSimulate)
{
	if (bSimulate && M->GetSimpleCollisionShapes().ConvexElems.Num() > 0)
	{
		if (M->GetCollisionEnabled() != ECollisionEnabled::QueryAndPhysics) M->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
		if (!M->IsSimulatingPhysics()) M->SetSimulatePhysics(true);
	}
	else if (M->IsSimulatingPhysics())
	{
		M->SetSimulatePhysics(false);
	}
}

void ASliceBlockActor::PlacePieces()
{
	if (!bReady) return;
	const FSliceLayout& L = Sim.CachedLayout();
	const double S = Scale();
	for (int32 I = 0; I < Meshes.Num(); ++I)
	{
		UDynamicMeshComponent* M = Meshes[I];
		if (!M) continue;
		const bool bAlive = L.Pieces.IsValidIndex(I) && !L.Pieces[I].bGone;
		const bool bShow = bAlive && (!Focus.Num() || Focus.Contains(I));
		M->SetVisibility(bShow);
		// Only on a change: a dynamic mesh's SetMaterial makes its render data again (all its triangles) every time.
		UMaterialInterface* Look = I == Picked && PickedMaterial ? PickedMaterial.Get() : (I == Highlight && HoverMaterial ? HoverMaterial.Get() : Material.Get());
		if (M->GetMaterial(0) != Look) M->SetMaterial(0, Look);
		if (bPhysics)   // the physics moves them; a piece kept out of view by a zoom still holds up the others
		{
			SetBody(M, bAlive);
			if (!bAlive && M->GetCollisionEnabled() != ECollisionEnabled::NoCollision) M->SetCollisionEnabled(ECollisionEnabled::NoCollision);
			continue;
		}
		SetBody(M, false);
		if (M->GetAttachParent() != RootComponent) M->AttachToComponent(RootComponent, FAttachmentTransformRules::KeepWorldTransform);
		const ECollisionEnabled::Type Want = bShow ? ECollisionEnabled::QueryOnly : ECollisionEnabled::NoCollision;
		if (M->GetCollisionEnabled() != Want) M->SetCollisionEnabled(Want);
		if (!bShow) continue;
		FSliceRot R;
		FVector3d Move;
		Sim.PieceMotion(L.Pieces[I], Open, R, Move, false);   // they slide apart without turning, so rough faces stay clear
		// In Unreal's axes the rotation is P R P, P swapping y and z; FMatrix takes row vectors, so M[i][j] = Rue[j][i].
		const int32 Axis[3] = { 0, 2, 1 };
		FMatrix Mx = FMatrix::Identity;
		for (int32 A = 0; A < 3; ++A)
			for (int32 B = 0; B < 3; ++B) Mx.M[B][A] = R.R[Axis[A]][Axis[B]];
		Mx.SetOrigin(FVector(SliceMesher::ToUnreal(Move, S)));
		M->SetRelativeTransform(FTransform(Mx));
	}
}

// After an operation: where each of its new pieces starts and which way it goes (with physics), and a zoom that
// showed the piece it broke shows its pieces too.
void ASliceBlockActor::NoteNewPieces()
{
	const FSliceLayout& L = Sim.Layout();
	const int32 O = Sim.Ops().Num() - 1;
	if (O < 0) return;
	const FSliceOp& Op = *Sim.Ops()[O];
	const bool bFocused = Focus.Contains(Op.Target);
	for (const FSlicePiece& P : L.Pieces)
	{
		int32 Of = -1, Part = 0;
		if (P.bGone || !Sim.MadeBy(P, Of, Part) || Of != O) continue;
		if (bFocused) Focus.Add(P.Id);
		if (!bPhysics) continue;
		if (P.Id != Op.Target) StartFrom.Add(P.Id, Op.Target);
		FVector3d Way = FVector3d::ZeroVector;
		if (Op.Tool == ESliceTool::Saw && Op.Cut.IsValid()) Way = Op.Cut->N * (Part ? 1.0 : -1.0);
		else if (Op.Tool == ESliceTool::Chip) Way = Part ? -Op.Inward : FVector3d::ZeroVector;
		else if (Op.Away.IsValidIndex(Part)) Way = Op.Away[Part];
		if (!Way.IsNearlyZero()) Push.Add(P.Id, FVector(SliceMesher::ToUnreal(Way.GetSafeNormal(), 1.0)) * PushApart);
	}
}

// ---- coarse breaks made full ------------------------------------------------------------------------------

void ASliceBlockActor::StartRefine()
{
	while (ToRefine.Num() && !Sim.Ops().Contains(ToRefine[0])) ToRefine.RemoveAt(0);   // undone since
	if (!ToRefine.Num()) return;
	FSliceRefined Job;
	Job.Op = ToRefine[0];
	ToRefine.RemoveAt(0);
	for (const FSliceSurfaceRef& G : Job.Op->Cracks) if (G->Refine.IsValid()) Job.Surfaces.Add(G);
	if (!Job.Surfaces.Num() || !Fracture.IsValid()) return;
	const FSliceSim* S = &Sim;
	const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Net = Fracture;
	PendingRefine = Async(EAsyncExecution::Thread, [S, Net, Job = MoveTemp(Job)]() mutable
	{
		// Reads only the surfaces' own coarse records, which stay as they are until this is put in.
		const double Start = FPlatformTime::Seconds();
		const int32 N = Job.Surfaces.Num();
		Job.Data.SetNum(N);
		Job.Range.Init(0.0, N);
		Job.bDone.Init(false, N);
		TArray<FSliceNetTimes> Spent;
		TArray<FString> Notes;
		Spent.SetNum(N);
		Notes.SetNum(N);
		ParallelFor(N, [&](int32 K) { Job.bDone[K] = S->Refined(*Job.Surfaces[K], *Net, Job.Data[K], Job.Range[K], Spent[K], Notes[K]); }, EParallelForFlags::BackgroundPriority);
		for (int32 K = 0; K < N; ++K)
		{
			Job.Times.Add(Spent[K]);
			if (!Notes[K].IsEmpty()) Job.Note = Notes[K];
		}
		Job.Seconds = FPlatformTime::Seconds() - Start;
		return MoveTemp(Job);
	});
}

void ASliceBlockActor::ApplyRefine(FSliceRefined&& Done)
{
	if (!Sim.Ops().Contains(Done.Op)) return;   // undone, or a new block
	int32 Put = 0;
	for (int32 K = 0; K < Done.Surfaces.Num(); ++K)
	{
		FSliceSurface& G = *Done.Surfaces[K];
		G.Refine.Reset();   // when it failed the coarse break stays, meshed finely like the rest
		++G.Version;
		if (!Done.bDone[K]) continue;
		G.Data = MoveTemp(Done.Data[K]);
		G.Range = Done.Range[K];
		++Put;
	}
	UE_LOG(LogSliceSim, Log, TEXT("Refined: %d of %d breaks in full in %.0f ms: %s%s%s"), Put, Done.Surfaces.Num(), Done.Seconds * 1000.0,
		*Done.Times.ToString(), Done.Note.IsEmpty() ? TEXT("") : TEXT("; "), *Done.Note);
	Sim.Refresh();
	bRefining = true;
	RefinedOp = Done.Op;
	Remesh();
	if (!PendingMeshes.IsValid()) { bRefining = false; RefinedOp.Reset(); }
}

void ASliceBlockActor::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (!bReady) return;
	const double TickStart = FPlatformTime::Seconds();
	if (Passing.IsValid()) BlockPeopleAgain();
	// The block's toughness goes in when nothing reads the sim.
	if (PendingToughness.IsValid() && PendingToughness.IsReady() && !PendingStrike.IsValid() && !PendingMeshes.IsValid() && !PendingRefine.IsValid())
	{
		const TSharedPtr<const FSliceToughness, ESPMode::ThreadSafe> T = PendingToughness.Consume();
		PendingToughness.Reset();
		if (T.IsValid())
		{
			Sim.SetToughness(T);
			UE_LOG(LogSliceSim, Log, TEXT("Toughness of the block: %d x %d x %d points in %.0f ms."), T->Size.X, T->Size.Y, T->Size.Z, T->Seconds * 1000.0);
		}
	}
	if (PendingStrike.IsValid() && PendingStrike.IsReady())
	{
		FSliceStrikeResult Result = PendingStrike.Consume();
		PendingStrike.Reset();
		NetworkSeconds = Result.Seconds;
		UE_LOG(LogSliceSim, Log, TEXT("Networks: %.0f ms in all: %s"), Result.Seconds * 1000.0, *Result.Times);
		LastFollowed = -1.0f;
		if (Result.bBroke && Result.Op.IsValid())
		{
			// With scored lines near the blow: did its cracks run along them?  Asked before the blow is in the record.
			int32 Near = 0;
			const double Along = Result.Op->Tool == ESliceTool::Hammer ? Sim.ScoreFollowed(*Result.Op, Near) : 0.0;
			if (Near >= 8)
			{
				LastFollowed = (float)Along;
				UE_LOG(LogSliceSim, Log, TEXT("Score: the cracks ran along %.0f%% of the scored line near the blow (%d points of it)."), Along * 100.0, Near);
				FVector3d OnLine;
				if (Sim.NearestScore(Result.Op->Point, 12.0, OnLine, Result.Op->Target))   // said only of a blow that was aimed at a line
				{
					Result.Message += Along >= 0.6 ? TEXT(" It followed the scored line.") : Along >= 0.3 ? TEXT(" It followed part of the scored line.")
						: TEXT(" It did not follow the scored line.");
				}
			}
			Result.Op->Grow = bPhysics ? 1.0 : 0.0;   // with physics the pieces come apart by themselves
			Sim.Commit(Result.Op);
			if (Result.Op->Cracks.ContainsByPredicate([](const FSliceSurfaceRef& G) { return G->Refine.IsValid(); })) ToRefine.Add(Result.Op);
			if (!bPhysics) Growing = Result.Op;
			else if (Result.Op->Tool == ESliceTool::Chip) FallingChips.Emplace(Result.Op, -1.0);   // its clock starts once it is made
			NoteNewPieces();
			PendingMessage = Result.Message;
			Say(Result.Message + TEXT(" Making the pieces..."));
			Remesh();
		}
		else
		{
			Say(Result.Message);
		}
	}
	if (PendingMeshes.IsValid() && PendingMeshes.IsReady())
	{
		TArray<FSlicePieceMesh> Built = PendingMeshes.Consume();
		PendingMeshes.Reset();
		ApplyMeshes(MoveTemp(Built));
		if (bRemesh) Remesh();
	}
	// The full breaks: worked out while the coarse pieces are already there, put in when nothing else reads the sim.
	if (PendingRefine.IsValid() && PendingRefine.IsReady() && !PendingStrike.IsValid() && !PendingMeshes.IsValid() && !Growing.IsValid())
	{
		FSliceRefined Done = PendingRefine.Consume();
		PendingRefine.Reset();
		ApplyRefine(MoveTemp(Done));
	}
	if (ScoreWaiting.IsSet() && !IsBusy())
	{
		const TArray<FSliceScorePoint> Line = MoveTemp(ScoreWaiting.GetValue());
		ScoreWaiting.Reset();
		ScoreNow(Line);
	}
	if (Queued.IsSet() && !IsBusy())
	{
		const FQueuedTool Q = Queued.GetValue();
		Queued.Reset();
		const double Was = Power;
		Power = Q.Power;
		UseTool(Q.Tool, Q.Origin, Q.Direction);
		Power = Was;
	}
	if (!PendingRefine.IsValid() && ToRefine.Num() && !PendingStrike.IsValid() && !PendingMeshes.IsValid()) StartRefine();
	if (Growing.IsValid())
	{
		Growing->Grow = FMath::Min(1.0, Growing->Grow + DeltaSeconds / 0.6);
		if (Growing->Grow >= 1.0 && !PendingMeshes.IsValid())   // the layout is remade below: not while a build reads it
		{
			if (Growing->Tool == ESliceTool::Chip && bChipsDeleteThemselves && !bPhysics)   // the chip falls away
			{
				Growing->bOff = true;
				ChipsWentOff();
			}
			Growing.Reset();
		}
	}
	DropFallenChips();
	const double PlaceStart = FPlatformTime::Seconds();
	PlacePieces();
	const double Now = FPlatformTime::Seconds();
	PlaceMs += (Now - PlaceStart) * 1000.0;
	TickMs += (Now - TickStart) * 1000.0;
	if (++Frames == 120)
	{
		UE_LOG(LogSliceSim, Verbose, TEXT("Frames: %.1f ms a frame in this actor's tick (placing pieces %.1f), picking %.1f ms (%d picks)"),
			TickMs / Frames, PlaceMs / Frames, Picks ? PickMs / Picks : 0.0, Picks);
		Frames = Picks = 0;
		PickMs = PlaceMs = TickMs = 0.0;
	}
}

// ---- tools -----------------------------------------------------------------------------------------------

// A piece still opening counts too: when a chip has fallen the layout is made again, which must not happen while a
// strike or a mesh build reads it on another thread.
bool ASliceBlockActor::IsBusy() const { return PendingStrike.IsValid() || PendingMeshes.IsValid() || Growing.IsValid(); }

bool ASliceBlockActor::IsWorking() const
{
	return IsBusy() || PendingToughness.IsValid() || PendingRefine.IsValid() || ToRefine.Num() > 0;
}

// The ray in the frame of the piece's mesh, wherever the piece has moved or fallen to, is the ray in the sim's frame.
bool ASliceBlockActor::PieceRay(const FSlicePiece& Piece, const FVector& Origin, const FVector& Direction, FSliceHit& Out) const
{
	const UDynamicMeshComponent* M = MeshOf(Piece.Id);
	if (!M || !M->IsVisible()) return false;
	const double S = Scale();
	const FTransform& T = M->GetComponentTransform();
	const FVector3d Ro = SliceMesher::ToBlock(FVector3d(T.InverseTransformPosition(Origin)), S);
	const FVector3d Rd = SliceMesher::ToBlock(FVector3d(T.InverseTransformVector(Direction)), S);
	return Sim.Trace(Piece, Ro, Rd.GetSafeNormal(), Out);
}

bool ASliceBlockActor::BestHit(const FVector& Origin, const FVector& Direction, FSliceHit& Out)
{
	const FSliceLayout& L = Sim.Layout();
	bool bAny = false;
	for (const FSlicePiece& P : L.Pieces)
	{
		FSliceHit H;
		if (P.bGone || !PieceRay(P, Origin, Direction, H)) continue;
		if (!bAny || H.T < Out.T) { Out = H; bAny = true; }
	}
	return bAny;
}

int32 ASliceBlockActor::PickPiece(FVector Origin, FVector Direction)
{
	if (!bReady) return -1;
	const double Start = FPlatformTime::Seconds();
	FSliceHit Hit;
	const int32 Piece = BestHit(Origin, Direction, Hit) ? Hit.Piece : -1;
	PickMs += (FPlatformTime::Seconds() - Start) * 1000.0;
	++Picks;
	return Piece;
}

FVector ASliceBlockActor::ToWorld(int32 Piece, const FVector3d& InBlock) const
{
	const FVector Local(SliceMesher::ToUnreal(InBlock, Scale()));
	const UDynamicMeshComponent* M = MeshOf(Piece);
	return M ? M->GetComponentTransform().TransformPosition(Local) : GetActorTransform().TransformPosition(Local);
}

bool ASliceBlockActor::HitAt(FVector Origin, FVector Direction, FVector& OutPoint, double& OutDistance, int32& OutPiece)
{
	FSliceHit Hit;
	if (!bReady || !BestHit(Origin, Direction, Hit)) return false;
	OutPoint = ToWorld(Hit.Piece, Hit.Point);
	OutDistance = FVector::Distance(Origin, OutPoint);
	OutPiece = Hit.Piece;
	return true;
}

bool ASliceBlockActor::GetTraceEnd(FVector& OutPoint, bool& bOutJoined) const
{
	if (!bTracing || !Tracing.Num()) return false;
	OutPoint = ToWorld(TracePiece, Tracing.Last().Point);
	bOutJoined = Tracing.Last().bJoined;
	return true;
}

void ASliceBlockActor::SetHighlight(int32 Piece) { Highlight = Piece; }

void ASliceBlockActor::SetPicked(int32 Piece) { Picked = Piece; }

int32 ASliceBlockActor::NumPieces()
{
	if (!bReady) return 0;
	int32 N = 0;
	for (const FSlicePiece& P : Sim.Layout().Pieces) N += P.bGone ? 0 : 1;
	return N;
}

float ASliceBlockActor::PieceShare(int32 Piece)
{
	if (!bReady) return 0.0f;
	const FSliceLayout& L = Sim.Layout();
	return L.Pieces.IsValidIndex(Piece) ? (float)Sim.ShareOf(L.Pieces[Piece]) : 0.0f;
}

bool ASliceBlockActor::DeletePiece(int32 Piece)
{
	if (!bReady) return false;
	if (IsBusy()) { Say(TEXT("Still working on the last one.")); return false; }
	const FSliceLayout& L = Sim.Layout();
	if (!L.Pieces.IsValidIndex(Piece) || L.Pieces[Piece].bGone) { Say(TEXT("Pick a piece first.")); return false; }
	if (NumPieces() < 2) { Say(TEXT("That is the last piece. A new block starts again.")); return false; }
	Sim.Delete(Piece);
	if (Picked == Piece) Picked = -1;
	if (Highlight == Piece) Highlight = -1;
	Focus.Remove(Piece);
	Remesh();
	Say(FString::Printf(TEXT("Piece %d is gone. Undo brings it back."), Piece));
	return true;
}

void ASliceBlockActor::SetFocus(int32 Piece)
{
	Focus.Reset();
	if (Piece >= 0) Focus.Add(Piece);
}

FVector ASliceBlockActor::GetViewCenter(float& OutRadius) const
{
	FBox Box(ForceInit);
	for (const int32 Id : Focus)
	{
		const UDynamicMeshComponent* M = MeshOf(Id);
		if (M && M->IsVisible()) Box += M->Bounds.GetBox();
	}
	if (!Box.IsValid)
	{
		OutRadius = (float)GetStoneExtent().Size();
		return GetActorLocation();
	}
	OutRadius = (float)Box.GetExtent().Size();
	return Box.GetCenter();
}

bool ASliceBlockActor::UseTool(ESliceDemoTool Tool, FVector Origin, FVector Direction)
{
	if (!bReady) return false;
	if (IsBusy())   // run it as soon as the last one is in, with the strength it was given
	{
		Queued = FQueuedTool{ Tool, Origin, Direction, Power };
		return true;
	}
	FSliceHit Hit;
	if (!BestHit(Origin, Direction, Hit))
	{
		if (Tool == ESliceDemoTool::Pick) SetPicked(-1);
		else Say(TEXT("That missed the block."));
		return false;
	}
	ToolStart = FPlatformTime::Seconds();
	NetworkSeconds = 0.0;
	switch (Tool)
	{
	case ESliceDemoTool::Pick:
		SetPicked(Hit.Piece == Picked ? -1 : Hit.Piece);
		return true;
	case ESliceDemoTool::Delete:
		return DeletePiece(Hit.Piece);
	case ESliceDemoTool::Trace:
		Say(TEXT("Hold the button down and draw a line across the block."));
		return false;
	case ESliceDemoTool::Saw:
		if (Sim.Room() < 1) { Say(TEXT("That is as many pieces as the sim keeps.")); return false; }
		Sim.SawNext(Hit.Piece);
		NoteNewPieces();
		PendingMessage = TEXT("Sawn.");
		Remesh();
		return true;
	default:
		break;
	}
	if (!Cracks.IsLoaded()) { Say(TEXT("The crack network is not loaded.")); return false; }
	const bool bChisel = Tool == ESliceDemoTool::Chisel;
	if (!bChisel && ScoreSeatVoxels > 0.0)   // a blow right beside a scored line lands on it, as a point seats in a groove
	{
		FVector3d On;
		FSliceHit Seated;
		if (Sim.NearestScore(Hit.Point, ScoreSeatVoxels, On, Hit.Piece)
			&& Sim.Trace(Sim.Layout().Pieces[Hit.Piece], On - Hit.Ray * (8.0 * Sim.Vox()), Hit.Ray, Seated)
			&& (Seated.Point - On).Length() < 3.0 * Sim.Vox())
		{
			Hit = Seated;
		}
	}
	if (!bChisel) Sim.PointsIn(Hit.Piece);   // the hammer's blow reads the piece's points; the chisel does not
	const FSliceSim* S = &Sim;
	const FSliceCrackNet* Net = &Cracks;
	const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Break = Fracture;
	const double Strength = Power, Polish = PolishSteps;
	const int32 Preview = PreviewPixels;
	PendingStrike = Async(EAsyncExecution::Thread, [S, Net, Break, Hit, Strength, Polish, Preview, bChisel]()
	{
		return bChisel ? S->Chisel(Hit.Piece, Hit.Point, Hit.Inward, Hit.Ray, Strength * 0.6, Net, Break.Get(), Polish)
			: S->Strike(Hit.Piece, Hit.Point, Hit.Inward, Hit.Ray, Strength, *Net, Break.Get(), Polish, Preview);
	});
	Say(bChisel ? TEXT("Chiselling...") : TEXT("Working out the cracks..."));
	return true;
}

// ---- carrying a piece -------------------------------------------------------------------------------------

// A carried piece goes most of the way to where it is wanted in a tenth of a second (18 e-folds a second), at
// no more than 12 m a second; its turning dies down likewise; and it is kept this far clear of the ground.
static constexpr double CarryRate = 18.0, CarrySpeed = 1200.0, CarryCalm = 12.0, CarryGap = 0.5;

bool ASliceBlockActor::BeginDrag(FVector Origin, FVector Direction)
{
	EndDrag();
	FSliceHit Hit;
	if (!bReady || !bPhysics || IsBusy() || !BestHit(Origin, Direction, Hit)) return false;
	UDynamicMeshComponent* M = MeshOf(Hit.Piece);
	if (!M || !M->IsSimulatingPhysics()) return false;
	const FVector At = ToWorld(Hit.Piece, Hit.Point);
	Dragged = Hit.Piece;
	DragFar = FMath::Max(100.0, FVector::Distance(Origin, At));   // not into the person who carries it
	DragHold = M->GetCenterOfMass() - At;   // the body's middle: the mesh's own origin is the block's, far from a piece
	return true;
}

void ASliceBlockActor::DragTo(FVector Origin, FVector Direction, FVector Along)
{
	UDynamicMeshComponent* M = MeshOf(Dragged);
	UWorld* World = GetWorld();
	if (!M || !World || !M->IsSimulatingPhysics())
	{
		EndDrag();
		return;
	}
	if (!bDragHeld)
	{
		// In the hand gravity does not pull on the piece.  With gravity it stayed on the ground and was dragged
		// along it, held back by the ground's friction: in a turn of the head it trailed the crosshair by up to
		// 28 degrees.  And the person passes through it, so that it cannot press on them, nor their steps on it.
		bDragHeld = true;
		if (Passing.Get() == M) Passing.Reset();
		M->SetEnableGravity(false);
		M->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
	}
	const FVector Middle = M->GetCenterOfMass();
	FVector Want = Origin + Direction.GetSafeNormal() * DragFar + DragHold;

	// Not into the ground: driven into it every frame the piece rattles.  Its lowest point, as it is turned now,
	// is wanted just clear of the ground under the place.
	double Lowest = M->Bounds.Origin.Z - M->Bounds.BoxExtent.Z;
	const FKAggregateGeom& Shapes = M->GetSimpleCollisionShapes();
	if (Shapes.ConvexElems.Num())
	{
		Lowest = TNumericLimits<double>::Max();
		const FTransform Placed = M->GetComponentTransform();
		for (const FKConvexElem& C : Shapes.ConvexElems)
		{
			const FTransform T = C.GetTransform() * Placed;
			for (const FVector& P : C.VertexData) Lowest = FMath::Min(Lowest, T.TransformPosition(P).Z);
		}
	}
	FHitResult Under;
	const double Top = FMath::Max3(Origin.Z, Want.Z, Middle.Z) + 10.0;
	if (World->LineTraceSingleByObjectType(Under, FVector(Want.X, Want.Y, Top), FVector(Want.X, Want.Y, Top - 100000.0),
		FCollisionObjectQueryParams(ECC_WorldStatic), FCollisionQueryParams(SCENE_QUERY_STAT(SliceCarry), false)))
	{
		Want.Z = FMath::Max(Want.Z, Under.ImpactPoint.Z + (Middle.Z - Lowest) + CarryGap);
	}

	// A speed that takes it a set share of the way there in this frame, however long the frame is, so that a long
	// frame cannot throw it past the place.  Without substepping, physics steps no further in a frame than its
	// longest step (a thirtieth of a second by default, which is shorter than a frame at 25 frames a second), so
	// the speed is worked out for the step it will take.  A speed that would overshoot, should the whole frame be
	// stepped after all, is not asked for.  The body keeps its collisions: it pushes other pieces aside.
	const double Dt = FMath::Clamp((double)World->GetDeltaSeconds(), 0.002, 0.25);
	const UPhysicsSettings* Physics = UPhysicsSettings::Get();
	const double Step = Physics && !Physics->bSubstepping ? FMath::Min(Dt, (double)Physics->MaxPhysicsDeltaTime) : Dt;
	const double Share = 1.0 - FMath::Exp(-CarryRate * Dt);
	const FVector Speed = ((Want - Middle) * FMath::Min(Share / Step, 1.0 / Dt)).GetClampedToMaxSize(CarrySpeed)
		+ Along * FMath::Min(Dt / Step, 2.0);
	M->WakeAllRigidBodies();
	M->SetPhysicsLinearVelocity(Speed);
	M->SetPhysicsAngularVelocityInDegrees(M->GetPhysicsAngularVelocityInDegrees() * FMath::Exp(-CarryCalm * Dt));
}

void ASliceBlockActor::EndDrag()
{
	UDynamicMeshComponent* M = MeshOf(Dragged);
	Dragged = -1;
	if (M && bDragHeld)
	{
		M->SetEnableGravity(true);
		if (M->IsSimulatingPhysics()) M->SetPhysicsLinearVelocity(M->GetPhysicsLinearVelocity().GetClampedToMaxSize(300.0));   // let go, not thrown
		if (UDynamicMeshComponent* Before = Passing.Get()) Before->SetCollisionResponseToChannel(ECC_Pawn, ECR_Block);
		Passing = M;
		BlockPeopleAgain();
	}
	bDragHeld = false;
}

// A piece let go where a person stands would push them out of it, and down through the floor as easily as to the
// side.  It goes on letting people through until none stands in it.
void ASliceBlockActor::BlockPeopleAgain()
{
	UDynamicMeshComponent* M = Passing.Get();
	if (!M) return;
	if (UWorld* World = GetWorld())
	{
		for (FConstPlayerControllerIterator It = World->GetPlayerControllerIterator(); It; ++It)
		{
			const APawn* Person = It->IsValid() ? (*It)->GetPawn() : nullptr;
			const UPrimitiveComponent* Body = Person ? Cast<UPrimitiveComponent>(Person->GetRootComponent()) : nullptr;
			if (Body && Body->GetCollisionObjectType() == ECC_Pawn && M->IsSimulatingPhysics()
				&& M->OverlapComponent(Body->GetComponentLocation(), Body->GetComponentQuat(), Body->GetCollisionShape())) return;
		}
	}
	M->SetCollisionResponseToChannel(ECC_Pawn, ECR_Block);
	Passing.Reset();
}

// ---- scored lines ----------------------------------------------------------------------------------------

void ASliceBlockActor::BeginTrace()
{
	Tracing.Reset();
	bTracing = bReady;
	bTraceBroken = false;
	TracePiece = -1;
}

void ASliceBlockActor::CancelTrace()
{
	Tracing.Reset();
	bTracing = false;
}

bool ASliceBlockActor::TraceTo(FVector Origin, FVector Direction)
{
	if (!bReady || !bTracing) return false;
	FSliceHit Hit;
	if (!BestHit(Origin, Direction, Hit))
	{
		bTraceBroken = true;
		return false;
	}
	FSliceScorePoint P;
	P.Point = Hit.Point;
	P.Inward = Hit.Inward.GetSafeNormal();
	P.Piece = Hit.Piece;
	if (Tracing.Num() && !bTraceBroken)
	{
		// The line runs on over the same piece, and over to a piece that still lies against it.
		const double Step = (P.Point - Tracing.Last().Point).Length() / Sim.Vox();
		if (Step < 0.5) return true;   // the hand has hardly moved
		P.bJoined = Step < (Hit.Piece == TracePiece ? 48.0 : 6.0);
	}
	Tracing.Add(P);
	TracePiece = Hit.Piece;
	bTraceBroken = false;
	return true;
}

bool ASliceBlockActor::EndTrace()
{
	if (!bTracing) return false;
	const TArray<FSliceScorePoint> Line = MoveTemp(Tracing);
	CancelTrace();
	double Length = 0.0;
	for (int32 I = 1; I < Line.Num(); ++I) if (Line[I].bJoined) Length += (Line[I].Point - Line[I - 1].Point).Length() / Sim.Vox();
	if (Length < 4.0)
	{
		Say(TEXT("Hold the button down and draw a line across the block."));
		return false;
	}
	if (IsBusy())   // a blow may be reading the block's voxels: score it as soon as the last tool is in
	{
		ScoreWaiting = Line;
		return true;
	}
	return ScoreNow(Line);
}

bool ASliceBlockActor::ScoreNow(const TArray<FSliceScorePoint>& Line)
{
	const double Start = FPlatformTime::Seconds();
	double Dark = 0.2;
	if (Cracks.DarkEnd(Sim.GetBlock().Name, Dark)) Dark *= 0.6;   // darker than the darkest veins, so it shows on any stone
	const FSliceOpRef Op = Sim.Score(Line, ScoreHalfWidth, ScoreDepth, Dark);
	if (!Op.IsValid())
	{
		Say(TEXT("There was nothing there to score."));
		return false;
	}
	UpdateVolume(Op->ScoreMin, Op->ScoreMax);
	double Length = 0.0;
	for (int32 I = 1; I < Line.Num(); ++I) if (Line[I].bJoined) Length += (Line[I].Point - Line[I - 1].Point).Length() / Sim.Vox();
	const FIntVector Box = Op->ScoreMax - Op->ScoreMin;
	UE_LOG(LogSliceSim, Log, TEXT("Scored: a line of %.0f voxels, %.1f wide and %.0f deep: %d voxels changed in a box of %d x %d x %d, in %.1f ms."),
		Length, 2.0 * ScoreHalfWidth, ScoreDepth, Op->Scored.Num(), Box.X, Box.Y, Box.Z, (FPlatformTime::Seconds() - Start) * 1000.0);
	Say(TEXT("Scored. Hit the line with the hammer and the split tends to run along it. A tap is enough."));
	return true;
}

int32 ASliceBlockActor::NumScores() const
{
	int32 N = 0;
	for (const FSliceOpRef& Op : Sim.Ops()) N += Op->Tool == ESliceTool::Score ? 1 : 0;
	return N;
}

void ASliceBlockActor::SawBiggest()
{
	if (!bReady || IsBusy()) return;
	ToolStart = FPlatformTime::Seconds();
	NetworkSeconds = 0.0;
	Sim.SawNext(-1);
	NoteNewPieces();
	PendingMessage = TEXT("Sawn.");
	Remesh();
}

void ASliceBlockActor::UndoLast()
{
	if (!bReady || IsBusy()) return;
	const FSliceOpRef Last = Sim.Ops().Num() ? Sim.Ops().Last() : FSliceOpRef();
	if (!Sim.Undo()) return;
	if (Last.IsValid() && Last->Tool == ESliceTool::Score)   // a scored line: the pieces are as they were
	{
		UpdateVolume(Last->ScoreMin, Last->ScoreMax);
		Say(TEXT("Undone: that scored line is gone."));
		return;
	}
	// The pieces of the undone operation are gone, and the next operation uses their numbers again.  A mesh is
	// recognised by the addresses of its piece's surfaces, which a new surface can get again, so nothing of
	// theirs is kept: a later piece of the same number would be shown with the old one's mesh.
	for (int32 Id = Sim.Layout().Pieces.Num(); Id < Meshes.Num(); ++Id) DropPiece(Id);
	Remesh();
	ForgetGonePieces();
	Say(TEXT("Undone."));
}

void ASliceBlockActor::ForgetGonePieces()
{
	const FSliceLayout& L = Sim.Layout();
	auto Gone = [&L](int32 Id) { return !L.Pieces.IsValidIndex(Id) || L.Pieces[Id].bGone; };
	if (Gone(Picked)) Picked = -1;
	if (Gone(Highlight)) Highlight = -1;
	if (Gone(Dragged)) EndDrag();
	for (auto It = Focus.CreateIterator(); It; ++It) if (Gone(*It)) It.RemoveCurrent();
}

// With physics a chip falls for ChipSeconds and then deletes itself, as it does without physics once it has come
// out of the face.  Its chisel cut stays in the record, marked off, so one undo brings back the chip and the cut.
// The layout is made again, so not while a strike or a mesh build reads it.  A chip's clock starts when no mesh
// build is left after its chisel, that is once its piece is there to see.
void ASliceBlockActor::DropFallenChips()
{
	if (!FallingChips.Num() || PendingStrike.IsValid() || PendingMeshes.IsValid() || Growing.IsValid()) return;
	const UWorld* World = GetWorld();
	const double Clock = World ? World->GetTimeSeconds() : FPlatformTime::Seconds();   // game time, as the fall
	bool bDropped = false;
	for (int32 I = FallingChips.Num() - 1; I >= 0; --I)
	{
		if (FallingChips[I].Value < 0.0) FallingChips[I].Value = Clock + ChipSeconds;
		if (FallingChips[I].Value > Clock) continue;
		const FSliceOpRef Op = FallingChips[I].Key;
		FallingChips.RemoveAt(I);
		if (!bChipsDeleteThemselves || Op->bOff || !Sim.Ops().Contains(Op)) continue;   // kept, or undone since
		Op->bOff = true;
		bDropped = true;
	}
	if (bDropped) ChipsWentOff();
}

// After chips were marked off: the layout without them, and their meshes and bodies given up.  A chip that is
// off never comes back under its number (undo takes its whole chisel cut out), so nothing of it is kept.
void ASliceBlockActor::ChipsWentOff()
{
	Sim.Refresh();
	for (const FSlicePiece& P : Sim.Layout().Pieces)
	{
		int32 Of = -1, Part = 0;
		if (P.bGone && Sim.MadeBy(P, Of, Part) && Part == 1 && Sim.Ops()[Of]->Tool == ESliceTool::Chip && Sim.Ops()[Of]->bOff) DropPiece(P.Id);
	}
	ForgetGonePieces();
	Remesh();
}

// Give up a piece's mesh and body, and what was kept to recognise or place it.
void ASliceBlockActor::DropPiece(int32 Id)
{
	if (Meshes.IsValidIndex(Id) && Meshes[Id])
	{
		Meshes[Id]->DestroyComponent();
		Meshes[Id] = nullptr;
	}
	if (MeshKeys.IsValidIndex(Id)) MeshKeys[Id].Reset();
	StartFrom.Remove(Id);
	Push.Remove(Id);
}

FString ASliceBlockActor::StatuePath() const
{
	return DataFolder() / TEXT("statue") / TEXT("statue.shape");
}

bool ASliceBlockActor::SetStatue(bool bOn)
{
	if (!bReady || IsBusy()) return false;
	if (bOn == Sim.HasForm()) return true;
	StartAgain(bOn ? 1 : 0, bOn ? TEXT("A statue, of the same stone.") : TEXT("A new block."));
	return bOn == Sim.HasForm();
}

void ASliceBlockActor::ResetBlock()
{
	if (!bReady || IsBusy()) return;
	StartAgain(-1, Sim.HasForm() ? TEXT("A new statue.") : TEXT("A new block."));
}

void ASliceBlockActor::StartAgain(int32 Statue, const FString& News)
{
	FIntVector Lo(MAX_int32, MAX_int32, MAX_int32), Hi(0, 0, 0);   // the voxels the scored lines changed
	for (const FSliceOpRef& Op : Sim.Ops())
	{
		if (Op->Tool != ESliceTool::Score || !Op->Scored.Num()) continue;
		Lo = FIntVector(FMath::Min(Lo.X, Op->ScoreMin.X), FMath::Min(Lo.Y, Op->ScoreMin.Y), FMath::Min(Lo.Z, Op->ScoreMin.Z));
		Hi = FIntVector(FMath::Max(Hi.X, Op->ScoreMax.X), FMath::Max(Hi.Y, Op->ScoreMax.Y), FMath::Max(Hi.Z, Op->ScoreMax.Z));
	}
	FString Trouble;
	if (Statue == 1)
	{
		// The file: "SSH1", the grid's size along x, y and z, how many voxels one count is, then a depth for every voxel.
		TArray<uint8> Bytes;
		int32 N[3] = { 0, 0, 0 };
		float Unit = 0.0f;
		if (FFileHelper::LoadFileToArray(Bytes, *StatuePath()) && Bytes.Num() > 20 && FMemory::Memcmp(Bytes.GetData(), "SSH1", 4) == 0)
		{
			FMemory::Memcpy(N, Bytes.GetData() + 4, 12);
			FMemory::Memcpy(&Unit, Bytes.GetData() + 16, 4);
		}
		TArray<int8> Depths;
		if (N[0] > 0 && N[1] > 0 && N[2] > 0 && (int64)N[0] * N[1] * N[2] == Bytes.Num() - 20)
		{
			Depths.SetNumUninitialized(Bytes.Num() - 20);
			FMemory::Memcpy(Depths.GetData(), Bytes.GetData() + 20, Depths.Num());
		}
		if (!Depths.Num()) Trouble = TEXT("There is no statue to start from: run scripts/make_statue_shape.py for this project.");
		else if (!Sim.SetForm(MoveTemp(Depths), FIntVector(N[0], N[1], N[2]), Unit)) Trouble = TEXT("The statue does not fit in this block.");
	}
	else if (Statue == 0)
	{
		Sim.ClearForm();
	}
	Sim.Reset();
	UpdateVolume(Lo, Hi);
	CancelTrace();
	ScoreWaiting.Reset();
	LastFollowed = -1.0f;
	FallingChips.Reset();
	EndDrag();
	Highlight = Picked = -1;
	Focus.Reset();
	StartFrom.Reset();
	Push.Reset();
	ToRefine.Reset();   // a refinement still running finds its blow gone and is dropped
	Queued.Reset();
	for (UDynamicMeshComponent* M : Meshes) if (M) M->DestroyComponent();   // the whole block starts again where it began
	Meshes.Reset();
	MeshKeys.Reset();
	ToolStart = FPlatformTime::Seconds();
	Remesh();
	Say(Trouble.IsEmpty() ? News : Trouble);
}

void ASliceBlockActor::SetOpen(double Amount) { Open = FMath::Clamp(Amount, 0.0, 100.0); }

void ASliceBlockActor::SetPhysics(bool bOn)
{
	if (bPhysics == bOn) return;
	if (IsBusy()) { Say(TEXT("Still working on the last one.")); return; }
	bPhysics = bOn;
	PlacePieces();
	Say(bOn ? TEXT("Gravity on: the pieces fall and knock into each other.") : TEXT("Gravity off: the pieces stand apart and hold still."));
}
