#include "InfiniteTextureGround.h"

#include "Async/Async.h"
#include "Camera/PlayerCameraManager.h"
#include "Containers/Queue.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "InfiniteTextureGenerator.h"
#include "InfiniteTextureJobs.h"
#include "InfiniteTextureLibrary.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/MaterialInterface.h"
#include "Misc/ScopeExit.h"
#include "ProceduralMeshComponent.h"

#if WITH_EDITOR
#include "Editor.h"
#include "LevelEditorViewport.h"
#endif

DEFINE_LOG_CATEGORY_STATIC(LogInfiniteTextureGround, Log, All);

using namespace InfiniteTexture;

static const FName TileTag(TEXT("InfiniteTextureTile"));

struct AInfiniteTextureGround::FResult
{
	uint32 Epoch = 0;
	FIntPoint Key;
	TSharedPtr<FMaps> Maps;
	FString Error;
};

struct AInfiniteTextureGround::FResultQueue
{
	TQueue<FResult, EQueueMode::Mpsc> Queue;
};

AInfiniteTextureGround::AInfiniteTextureGround()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickInterval = 0.0f;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	TileMaterial = TSoftObjectPtr<UMaterialInterface>(FSoftObjectPath(TEXT("/Game/InfiniteTexture/M_InfiniteTextureTile.M_InfiniteTextureTile")));
	Results = MakeShared<FResultQueue, ESPMode::ThreadSafe>();
}

TArray<FString> AInfiniteTextureGround::GetTextureOptions() const
{
	return UInfiniteTextureLibrary::GetTextureNames(Model);
}

void AInfiniteTextureGround::GetProgress(int32& Ready, int32& Total) const
{
	Ready = 0;
	Total = Tiles.Num();
	for (const TPair<FIntPoint, FInfiniteTextureTile>& T : Tiles) Ready += T.Value.bReady ? 1 : 0;
}

void AInfiniteTextureGround::SetTexture(const FString& NewTexture)
{
	if (NewTexture == Texture) return;
	Texture = NewTexture;
	Regenerate();
}

void AInfiniteTextureGround::Regenerate()
{
	ClearTiles();
	Generator.Reset();
	LoadedMaterial = nullptr;
	LastError.Reset();
	++Epoch;   // results still on their way are for the old settings: dropped when they arrive
}

void AInfiniteTextureGround::BeginPlay()
{
	Super::BeginPlay();
	Regenerate();
}

void AInfiniteTextureGround::EndPlay(const EEndPlayReason::Type Reason)
{
	ClearTiles();
	++Epoch;
	Super::EndPlay(Reason);
}

void AInfiniteTextureGround::Destroyed()
{
	ClearTiles();
	++Epoch;
	Super::Destroyed();
}

#if WITH_EDITOR
void AInfiniteTextureGround::PostEditChangeProperty(FPropertyChangedEvent& Event)
{
	Super::PostEditChangeProperty(Event);
	Regenerate();
}
#endif

void AInfiniteTextureGround::ClearTiles()
{
	for (TPair<FIntPoint, FInfiniteTextureTile>& T : Tiles)
	{
		if (T.Value.Mesh) T.Value.Mesh->DestroyComponent();
	}
	Tiles.Reset();
	// Tiles of an earlier session (a copy made for Play in Editor) are not in the map: find them by their tag.
	TArray<UProceduralMeshComponent*> Left;
	GetComponents(Left);
	for (UProceduralMeshComponent* M : Left)
	{
		if (M && M->ComponentHasTag(TileTag)) M->DestroyComponent();
	}
}

bool AInfiniteTextureGround::FocusPoint(FVector& Out) const
{
	const UWorld* World = GetWorld();
	if (!World) return false;
	if (World->IsGameWorld())
	{
		const APlayerController* PC = World->GetFirstPlayerController();
		if (PC && PC->PlayerCameraManager)
		{
			Out = PC->PlayerCameraManager->GetCameraLocation();
			return true;
		}
		Out = GetActorLocation();
		return true;
	}
#if WITH_EDITOR
	if (bGenerateInEditor && GCurrentLevelEditingViewportClient && GCurrentLevelEditingViewportClient->GetWorld() == World)
	{
		Out = GCurrentLevelEditingViewportClient->GetViewLocation();
		return true;
	}
#endif
	return false;
}

FInfiniteTextureTile& AInfiniteTextureGround::MakeTile(const FIntPoint& Key)
{
	// Tile (i, j) covers pixels [i S, (i+1) S) x [j S, (j+1) S) after the origin (S = Stride()). The texture's x
	// runs along the actor's +Y and its y along -X, so the ground reads as the picture does seen from above
	// (Unreal's top view has +X up and +Y to the right).
	FInfiniteTextureTile& Tile = Tiles.Add(Key);
	UProceduralMeshComponent* Mesh = NewObject<UProceduralMeshComponent>(this, NAME_None, RF_Transient);
	Mesh->ComponentTags.Add(TileTag);
	Mesh->SetupAttachment(RootComponent);
	Mesh->bUseAsyncCooking = true;
	Mesh->SetCollisionEnabled(bCollision ? ECollisionEnabled::QueryAndPhysics : ECollisionEnabled::NoCollision);
	Mesh->SetCollisionProfileName(bCollision ? UCollisionProfile::BlockAll_ProfileName : UCollisionProfile::NoCollision_ProfileName);
	Mesh->RegisterComponent();

	const double T = TileSize;
	const double I = Key.X, J = Key.Y;
	const TArray<FVector> Verts = {
		FVector(-J * T, I * T, 0), FVector(-J * T, (I + 1) * T, 0),
		FVector(-(J + 1) * T, (I + 1) * T, 0), FVector(-(J + 1) * T, I * T, 0) };
	const TArray<int32> Tris = { 0, 2, 1, 0, 3, 2 };   // facing +Z (Unreal draws the side a triangle winds clockwise to)
	const TArray<FVector> Normals = { FVector::UpVector, FVector::UpVector, FVector::UpVector, FVector::UpVector };
	// The texture has one pixel of the neighbouring tiles on each edge; the quad shows the pixels inside it.
	const float U0 = 1.0f / TexturePixels, U1 = (TexturePixels - 1.0f) / TexturePixels;
	const TArray<FVector2D> UVs = { FVector2D(U0, U0), FVector2D(U1, U0), FVector2D(U1, U1), FVector2D(U0, U1) };
	const FProcMeshTangent Tangent(0.0f, 1.0f, 0.0f);   // +u along +Y; +v then runs along N x T = -X
	const TArray<FProcMeshTangent> Tangents = { Tangent, Tangent, Tangent, Tangent };
	Mesh->CreateMeshSection(0, Verts, Tris, Normals, UVs, TArray<FColor>(), Tangents, bCollision);

	if (!LoadedMaterial) LoadedMaterial = TileMaterial.LoadSynchronous();
	if (LoadedMaterial)
	{
		Tile.Material = UMaterialInstanceDynamic::Create(LoadedMaterial, this);
		Mesh->SetMaterial(0, Tile.Material);
	}
	Tile.Mesh = Mesh;
	return Tile;
}

void AInfiniteTextureGround::StartJob(const FIntPoint& Key, FInfiniteTextureTile& Tile)
{
	if (InfiniteTexture::bClosing) return;
	Tile.bPending = true;
	++InFlight;
	++InfiniteTexture::NumJobs;
	const int64 S = Stride();
	const int64 X0 = OriginX + Key.X * S - 1, Y0 = OriginY + Key.Y * S - 1;
	Async(EAsyncExecution::ThreadPool, [G = Generator, Q = Results, Key, X0, Y0, N = TexturePixels, Tex = Texture, E = Epoch]() mutable
	{
		ON_SCOPE_EXIT { G.Reset(); --InfiniteTexture::NumJobs; };          // in this order: when nobody is counted any more, nobody holds a network
		if (InfiniteTexture::bClosing) return;
		FResult R;
		R.Epoch = E;
		R.Key = Key;
		R.Maps = MakeShared<FMaps>();
		if (!G->Generate(Tex, X0, Y0, N, N, *R.Maps, R.Error)) R.Maps.Reset();
		Q->Queue.Enqueue(MoveTemp(R));
	});
}

void AInfiniteTextureGround::TakeResults()
{
	FResult R;
	while (Results->Queue.Dequeue(R))
	{
		--InFlight;
		if (R.Epoch != Epoch) continue;
		FInfiniteTextureTile* Tile = Tiles.Find(R.Key);
		if (!Tile) continue;
		Tile->bPending = false;
		if (!R.Maps.IsValid())
		{
			if (R.Error != LastError) { UE_LOG(LogInfiniteTextureGround, Error, TEXT("%s: %s"), *GetName(), *R.Error); }
			LastError = R.Error;
			Tile->bReady = true;   // do not try again until the settings change
			continue;
		}
		const FMaps& M = *R.Maps;
		UTexture2D* C = UInfiniteTextureLibrary::MakeColorTexture(M.BaseColor, M.Width, M.Height, true, false, true, TA_Clamp);
		UTexture2D* N = UInfiniteTextureLibrary::MakeColorTexture(M.Normal, M.Width, M.Height, false, true, true, TA_Clamp);
		UTexture2D* H = M.bHasHeight ? UInfiniteTextureLibrary::MakeHeightTexture(M.HeightMap, M.Width, M.Height, true, TA_Clamp) : nullptr;
		Tile->Textures = { C, N, H };
		if (Tile->Material)
		{
			Tile->Material->SetTextureParameterValue(TEXT("BaseColor"), C);
			Tile->Material->SetTextureParameterValue(TEXT("Normal"), N);
			if (H) Tile->Material->SetTextureParameterValue(TEXT("Height"), H);
		}
		Tile->bReady = true;
	}
}

void AInfiniteTextureGround::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	TakeResults();

	FVector Focus;
	if (!FocusPoint(Focus)) return;
	if (!Generator.IsValid())
	{
		if (!LastError.IsEmpty()) return;   // shown once; Regenerate (or any edit) tries again
		UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
		Generator = Sub ? Sub->GetGenerator(Model, LastError) : nullptr;
		if (Generator.IsValid() && !Generator->FindTexture(Texture))
		{
			LastError = FString::Printf(TEXT("the model has no texture called %s (it has: %s)"), *Texture,
			                            *FString::Join(Generator->GetTextureNames(), TEXT(", ")));
			Generator.Reset();
		}
		if (!Generator.IsValid())
		{
			UE_LOG(LogInfiniteTextureGround, Error, TEXT("%s: %s"), *GetName(), *LastError);
			return;
		}
		if (!TileMaterial.LoadSynchronous())
		{
			UE_LOG(LogInfiniteTextureGround, Warning, TEXT("%s: no tile material at %s; run unreal/setup_infinite_texture.py in the editor"),
			       *GetName(), *TileMaterial.ToString());
		}
	}

	// The tile under the focus point, in the actor's frame.
	const FVector Local = GetActorTransform().InverseTransformPosition(Focus);
	const FIntPoint Center(FMath::FloorToInt32(Local.Y / TileSize), FMath::FloorToInt32(-Local.X / TileSize));

	// Drop tiles well outside the view (one tile of slack, so moving back and forth does not remake them).
	TArray<FIntPoint> Far;
	for (const TPair<FIntPoint, FInfiniteTextureTile>& T : Tiles)
	{
		const FIntPoint D = T.Key - Center;
		if (FMath::Max(FMath::Abs(D.X), FMath::Abs(D.Y)) > ViewRadius + 1) Far.Add(T.Key);
	}
	for (const FIntPoint& K : Far)
	{
		if (UProceduralMeshComponent* M = Tiles[K].Mesh) M->DestroyComponent();
		Tiles.Remove(K);
	}

	// Make the missing tiles, then start the nearest ones that still need their textures.
	TArray<FIntPoint> Wanted;
	for (int32 DY = -ViewRadius; DY <= ViewRadius; ++DY)
	{
		for (int32 DX = -ViewRadius; DX <= ViewRadius; ++DX)
		{
			const FIntPoint K = Center + FIntPoint(DX, DY);
			FInfiniteTextureTile* T = Tiles.Find(K);
			if (!T) T = &MakeTile(K);
			if (!T->bReady && !T->bPending) Wanted.Add(K);
		}
	}
	Wanted.Sort([&Center](const FIntPoint& A, const FIntPoint& B) { return (A - Center).SizeSquared() < (B - Center).SizeSquared(); });
	for (const FIntPoint& K : Wanted)
	{
		if (InFlight >= MaxJobs) break;
		StartJob(K, Tiles[K]);
	}
}
