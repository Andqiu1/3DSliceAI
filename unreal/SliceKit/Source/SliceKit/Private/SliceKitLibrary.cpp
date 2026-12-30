#include "SliceKitLibrary.h"

#include "Async/Async.h"
#include "Engine/Engine.h"
#include "Engine/OverlapResult.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/Pawn.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "Misc/ScopeExit.h"
#include "InfiniteTextureGround.h"
#include "InfiniteTextureLibrary.h"
#include "SliceBlockActor.h"
#include "UObject/Package.h"
#include "UObject/UObjectIterator.h"
#include "VillageTextures.h"

bool USliceKitLibrary::StrikeAlong(const UObject* Context, FVector Origin, FVector Direction, AActor*& What, EVillageTool Tool, float Power, float Reach)
{
	What = nullptr;
	UWorld* World = GEngine ? GEngine->GetWorldFromContextObject(Context, EGetWorldErrorMode::LogAndReturnNull) : nullptr;
	const FVector Way = Direction.GetSafeNormal();
	if (!World || Way.IsZero()) return false;
	FHitResult Hit;
	const AActor* Caller = Cast<AActor>(Context);
	FCollisionQueryParams Q(SCENE_QUERY_STAT(SliceKitStrike), false, Caller && Caller->IsA<AVillageActor>() ? nullptr : Caller);      // a structure may strike itself
	const bool bHit = World->LineTraceSingleByChannel(Hit, Origin, Origin + Way * Reach, ECC_Visibility, Q);
	// Blocks know best where they are met: their pieces collide as simpler shapes than one sees.
	double Near = bHit && !Cast<ASliceBlockActor>(Hit.GetActor()) ? Hit.Distance : Reach;
	ASliceBlockActor* Block = nullptr;
	for (TActorIterator<ASliceBlockActor> It(World); It; ++It)
	{
		FVector At;
		double Far = 0.0;
		int32 Piece = INDEX_NONE;
		if (It->HitAt(Origin, Way, At, Far, Piece) && Far < Near) { Near = Far; Block = *It; }
	}
	if (Block)
	{
		What = Block;
		const double Was = Block->Power;
		Block->Power = FMath::Clamp(Was * Power, 0.2, FMath::Max(Was, 2.6));      // the crack network learned blows of 0.4 to 2.6
		const bool bMet = Block->UseTool(Tool == EVillageTool::Pickaxe ? ESliceDemoTool::Chisel : Tool == EVillageTool::Axe ? ESliceDemoTool::Saw : ESliceDemoTool::Hammer, Origin, Way);
		Block->Power = Was;
		return bMet;
	}
	AVillageActor* Built = bHit ? Cast<AVillageActor>(Hit.GetActor()) : nullptr;
	if (!Built) return bHit;
	What = Built;
	FVector Side, Up;
	Way.FindBestAxisVectors(Side, Up);
	if (FMath::Abs(Way.Z) < 0.99) Up = (Way ^ FVector::UpVector).GetSafeNormal() ^ Way;
	return Built->Strike(Origin, Way, Up, Tool, Power, Reach);
}

int32 USliceKitLibrary::BreakAround(const UObject* Context, FVector Center, float Radius, float Power, int32 Blows)
{
	UWorld* World = GEngine ? GEngine->GetWorldFromContextObject(Context, EGetWorldErrorMode::LogAndReturnNull) : nullptr;
	if (!World) return 0;
	// Evenly in all directions; of those that meet something, the nearest go first.
	struct FMeet { FVector Way; double Far; const AActor* On; };
	TArray<FMeet> Meets;
	constexpr int32 Rays = 96;
	for (int32 K = 0; K < Rays; ++K)
	{
		const double Z = 1.0 - 2.0 * (K + 0.5) / Rays, R = FMath::Sqrt(1.0 - Z * Z), A = K * 2.399963;
		const FVector Way(R * FMath::Cos(A), R * FMath::Sin(A), Z);
		FHitResult Hit;
		if (World->LineTraceSingleByChannel(Hit, Center, Center + Way * Radius, ECC_Visibility, FCollisionQueryParams(SCENE_QUERY_STAT(SliceKitBurst), false)) && (Cast<AVillageActor>(Hit.GetActor()) || Cast<ASliceBlockActor>(Hit.GetActor())))
			Meets.Add({ Way, Hit.Distance, Hit.GetActor() });
	}
	Meets.Sort([](const FMeet& A, const FMeet& B) { return A.Far < B.Far; });
	TArray<FVector> Struck;
	TSet<const AActor*> Blocks;                                // each takes one blow of the burst, its nearest: it works out one at a time
	for (const FMeet& M : Meets)
	{
		if (Struck.Num() >= Blows) break;
		if (Blocks.Contains(M.On)) continue;
		const FVector At = Center + M.Way * M.Far;
		if (Struck.ContainsByPredicate([&](const FVector& S) { return FVector::Dist(S, At) < 30.0; })) continue;
		AActor* What = nullptr;
		if (StrikeAlong(Context, Center, M.Way, What, EVillageTool::Hammer, Power * (float)(1.0 - 0.7 * M.Far / Radius), Radius))
		{
			Struck.Add(At);
			if (Cast<ASliceBlockActor>(What)) Blocks.Add(What);
		}
	}
	return Struck.Num();
}

FBreakablePart USliceKitLibrary::MakeWallPart(FVector From, FVector To, float Height, float Thickness, EBreakMaterial Material)
{
	FBreakablePart P;
	P.Corner = From;
	P.Turn = FRotator(0.0, (To - From).Rotation().Yaw, 0.0);
	P.Size = FVector2D(FVector::Dist2D(From, To), Height);
	P.Thickness = Thickness;
	P.Front = P.Back = P.Inside = Material;
	P.bGrainAlongWidth = false;
	return P;
}

FBreakablePart USliceKitLibrary::MakeFloorPart(FVector Corner, FVector2D Size, float Thickness, EBreakMaterial Material, bool bOnGround)
{
	FBreakablePart P;
	P.Shape = EBreakableShape::Floor;
	P.Corner = Corner;
	P.Size = Size;
	P.Thickness = Thickness;
	P.Front = P.Back = P.Inside = Material;
	P.bOnGround = bOnGround;
	return P;
}

UMakeMaterialTextures* UMakeMaterialTextures::MakeMaterialTextures(UObject* Context, EBreakMaterial Material, int64 Seed)
{
	UMakeMaterialTextures* A = NewObject<UMakeMaterialTextures>();
	A->Of = Material;
	A->From = Seed;
	A->RegisterWithGameInstance(Context);
	return A;
}

/** Set when the game closes: textures that are still being made are given up. */
static TAtomic<bool> bClosing{ false };
static TAtomic<int32> NumMaking{ 0 };

void SliceKit::FinishTextures()
{
	bClosing = true;
	// An endless ground gives its textures to other threads and forgets them.  Unreal would take the network away from under those.
	// A network is held by whoever keeps it, by this list, and by every one of those threads.
	TArray<TSharedPtr<InfiniteTexture::FGenerator, ESPMode::ThreadSafe>> Networks;
	UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
	const auto Add = [&](const FString& Model)
	{
		FString Error;
		if (const TSharedPtr<InfiniteTexture::FGenerator, ESPMode::ThreadSafe> G = Sub ? Sub->GetGenerator(Model, Error) : nullptr; G.IsValid()) Networks.AddUnique(G);
	};
	for (TObjectIterator<UInfiniteTextureGenerateAsync> It; It; ++It) if (It->IsRooted()) { Add(FString()); break; }
	for (TObjectIterator<AInfiniteTextureGround> It(RF_ClassDefaultObject | RF_ArchetypeObject); It; ++It)
	{
		Add(It->Model);
		It->Regenerate();                                      // it lets go of the network
	}
	if (Sub) Sub->Reset();
	const double Began = FPlatformTime::Seconds();
	const auto IsBusy = [&]
	{
		if (NumMaking > 0) return true;
		for (const TSharedPtr<InfiniteTexture::FGenerator, ESPMode::ThreadSafe>& G : Networks) if (G.GetSharedReferenceCount() > 1) return true;
		return false;
	};
	while (IsBusy() && FPlatformTime::Seconds() - Began < 60.0) FPlatformProcess::Sleep(0.01f);
	const double Took = FPlatformTime::Seconds() - Began;
	if (IsBusy()) UE_LOG(LogVillage, Warning, TEXT("SliceKit: textures were still being made %.0f s after the game was closed."), Took);
	if (Took > 0.02) UE_LOG(LogVillage, Log, TEXT("SliceKit: closing waited %.1f s for textures that were still being made."), Took);
}

void UMakeMaterialTextures::Activate()
{
	// Read once for all of these that run at the same time.
	static TWeakPtr<FVillageTextures, ESPMode::ThreadSafe> Known;
	TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> Maker = Known.Pin();
	FString Error;
	if (!Maker.IsValid()) Known = Maker = FVillageTextures::Load(Error);
	if (!Maker.IsValid())
	{
		UE_LOG(LogVillage, Error, TEXT("Make Material Textures: %s"), *Error);
		OnFailed.Broadcast(nullptr, nullptr);
		SetReadyToDestroy();
		return;
	}
	if (bClosing) { SetReadyToDestroy(); return; }
	++NumMaking;
	Async(EAsyncExecution::ThreadPool, [Maker, Material = (int32)Of, Seed = (uint64)From, Me = TWeakObjectPtr<UMakeMaterialTextures>(this)]() mutable
	{
		ON_SCOPE_EXIT { Maker.Reset(); --NumMaking; };          // in this order: when nobody is counted any more, nobody holds a network
		if (bClosing) return;
		TSharedPtr<FVillageSlice, ESPMode::ThreadSafe> S = MakeShared<FVillageSlice, ESPMode::ThreadSafe>();
		TArray<FVillageSlice> All;
		if (Maker->ReadKept(Seed, All) && All.IsValidIndex(Material)) *S = MoveTemp(All[Material]);
		else if (!Maker->Make(Material, Seed, *S, &bClosing)) *S = FVillageSlice();
		if (bClosing) return;
		AsyncTask(ENamedThreads::GameThread, [S, Me]
		{
			UMakeMaterialTextures* A = bClosing ? nullptr : Me.Get();
			if (!A) return;
			if (S->IsValid()) A->OnMade.Broadcast(FVillageTextures::MakeSingle(GetTransientPackage(), *S, false), FVillageTextures::MakeSingle(GetTransientPackage(), *S, true));
			else A->OnFailed.Broadcast(nullptr, nullptr);
			A->SetReadyToDestroy();
		});
	});
}
