#include "SliceKitCheck.h"

#include "Async/Async.h"
#include "Async/ParallelFor.h"
#include "BreakableStructure.h"
#include "BreakerComponent.h"
#include "Components/MeshComponent.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/PlayerController.h"
#include "HAL/PlatformTime.h"
#include "InfiniteTextureGround.h"
#include "InfiniteTextureLibrary.h"
#include "MaterialDomain.h"
#include "MaterialShared.h"
#include "Materials/Material.h"
#include "Misc/App.h"
#include "Misc/CommandLine.h"
#include "Misc/Crc.h"
#include "Misc/Parse.h"
#include "RHIShaderPlatform.h"
#include "ShaderCompiler.h"
#include "SliceBlockActor.h"
#include "SliceKitLibrary.h"
#include "VillageTextures.h"

DEFINE_LOG_CATEGORY_STATIC(LogSliceKit, Log, All);

namespace
{
	/** Eight bytes of a compressed texture: sixteen numbers between two. */
	void Unpack(const uint8* From, float* Out, int32 Step)
	{
		const int32 A = From[0], B = From[1];
		float V[8] = { (float)A, (float)B };
		for (int32 K = 2; K < 8; ++K) V[K] = A > B ? ((8 - K) * A + (K - 1) * B) / 7.0f : K < 6 ? ((6 - K) * A + (K - 1) * B) / 5.0f : K == 6 ? 0.0f : 255.0f;
		uint64 Bits = 0;
		for (int32 K = 0; K < 6; ++K) Bits |= (uint64)From[2 + K] << (8 * K);
		for (int32 K = 0; K < 16; ++K, Bits >>= 3) Out[K / 4 * Step + K % 4] = V[Bits & 7] / 255.0f;
	}
	float Bright(const uint8* From, int32 Index)
	{
		const auto Of = [From](int32 K) { const int32 C = From[2 * K] | From[2 * K + 1] << 8; return 0.3f * (C >> 11) / 31.0f + 0.59f * (C >> 5 & 63) / 63.0f + 0.11f * (C & 31) / 31.0f; };
		static const float Share[4] = { 0.0f, 1.0f, 1.0f / 3.0f, 2.0f / 3.0f };
		const float A = Of(0), B = Of(1);
		return A + (B - A) * Share[Index];
	}
	struct FSpread { double Mean = 0.0, Around = 0.0; };
	FSpread SpreadOf(const TArray<float>& V)
	{
		double Sum = 0.0, Squares = 0.0;
		for (const float X : V) { Sum += X; Squares += (double)X * X; }
		const double Mean = Sum / V.Num();
		return { Mean, FMath::Sqrt(FMath::Max(0.0, Squares / V.Num() - Mean * Mean)) };
	}

	/** Looks over the finished textures of one material. */
	TPair<bool, FString> LookOver(const FVillageSlice& S)
	{
		constexpr int32 N = FVillageTextures::Size;
		if (!S.IsValid() || S.Color.Num() < N * N || S.Normal.Num() < N * N) return { false, TEXT("there is none") };
		TArray<float> Light, Height, X, Y;
		for (TArray<float>* A : { &Light, &Height, &X, &Y }) A->SetNumUninitialized(N * N);
		for (int32 J = 0; J < N / 4; ++J)
			for (int32 I = 0; I < N / 4; ++I)
			{
				const int32 At = 4 * J * N + 4 * I;
				const uint8 *C = S.Color.GetData() + (J * (N / 4) + I) * 16, *D = S.Normal.GetData() + (J * (N / 4) + I) * 16;
				Unpack(C, &Height[At], N);
				Unpack(D, &X[At], N);
				Unpack(D + 8, &Y[At], N);
				for (int32 K = 0; K < 16; ++K) Light[At + K / 4 * N + K % 4] = Bright(C + 8, C[12 + K / 4] >> (2 * (K % 4)) & 3);
			}
		const FSpread L = SpreadOf(Light), H = SpreadOf(Height), NX = SpreadOf(X), NY = SpreadOf(Y);
		// Its edges fit together: from the last column to the first it changes no more than between any two others.
		double Worst = 0.0;
		for (const TArray<float>* A : { &Light, &Height })
			for (const bool bDown : { false, true })
			{
				TArray<float> Steps;
				for (int32 K = 3; K < N; K += 4)
				{
					double Sum = 0.0;
					for (int32 M = 0; M < N; ++M) { const int32 To = (K + 1) % N; Sum += FMath::Abs(bDown ? (*A)[K * N + M] - (*A)[To * N + M] : (*A)[M * N + K] - (*A)[M * N + To]); }
					Steps.Add((float)(Sum / N));
				}
				const float Seam = Steps.Last();
				Steps.Sort();
				Worst = FMath::Max(Worst, (double)Seam / FMath::Max(1e-4f, Steps[Steps.Num() * 98 / 100]));
			}
		// Its shading comes from its height: where the surface climbs to the right, it leans to the left.
		const auto Fits = [&](const TArray<float>& Lean, bool bDown)
		{
			double A = 0.0, B = 0.0, AB = 0.0;
			for (int32 J = 4; J < N - 4; J += 3)
				for (int32 I = 4; I < N - 4; I += 3)
				{
					const int32 At = J * N + I, Off = bDown ? 2 * N : 2;
					const double Slope = Height[At + Off] - Height[At - Off], Leans = Lean[At] - 0.5;
					A += Slope * Slope; B += Leans * Leans; AB += Slope * Leans;
				}
			return FMath::Abs(AB) / FMath::Sqrt(FMath::Max(1e-12, A * B));
		};
		const double Fit = FMath::Min(Fits(X, false), Fits(Y, true));
		const bool bGood = L.Mean > 0.03 && L.Mean < 0.95 && L.Around > 0.008 && H.Around > 0.02 && Worst < 1.15 && FMath::Abs(NX.Mean - 0.5) < 0.04 && FMath::Abs(NY.Mean - 0.5) < 0.04 && NX.Around > 0.01 && NY.Around > 0.01 && Fit > 0.25;
		return { bGood, FString::Printf(TEXT("brightness %.2f, varies by %.3f, height by %.3f, slopes by %.3f, step over the seam %.2f of the largest elsewhere, normals follow the height by %.2f"),
			L.Mean, L.Around, H.Around, FMath::Min(NX.Around, NY.Around), Worst, Fit) };
	}

	/** The first part of something that has no material of its own and shows Unreal's grey squares; none if all is well. */
	FString Grey(const AActor& Of)
	{
		TInlineComponentArray<UMeshComponent*> Meshes(&Of);
		for (const UMeshComponent* Mesh : Meshes)
			for (int32 K = 0; K < Mesh->GetNumMaterials(); ++K)
			{
				const UMaterialInterface* Has = Mesh->GetMaterial(K);
				const UMaterial* Base = Has ? Has->GetMaterial() : nullptr;
				if (!Base || Base == UMaterial::GetDefaultMaterial(MD_Surface)) return Mesh->GetName() + TEXT(" has no material");
				if (!FPlatformProperties::RequiresCookedData()) continue;           // the editor compiles what it needs when it needs it
				const FMaterialResource* Made = Base->GetMaterialResource(GMaxRHIShaderPlatform);
				if (!Made || !Made->GetGameThreadShaderMap()) return Base->GetName() + TEXT(" was not packed for these graphics");
			}
		return FString();
	}

	/** The spot where something is struck, and where the player stands for it. */
	/** Where to strike it, and how far to the side of that (Aside, in cm) it is still there. */
	void Aim(const ABreakableStructure& S, FVector& At, FVector& Eyes, double& Aside)
	{
		FVector From(0.0, -170.0, 30.0);
		At = FVector(20.0, 0.0, 130.0);                                                                     // a wall: near its middle
		if (S.Form == EBreakableForm::House) At = FVector(-260.0, 0.0, 130.0);                             // a house: near a corner, where it has no window
		if (S.Form == EBreakableForm::Parts && S.Parts.Num())
		{                                                                                                      // its roof if one can reach it, else what carries it
			const FBreakablePart* P = S.Parts.FindByPredicate([](const FBreakablePart& Q) { return Q.Shape == EBreakableShape::Roof; });
			if (P) { At = P->Corner + P->Turn.RotateVector(FVector(0.5 * P->Size.X, 0.3 * P->Size.Y, 0.0)); From = FVector(0.0, -165.0, 70.0); }
			else
			{
				P = S.Parts.FindByPredicate([](const FBreakablePart& Q) { return Q.Shape == EBreakableShape::Beam; });
				if (!P) P = &S.Parts[0];
				At = P->Corner + P->Turn.RotateVector(FVector(0.5 * P->Size.X, 0.0, FMath::Min(120.0, 0.5 * P->Size.Y)));
				Aside = FMath::Min(Aside, 0.25 * P->Size.X);                                                   // a post is narrow
			}
		}
		const FTransform Place(S.GetActorRotation(), S.GetActorLocation());
		Eyes = Place.TransformPosition(At + From);
		At = Place.TransformPosition(At);
	}
}

ASliceKitCheck::ASliceKitCheck() { PrimaryActorTick.bCanEverTick = true; }

void ASliceKitCheck::BeginPlay()
{
	Super::BeginPlay();
	Began = FPlatformTime::Seconds();
	for (int32 K = 0; K < 2; ++K)              // of a set that is kept, and of a seed for which they have to be made
	{
		UMakeMaterialTextures* T = UMakeMaterialTextures::MakeMaterialTextures(this, K ? EBreakMaterial::Cobble : EBreakMaterial::RedBrick, K ? 77 : 1);
		T->OnMade.AddDynamic(this, &ASliceKitCheck::TexturesMade);
		T->OnFailed.AddDynamic(this, &ASliceKitCheck::TexturesFailed);
		T->Activate();
	}
	FString Error;
	const TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> Maker = FVillageTextures::Load(Error);           // only here, on the game's own thread
	Looks = Async(EAsyncExecution::Thread, [Maker, Error]
	{
		TArray<TPair<bool, FString>> Out;
		TArray<FVillageSlice> All;
		if (!Maker.IsValid() || !Maker->ReadKept(1, All)) { Out.Emplace(false, TEXT("the textures of seed 1 are not there: ") + Error); return Out; }
		Out.SetNum(All.Num());
		ParallelFor(All.Num(), [&](int32 K) { Out[K] = LookOver(All[K]); }, EParallelForFlags::BackgroundPriority);
		TMap<uint32, int32> Seen;
		for (int32 K = 0; K < All.Num(); ++K)
		{
			const FString Name = StaticEnum<EBreakMaterial>()->GetNameStringByValue(K);
			const uint32 Print = FCrc::MemCrc32(All[K].Color.GetData(), All[K].Color.Num());
			if (const int32* Same = Seen.Find(Print)) Out[K] = { false, TEXT("the same picture as ") + StaticEnum<EBreakMaterial>()->GetNameStringByValue(*Same) };
			Seen.Add(Print, K);
			Out[K].Value = TEXT("texture of ") + Name + TEXT(": ") + Out[K].Value;
		}
		return Out;
	});
}

void ASliceKitCheck::Say(bool bGood, const FString& What)
{
	Failures += !bGood;
	if (bGood) UE_LOG(LogSliceKit, Display, TEXT("Check: good: %s"), *What);
	if (!bGood) UE_LOG(LogSliceKit, Error, TEXT("Check: BAD: %s"), *What);
}

void ASliceKitCheck::TexturesMade(UTexture2D* BaseColor, UTexture2D* Normal)
{
	++TexturesIn;
	Say(BaseColor && Normal && BaseColor->GetSizeX() == 1024, FString::Printf(TEXT("Make Material Textures answered after %.1f s"), FPlatformTime::Seconds() - Began));
}
void ASliceKitCheck::TexturesFailed(UTexture2D*, UTexture2D*) { ++TexturesIn; Say(false, TEXT("Make Material Textures failed")); }

void ASliceKitCheck::Picture(const FString& Name) const
{
	if (FParse::Param(FCommandLine::Get(), TEXT("SliceKitPictures"))) GetWorld()->GetFirstPlayerController()->ConsoleCommand(TEXT("HighResShot 960x540 filename=SliceKit_") + Name);
}

void ASliceKitCheck::LookFrom(const FVector& Eyes, const FVector& At) const
{
	APlayerController* C = GetWorld()->GetFirstPlayerController();
	APawn* Me = C ? C->GetPawn() : nullptr;
	if (!Me) return;
	Me->SetActorLocation(Eyes - FVector(0.0, 0.0, Me->GetPawnViewLocation().Z - Me->GetActorLocation().Z), false, nullptr, ETeleportType::TeleportPhysics);
	C->SetControlRotation((At - Eyes).Rotation());
}

/** True once everything stands. */
bool ASliceKitCheck::FindThings()
{
	const APlayerController* C = GetWorld()->GetFirstPlayerController();
	if (!C || !C->GetPawn()) return false;
	const double Waited = FPlatformTime::Seconds() - Began;
#if WITH_EDITOR
	// The first start of a project compiles the materials, and until then Unreal shows grey squares.
	if (GShaderCompilingManager && GShaderCompilingManager->IsCompiling() && Waited < 1200.0) return false;
#endif
	const bool bPatient = Waited < 180.0;
	Things.Reset();
	for (TActorIterator<AActor> It(GetWorld()); It; ++It)
	{
		if (const ABreakableStructure* S = Cast<ABreakableStructure>(*It))
		{
			if ((!S->IsReady() || S->IsLoading()) && bPatient) return false;
			FThing& T = Things.AddDefaulted_GetRef();
			T.What = *It;
			const UEnum* Kinds = StaticEnum<EBreakMaterial>();
			const FBreakablePart* Roof = S->Parts.FindByPredicate([](const FBreakablePart& P) { return P.Shape == EBreakableShape::Roof; });
			T.Name = S->Form == EBreakableForm::House ? TEXT("house") : S->Form == EBreakableForm::Wall ? TEXT("wall of ") + Kinds->GetNameStringByValue((int64)S->WallMaterial)
				: Roof ? TEXT("roof of ") + Kinds->GetNameStringByValue((int64)Roof->Front) : TEXT("shelter");
			Aim(*S, T.At, T.Eyes, T.Aside);
			T.Pieces = S->NumPieces();
		}
		else if (const ASliceBlockActor* B = Cast<ASliceBlockActor>(*It))
		{
			if ((B->IsWorking() || B->GetBlockExtent().IsZero()) && bPatient) return false;
			FThing& T = Things.AddDefaulted_GetRef();
			T.What = *It;
			T.Name = TEXT("block");
			T.At = B->GetActorLocation() + FVector(10.0, 0.0, 40.0);
			T.Eyes = T.At + FVector(0.0, -190.0, 20.0);
			T.Pieces = 1;
		}
	}
	return true;
}

void ASliceKitCheck::Landed(bool bMet, AActor* What)
{
	if (Things.IsValidIndex(Turn) && bMet && What == Things[Turn].What.Get()) ++Things[Turn].Met;
}

void ASliceKitCheck::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	const double Now = FPlatformTime::Seconds() - Began;
	if (Things.IsValidIndex(Turn)) Things[Turn].Longest = FMath::Max(Things[Turn].Longest, 1000.0 * FApp::GetDeltaTime());
	if (Now < 3.0 || Now < Next) return;
	static const bool bOnlyClose = FParse::Param(FCommandLine::Get(), TEXT("SliceKitOnlyClose"));
	if (bOnlyClose && Turn != Things.Num() + 3) { CloseBusy(Now); return; }
	if (Turn < 0)
	{
		if (!FindThings()) return;
		Say(Things.Num() > 0, FString::Printf(TEXT("%d things to break stand after %.1f s"), Things.Num(), Now));
		Turn = 0;
		if (Things.Num()) LookFrom(Things[0].Eyes, Things[0].At);
		Next = Now + 1.0;
		return;
	}
	if (Things.IsValidIndex(Turn))
	{
		const FThing& T = Things[Turn];
		ASliceBlockActor* Block = Cast<ASliceBlockActor>(T.What.Get());
		UBreakerComponent* Breaker = GetWorld()->GetFirstPlayerController()->GetPawn()->FindComponentByClass<UBreakerComponent>();
		if (Breaker && Breaker->IsSwinging()) return;          // on slow frames a blow is still on its way: it lands where one looks then
		const FVector Side = FVector::CrossProduct(FVector::UpVector, (T.At - T.Eyes).GetSafeNormal2D());
		LookFrom(T.Eyes, T.At + Side * (T.Aside * (Blows % 3 - 1)) + FVector(0.0, 0.0, 10.0 * (Blows % 2)));
		if (Blows < 4)
		{
			// Wood gets the axe, everything else the hammer.
			const ABreakableStructure* S = Cast<ABreakableStructure>(T.What.Get());
			const bool bWood = S && S->Form == EBreakableForm::Wall && (S->WallMaterial == EBreakMaterial::FloorPlanks || S->WallMaterial == EBreakMaterial::PaintedPlanks || S->WallMaterial == EBreakMaterial::Pine || S->WallMaterial == EBreakMaterial::RottenWood);
			if (Breaker) { Breaker->OnLanded.AddUniqueDynamic(this, &ASliceKitCheck::Landed); Breaker->Tool = bWood ? EVillageTool::Axe : EVillageTool::Hammer; Breaker->Swing(2.0f); }
			++Blows;
			Next = Now + (Block ? 1.5 : 0.4);
			return;
		}
		if (Blows == 4) { ++Blows; Next = Now + 0.5; return; }
		const AVillageActor* Built = Cast<AVillageActor>(T.What.Get());
		if (Built && Built->IsBusy() && Now < Next + 10.0) return;      // the last break is still being worked out
		const int32 Pieces = Block ? Block->NumPieces() : Built ? Built->NumPieces() : 0;
		Say(Pieces > T.Pieces, FString::Printf(TEXT("%s: %d pieces after four blows, of which %d met it, longest frame %.0f ms"), *T.Name, Pieces, T.Met, T.Longest));
		if (const FString Bare = T.What.IsValid() ? Grey(*T.What) : FString(); !Bare.IsEmpty()) Say(false, T.Name + TEXT(": ") + Bare);
		Picture(FString::Printf(TEXT("%02d_"), Turn) + T.Name.Replace(TEXT(" "), TEXT("_")));
		Blows = 0;
		++Turn;
		Next = Now + 0.3;                                    // the picture is taken before the player goes on
		return;
	}
	if (Turn == Things.Num())
	{
		if (const FThing* House = Things.FindByPredicate([](const FThing& T) { return T.Name == TEXT("house"); }))
		{
			LookFrom(House->Eyes + FVector(120.0, -260.0, 40.0), House->At);
			const int32 Met = USliceKitLibrary::BreakAround(this, House->At + FVector(100.0, -60.0, 0.0), 250.0f, 2.5f, 10);
			Say(Met > 0, FString::Printf(TEXT("a burst before the house struck it in %d places"), Met));
			Next = Now + 3.0;
		}
		++Turn;
		return;
	}
	if (Turn == Things.Num() + 1)
	{
		Picture(TEXT("burst"));
		UTexture2D *Color = nullptr, *Normal = nullptr, *Height = nullptr;
		for (const FString& Name : UInfiniteTextureLibrary::GetTextureNames(FString()))
		{
			FString Error;
			const bool bMade = UInfiniteTextureLibrary::GenerateTextures(Name, 1ll << 40, -5, 256, 256, Color, Normal, Height, Error);
			Say(bMade && Color && Normal && Height, FString::Printf(TEXT("endless texture %s %s"), *Name, *Error));
		}
		++Turn;
		Next = Now + 0.5;
		return;
	}
	if (Turn == Things.Num() + 3)
	{
		SetActorTickEnabled(false);
		GetWorld()->GetFirstPlayerController()->ConsoleCommand(TEXT("quit"));
		return;
	}
	if (!bLooked && Looks.IsValid() && Looks.IsReady())
	{
		bLooked = true;
		const TArray<TPair<bool, FString>> All = Looks.Get();
		Say(All.Num() == (int32)village::NumVillageMaterials, FString::Printf(TEXT("%d of %d materials have textures"), All.Num(), (int32)village::NumVillageMaterials));
		for (const TPair<bool, FString>& L : All) Say(L.Key, L.Value);
	}
	if ((TexturesIn < 2 || !bLooked) && Now < 300.0) return;
	if (TexturesIn < 2 || !bLooked) Say(false, TEXT("some textures did not come"));
	UE_LOG(LogSliceKit, Display, TEXT("Check: finished after %.0f s, %d problems"), Now, Failures);
	CloseBusy(Now);
}

void ASliceKitCheck::CloseBusy(double Now)
{
	// A game may be closed while textures are being made, and must not crash then: so this one is.
	for (TActorIterator<AInfiniteTextureGround> It(GetWorld()); It; ++It) It->SetTexture(It->Texture == TEXT("marble") ? TEXT("pine") : TEXT("marble"));
	UMakeMaterialTextures::MakeMaterialTextures(this, EBreakMaterial::Cobble, 78)->Activate();
	UInfiniteTextureGenerateAsync::GenerateTexturesAsync(TEXT("trail"), 0, 0, 256, 256, FString())->Activate();
	Turn = Things.Num() + 3;
	Next = Now + 0.6;
}
