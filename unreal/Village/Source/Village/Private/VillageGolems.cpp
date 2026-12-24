#include "VillageGolems.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

#include "Camera/PlayerCameraManager.h"
#include "Async/ParallelFor.h"
#include "Components/CapsuleComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/OverlapResult.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/ScopeExit.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "VillageMesh.h"
#include "VillageTextures.h"

using namespace village;

namespace
{
	double Ease(double T) { T = FMath::Clamp(T, 0.0, 1.0); return T * T * (3.0 - 2.0 * T); }
	FVector At(const V3& P) { return FVector(P.x, P.y, P.z); }
	V3 To(const FVector& P) { return { P.X, P.Y, P.Z }; }
	FQuat At(const Basis& B) { return FQuat(FMatrix(At(B.x), At(B.y), At(B.z), FVector::ZeroVector)); }
	constexpr double Room = 8.0, WorkRoom = 26.0;              // how far from their middle they go, in m, and how far workers do
	const TCHAR* Names[] = {
		TEXT("Pebble"), TEXT("Biscuit"), TEXT("Mortar"), TEXT("Gable"), TEXT("Moss"), TEXT("Rubble"), TEXT("Tilly"), TEXT("Lintel"), TEXT("Corbel"), TEXT("Dusty"), TEXT("Chip"), TEXT("Quoin"),
		TEXT("Hob"), TEXT("Bramble"), TEXT("Flint"), TEXT("Clod"), TEXT("Thatch"), TEXT("Nook"), TEXT("Ember"), TEXT("Cobble"), TEXT("Sprig"), TEXT("Crumb"), TEXT("Barrow"), TEXT("Eave"),
		TEXT("Hinge"), TEXT("Latch"), TEXT("Plinth"), TEXT("Rafter"), TEXT("Sill"), TEXT("Spall"), TEXT("Tump"), TEXT("Wattle"), TEXT("Daub"), TEXT("Kiln"), TEXT("Ledge"), TEXT("Marl"),
		TEXT("Nib"), TEXT("Ochre"), TEXT("Pug"), TEXT("Ridge"), TEXT("Scree"), TEXT("Tor"), TEXT("Umber"), TEXT("Wedge") };
}

/** What each part of their lives takes, for -VillageGolemLog. */
struct FGolemTimes
{
	enum EPart { Light, Hunts, Feels, Minds, Yard, Tells, Places, Parts };
	double Sum[Parts] = {}, Most[Parts] = {};
	int32 Frames = 0;
};
static FGolemTimes Times;
struct FGolemTimer
{
	FGolemTimes::EPart Part;
	double Since = FPlatformTime::Seconds();
	FGolemTimer(FGolemTimes::EPart P) : Part(P) {}
	~FGolemTimer() { const double Ms = 1000.0 * (FPlatformTime::Seconds() - Since); Times.Sum[Part] += Ms; Times.Most[Part] = FMath::Max(Times.Most[Part], Ms); }
};

// ---- One golem -------------------------------------------------------------------------------------------------------------

AVillageGolem::AVillageGolem(const FObjectInitializer& With)
	: Super(With.DoNotCreateDefaultSubobject(ACharacter::MeshComponentName))       // it has no skeleton of Unreal's, which would only cost time
{
	PrimaryActorTick.bCanEverTick = true;
	UCapsuleComponent* C = GetCapsuleComponent();
	C->InitCapsuleSize(Wide, 0.5f * Tall);
	// People and golems are kept apart gently by their keeper; a capsule in the way would only hold them fast.
	C->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
	C->SetCollisionResponseToChannel(ECC_Vehicle, ECR_Ignore);
	C->SetCollisionResponseToChannel(ECC_Visibility, ECR_Ignore);
	C->SetCollisionResponseToChannel(ECC_Camera, ECR_Ignore);
	C->SetGenerateOverlapEvents(false);
	C->CanCharacterStepUpOn = ECB_No;
	Ground = CreateDefaultSubobject<USceneComponent>(TEXT("Ground"));
	Ground->SetupAttachment(C);
	Ground->SetUsingAbsoluteLocation(true);                         // moved once a frame, with all that hangs on it, and not with every step of the capsule
	Ground->SetUsingAbsoluteRotation(true);
	Ground->SetUsingAbsoluteScale(true);
	bUseControllerRotationYaw = false;
	AutoPossessAI = EAutoPossessAI::Disabled;
	UCharacterMovementComponent* Move = GetCharacterMovement();
	Move->bRunPhysicsWithNoController = true;
	Move->bEnablePhysicsInteraction = false;
	Move->bOrientRotationToMovement = false;
	Move->MaxStepHeight = 34.0f;
	Move->MaxDepenetrationWithGeometry = 6.0f;
	Move->SetWalkableFloorAngle(52.0f);
	Move->MaxAcceleration = 700.0f;
	Move->BrakingDecelerationWalking = 700.0f;
	Move->JumpZVelocity = 230.0f;
	Move->bIgnoreBaseRotation = true;
	Move->bAlwaysCheckFloor = false;                               // whoever stands looks at the floor a few times a second
	Move->bImpartBaseVelocityX = Move->bImpartBaseVelocityY = Move->bImpartBaseVelocityZ = Move->bImpartBaseAngularVelocity = false;
	Move->SetMovementMode(MOVE_Walking);
}

void AVillageGolem::Make(village::Stock Of, uint64 InSalt, AVillageActor* InVillage, bool bBorn, bool bWorks)
{
	bWorker = bWorks;
	Stock = Of;
	Salt = InSalt;
	Village = InVillage;
	bAppears = bBorn;
	Making = UE::Tasks::Launch(UE_SOURCE_LOCATION, [Of, InSalt, bWorks, Seed = (uint64_t)InVillage->Seed]
	{
		village::Joints Laid;                                       // the bricks lie in this village's textures as those of its walls do
		Laid.make(Seed);
		const TSharedPtr<FMade, ESPMode::ThreadSafe> M = MakeShared<FMade, ESPMode::ThreadSafe>();
		for (int32 Far = 0; Far < 2; ++Far)                         // as it is seen from near by, and a plainer one for further off
		{
			GolemBody Body;
			makeGolem(Of, InSalt, Laid, Body, bWorks, Far == 1);
			for (int32 K = 0; K < NumLimbs; ++K)
			{
				M->Skin[Far][K] = FVillageMeshData::From(Body.skin[K]);
				if (Body.paint[K].indices.size()) M->Paint[Far][K] = FVillageMeshData::From(Body.paint[K]);
				Body.skin[K] = Body.paint[K] = village::Mesh();
			}
			if (Far) continue;
			M->Eyes = FVillageMeshData::From(Body.eyes);
			if (bWorks) M->Tool = FVillageMeshData::From(Body.tool);
			Body.eyes = Body.tool = village::Mesh();
			M->Body = MoveTemp(Body);                               // where its joints are
		}
		return M;
	}, UE::Tasks::ETaskPriority::High);
}

void AVillageGolem::EndPlay(const EEndPlayReason::Type Reason)
{
	if (Making.IsValid()) Making.Wait();
	Making = {};
	Super::EndPlay(Reason);
}

void AVillageGolem::Assemble(const FMade& M)
{
	const auto Part = [&](USceneComponent* Under, UMaterialInterface* With, const FVillageMeshPtr& Mesh, bool bShadow)
	{
		UVillageMeshComponent* C = NewObject<UVillageMeshComponent>(this, NAME_None, RF_Transient);
		C->SetupAttachment(Under);
		C->SetMaterial(0, With);
		C->SetMesh(Mesh);
		C->CastShadow = bShadow;
		C->LDMaxDrawDistance = 9000.0f;
		C->RegisterComponent();
		return C;
	};
	UMaterialInterface* Painted = Village->GolemMaterial;
	if (!Painted) Painted = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Village/M_GolemPaint.M_GolemPaint"), nullptr, LOAD_NoWarn | LOAD_Quiet);
	if (!Painted) Painted = Village->ToolMaterial;
	for (int32 K = 0; K < NumLimbs; ++K)
	{
		Parts.Add(Part(Ground, Village->GetMaterial(), M.Skin[0][K], K != (int32)Limb::BrowL && K != (int32)Limb::BrowR));
		if (M.Paint[0][K].IsValid()) { Paints.Add(Part(Parts[K], Painted, M.Paint[0][K], false)); PaintOf.Add(K); }
	}
	UMaterialInterface* Shining = Village->GolemEyeMaterial;
	if (!Shining) Shining = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Village/M_GolemEyes.M_GolemEyes"), nullptr, LOAD_NoWarn | LOAD_Quiet);
	EyeSkin = UMaterialInstanceDynamic::Create(Shining ? Shining : Village->ToolMaterial.Get(), this);
	EyeSkin->SetScalarParameterValue(TEXT("Glow"), Shining ? 5.0f : 3.0f);
	if (!Shining) EyeSkin->SetScalarParameterValue(TEXT("Shine"), 20.0f);
	EyeHigh = 0.5 * (M.Body.eye[0].z + M.Body.eye[1].z);
	Eyes = Part(Parts[(int32)Limb::Head], EyeSkin, M.Eyes, false);
	if (M.Tool.IsValid()) ToolPart = Part(Ground, Painted, M.Tool, true);
	Rig.set(M.Body, Stock, Salt);
	Follow();
	Random R(hashOf(Salt, 5150));                                   // what sets it apart from others of its kind
	for (double& X : Wants.self) X = R.range(-1, 1);
	Rig.stand(Senses(), [this](const V3& N, double& Z, V3& Up) { return GroundAt(N, Z, Up); });
	if (bAppears) Rig.born();
}

void AVillageGolem::Follow() { Ground->SetWorldLocationAndRotation(GetActorLocation() - FVector(0, 0, 0.5 * Tall), FRotator(0.0, GetActorRotation().Yaw, 0.0)); }

FTransform AVillageGolem::Hands() const { return FTransform(At(Rig.pose().loadTurn), At(Rig.pose().load)) * Ground->GetComponentTransform(); }

void AVillageGolem::Knock(const FVector& Push, double High, bool bOff)
{
	Rig.knock(To(Push), High);
	if (bOff && !bCarried) LaunchCharacter(FVector(Push.X, Push.Y, 90.0), true, true);
}

void AVillageGolem::SetCarried(bool bOn, const FVector& Push)
{
	if (bCarried == bOn) return;
	bCarried = bOn;
	UCharacterMovementComponent* Move = GetCharacterMovement();
	Move->StopMovementImmediately();
	SetActorEnableCollision(!bOn);
	Move->SetMovementMode(bOn ? MOVE_None : MOVE_Falling);
	if (!bOn) Move->Velocity = Push;
}

void AVillageGolem::Reform(const FVector& Feet)
{
	TeleportTo(Feet + FVector(0, 0, 0.5 * Tall + 2.0), GetActorRotation(), false, true);
	GetCharacterMovement()->StopMovementImmediately();
	Rig.born();
}

/** The real ground under a foot, rubble and stairs too. */
bool AVillageGolem::GroundAt(const V3& Near, double& Z, V3& Normal) const
{
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemFoot), false);
	Q.AddIgnoredActor(this);
	if (const APlayerController* PC = GetWorld()->GetFirstPlayerController()) if (PC->GetPawn()) Q.AddIgnoredActor(PC->GetPawn());
	// A foot that stands asks for the same place again and again.
	for (const FStep& S : Known) if (Clock < S.Until && FMath::Square(S.At.x - Near.x) + FMath::Square(S.At.y - Near.y) < 2.0 * 2.0 && FMath::Abs(S.Feet - (GetActorLocation().Z - 0.5 * Tall)) < 6.0)
	{
		if (!S.bAny) return false;
		Z = S.Z - (S.Normal.z > 0.2 ? (S.Normal.x * (Near.x - S.At.x) + S.Normal.y * (Near.y - S.At.y)) / S.Normal.z : 0.0);
		Normal = S.Normal;
		return true;
	}
	const double Feet = GetActorLocation().Z - 0.5 * Tall;
	FStep& New = Known[NextKnown = (NextKnown + 1) % UE_ARRAY_COUNT(Known)];
	New.At = Near; New.Feet = Feet; New.Until = Clock + 0.3; New.bAny = false;
	FHitResult Hit;
	if (!GetWorld()->LineTraceSingleByChannel(Hit, FVector(Near.x, Near.y, Feet + 24.0), FVector(Near.x, Near.y, Feet - 22.0), ECC_Pawn, Q) || Hit.bStartPenetrating) return false;
	Z = Hit.ImpactPoint.Z;
	Normal = To(Hit.ImpactNormal);
	New.Z = Z; New.Normal = Normal; New.bAny = true;
	return true;
}

RigInput AVillageGolem::Senses() const
{
	RigInput In;
	In.p = To(GetActorLocation() - FVector(0, 0, 0.5 * Tall));
	// The capsule hovers a little above what it stands on.
	if (GetCharacterMovement()->IsMovingOnGround()) In.p.z -= GetCharacterMovement()->CurrentFloor.GetDistanceToFloor();
	In.yaw = FMath::DegreesToRadians(GetActorRotation().Yaw);
	In.v = To(GetVelocity());
	In.turn = WantTurn;
	In.falls = bCarried || (GetCharacterMovement()->IsFalling() && FMath::Abs(GetVelocity().Z) > 60.0);
	In.carried = bCarried;
	In.wants = Wants;
	In.wants.kind = (int)Stock; In.wants.worker = bWorker;
	In.wants.speed = GetVelocity().Size2D() / 100.0; In.wants.turn = WantTurn; In.wants.holds = bHolds;
	In.seen = bAims; In.aim = To(AimAt);
	In.tempo = Tempo; In.shift[0] = Shift[0]; In.shift[1] = Shift[1];
	In.holds = bHolds; In.loadWide = LoadWide;
	In.looks = bLooks; In.look = To(LookAt);
	return In;
}

double AVillageGolem::Spent = 0.0, AVillageGolem::SpentJoints = 0.0;

void AVillageGolem::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	const double Since = FPlatformTime::Seconds();
	ON_SCOPE_EXIT { Spent += 1000.0 * (FPlatformTime::Seconds() - Since); };
	Clock += DeltaTime;
	UCharacterMovementComponent* Move = GetCharacterMovement();
	if (!IsBorn() || bCarried) WantSpeed = WantTurn = 0.0;
	if (WantTurn != 0.0) AddActorWorldRotation(FRotator(0.0, FMath::RadiansToDegrees(WantTurn) * DeltaTime, 0.0));
	Move->MaxWalkSpeed = (float)FMath::Max(1.0, 100.0 * WantSpeed);
	if (WantSpeed > 0.01) AddMovementInput(GetActorForwardVector(), 1.0f);
	// Whoever stands still is moved by nothing; it looks a few times a second whether its floor is still there.
	const bool bStands = WantSpeed <= 0.01 && !bCarried && Move->IsMovingOnGround() && Move->Velocity.SizeSquared() < 1.0 && Move->PendingLaunchVelocity.IsZero();
	if ((Floored += DeltaTime) > 0.2) { Floored = 0.0; Move->bForceNextFloorCheck = true; }
	Move->SetComponentTickEnabled(!bStands || Floored == 0.0);

	if (!Parts.Num())
	{
		if (!Making.IsValid() || !Making.IsCompleted() || !Village.IsValid()) return;
		Looks = Making.GetResult();
		bPlain = false;
		Assemble(*Looks);
		Making = {};
	}
	const APlayerCameraManager* Camera = GetWorld()->GetFirstPlayerController() ? GetWorld()->GetFirstPlayerController()->PlayerCameraManager : nullptr;
	const double Far = Camera ? FVector::Dist(Camera->GetCameraLocation(), GetActorLocation()) : 0.0;
	if (const bool bFarOff = Far > (bPlain ? 480.0 : 560.0); bFarOff != bPlain && Looks.IsValid())
	{
		bPlain = bFarOff;
		for (int32 K = 0; K < NumLimbs; ++K) Parts[K]->SetMesh(Looks->Skin[bPlain][K]);
		for (int32 K = 0; K < Paints.Num(); ++K) if (Looks->Paint[bPlain][PaintOf[K]].IsValid()) Paints[K]->SetMesh(Looks->Paint[bPlain][PaintOf[K]]);
	}
	// Far away, and where it is not drawn, its joints are seen to less often, and not at all where nobody can make them out.
	const bool bSeldom = !bCarried && (Far > 1600.0 || (Clock > 1.0 && !Parts[0]->WasRecentlyRendered(0.4f)));
	if (const float Every = bSeldom ? 0.045f : 0.0f; Move->PrimaryComponentTick.TickInterval != Every) Move->SetComponentTickIntervalAndCooldown(Every);
	Behind += DeltaTime;
	if (Rig.whole() && (Far > 7000.0 || (bSeldom && Behind < 0.045))) { if (Far > 7000.0) { Behind = 0.0; Follow(); } return; }
	Sensed = Senses();
	bDue = true;                                                    // the keeper does it for all of them together
}

void AVillageGolem::Pose()
{
	const RigInput& In = Sensed;
	static const GolemMotion Still;
	const auto Floor = [this](const V3& N, double& Z, V3& Up) { return GroundAt(N, Z, Up); };
	// In steps short enough for the springs, also when the game is slow.
	const int32 Steps = FMath::Clamp(FMath::CeilToInt32(Behind / 0.0222), 1, 5);
	for (int32 K = 1; K <= Steps; ++K)
	{
		RigInput I = In;
		const double Ago = Behind * (1.0 - (double)K / Steps);
		I.p = I.p - I.v * Ago; I.yaw -= I.turn * Ago; I.wants.beat -= UE_TWO_PI * I.tempo * Ago; I.wants.music -= UE_PI * Ago / 0.48;
		Rig.step(FMath::Min(Behind, 0.111) / Steps, I, Motion ? *Motion : Still, Floor);
	}
	Behind = 0.0;
}

void AVillageGolem::Show()
{
	const RigInput& In = Sensed;
	bDue = false;
	const GolemPose& P = Rig.pose();
	// All of its parts are told where they go, and then moved in one pass.
	const auto Put = [](USceneComponent* C, const V3& Where, const Basis& Turn) { C->SetRelativeLocation_Direct(At(Where)); C->SetRelativeRotation_Direct(At(Turn).Rotator()); };
	for (int32 K = 0; K < NumLimbs; ++K) Put(Parts[K], P.at[K], P.turn[K]);
	if (ToolPart)
	{
		Put(ToolPart, P.tool, P.toolTurn);
		if (ToolPart->IsVisible() != Rig.whole()) ToolPart->SetVisibility(Rig.whole());
	}
	Eyes->SetRelativeScale3D_Direct(FVector(1.0, 1.0, P.lids));
	Eyes->SetRelativeLocation_Direct(FVector(0.15, P.gaze.x, P.gaze.y + EyeHigh * (1.0 - P.lids)));
	Ground->SetRelativeLocation_Direct(At(In.p));
	Ground->SetRelativeRotation_Direct(FRotator(0.0, FMath::RadiansToDegrees(In.yaw), 0.0));
	Ground->UpdateComponentToWorld();
	for (int32 I = 0; I < 2; ++I)
	{
		if (P.footDown[I] && bWasDown[I]) { Slid += (P.sole[I] - WasSole[I]).length(); ++Stood; }
		bWasDown[I] = P.footDown[I]; WasSole[I] = P.sole[I];
	}
}

// ---- Their keeper ----------------------------------------------------------------------------------------------------------

AVillageGolemKeeper::AVillageGolemKeeper()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PostPhysics;                    // what they carry follows their hands
}

void AVillageGolemKeeper::Begin(AVillageActor* InVillage, bool bKeep)
{
	Village = InVillage;
	bKeeps = bKeep;
	Dice = Random((uint64_t)FMath::Rand32() * 7919u + 13u);
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *(FVillageTextures::DataFolder() / TEXT("golems.bin")), FILEREAD_Silent) || !Minds.read(Bytes.GetData(), Bytes.Num()))
		UE_LOG(LogVillage, Warning, TEXT("There is no golems.bin in %s, so golems only stand about: run scripts/export_unreal_village.py again."), *FVillageTextures::DataFolder());
	if (!FFileHelper::LoadFileToArray(Bytes, *(FVillageTextures::DataFolder() / TEXT("golembody.bin")), FILEREAD_Silent) || !Motion.read(Bytes.GetData(), Bytes.Num()))
		UE_LOG(LogVillage, Warning, TEXT("There is no golembody.bin in %s, so golems hardly move: run scripts/export_unreal_village.py again."), *FVillageTextures::DataFolder());
	if (bKeeps) Read();
}

void AVillageGolemKeeper::EndPlay(const EEndPlayReason::Type Reason)
{
	if (bKeeps) Write();
	Super::EndPlay(Reason);
}

double AVillageGolemKeeper::TotalKg() const { double Sum = 0.0; for (const double B : Bank) Sum += B; return Sum; }
int32 AVillageGolemKeeper::NumOf(village::Stock S, bool bWorker) const { int32 N = 0; for (const AVillageGolem* G : Golems) N += G && G->Stock == S && G->bWorker == bWorker; for (const FKept& K : Waiting) N += K.Stock == S && K.bWorker == bWorker; return N; }
int32 AVillageGolemKeeper::NumWorkers() const { int32 N = 0; for (const AVillageGolem* G : Golems) N += G && G->bWorker; for (const FKept& K : Waiting) N += K.bWorker; return N; }

bool AVillageGolemKeeper::TakeEarned(TArray<TPair<village::Stock, double>>& Out)
{
	Out.Reset();
	for (int32 S = 0; S < NumStocks; ++S) if (Earned[S] > 0.0) { Out.Emplace((village::Stock)S, Earned[S]); Earned[S] = 0.0; }
	return Out.Num() > 0;
}

double AVillageGolemKeeper::Salvage(const FVillageGrip& Grip, village::Stock& Of, village::Material& Cleared)
{
	Cleared = village::NumMaterials;
	if (!Village.IsValid()) return 0.0;
	uint8 M = 0;
	bool bGone = false;
	const double Kg = Village->Remove(Grip, M, bGone);
	if (bGone) { Cleared = (village::Material)M; return 0.0; }       // out of the way, and nothing for it
	if (Kg <= 0.0) return 0.0;
	Of = stockOf((village::Material)M);
	Credit(Of, Kg * Salvaged);
	return Kg * Salvaged;
}

bool AVillageGolemKeeper::CanMake(village::Stock S, bool bWorker, FString* Why) const
{
	if (Golems.Num() + Waiting.Num() >= Most) { if (Why) *Why = FString::Printf(TEXT("%d golems at most"), Most); return false; }
	if (bWorker && NumWorkers() >= MostWorkers) { if (Why) *Why = FString::Printf(TEXT("%d workers at most"), MostWorkers); return false; }
	if (Kg(S) + 1e-6 < Price(bWorker)) { if (Why) *Why = FString::Printf(TEXT("%.0f kg more"), FMath::CeilToDouble(Price(bWorker) - Kg(S))); return false; }
	return true;
}

bool AVillageGolemKeeper::FreeSpot(const FVector& Near, double Far, FVector& Feet) const
{
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemSpot), false);
	const APawn* Person = GetWorld()->GetFirstPlayerController() ? GetWorld()->GetFirstPlayerController()->GetPawn() : nullptr;
	if (Person) Q.AddIgnoredActor(Person);
	int32 No[5] = {};
	for (int32 Try = 0; Try < 60; ++Try)
	{
		const double A = FMath::FRandRange(0.0, UE_TWO_PI), D = Far * Try / 60.0;
		const FVector P = Near + FVector(D * FMath::Cos(A), D * FMath::Sin(A), 0.0);
		FHitResult Hit;
		if (!GetWorld()->LineTraceSingleByChannel(Hit, P + FVector(0, 0, 110.0), P - FVector(0, 0, 260.0), ECC_Pawn, Q) || Hit.bStartPenetrating || Hit.ImpactNormal.Z < 0.75) { ++No[0]; continue; }
		const FVector Middle = Hit.ImpactPoint + FVector(0, 0, 0.5 * AVillageGolem::Tall + 3.0);
		if (GetWorld()->OverlapBlockingTestByChannel(Middle, FQuat::Identity, ECC_Pawn, FCollisionShape::MakeCapsule(AVillageGolem::Wide + 4.0f, 0.5f * AVillageGolem::Tall), Q)) { ++No[1]; continue; }
		if (GetWorld()->LineTraceTestByChannel(Near + FVector(0, 0, 60.0), Middle + FVector(0, 0, 20.0), ECC_Pawn, Q)) { ++No[2]; continue; }        // behind a wall
		if (Person && FVector::Dist2D(Person->GetActorLocation(), Middle) < 75.0) { ++No[3]; continue; }
		bool bNear = false;
		for (const AVillageGolem* G : Golems) bNear |= G && FVector::DistSquared(G->GetActorLocation(), Middle) < FMath::Square(55.0);
		if (bNear) { ++No[4]; continue; }
		Feet = Hit.ImpactPoint;
		return true;
	}
	UE_LOG(LogVillage, Log, TEXT("[Golems] no room about %s: %d times no ground, %d something there, %d behind a wall, %d too near the person, %d too near another"), *Near.ToCompactString(), No[0], No[1], No[2], No[3], No[4]);
	return false;
}

AVillageGolem* AVillageGolemKeeper::Spawn(const FKept& K, const FVector& Feet, double Yaw, bool bBorn)
{
	FActorSpawnParameters How;
	How.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
	How.ObjectFlags |= RF_Transient;
	AVillageGolem* G = GetWorld()->SpawnActor<AVillageGolem>(Feet + FVector(0, 0, 0.5 * AVillageGolem::Tall + 2.0), FRotator(0.0, Yaw, 0.0), How);
	if (!G) return nullptr;
	G->Make(K.Stock, K.Salt, Village.Get(), bBorn, K.bWorker);
	G->Motion = &Motion;
	G->Called = K.Called;
	Golems.Add(G);
	Loads.Add(INDEX_NONE);
	LoadParts.AddDefaulted();
	LoadFrom.AddDefaulted();
	LoadAt.Add(-9.0);
	Lost.Add(0.0);
	Works.AddDefaulted();
	Speaks.Add(0.0);
	Guided.Add(0);
	Soul S = K.Soul;
	S.kind = (int)K.Stock; S.worker = K.bWorker; S.seeks = 100 + (int)K.Stock;
	S.p = Flat(Feet);
	S.h = FMath::DegreesToRadians(Yaw);
	S.hold = false; S.load = -1; S.stun = S.fear = 0; S.v = S.turn = 0;
	const Soul Fresh;                                                      // places and others that it knew in another village are not here
	std::copy(std::begin(Fresh.known), std::end(Fresh.known), std::begin(S.known)); std::copy(std::begin(Fresh.others), std::end(Fresh.others), std::begin(S.others));
	S.eye = Fresh.eye; S.hasRock = false;
	GolemYard::hang(S);
	Yard.add(S);
	if (bBorn) { OnSound.Broadcast(Feet, K.Stock, ESound::Born, 1.0); if (Village.IsValid()) Village->AddDust(Feet + FVector(0, 0, 12), FVector::UpVector, (int32)skinOf(K.Stock), 1.0); }
	return G;
}

AVillageGolem* AVillageGolemKeeper::Buy(village::Stock S, bool bWorker, const FVector& Before, double Yaw)
{
	FVector Feet;
	if (!CanMake(S, bWorker) || !Village.IsValid() || !Village->IsReady() || !FreeSpot(Before, 400.0, Feet)) return nullptr;
	FKept K;
	K.Stock = S;
	K.bWorker = bWorker;
	K.Salt = hashOf((uint64)FMath::Rand32() << 20 ^ FPlatformTime::Cycles64(), ++Made) >> 12;       // as many bits as a number in the file keeps
	// A mind of its own: one of its kind that no other golem has, while there are any.
	const int32 Each = MindsOf(bWorker), From = FirstMind(S, bWorker);
	TArray<int32> Free;
	for (int32 Used = 0; Free.Num() == 0; ++Used)
		for (int32 E = 0; E < Each; ++E)
		{
			int32 N = 0;
			for (const Soul& Q : Yard.souls) N += Q.mind == From + E;
			if (N == Used) Free.Add(From + E);
		}
	K.Soul.mind = Free[FMath::RandHelper(Free.Num())];
	for (int32 Try = 0; Try < 30; ++Try)
	{
		K.Called = Names[FMath::RandHelper(UE_ARRAY_COUNT(Names))];
		if (!Golems.ContainsByPredicate([&](const AVillageGolem* G) { return G && G->Called == K.Called; })) break;
	}
	K.Soul.energy = 1.0; K.Soul.company = 0.9; K.Soul.play = 0.7; K.Soul.wander = 0.4;             // it wants to meet everyone
	if (!Golems.Num()) { Middle = Feet; Yard.hasHeap = false; }
	AVillageGolem* G = Spawn(K, Feet, Yaw, true);
	if (G) { Bank[(int32)S] -= Price(bWorker); bDirty = true; Write(false); }
	return G;
}

double AVillageGolemKeeper::Reclaim(int32 I)
{
	AVillageGolem* G = Golem(I);
	if (!G) return 0.0;
	Drop(I);
	const village::Stock S = G->Stock;
	const double Much = Price(G->bWorker);
	const FVector P = G->GetActorLocation();
	if (Village.IsValid()) for (int32 K = 0; K < 3; ++K) Village->AddDust(P + FVector(0, 0, 22.0 * (K - 1)), FVector::UpVector, (int32)skinOf(S), 1.0);
	OnSound.Broadcast(P, S, ESound::Stone, 1.0);
	G->Destroy();
	Forget(I);
	Credit(S, Much);
	Write(false);
	return Much;
}

bool AVillageGolemKeeper::PickUp(int32 I)
{
	AVillageGolem* G = Golem(I);
	if (!G || !G->IsBorn() || Carried.IsValid()) return false;
	Drop(I);
	G->SetCarried(true);
	Carried = G;
	Soul& S = Yard.souls[I];
	S.fondYou = FMath::Min(1.0, S.fondYou + 0.08);
	S.company = FMath::Max(0.0, S.company - 0.2);
	S.joy = FMath::Min(1.0, S.joy + 0.45 * S.fondYou);
	OnSound.Broadcast(G->Face(), G->Stock, ESound::Voice, 1.0);
	return true;
}

void AVillageGolemKeeper::Carry(const FVector& Eyes, const FVector& To, double Yaw)
{
	AVillageGolem* G = Carried.Get();
	if (!G) return;
	// Not into a wall: as far as there is room.
	FVector P = To;
	FHitResult Hit;
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemCarry), false);
	Q.AddIgnoredActor(G);
	if (GetWorld()->GetFirstPlayerController() && GetWorld()->GetFirstPlayerController()->GetPawn()) Q.AddIgnoredActor(GetWorld()->GetFirstPlayerController()->GetPawn());
	if (GetWorld()->SweepSingleByChannel(Hit, Eyes, To, FQuat::Identity, ECC_Pawn, FCollisionShape::MakeSphere(AVillageGolem::Wide), Q)) P = Hit.Location;
	G->SetActorLocationAndRotation(P, FRotator(0.0, Yaw, 0.0), false, nullptr, ETeleportType::TeleportPhysics);
	G->Follow();
}

void AVillageGolemKeeper::PutDown(const FVector& Push)
{
	AVillageGolem* G = Carried.Get();
	Carried.Reset();
	if (!G) return;
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemPut), false);
	Q.AddIgnoredActor(G);
	if (GetWorld()->GetFirstPlayerController() && GetWorld()->GetFirstPlayerController()->GetPawn()) Q.AddIgnoredActor(GetWorld()->GetFirstPlayerController()->GetPawn());
	FVector Feet;
	if (GetWorld()->OverlapBlockingTestByChannel(G->GetActorLocation(), FQuat::Identity, ECC_Pawn, FCollisionShape::MakeCapsule(AVillageGolem::Wide, 0.5f * AVillageGolem::Tall), Q) && FreeSpot(G->GetActorLocation(), 300.0, Feet))
		G->TeleportTo(Feet + FVector(0, 0, 0.5 * AVillageGolem::Tall + 2.0), G->GetActorRotation(), false, true);
	G->SetCarried(false, Push);
	if (const int32 I = Golems.IndexOfByKey(G); I != INDEX_NONE)
	{
		Drop(I);
		Works[I] = FWork();
		if (Push.Size2D() > 250.0) { Soul& S = Yard.souls[I]; S.fear = FMath::Min(1.0, S.fear + 0.35); S.fondYou = FMath::Max(0.0, S.fondYou - 0.1); OnSound.Broadcast(G->Face(), G->Stock, ESound::Voice, -1.0); }
	}
}

void AVillageGolemKeeper::Forget(int32 I)
{
	Golems.RemoveAt(I); Loads.RemoveAt(I); LoadParts.RemoveAt(I); LoadFrom.RemoveAt(I); LoadAt.RemoveAt(I); Lost.RemoveAt(I); Works.RemoveAt(I); Speaks.RemoveAt(I); Guided.RemoveAt(I);
	Yard.remove(I);
	Events.clear();                             // they speak of golems by their number
}

void AVillageGolemKeeper::Arrive(const FVector& Where)
{
	Home = FVector(Where.X, Where.Y, 0.0);
	Middle = Where;
	Yard.hasHeap = false;
	ReadBuilt();
	const TArray<FKept> Come = MoveTemp(Waiting);
	Waiting.Reset();
	TArray<float> Fond = MoveTemp(KeptFond);
	const double Began = FPlatformTime::Seconds();
	for (const FKept& K : Come)
	{
		FVector Feet;
		if (!FreeSpot(Where, 520.0, Feet) && !FreeSpot(Where, 1200.0, Feet)) Feet = Where;
		Spawn(K, Feet, FMath::FRandRange(-180.0, 180.0), false);
	}
	const int32 N = Golems.Num();
	if (Fond.Num() == N * N) for (int32 A = 0; A < N; ++A) for (int32 B = 0; B < N; ++B) Yard.bond(A, B).fond = Fond[A * N + B];
	if (N) UE_LOG(LogVillage, Log, TEXT("%d golems came along, made in %.0f ms."), N, 1000.0 * (FPlatformTime::Seconds() - Began));
}

void AVillageGolemKeeper::Leave()
{
	WriteBuilt();
	Keep(Waiting, KeptFond);
	for (AVillageGolem* G : Golems) if (G) G->Destroy();
	Golems.Reset(); Loads.Reset(); LoadParts.Reset(); LoadFrom.Reset(); LoadAt.Reset(); Lost.Reset(); Stones.Reset(); Works.Reset(); Speaks.Reset(); Guided.Reset(); Events.clear(); Carried.Reset();
	Yard = GolemYard();
	if (bKeeps) Write();
}

/** Everyone as they are now, those who wait for a village first. */
void AVillageGolemKeeper::Keep(TArray<FKept>& Out, TArray<float>& Fond) const
{
	if (Waiting.Num()) { if (&Out != &Waiting) { Out = Waiting; Fond = KeptFond; } return; }
	TArray<FKept> All;
	for (int32 I = 0; I < Golems.Num(); ++I) if (Golems[I]) All.Add({ Golems[I]->Stock, Golems[I]->Salt, Golems[I]->Called, Yard.souls[I], Golems[I]->bWorker });
	Fond.Reset();
	for (int32 A = 0; A < Golems.Num(); ++A) for (int32 B = 0; B < Golems.Num(); ++B) Fond.Add((float)Yard.bond(A, B).fond);
	Out = MoveTemp(All);
}

void AVillageGolemKeeper::Drop(int32 I)
{
	if (Loads[I] != INDEX_NONE && Village.IsValid() && IsLoad(I)) Village->PutDown(Loads[I], FVector::ZeroVector);
	Loads[I] = INDEX_NONE;
	Works[I].Bags = -1.0;
	Yard.souls[I].hold = false; Yard.souls[I].load = -1;
	if (Golems[I]) Golems[I]->bHolds = false;
}

/** What a worker takes goes into the bank, for four fifths of its weight as with the person. */
void AVillageGolemKeeper::Stow(int32 I)
{
	AVillageGolem* G = Golems[I];
	uint8 M = 0;
	const double Kg = Village->RemoveTaken(Loads[I], M);
	const village::Stock Of = stockOf((village::Material)M);
	if (static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog")); bLog) UE_LOG(LogVillage, Log, TEXT("[Golems] %s takes %.1f kg of %s"), *G->Called, Kg, *FString(nameOf(Of)));
	if (Kg > 0.0 && Of != village::Stock::Count) { Credit(Of, Kg * Salvaged); Earned[(int32)Of] += Kg * Salvaged; Mined += Kg * Salvaged; }
	OnSound.Broadcast(G->GetActorLocation(), G->Stock, ESound::Stone, 0.4);
	Loads[I] = INDEX_NONE; Works[I].Bags = -1.0; G->bHolds = false;
	--Works[I].Takes; Works[I].Tried.Reset();
}

int32 AVillageGolemKeeper::MindsOf(bool bWorker) const { return Minds.valid() ? Minds.perKind(bWorker) : bWorker ? 4 : 8; }
/** Without their file it is still remembered which mind is whose. */
int32 AVillageGolemKeeper::FirstMind(village::Stock S, bool bWorker) const { return Minds.valid() ? Minds.first((int)S, bWorker) : (bWorker ? 8 * NumStocks + 4 * (int32)S : 8 * (int32)S); }

bool AVillageGolemKeeper::IsLoad(int32 I) const
{
	return Village.IsValid() && Village->Pieces.IsValidIndex(Loads[I]) && Village->Pieces[Loads[I]].bTaken && Village->Pieces[Loads[I]].Part.IsValid() && Village->Pieces[Loads[I]].Part == LoadParts[I];
}

int32 AVillageGolemKeeper::Seen(const FVector& Eyes, const FVector& Way, double Reach) const
{
	int32 Best = INDEX_NONE;
	double Far = Reach;
	for (int32 I = 0; I < Golems.Num(); ++I)
	{
		if (!Golems[I] || Golems[I] == Carried.Get()) continue;
		const FVector C = Golems[I]->GetActorLocation();
		FVector A, B;
		FMath::SegmentDistToSegmentSafe(Eyes, Eyes + Way * Reach, C - FVector(0, 0, 24), C + FVector(0, 0, 26), A, B);
		const double D = FVector::Dist(Eyes, A);
		if (FVector::Dist(A, B) < 19.0 && D < Far) { Far = D; Best = I; }
	}
	FHitResult Hit;
	if (Best != INDEX_NONE && Village.IsValid() && Village->Trace(Eyes, Way, Far - 8.0, Hit)) return INDEX_NONE;
	return Best;
}

FString AVillageGolemKeeper::Describe(int32 I) const
{
	if (!Golems.IsValidIndex(I) || !Golems[I]) return FString();
	const Soul& S = Yard.souls[I];
	// What it does can only be read off its movements, as with anyone.
	int32 Most0 = 0;
	for (int32 K = 0; K < NumMoves; ++K) if (S.words[K] > S.words[Most0]) Most0 = K;
	FString With;
	if (V2 P; S.eye < GolemNear && S.others[S.eye] >= 0 && S.others[S.eye] < Golems.Num() && Golems[S.others[S.eye]]) With = Golems[S.others[S.eye]]->Called;
	else if (S.eye == GolemNear) With = TEXT("you");
	const auto To = [&](const TCHAR* Does, const TCHAR* Joins) { return With.IsEmpty() ? FString(Does) : FString::Printf(TEXT("%s%s%s"), Does, Joins, *With); };
	FString Does;
	const FString Stuff = FString(nameOf(Golems[I]->Stock)).ToLower();
	switch ((village::Move)Most0)
	{
	case village::Move::Hail: Does = To(TEXT("waves"), TEXT(" to ")); break;
	case village::Move::Talk: Does = To(TEXT("talks"), TEXT(" to ")); break;
	case village::Move::Point: Does = To(TEXT("shows where something is"), TEXT(", to ")); break;
	case village::Move::Heed: Does = To(TEXT("listens"), TEXT(" to ")); break;
	case village::Move::Laugh: Does = To(TEXT("laughs"), TEXT(" with ")); break;
	case village::Move::Palms: Does = To(TEXT("claps hands"), TEXT(" with ")); break;
	case village::Move::Guard: case village::Move::Strike: case village::Move::Duck: Does = To(TEXT("spars"), TEXT(" with ")); break;
	case village::Move::Step: case village::Move::Whirl: Does = TEXT("dances"); break;
	case village::Move::Sit: Does = S.energy < 0.4 ? TEXT("rests, it is tired") : TEXT("sits a while"); break;
	case village::Move::Stoop: Does = TEXT("picks something up"); break;
	case village::Move::Bear: Does = S.hold ? TEXT("carries a stone") : TEXT("holds out its hands"); break;
	case village::Move::Cower: Does = TEXT("is frightened"); break;
	case village::Move::Hug: Does = To(TEXT("gives a hug"), TEXT(" to ")); break;
	case village::Move::Swing: Does = TEXT("breaks ") + Stuff; break;
	case village::Move::Ponder: Does = TEXT("ponders"); break;
	case village::Move::Cheer: Does = TEXT("cheers"); break;
	default: Does = S.worker ? (S.hasRock ? TEXT("is on its way to ") : TEXT("finds nothing in reach of ")) + Stuff : S.fear > 0.45 ? TEXT("is frightened") : S.energy < 0.25 ? TEXT("is tired") : S.play > 0.75 ? TEXT("wants to play") : S.company > 0.75 ? TEXT("looks for company") : S.wander > 0.7 ? TEXT("wants to go places") : S.fondYou > 0.8 ? TEXT("is glad you are here") : TEXT("is content");
	}
	return FString::Printf(TEXT("%s, %s %s: %s"), *Golems[I]->Called, *Stuff, Golems[I]->bWorker ? TEXT("worker") : TEXT("golem"), *Does);
}

void AVillageGolemKeeper::Push(int32 I, const FVector& Way)
{
	if (!Golems.IsValidIndex(I) || !Golems[I]) return;
	Soul& S = Yard.souls[I];
	S.fondYou = FMath::Max(0.0, S.fondYou - 0.2);
	S.fear = FMath::Min(1.0, S.fear + 0.6);
	S.stun = 1.0;
	Drop(I);
	Golems[I]->Knock(Way.GetSafeNormal2D() * 260.0, 50.0, true);
	OnSound.Broadcast(Golems[I]->Face(), Golems[I]->Stock, ESound::Voice, -1.0);
}

bool AVillageGolemKeeper::Smash(int32 I, const FVector& Way, EVillageTool Tool, double Power)
{
	AVillageGolem* G = Golem(I);
	if (!G || !G->IsBorn() || G->bCarried || !Village.IsValid()) return false;
	const village::Stock Of = G->Stock;
	const double Bites = Power * FMath::Clamp(village::Structure::grip((village::Tool)Tool, village::stuffOf(skinOf(Of)).family), 0.6, 1.3), Holds = G->bWorker ? 4.0 : 2.3;
	const FVector P = G->GetActorLocation(), Aside = Way.GetSafeNormal2D();
	G->Cracked += Bites;
	OnSound.Broadcast(P, Of, ESound::Stone, 1.0);
	if (G->Cracked < Holds)
	{
		Village->AddDust(P + FVector(0, 0, 8), -Way, (int32)skinOf(Of), 0.8);
		Push(I, Way);
		return false;
	}
	// The others see it, and tell of it: that a place is dangerous is something they know.
	const V2 Place = Flat(P);
	for (int32 J = 0; J < Golems.Num(); ++J)
	{
		Soul& S = Yard.souls[J];
		const double Far = (S.p - Place).length();
		if (J == I || Far > 8.0) continue;
		S.fear = FMath::Min(1.0, S.fear + 1.0 - 0.09 * Far);
		S.fondYou = FMath::Max(0.0, S.fondYou - 0.15 - 0.35 * Yard.bond(J, I).fond);
		S.know[1] = Place; S.known[1] = 1.0;
	}
	const double Much = Price(G->bWorker);
	const bool bLight = village::stuffOf(skinOf(Of)).density < 1.0;
	Drop(I);
	G->Destroy();
	Forget(I);
	Village->Scatter(P, (uint8)Of, Much, (bLight ? 14 : 9) + (Much > 200.0 ? 7 : 0), Aside * (90.0 + 80.0 * Power));
	bDirty = true;
	Write(false);
	return true;
}

void AVillageGolemKeeper::SetApart(bool bOn)
{
	if (bOn == bApart && !bOn) return;
	const bool bAgain = bApart;
	bApart = bOn;
	if (bOn && bAgain) std::fill(std::begin(Bank), std::end(Bank), 0.0);       // another day: it begins with nothing
	else if (bOn)
	{
		std::copy(std::begin(Bank), std::end(Bank), std::begin(Aside.Bank));
		Aside.Waiting = MoveTemp(Waiting); Aside.Fond = MoveTemp(KeptFond);
		bKept = bKeeps; bKeeps = false;
		Aside.bFollow = bFollow; Aside.bDirty = bDirty;        // also whether they were told to stay, and a save that did not succeed
		std::fill(std::begin(Bank), std::end(Bank), 0.0);
	}
	else
	{
		std::copy(std::begin(Aside.Bank), std::end(Aside.Bank), std::begin(Bank));
		Waiting = MoveTemp(Aside.Waiting); KeptFond = MoveTemp(Aside.Fond);
		bKeeps = bKept;
	}
	if (bOn) { Waiting.Reset(); KeptFond.Reset(); }
	std::fill(std::begin(Earned), std::end(Earned), 0.0);
	bDirty = !bOn && Aside.bDirty;
	bFollow = bOn || Aside.bFollow;
}

bool AVillageGolemKeeper::Spend(village::Stock S, double Kg)
{
	if (S >= village::Stock::Count || Kg < 0.0 || Bank[(int32)S] < Kg - 0.001) return false;
	Bank[(int32)S] = FMath::Max(0.0, Bank[(int32)S] - Kg);
	bDirty = true;
	Write(false);
	return true;
}

FString AVillageGolemKeeper::BuiltFile() const { return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / FString::Printf(TEXT("Village/built_%s%s.json"), *Village->GetKey().Name(), bTryBuilt ? TEXT("_test") : TEXT(""))); }       // built_12.json in a village as ever, built_offices_12.json in an office park

void AVillageGolemKeeper::WriteBuilt()
{
	if (!Village.IsValid() || !Village->IsReady() || BuiltSeen == Village->BuiltChanges) return;
	BuiltSeen = Village->BuiltChanges;
	if (!bKeeps) return;
	TArray<AVillageActor::FBuilt> All;
	Village->GetBuilt(All);
	TArray<TSharedPtr<FJsonValue>> List;
	for (const AVillageActor::FBuilt& B : All)
	{
		const TSharedRef<FJsonObject> O = MakeShared<FJsonObject>();
		O->SetStringField(TEXT("stuff"), FString(nameOf((village::Stock)B.Stock)));
		O->SetStringField(TEXT("shape"), AVillageActor::BuildName(B.Shape));
		const FVector P = B.At.GetLocation();
		O->SetNumberField(TEXT("x"), P.X); O->SetNumberField(TEXT("y"), P.Y); O->SetNumberField(TEXT("z"), P.Z);
		O->SetNumberField(TEXT("turn"), B.At.Rotator().Yaw);
		if (B.Cells.Num()) { FString S; S.Reserve(B.Cells.Num()); for (const uint8 C : B.Cells) S.AppendChar(C ? TEXT('#') : TEXT('.')); O->SetStringField(TEXT("left"), S); }
		List.Add(MakeShared<FJsonValueObject>(O));
	}
	const TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>();
	Root->SetArrayField(TEXT("built"), List);
	FString Text;
	FJsonSerializer::Serialize(Root, TJsonWriterFactory<>::Create(&Text));
	const FString Name = BuiltFile(), Beside = Name + TEXT(".new");
	if (!FFileHelper::SaveStringToFile(Text, *Beside, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) || !IFileManager::Get().Move(*Name, *Beside, true))
	{
		BuiltSeen = Village->BuiltChanges - 1;                          // tried again before long
		UE_LOG(LogVillage, Warning, TEXT("Could not keep what is built in %s."), *Name);
	}
}

void AVillageGolemKeeper::ReadBuilt()
{
	if (!bKeeps || !Village.IsValid()) return;
	FString Text;
	TSharedPtr<FJsonObject> Root;
	const TArray<TSharedPtr<FJsonValue>>* List = nullptr;
	if (FFileHelper::LoadFileToString(Text, *BuiltFile(), FFileHelper::EHashOptions::None, FILEREAD_Silent) && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) && Root.IsValid() && Root->TryGetArrayField(TEXT("built"), List))
		for (const TSharedPtr<FJsonValue>& V : *List)
		{
			const TSharedPtr<FJsonObject>* O = nullptr;
			FString Of, Shape, Cells;
			double X = 0.0, Y = 0.0, Z = 0.0, Turn = 0.0;
			if (Village->NumBuilt() >= AVillageActor::MostBuilt || !V->TryGetObject(O) || !(*O)->TryGetStringField(TEXT("stuff"), Of) || !(*O)->TryGetStringField(TEXT("shape"), Shape)) continue;
			if (!(*O)->TryGetNumberField(TEXT("x"), X) || !(*O)->TryGetNumberField(TEXT("y"), Y) || !(*O)->TryGetNumberField(TEXT("z"), Z) || !(*O)->TryGetNumberField(TEXT("turn"), Turn)) continue;
			int32 S = 0, K = 0;
			while (S < NumStocks && Of != nameOf((village::Stock)S)) ++S;
			while (K < AVillageActor::NumBuilds && Shape != AVillageActor::BuildName(K)) ++K;
			if (S == NumStocks || K == AVillageActor::NumBuilds || FMath::Abs(X) > 1.0e6 || FMath::Abs(Y) > 1.0e6 || FMath::Abs(Z) > 1.0e6) continue;
			TArray<uint8> Left;
			if ((*O)->TryGetStringField(TEXT("left"), Cells)) for (const TCHAR C : Cells) Left.Add(C == TEXT('#'));
			Village->Build((uint8)S, K, FTransform(FRotator(0.0, Turn, 0.0), FVector(X, Y, Z)), Left.Num() ? &Left : nullptr);
		}
	BuiltSeen = Village->BuiltChanges;
}

void AVillageGolemKeeper::TryBuilt(double& Before, double& After)
{
	Before = After = 0.0;
	const bool bWas = bKeeps;
	bKeeps = bTryBuilt = true;
	BuiltSeen = Village->BuiltChanges - 1;
	WriteBuilt();
	uint8 Of;
	for (int32 I = 0; I < Village->Pieces.Num(); ++I) if (Village->Pieces[I].Part.IsValid() && Village->Pieces[I].Built != INDEX_NONE) Before += Village->TakeDown(I, Of);
	ReadBuilt();
	for (const AVillageActor::FPiece& Q : Village->Pieces) if (Q.Part.IsValid() && Q.Built != INDEX_NONE) After += Q.Kg;
	IFileManager::Get().Delete(*BuiltFile());
	bKeeps = bWas; bTryBuilt = false;
}

void AVillageGolemKeeper::Call(const FVector& To)
{
	bFollow = !bFollow;
	Middle = To;
	Yard.hasHeap = false;
	Settled = 0.0;
	if (bFollow) CalledAt = GetWorld()->GetTimeSeconds();
	bDirty = true;
}

/** How near things in its way are: what stands about, and the edge of the ground they keep to. */
void AVillageGolemKeeper::Feel(int32 I)
{
	AVillageGolem* G = Golems[I];
	const Soul& S = Yard.souls[I];
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemFeel), false);
	Q.AddIgnoredActor(G);
	if (S.hasRock && Works[I].Q.Piece != INDEX_NONE && Village->Pieces.IsValidIndex(Works[I].Q.Piece)) Q.AddIgnoredComponent(Village->Pieces[Works[I].Q.Piece].Part.Get());      // what it goes to is not in its way
	const FVector From = G->GetActorLocation() - FVector(0, 0, 4.0);                 // above what it can step over
	// Other threads look, and what they have seen is there in the next frame.
	for (int32 K = 0; K < GolemFeelers; ++K)
	{
		const double A = S.h + FeelerAngles[K];
		G->Feelers[K] = GetWorld()->AsyncLineTraceByChannel(EAsyncTraceType::Single, From, From + FVector(FMath::Cos(A), FMath::Sin(A), 0.0) * 100.0 * GolemFeels, ECC_Pawn, Q);
	}
	G->bFeels = true;
	G->FeltAt = S.p; G->FeltWay = S.h;
}

/** What the feelers of the last frame have met. */
void AVillageGolemKeeper::Felt()
{
	for (int32 I = 0; I < Golems.Num(); ++I)
	{
		AVillageGolem* G = Golems[I];
		if (!G->bFeels) continue;
		G->bFeels = false;
		Soul& S = Yard.souls[I];
		const V2 Off = G->FeltAt - Flat(Middle);
		for (int32 K = 0; K < GolemFeelers; ++K)
		{
			FTraceDatum Seen;
			if (!GetWorld()->QueryTraceData(G->Feelers[K], Seen)) continue;             // too long ago: what it felt before still counts
			const double A = G->FeltWay + FeelerAngles[K], Cx = FMath::Cos(A), Cy = FMath::Sin(A);
			double Far = GolemFeels;
			if (Seen.OutHits.Num() && Seen.OutHits[0].bBlockingHit && Seen.OutHits[0].ImpactNormal.Z < 0.6) Far = Seen.OutHits[0].Distance / 100.0;
			const double Round = S.worker ? WorkRoom + 3.0 : Room, B = Off.x * Cx + Off.y * Cy, D = B * B - (Off.x * Off.x + Off.y * Off.y - Round * Round);
			if (D > 0.0) Far = FMath::Min(Far, FMath::Max(0.0, FMath::Sqrt(D) - B));
			S.feel[K] = 1.0 - FMath::Clamp(Far, 0.0, GolemFeels) / GolemFeels;
		}
	}
}

/** Where everyone is, for the plain C++. */
void AVillageGolemKeeper::Settle()
{
	for (int32 I = 0; I < Golems.Num(); ++I)
	{
		Soul& S = Yard.souls[I];
		const AVillageGolem* G = Golems[I];
		S.p = Flat(G->GetActorLocation());
		S.v = G->bCarried ? 0.0 : G->GetVelocity().Size2D() / 100.0;
		S.h = FMath::DegreesToRadians(FRotator::NormalizeAxis(G->GetActorRotation().Yaw));
		if (S.hold && !IsLoad(I)) { Loads[I] = INDEX_NONE; S.hold = false; S.load = -1; }
	}
}

/** Which loose stones one has eyes for.  A worker strikes first, and then picks up some of what lies there; and nobody stands for ever about a stone that it cannot get. */
void AVillageGolemKeeper::Heed(int32 I)
{
	FWork& W = Works[I];
	Soul& S = Yard.souls[I];
	const double Time = GetWorld()->GetTimeSeconds();
	S.digs = S.worker && W.bHas && !(Time < W.Gathers && W.Takes > 0);
	for (auto It = W.Shuns.CreateIterator(); It; ++It) if (It->Value < Time) It.RemoveCurrent();
	S.shuns.clear();
	for (const TPair<int32, double>& Q : W.Shuns) S.shuns.push_back(Q.Key);
	double Far;
	int K = Yard.lies(I, Far);
	if (S.worker && W.bHas && !S.digs && Far > 1.8) { W.Gathers = -1.0; S.digs = true; K = -1; }       // nothing left near by: back to its rock
	if (K < 0 || S.hold || S.eye != 4) return;
	const int32 Id = Yard.stones[K].id;
	if (Far < 0.9 || W.Blocked > 0.6)
		if (double& T = W.Tried.FindOrAdd(Id); (T += GolemStep) > (S.worker ? 3.0 : 6.0)) { W.Tried.Remove(Id); W.Shuns.Add(Id, Time + 40.0); S.shuns.push_back(Id); }
	if (W.Tried.Num() > 40) W.Tried.Reset();
}

/** One that walks and gets nowhere: a worker takes to what is in its way, if that is its stuff, or goes another way; and at last it gets out as they do when they are lost. */
void AVillageGolemKeeper::Unblock(int32 I)
{
	FWork& W = Works[I];
	Soul& S = Yard.souls[I];
	AVillageGolem* G = Golems[I];
	const double Time = GetWorld()->GetTimeSeconds(), Was = W.Blocked;
	const bool bPushes = G->IsBorn() && !G->bCarried && S.stun <= 0.0 && G->WantSpeed > 0.2 && G->GetVelocity().Size2D() < 9.0;
	W.Blocked = bPushes ? W.Blocked + GolemStep : FMath::Max(0.0, W.Blocked - 0.5 * GolemStep);
	const auto Passes = [&](double At) { return Was < At && W.Blocked >= At; };
	static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog"));
	if (W.bHas && !Village->AreWallsBusy() && (Passes(1.0) || Passes(2.4)))
	{
		FHitResult Hit;
		FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemBlocked), false);
		for (const AVillageGolem* O : Golems) Q.AddIgnoredActor(O);
		if (const APlayerController* PC = GetWorld()->GetFirstPlayerController()) Q.AddIgnoredActor(PC->GetPawn());
		const FVector From = G->GetActorLocation(), Way = G->GetActorForwardVector();
		const bool bMet = GetWorld()->SweepSingleByChannel(Hit, From - Way * 12.0, From + Way * 45.0, FQuat::Identity, ECC_Pawn, FCollisionShape::MakeCapsule(14.0f, 28.0f), Q);
		AVillageActor::FQuarry New;
		if (bMet && Passes(1.0) && Village->QuarryOf(Hit.GetComponent(), (uint8)G->Stock, New))
		{
			New.At = Hit.bStartPenetrating ? From + Way * 35.0 : FVector(Hit.ImpactPoint);
			New.Stand = From;
			New.Way = { New.At };
			W.Q = New; W.Tries = W.Idle = 0.0; W.Blows = 0; W.Least = 1.0e9; W.Checks = Time + 0.5;
			S.digs = true; W.Gathers = -1.0;
		}
		else { Village->ShutWay(From + Way * 40.0); W.bHas = false; W.Next = Time; W.Vain = 0; }
		if (bLog) UE_LOG(LogVillage, Log, TEXT("[Golems] %s is blocked by %s: %s"), *G->Called, *Village->Describe(Hit.GetComponent()), W.bHas ? TEXT("strikes that") : TEXT("goes another way"));
	}
	FVector Feet;
	if (W.Blocked > 5.0 && Time > NextSpot)
	{
		NextSpot = Time + 0.15;
		if (!FreeSpot(G->GetActorLocation(), 260.0, Feet)) { NextSpot = Time + 1.5; return; }
		if (bLog) UE_LOG(LogVillage, Log, TEXT("[Golems] %s is stuck fast and gets out"), *G->Called);
		Drop(I);
		G->Reform(Feet);
		S.p = Flat(Feet);
		W.bHas = false; W.Next = Time; W.Blocked = 0.0;
		Village->AddDust(Feet + FVector(0, 0, 12), FVector::UpVector, (int32)skinOf(G->Stock), 1.0);
		OnSound.Broadcast(Feet, G->Stock, ESound::Born, 1.0);
	}
}

/** A worker looks for its own stuff. */
void AVillageGolemKeeper::Hunt(int32 I)
{
	FWork& W = Works[I];
	Soul& S = Yard.souls[I];
	AVillageGolem* G = Golems[I];
	const double Time = GetWorld()->GetTimeSeconds();
	// While a break is worked out the walls belong to that thread: they are looked at when it is done.
	const bool bWallsFree = !Village->AreWallsBusy();
	if (W.bHas && Time > W.Checks && bWallsFree)
	{
		W.Checks = Time + 0.5;
		const double Far = FVector::Dist2D(W.Q.At, G->GetActorLocation());
		const double Left = W.Q.Way.Num() > 1 ? FVector::Dist2D(W.Q.Way[0], G->GetActorLocation()) : Far;
		if (!S.digs) W.Idle = 0.0;                                      // it picks up what lies there, which is work too
		else if (Left < W.Least - 12.0) { W.Least = Left; W.Idle = 0.0; W.Tries = FMath::Max(0.0, W.Tries - 1.5); }
		else if (Far > 95.0) W.Tries += 0.5;
		else W.Tries = FMath::Max(0.0, W.Tries - 1.5);
		if (!Village->IsQuarryThere(W.Q)) { W.bHas = false; W.Next = Time + 0.3; }
		else if (W.Tries > 9.0 || (W.Idle += 0.5) > 12.0 || W.Blows > 24 || FVector::Dist2D(W.Q.At, Middle) > 100.0 * (WorkRoom + 4.0)) { if (W.Not.Num() > 12) W.Not.RemoveAt(0); W.Not.Add(W.Q.At); W.bHas = false; }
	}
	if (!W.bHas && Time > W.Next && !bHunted && bWallsFree)
	{
		bHunted = true;                                                 // one of them at a time: it takes a while to look
		W.Next = Time + 2.5 + 0.2 * I;                                  // not all in one frame
		TArray<FVector> Not = W.Not;
		bool bMore = false;
		for (int32 J = 0; J < Works.Num(); ++J) if (J != I && Works[J].bHas) Not.Add(Works[J].Q.At);        // each its own
		W.bHas = Village->FindQuarry((uint8)G->Stock, G->GetActorLocation() - FVector(0, 0, 0.5 * AVillageGolem::Tall), Middle, 100.0 * WorkRoom, Not, W.Q, bMore);
		W.Tries = 0.0; W.Blows = 0; W.Checks = Time + 0.5; W.Least = 1.0e9; W.Idle = 0.0;
		if (!W.bHas && bMore && ++W.Looks < 25) { W.Next = Time + 0.01; W.Vain = 0; S.hasRock = false; return; }      // goes on looking at once
		W.Looks = 0;
		if (!W.bHas && W.Not.Num()) W.Not.RemoveAt(0);
		W.Vain = W.bHas ? 0 : W.Vain + 1;
		W.Next += FMath::Min(2.0 * W.Vain, 8.0);
		if (static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog")); bLog) UE_LOG(LogVillage, Log, TEXT("[Golems] %s (%s) %s: wall %d, plant %d, piece %d, rest %d, %.1f m off"), *G->Called, *FString(nameOf(G->Stock)), W.bHas ? TEXT("goes for") : TEXT("finds nothing"), W.Q.Panel, W.Q.Plant, W.Q.Piece, W.Q.Rest, 0.01 * FVector::Dist2D(G->GetActorLocation(), W.Q.At));
	}
	if (static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog")); bLog && Beats % 75 == 0)
	{
		int32 Most1 = 0;
		for (int32 K = 1; K < NumMoves; ++K) if (S.words[K] > S.words[Most1]) Most1 = K;
		UE_LOG(LogVillage, Log, TEXT("[Golems] %s at %.1f %.1f: energy %.2f company %.2f play %.2f fear %.2f; goes %.2f m/s (is at %.2f), turns %.1f, mostly move %d (%.2f), looks at %d; %s, corner %d of its way %.1f m off, %.0f degrees; feels %.1f %.1f %.1f; guided %d, tries %.1f idle %.1f"),
			*G->Called, S.p.x, S.p.y, S.energy, S.company, S.play, S.fear, S.go, S.v, S.turn, Most1, S.words[Most1], S.eye, W.bHas ? TEXT("has a goal") : TEXT("has none"), W.Q.Way.Num(), (S.rock - S.p).length(),
			FMath::RadiansToDegrees(FMath::FindDeltaAngleRadians(S.h, FMath::Atan2(S.rock.y - S.p.y, S.rock.x - S.p.x))), S.feel[0], S.feel[GolemFeelers / 2], S.feel[GolemFeelers - 1], (int32)Guided[I], W.Tries, W.Idle);
	}
	S.hasRock = W.bHas;
	// Round a corner it goes for the corner first: for its network that is where its rock lies.
	while (W.bHas && W.Q.Way.Num() > 1 && !G->bCarried && (FVector::DistSquared2D(W.Q.Way[0], G->GetActorLocation()) < FMath::Square(45.0) || Village->IsWayFree(G->GetActorLocation(), W.Q.Way[1])))
	{
		W.Q.Way.RemoveAt(0);
		W.Least = 1.0e9;
	}
	if (W.bHas && W.Q.Way.Num() > 1)
	{
		// Always a little further off than it can strike, along its way.
		const V2 To = Flat(W.Q.Way[0]) - S.p;
		S.rock = S.p + To * (FMath::Max(1.1, To.length()) / FMath::Max(0.05, To.length()));
		S.rockHigh = 30.0;
	}
	else if (W.bHas)
	{
		S.rock = Flat(W.Q.At);
		// Right before its feet it could not strike it: then it strikes a little further in.
		if (const V2 To = S.rock - S.p; To.length() < 0.36) S.rock = S.p + (To.length() > 0.06 ? To * (0.36 / To.length()) : V2(0.36 * FMath::Cos(S.h), 0.36 * FMath::Sin(S.h)));
		S.rockHigh = FMath::Clamp(W.Q.At.Z - (G->GetActorLocation().Z - 0.5 * AVillageGolem::Tall), 5.0, 60.0);
	}
}

/** A worker's tool comes down on what it is after. */
void AVillageGolemKeeper::Blow(int32 I)
{
	FWork& W = Works[I];
	if (!W.bHas) return;
	AVillageGolem* G = Golems[I];
	const double Time = GetWorld()->GetTimeSeconds();
	const double Feet = G->GetActorLocation().Z - 0.5 * AVillageGolem::Tall;
	FVector Eyes(G->GetActorLocation().X, G->GetActorLocation().Y, W.Q.At.Z + 6.0), At = W.Q.At;
	if (W.Q.Piece != INDEX_NONE || W.Q.Rest != INDEX_NONE)
	{
		Eyes.Z = Feet + 44.0;                                           // down at what lies there, from where its tool comes
		if (!Village->AimAt(W.Q, Eyes, 125.0, At)) W.Blows += 7;        // in vain: before long it looks for something else
	}
	const FVector Way = (At - Eyes).GetSafeNormal();
	++W.Blows;
	W.Idle = 0.0;
	const int32 Skin = (int32)skinOf(G->Stock);
	static const EVillageTool Tools[] = { EVillageTool::Hammer, EVillageTool::Pickaxe, EVillageTool::Axe };
	// To work out a break takes a while, and the person's blows come first: one at a time, and not while something else is under way.
	const auto Broke = [&] { if (++W.Struck >= 2) { W.Struck = 0; W.Takes = 4; W.Gathers = Time + 10.0; } };       // two blows, and then it sees to what has come down
	const bool bReal = Time > StruckAt + 0.55 && Time > SwungAt + 1.2 && !Village->IsBusy();
	static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog"));
	if (bLog) UE_LOG(LogVillage, Log, TEXT("[Golems] %s (%s) blow %d%s on wall %d, plant %d, piece %d, rest %d, %.0f cm off, %.0f high; busy %d"), *G->Called, *FString(nameOf(G->Stock)), W.Blows, bReal ? TEXT(" (real)") : TEXT(""), W.Q.Panel, W.Q.Plant, W.Q.Piece, W.Q.Rest, FVector::Dist2D(G->GetActorLocation(), W.Q.At), W.Q.At.Z - G->GetActorLocation().Z + 40.0, Village->IsBusy());
	if (bReal && W.Q.bEave && Village->Strike(W.Q.Eave - W.Q.Down * 40.0, W.Q.Down, FVector::ForwardVector, Tools[(int32)toolOf(G->Stock)], 0.75, 70.0))
	{
		StruckAt = Time; W.Checks = Time + 1.1;
		Broke();
		Village->AddDust(W.Q.At, -Way, Skin, 0.35);
	}
	else if (bReal && !W.Q.bEave && Village->Strike(Eyes, Way, FVector::UpVector, Tools[(int32)toolOf(G->Stock)], 0.75, FVector::Dist(Eyes, At) + 45.0)) { StruckAt = Time; W.Checks = Time + 1.1; ++W.Blows; Broke(); }
	else { if (bReal) W.Blows += 5; Village->OnBlow.Broadcast(At, Skin, 0.3); Village->AddDust(At, -Way, Skin, 0.35); }       // nothing there: before long it looks elsewhere
}

/** Five times a second: what they see, and what their networks answer. */
void AVillageGolemKeeper::Think()
{
	const double Time = GetWorld()->GetTimeSeconds();
	const APlayerController* PC = GetWorld()->GetFirstPlayerController();
	const APawn* Person = PC ? PC->GetPawn() : nullptr;
	const int32 N = Golems.Num();
	Settle();
	// Where they belong: they come along when the person goes on.
	if (Person && bFollow)
	{
		const FVector To = Person->GetActorLocation() - Middle;
		if (const double Far = To.Size2D(); Far > 750.0) { Middle += To * FMath::Min(1.0, (Far - 450.0) / Far); Settled = 0.0; }
	}
	Settled += GolemStep;
	if (Yard.hasHeap && (Yard.heap - Flat(Middle)).length() > Room) Yard.hasHeap = false;
	if (!Yard.hasHeap && Settled > 3.0)
	{
		FVector Feet;
		if (FreeSpot(Middle + FVector(FMath::FRandRange(-200.0, 200.0), FMath::FRandRange(-200.0, 200.0), 0), 400.0, Feet)) { Yard.heap = Flat(Feet); HeapAt = Feet; Yard.hasHeap = true; }
		else Settled = 0.0;
	}
	if (Person)
	{
		Yard.you.here = true;
		Yard.you.p = Flat(Person->GetActorLocation());
		Yard.you.look = FMath::DegreesToRadians(PC->GetControlRotation().Yaw);
		Yard.you.v = Person->GetVelocity().Size2D() / 100.0;
		Yard.you.swing = Time - SwungAt < 0.9 ? 1.0 : 0.0;
	}
	// Loose things: those of a worker's stuff are for workers, the others for whoever likes to carry them to the heap.
	bool Sought[NumStocks] = {}, bWorks = false;
	for (const AVillageGolem* G : Golems) if (G->bWorker) Sought[(int32)G->Stock] = bWorks = true;
	TArray<AVillageActor::FLight> Light;
	TOptional<FGolemTimer> Timer(InPlace, FGolemTimes::Light);
	Village->FindLight(Middle, 100.0 * (bWorks ? WorkRoom : Room), 0.4, 14.0, Light, Sought[(int32)Stock::Timber]);
	Yard.stones.clear();
	for (const AVillageActor::FLight& L : Light)
	{
		const UVillageMeshComponent* C = Village->Pieces[L.Piece].Part.Get();
		const Stock Of = stockOf((village::Material)L.Of);
		const bool bTheirs = Of != Stock::Count && Sought[(int32)Of];
		const double High = L.At.Z - Village->GroundAt(L.At);
		if (C->Bounds.SphereRadius > (bTheirs ? 60.0 : 34.0) || FMath::Abs(High) > 90.0) continue;
		if (!bTheirs && (Village->Pieces[L.Piece].Tree || FVector::DistSquared2D(L.At, Middle) > FMath::Square(100.0 * Room))) continue;
		if (!bTheirs && Yard.hasHeap && (Flat(L.At) - Yard.heap).length() < 0.9) continue;       // it lies there already
		Yard.stones.push_back({ Flat(L.At), FMath::Clamp(High, 2.0, 26.0), bTheirs ? 100 + (int)Of : -1, L.Piece });
	}
	// Small things to see and to tell of, one in every few steps, now here and now there.
	if (Beats % 50 == 0 || Yard.sights.empty())
	{
		constexpr double Cell = 5.0;
		Yard.sights.clear();
		const V2 M = Flat(Middle);
		for (int32 Y = FMath::FloorToInt32((M.y - Room) / Cell); Y <= FMath::FloorToInt32((M.y + Room) / Cell); ++Y)
			for (int32 X = FMath::FloorToInt32((M.x - Room) / Cell); X <= FMath::FloorToInt32((M.x + Room) / Cell); ++X)
			{
				const uint64 Of = hashOf((uint64)(uint32)X << 32 | (uint32)Y, 77);
				Random R(hashOf(Of, (uint64)FMath::FloorToInt64(Time / 70.0 + (double)(Of % 64) / 64.0)));
				Yard.sights.push_back(V2((X + R.range(0.1, 0.9)) * Cell, (Y + R.range(0.1, 0.9)) * Cell));
			}
	}
	TArray<FVector> Falls;
	Village->FindFalling(Falls);
	Yard.dangers.clear();
	for (const FVector& F : Falls) if (Yard.dangers.size() < 24 && FVector::DistSquared2D(F, Middle) < FMath::Square(1500.0)) Yard.dangers.push_back({ Flat(F), 1.0 });

	Timer.Emplace(FGolemTimes::Hunts);
	bHunted = false;
	for (int32 K = 0; K < N; ++K) { const int32 I = (K + Beats / 5) % N; if (Golems[I]->bWorker) Hunt(I); Heed(I); Unblock(I); }
	Timer.Emplace(FGolemTimes::Minds);
	const double Began = FPlatformTime::Seconds();
	if (Minds.valid()) Yard.decide(Minds, Dice, 0.3);
	const double Took = 1000.0 * (FPlatformTime::Seconds() - Began);
	ThoughtMost = FMath::Max(ThoughtMost, Took); ThoughtSum += Took; ++Thoughts;

	// Whoever is too far off, or called, comes first of all.
	for (int32 I = 0; I < N; ++I)
	{
		AVillageGolem* G = Golems[I];
		const double Far = (Flat(Middle) - Yard.souls[I].p).length(), Own = G->bWorker ? WorkRoom + 3.0 : Room + 0.3;
		Guided[I] = !G->bCarried && G->IsBorn() && (Far > Own || (Time - CalledAt < 6.0 && Far > 3.0));
		if (!Guided[I]) { Lost[I] = 0.0; continue; }
		Lost[I] = FMath::Max(0.0, Lost[I] + (Yard.souls[I].v < 0.25 ? GolemStep : -0.5 * GolemStep));
		// Stuck, or left far behind: it falls to pieces, and puts itself together again near by.
		FVector Feet;
		if ((Lost[I] > 3.0 || Far > Own + 24.0) && Time > NextSpot)
		{
			NextSpot = Time + 0.15;                                     // one in a round, and not over and over where there is no room
			if (!FreeSpot(Middle, 600.0, Feet)) { NextSpot = Time + 1.5; continue; }
			Drop(I);
			G->Reform(Feet);
			Yard.souls[I].p = Flat(Feet);
			Works[I] = FWork();
			Village->AddDust(Feet + FVector(0, 0, 12), FVector::UpVector, (int32)skinOf(G->Stock), 1.0);
			OnSound.Broadcast(Feet, G->Stock, ESound::Born, 1.0);
			Lost[I] = 0.0;
			Guided[I] = 0;
		}
	}
}

/** Twenty-five times a second: what they do with their bodies, and what their hands meet. */
void AVillageGolemKeeper::Beat()
{
	const double Time = GetWorld()->GetTimeSeconds();
	const APlayerController* PC = GetWorld()->GetFirstPlayerController();
	const int32 N = Golems.Num();
	Settle();
	Yard.stir(GolemBeat);
	{
		// Each feels about once in five beats, not all of them at the same time; those who go nowhere more seldom.
		FGolemTimer Timer(FGolemTimes::Feels);
		for (int32 I = Beats % 5; I < N; I += 5) if (Yard.souls[I].v > 0.05 || FMath::Abs(Yard.souls[I].turn) > 0.05 || (Beats / 5 + I / 5) % 3 == 0) Feel(I);
	}
	for (int32 I = 0; I < N; ++I)
	{
		AVillageGolem* G = Golems[I];
		Soul& S = Yard.souls[I];
		if (!G->IsBorn()) { for (double& W : S.words) W = 0.0; S.words[0] = 1.0; S.go = S.turn = 0.0; S.lands = false; }
		if (G->bCarried) { S.go = 0.0; S.turn = 0.0; S.lands = false; }
		G->WantTurn = S.turn;
		G->WantSpeed = S.go;
		if (Guided[I] && S.stun <= 0.0)
		{
			// Towards the middle, along whichever feeler is free and points there best.
			const V2 To = Flat(Middle) - S.p;
			double Best = -1e9, Go = 0.0;
			for (int32 K = 0; K < GolemFeelers; ++K)
			{
				const double Off = FMath::FindDeltaAngleRadians(S.h + FeelerAngles[K], FMath::Atan2(To.y, To.x)), Score = FMath::Cos(Off) - (To.length() > Room ? 1.6 : 0.9) * FMath::Square(S.feel[K]);
				if (Score > Best) { Best = Score; Go = FMath::Abs(Off) < 0.3 ? FeelerAngles[K] + Off : FeelerAngles[K]; }
			}
			G->WantTurn = FMath::Clamp(5.0 * Go, -4.5, 4.5);
			G->WantSpeed = (To.length() > 12.0 ? 3.2 : 2.0) * (FMath::Abs(Go) > 1.0 ? 0.45 : 1.0);
			for (int32 K = 1; K < NumMoves; ++K) if (K != (int32)village::Move::Bear) S.words[K] *= 0.8;             // it has something else to do now
		}
		// What its mind does with its body goes to its joints.
		std::copy(S.words, S.words + NumMoves, G->Wants.words); std::copy(S.tones, S.tones + 4, G->Wants.tones);
		G->Wants.beat = S.beat; G->Wants.music = Yard.music; G->Wants.fear = S.fear;
		G->Wants.tired = FMath::Clamp((0.35 - S.energy) / 0.2, 0.0, 1.0);
		G->Tempo = S.tempo * (1.0 - 0.5 * S.word(village::Move::Swing));
		G->Shift[0] = S.shift[0]; G->Shift[1] = S.shift[1];
		V2 P; double High = 0.0;
		const double Feet = G->GetActorLocation().Z - 0.5 * AVillageGolem::Tall;
		G->bAims = Yard.aim(I, S.eye, P, High);
		G->bLooks = G->bAims && S.fear < 0.6;
		if (G->bAims)
		{
			const int32 With = S.eye < GolemNear ? S.others[S.eye] : INDEX_NONE;
			const double From = With >= 0 && With < N ? Golems[With]->GetActorLocation().Z - 0.5 * AVillageGolem::Tall : Feet;
			G->AimAt = FVector(Home.X + 100.0 * P.x, Home.Y + 100.0 * P.y, (FMath::Abs(From - Feet) < 40.0 ? From : Feet) + High);
			G->LookAt = With >= 0 && With < N ? Golems[With]->Face() : S.eye == GolemNear && PC && PC->PlayerCameraManager ? PC->PlayerCameraManager->GetCameraLocation() : G->AimAt;
		}
		// Whoever speaks is heard.
		if (S.loud > 0.2 && S.word(village::Move::Talk) + S.word(village::Move::Point) > 0.35 && Time > Speaks[I]) { Speaks[I] = Time + FMath::FRandRange(0.55, 1.1); OnSound.Broadcast(G->Face(), G->Stock, ESound::Murmur, S.play > 0.4 ? 0.35 : -0.35); }
	}
	TOptional<FGolemTimer> Timer(InPlace, FGolemTimes::Yard);
	const size_t Had = Events.size();
	TArray<V2, TInlineAllocator<24>> Was;
	for (const Soul& S : Yard.souls) Was.Add(S.p);
	Yard.touch(Motion, GolemBeat, Events);
	for (int32 I = 0; I < N; ++I)
		if (const V2 D = Yard.souls[I].p - Was[I]; D.length() > 1e-6 && !Golems[I]->bCarried) Golems[I]->AddActorWorldOffset(FVector(100.0 * D.x, 100.0 * D.y, 0.0), true);
	Timer.Emplace(FGolemTimes::Tells);
	for (size_t K = Had; K < Events.size(); ++K) Tell(Events[K]);
	if (++Beats % 5 == 0)
	{
		const size_t Now = Events.size();
		Yard.pass(Dice, Events);
		for (size_t K = Now; K < Events.size(); ++K) Tell(Events[K]);
		if (Events.size()) bDirty = true;
		Events.clear();
	}
}

/** What has happened is heard and seen. */
void AVillageGolemKeeper::Tell(const GolemEvent& E)
{
	const double Time = GetWorld()->GetTimeSeconds();
	const int32 N = Golems.Num();
	++Did[E.kind];
	AVillageGolem *A = Golems[E.a], *B = E.b >= 0 && E.b < N && E.kind != GolemEvent::Lifted && E.kind != GolemEvent::Heaped && E.kind != GolemEvent::Dropped ? Golems[E.b].Get() : nullptr;
	const FVector Hand(Home.X + E.at.x, Home.Y + E.at.y, A->GetActorLocation().Z - 0.5 * AVillageGolem::Tall + E.at.z), Way = FVector(E.way.x, E.way.y, E.way.z).GetClampedToMaxSize(260.0);
	switch (E.kind)
	{
	case GolemEvent::Greeted: OnSound.Broadcast(A->Face(), A->Stock, ESound::Voice, 0.6); break;
	case GolemEvent::Hailed: OnSound.Broadcast(A->Face(), A->Stock, ESound::Voice, 0.9); break;
	case GolemEvent::Told: if (B) OnSound.Broadcast(B->Face(), B->Stock, ESound::Voice, 0.5); break;
	case GolemEvent::Clapped: OnSound.Broadcast(Hand, A->Stock, ESound::Clap, 1.0); break;
	case GolemEvent::Hugged: OnSound.Broadcast(A->Face(), A->Stock, ESound::Voice, 0.45); break;
	case GolemEvent::Smacked: OnSound.Broadcast(Hand, A->Stock, ESound::Clap, 1.0); break;
	case GolemEvent::Parried:
		OnSound.Broadcast(Hand, A->Stock, ESound::Clap, 0.8);
		if (B) B->Knock(0.4 * Way, E.at.z, false);
		break;
	case GolemEvent::Ducked: if (B) OnSound.Broadcast(B->Face(), B->Stock, ESound::Voice, 0.8); break;
	case GolemEvent::Hit:
	case GolemEvent::Rude:
	case GolemEvent::Hurt:
		if (!B) break;
		B->Knock(E.kind == GolemEvent::Hit ? Way : FVector(B->GetActorLocation() - A->GetActorLocation()).GetSafeNormal2D() * 190.0, E.at.z, E.kind != GolemEvent::Hit);
		OnSound.Broadcast(Hand, A->Stock, ESound::Clap, 1.0);
		if (E.kind != GolemEvent::Hit) { Drop(E.b); OnSound.Broadcast(B->Face(), B->Stock, ESound::Voice, -0.8); }
		Village->AddDust(Hand, FVector::UpVector, (int32)skinOf(B->Stock), 0.12);
		break;
	case GolemEvent::Blow: Blow(E.a); break;
	case GolemEvent::Lifted:
		if (IsLoad(E.a)) { if (A->bWorker) Stow(E.a); else Drop(E.a); }         // one at a time
		if (Village->TakeUp(E.b))
		{
			Loads[E.a] = E.b;
			LoadParts[E.a] = Village->Pieces[E.b].Part;
			LoadFrom[E.a] = FTransform(LoadParts[E.a]->GetComponentQuat(), LoadParts[E.a]->Bounds.Origin);
			LoadAt[E.a] = Time;
			if (A->bWorker) Works[E.a].Bags = Time + 0.75;
			else { Yard.souls[E.a].hold = true; Yard.souls[E.a].load = E.b; }
		}
		else { Yard.souls[E.a].hold = false; Yard.souls[E.a].load = -1; }
		break;
	case GolemEvent::Heaped:
		if (IsLoad(E.a))
		{
			// Tossed onto the heap.
			const FVector From = LoadParts[E.a]->Bounds.Origin, To = HeapAt + FVector(FMath::FRandRange(-9.0, 9.0), FMath::FRandRange(-9.0, 9.0), 45.0);
			Village->PutDown(Loads[E.a], (To - From) / 0.45 + FVector(0, 0, 0.5 * 980.0 * 0.45));
			OnSound.Broadcast(To, A->Stock, ESound::Stone, 0.5);
		}
		Loads[E.a] = INDEX_NONE;
		break;
	case GolemEvent::Dropped:
		if (IsLoad(E.a)) Village->PutDown(Loads[E.a], 0.5 * Way);
		Loads[E.a] = INDEX_NONE;
		break;
	case GolemEvent::Gave:
		if (!B) break;
		if (IsLoad(E.b)) Drop(E.b);
		if (!IsLoad(E.a)) { Loads[E.a] = INDEX_NONE; Yard.souls[E.b].hold = false; Yard.souls[E.b].load = -1; break; }
		Loads[E.b] = Loads[E.a]; LoadParts[E.b] = LoadParts[E.a];
		Yard.souls[E.b].hold = true; Yard.souls[E.b].load = Loads[E.b];
		if (LoadParts[E.b].IsValid()) LoadFrom[E.b] = FTransform(LoadParts[E.b]->GetComponentQuat(), LoadParts[E.b]->Bounds.Origin);
		LoadAt[E.b] = Time;
		Loads[E.a] = INDEX_NONE;
		OnSound.Broadcast(B->Face(), B->Stock, ESound::Voice, 0.7);
		break;
	default: break;
	}
}

FString AVillageGolemKeeper::Deeds() const
{
	static const TCHAR* Things[] = { TEXT("greeted"), TEXT("told"), TEXT("clapped"), TEXT("hugged"), TEXT("hit"), TEXT("rude"), TEXT("parried"), TEXT("ducked"), TEXT("lifted"), TEXT("heaped"), TEXT("dropped"), TEXT("gave"), TEXT("blows"), TEXT("hurt"), TEXT("hailed"), TEXT("smacked") };
	static_assert(UE_ARRAY_COUNT(Things) == GolemEvent::Count);
	FString All;
	for (int32 K = 0; K < GolemEvent::Count; ++K) All += FString::Printf(TEXT(" %s %d,"), Things[K], Did[K]);
	return All;
}

void AVillageGolemKeeper::Rouse(bool bAwake, bool bSeen, bool bLives, bool bJoints)
{
	bNoLives = !bLives;
	bNoJoints = !bJoints;
	SetActorTickEnabled(bAwake);
	for (AVillageGolem* G : Golems)
	{
		G->SetActorTickEnabled(bAwake);
		G->GetCharacterMovement()->SetComponentTickEnabled(bAwake);
		G->SetActorHiddenInGame(!bSeen);
	}
}

void AVillageGolemKeeper::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	if (!bNoJoints)
	{
		const double Since = FPlatformTime::Seconds();
		TArray<AVillageGolem*, TInlineAllocator<Most>> Due;
		for (AVillageGolem* G : Golems) if (IsValid(G) && G->bDue) Due.Add(G);
		ParallelFor(TEXT("Golems.Pose"), Due.Num(), 1, [&Due](int32 K) { Due[K]->Pose(); });
		const double Posed = FPlatformTime::Seconds();
		for (AVillageGolem* G : Due) G->Show();
		AVillageGolem::SpentJoints += 1000.0 * (Posed - Since);
		AVillageGolem::Spent += 1000.0 * (FPlatformTime::Seconds() - Since);
	}
	const double Since = FPlatformTime::Seconds();
	ON_SCOPE_EXIT { Spent += 1000.0 * (FPlatformTime::Seconds() - Since); };
	if (!Village.IsValid() || !Village->IsReady() || bNoLives) return;
	for (int32 I = Golems.Num() - 1; I >= 0; --I) if (!IsValid(Golems[I])) Forget(I);
	const double Time = GetWorld()->GetTimeSeconds();
	for (AVillageGolem* G : Golems) G->Cracked = FMath::Max(0.0, G->Cracked - 0.02 * DeltaTime);
	if ((BuiltClock += DeltaTime) > 2.0) { BuiltClock = 0.0; WriteBuilt(); }
	{ FGolemTimer Timer(FGolemTimes::Feels); Felt(); }
	Clock = FMath::Min(Clock + DeltaTime, 3.0 * GolemBeat);
	while (Clock >= GolemBeat)
	{
		Clock -= GolemBeat;
		if (!Golems.Num()) continue;
		if (Beats % 5 == 0) Think();
		Beat();
	}
	const APawn* Person = GetWorld()->GetFirstPlayerController() ? GetWorld()->GetFirstPlayerController()->GetPawn() : nullptr;
	FGolemTimer Timer(FGolemTimes::Places);
	static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog"));
	if (bLog && ++Times.Frames == 300)
	{
		static const TCHAR* Names9[] = { TEXT("loose things"), TEXT("hunts"), TEXT("feelers"), TEXT("minds"), TEXT("yard"), TEXT("events"), TEXT("places") };
		FString All;
		for (int32 K = 0; K < FGolemTimes::Parts; ++K) All += FString::Printf(TEXT(" %s %.2f (at most %.2f),"), Names9[K], Times.Sum[K] / Times.Frames, Times.Most[K]);
		UE_LOG(LogVillage, Log, TEXT("[Golems] ms a frame, %d of them:%s"), Golems.Num(), *All);
		UE_LOG(LogVillage, Log, TEXT("[Golems] after %.0f s, %d stones about, a heap %d:%s"), Time, (int32)Yard.stones.size(), Yard.hasHeap, *Deeds());
		Times = FGolemTimes();
	}
	const auto Aside = [&](AVillageGolem* G, FVector Way, double Wide, double Far)
	{
		if (G->bCarried) return;
		if (Way.IsNearlyZero(0.1)) Way = G->GetActorRightVector();
		G->AddActorWorldOffset(Way.GetSafeNormal2D() * FMath::Min(Wide - Far, 260.0 * DeltaTime), true);
	};
	for (int32 I = 0; I < Golems.Num(); ++I)
	{
		AVillageGolem* G = Golems[I];
		const FVector P = G->GetActorLocation();
		for (int32 J = 0; J < I; ++J)
		{
			const FVector D = P - Golems[J]->GetActorLocation();
			if (const double Far = D.Size2D(); Far < 46.0 && FMath::Abs(D.Z) < 70.0) { Aside(G, D, 46.0, Far); Aside(Golems[J], -D, 46.0, Far); }
		}
		if (Person)
		{
			const FVector D = P - Person->GetActorLocation();
			if (const double Far = D.Size2D(); Far < 52.0 && FMath::Abs(D.Z) < 120.0) Aside(G, D, 52.0, Far);
		}
		if (!G->bCarried && P.Z < Village->GroundAt(P) - 40.0) G->TeleportTo(FVector(P.X, P.Y, Village->GroundAt(P) + 60.0), G->GetActorRotation(), false, true);
		G->bHolds = Loads[I] != INDEX_NONE;
		if (Loads[I] == INDEX_NONE) continue;
		if (!IsLoad(I)) { Loads[I] = INDEX_NONE; Yard.souls[I].hold = false; Yard.souls[I].load = -1; G->bHolds = false; continue; }
		if (Works[I].Bags > 0.0 && Time > Works[I].Bags)
		{
			Stow(I);
			continue;
		}
		G->LoadWide = LoadParts[I]->CalcBounds(FTransform::Identity).BoxExtent.Y;
		// From where it lay into its hands.
		FTransform To = G->Hands();
		const double Q = Ease((Time - LoadAt[I]) / 0.16);
		if (Q < 1.0) { FTransform Mid; Mid.Blend(LoadFrom[I], To, (float)Q); To = Mid; }
		Village->MoveTaken(Loads[I], To);
	}
	if (*WriteFailed) { *WriteFailed = false; bDirty = true; KeepClock = Time + 10.0; }
	if (bKeeps && bDirty && Time > KeepClock) { KeepClock = Time + 10.0; Write(false); }
}

// ---- What is kept from one time to the next ----------------------------------------------------------------------------------

FString AVillageGolemKeeper::File() const { return FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("Village/golems.json")); }

void AVillageGolemKeeper::Read()
{
	FString Text;
	TSharedPtr<FJsonObject> Root;
	int32 Hired = 0;
	const auto Load = [&](const FString& Name) { Text.Reset(); Root.Reset(); return FFileHelper::LoadFileToString(Text, *Name, FFileHelper::EHashOptions::None, FILEREAD_Silent) && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) && Root.IsValid(); };
	// The game may have been stopped between writing the new one and putting it in its place: then that is the later one.
	if (!Load(File() + TEXT(".new")))
	{
		bool bRead = Load(File());
		// Another program may be looking at it just now.
		for (int32 Try = 0; Try < 4 && !bRead && IFileManager::Get().FileExists(*File()); ++Try) { FPlatformProcess::Sleep(0.1f); bRead = Load(File()); }
		if (!bRead)
		{
			// One that cannot be read is put aside, and never written over.
			if (IFileManager::Get().FileExists(*File()))
			{
				if (IFileManager::Get().Move(*(File() + TEXT(".bad")), *File(), true, false, false, true)) { UE_LOG(LogVillage, Warning, TEXT("%s cannot be read; it is kept as golems.json.bad."), *File()); }
				else { bKeeps = false; UE_LOG(LogVillage, Warning, TEXT("%s can be neither read nor moved: another program holds it.  Nothing is kept this time."), *File()); }
			}
			return;
		}
	}
	const TSharedPtr<FJsonObject>* Kgs = nullptr;
	double X = 0.0;
	if (Root->TryGetObjectField(TEXT("bank"), Kgs)) for (int32 S = 0; S < NumStocks; ++S) if ((*Kgs)->TryGetNumberField(FString(nameOf((village::Stock)S)), X) && X >= 0.0 && X < 1.0e9) Bank[S] = X;
	Root->TryGetBoolField(TEXT("follow"), bFollow);
	const TArray<TSharedPtr<FJsonValue>>* List = nullptr;
	if (Root->TryGetArrayField(TEXT("golems"), List))
		for (const TSharedPtr<FJsonValue>& V : *List)
		{
			const TSharedPtr<FJsonObject>* O = nullptr;
			FString Of;
			if (Waiting.Num() >= Most || !V->TryGetObject(O) || !(*O)->TryGetStringField(TEXT("stuff"), Of)) continue;
			FKept K;
			int32 S = 0;
			while (S < NumStocks && Of != nameOf((village::Stock)S)) ++S;
			if (S == NumStocks) continue;
			K.Stock = (village::Stock)S;
			const auto Get = [&](const TCHAR* Name, double Else) { double Y = Else; (*O)->TryGetNumberField(FString(Name), Y); return FMath::Clamp(Y, 0.0, 1.0); };
			(*O)->TryGetStringField(TEXT("name"), K.Called); K.Called.LeftInline(24);
			K.Salt = (*O)->TryGetNumberField(FString(TEXT("salt")), X) ? (uint64)FMath::Clamp(X, 0.0, 9.0e15) : 1;
			(*O)->TryGetBoolField(TEXT("worker"), K.bWorker);
			if (K.bWorker && ++Hired > MostWorkers) continue;
			const int32 Each = MindsOf(K.bWorker);
			K.Soul.mind = FirstMind(K.Stock, K.bWorker) + ((*O)->TryGetNumberField(FString(TEXT("mind")), X) ? FMath::Clamp((int32)X, 0, Each - 1) : 0);
			K.Soul.energy = Get(TEXT("energy"), 0.8); K.Soul.company = Get(TEXT("company"), 0.5); K.Soul.play = Get(TEXT("play"), 0.5); K.Soul.wander = Get(TEXT("wander"), 0.5); K.Soul.fondYou = Get(TEXT("fond"), 0.5);
			Waiting.Add(K);
		}
	const TArray<TSharedPtr<FJsonValue>>* Fond = nullptr;
	if (Root->TryGetArrayField(TEXT("bonds"), Fond)) for (const TSharedPtr<FJsonValue>& V : *Fond) { double Y = 0.4; V->TryGetNumber(Y); KeptFond.Add((float)FMath::Clamp(Y, 0.0, 1.0)); }
}

void AVillageGolemKeeper::Write(bool bNow)
{
	if (!bNow && Writing.IsValid() && !Writing.IsCompleted()) { KeepClock = 0.0; return; }       // as soon as that is done
	bDirty = false;
	if (!bKeeps) return;
	const TSharedRef<FJsonObject> Root = MakeShared<FJsonObject>(), Kgs = MakeShared<FJsonObject>();
	for (int32 S = 0; S < NumStocks; ++S) Kgs->SetNumberField(FString(nameOf((village::Stock)S)), FMath::RoundToDouble(Bank[S] * 1000.0) / 1000.0);
	Root->SetObjectField(TEXT("bank"), Kgs);
	Root->SetBoolField(TEXT("follow"), bFollow);
	TArray<FKept> All;
	TArray<float> Fond;
	Keep(All, Fond);
	TArray<TSharedPtr<FJsonValue>> List, Bonds;
	const auto Short = [](double V) { return FMath::RoundToDouble(V * 1000.0) / 1000.0; };
	for (const FKept& K : All)
	{
		const TSharedRef<FJsonObject> O = MakeShared<FJsonObject>();
		O->SetStringField(TEXT("stuff"), FString(nameOf(K.Stock)));
		O->SetStringField(TEXT("name"), K.Called);
		O->SetNumberField(TEXT("salt"), (double)K.Salt);
		O->SetBoolField(TEXT("worker"), K.bWorker);
		O->SetNumberField(TEXT("mind"), K.Soul.mind - FirstMind(K.Stock, K.bWorker));
		O->SetNumberField(TEXT("energy"), Short(K.Soul.energy)); O->SetNumberField(TEXT("company"), Short(K.Soul.company)); O->SetNumberField(TEXT("play"), Short(K.Soul.play));
		O->SetNumberField(TEXT("wander"), Short(K.Soul.wander)); O->SetNumberField(TEXT("fond"), Short(K.Soul.fondYou));
		List.Add(MakeShared<FJsonValueObject>(O));
	}
	for (const float F : Fond) Bonds.Add(MakeShared<FJsonValueNumber>(Short(F)));
	Root->SetArrayField(TEXT("golems"), List);
	Root->SetArrayField(TEXT("bonds"), Bonds);
	FString Text;
	FJsonSerializer::Serialize(Root, TJsonWriterFactory<>::Create(&Text));
	// First beside it, then in its place: a game that is stopped half way leaves the old one whole.
	auto Save = [Text = MoveTemp(Text), Name = File(), Failed = WriteFailed]
	{
		const FString Beside = Name + TEXT(".new");
		if (!FFileHelper::SaveStringToFile(Text, *Beside, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) || !IFileManager::Get().Move(*Name, *Beside, true))
		{
			*Failed = true;                                         // tried again with the next one
			UE_LOG(LogVillage, Warning, TEXT("Could not keep the bank and the golems in %s."), *Name);
		}
	};
	if (Writing.IsValid()) Writing.Wait();                          // never two at once, and never an old one after a new one
	if (bNow) Save();
	else Writing = UE::Tasks::Launch(UE_SOURCE_LOCATION, MoveTemp(Save), UE::Tasks::ETaskPriority::BackgroundNormal);
}
