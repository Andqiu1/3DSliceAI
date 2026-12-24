#include "VillageGame.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

#include "Camera/CameraActor.h"
#include "ImageUtils.h"
#include "Tasks/Task.h"
#include "Camera/CameraComponent.h"
#include "Components/CapsuleComponent.h"
#include "CanvasItem.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GlobalRenderResources.h"
#include "HAL/IConsoleManager.h"
#include "InputCoreTypes.h"
#include "Misc/App.h"
#include "Kismet/GameplayStatics.h"
#include "Kismet/KismetSystemLibrary.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/ConfigCacheIni.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "RHI.h"
#include "RenderTimer.h"
#include "Sound/SoundAttenuation.h"
#include "Sound/SoundWaveProcedural.h"
#include "Styling/CoreStyle.h"
#include "TextureResource.h"
#include "UnrealClient.h"
#include "VillageMouse.h"
#include "VillageRush.h"
#include "VillageTextures.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SLeafWidget.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/SOverlay.h"
#include "Widgets/Text/STextBlock.h"

namespace
{
	const TCHAR* Section = TEXT("Village");
	constexpr double HandScale = 0.34;            // the tool is small and near, so it never reaches into a wall; it looks the same

	struct FSetting { const TCHAR *Name, *Value; };
	// What costs a graphics card the most and shows the least.
	const FSetting FastSettings[] = {
		{ TEXT("r.VolumetricCloud"), TEXT("0") }, { TEXT("r.AmbientOcclusionLevels"), TEXT("0") }, { TEXT("r.SSR.Quality"), TEXT("0") },
		{ TEXT("r.MotionBlurQuality"), TEXT("0") }, { TEXT("r.BloomQuality"), TEXT("2") }, { TEXT("r.LensFlareQuality"), TEXT("0") }, { TEXT("r.DepthOfFieldQuality"), TEXT("0") },
		{ TEXT("r.Shadow.MaxCSMResolution"), TEXT("1024") }, { TEXT("r.Shadow.CSM.MaxCascades"), TEXT("2") }, { TEXT("r.VolumetricFog"), TEXT("0") },
		{ TEXT("r.LightShaftQuality"), TEXT("0") }, { TEXT("r.MaxAnisotropy"), TEXT("4") },
		// (Not r.TemporalAA.Quality 0: what moves would let what is behind it show through.)
		// Distance fields: nothing in the village has one, yet the engine would keep its scene of them up to date every frame.
		{ TEXT("r.DistanceFieldAO"), TEXT("0") }, { TEXT("r.DistanceFieldShadowing"), TEXT("0") }, { TEXT("r.DynamicGlobalIlluminationMethod"), TEXT("0") }, { TEXT("r.ReflectionMethod"), TEXT("0") },
		{ TEXT("r.TemporalAA.Quality"), TEXT("2") }, { TEXT("r.TranslucencyLightingVolume"), TEXT("0") },
	};
	FName FastTag() { static const FName Tag(TEXT("VillageFast")); return Tag; }

	/** The bar of the loading screen: how far it is, and a shine that keeps running over it, so that one sees it is at work. */
	class SShiningBar : public SLeafWidget
	{
	public:
		SLATE_BEGIN_ARGS(SShiningBar) {}
			SLATE_ATTRIBUTE(float, Share)
		SLATE_END_ARGS()
		void Construct(const FArguments& In) { Share = In._Share; }
		virtual bool ComputeVolatility() const override { return true; }
		virtual FVector2D ComputeDesiredSize(float) const override { return FVector2D(560.0, 8.0); }
		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& G, const FSlateRect& Cull, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& Style, bool) const override
		{
			const FVector2D Size = FVector2D(G.GetLocalSize());
			const float Done = Size.X * FMath::Clamp(Share.Get(0.0f), 0.0f, 1.0f), Fade = Style.GetColorAndOpacityTint().A;
			const FSlateBrush* White = FCoreStyle::Get().GetBrush("WhiteBrush");
			const auto Part = [&](float X, float Y, float W, float H) { return G.ToPaintGeometry(FVector2f(W, H), FSlateLayoutTransform(FVector2f(X, Y))); };
			FSlateDrawElement::MakeBox(Out, Layer, Part(0, 0, Size.X, Size.Y), White, ESlateDrawEffect::None, FLinearColor(0.07f, 0.066f, 0.06f, Fade));
			if (Done > 0.5f) FSlateDrawElement::MakeBox(Out, Layer + 1, Part(0, 0, Done, Size.Y), White, ESlateDrawEffect::None, FLinearColor(0.62f, 0.55f, 0.41f, Fade));
			// Bright on what is done, faint on what is still to come.
			const double Along = FMath::Frac(FPlatformTime::Seconds() / 1.7);
			const float Wide = 150.0f, Mid = (float)(Along * (Size.X + 2.0 * Wide)) - Wide;
			const auto Shine = [&](float From, float To, float Bright)
			{
				const float A = FMath::Max(From, Mid - Wide), B = FMath::Min(To, Mid + Wide);
				if (B - A < 1.0f) return;
				TArray<FSlateGradientStop> Stops;
				for (int32 I = 0; I <= 12; ++I)
				{
					const float X = FMath::Lerp(A, B, I / 12.0f), D = FMath::Clamp(FMath::Abs(X - Mid) / Wide, 0.0f, 1.0f);
					Stops.Emplace(FVector2f(X - A, 0.0f), FLinearColor(1.0f, 0.96f, 0.86f, Bright * Fade * FMath::Square(1.0f - D * D)));
				}
				FSlateDrawElement::MakeGradient(Out, Layer + 2, Part(A, 0, B - A, Size.Y), Stops, Orient_Vertical);
			};
			Shine(0.0f, Done, 0.95f);
			Shine(Done, Size.X, 0.10f);
			return Layer + 2;
		}
	private:
		TAttribute<float> Share;
	};
}

// ---- The person -----------------------------------------------------------------------------------------------------------

void UVillageWalk::UpdateBasedMovement(float DeltaSeconds)
{
	if (const UVillageMeshComponent* On = CharacterOwner ? Cast<UVillageMeshComponent>(CharacterOwner->GetMovementBaseObject()) : nullptr; On && On->Debris != INDEX_NONE) return;
	Super::UpdateBasedMovement(DeltaSeconds);
}

AVillageWalker::AVillageWalker(const FObjectInitializer& With)
	: Super(With.SetDefaultSubobjectClass<UVillageWalk>(ACharacter::CharacterMovementComponentName).DoNotCreateDefaultSubobject(ACharacter::MeshComponentName))
{
	GetCapsuleComponent()->InitCapsuleSize(28.0f, 0.5f * Tall);
	Eyes = CreateDefaultSubobject<UCameraComponent>(TEXT("Eyes"));
	Eyes->SetupAttachment(GetCapsuleComponent());
	Eyes->SetRelativeLocation(FVector(0.0, 0.0, 0.5 * Tall - 11.0));
	Eyes->bUsePawnControlRotation = true;
	Eyes->FieldOfView = 82.0f;
	InHand = CreateDefaultSubobject<UVillageMeshComponent>(TEXT("InHand"));
	InHand->SetupAttachment(Eyes);
	InHand->SetRelativeScale3D(FVector(HandScale));
	InHand->CastShadow = false;
	OffHand = CreateDefaultSubobject<UVillageMeshComponent>(TEXT("OffHand"));
	OffHand->SetupAttachment(Eyes);
	OffHand->SetRelativeScale3D(FVector(HandScale));
	OffHand->CastShadow = false;
	Shell = CreateDefaultSubobject<UCapsuleComponent>(TEXT("Shell"));
	Shell->SetupAttachment(GetCapsuleComponent());
	Shell->InitCapsuleSize(27.0f, 0.5f * Tall - 6.0f);
	Shell->SetRelativeLocation(FVector(0.0, 0.0, 6.0));              // it ends 12 cm above the feet, which step over rubble
	Shell->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
	Shell->SetCollisionObjectType(ECC_Vehicle);
	Shell->SetCollisionResponseToAllChannels(ECR_Ignore);
	Shell->SetCollisionResponseToChannel(ECC_PhysicsBody, ECR_Block);
	Shell->SetGenerateOverlapEvents(false);
	Shell->CanCharacterStepUpOn = ECB_No;
	bUseControllerRotationYaw = true;
	UCharacterMovementComponent* Move = GetCharacterMovement();
	Move->MaxWalkSpeed = 300.0f;
	Move->JumpZVelocity = 420.0f;
	Move->AirControl = 0.35f;
	Move->BrakingDecelerationWalking = 1600.0f;
	Move->MaxStepHeight = 42.0f;
	Move->SetWalkableFloorAngle(50.0f);
	Move->GetNavAgentPropertiesRef().bCanCrouch = true;
	Move->SetCrouchedHalfHeight(48.0f);
	Move->MaxWalkSpeedCrouched = 130.0f;
	Move->bPushForceScaledToMass = true;
	Move->PushForceFactor = 90000.0f;
	// Whoever is caught in something is eased out of it, and not flung.
	Move->MaxDepenetrationWithGeometry = 6.0f;
	// A loose piece underfoot neither turns nor throws whoever stands on it, and is not set rocking by their weight.
	Move->StandingDownwardForceScale = 0.0f;
	Move->bIgnoreBaseRotation = true;
	Move->bImpartBaseVelocityX = Move->bImpartBaseVelocityY = Move->bImpartBaseVelocityZ = Move->bImpartBaseAngularVelocity = false;
}

void AVillageWalker::BeginPlay()
{
	Super::BeginPlay();
	OnCharacterMovementUpdated.AddUniqueDynamic(this, &AVillageWalker::OnMoved);
}

/** Between two loose stones the engine may push somebody to and fro by a centimetre each frame: who stands still, stays. */
void AVillageWalker::OnMoved(float, FVector, FVector)
{
	const UCharacterMovementComponent* Move = GetCharacterMovement();
	const FVector At = GetActorLocation();
	if (!Move->IsMovingOnGround() || Move->Velocity.SizeSquared2D() > 1.0 || Move->GetCurrentAcceleration().SizeSquared2D() > 1.0) { bStands = false; return; }
	const double Off = FVector::DistSquared2D(At, StandsAt);
	if (!bStands || Off > FMath::Square(4.0)) { bStands = true; StandsAt = At; }
	else if (Off > 1.0e-4) SetActorLocation(FVector(StandsAt.X, StandsAt.Y, At.Z), false, nullptr, ETeleportType::TeleportPhysics);
}

void AVillageWalker::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	// Up a stair the body jumps from step to step; the eyes follow smoothly.
	const double Z = GetActorLocation().Z;
	if (!GetCharacterMovement()->IsFalling() && FMath::Abs(Z - LastZ) < 60.0) EyesLag = FMath::Clamp(EyesLag - (Z - LastZ), -45.0, 45.0);
	EyesLag = FMath::FInterpTo(EyesLag, 0.0, DeltaTime, 11.0);
	LastZ = Z;
	Eyes->SetRelativeLocation(FVector(0.0, 0.0, GetCapsuleComponent()->GetUnscaledCapsuleHalfHeight() - 11.0 + EyesLag));
	if (const float Half = GetCapsuleComponent()->GetUnscaledCapsuleHalfHeight() - 6.0f; !FMath::IsNearlyEqual(Half, Shell->GetUnscaledCapsuleHalfHeight(), 0.1f)) Shell->SetCapsuleSize(27.0f, Half);
}

// ---- The controller -------------------------------------------------------------------------------------------------------

AVillageController::AVillageController()
{
	bShowMouseCursor = false;
	Mouse = MakeShared<FVillageMouse>();
	Fading = CreateDefaultSubobject<USoundAttenuation>(TEXT("Fading"));
	Fading->Attenuation.bAttenuate = true;
	Fading->Attenuation.bSpatialize = true;
	Fading->Attenuation.FalloffDistance = 4500.0f;
	Fading->Attenuation.AttenuationShapeExtents = FVector(180.0);
}

/** The kind of place asked for on the command line is told to the village as soon as there is a controller, which is before anything
 *  in the level begins.  The village's turn to begin comes before the controller's: told only then, it would have a whole village
 *  planned and raised, and thrown away for the place that was wanted. */
void AVillageController::PostInitializeComponents()
{
	Super::PostInitializeComponents();
	UWorld* World = GetWorld();
	FString Asked;
	EVillagePlace Kind = EVillagePlace::Village;
	if (!World || !World->IsGameWorld() || !FParse::Value(FCommandLine::Get(), TEXT("VillagePlace="), Asked) || !ReadPlace(Asked, Kind)) return;
	if (TActorIterator<AVillageActor> It(World); It && !It->HasActorBegunPlay()) It->PlaceKind = Kind;
}

void AVillageController::BeginPlay()
{
	Super::BeginPlay();
	bFastGraphics = GRHIDeviceIsIntegrated;
	if (GConfig)
	{
		FString Was;
		double Number = 1.0;
		if (GConfig->GetString(Section, TEXT("Graphics"), Was, GGameUserSettingsIni)) bFastGraphics = Was != TEXT("Full");
		if (GConfig->GetDouble(Section, TEXT("MouseSpeedX"), Number, GGameUserSettingsIni)) MouseSpeedX = FMath::Clamp(Number, 0.25, 4.0);
		if (GConfig->GetDouble(Section, TEXT("MouseSpeedY"), Number, GGameUserSettingsIni)) MouseSpeedY = FMath::Clamp(Number, 0.25, 4.0);
	}
	Tour.bOn = FParse::Param(FCommandLine::Get(), TEXT("VillageTour"));
	if (Tour.bOn) bCaptureMouse = false;
	if (TActorIterator<AVillageActor> It(GetWorld()); It) Village = *It;
	// The kind of place can be asked for beside the seed: -VillagePlace=offices.  Only the game reads it: a village in somebody else's
	// level has its kind as a property.
	if (FString Asked; Village.IsValid() && FParse::Value(FCommandLine::Get(), TEXT("VillagePlace="), Asked))
	{
		EVillagePlace Kind = Village->PlaceKind;
		if (ReadPlace(Asked, Kind))
		{
			// As a rule it has been told already, before the world began (PostInitializeComponents).  One that was not there by then: if it
			// has begun already, the village it started on is given up for the place asked for; if not, it begins with it.
			if (Kind != Village->PlaceKind) { if (Village->HasActorBegunPlay()) Village->BuildPlace(Kind, Village->Seed); else Village->PlaceKind = Kind; }
		}
		else UE_LOG(LogVillage, Warning, TEXT("-VillagePlace=%s is no kind of place: village or offices."), *Asked);
	}
	ApplyGraphics();
	if (Village.IsValid())
	{
		Village->OnBlow.AddUObject(this, &AVillageController::SoundOfBlow);
		Village->OnBlow.AddUObject(this, &AVillageController::OnStruck);
		Village->OnBumped.AddUObject(this, &AVillageController::OnBumped);
		Village->OnHinge.AddUObject(this, &AVillageController::OnHinge);
		Village->OnFell.AddUObject(this, &AVillageController::OnFell);
	}
	if (Village.IsValid())
	{
		FActorSpawnParameters How;
		How.ObjectFlags |= RF_Transient;
		Keeper = GetWorld()->SpawnActor<AVillageGolemKeeper>(How);
		Keeper->Begin(Village.Get(), !Tour.bOn);                   // a tour neither spends nor keeps what the player has
		Keeper->OnSound.AddUObject(this, &AVillageController::OnGolem);
	}
	else UE_LOG(LogVillage, Error, TEXT("There is no VillageActor in this level: make it with unreal/setup_village.py."));
	for (int32 I = 0; I < 3; ++I)
	{
		village::Mesh M;
		village::makeTool((village::Tool)I, M);
		ToolMeshes[I] = FVillageMeshData::From(M);
	}
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *(FVillageTextures::DataFolder() / TEXT("hands.bin")), FILEREAD_Silent) || !Scan.read(Bytes.GetData(), Bytes.Num()))
		UE_LOG(LogVillage, Warning, TEXT("There is no hands.bin in %s, so the hands are not seen: run scripts/export_unreal_village.py again."), *FVillageTextures::DataFolder());
	TakeMouse(true);
}

void AVillageController::EndPlay(const EEndPlayReason::Type Reason)
{
	SetMenuOpen(false);
	SetBankOpen(false);
	Mouse->LetGo();
	EndLoading();
	RestoreGraphics();
	Super::EndPlay(Reason);
}

void AVillageController::KeepSettings() const
{
	if (!GConfig) return;
	GConfig->SetDouble(Section, TEXT("MouseSpeedX"), MouseSpeedX, GGameUserSettingsIni);
	GConfig->SetDouble(Section, TEXT("MouseSpeedY"), MouseSpeedY, GGameUserSettingsIni);
	GConfig->SetString(Section, TEXT("Graphics"), bFastGraphics ? TEXT("Fast") : TEXT("Full"), GGameUserSettingsIni);
	GConfig->Flush(false, GGameUserSettingsIni);
}

void AVillageController::ApplyGraphics()
{
	RestoreGraphics();
	const auto Set = [this](const TCHAR* Name, const TCHAR* Value)
	{
		IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(Name);
		if (!V) return;
		Kept.Add({ Name, V->GetString() });
		V->Set(Value, ECVF_SetByCode, FastTag());
	};
	Set(TEXT("r.SetNearClipPlane"), TEXT("4"));      // what is in the hand is near
	if (bFastGraphics) for (const FSetting& S : FastSettings) Set(S.Name, S.Value);
	if (bFastGraphics) { Set(TEXT("r.ScreenPercentage"), TEXT("85")); SetSharpness(FMath::Max(Sharpness, 1)); }
	// Shadows of capsules (there are none) make the engine keep a scene of distance fields for them, and nothing here needs local exposure.
	if (GEngine && GEngine->GameViewport)
	{
		FEngineShowFlags& Show = GEngine->GameViewport->EngineShowFlags;
		Show.SetCapsuleShadows(!bFastGraphics);
		Show.SetLocalExposure(!bFastGraphics);
	}
	int32 Steps = bFastGraphics ? 12 : 28;
	FParse::Value(FCommandLine::Get(), TEXT("VillageDepth="), Steps);                       // 0: no depth, only the normal maps
	if (Village.IsValid()) Village->SetDepthSteps(Steps);
	if (Loading.IsValid()) Set(TEXT("t.MaxFPS"), TEXT("30"));                                // the processor is for the textures
	else if (bFastGraphics && !Tour.bOn) Set(TEXT("t.MaxFPS"), TEXT("60"));            // more would only heat a laptop until it slows down
}
void AVillageController::RestoreGraphics()
{
	for (const FKept& K : Kept)
		if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(*K.Name))
		{
			V->Unset(ECVF_SetByCode, FastTag());
			if (V->GetString() != K.Was) V->Set(*K.Was, ECVF_SetByCode);
		}
	Kept.Reset();
}
void AVillageController::SetFastGraphics(bool bFast)
{
	bFastGraphics = bFast;
	ApplyGraphics();
	KeepSettings();
}

void AVillageController::TakeMouse(bool bTake)
{
	if (!bCaptureMouse) return;
	bShowMouseCursor = !bTake;
	if (bTake) SetInputMode(FInputModeGameOnly());
	else SetInputMode(FInputModeGameAndUI().SetHideCursorDuringCapture(false));
}

void AVillageController::LookBy(double Right, double Up)
{
	FRotator Look = GetControlRotation();
	Look.Yaw += Right;
	Look.Pitch = FMath::Clamp(FRotator::NormalizeAxis(Look.Pitch) + Up, -89.0, 89.0);
	SetControlRotation(Look);
}

void AVillageController::SetTool(EVillageTool New)
{
	SetBuilding(false);
	if (New == Tool) return;
	if (Village.IsValid()) Village->LetGo(FVector::ZeroVector);
	if (Keeper) Keeper->PutDown(FVector::ZeroVector);
	Tool = New;
	if (Village.IsValid()) Village->DropAim();
	SwingAt = -1.0;
	bLanded = true;
}

void AVillageController::SetBuilding(bool bOn)
{
	if (bOn == bBuilding) return;
	if (bOn)
	{
		SetTool(EVillageTool::Hands);
		if (Village.IsValid()) Village->LetGo(FVector::ZeroVector);
		if (Keeper) Keeper->PutDown(FVector::ZeroVector);
		if (Keeper && Keeper->Kg((village::Stock)BuildStock) <= 0.0) NextStock(1);
	}
	bBuilding = bOn;
	bBuildFits = false;
	BuildTurn = 0;
	GripClock = BuildClock = 0.0;
	if (!bOn && Village.IsValid()) Village->HideGhost();
}

/** The next stuff of which there is any. */
void AVillageController::NextStock(int32 Step)
{
	for (int32 K = 0; Keeper && K < village::NumStocks; ++K)
	{
		BuildStock = (BuildStock + Step + village::NumStocks) % village::NumStocks;
		if (Keeper->Kg((village::Stock)BuildStock) > 0.0) return;
	}
}

bool AVillageController::GetBuildBox(FTransform& At, FVector& Size, bool& bFits) const
{
	if (!bBuilding || !Village.IsValid() || BuildAt.GetLocation().IsZero()) return false;
	At = BuildAt; Size = AVillageActor::BuildSize(BuildShape); bFits = bBuildFits;
	return true;
}

void AVillageController::TickBuild(const FVector& Eyes, const FVector& Way)
{
	const double Now = GetWorld()->GetTimeSeconds();
	if (Now < BuildClock) return;
	BuildClock = Now + 0.03;
	BuildWhy.Reset();
	FTransform At;
	bBuildFits = Village->PlaceBuild(BuildShape, Eyes, Way, BuildTurn, At, BuildWhy);
	BuildAt = At;
	const village::Stock Of = (village::Stock)BuildStock;
	const double Kg = Village->BuildKg((uint8)BuildStock, BuildShape), Has = Keeper ? Keeper->Kg(Of) : 0.0;
	if (Has < Kg) { bBuildFits = false; BuildWhy = TEXT("not enough in the bank"); }
	if (At.GetLocation().IsZero()) Village->HideGhost(); else Village->ShowGhost((uint8)BuildStock, BuildShape, At);
	Hint = FString::Printf(TEXT("%s of %s: %.0f of %.0f kg%s%s     left click: build     right click: take back     wheel: turn     R: other part     T: other stuff"),
		*FString(AVillageActor::BuildName(BuildShape)).Replace(TEXT("low"), TEXT("Low")), *FString(village::nameOf(Of)).ToLower(), Kg, Has, BuildWhy.IsEmpty() ? TEXT("") : TEXT("     "), *BuildWhy);
	Hint[0] = FChar::ToUpper(Hint[0]);
	bCanGrip = bBuildFits;
}

bool AVillageController::PutUp()
{
	const village::Stock Of = (village::Stock)BuildStock;
	if (!Keeper || !Village.IsValid() || !bBuildFits) { if (!BuildWhy.IsEmpty()) Note(BuildWhy, FLinearColor(1.0f, 0.75f, 0.55f)); return false; }
	const double Kg = Village->BuildKg((uint8)BuildStock, BuildShape);
	if (Keeper->Kg(Of) < Kg || Village->Build((uint8)BuildStock, BuildShape, BuildAt) == INDEX_NONE) return false;
	Keeper->Spend(Of, Kg);
	Keeper->WriteBuilt();
	PushedAt = BankedAt = GetWorld()->GetTimeSeconds();
	BuildClock = 0.0;
	bBuildFits = false;
	Note(FString::Printf(TEXT("-%.0f kg %s"), Kg, *FString(village::nameOf(Of)).ToLower()), FLinearColor(1.0f, 0.88f, 0.55f));
	Village->AddDust(BuildAt.GetLocation(), FVector::UpVector, (int32)village::skinOf(Of), 0.5);
	SoundOfBlow(BuildAt.GetLocation(), (int32)village::skinOf(Of), 0.7);
	return true;
}

bool AVillageController::TakeBack(const FVector& Eyes, const FVector& Way)
{
	const int32 I = Village->BuiltAhead(Eyes, Way, 420.0);
	if (Village->IsGiven(I)) { Note(TEXT("That was built for a job: it stays"), FLinearColor(1.0f, 0.75f, 0.55f)); return false; }
	uint8 Of = 0;
	const double Kg = I != INDEX_NONE && Keeper ? Village->TakeDown(I, Of) : 0.0;
	if (Kg <= 0.0) return false;
	Keeper->Credit((village::Stock)Of, Kg);
	Keeper->WriteBuilt();
	TookAt = BankedAt = GetWorld()->GetTimeSeconds();
	BuildClock = 0.0;
	Note(FString::Printf(TEXT("+%.0f kg %s"), Kg, *FString(village::nameOf((village::Stock)Of)).ToLower()), FLinearColor(0.80f, 0.95f, 0.66f));
	return true;
}

bool AVillageController::Swing(bool bInHeavy)
{
	const double Now = GetWorld()->GetTimeSeconds();
	if (Tool == EVillageTool::Hands || !bArrived || (SwingAt >= 0.0 && Now < SwingAt + SwingTook)) return false;
	SwingAt = Now;
	bHeavy = bInHeavy;
	if (Keeper) Keeper->OnSwing();
	SwingTook = (bHeavy ? 1.1 : 0.66) * (Rush ? Rush->SwingSpeed() : 1.0);
	SwingHeld = 0.0;
	bLanded = false;
	return true;
}

void AVillageController::OnStruck(const FVector& At, int32 Material, double Power)
{
	// Iron on stone flashes; on wood and soil it does not.
	using namespace village;
	const Family F = stuffOf((village::Material)Material).family;
	if (!bStriking || Material == Soil || F == Family::Wood || F == Family::Rotten) return;
	FlashAt = GetWorld()->GetTimeSeconds();
	BlowGlint.At = At;
	BlowGlint.Size = (float)(0.9 + 0.45 * Power);
	BlowGlint.Turn = FMath::FRandRange(0.0f, 1.5f);
}

bool AVillageController::ReadPlace(const FString& Text, EVillagePlace& Out)
{
	for (int32 K = 0; K < (int32)village::Place::Count; ++K)
		if (Text.Equals(UTF8_TO_TCHAR(village::nameOf((village::Place)K)), ESearchCase::IgnoreCase)) { Out = (EVillagePlace)K; return true; }
	return false;
}

void AVillageController::NewVillage(int64 Seed) { if (Village.IsValid()) NewPlace(Village->PlaceKind, Seed); }

void AVillageController::NewPlace(EVillagePlace Kind, int64 Seed)
{
	if (!Village.IsValid()) return;
	bArrived = false;
	ArrivedAt = 0.0;
	SetBuilding(false);
	Rush.Reset();
	if (Keeper) { Keeper->Leave(); Keeper->SetApart(bRushDue); }
	// A world that nobody has stood in yet is whole.  Asked for again while it is still being made (a wrecking day chosen over the
	// loading screen), it is not begun anew: that would throw away the textures made so far, only to make the same ones again.
	if (bBeenIn || Village->GetKey() != FVillageKey{ Kind, Seed }) Village->BuildPlace(Kind, Seed);
	bBeenIn = false;
	SetMenuOpen(false);
}

void AVillageController::PlayRush(int64 Seed) { PlayRushIn(Village.IsValid() ? Village->PlaceKind : EVillagePlace::Village, Seed); }

void AVillageController::PlayRushIn(EVillagePlace Kind, int64 Seed)
{
	if (!bRushDue && Village.IsValid()) FreeKey = Village->GetKey();
	bRushDue = true;
	NewPlace(Kind, Seed);
}

void AVillageController::PlayFree()
{
	const bool bAgain = bRushDue;
	bRushDue = false;
	if (bAgain && Village.IsValid()) NewPlace(FreeKey.Place, FreeKey.Seed);       // the one the player came from: whole again, with what they built there
}

/** A new world is to be made: of which kind?  Nothing is built before the answer.  A tour, and a run that nobody watches, are not asked:
 *  they stay with the kind of place they are in. */
void AVillageController::AskPlace(int64 Seed, bool bRush)
{
	if (!Village.IsValid()) return;
	// Nor is there a question where the stuffs of the other places cannot be made (a project set up without town.onnx): their walls
	// would all be the same grey.
	const FVillageTextures* Made = Village->GetTextures();
	if (Tour.bOn || FApp::IsUnattended() || !Made || !Made->HasTown())
	{
		if (bRush) PlayRushIn(Village->PlaceKind, Seed); else NewPlace(Village->PlaceKind, Seed);
		return;
	}
	Wanted = { Seed, bRush };
	OpenFace(EFace::Places);
}

/** The day is over: how it went, and whether it was the best one. */
void AVillageController::EndRush()
{
	if (!Rush) return;
	Rush->End();
	Over = { FMath::FloorToDouble(Rush->Points), Rush->Broken(), 0.0, 0.0, Rush->Won, Rush->Missed, Rush->Level, Rush->Blasts, Village->GetKey() };
	if (GConfig)
	{
		// The best day in any place of this kind, and in this one.  The villages' are kept under the names they always had ("Best",
		// "Best_12"), those of the other kinds under names with the kind in them ("Best_offices", "Best_offices_12").
		const TCHAR* Part = TEXT("Village.WreckingDay");
		const FString Any = Over.Key.Place == EVillagePlace::Village ? FString(TEXT("Best")) : FString::Printf(TEXT("Best_%hs"), village::nameOf((village::Place)Over.Key.Place));
		const FString Here = TEXT("Best_") + Over.Key.Name();
		GConfig->GetDouble(Part, *Any, Over.Best, GGameUserSettingsIni);
		GConfig->GetDouble(Part, *Here, Over.BestHere, GGameUserSettingsIni);
		if (!Tour.bOn && Over.Points > FMath::Min(Over.Best, Over.BestHere))
		{
			if (Over.Points > Over.Best) GConfig->SetDouble(Part, *Any, Over.Points, GGameUserSettingsIni);
			if (Over.Points > Over.BestHere) GConfig->SetDouble(Part, *Here, Over.Points, GGameUserSettingsIni);
			GConfig->Flush(false, GGameUserSettingsIni);
		}
	}
	Rush.Reset();
	SetBuilding(false);
	UE_LOG(LogVillage, Log, TEXT("The wrecking day is over: %.0f points, %d jobs done, %d missed, %.0f kg broken, level %d."), Over.Points, Over.Won, Over.Missed, Over.Broken, Over.Level);
	OpenFace(EFace::Over);
}

/** Powder goes off: the ground shakes, and whoever stands close is thrown back. */
void AVillageController::OnBoom(const FVector& At, double Radius)
{
	ACharacter* Me = GetCharacter();
	if (!Me) return;
	const FVector Off = Me->GetPawnViewLocation() - At;
	const double Near = FMath::Clamp(1.0 - Off.Size() / (9.0 * Radius), 0.0, 1.0);
	Jerk += FVector2D(FMath::FRandRange(-1.0, 1.0), FMath::FRandRange(1.0, 2.2)) * 5.0 * Near;
	if (Off.Size() < 1.5 * Radius) Me->LaunchCharacter(Off.GetSafeNormal2D() * 520.0 + FVector(0, 0, 260), false, false);
}

void AVillageController::Arrive()
{
	ACharacter* Me = GetCharacter();
	if (!Me) return;
	const FTransform At = Village->GetStart();
	Me->GetCharacterMovement()->StopMovementImmediately();
	Me->TeleportTo(At.GetLocation(), At.Rotator(), false, true);
	Me->GetCharacterMovement()->SetMovementMode(MOVE_Walking);
	SetControlRotation(FRotator(0.0, At.Rotator().Yaw, 0.0));
	bArrived = bBeenIn = true;
	if (Keeper && !Keeper->IsKeeping() && !Keeper->IsApart() && !Tour.bOn)
		for (const TCHAR* Line : { TEXT("Another program holds the file with your bank and golems."), TEXT("They are safe, but nothing is kept this time: close it and start the game again.") }) Notes.Add({ Line, GetWorld()->GetTimeSeconds(), FLinearColor(1.0f, 0.75f, 0.45f), 12.0 });
	Frees.Reset();
	StuckSince = PressedSince = 0.0;
	if (Keeper) Keeper->Arrive(At.GetLocation() + At.GetRotation().GetForwardVector() * 330.0);
	ArrivedAt = FPlatformTime::Seconds();
	if (bRushDue && Keeper) { Rush = MakeShared<FVillageRush>(this, Village.Get(), Keeper.Get()); SetTool(EVillageTool::Hammer); }
	else if (!bAsked && !Tour.bOn) OpenFace(EFace::Modes);
	bAsked = true;
}

void AVillageController::Walk(float DeltaTime)
{
	ACharacter* Me = GetCharacter();
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const FRotator Facing(0.0, GetControlRotation().Yaw, 0.0);
	const float Ahead = (IsInputKeyDown(EKeys::W) ? 1.0f : 0.0f) - (IsInputKeyDown(EKeys::S) ? 1.0f : 0.0f);
	const float Aside = (IsInputKeyDown(EKeys::D) ? 1.0f : 0.0f) - (IsInputKeyDown(EKeys::A) ? 1.0f : 0.0f);
	if (Ahead != 0.0f) Me->AddMovementInput(Facing.Vector(), Ahead);
	if (Aside != 0.0f) Me->AddMovementInput(FRotationMatrix(Facing).GetUnitAxis(EAxis::Y), Aside);
	const float Load = Keeper && Keeper->IsCarrying() ? 0.8f : Village->IsCarrying() ? (float)FMath::Clamp(1.12 - Village->CarriedKg() / 220.0, 0.55, 1.0) : 1.0f;       // what is heavy slows down
	Move->MaxWalkSpeed = Load * (IsInputKeyDown(EKeys::LeftShift) ? 560.0f : 300.0f);
	if (IsInputKeyDown(EKeys::LeftControl) || IsInputKeyDown(EKeys::C)) Me->Crouch();
	else Me->UnCrouch();
	if (IsInputKeyDown(EKeys::SpaceBar) && !Move->IsFalling()) Me->Jump();
	if (WasInputKeyJustReleased(EKeys::SpaceBar)) Me->StopJumping();
}

static TAutoConsoleVariable<int32> AutoSharpness(TEXT("Village.AutoSharpness"), 1, TEXT("With fast graphics: draw fewer pixels while the graphics chip cannot keep up, more when it can."));
static const int32 Sharpnesses[] = { 100, 85, 72, 62 };
static TAutoConsoleVariable<int32> DepthStepsNow(TEXT("Village.Depth"), -1, TEXT("Steps in which the relief of the walls is looked up; -1: as the graphics setting says."));

/** A laptop's chip is twice as fast one minute as the next, by heat and by Windows' power mode.  What gives way is how many
 *  pixels are drawn (the engine puts the picture together from several frames), slowly and in few steps, so that nobody sees it. */
void AVillageController::TickSharpness(double Now)
{
	if (static int32 Was = -1; DepthStepsNow.GetValueOnGameThread() != Was)
	{
		Was = DepthStepsNow.GetValueOnGameThread();
		if (Was >= 0) Village->SetDepthSteps(Was);
	}
	if (!bFastGraphics || !AutoSharpness.GetValueOnGameThread() || Loading.IsValid()) { SharpnessNext = Now + 1.5; CardTime = 0.0; CardFrames = 0; return; }
	if (Now < SharpnessNext) return;                                            // the first frames after a change do not count
	CardTime += FMath::Min(200.0, (double)FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()));
	if (++CardFrames < 10 || Now < SharpnessNext + 1.2) return;
	const double Mean = CardTime / CardFrames;
	int32 To = Sharpness;
	if (Mean > 17.5) To = FMath::Min(Sharpness + (Mean > 30.0 ? 2 : 1), 3);
	else if (Mean < (Sharpness > 1 ? 11.5 : 10.0) && Now > SharpnessUp) To = FMath::Max(Sharpness - 1, 0);
	SharpnessNext = To == Sharpness ? Now : Now + 0.8;
	CardTime = 0.0;
	CardFrames = 0;
	if (To == Sharpness) return;
	if (To > Sharpness) SharpnessUp = Now + 25.0;                              // it was too much a moment ago
	SetSharpness(To);
	UE_LOG(LogVillage, Log, TEXT("The graphics chip takes %.1f ms a frame: now %d %% of the pixels each way."), Mean, Sharpnesses[To]);
}

void AVillageController::SetSharpness(int32 To)
{
	Sharpness = To;
	if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(TEXT("r.ScreenPercentage"))) V->Set((float)Sharpnesses[To], ECVF_SetByCode, FastTag());
}

void AVillageController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);
	const double Now = FPlatformTime::Seconds();
	if (++FrameCount; Now - FrameClock > 0.5) { FramesPerSecond = FrameCount / (Now - FrameClock); FrameClock = Now; FrameCount = 0; }
	AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter());
	if (bCaptureMouse && Mouse->Tick(GetWorld()->GetGameViewport(), !IsMenuOpen(), Now)) TakeMouse(true);
	if (!Me || !Village.IsValid()) return;
	if (WasInputKeyJustPressed(EKeys::E) || WasInputKeyJustPressed(EKeys::Escape) || WasInputKeyJustPressed(EKeys::Tab)) { if (BankMenu.IsValid()) SetBankOpen(false); else SetMenuOpen(!Menu.IsValid()); }
	if (WasInputKeyJustPressed(EKeys::B) && !Menu.IsValid() && !Village->IsLoading()) SetBankOpen(!BankMenu.IsValid());
	TickLoading();
	if (Village->IsLoading())
	{
		bArrived = false;
		Me->GetCharacterMovement()->DisableMovement();
		if (Tour.bOn) TourLoading();
		return;
	}
	if (!bArrived) Arrive();
	TickSharpness(Now);
	// Should a falling wall have pushed the person under the land, they are set back on it.
	const FVector At = Me->GetActorLocation();
	const double Ground = Village->GroundAt(At);
	bool bUnder = At.Z < Ground - 60.0;
	if (const double Half = Me->GetCapsuleComponent()->GetScaledCapsuleHalfHeight(), Feet = At.Z - Half; !bUnder && Feet < Ground - 30.0 && Me->GetCharacterMovement()->MovementMode != MOVE_Flying)
	{
		// Half in the land, with nothing to stand on.  (The floor of a house may well lie lower than the land beside it.)
		FCollisionQueryParams Q(SCENE_QUERY_STAT(PersonUnder), false, Me);
		FHitResult Hit;
		if (GetWorld()->LineTraceSingleByChannel(Hit, At, FVector(At.X, At.Y, Feet - 25.0), ECC_Pawn, Q)) UnderSince = Now;
		else bUnder = Now - UnderSince > 0.35;
	}
	else UnderSince = Now;
	if (bUnder)
	{
		UE_LOG(LogVillage, Log, TEXT("The person was under the land at %s and is set back on it."), *At.ToCompactString());
		UnderSince = Now;
		Me->GetCharacterMovement()->StopMovementImmediately();
		Me->TeleportTo(FVector(At.X, At.Y, Ground + 110.0), Me->GetActorRotation(), false, true);
	}
	if (!Tour.bOn || Tour.Step == 8 || Tour.Step == 9) KeepFree(Now, DeltaTime);
	if (!Jerk.IsNearlyZero(0.01) || !Jerked.IsNearlyZero(0.01))
	{
		// Out within a tenth of a second, and back within half of one.
		const FVector2D To = FMath::Vector2DInterpTo(Jerked, Jerk, DeltaTime, 26.0f);
		LookBy(To.X - Jerked.X, To.Y - Jerked.Y);
		Jerked = To;
		Jerk *= FMath::Exp(-7.0 * DeltaTime);
	}
	if (Tour.bOn) TourTick(DeltaTime);
	else if (!IsMenuOpen())
	{
		float Dx = 0.0f, Dy = 0.0f;
		if (bCaptureMouse)
		{
			GetInputMouseDelta(Dx, Dy);
			if (Dx != 0.0f || Dy != 0.0f) LookBy(Dx * LookSpeed * MouseSpeedX * 7.0, Dy * LookSpeed * MouseSpeedY * 7.0);
		}
		Walk(DeltaTime);
		static const FKey Numbers[] = { EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four };
		for (int32 I = 0; I < 4; ++I) if (WasInputKeyJustPressed(Numbers[I])) SetTool((EVillageTool)I);
		if (WasInputKeyJustPressed(EKeys::Five)) SetBuilding(!bBuilding);
		const int32 Wheel = (WasInputKeyJustPressed(EKeys::MouseScrollDown) ? 1 : 0) - (WasInputKeyJustPressed(EKeys::MouseScrollUp) ? 1 : 0);
		if (bBuilding)
		{
			const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
			if (Wheel) { BuildTurn = (BuildTurn + Wheel + 24) % 24; BuildClock = 0.0; }
			if (WasInputKeyJustPressed(EKeys::R)) { BuildShape = (BuildShape + (IsInputKeyDown(EKeys::LeftShift) ? AVillageActor::NumBuilds - 1 : 1)) % AVillageActor::NumBuilds; BuildClock = 0.0; }
			if (WasInputKeyJustPressed(EKeys::T)) { NextStock(IsInputKeyDown(EKeys::LeftShift) ? -1 : 1); BuildClock = 0.0; }
			if (WasInputKeyJustPressed(EKeys::LeftMouseButton)) PutUp();
			else if (WasInputKeyJustPressed(EKeys::RightMouseButton)) TakeBack(Eyes, Way);
		}
		else if (Wheel) SetTool((EVillageTool)(((int32)Tool + Wheel + 4) % 4));
		if (Tool == EVillageTool::Hands && !bBuilding)
		{
			const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
			if (WasInputKeyJustPressed(EKeys::LeftMouseButton)) UseHands(Eyes, Way);
			else if (WasInputKeyJustPressed(EKeys::RightMouseButton)) PushOrThrow(Eyes, Way);
		}
		if (WasInputKeyJustPressed(EKeys::F) || (IsInputKeyDown(EKeys::F) && GetWorld()->GetTimeSeconds() > SalvageNext)) Salvage();
		if (WasInputKeyJustPressed(EKeys::G)) TellGolems();
		if (Rush)
		{
			const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
			if (WasInputKeyJustPressed(EKeys::Q) && Rush->Throw(Eyes, Way)) PushedAt = GetWorld()->GetTimeSeconds();
			if (WasInputKeyJustPressed(EKeys::X)) Rush->CallBoulder(Eyes, Way);
			if (WasInputKeyJustPressed(EKeys::H) && !Rush->HandOver()) Note(Rush->HasOrder() ? TEXT("Not enough in the bank for the order") : TEXT("No order is open"), FLinearColor(1.0f, 0.75f, 0.55f));
			static const FKey Gifts[] = { EKeys::Seven, EKeys::Eight, EKeys::Nine };
			for (int32 I = 0; I < 3; ++I) if (WasInputKeyJustPressed(Gifts[I])) Rush->Choose(I);
		}
		if (Tool == EVillageTool::Hands) {}
		else if (IsInputKeyDown(EKeys::LeftMouseButton)) Swing(false);
		else if (IsInputKeyDown(EKeys::RightMouseButton)) Swing(true);
	}
	// The day stands still while the menu or the bank is open, and what workers break meanwhile does not count.
	if (Rush && IsMenuOpen()) bRushHeld = true;
	else if (Rush)
	{
		if (bRushHeld) Rush->Resume();
		bRushHeld = false;
		if (!Rush->Tick(DeltaTime, Me->Eyes->GetComponentLocation(), GetControlRotation().Vector())) EndRush();
	}
	if (Village->IsCarrying())
	{
		// Small things close by, between the hands; large ones at arm's length, low enough to look over.
		const FRotationMatrix Look(GetControlRotation());
		const double Deep = Village->CarriedReach(Look.GetUnitAxis(EAxis::X)), Wide = Village->CarriedReach(Look.GetUnitAxis(EAxis::Y));
		const double Far = FMath::Clamp(52.0 + 1.1 * FMath::Max(Deep, 0.6 * Wide), 62.0, 130.0);
		Village->Carry(Me->Eyes->GetComponentLocation() + Look.GetUnitAxis(EAxis::X) * Far - Look.GetUnitAxis(EAxis::Z) * (0.27 * Far), GetControlRotation(), DeltaTime);
		HeldHalf = FMath::FInterpTo(HeldHalf, Wide / Far, DeltaTime, 9.0);        // as wide as it looks from here
	}
	if (Keeper && Keeper->IsCarrying())
	{
		// Held out before the eyes, under its arms; it looks at who holds it, and does with its hands what it likes.
		const FVector Eyes = Me->Eyes->GetComponentLocation(), Ahead = FRotator(0.0, GetControlRotation().Yaw, 0.0).Vector(), Way = GetControlRotation().Vector();
		Keeper->Carry(Eyes, Eyes + Ahead * 74.0 + FVector(0, 0, FMath::Clamp(40.0 * Way.Z, -30.0, 24.0) - 26.0), GetControlRotation().Yaw + 180.0);
		HeldHalf = FMath::FInterpTo(HeldHalf, 0.24, DeltaTime, 9.0);
	}
	if (Keeper && GetWorld()->GetTimeSeconds() > EarnedNext)
	{
		// What the workers bring in is told now and then, not stone by stone.
		TArray<TPair<village::Stock, double>> In;
		EarnedNext = GetWorld()->GetTimeSeconds() + 6.0;
		if (Keeper->TakeEarned(In)) for (const TPair<village::Stock, double>& E : In) Note(FString::Printf(TEXT("Workers: +%.1f kg %s"), E.Value, *FString(village::nameOf(E.Key)).ToLower()), FLinearColor(0.80f, 0.95f, 0.66f));
	}
	if (bBuilding) TickBuild(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector());
	else FeelAhead(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector());
	HoldTool(DeltaTime);
	HoldHands(DeltaTime);
}

// ---- The hands ------------------------------------------------------------------------------------------------------------

void AVillageController::UseHands(const FVector& Eyes, const FVector& Way)
{
	TookAt = GetWorld()->GetTimeSeconds();
	GripClock = 0.0;
	if (Village->IsCarrying()) { Village->LetGo(FVector::ZeroVector); return; }
	if (Keeper && Keeper->IsCarrying()) { Keeper->PutDown(FVector::ZeroVector); return; }
	if (const int32 I = GolemAhead(Eyes, Way); I != INDEX_NONE) { Keeper->PickUp(I); return; }
	const FVillageGrip G = Village->Feel(Eyes, Way, Reach);
	const bool bDone = Village->Use(G, Way);
	if (bDone && G.What != EVillageGrip::Open && G.What != EVillageGrip::Shut) SoundOfBlow(G.At, village::Soil, -0.7);
}

void AVillageController::PushOrThrow(const FVector& Eyes, const FVector& Way)
{
	PushedAt = GetWorld()->GetTimeSeconds();
	GripClock = 0.0;
	if (Keeper && Keeper->IsCarrying()) Keeper->PutDown(Way * 380.0 + FVector(0, 0, 150));
	else if (Village->IsCarrying()) Village->LetGo((Way * 720.0 + FVector(0, 0, 90)) * FMath::Clamp(FMath::Sqrt(22.0 / FMath::Max(1.0, Village->CarriedKg())), 0.3, 1.0));
	else if (const int32 I = GolemAhead(Eyes, Way); I != INDEX_NONE) Keeper->Push(I, Way);
	else Village->Shove(Eyes, Way, Reach);
}

/** Ten times a second: what is in front of the hands, and what they would do with it. */
void AVillageController::FeelAhead(const FVector& Eyes, const FVector& Way)
{
	const double Now = GetWorld()->GetTimeSeconds();
	if (Now < GripClock) return;
	GripClock = Now + 0.1;
	// What F does with a loose thing: into the bank with it, or only out of the way, if it is of a stuff of another kind of place that no
	// account takes (the one in the hands, if there is one, whatever the grip says).
	const auto Worth = [this](const FVillageGrip& Thing, double Kg) { return Village->IsWorthNothing(Thing) ? FString(TEXT("F: clear it away")) : FString::Printf(TEXT("F: into the bank (%.1f kg)"), Kg * village::Salvaged); };
	if (const AVillageGolem* G = Keeper && Keeper->IsCarrying() ? Keeper->Golem(Keeper->CarriedOne()) : nullptr)
	{
		Hint = FString::Printf(TEXT("%s     left click: put down     right click: throw     F: back into the bank (%.0f kg %s)"), *G->Called, AVillageGolemKeeper::Price(G->bWorker), *FString(village::nameOf(G->Stock)).ToLower());
		bCanGrip = true;
		return;
	}
	if (const int32 I = Village->IsCarrying() ? INDEX_NONE : GolemAhead(Eyes, Way); I != INDEX_NONE)
	{
		Hint = Keeper->Describe(I);
		if (Keeper->Golem(I)->Cracked > 0.3) Hint += TEXT("     cracked");
		if (Tool == EVillageTool::Hands) Hint += TEXT("     left click: pick up     right click: push");
		bCanGrip = Tool == EVillageTool::Hands;
		return;
	}
	const int32 Built = Village->IsCarrying() ? INDEX_NONE : Village->BuiltAhead(Eyes, Way, Reach);
	if (Tool != EVillageTool::Hands)
	{
		Hint.Reset();
		bCanGrip = false;
		if (SwingAt >= 0.0 && Now < SwingAt + SwingTook) return;
		if (Built != INDEX_NONE) { Hint = FString::Printf(TEXT("F: take it back into the bank (%.0f kg)"), Village->Weight(Built)); return; }
		const FVillageGrip Loose = Village->Feel(Eyes, Way, Reach);
		if (Loose.What == EVillageGrip::PickUp) Hint = Worth(Loose, Loose.Kg);
		else if (Loose.What == EVillageGrip::TooHeavy && (Loose.Piece != INDEX_NONE || Loose.Rest != INDEX_NONE)) Hint = FString::Printf(TEXT("%.0f kg: too heavy %s, break it smaller"), Loose.Kg, Village->IsWorthNothing(Loose) ? TEXT("to clear away") : TEXT("for the bank"));
		return;
	}
	if (Village->IsCarrying())
	{
		Hint = FString::Printf(TEXT("%.0f kg     left click: put it down     right click: throw it     "), Village->CarriedKg()) + Worth(FVillageGrip(), Village->CarriedKg());
		bCanGrip = true;
		return;
	}
	if (Built != INDEX_NONE) { Hint = FString::Printf(TEXT("F: take it back into the bank (%.0f kg)"), Village->Weight(Built)); bCanGrip = false; return; }
	const FVillageGrip G = Village->Feel(Eyes, Way, Reach);
	bCanGrip = G.What != EVillageGrip::Nothing && G.What != EVillageGrip::TooHeavy;
	switch (G.What)
	{
	case EVillageGrip::PickUp: Hint = (G.Kg < 1.0 ? FString::Printf(TEXT("Pick up (%.1f kg)     "), G.Kg) : FString::Printf(TEXT("Pick up (%.0f kg)     "), G.Kg)) + Worth(G, G.Kg); break;
	case EVillageGrip::TooHeavy: Hint = G.Piece != INDEX_NONE ? FString::Printf(TEXT("Too heavy to lift (%.0f kg)     right click: push"), G.Kg) : FString(TEXT("Too heavy to pull out")); break;
	case EVillageGrip::Open: Hint = TEXT("Open"); break;
	case EVillageGrip::Shut: Hint = TEXT("Shut"); break;
	case EVillageGrip::PullOut: Hint = TEXT("Pull it out"); break;
	case EVillageGrip::Take: Hint = TEXT("Take it off"); break;
	default: Hint.Reset();
	}
}

/** Both hands in view: at rest, reaching for what they can take, holding it, pushing. */
void AVillageController::HoldHands(float DeltaTime)
{
	AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter());
	UVillageMeshComponent* Parts[] = { Me->InHand, Me->OffHand };
	if (Tool != EVillageTool::Hands)
	{
		if (Me->OffHand->GetMesh().IsValid()) Me->OffHand->SetMesh(FVillageMeshPtr());
		for (int32 K = 0; K < 2; ++K) { Hands[K].At = FVector(38.0, K ? -20.0 : 20.0, -44.0); Hands[K].bDrawn = false; }      // they come up from below
		return;
	}
	const double Now = GetWorld()->GetTimeSeconds(), Pushing = (Now - PushedAt) / 0.42, Taking = (Now - TookAt) / 0.32;
	const bool bCarries = Village->IsCarrying() || (Keeper && Keeper->IsCarrying());
	const double Walks = FMath::Clamp(Me->GetVelocity().Size2D() / 300.0, 0.0, 1.5);
	for (int32 K = 0; K < 2; ++K)
	{
		const double Side = K ? -1.0 : 1.0;
		FHand Want;
		int32 Pose = village::HandScan::Loose;
		if (Pushing < 1.0)                                                       // palms forward, out and back
		{
			const double Out = FMath::Sin(UE_PI * FMath::Clamp(Pushing, 0.0, 1.0));
			Want.At = FVector(34.0 + 26.0 * Out, Side * 12.0, -21.0 + 9.0 * Out);
			Want.Turn = FRotator(18.0 + 50.0 * Out, 0.0, Side * -10.0);
			Pose = village::HandScan::Open;
		}
		else if (bCarries) { Want.At = FVector(47.0, Side * FMath::Clamp(47.0 * HeldHalf + 3.5, 8.0, 21.0), -17.5); Want.Turn = FRotator(18.0, Side * -14.0, Side * 62.0); Pose = village::HandScan::Hold; }
		else if (Taking < 1.0 && K == 0) { Want.At = FVector(56.0, 5.0, -16.0); Want.Turn = FRotator(16.0, -8.0, 22.0); Pose = village::HandScan::Shut; }
		else if (bCanGrip && K == 0) { Want.At = FVector(47.0, 12.0, -20.0); Want.Turn = FRotator(16.0, -10.0, 26.0); Pose = village::HandScan::Open; }
		else { Want.At = FVector(41.0, Side * 17.0, -23.0); Want.Turn = FRotator(17.0, Side * -12.0, Side * 34.0); }
		FHand& H = Hands[K];
		const float Quick = Pushing < 1.0 || Taking < 1.0 ? 24.0f : 11.0f;
		H.At = FMath::VInterpTo(H.At, Want.At, DeltaTime, Quick);
		H.Turn = FMath::RInterpTo(H.Turn, Want.Turn, DeltaTime, Quick);
		if (Scan.colors.size() && (!H.bDrawn || H.Share[Pose] < 1.0))
		{
			const double Step = H.Share[Pose] > 0.985 ? 1.0 : 1.0 - FMath::Exp(-1.1 * Quick * DeltaTime);
			for (int32 I = 0; I < village::HandScan::Poses; ++I) H.Share[I] += ((I == Pose ? 1.0 : 0.0) - H.Share[I]) * Step;
			village::Mesh M;
			village::makeHand(Scan, K == 1, H.Share, M);
			if (Village->ToolMaterial) Parts[K]->SetMaterial(0, Village->ToolMaterial);
			Parts[K]->SetMesh(FVillageMeshData::From(M));
			H.bDrawn = true;
		}
		// In step with the feet, one against the other.
		const FVector Sway(1.3 * Walks * Side * FMath::Sin(0.5 * Bob), 0.4 * Walks * FMath::Sin(0.5 * Bob), (0.25 + 0.8 * Walks) * FMath::Sin(Bob + (K ? 1.2 : 0.0)));
		Parts[K]->SetRelativeLocationAndRotation((H.At + Sway) * HandScale, H.Turn);
	}
}

// ---- The person among walls and falling things -----------------------------------------------------------------------------

/** Walls appear where there were none: a village is broken and falls about the person's ears.  Whoever is inside something solid
 *  is moved out by the shortest way; if that does not work within a moment, back to where there was room. */
void AVillageController::KeepFree(double Now, float DeltaTime)
{
	ACharacter* Me = GetCharacter();
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	float Radius, Half;
	Me->GetCapsuleComponent()->GetScaledCapsuleSize(Radius, Half);
	const FVector At = Me->GetActorLocation(), Feet = At - FVector(0.0, 0.0, Half);
	// Someone who pushes on and gets nowhere may be caught between loose pieces: those let them through.
	const bool bPressed = Me->GetLastMovementInputVector().SizeSquared() > 0.1 && Me->GetVelocity().Size2D() < 25.0;
	if (!bPressed) PressedSince = Now;
	else if (Now - PressedSince > 0.7) { Village->LetThroughNear(At, Radius + 3.0f, Half - 4.0f); PressedSince = Now - 0.4; }
	FVector Out;
	FString What;
	if (Village->MakeRoom(At, Radius - 3.0f, Half - 3.0f, &Out, &What))
	{
		StuckSince = 0.0;
		if (Move->IsFalling() || (Frees.Num() && FVector::DistSquared(Frees.Last(), Feet) < 35.0 * 35.0) || !Village->MakeRoom(At, Radius, Half, nullptr)) return;
		if (Frees.Num() >= 8) Frees.RemoveAt(0, 1, EAllowShrinking::No);
		Frees.Add(Feet);
		return;
	}
	if (StuckSince <= 0.0)
	{
		StuckSince = Now;
		++TimesStuck;
		UE_LOG(LogVillage, Log, TEXT("The person is inside %s at %s; moved out (%d times so far)."), *What, *At.ToCompactString(), TimesStuck);
	}
	if (Now - StuckSince < 0.4 && Out.SizeSquared() > 0.01)
	{
		Me->SetActorLocation(At + Out.GetClampedToMaxSize(12.0), false, nullptr, ETeleportType::TeleportPhysics);
		return;
	}
	const auto Go = [&](const FVector& To)
	{
		if (!Village->MakeRoom(To + FVector(0.0, 0.0, Half + 1.0), Radius, Half, nullptr)) return false;
		Move->StopMovementImmediately();
		Me->SetActorLocation(To + FVector(0.0, 0.0, Half + 1.0), false, nullptr, ETeleportType::TeleportPhysics);
		StuckSince = 0.0;
		++TimesBack;
		UE_LOG(LogVillage, Log, TEXT("There was no short way out: the person is back at %s (%d times so far)."), *To.ToCompactString(), TimesBack);
		return true;
	};
	// Where one stood a moment ago, else somewhere close by, and only then a place farther back.
	const auto Around = [&](double From, double Until)
	{
		for (double Far = From; Far < Until; Far *= 1.35)
			for (int32 K = 0; K < 12; ++K)
			{
				const FVector To = Feet + FVector(FMath::Cos(K * UE_TWO_PI / 12), FMath::Sin(K * UE_TWO_PI / 12), 0.0) * Far;
				if (Go(To) || Go(FVector(To.X, To.Y, Village->GroundAt(To)))) return true;
			}
		return false;
	};
	for (int32 I = Frees.Num() - 1; I >= 0; --I) if (FVector::DistSquared(Frees[I], Feet) < 400.0 * 400.0 && Go(Frees[I])) return;
	if (Around(40.0, 400.0)) return;
	for (int32 I = Frees.Num() - 1; I >= 0; --I) if (Go(Frees[I])) return;
	Around(400.0, 1500.0);
}

void AVillageController::OnBumped(const FVector& From, const FVector& Speed, double Kg)
{
	ACharacter* Me = GetCharacter();
	if (!Me || !bArrived) return;
	++TimesBumped;
	const double Hard = FMath::Clamp(Speed.Size() / 500.0 * FMath::Pow(Kg / 12.0, 0.35), 0.15, 2.2);
	const FVector Way = Speed.GetSafeNormal(), In = FRotationMatrix(FRotator(0.0, GetControlRotation().Yaw, 0.0)).InverseTransformVector(Way);
	Jerk = FVector2D(3.0 * In.Y, 2.6 * In.Z - 1.2 * In.X) * Hard;
	Me->GetCharacterMovement()->AddImpulse(Way.GetSafeNormal2D() * FMath::Min(170.0, 90.0 * Hard), true);
	const FVector Ear = Me->GetPawnViewLocation();
	SoundOfBlow(Ear + (From - Ear).GetClampedToMaxSize(60.0), village::Soil, 0.9 * Hard);
	UE_LOG(LogVillage, Log, TEXT("%.1f kg hit the person at %.1f m/s (%d times so far)."), Kg, Speed.Size() / 100.0, TimesBumped);
}

void AVillageController::HoldTool(float DeltaTime)
{
	AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter());
	UVillageMeshComponent* Hand = Me->InHand;
	const FVillageMeshPtr Want = Tool == EVillageTool::Hands ? FVillageMeshPtr() : ToolMeshes[(int32)Tool];
	if (Want.IsValid() && Hand->GetMesh() != Want)
	{
		if (!Shiny && Village->ToolMaterial) Shiny = UMaterialInstanceDynamic::Create(Village->ToolMaterial, this);
		if (Shiny) Hand->SetMaterial(0, Shiny);
		Hand->SetMesh(Want);
	}
	// Where the hand is through a swing: a short lift while the shine runs up the tool, back over the shoulder, down onto the wall,
	// a short rest there, and home.
	struct FPose { double At, X, Y, Z, Pitch, Yaw, Roll; };
	static const FPose Light[] = { { 0.0, 46, 27, -46, -22, -8, 6 }, { 0.20, 45, 24, -43, -15, -4, 9 }, { 0.41, 34, 30, -24, 38, 2, 10 }, { 0.58, 64, 12, -30, -82, -16, 2 }, { 0.68, 62, 12, -31, -78, -15, 2 }, { 1.0, 46, 27, -46, -22, -8, 6 } };
	static const FPose Heavy[] = { { 0.0, 46, 27, -46, -22, -8, 6 }, { 0.22, 45, 22, -41, -13, -4, 10 }, { 0.46, 24, 20, 30, 74, 0, 4 }, { 0.54, 24, 20, 32, 78, 0, 4 }, { 0.65, 70, 5, -26, -88, -8, 0 }, { 0.76, 68, 5, -28, -84, -8, 0 }, { 1.0, 46, 27, -46, -22, -8, 6 } };
	const double Now = GetWorld()->GetTimeSeconds(), Raised = bHeavy ? 0.54 : 0.41;
	const auto Clock = [&] { return SwingAt >= 0.0 ? FMath::Clamp((Now - SwingAt) / SwingTook, 0.0, 1.0) : 0.0; };
	double T = Clock();
	const double Power = (bHeavy ? 1.9 : 0.85) * (Rush ? Rush->ToolPower() : 1.0);
	if (SwingAt >= 0.0 && !bLanded)
	{
		// The blow is worked out while the tool is in the air.  On a slow computer it waits up there, but never for long.
		Village->Aim(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector(), FRotationMatrix(GetControlRotation()).GetUnitAxis(EAxis::Z), Tool, Power, Reach);
		if (T > Raised && T - DeltaTime / SwingTook < Raised + 1.0e-6 && SwingHeld < 0.4 && !Village->IsAimReady())
		{
			const double Wait = FMath::Min((double)DeltaTime, (T - Raised) * SwingTook);
			if (SwingHeld == 0.0) ++HeldTimes;
			SwingAt += Wait;
			SwingHeld += Wait;
			HeldMost = FMath::Max(HeldMost, SwingHeld);
			T = Clock();
		}
	}
	const TConstArrayView<FPose> Poses = bHeavy ? TConstArrayView<FPose>(Heavy) : TConstArrayView<FPose>(Light);
	int32 K = 0;
	while (K + 2 < Poses.Num() && Poses[K + 1].At <= T) ++K;
	const FPose &A = Poses[K], &B = Poses[K + 1];
	double F = FMath::Clamp((T - A.At) / (B.At - A.At), 0.0, 1.0);
	const double Hit = bHeavy ? 0.65 : 0.58, Lit = bHeavy ? 0.27 : 0.24;
	F = FMath::IsNearlyEqual(B.At, Hit) ? F * F : F * F * (3.0 - 2.0 * F);          // the blow gathers speed
	const double Speed = Me->GetVelocity().Size2D(), Walks = FMath::Clamp(Speed / 300.0, 0.0, 1.5);
	Bob += DeltaTime * (3.0 + 7.0 * Walks);
	const FVector Sway(0.0, 0.9 * Walks * FMath::Sin(0.5 * Bob), (0.25 + 1.1 * Walks) * FMath::Sin(Bob));
	const FVector At(FMath::Lerp(A.X, B.X, F), FMath::Lerp(A.Y, B.Y, F), FMath::Lerp(A.Z, B.Z, F));
	if (Want.IsValid()) Hand->SetRelativeLocationAndRotation((At + Sway) * HandScale, FRotator(FMath::Lerp(A.Pitch, B.Pitch, F), FMath::Lerp(A.Yaw, B.Yaw, F), FMath::Lerp(A.Roll, B.Roll, F)));
	if (!bLanded && T >= Hit)
	{
		bLanded = true;
		const FRotationMatrix View(GetControlRotation());
		bStriking = true;
		if (const int32 I = GolemAhead(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector()); I != INDEX_NONE)
		{
			const AVillageGolem* G = Keeper->Golem(I);
			const FString Called = G->Called, Stuff = FString(village::nameOf(G->Stock)).ToLower();
			if (Keeper->Smash(I, GetControlRotation().Vector(), Tool, Power)) Note(FString::Printf(TEXT("%s is in pieces: F takes the %s back, less a fifth"), *Called, *Stuff), FLinearColor(1.0f, 0.75f, 0.55f));
		}
		else Village->Strike(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector(), View.GetUnitAxis(EAxis::Z), Tool, Power, Reach);
		bStriking = false;
	}
	// The shine: up the handle, over the head and off it.
	static const double Heads[] = { 48.5, 59.5, 53.0 }, Fronts[] = { 9.0, 16.0, 13.0 };
	const double Head = Heads[FMath::Min((int32)Tool, 2)], After = (T - Hit) * SwingTook;
	double Glow = SwingAt < 0.0 || T >= 1.0 ? 0.0 : After > 0.0 ? FMath::Max(0.0, 1.0 - After / 0.16) : FMath::Min(1.0, T / 0.05);
	if (Shiny && Want.IsValid())
	{
		const double Up = FMath::Min(1.0, T / Lit);
		Shiny->SetScalarParameterValue(TEXT("Shine"), (float)FMath::Lerp(-30.0, Head + 30.0, Up));
		Shiny->SetScalarParameterValue(TEXT("Glow"), (float)(Glow * (bHeavy ? 1.3 : 1.0)));
	}
	HeadGlint.Bright = Want.IsValid() && SwingAt >= 0.0 ? (float)FMath::Max(0.0, 1.0 - FMath::Abs(T - 0.8 * Lit) * SwingTook / 0.09) : 0.0f;
	HeadGlint.At = Hand->GetComponentTransform().TransformPosition(FVector(Fronts[FMath::Min((int32)Tool, 2)], 0.0, Head));
	HeadGlint.Size = bHeavy ? 1.35f : 1.0f;
	HeadGlint.Turn = (float)(0.35 + 1.6 * T);
	if (SwingHeld > 0.0 && !bLanded)                 // the tool waits, out of sight: a glimmer where it will land
	{
		HeadGlint.At = Me->Eyes->GetComponentLocation() + GetControlRotation().Vector() * 100.0;
		HeadGlint.Bright = (float)(0.55 + 0.35 * FMath::Sin(22.0 * Now));
	}
	BlowGlint.Bright = (float)FMath::Square(FMath::Max(0.0, 1.0 - (Now - FlashAt) / 0.17));
	// Footsteps.
	if (!Me->GetCharacterMovement()->IsFalling() && Speed > 60.0)
	{
		Stride += Speed * DeltaTime;
		if (Stride > (Speed > 400.0 ? 210.0 : 150.0)) { Stride = 0.0; SoundOfBlow(Me->GetActorLocation() - FVector(0, 0, 85), -1, FMath::Clamp(Speed / 300.0, 0.5, 1.5)); }
	}
}

// ---- Sounds, made from a few ringing tones and noise ---------------------------------------------------------------------

void AVillageController::PlayAt(const FVector& At, const TArray<int16>& Sound, float Loud)
{
	USoundWaveProcedural* W = NewObject<USoundWaveProcedural>(this);
	W->SetSampleRate(22050);
	W->NumChannels = 1;
	W->Duration = Sound.Num() / 22050.0f;
	W->bLooping = false;
	W->QueueAudio((const uint8*)Sound.GetData(), Sound.Num() * 2);
	UGameplayStatics::PlaySoundAtLocation(this, W, At, FRotator::ZeroRotator, Loud, 1.0f, 0.0f, Fading);
}

void AVillageController::SoundOfBlow(const FVector& At, int32 Material, double Power)
{
	if (!GetWorld()->GetAudioDeviceRaw()) return;
	// Tones a thing rings with (Hz), how long they last (s), and the knock of noise at the start.
	struct FRing { float Tone[4]; float Lasts, Knock, KnockLasts, Dull; };
	static const FRing Step{ { 0, 0, 0, 0 }, 0.02f, 0.5f, 0.035f, 0.10f }, Brick{ { 540, 1240, 2350, 3900 }, 0.030f, 0.9f, 0.022f, 0.45f }, Stone{ { 1150, 2480, 4100, 6200 }, 0.040f, 0.8f, 0.012f, 0.7f },
		Plaster{ { 210, 460, 0, 0 }, 0.035f, 0.9f, 0.040f, 0.22f }, Tile{ { 1900, 3270, 4730, 7100 }, 0.070f, 0.5f, 0.008f, 0.8f }, Wood{ { 165, 395, 720, 1310 }, 0.075f, 0.6f, 0.012f, 0.30f },
		Rotten{ { 110, 240, 0, 0 }, 0.040f, 0.8f, 0.030f, 0.15f }, Earth{ { 85, 0, 0, 0 }, 0.05f, 0.7f, 0.05f, 0.08f };
	const FRing* R = &Step;
	if (Material >= 0)
		switch (village::stuffOf((village::Material)Material).family)
		{
		case village::Family::Brick: R = &Brick; break;
		case village::Family::Stone: R = &Stone; break;
		case village::Family::Plaster: R = &Plaster; break;
		case village::Family::Tile: R = &Tile; break;
		case village::Family::Wood: R = &Wood; break;
		case village::Family::Rotten: R = &Rotten; break;
		default: R = &Earth;
		}
	const int32 N = (int32)(22050 * (Material < 0 ? 0.10f : 0.42f));
	TArray<int16> S;
	S.SetNumUninitialized(N);
	float Phase[4], Turn[4], Low = 0.0f;
	const float Pitch = FMath::FRandRange(0.88f, 1.13f);
	for (int32 K = 0; K < 4; ++K) { Phase[K] = 0.0f; Turn[K] = 2.0f * PI * R->Tone[K] * Pitch / 22050.0f; }
	for (int32 I = 0; I < N; ++I)
	{
		const float T = I / 22050.0f;
		Low += R->Dull * (FMath::FRandRange(-1.0f, 1.0f) - Low);
		float V = R->Knock * Low * FMath::Exp(-T / R->KnockLasts) * 1.6f;
		for (int32 K = 0; K < 4; ++K)
			if (R->Tone[K] > 0.0f)
			{
				Phase[K] += Turn[K];
				V += 0.32f / (1 + 0.6f * K) * FMath::Sin(Phase[K]) * FMath::Exp(-T * (1 + 0.5f * K) / R->Lasts);
			}
		S[I] = (int16)(FMath::Clamp(V, -1.0f, 1.0f) * 24000.0f * FMath::Min(1.0f, (N - I) / 400.0f));
	}
	PlayAt(At, S, (float)FMath::Clamp(Material < 0 ? 0.10 * Power : 0.35 + 0.3 * Power, 0.03, 1.0));
}

/** Old wood that moves: many small slips, one after the other, that ring in the board. */
static TArray<int16> Creak(double Seconds, double Pitch, double Tone, double Cracks)
{
	TArray<int16> S;
	S.SetNumUninitialized((int32)(22050 * Seconds));
	const double Off = FMath::FRandRange(0.0, 100.0);
	double Next = 0.0, Ring = 0.0, Phase = 0.0, Snap = 0.0;
	for (int32 I = 0; I < S.Num(); ++I)
	{
		const double T = I / 22050.0, F = T / Seconds;
		if (I >= Next)                                                           // a slip: the next one follows sooner where the door moves faster
		{
			const double Rate = Pitch * (0.55 + 0.9 * FMath::Sin(UE_PI * FMath::Min(1.0, F * 1.1))) * (1.0 + 0.45 * FMath::PerlinNoise1D((float)(Off + 5.0 * T)));
			Next = I + 22050.0 / FMath::Max(12.0, Rate) * FMath::FRandRange(0.88, 1.12);
			Ring = FMath::Clamp(0.45 + 0.9 * FMath::PerlinNoise1D((float)(Off + 40.0 + 9.0 * T)), 0.0, 1.0);
			Phase = 0.0;
		}
		if (FMath::FRand() < Cracks / 22050.0) Snap = 1.0;
		Snap *= 0.9965;
		Phase += UE_TWO_PI * Tone / 22050.0;
		const double V = Ring * (FMath::Sin(Phase) + 0.5 * FMath::Sin(2.63 * Phase) + 0.3 * FMath::Sin(4.1 * Phase)) * FMath::Exp(-Phase / 9.0) + 0.9 * Snap * FMath::FRandRange(-1.0, 1.0);
		S[I] = (int16)(FMath::Clamp(0.5 * V * FMath::Min(1.0, FMath::Min(F / 0.08, (1.0 - F) / 0.2)), -1.0, 1.0) * 24000.0);
	}
	return S;
}

void AVillageController::OnHinge(const FVector& At, double Seconds)
{
	if (GetWorld()->GetAudioDeviceRaw()) PlayAt(At, Creak(FMath::Clamp(Seconds, 0.3, 1.4), FMath::FRandRange(48.0, 80.0), FMath::FRandRange(520.0, 760.0), 0.0), 0.32f);
}

void AVillageController::OnFell(const FVector& At)
{
	if (GetWorld()->GetAudioDeviceRaw()) PlayAt(At, Creak(1.9, 34.0, 230.0, 9.0), 0.85f);
}

// ---- The bank and the golems ------------------------------------------------------------------------------------------------

/** Notes that are sung or knocked, one after the other: a golem's voice.  `Mood` above 0 rises, below 0 falls. */
static TArray<int16> Voice(village::Stock Of, double Mood)
{
	// Heavy stones speak low and slowly, tiles high and quickly; wood hums, plaster is soft.
	static const double Pitches[] = { 262, 294, 330, 220, 147, 165, 392, 494, 311, 208, 123 }, Rough[] = { 0.25, 0.2, 0.15, 0.2, 0.5, 0.35, 0.1, 0.05, 0.1, 0.12, 0.6 };
	const int32 K = FMath::Clamp((int32)Of, 0, village::NumStocks - 1), Notes = 2 + FMath::RandHelper(2);
	const double Each = 0.075 + 9.0 / Pitches[K], Base = Pitches[K] * FMath::FRandRange(0.96, 1.05);
	static const double Steps[] = { 1.0, 1.125, 1.25, 1.5, 1.6667, 2.0 };
	TArray<int16> S;
	S.SetNumZeroed((int32)(22050 * (Each * Notes + 0.12)));
	double Phase = 0.0;
	int32 At = FMath::RandHelper(3) + (Mood < 0.0 ? 2 : 0);
	for (int32 N = 0; N < Notes; ++N)
	{
		const double Tone = Base * Steps[FMath::Clamp(At, 0, 5)];
		At += Mood > 0.0 ? 1 + FMath::RandHelper(2) : -1 - FMath::RandHelper(2);
		const int32 From = (int32)(22050 * Each * N), Long = (int32)(22050 * (Each + 0.09));
		for (int32 I = 0; I < Long && From + I < S.Num(); ++I)
		{
			const double T = I / 22050.0, F = (double)I / Long, Bend = 1.0 + (Mood > 0.0 ? 0.05 : -0.09) * F + 0.012 * FMath::Sin(UE_TWO_PI * 24.0 * T);
			Phase += UE_TWO_PI * Tone * Bend / 22050.0;
			const double Open = FMath::Sin(UE_PI * FMath::Min(1.0, F * 1.15)), Shell = FMath::Min(1.0, T / 0.012) * FMath::Square(1.0 - F);
			double V = FMath::Sin(Phase) + (0.25 + 0.45 * Open) * FMath::Sin(2.0 * Phase) + 0.3 * Open * FMath::Sin(3.0 * Phase) + 0.1 * FMath::Sin(5.02 * Phase);
			V *= 1.0 - Rough[K] * (0.5 + 0.5 * FMath::Sin(Phase * 0.5));
			S[From + I] = (int16)FMath::Clamp(S[From + I] + 6800.0 * V * Shell, -32000.0, 32000.0);
		}
	}
	return S;
}

/** A heap of stones that comes together: knocks, ever faster, and a last one. */
static TArray<int16> Clatter(village::Stock Of)
{
	const bool bWood = Of == village::Stock::Timber || Of == village::Stock::RottenWood;
	const double Tone = bWood ? 330.0 : Of == village::Stock::ClayTile || Of == village::Stock::Slate ? 2100.0 : 1150.0, Lasts = bWood ? 0.030 : 0.017;
	TArray<double> V;
	V.SetNumZeroed((int32)(22050 * 1.95));
	double T = 0.05, Gap = 0.17;
	while (T < 1.75)
	{
		const double F = Tone * FMath::FRandRange(0.7, 1.4), Loud = FMath::FRandRange(0.35, 0.8);
		for (int32 I = 0, From = (int32)(22050 * T); I < 2400 && From + I < V.Num(); ++I)
		{
			const double X = I / 22050.0;
			V[From + I] += Loud * (FMath::Sin(UE_TWO_PI * F * X) + 0.5 * FMath::Sin(UE_TWO_PI * 2.37 * F * X) + FMath::FRandRange(-0.7, 0.7) * FMath::Exp(-X / 0.004)) * FMath::Exp(-X / Lasts);
		}
		T += Gap * FMath::FRandRange(0.6, 1.3);
		Gap = FMath::Max(0.045, Gap * 0.88);
	}
	TArray<int16> S;
	S.SetNumUninitialized(V.Num());
	for (int32 I = 0; I < V.Num(); ++I) S[I] = (int16)FMath::Clamp(9000.0 * V[I], -32000.0, 32000.0);
	return S;
}

void AVillageController::OnGolem(const FVector& At, village::Stock Of, AVillageGolemKeeper::ESound What, double Mood)
{
	if (!GetWorld()->GetAudioDeviceRaw()) return;
	using ESound = AVillageGolemKeeper::ESound;
	switch (What)
	{
	case ESound::Voice: PlayAt(At, Voice(Of, Mood), (float)(0.55 * FMath::Abs(Mood))); break;
	case ESound::Murmur: PlayAt(At, Voice(Of, Mood), (float)(0.4 * FMath::Abs(Mood))); break;
	case ESound::Born: PlayAt(At, Clatter(Of), 0.7f); break;
	case ESound::Clap: SoundOfBlow(At, (int32)village::skinOf(Of), -0.4); break;
	case ESound::Stone: SoundOfBlow(At, (int32)village::skinOf(Of), -0.6); break;
	default: break;
	}
}

double AVillageController::SinceBanked() const { return GetWorld()->GetTimeSeconds() - BankedAt; }

void AVillageController::Note(const FString& Text, const FLinearColor& Color)
{
	const double Now = GetWorld()->GetTimeSeconds();
	Notes.RemoveAll([&](const FNote& N) { return Now - N.At > 3.0 + N.Stays; });
	if (Notes.Num() > 5) Notes.RemoveAt(0);
	Notes.Add({ Text, Now, Color });
}

int32 AVillageController::GolemAhead(const FVector& Eyes, const FVector& Way) const { return Keeper ? Keeper->Seen(Eyes, Way, Reach) : INDEX_NONE; }

bool AVillageController::Salvage()
{
	AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter());
	if (!Me || !Keeper || !Village.IsValid()) return false;
	SalvageNext = GetWorld()->GetTimeSeconds() + 0.22;
	if (Keeper->IsCarrying())
	{
		// A golem gives back all that it cost.  Not while F is still held from salvaging.
		if (!WasInputKeyJustPressed(EKeys::F) && !Tour.bOn) return false;
		const int32 I = Keeper->CarriedOne();
		const AVillageGolem* G = Keeper->Golem(I);
		if (!G) return false;
		const FString Called = G->Called, Name = FString(village::nameOf(G->Stock)).ToLower();
		const double Much = Keeper->Reclaim(I);
		TookAt = BankedAt = GetWorld()->GetTimeSeconds();
		SalvageNext = BankedAt + 0.8;
		GripClock = 0.0;
		Note(FString::Printf(TEXT("%s is %.0f kg %s again"), *Called, Much, *Name), FLinearColor(0.80f, 0.95f, 0.66f));
		return true;
	}
	FVillageGrip G;
	if (!Village->IsCarrying())
	{
		// What was built comes back whole.  Not while F is held, or a house would be gone in a moment.
		if (const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector(); Village->BuiltAhead(Eyes, Way, Reach) != INDEX_NONE) return (Tour.bOn || WasInputKeyJustPressed(EKeys::F)) && TakeBack(Eyes, Way);
		G = Village->Feel(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector(), Reach);
		if (G.What != EVillageGrip::PickUp)
		{
			if (G.What == EVillageGrip::TooHeavy && (G.Piece != INDEX_NONE || G.Rest != INDEX_NONE) && WasInputKeyJustPressed(EKeys::F)) Note(TEXT("Too heavy: break it smaller"), FLinearColor(1.0f, 0.75f, 0.55f));
			return false;
		}
	}
	village::Stock Of = village::Stock::Count;
	village::Material Cleared = village::NumMaterials;
	const double Had = Keeper->TotalKg(), Kg = Keeper->Salvage(G, Of, Cleared);
	if (Cleared != village::NumMaterials)
	{
		// It was of a stuff that no account takes: it is out of the way, and the bank has nothing for it.  Said once for a run of such
		// things, not for every one that F clears while it is held, and again once that line has begun to fade.
		const double Now = GetWorld()->GetTimeSeconds();
		TookAt = Now;
		GripClock = 0.0;
		if (const FString Says = VillageStuffName((uint8)Cleared) + TEXT(" is worth nothing"); !Notes.Num() || Notes.Last().Text != Says || Now - Notes.Last().At > 2.0 + Notes.Last().Stays) Note(Says, FLinearColor(1.0f, 0.75f, 0.55f));
		return false;
	}
	if (Kg <= 0.0) { if (WasInputKeyJustPressed(EKeys::F)) Note(TEXT("Earth is worth nothing"), FLinearColor(1.0f, 0.75f, 0.55f)); return false; }
	TookAt = BankedAt = GetWorld()->GetTimeSeconds();
	GripClock = 0.0;
	const FString Name = FString(village::nameOf(Of)).ToLower();
	Note(FString::Printf(TEXT("+%.1f kg %s"), Kg, *Name), FLinearColor(0.80f, 0.95f, 0.66f));
	if (const double Now = Keeper->Kg(Of); Now >= village::GolemKg && Now - Kg < village::GolemKg) Note(FString::Printf(TEXT("Enough %s for a golem: B"), *Name), FLinearColor(1.0f, 0.88f, 0.55f));
	else if (Had <= 0.0) Note(TEXT("B opens the bank: 100 kg of one stuff make a golem, 500 kg a worker"), FLinearColor(1.0f, 0.88f, 0.55f));
	SoundOfBlow(Me->GetActorLocation(), (int32)village::skinOf(Of), -0.75);
	return true;
}

void AVillageController::TellGolems()
{
	const ACharacter* Me = GetCharacter();
	if (!Keeper || !Me) return;
	if (!Keeper->NumGolems()) { Note(TEXT("You have no golems yet: B"), FLinearColor::White); return; }
	Keeper->Call(Me->GetActorLocation());
	Note(Keeper->IsFollowing() ? TEXT("Golems: come along") : TEXT("Golems: stay around here"), FLinearColor(1.0f, 0.88f, 0.55f));
}

bool AVillageController::MakeGolem(village::Stock Of, bool bWorker)
{
	const ACharacter* Me = GetCharacter();
	if (!Me || !Keeper) return false;
	const FVector Ahead = FRotator(0.0, GetControlRotation().Yaw, 0.0).Vector();
	const FVector Feet = Me->GetActorLocation() - FVector(0, 0, Me->GetCapsuleComponent()->GetScaledCapsuleHalfHeight());
	// In front of the person, but on this side of a wall.
	double Far = 190.0;
	FHitResult Wall;
	if (GetWorld()->LineTraceSingleByChannel(Wall, Me->GetActorLocation(), Me->GetActorLocation() + Ahead * (Far + 40.0), ECC_Pawn, FCollisionQueryParams(SCENE_QUERY_STAT(GolemBefore), false, Me))) Far = FMath::Clamp(Wall.Distance - 40.0, 0.0, Far);
	AVillageGolem* G = Keeper->Buy(Of, bWorker, Feet + Ahead * Far, GetControlRotation().Yaw + 180.0);
	if (!G) G = Keeper->Buy(Of, bWorker, Feet, GetControlRotation().Yaw + 180.0);
	if (!G) { Note(TEXT("There is no room for a golem here"), FLinearColor(1.0f, 0.75f, 0.55f)); return false; }
	BankedAt = GetWorld()->GetTimeSeconds();
	Note(FString::Printf(TEXT("%s, a %s of %s"), *G->Called, bWorker ? TEXT("worker") : TEXT("golem"), *FString(village::nameOf(Of)).ToLower()), FLinearColor(1.0f, 0.88f, 0.55f));
	// One looks at it as it comes together.
	const AVillageWalker* W = Cast<AVillageWalker>(Me);
	if (W && !Tour.bOn) SetControlRotation((G->GetActorLocation() - W->Eyes->GetComponentLocation()).Rotation());
	return true;
}

void AVillageController::SetBankOpen(bool bOpen)
{
	UGameViewportClient* View = GetWorld() ? GetWorld()->GetGameViewport() : nullptr;
	if (bOpen == BankMenu.IsValid() || !View || (bOpen && !Keeper)) return;
	if (bOpen)
	{
		BankMenu = MakeBank();
		View->AddViewportWidgetContent(BankMenu.ToSharedRef(), 20);
	}
	else
	{
		View->RemoveViewportWidgetContent(BankMenu.ToSharedRef());
		BankMenu.Reset();
	}
	TakeMouse(!bOpen);
}

/** The colour a stuff is shown with in the bank. */
static FLinearColor ColorOf(int32 S)
{
	static const uint32 Colors[] = { 0x9C8A72, 0xB5553C, 0xDDD8CC, 0xD0AE7C, 0x868A7A, 0x7F8488, 0x4E5664, 0xD8743F, 0xCDBBA0, 0xB98A55, 0x5E5A38 };
	const uint32 C = Colors[FMath::Clamp(S, 0, village::NumStocks - 1)];
	return FLinearColor::FromSRGBColor(FColor((uint8)(C >> 16), (uint8)(C >> 8), (uint8)C));
}

TSharedRef<SWidget> AVillageController::MakeBank()
{
	const FSlateFontInfo Big = FCoreStyle::GetDefaultFontStyle("Bold", 20), Font = FCoreStyle::GetDefaultFontStyle("Regular", 12), Small = FCoreStyle::GetDefaultFontStyle("Regular", 10);
	const FLinearColor Ink(0.92f, 0.90f, 0.86f), Faint(0.62f, 0.60f, 0.56f);
	const FSlateBrush* White = FCoreStyle::Get().GetBrush("WhiteBrush");
	TWeakObjectPtr<AVillageController> Me(this);
	const auto Text = [&](TFunction<FString(AVillageGolemKeeper&)> Say, const FSlateFontInfo& F, const FLinearColor& Color, bool bWrap = true)
	{
		return SNew(STextBlock).Font(F).ColorAndOpacity(Color).AutoWrapText(bWrap).Text_Lambda([Me, Say] { return FText::FromString(Me.IsValid() && Me->Keeper ? Say(*Me->Keeper) : FString()); });
	};
	const TSharedRef<SVerticalBox> Rows = SNew(SVerticalBox);
	for (int32 I = 0; I < village::NumStocks; ++I)
	{
		const village::Stock S = (village::Stock)I;
		const auto Can = [Me, S] { return Me.IsValid() && Me->Keeper && Me->Keeper->CanMake(S, false); };
		const auto CanWork = [Me, S] { return Me.IsValid() && Me->Keeper && Me->Keeper->CanMake(S, true); };
		static const TCHAR* ToolNames[] = { TEXT("hammer"), TEXT("pickaxe"), TEXT("axe") };
		const FString ToolName = ToolNames[(int32)village::toolOf(S)];
		Rows->AddSlot().AutoHeight().Padding(FMargin(0, 2))
		[
			SNew(SBorder).BorderImage(White).BorderBackgroundColor_Lambda([Can] { return Can() ? FLinearColor(0.085f, 0.075f, 0.052f, 1.0f) : FLinearColor(0.055f, 0.051f, 0.045f, 1.0f); }).Padding(FMargin(10, 6))
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[SNew(SBox).WidthOverride(22).HeightOverride(22)[SNew(SBorder).BorderImage(White).BorderBackgroundColor(ColorOf(I))]]
				+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center).Padding(FMargin(12, 0))
				[
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight()
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f)[SNew(STextBlock).Font(Font).ColorAndOpacity(Ink).Text(FText::FromString(FString(village::nameOf(S))))]
						+ SHorizontalBox::Slot().AutoWidth()[SNew(STextBlock).Font(Font).ColorAndOpacity(Ink).Text_Lambda([Me, S] { return FText::FromString(Me.IsValid() && Me->Keeper ? FString::Printf(TEXT("%.1f kg"), Me->Keeper->Kg(S)) : FString()); })]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 5, 0, 0))
					[
						// How far it is to the next golem.
						SNew(SBox).HeightOverride(5)
						[
							SNew(SOverlay)
							+ SOverlay::Slot()[SNew(SBorder).BorderImage(White).BorderBackgroundColor(FLinearColor(0.012f, 0.011f, 0.010f, 1.0f))]
							+ SOverlay::Slot().HAlign(HAlign_Left)
							[
								SNew(SBox).WidthOverride_Lambda([Me, S] { return FOptionalSize(Me.IsValid() && Me->Keeper ? (float)(250.0 * FMath::Clamp(Me->Keeper->Kg(S) / village::GolemKg, 0.0, 1.0)) : 0.0f); })
								[SNew(SBorder).BorderImage(White).BorderBackgroundColor(ColorOf(I))]
							]
						]
					]
				]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
				[
					SNew(SBox).WidthOverride(168)
					[
						SNew(SButton).HAlign(HAlign_Center).ContentPadding(FMargin(8, 6)).IsEnabled_Lambda(Can)
							.OnClicked_Lambda([Me, S] { if (Me.IsValid() && Me->MakeGolem(S, false)) Me->SetBankOpen(false); return FReply::Handled(); })
							[Text([S](AVillageGolemKeeper& K) { FString Why; return K.CanMake(S, false, &Why) ? FString(TEXT("Golem: 100 kg")) : Why; }, Font, Ink, false)]
					]
				]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(8, 0, 0, 0))
				[
					SNew(SBox).WidthOverride(272)
					[
						SNew(SButton).HAlign(HAlign_Center).ContentPadding(FMargin(8, 6)).IsEnabled_Lambda(CanWork)
							.ToolTipText(FText::FromString(FString::Printf(TEXT("Looks for %s by itself, breaks it with its %s and brings it into the bank"), *FString(village::nameOf(S)).ToLower(), *ToolName)))
							.OnClicked_Lambda([Me, S] { if (Me.IsValid() && Me->MakeGolem(S, true)) Me->SetBankOpen(false); return FReply::Handled(); })
							[Text([S, ToolName](AVillageGolemKeeper& K) { FString Why; return K.CanMake(S, true, &Why) ? FString::Printf(TEXT("Worker with %s: 500 kg"), *ToolName) : Why; }, Font, Ink, false)]
					]
				]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(12, 0, 0, 0))
				[
					SNew(SBox).WidthOverride(112)
					[
						Text([S](AVillageGolemKeeper& K)
						{
							const int32 N = K.NumOf(S, false), M = K.NumOf(S, true);
							FString T = N ? FString::Printf(TEXT("%d golem%s"), N, N > 1 ? TEXT("s") : TEXT("")) : FString();
							if (M) T += FString::Printf(TEXT("%s%d worker%s"), N ? TEXT(", ") : TEXT(""), M, M > 1 ? TEXT("s") : TEXT(""));
							return T;
						}, Small, Ink)
					]
				]
			]
		];
	}
	const FMargin Gap(0, 6);
	return SNew(SOverlay)
		+ SOverlay::Slot()[SNew(SBorder).BorderImage(White).BorderBackgroundColor(FLinearColor(0, 0, 0, 0.45f))]
		+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
		[
			SNew(SBorder).BorderImage(White).BorderBackgroundColor(FLinearColor(0.035f, 0.032f, 0.028f, 0.96f)).Padding(FMargin(26, 18))
			[
				SNew(SBox).WidthOverride(900)
				[
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f)[SNew(STextBlock).Font(Big).ColorAndOpacity(Ink).Text(FText::FromString(TEXT("The bank")))]
						+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom)[Text([](AVillageGolemKeeper& K) { return FString::Printf(TEXT("%.0f kg in all     %d of %d golems, %d of %d workers"), K.TotalKg(), K.NumGolems(), AVillageGolemKeeper::Most, K.NumWorkers(), AVillageGolemKeeper::MostWorkers); }, Font, Faint)]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Text([](AVillageGolemKeeper&) { return FString(TEXT("Break something, look at a loose piece and press F: four fifths of its weight go into the bank. 100 kg of one stuff make a golem of it, 500 kg a worker, which looks for more of its stuff by itself. With empty hands (4) a golem can be picked up; F then turns it back into all that it cost.")); }, Font, Faint)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Rows]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).Padding(FMargin(0, 0, 8, 0))
						[
							SNew(SButton).HAlign(HAlign_Center).ContentPadding(FMargin(12, 7)).OnClicked_Lambda([Me] { if (Me.IsValid()) Me->TellGolems(); return FReply::Handled(); })
								[Text([](AVillageGolemKeeper& K) { return FString(K.IsFollowing() ? TEXT("Golems come along (G)") : TEXT("Golems stay where they are (G)")); }, Font, Ink)]
						]
						+ SHorizontalBox::Slot().FillWidth(1.0f)
						[
							SNew(SButton).HAlign(HAlign_Center).ContentPadding(FMargin(12, 7)).OnClicked_Lambda([Me] { if (Me.IsValid()) Me->SetBankOpen(false); return FReply::Handled(); })
								[SNew(STextBlock).Font(Font).Text(FText::FromString(TEXT("Back (B)")))]
						]
					]
				]
			]
		];
}

// ---- The menu --------------------------------------------------------------------------------------------------------------

void AVillageController::SetMenuOpen(bool bOpen)
{
	UGameViewportClient* View = GetWorld() ? GetWorld()->GetGameViewport() : nullptr;
	if (bOpen == Menu.IsValid() || !View) return;
	SetBankOpen(false);
	if (bOpen)
	{
		Menu = Face == EFace::Modes ? MakeModes() : Face == EFace::Over ? MakeOver() : Face == EFace::Places ? MakePlaces() : MakeMenu();
		View->AddViewportWidgetContent(Menu.ToSharedRef(), 20);
	}
	else
	{
		View->RemoveViewportWidgetContent(Menu.ToSharedRef());
		Menu.Reset();
		if (Face == EFace::Modes) ArrivedAt = FPlatformTime::Seconds();       // the keys are shown from now
		Face = EFace::Menu;
		KeepSettings();
	}
	TakeMouse(!bOpen);
}

void AVillageController::OpenFace(EFace Which)
{
	SetMenuOpen(false);
	Face = Which;
	SetMenuOpen(true);
}

/** A sheet in the middle of the screen: a title, some lines, and buttons one under the other. */
static TSharedRef<SWidget> Sheet(const FString& Title, const TArray<FString>& Lines, const TArray<TPair<FString, TFunction<void()>>>& Buttons)
{
	const FSlateFontInfo Big = FCoreStyle::GetDefaultFontStyle("Bold", 22), Font = FCoreStyle::GetDefaultFontStyle("Regular", 13);
	const FLinearColor Ink(0.92f, 0.90f, 0.86f);
	const TSharedRef<SVerticalBox> Rows = SNew(SVerticalBox);
	Rows->AddSlot().AutoHeight().Padding(FMargin(0, 4, 0, 12))[SNew(STextBlock).Text(FText::FromString(Title)).Font(Big).ColorAndOpacity(Ink)];
	for (const FString& L : Lines) Rows->AddSlot().AutoHeight().Padding(FMargin(0, 4))[SNew(STextBlock).Text(FText::FromString(L)).Font(Font).ColorAndOpacity(Ink).AutoWrapText(true)];
	for (const TPair<FString, TFunction<void()>>& B : Buttons)
		Rows->AddSlot().AutoHeight().Padding(FMargin(0, 10, 0, 0))
		[
			SNew(SButton).HAlign(HAlign_Center).ContentPadding(FMargin(12, 11)).OnClicked_Lambda([Do = B.Value] { Do(); return FReply::Handled(); })
				[SNew(STextBlock).Text(FText::FromString(B.Key)).Font(Font)]
		];
	return SNew(SOverlay)
		+ SOverlay::Slot()[SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0, 0, 0, 0.45f))]
		+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
		[
			SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0.035f, 0.032f, 0.028f, 0.96f)).Padding(FMargin(30, 24))
				[SNew(SBox).WidthOverride(520)[Rows]]
		];
}

TSharedRef<SWidget> AVillageController::MakeModes()
{
	TWeakObjectPtr<AVillageController> Me(this);
	const FVillageWords& Words = VillageWords(Village.IsValid() ? Village->PlaceKind : EVillagePlace::Village);
	const FString FreePlay = FString::Printf(TEXT("Free %s"), Words.Noun);
	const bool bPlaces = Village.IsValid() && Village->GetTextures() && Village->GetTextures()->HasTown();
	return Sheet(TEXT("How do you want to play?"),
		{ FreePlay + TEXT(": break, salvage, build and keep golems, with all the time in the world."),
		  FString::Printf(TEXT("Wrecking day: ten minutes. You begin with light tools, and what you break lets you go bigger, up to powder and boulders from the sky. Several jobs are open at once, each with its own clock: you cannot do them all, and need not. It has a bank of its own, so what you have in the free %s is safe."), Words.Noun),
		  bPlaces ? TEXT("A new place is made as a village or as an office park, whichever you choose. From the menu (Tab) you can go to another at any time.")
		          : TEXT("From the menu (Tab) you can go to another place at any time.") },
		{ { FreePlay, [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); } },
		  { TEXT("Wrecking day"), [Me] { if (Me.IsValid() && Me->Village.IsValid()) Me->AskPlace(Me->Village->Seed, true); } } });
}

/** Before a new world is made: of which kind it is to be, a button for each. */
TSharedRef<SWidget> AVillageController::MakePlaces()
{
	TWeakObjectPtr<AVillageController> Me(this);
	TArray<TPair<FString, TFunction<void()>>> Buttons;
	for (int32 K = 0; K < (int32)village::Place::Count; ++K)
	{
		const EVillagePlace Kind = (EVillagePlace)K;
		Buttons.Add(TPair<FString, TFunction<void()>>(FString(VillageWords(Kind).A), [Me, Kind]
		{
			if (!Me.IsValid()) return;
			if (Me->Wanted.bRush) Me->PlayRushIn(Kind, Me->Wanted.Seed); else Me->NewPlace(Kind, Me->Wanted.Seed);
		}));
	}
	PlacesOffered = Buttons.Num();
	return Sheet(TEXT("What kind of place?"), {}, Buttons);
}

TSharedRef<SWidget> AVillageController::MakeOver()
{
	TWeakObjectPtr<AVillageController> Me(this);
	static const TCHAR* Ranks[] = { TEXT("Apprentice"), TEXT("Wrecker"), TEXT("Foreman"), TEXT("Master wrecker"), TEXT("Earthquake") };
	static_assert(UE_ARRAY_COUNT(Ranks) == sizeof(FVillageRush::FNumbers::RankAt) / sizeof(double) + 1, "a name for every rank");
	const double P = Over.Points;
	const FVillageWords& Words = VillageWords(Over.Key.Place);
	return Sheet(FString::Printf(TEXT("%.0f %s: %s"), P, P == 1.0 ? TEXT("point") : TEXT("points"), Ranks[FVillageRush::RankOf(Over.Key.Place, P)]),
		{ P > Over.Best ? (Over.Best > 0.0 ? FString::Printf(TEXT("Your best day%s so far. The one before had %.0f."), Words.InOne, Over.Best) : FString::Printf(TEXT("Your first day%s."), Words.InOne)) : P > Over.BestHere ? FString::Printf(TEXT("Your best day in this %s. Your best %s has %.0f points."), Words.Noun, Words.Anywhere, Over.Best) : FString::Printf(TEXT("Your best day here has %.0f points, your best %s %.0f."), Over.BestHere, Words.Anywhere, Over.Best),
		  FString::Printf(TEXT("%d %s done, %d left"), Over.Won, Over.Won == 1 ? TEXT("job") : TEXT("jobs"), Over.Missed),
		  FString::Printf(TEXT("%.1f tonnes broken, %d %s, level %d of %d"), Over.Broken / 1000.0, Over.Blasts, Over.Blasts == 1 ? TEXT("blast") : TEXT("blasts"), Over.Level, FVillageRush::MostLevel) },
		{ { TEXT("Another day here"), [Me] { if (Me.IsValid()) Me->PlayRushIn(Me->Over.Key.Place, Me->Over.Key.Seed); } },
		  { TEXT("Another day in another place"), [Me] { if (Me.IsValid()) Me->AskPlace((int64)(FMath::Rand32() % 1000000), true); } },
		  { TEXT("Look around at what is left"), [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); } },
		  { FString::Printf(TEXT("Back to the free %s"), VillageWords(FreeKey.Place).Noun), [Me] { if (Me.IsValid()) Me->PlayFree(); } } });
}

TSharedRef<SWidget> AVillageController::MakeMenu()
{
	const FSlateFontInfo Big = FCoreStyle::GetDefaultFontStyle("Bold", 20), Font = FCoreStyle::GetDefaultFontStyle("Regular", 12);
	const FLinearColor Ink(0.92f, 0.90f, 0.86f), Faint(0.62f, 0.60f, 0.56f);
	TWeakObjectPtr<AVillageController> Me(this);
	const auto Line = [&](const FString& Text, const FLinearColor& Color) { return SNew(STextBlock).Text(FText::FromString(Text)).Font(Font).ColorAndOpacity(Color).AutoWrapText(true); };
	const auto Button = [&](const FString& Text, TFunction<void()> Do)
	{
		return SNew(SButton).HAlign(HAlign_Center).ContentPadding(FMargin(12, 7))
			.OnClicked_Lambda([Do] { Do(); return FReply::Handled(); })[SNew(STextBlock).Text(FText::FromString(Text)).Font(Font)];
	};
	const auto Slider = [&](const FString& Name, double AVillageController::* Value)
	{
		return SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(0.42f).VAlign(VAlign_Center)[Line(Name, Ink)]
			+ SHorizontalBox::Slot().FillWidth(0.45f).VAlign(VAlign_Center)[SNew(SSlider).Value((float)(0.5 + 0.25 * FMath::Log2(this->*Value)))
				.OnValueChanged_Lambda([Me, Value](float V) { if (Me.IsValid()) Me.Get()->*Value = FMath::Pow(2.0, 4.0 * (V - 0.5)); })]
			+ SHorizontalBox::Slot().FillWidth(0.13f).VAlign(VAlign_Center).HAlign(HAlign_Right)[SNew(STextBlock).Font(Font).ColorAndOpacity(Ink)
				.Text_Lambda([Me, Value] { return FText::FromString(Me.IsValid() ? FString::Printf(TEXT("%.0f%%"), 100.0 * (Me.Get()->*Value)) : FString()); })];
	};
	const TSharedRef<SEditableTextBox> Seed = SNew(SEditableTextBox).Font(Font).Text(FText::FromString(LexToString(Village.IsValid() ? Village->Seed : 1)));
	const auto Go = [Me, Seed]
	{
		if (!Me.IsValid()) return;
		// Any words will do for a seed: a number is taken as it is, the rest by its hash.
		const FString Text = Seed->GetText().ToString().TrimStartAndEnd();
		const int64 Number = Text.IsNumeric() ? FCString::Atoi64(*Text) : (int64)(village::hashOf(FCrc::StrCrc32(*Text), 17) >> 16);
		Me->AskPlace(Number, false);
	};
	const auto Random = [Me] { if (Me.IsValid()) Me->AskPlace((int64)(FMath::Rand32() % 1000000), false); };
	const FVillageWords& Words = VillageWords(Village.IsValid() ? Village->PlaceKind : EVillagePlace::Village);
	const FMargin Gap(0, 6);
	return SNew(SOverlay)
		+ SOverlay::Slot()[SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0, 0, 0, 0.45f))]
		+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
		[
			SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0.035f, 0.032f, 0.028f, 0.96f)).Padding(FMargin(26, 20))
			[
				SNew(SBox).WidthOverride(440)
				[
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[SNew(STextBlock).Text_Lambda([V = Village]
					{
						// The name of the place that stands.  One that is being made has none yet, and the menu may be opened meanwhile:
						// it must not go on showing the name of the place before.
						const AVillageActor* A = V.Get();
						return FText::FromString(!A ? FString(TEXT("Village")) : A->IsReady() ? A->GetPlaceName() : FString(VillageWords(A->PlaceKind).Abandoned));
					}).Font(Big).ColorAndOpacity(Ink)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Line(FString::Printf(TEXT("The seed makes everything: the land, the %s and their textures. The same seed gives the same %s."), Words.Houses, Words.Noun), Faint)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)[Seed]
						+ SHorizontalBox::Slot().AutoWidth().Padding(FMargin(8, 0, 0, 0))[Button(TEXT("Go to this place"), Go)]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Button(TEXT("Go to a random place"), Random)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)[Line(bRushDue ? FString(TEXT("Wrecking day: ten minutes, many jobs")) : FString::Printf(TEXT("Free %s"), Words.Noun), Ink)]
						+ SHorizontalBox::Slot().AutoWidth()[Button(bRushDue ? FString::Printf(TEXT("Back to the free %s"), VillageWords(FreeKey.Place).Noun) : FString(TEXT("Play a wrecking day")), [Me] { if (Me.IsValid() && Me->Village.IsValid()) { if (Me->bRushDue) Me->PlayFree(); else Me->AskPlace(Me->Village->Seed, true); } })]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 16, 0, 6))[Slider(TEXT("Mouse, left and right"), &AVillageController::MouseSpeedX)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Slider(TEXT("Mouse, up and down"), &AVillageController::MouseSpeedY)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)[SNew(STextBlock).Font(Font).ColorAndOpacity(Ink)
							.Text_Lambda([Me] { return FText::FromString(Me.IsValid() ? FString::Printf(TEXT("%s graphics, %.0f frames a second"), Me->IsFastGraphics() ? TEXT("Fast") : TEXT("Full"), Me->GetFramesPerSecond()) : FString()); })]
						+ SHorizontalBox::Slot().AutoWidth()[Button(TEXT("Change"), [Me] { if (Me.IsValid()) Me->SetFastGraphics(!Me->IsFastGraphics()); })]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)[SNew(STextBlock).Font(Font).ColorAndOpacity(Ink)
							.Text_Lambda([Me] { return FText::FromString(Me.IsValid() && Me->Village.IsValid() ? FString::Printf(TEXT("Networks run on the %s"), Me->Village->AreNetworksOnCard() ? TEXT("graphics card") : TEXT("processor")) : FString()); })]
						+ SHorizontalBox::Slot().AutoWidth()[Button(TEXT("Change"), [Me] { if (Me.IsValid() && Me->Village.IsValid()) Me->Village->SetNetworksOnCard(!Me->Village->AreNetworksOnCard()); })]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 16, 0, 6))[Line(FString::Printf(TEXT("W A S D walk, Space jumps, Shift runs, Ctrl crouches. Left click strikes, right click strikes hard. 1 hammer, 2 pickaxe, 3 axe, 4 hands. With the hands, left click picks things up and puts them down, opens doors and pulls %s out; right click pushes or throws. F takes what is loose into the bank, B opens it, and G tells the golems to come along or to stay."), Words.Loose), Faint)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).Padding(FMargin(0, 0, 8, 0))[Button(TEXT("Back (E)"), [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); })]
						+ SHorizontalBox::Slot().FillWidth(1.0f)[Button(TEXT("Quit"), [Me] { if (Me.IsValid()) UKismetSystemLibrary::QuitGame(Me.Get(), Me.Get(), EQuitPreference::Quit, false); })]
					]
				]
			]
		];
}

// ---- The loading screen ------------------------------------------------------------------------------------------------------

void AVillageController::TickLoading()
{
	UGameViewportClient* View = GetWorld()->GetGameViewport();
	if (!View) return;
	if (Village->IsLoading())
	{
		LoadedAt = 0.0;
		if (Loading.IsValid()) { Loading->SetRenderOpacity(1.0f); View->bDisableWorldRendering = true; return; }
		Loading = MakeLoading();
		View->AddViewportWidgetContent(Loading.ToSharedRef(), 10);
		View->bDisableWorldRendering = true;                       // nothing to see, and the processor has better things to do
		ApplyGraphics();
		return;
	}
	if (!Loading.IsValid()) return;
	const double Now = FPlatformTime::Seconds();
	if (LoadedAt <= 0.0)
	{
		LoadedAt = Now;
		FramesBehind = 0;
		View->bDisableWorldRendering = false;
	}
	// The first frames take long, and dust and crumbs are drawn once for the first time: all that behind the screen.
	else if (++FramesBehind <= 12) LoadedAt = Now;
	else if (const double Gone = (Now - LoadedAt) / 0.5; Gone < 1.0) Loading->SetRenderOpacity(1.0f - (float)Gone);
	else EndLoading();
}

void AVillageController::EndLoading()
{
	if (!Loading.IsValid()) return;
	if (UGameViewportClient* View = GetWorld() ? GetWorld()->GetGameViewport() : nullptr)
	{
		View->RemoveViewportWidgetContent(Loading.ToSharedRef());
		View->bDisableWorldRendering = false;
	}
	Loading.Reset();
	ArrivedAt = FPlatformTime::Seconds();                      // the name of the place and the keys show from now
	ApplyGraphics();
}

TSharedRef<SWidget> AVillageController::MakeLoading()
{
	const FSlateFontInfo Big = FCoreStyle::GetDefaultFontStyle("Bold", 34), Font = FCoreStyle::GetDefaultFontStyle("Regular", 13);
	const FLinearColor Ink(0.92f, 0.90f, 0.86f), Faint(0.62f, 0.60f, 0.56f);
	TWeakObjectPtr<AVillageController> Me(this);
	const auto Line = [&](TFunction<FString(const AVillageActor&)> Say, const FSlateFontInfo& F, const FLinearColor& Color)
	{
		return SNew(STextBlock).Font(F).ColorAndOpacity(Color).AutoWrapText(true)
			.Text_Lambda([Me, Say] { const AVillageActor* V = Me.IsValid() ? Me->GetVillage() : nullptr; return FText::FromString(V ? Say(*V) : FString()); });
	};
	const auto Done = [Me] { double Left; const AVillageActor* V = Me.IsValid() ? Me->GetVillage() : nullptr; return V ? (float)V->GetTextureProgress(Left) : 0.0f; };
	const auto State = [](const AVillageActor& V)
	{
		double Left = 0.0;
		const double Share = V.GetTextureProgress(Left);
		if (!V.IsReady()) return FString::Printf(TEXT("Building the %s"), VillageWords(V.PlaceKind).Houses);
		if (V.GetTexturesDone() >= V.GetTexturesDue()) return FString(TEXT("Ready"));
		FString Text = FString::Printf(TEXT("Making its textures: %.0f%%"), 100.0 * Share);
		if (const int32 S = 5 * FMath::CeilToInt32(Left / 5.0); Left > 0.0) Text += S < 60 ? FString::Printf(TEXT(", about %d seconds left"), S) : FString::Printf(TEXT(", about %d min %d s left"), S / 60, S % 60);
		return Text;
	};
	const FMargin Gap(0, 7);
	return SNew(SBorder).BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush")).BorderBackgroundColor(FLinearColor(0.012f, 0.011f, 0.010f, 1.0f)).HAlign(HAlign_Center).VAlign(VAlign_Center)
	[
		SNew(SBox).WidthOverride(560)
		[
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight()[Line([](const AVillageActor& V) { return V.IsReady() ? V.GetPlaceName() : FString(VillageWords(V.PlaceKind).Abandoned); }, Big, Ink)]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 0, 0, 22))[Line([](const AVillageActor& V) { return FString::Printf(TEXT("%s %lld"), VillageWords(V.PlaceKind).Called, V.Seed); }, Font, Faint)]
			+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
			[
				SNew(SBox).HeightOverride(8)[SNew(SShiningBar).Share(TAttribute<float>::CreateLambda(Done))]
			]
			+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Line(State, Font, Ink)]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 26, 0, 7))[Line([](const AVillageActor& V) { return FString::Printf(TEXT("The %s of a new seed are made here, on this computer. They are kept, so the same seed opens at once next time."), VillageWords(V.PlaceKind).Stuffs); }, Font, Faint)]
			+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Line([](const AVillageActor&) { return FString(TEXT("W A S D walk, Space jumps, left click strikes, right click strikes hard, 1 to 4 change tools, 5 builds, F salvages, B is the bank. E opens the menu, also from here.")); }, Font, Faint)]
		]
	];
}

// ---- On the screen -----------------------------------------------------------------------------------------------------------

void AVillageHUD::DrawHUD()
{
	Super::DrawHUD();
	const AVillageController* C = Cast<AVillageController>(GetOwningPlayerController());
	const AVillageActor* V = C ? C->GetVillage() : nullptr;
	if (!Canvas) return;
	const float W = Canvas->ClipX, H = Canvas->ClipY, S = FMath::Max(0.6f, H / 1080.0f);
	UFont *Font = GEngine->GetMediumFont(), *Large = GEngine->GetLargeFont();
	const auto Middle = [&](const FString& Text, float Y, float Scale, const FLinearColor& Color, UFont* F)
	{
		float Tw = 0.0f, Th = 0.0f;
		GetTextSize(Text, Tw, Th, F, Scale);
		DrawText(Text, FLinearColor(0, 0, 0, 0.6f * Color.A), 0.5f * (W - Tw) + 1.5f, Y + 1.5f, F, Scale);
		DrawText(Text, Color, 0.5f * (W - Tw), Y, F, Scale);
	};
	const FLinearColor Ink(0.95f, 0.93f, 0.88f);
	if (!V || !V->IsReady())
	{
		DrawRect(FLinearColor(0.012f, 0.011f, 0.010f, 1.0f), 0, 0, W, H);
		if (!V) Middle(TEXT("There is no village in this level"), 0.46f * H, 2.0f * S, Ink, Large);
		return;
	}
	if (C->IsLoadingShown()) return;
	// The name of the place, for a few seconds.
	const double Here = C->SinceArrival();
	if (Here < 6.0)
	{
		const float A = (float)FMath::Clamp(FMath::Min(Here / 0.8, (6.0 - Here) / 1.5), 0.0, 1.0);
		Middle(V->GetPlaceName(), 0.20f * H, 3.0f * S, FLinearColor(Ink.R, Ink.G, Ink.B, A), Large);
		Middle(FString::Printf(TEXT("%s %lld"), VillageWords(V->PlaceKind).Called, V->Seed), 0.20f * H + 62.0f * S, 1.4f * S, FLinearColor(Ink.R, Ink.G, Ink.B, 0.8f * A), Font);
	}
	if (C->IsMenuOpen()) return;
	// A star of light with four long points, and a soft round middle.
	const auto Star = [&](const AVillageController::FGlint& G, float Px, const FLinearColor& Color)
	{
		if (G.Bright <= 0.01f) return;
		const FVector P = Project(G.At);
		if (P.Z <= 0.0) return;
		const FVector2D Mid(P.X, P.Y);
		const float R = Px * S * G.Size * (0.45f + 0.55f * G.Bright);
		const FLinearColor In(Color.R, Color.G, Color.B, G.Bright), Off(Color.R, Color.G, Color.B, 0.0f);
		TArray<FCanvasUVTri> Tris;
		const auto Add = [&](const FVector2D& B, const FVector2D& D, const FLinearColor& Core)
		{
			FCanvasUVTri& Q = Tris.AddDefaulted_GetRef();
			Q.V0_Pos = Mid; Q.V1_Pos = B; Q.V2_Pos = D;
			Q.V0_Color = Core; Q.V1_Color = Off; Q.V2_Color = Off;
		};
		const auto At = [&](float Angle, float Far) { return Mid + FVector2D(FMath::Cos(Angle), FMath::Sin(Angle)) * Far; };
		for (int32 K = 0; K < 4; ++K)
		{
			const float A = G.Turn + K * UE_HALF_PI, Far = K % 2 ? 0.72f * R : R;
			Add(At(A, Far), At(A + 0.5f * UE_HALF_PI, 0.13f * R), In);
			Add(At(A, Far), At(A - 0.5f * UE_HALF_PI, 0.13f * R), In);
		}
		const FLinearColor Soft(In.R, In.G, In.B, 0.75f * In.A);
		for (int32 K = 0; K < 14; ++K) Add(At(K * UE_TWO_PI / 14, 0.30f * R), At((K + 1) * UE_TWO_PI / 14, 0.30f * R), Soft);
		FCanvasTriangleItem Item(Tris, GWhiteTexture);
		Item.BlendMode = SE_BLEND_Translucent;
		Canvas->DrawItem(Item);
	};
	Star(C->GetHeadGlint(), 78.0f, FLinearColor(1.0f, 0.97f, 0.90f));
	Star(C->GetBlowGlint(), 100.0f, FLinearColor(1.0f, 0.90f, 0.70f));
	// The edges of what would be built.
	FTransform BoxAt;
	FVector BoxSize;
	if (bool bFits = false; C->GetBuildBox(BoxAt, BoxSize, bFits))
	{
		const FLinearColor Edge = bFits ? FLinearColor(0.45f, 1.0f, 0.45f, 0.9f) : FLinearColor(1.0f, 0.35f, 0.25f, 0.9f);
		FVector P[8];
		for (int32 K = 0; K < 8; ++K) P[K] = Project(BoxAt.TransformPosition(FVector((K & 1 ? 0.5 : -0.5) * BoxSize.X, (K & 2 ? 0.5 : -0.5) * BoxSize.Y, K & 4 ? BoxSize.Z : 0.0)));
		for (int32 K = 0; K < 8; ++K) for (const int32 Bit : { 1, 2, 4 }) if (!(K & Bit) && P[K].Z > 0.0 && P[K | Bit].Z > 0.0) DrawLine(P[K].X, P[K].Y, P[K | Bit].X, P[K | Bit].Y, Edge, FMath::Max(1.5f, 2.5f * S));
	}
	if (const FVillageRush* R = C->GetRush())
	{
		for (const FVillageRush::FFlash& F : R->Flashes)
		{
			AVillageController::FGlint G;
			G.At = F.At; G.Bright = (float)FMath::Square(1.0 - F.Age / 0.35); G.Size = (float)(2.2 * F.Size * FMath::Clamp(900.0 / FMath::Max(200.0, FVector::Dist(F.At, C->PlayerCameraManager->GetCameraLocation())), 0.25, 3.0)); G.Turn = 0.4f;
			Star(G, 130.0f, FLinearColor(1.0f, 0.72f, 0.36f));
		}
		R->Draw(*this, W, H, S);
	}
	const float Cx = 0.5f * W, Cy = 0.5f * H, L = 9.0f * S, T = FMath::Max(1.0f, 2.0f * S);
	const FLinearColor Cross(1, 1, 1, 0.8f), Dark(0, 0, 0, 0.35f);
	DrawRect(Dark, Cx - L - 1, Cy - 0.5f * T - 1, 2 * L + 2, T + 2);
	DrawRect(Dark, Cx - 0.5f * T - 1, Cy - L - 1, T + 2, 2 * L + 2);
	DrawRect(Cross, Cx - L, Cy - 0.5f * T, 2 * L, T);
	DrawRect(Cross, Cx - 0.5f * T, Cy - L, T, 2 * L);
	if (!C->GetHint().IsEmpty())                                                   // what the hands would do
	{
		float Tw = 0.0f, Th = 0.0f;
		GetTextSize(C->GetHint(), Tw, Th, Font, 1.3f * S);
		DrawRect(FLinearColor(0.03f, 0.03f, 0.03f, 0.5f), Cx - 0.5f * Tw - 9.0f * S, Cy + 30.0f * S, Tw + 18.0f * S, Th + 8.0f * S);
		Middle(C->GetHint(), Cy + 34.0f * S, 1.3f * S, Ink, Font);
	}
	static const TCHAR* Names[] = { TEXT("Hammer"), TEXT("Pickaxe"), TEXT("Axe"), TEXT("Hands"), TEXT("Build") };
	const float Bw = 128.0f * S, Bh = 44.0f * S, Gap = 6.0f * S, X0 = 0.5f * (W - 5 * Bw - 4 * Gap), Y0 = H - Bh - 22.0f * S;
	for (int32 I = 0; I < 5; ++I)
	{
		const bool bOn = C->IsBuilding() ? I == 4 : (int32)C->GetTool() == I;
		const float X = X0 + I * (Bw + Gap);
		DrawRect(bOn ? FLinearColor(0.80f, 0.74f, 0.60f, 0.92f) : FLinearColor(0.03f, 0.03f, 0.03f, 0.55f), X, Y0, Bw, Bh);
		float Tw = 0.0f, Th = 0.0f;
		const FString Text = FString::Printf(TEXT("%d  %s"), I + 1, Names[I]);
		GetTextSize(Text, Tw, Th, Font, 1.25f * S);
		DrawText(Text, bOn ? FLinearColor(0.05f, 0.04f, 0.03f) : Ink, X + 0.5f * (Bw - Tw), Y0 + 0.5f * (Bh - Th), Font, 1.25f * S);
	}
	// The bank: how much there is, and after something has come in, of what.
	if (const AVillageGolemKeeper* K = C->GetKeeper(); K && (K->TotalKg() > 0.0 || K->NumGolems() > 0))
	{
		const float Fs = 1.2f * S, Line = 26.0f * S, Right = W - 24.0f * S;
		float Y = Y0 + 0.5f * Bh;
		const auto Row = [&](const FString& Text, const FLinearColor& Color, float A)
		{
			float Tw = 0.0f, Th = 0.0f;
			GetTextSize(Text, Tw, Th, Font, Fs);
			DrawRect(FLinearColor(0.03f, 0.03f, 0.03f, 0.5f * A), Right - Tw - 18.0f * S, Y - 0.5f * Line, Tw + 18.0f * S, Line);
			DrawText(Text, FLinearColor(Color.R, Color.G, Color.B, A), Right - Tw - 9.0f * S, Y - 0.5f * Th, Font, Fs);
			Y -= Line;
		};
		Row(K->NumGolems() ? FString::Printf(TEXT("Bank %.0f kg (B)     %d golem%s %s (G)"), K->TotalKg(), K->NumGolems(), K->NumGolems() > 1 ? TEXT("s") : TEXT(""), K->IsFollowing() ? TEXT("with you") : TEXT("staying")) : FString::Printf(TEXT("Bank %.0f kg (B)"), K->TotalKg()), Ink, 1.0f);
		if (const double Ago = C->SinceBanked(); Ago < 5.0)
			for (int32 I = village::NumStocks - 1; I >= 0; --I)
				if (const double Kg = K->Kg((village::Stock)I); Kg >= 0.05) Row(FString::Printf(TEXT("%s  %.1f kg"), *FString(village::nameOf((village::Stock)I)), Kg), Kg >= village::GolemKg ? FLinearColor(1.0f, 0.88f, 0.55f) : Ink, (float)FMath::Clamp(5.0 - Ago, 0.0, 1.0));
	}
	float Up = Cy - 60.0f * S;
	for (int32 I = C->GetNotes().Num() - 1; I >= 0; --I)
	{
		const AVillageController::FNote& N = C->GetNotes()[I];
		double Ago = GetWorld()->GetTimeSeconds() - N.At;
		if (Ago > 0.3) Ago = FMath::Max(0.3, Ago - N.Stays);
		if (Ago > 2.6) continue;
		Middle(N.Text, Up - (float)(22.0 * S * FMath::Min(1.0, Ago * 4.0)), 1.5f * S, FLinearColor(N.Color.R, N.Color.G, N.Color.B, (float)FMath::Clamp(FMath::Min(Ago / 0.1, (2.6 - Ago) / 0.6), 0.0, 1.0)), Font);
		Up -= 30.0f * S;
	}
	// The keys, until one has had time to read them.
	if (Here < 14.0)
	{
		const FString Keys = TEXT("W A S D walk     Space jump     Left click strike     Right click strike hard     1 to 4 or wheel: tools     5 build     F salvage     B bank     E menu");
		const float A = (float)FMath::Clamp(0.5 * (14.0 - Here), 0.0, 1.0);
		float Tw = 0.0f, Th = 0.0f;
		GetTextSize(Keys, Tw, Th, Font, 1.3f * S);
		DrawRect(FLinearColor(0.03f, 0.03f, 0.03f, 0.62f * A), 0.5f * (W - Tw) - 14.0f * S, Y0 - 46.0f * S, Tw + 28.0f * S, 36.0f * S);
		Middle(Keys, Y0 - 28.0f * S - 0.5f * Th, 1.3f * S, FLinearColor(Ink.R, Ink.G, Ink.B, A), Font);
	}
}

AVillageGameMode::AVillageGameMode()
{
	DefaultPawnClass = AVillageWalker::StaticClass();
	PlayerControllerClass = AVillageController::StaticClass();
	HUDClass = AVillageHUD::StaticClass();
}
