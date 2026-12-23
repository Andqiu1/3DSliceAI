#include "VillageGame.h"

#include "Camera/CameraComponent.h"
#include "Components/CapsuleComponent.h"
#include "CanvasItem.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "HAL/IConsoleManager.h"
#include "InputCoreTypes.h"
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
		// Distance fields: nothing in the village has one, yet the engine would keep its scene of them up to date every frame.
		{ TEXT("r.DistanceFieldAO"), TEXT("0") }, { TEXT("r.DistanceFieldShadowing"), TEXT("0") }, { TEXT("r.DynamicGlobalIlluminationMethod"), TEXT("0") }, { TEXT("r.ReflectionMethod"), TEXT("0") },
		{ TEXT("r.TemporalAA.Quality"), TEXT("0") }, { TEXT("r.TranslucencyLightingVolume"), TEXT("0") },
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

AVillageWalker::AVillageWalker()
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
	// A loose piece underfoot neither turns nor throws whoever stands on it, and is not set rocking by their weight.
	Move->StandingDownwardForceScale = 0.0f;
	Move->bIgnoreBaseRotation = true;
	Move->bImpartBaseVelocityX = Move->bImpartBaseVelocityY = Move->bImpartBaseVelocityZ = Move->bImpartBaseAngularVelocity = false;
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
	ApplyGraphics();
	if (Village.IsValid())
	{
		Village->OnBlow.AddUObject(this, &AVillageController::SoundOfBlow);
		Village->OnBlow.AddUObject(this, &AVillageController::OnStruck);
		Village->OnBumped.AddUObject(this, &AVillageController::OnBumped);
		Village->OnHinge.AddUObject(this, &AVillageController::OnHinge);
		Village->OnFell.AddUObject(this, &AVillageController::OnFell);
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
	if (New == Tool) return;
	if (Village.IsValid()) Village->LetGo(FVector::ZeroVector);
	Tool = New;
	if (Village.IsValid()) Village->DropAim();
	SwingAt = -1.0;
	bLanded = true;
}

bool AVillageController::Swing(bool bInHeavy)
{
	const double Now = GetWorld()->GetTimeSeconds();
	if (Tool == EVillageTool::Hands || !bArrived || (SwingAt >= 0.0 && Now < SwingAt + SwingTook)) return false;
	SwingAt = Now;
	bHeavy = bInHeavy;
	SwingTook = bHeavy ? 1.1 : 0.66;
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

void AVillageController::NewVillage(int64 Seed)
{
	if (!Village.IsValid()) return;
	bArrived = false;
	ArrivedAt = 0.0;
	Village->Build(Seed);
	SetMenuOpen(false);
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
	bArrived = true;
	Frees.Reset();
	StuckSince = PressedSince = 0.0;
	ArrivedAt = FPlatformTime::Seconds();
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
	const float Load = Village->IsCarrying() ? (float)FMath::Clamp(1.12 - Village->CarriedKg() / 220.0, 0.55, 1.0) : 1.0f;       // what is heavy slows down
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
	if (WasInputKeyJustPressed(EKeys::E) || WasInputKeyJustPressed(EKeys::Escape) || WasInputKeyJustPressed(EKeys::Tab)) SetMenuOpen(!IsMenuOpen());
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
	if (At.Z < Ground - 60.0)
	{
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
		const int32 Wheel = (WasInputKeyJustPressed(EKeys::MouseScrollDown) ? 1 : 0) - (WasInputKeyJustPressed(EKeys::MouseScrollUp) ? 1 : 0);
		if (Wheel) SetTool((EVillageTool)(((int32)Tool + Wheel + 4) % 4));
		if (Tool == EVillageTool::Hands)
		{
			const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
			if (WasInputKeyJustPressed(EKeys::LeftMouseButton)) UseHands(Eyes, Way);
			else if (WasInputKeyJustPressed(EKeys::RightMouseButton)) PushOrThrow(Eyes, Way);
		}
		else if (IsInputKeyDown(EKeys::LeftMouseButton)) Swing(false);
		else if (IsInputKeyDown(EKeys::RightMouseButton)) Swing(true);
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
	FeelAhead(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector());
	HoldTool(DeltaTime);
	HoldHands(DeltaTime);
}

// ---- The hands ------------------------------------------------------------------------------------------------------------

void AVillageController::UseHands(const FVector& Eyes, const FVector& Way)
{
	TookAt = GetWorld()->GetTimeSeconds();
	GripClock = 0.0;
	if (Village->IsCarrying()) { Village->LetGo(FVector::ZeroVector); return; }
	const FVillageGrip G = Village->Feel(Eyes, Way, Reach);
	const bool bDone = Village->Use(G, Way);
	if (bDone && G.What != EVillageGrip::Open && G.What != EVillageGrip::Shut) SoundOfBlow(G.At, village::Soil, -0.7);
}

void AVillageController::PushOrThrow(const FVector& Eyes, const FVector& Way)
{
	PushedAt = GetWorld()->GetTimeSeconds();
	GripClock = 0.0;
	if (Village->IsCarrying()) Village->LetGo((Way * 720.0 + FVector(0, 0, 90)) * FMath::Clamp(FMath::Sqrt(22.0 / FMath::Max(1.0, Village->CarriedKg())), 0.3, 1.0));
	else Village->Shove(Eyes, Way, Reach);
}

/** Ten times a second: what is in front of the hands, and what they would do with it. */
void AVillageController::FeelAhead(const FVector& Eyes, const FVector& Way)
{
	const double Now = GetWorld()->GetTimeSeconds();
	if (Tool != EVillageTool::Hands) { Hint.Reset(); bCanGrip = false; return; }
	if (Now < GripClock) return;
	GripClock = Now + 0.1;
	if (Village->IsCarrying())
	{
		Hint = FString::Printf(TEXT("%.0f kg     left click: put it down     right click: throw it"), Village->CarriedKg());
		bCanGrip = true;
		return;
	}
	const FVillageGrip G = Village->Feel(Eyes, Way, Reach);
	bCanGrip = G.What != EVillageGrip::Nothing && G.What != EVillageGrip::TooHeavy;
	switch (G.What)
	{
	case EVillageGrip::PickUp: Hint = FString::Printf(TEXT("Pick up (%.0f kg)"), FMath::Max(1.0, G.Kg)); break;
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
	const bool bCarries = Village->IsCarrying();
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
	const double Power = bHeavy ? 1.9 : 0.85;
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
		Village->Strike(Me->Eyes->GetComponentLocation(), GetControlRotation().Vector(), View.GetUnitAxis(EAxis::Z), Tool, Power, Reach);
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

// ---- The menu --------------------------------------------------------------------------------------------------------------

void AVillageController::SetMenuOpen(bool bOpen)
{
	UGameViewportClient* View = GetWorld() ? GetWorld()->GetGameViewport() : nullptr;
	if (bOpen == Menu.IsValid() || !View) return;
	if (bOpen)
	{
		Menu = MakeMenu();
		View->AddViewportWidgetContent(Menu.ToSharedRef(), 20);
	}
	else
	{
		View->RemoveViewportWidgetContent(Menu.ToSharedRef());
		Menu.Reset();
		KeepSettings();
	}
	TakeMouse(!bOpen);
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
		Me->NewVillage(Number);
	};
	const auto Random = [Me] { if (Me.IsValid()) Me->NewVillage((int64)(FMath::Rand32() % 1000000)); };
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
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[SNew(STextBlock).Text(FText::FromString(Village.IsValid() ? Village->GetPlaceName() : FString(TEXT("Village")))).Font(Big).ColorAndOpacity(Ink)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Line(TEXT("The seed makes everything: the land, the houses and their textures. The same seed gives the same village."), Faint)]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)[Seed]
						+ SHorizontalBox::Slot().AutoWidth().Padding(FMargin(8, 0, 0, 0))[Button(TEXT("Go to this village"), Go)]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Button(TEXT("Go to a random village"), Random)]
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
					+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 16, 0, 6))[Line(TEXT("W A S D walk, Space jumps, Shift runs, Ctrl crouches. Left click strikes, right click strikes hard. 1 hammer, 2 pickaxe, 3 axe, 4 hands. With the hands, left click picks things up and puts them down, opens doors and pulls loose bricks out; right click pushes or throws."), Faint)]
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
		if (!V.IsReady()) return FString(TEXT("Building the houses"));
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
			+ SVerticalBox::Slot().AutoHeight()[Line([](const AVillageActor& V) { return V.IsReady() ? V.GetPlaceName() : FString(TEXT("Abandoned village")); }, Big, Ink)]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 0, 0, 22))[Line([](const AVillageActor& V) { return FString::Printf(TEXT("Village %lld"), V.Seed); }, Font, Faint)]
			+ SVerticalBox::Slot().AutoHeight().Padding(Gap)
			[
				SNew(SBox).HeightOverride(8)[SNew(SShiningBar).Share(TAttribute<float>::CreateLambda(Done))]
			]
			+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Line(State, Font, Ink)]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 26, 0, 7))[Line([](const AVillageActor&) { return FString(TEXT("The stones, bricks and boards of a new seed are made here, on this computer. They are kept, so the same seed opens at once next time.")); }, Font, Faint)]
			+ SVerticalBox::Slot().AutoHeight().Padding(Gap)[Line([](const AVillageActor&) { return FString(TEXT("W A S D walk, Space jumps, left click strikes, right click strikes hard, 1 to 4 change tools. E opens the menu, also from here.")); }, Font, Faint)]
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
		Middle(FString::Printf(TEXT("Village %lld"), V->Seed), 0.20f * H + 62.0f * S, 1.4f * S, FLinearColor(Ink.R, Ink.G, Ink.B, 0.8f * A), Font);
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
	static const TCHAR* Names[] = { TEXT("Hammer"), TEXT("Pickaxe"), TEXT("Axe"), TEXT("Hands") };
	const float Bw = 128.0f * S, Bh = 44.0f * S, Gap = 6.0f * S, X0 = 0.5f * (W - 4 * Bw - 3 * Gap), Y0 = H - Bh - 22.0f * S;
	for (int32 I = 0; I < 4; ++I)
	{
		const bool bOn = (int32)C->GetTool() == I;
		const float X = X0 + I * (Bw + Gap);
		DrawRect(bOn ? FLinearColor(0.80f, 0.74f, 0.60f, 0.92f) : FLinearColor(0.03f, 0.03f, 0.03f, 0.55f), X, Y0, Bw, Bh);
		float Tw = 0.0f, Th = 0.0f;
		const FString Text = FString::Printf(TEXT("%d  %s"), I + 1, Names[I]);
		GetTextSize(Text, Tw, Th, Font, 1.25f * S);
		DrawText(Text, bOn ? FLinearColor(0.05f, 0.04f, 0.03f) : Ink, X + 0.5f * (Bw - Tw), Y0 + 0.5f * (Bh - Th), Font, 1.25f * S);
	}
	// The keys, until one has had time to read them.
	if (Here < 14.0)
	{
		const FString Keys = TEXT("W A S D walk     Space jump     Left click strike     Right click strike hard     1 to 4 or wheel: tools     E menu");
		const float A = (float)FMath::Clamp(0.5 * (14.0 - Here), 0.0, 1.0);
		float Tw = 0.0f, Th = 0.0f;
		GetTextSize(Keys, Tw, Th, Font, 1.3f * S);
		DrawRect(FLinearColor(0.03f, 0.03f, 0.03f, 0.62f * A), 0.5f * (W - Tw) - 14.0f * S, Y0 - 46.0f * S, Tw + 28.0f * S, 36.0f * S);
		Middle(Keys, Y0 - 28.0f * S - 0.5f * Th, 1.3f * S, FLinearColor(Ink.R, Ink.G, Ink.B, A), Font);
	}
}

// ---- A tour that plays itself --------------------------------------------------------------------------------------------------

void AVillageController::Shot(const FString& Name)
{
	static const bool bNone = FParse::Param(FCommandLine::Get(), TEXT("VillageNoPictures"));
	if (bNone) return;
	Tour.ShotAt = GetWorld()->GetTimeSeconds();
	static const bool bPlain = FParse::Param(FCommandLine::Get(), TEXT("VillagePlain"));       // without the tool and the lines of text
	if (bPlain)
	{
		if (AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter())) { Me->InHand->SetVisibility(false, true); Me->OffHand->SetVisibility(false, true); }
		if (MyHUD) MyHUD->bShowHUD = false;
	}
	FScreenshotRequest::RequestScreenshot(Tour.Folder / FString::Printf(TEXT("%02d_%s.png"), Tour.Shots++, *Name), false, false);
}

// -VillageFeet: the player's own body goes in at every door, up every stair and along every lane, and says where it is stopped.
void AVillageController::FeetTick(double Now)
{
	static TArray<AVillageActor::FWay> Ways;
	static int32 Way = -1, At = 0, Tries = 0, Blows = 0, Stopped = 0, Helped = 0, Broken = 0;
	static double Best = 0.0, Since = 0.0, Aside = 0.0;
	static bool bLeave = false;
	ACharacter* Me = GetCharacter();
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const double Half = Me->GetCapsuleComponent()->GetScaledCapsuleHalfHeight();
	const auto Next = [&]
	{
		if (++Way >= Ways.Num())
		{
			UE_LOG(LogVillage, Log, TEXT("[Feet] %d ways in village %lld: %d stopped, %d by stepping aside, %d by breaking a shut door."), Ways.Num(), Village->Seed, Stopped, Helped, Broken);
			Way = -1; Stopped = Helped = Broken = 0;
			Ways.Reset();
			Tour.Step = 6;
			Tour.Next = Now;
			return;
		}
		if (Ways[Way].Points.Num() < 2) return;
		const FVector A = Ways[Way].Points[0], To = Ways[Way].Points[1] - A;
		Move->StopMovementImmediately();
		Move->SetMovementMode(MOVE_Walking);
		Move->MaxWalkSpeed = Ways[Way].Name.StartsWith(TEXT("lane")) ? 520.0f : 300.0f;
		const FRotator Look(0.0, To.Rotation().Yaw, 0.0);
		Me->TeleportTo(A + FVector(0, 0, Half + 12.0), Look, false, true);
		SetControlRotation(Look);
		At = 1; Tries = Blows = 0; Best = 1e9; Since = Now; Aside = 0.0;
	};
	const auto Picture = [&] { Shot(TEXT("feet_") + Ways[Way].Name.Replace(TEXT(" "), TEXT("_"))); Tour.Next = Now + 0.4; bLeave = true; };
	if (Way < 0)
	{
		Ways = Village->GetWays();
		if (FString Only; FParse::Value(FCommandLine::Get(), TEXT("VillageFeetOnly="), Only)) Ways.RemoveAll([&](const AVillageActor::FWay& W) { return !Only.Contains(W.Name.Left(4)); });      // "door+stai"
		Next();
		return;
	}
	if (bLeave) { bLeave = false; Next(); return; }
	const TArray<FVector>& Points = Ways[Way].Points;
	if (At >= Points.Num()) { Next(); return; }
	const FVector Feet = Me->GetActorLocation() - FVector(0, 0, Half), To = Points[At] - Feet;
	const double Left = To.Size2D();
	if (Left < 28.0)
	{
		if (++At < Points.Num()) { Best = 1e9; Since = Now; return; }
		if (FMath::Abs(To.Z) > 45.0) { ++Stopped; UE_LOG(LogVillage, Warning, TEXT("[Feet] %s: came out %.0f cm off in height."), *Ways[Way].Name, -To.Z); Picture(); return; }
		if (Blows) { ++Broken; UE_LOG(LogVillage, Log, TEXT("[Feet] %s: was shut, open after %d blows with the axe."), *Ways[Way].Name, Blows); }
		else if (Tries) { ++Helped; UE_LOG(LogVillage, Log, TEXT("[Feet] %s: got through by stepping aside %d times."), *Ways[Way].Name, Tries); }
		Next();
		return;
	}
	if (Left < Best - 8.0) { Best = Left; Since = Now; }
	const FVector Ahead = To.GetSafeNormal2D();
	const auto InTheWay = [&]
	{
		FCollisionQueryParams Q;
		Q.AddIgnoredActor(Me);
		FString Out;
		for (const double Up : { 6.0, 45.0, 90.0, 150.0 })
		{
			FHitResult Hit;
			const FVector A = Feet + FVector(0, 0, Up);
			if (GetWorld()->SweepSingleByChannel(Hit, A, A + Ahead * 70.0, FQuat::Identity, ECC_Pawn, FCollisionShape::MakeSphere(5.0), Q)) Out += FString::Printf(TEXT("[%.0f cm up, %.0f cm away: %s] "), Up, Hit.Distance, *Village->Describe(Hit.GetComponent()));
		}
		return Out.IsEmpty() ? FString(TEXT("nothing straight ahead")) : Out;
	};
	if (Now - Since > 1.2 && Blows < 24 && Ways[Way].Name.StartsWith(TEXT("door")))
	{
		FVector Eyes;
		FRotator Look;
		GetPlayerViewPoint(Eyes, Look);
		Look = FRotator(-6.0 - 17.0 * (Blows % 4), Ahead.Rotation().Yaw + 9.0 * ((Blows / 4) % 3 - 1), 0.0);
		FCollisionQueryParams Q;                             // at the wood, not through the hole that is already there
		Q.AddIgnoredActor(Me);
		for (int32 K = 0; K < 15; ++K)
		{
			const int32 Turn = K + 4 * Blows;
			const FVector A = Feet + FVector(0, 0, 50.0 + 45.0 * (Turn % 3)) + FVector(-Ahead.Y, Ahead.X, 0.0) * (13.0 * ((Turn / 3) % 5 - 2));
			if (FHitResult Hit; GetWorld()->LineTraceSingleByChannel(Hit, A, A + Ahead * 90.0, ECC_Pawn, Q)) { Look = (Hit.ImpactPoint - Eyes).Rotation(); break; }
		}
		Village->Strike(Eyes, Look.Vector(), FRotationMatrix(Look).GetUnitAxis(EAxis::Z), EVillageTool::Axe, 1.9, 260.0);
		++Blows;
		if (Blows == 12) UE_LOG(LogVillage, Log, TEXT("[Feet] %s: still shut after 12 blows, feet at %s, %.0f cm to go, %.0f in height; in the way: %s"), *Ways[Way].Name, *Feet.ToCompactString(), Left, To.Z, *InTheWay());
		if (Blows == 12) Shot(TEXT("feet_hard_") + Ways[Way].Name.Replace(TEXT(" "), TEXT("_")));
		Since = Now - 0.5; Best = Left;
		return;
	}
	if (Now - Since > 1.2)
	{
		if (++Tries > 6)
		{
			++Stopped;
			UE_LOG(LogVillage, Warning, TEXT("[Feet] %s: stopped before point %d of %d at %s, %.0f cm to go, %.0f in height; in the way: %s."), *Ways[Way].Name, At, Points.Num(), *Feet.ToCompactString(), Left, To.Z, *InTheWay());
			Picture();
			return;
		}
		Aside = Tries % 2 ? 1.0 : -1.0;
		Since = Now; Best = 1e9;
		if (Tries > 2) Me->Jump();
	}
	if (Aside != 0.0 && Now - Since > 0.55) Aside = 0.0;
	SetControlRotation(FMath::RInterpTo(GetControlRotation(), FRotator(-6.0, Ahead.Rotation().Yaw, 0.0), GetWorld()->GetDeltaSeconds(), 9.0f));
	Me->AddMovementInput((Ahead * (Aside == 0.0 ? 1.0 : 0.25) + FVector(-Ahead.Y, Ahead.X, 0.0) * Aside).GetSafeNormal(), 1.0f);
}

// -VillageDeeds: trees, bushes, fences and floors are struck, the hands are used, and the person is put into walls and under what falls.
void AVillageController::DeedsTick(double Now)
{
	using namespace village;
	enum EDeed { Tree, Bush, Fence, GroundFloor, Fallen, Door, Pull, Push, Walls, Falling, Clip, Footing, Shutter, End };
	static const TCHAR* Names[] = { TEXT("tree"), TEXT("bush"), TEXT("fence"), TEXT("ground_floor"), TEXT("fallen"), TEXT("door"), TEXT("pull"), TEXT("push"), TEXT("walls"), TEXT("falling"), TEXT("clip"), TEXT("footing"), TEXT("shutter") };
	static const int32 Rounds[] = { 3, 2, 2, 3, 6, 2, 3, 2, 12, 4, 5, 4, 6 };
	static int32 Deed = 0, Round = 0, Phase = 0, Was = 0, Bad = 0;
	static FRotator Look;
	AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter());
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
	const FString Name = Deed < End ? FString::Printf(TEXT("deed_%s_%d"), Names[Deed], Round) : FString();
	const auto Next = [&] { Phase = 0; Tour.Next = Now + 0.4; if (Village->IsCarrying()) Village->LetGo(FVector::ZeroVector); if (++Round >= Rounds[Deed]) { Round = 0; ++Deed; } };
	const auto Say = [&](const FString& Text) { UE_LOG(LogVillage, Log, TEXT("[Deeds] %s %d: %s"), Names[Deed], Round, *Text); };
	const auto Stand = [&](FTransform At, bool bFly)
	{
		Move->StopMovementImmediately();
		Move->SetMovementMode(bFly ? MOVE_Flying : MOVE_Walking);
		At.AddToTranslation(FVector(0, 0, -Me->Eyes->GetRelativeLocation().Z));
		Me->TeleportTo(At.GetLocation(), FRotator(0.0, At.Rotator().Yaw, 0.0), false, true);
		SetControlRotation(At.Rotator());
		Look = At.Rotator();
	};
	const auto Pieces = [&] { return FString::Printf(TEXT("%d pieces, %d of them moving"), Village->NumPieces(), Village->NumMoving()); };
	if (SwingAt >= 0.0 && Now < SwingAt + SwingTook) return;
	// -VillageDeed=tree+fence: only these.
	static const FString Only = [] { FString S; FParse::Value(FCommandLine::Get(), TEXT("VillageDeed="), S); return S; }();
	while (Deed < End && Only.Len() && !Only.Contains(Names[Deed])) { ++Deed; Round = Phase = 0; }
	FTransform At;
	switch (Deed)
	{
	case Tree:
	case Bush:
		if (Phase == 0)
		{
			if (!Village->FindPlant(Deed == Bush, Round * 7, Village->GetStart().GetLocation(), At)) { Say(TEXT("none found")); Next(); return; }
			SetTool(EVillageTool::Axe);
			Stand(At, true);
			Was = Village->NumPieces();
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 9 && Village->NumPieces() == Was)
		{
			if (Phase == 3) Shot(Name + TEXT("_notch"));
			SetControlRotation(Look + FRotator(FMath::FRandRange(-1.0f, 1.0f), FMath::FRandRange(-1.0f, 1.0f), 0.0f));
			Swing(true);
			Tour.Next = Now + 1.25;
		}
		else if (Phase < 100)
		{
			Say(FString::Printf(TEXT("%s after %d blows; %s"), Village->NumPieces() > Was ? TEXT("cut") : TEXT("NOT cut"), Phase - 1, *Pieces()));
			Bad += Village->NumPieces() == Was;
			// A step back, to see it fall.
			Stand(FTransform(Look + FRotator(9.0, 0.0, 0.0), Eyes - Look.Vector().GetSafeNormal2D() * (Deed == Tree ? 420.0 : 100.0) + FVector(0, 0, 40)), true);
			Phase = 100;
			Tour.Next = Now + 0.25;
			return;
		}
		else if (Phase == 101) { Shot(Name + TEXT("_falls")); Tour.Next = Now + 1.1; }
		else if (Phase == 102) { Shot(Name + TEXT("_falls_on")); Tour.Next = Now + 3.4; }
		else if (Phase == 103) { Shot(Name + TEXT("_lies")); Say(Pieces()); Tour.Next = Now + 0.4; }
		else if (Phase == 104 && Deed == Tree)                               // the trunk on the ground, cut again
		{
			Was = Village->NumPieces();
			FHitResult Hit;
			FCollisionQueryParams Q;
			Q.AddIgnoredActor(Me);
			for (int32 K = 0; K < 60; ++K)
			{
				const FRotator Try = Look + FRotator(-10.0 - 0.7 * K, 9.0 * FMath::Sin(1.7 * K), 0.0);
				if (GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + Try.Vector() * 1500.0, ECC_Visibility, Q) && Village->Describe(Hit.GetComponent()).Contains(TEXT("piece")))
				{
					Stand(FTransform(FRotator(-55.0, Try.Yaw, 0.0), Hit.ImpactPoint - FRotator(-55.0, Try.Yaw, 0.0).Vector() * 170.0), true);
					break;
				}
			}
			Tour.Next = Now + 0.5;
		}
		else if (Phase <= 109 && Deed == Tree) { Swing(true); Tour.Next = Now + 1.2; }
		else { Shot(Name + TEXT("_cut_up")); Say(FString::Printf(TEXT("the log in %d more pieces; %s"), Village->NumPieces() - Was, *Pieces())); Next(); return; }
		++Phase;
		return;
	case Fence:
	case GroundFloor:
		if (Phase == 0)
		{
			static const int32 Fronts[] = { Cobble, Ashlar, FloorPlanks };
			const bool bFound = Deed == Fence ? Village->FindPart((int32)Kind::Fence, -1, Round ? 230.0 : 190.0, At) : Village->FindPart((int32)Kind::Floor, Fronts[Round], 165.0, At);
			if (!bFound) { Say(TEXT("none found")); ++Bad; Next(); return; }
			SetTool(Deed == Fence ? EVillageTool::Axe : EVillageTool::Pickaxe);
			Stand(At, true);
			Was = Village->NumPieces();
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 8) { SetControlRotation(Look + FRotator(Deed == Fence ? -4.0 * (Phase % 5) : 0.0, 9.0 * (Phase % 3 - 1), 0.0)); Reach = 300.0; Swing(true); Tour.Next = Now + 1.2; }
		else if (Phase == 9) { SetControlRotation(Look); Tour.Next = Now + 1.5; }
		else { Shot(Name); Say(Pieces()); Bad += Village->NumPieces() <= Was; Next(); return; }
		++Phase;
		return;
	case Door:
	case Pull:
		SetTool(EVillageTool::Hands);
		Reach = 240.0;
		if (Phase == 0)
		{
			if (!Village->FindGrip(Deed == Door ? EVillageGrip::Open : EVillageGrip::PullOut, Round * 2, At)) { Say(TEXT("none found")); Next(); return; }
			Stand(At, true);
			Tour.Next = Now + 1.0;
		}
		else if (Phase == 1) { Shot(Name + TEXT("_before")); Say(TEXT("the hint says: ") + Hint); Tour.Next = Now + 0.3; }
		else if (Phase == 2) { Was = Village->NumPieces(); UseHands(Eyes, Way); Tour.Next = Now + 0.55; }
		else if (Phase == 3) { Shot(Name + TEXT("_during")); Tour.Next = Now + 1.4; }
		else if (Phase == 4)
		{
			Shot(Name + TEXT("_after"));
			const bool bHeld = Village->IsCarrying();
			Say(Deed == Door ? TEXT("the hint says: ") + Hint : bHeld ? FString::Printf(TEXT("holds %.1f kg"), Village->CarriedKg()) : FString(TEXT("holds NOTHING")));
			Bad += Deed == Pull && !bHeld;
			if (Deed == Door) UseHands(Eyes, Way); else PushOrThrow(Eyes, FRotator(12.0, Look.Yaw + 180.0, 0.0).Vector());
			if (Deed == Pull) SetControlRotation(FRotator(-8.0, Look.Yaw + 180.0, 0.0));
			Tour.Next = Now + 0.3;
		}
		else if (Phase == 5) { Shot(Name + TEXT("_last")); Tour.Next = Now + 1.4; }
		else { Say(TEXT("in the end the hint says: ") + Hint); Next(); return; }
		++Phase;
		return;
	case Fallen:                                                         // taken up: what fell before the player came, and what fell by itself since
		SetTool(EVillageTool::Hands);
		Reach = 240.0;
		if (Phase == 0)
		{
			if (!Village->FindFallen(Round % 2 == 0, Round * 3, At)) { Say(TEXT("none found")); Bad += Round % 2 == 0; Next(); return; }
			Stand(At, true);
			Was = Village->NumRests();
			Tour.Next = Now + 0.8;
		}
		else if (Phase == 1) { Say(TEXT("the hint says: ") + Hint); UseHands(Eyes, Way); Tour.Next = Now + 0.7; }
		else if (Phase == 2)
		{
			SetControlRotation(FRotator(-8.0, Look.Yaw, 0.0));
			Tour.Next = Now + 0.8;
		}
		else if (Phase == 3)
		{
			Shot(Name + TEXT("_held"));
			Say(FString::Printf(TEXT("%s, %s; %d of %d old ones left"), Round % 2 ? TEXT("fell since") : TEXT("fell long ago"), Village->IsCarrying() ? *FString::Printf(TEXT("holds %.1f kg"), Village->CarriedKg()) : TEXT("holds NOTHING"), Village->NumRests(), Was));
			Bad += !Village->IsCarrying();
			PushOrThrow(Eyes, Way);
			Tour.Next = Now + 0.8;
		}
		else { Next(); return; }
		++Phase;
		return;
	case Push:
		SetTool(EVillageTool::Hands);
		if (Phase == 0) { if (!Village->FindGrip(EVillageGrip::Open, 5 + Round, At)) { Next(); return; } Stand(At, true); Tour.Next = Now + 0.8; }
		else if (Phase == 1) { PushOrThrow(Eyes, Way); Tour.Next = Now + 0.2; }
		else if (Phase == 2) { Shot(Name); Tour.Next = Now + 1.0; }
		else { Shot(Name + TEXT("_after")); Next(); return; }
		++Phase;
		return;
	case Walls:
	{
		float Radius, Half;
		Me->GetCapsuleComponent()->GetScaledCapsuleSize(Radius, Half);
		if (Phase == 0)
		{
			At = Village->GetViewOf(Round, Round % 4, Round % 3 * 9.0 - 9.0);
			Was = TimesStuck;
			Stand(At, false);
			Tour.Next = Now + 1.6;
			++Phase;
			return;
		}
		FString What;
		const bool bFree = Village->MakeRoom(Me->GetActorLocation(), Radius - 3.0f, Half - 3.0f, nullptr, &What);
		Bad += !bFree;
		Say(FString::Printf(TEXT("%s, noticed %d times, now %.0f cm away from where it was put"), bFree ? TEXT("free") : *(TEXT("STILL INSIDE ") + What), TimesStuck - Was, FVector::Dist2D(Me->GetActorLocation(), Village->GetViewOf(Round, Round % 4, Round % 3 * 9.0 - 9.0).GetLocation())));
		Next();
		return;
	}
	case Falling:
		if (Phase == 0)
		{
			At = Village->GetStart();
			At.AddToTranslation(FVector(0.0, 0.0, Me->Eyes->GetRelativeLocation().Z) + At.GetRotation().GetRightVector() * (130.0 * Round - 200.0));
			Stand(At, false);
			Was = TimesBumped;
			Tour.Next = Now + 0.8;
		}
		else if (Phase == 1)
		{
			static const double Sides[] = { 16.0, 26.0, 44.0, 70.0 };
			if (!Village->DropOn(Eyes + FVector(Round % 2 ? 9.0 : -7.0, 4.0, 260.0), Sides[Round])) { if (Tour.Blow++ < 40) return; Say(TEXT("nothing to drop")); Next(); return; }
			Tour.Blow = 0;
			Tour.Next = Now + 0.62;
		}
		else if (Phase == 2) { Shot(Name); Tour.Next = Now + 1.8; }
		else
		{
			Say(FString::Printf(TEXT("felt %d times; %s"), TimesBumped - Was, *Pieces()));
			Bad += TimesBumped == Was;
			Next();
			return;
		}
		++Phase;
		return;
	case Clip:                                                           // walls are broken: does what comes off end up inside other things?
		if (Phase == 0)
		{
			static const int32 What[] = { (int32)Kind::Wall, (int32)Kind::Wall, (int32)Kind::Garden, (int32)Kind::Roof, (int32)Kind::Wall };
			static const int32 Fronts[] = { -1, PaintedPlanks, -1, -1, GreyPlaster };
			if (!Village->FindPart(What[Round], Fronts[Round], 150.0, At) && !Village->FindPart((int32)Kind::Wall, -1, 150.0, At)) { Say(TEXT("none found")); Next(); return; }
			SetTool(Round == 1 ? EVillageTool::Axe : EVillageTool::Pickaxe);
			Stand(At, true);
			Was = Village->NumPieces();
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 12) { SetControlRotation(Look + FRotator(7.0 * (Phase % 3 - 1), 8.0 * (Phase % 4 - 1.5), 0.0)); Reach = 300.0; Swing(true); Tour.Next = Now + 1.2; }
		else if (Phase == 13) { SetControlRotation(Look); Tour.Next = Now + 2.5; }
		else
		{
			int32 Each, Built;
			Village->CountClipping(Each, Built);
			if (Each < 0) return;                                        // still at work
			Shot(Name);
			Say(FString::Printf(TEXT("%s; %d reach into each other, %d into the village"), *Pieces(), Each, Built));
			Next();
			return;
		}
		++Phase;
		return;
	case Footing:                                                        // on a piece that lies about, and another falls beside it: it should be like standing on a stone
	{
		static FVector Began, Most;
		static double Yaw, Turned, Until;
		const FVector Spot = Village->GetStart().GetLocation() + FVector(260.0, 260.0 * Round - 390.0, 0.0);
		const double Ground = Village->GroundAt(Spot);
		if (Phase == 0)
		{
			static const double Sides[] = { 40.0, 56.0, 70.0, 90.0 };
			if (!Village->DropOn(FVector(Spot.X, Spot.Y, Ground + 0.6 * Sides[Round]), Sides[Round])) { if (Tour.Blow++ < 60) return; Tour.Blow = 0; Say(TEXT("nothing to drop")); Next(); return; }
			Tour.Blow = 0;
			SetTool(EVillageTool::Hands);
			Stand(FTransform(FRotator::ZeroRotator, FVector(Spot.X, Spot.Y, Ground + 0.8 * Sides[Round] + 190.0)), false);
			Tour.Next = Now + 1.3;
			++Phase;
			return;
		}
		const FVector Here = Me->GetActorLocation();
		if (Phase == 1) { Began = Here; Most = FVector::ZeroVector; Turned = 0.0; Yaw = GetControlRotation().Yaw; Until = Now + 4.0; ++Phase; Village->DropOn(Here + FVector(75.0, 20.0, 60.0), 44.0); return; }
		Most.X = FMath::Max(Most.X, FVector::Dist2D(Here, Began));
		Most.Y = FMath::Max(Most.Y, Here.Z - Began.Z);
		Most.Z = FMath::Max(Most.Z, Me->GetVelocity().Size());
		Turned = FMath::Max(Turned, FMath::Abs(FRotator::NormalizeAxis(GetControlRotation().Yaw - Yaw)));
		if (Now < Until) return;
		Shot(Name);
		const UPrimitiveComponent* On = Cast<UPrimitiveComponent>(Me->GetMovementBaseObject());
		Say(FString::Printf(TEXT("moved %.0f cm, lifted %.0f cm, at most %.0f cm/s, turned %.1f degrees; stands on %s"), Most.X, Most.Y, Most.Z, Turned, On ? *Village->Describe(On) : TEXT("nothing")));
		Next();
		return;
	}
	case Shutter:                                                        // open shutters from near and from across the lane: do they flicker?
		if (Phase == 0)
		{
			if (!Village->FindShutter(9, Round / 2, Round % 2 ? 1100.0 : 190.0, At)) { Say(TEXT("none found")); Next(); return; }
			Stand(At, true);
			Tour.Next = Now + 1.5;
			++Phase;
			return;
		}
		Shot(Name);
		Next();
		return;
	default:
		UE_LOG(LogVillage, Log, TEXT("[Deeds] all done, %d of them badly."), Bad);
		Deed = Bad = 0;
		Reach = 240.0;
		SetTool(EVillageTool::Hammer);
		static const bool bOnly = FParse::Param(FCommandLine::Get(), TEXT("VillageOnlyDeeds"));
		Tour.Step = bOnly ? 5 : 2;
		Tour.Blow = 0;
		Tour.Next = Now + 0.6;
	}
}

void AVillageController::TourLoading()
{
	const double Now = GetWorld()->GetTimeSeconds();
	static FString Next;
	// The menu, as E would open it.  After the picture: with a menu over this screen, taking one never comes back.
	if (static bool bMenu = false; !bMenu && Now > 6.0)
	{
		bMenu = true;
		if (FParse::Value(FCommandLine::Get(), TEXT("VillageNext="), Next)) { UE_LOG(LogVillage, Log, TEXT("[Tour] opens the menu while loading.")); SetMenuOpen(true); }
	}
	if (static bool bAsked = false; !bAsked && Now > 8.0)                      // another village while this one's textures are being made
	{
		bAsked = true;
		if (FParse::Value(FCommandLine::Get(), TEXT("VillageNext="), Next)) { UE_LOG(LogVillage, Log, TEXT("[Tour] asks for village %s."), *Next); NewVillage(FCString::Atoi64(*Next)); return; }
	}
	if (static bool bShown = FParse::Param(FCommandLine::Get(), TEXT("VillageNoPictures")); !bShown && Now > 5.0)
	{
		bShown = true;
		Tour.Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("VillageTour"));
		FScreenshotRequest::RequestScreenshot(Tour.Folder / TEXT("loading.png"), true, false);
	}
}

void AVillageController::TourTick(float DeltaTime)
{
	const double Now = GetWorld()->GetTimeSeconds();
	ACharacter* Me = GetCharacter();
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const auto Report = [](const TCHAR* What, TArray<float> F)
	{
		if (F.Num() < 3) return;
		F.Sort();
		double Sum = 0.0;
		int32 Slow = 0;
		for (const float X : F) { Sum += X; Slow += X > 50.0f; }
		UE_LOG(LogVillage, Log, TEXT("[Tour] %s: %d frames, mean %.1f ms (%.0f a second), middle %.1f, slowest hundredth %.1f, longest %.1f, over 50 ms: %d."),
			What, F.Num(), Sum / F.Num(), 1000.0 * F.Num() / Sum, F[F.Num() / 2], F[FMath::Min(F.Num() - 1, F.Num() * 99 / 100)], F.Last(), Slow);
	};
	const auto Stand = [&](const FTransform& At)
	{
		Me->TeleportTo(At.GetLocation(), At.Rotator(), false, true);
		SetControlRotation(At.Rotator());
	};
	if (Tour.Step == 0)
	{
		if (Loading.IsValid()) return;
		Tour.Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("VillageTour"));
		Tour.Step = 1;
		Tour.Began = Now;
		Tour.Next = Now + 6.0;
		UE_LOG(LogVillage, Log, TEXT("[Tour] begins in %s, graphics %s."), *Village->GetPlaceName(), bFastGraphics ? TEXT("fast") : TEXT("full"));
	}
	// Taking a picture stops the game for a moment, which is not the game's doing.
	if (Now - Tour.Began > 3.0 && Now - Tour.ShotAt > 0.8)
	{
		(Village->IsBusy() || Village->NumMoving() > 0 ? Tour.Busy : Tour.Frames).Add(1000.0f * DeltaTime);
		Tour.Parts += FVector4(FPlatformTime::ToMilliseconds(GGameThreadTime), FPlatformTime::ToMilliseconds(GRenderThreadTime), FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()), 1.0);
		if (DeltaTime > 0.06f) UE_LOG(LogVillage, Log, TEXT("[Tour] a slow frame of %.0f ms at step %d, house %d, blow %d; the game %.1f, drawing %.1f, the graphics card %.1f; %.1f s after the last picture."), 1000.0f * DeltaTime, Tour.Step, Tour.House, Tour.Blow, FPlatformTime::ToMilliseconds(GGameThreadTime), FPlatformTime::ToMilliseconds(GRenderThreadTime), FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()), Now - Tour.ShotAt);
	}
	if (Tour.Step == 1)                                  // a look around from where one starts
	{
		static const bool bStill = FParse::Param(FCommandLine::Get(), TEXT("VillageStill")), bProfile = FParse::Param(FCommandLine::Get(), TEXT("VillageProfile"));
		if (bProfile && Tour.Blow < 1 && Now > Tour.Began + 4.0) { ++Tour.Blow; ConsoleCommand(TEXT("r.ProfileGPU.ShowUI 0")); ConsoleCommand(TEXT("ProfileGPU")); }
		static const TArray<FString> Tries = []
		{
			FString Text;
			TArray<FString> Out;
			if (FParse::Value(FCommandLine::Get(), TEXT("VillageTry="), Text, false)) Text.ParseIntoArray(Out, TEXT("|"));
			return Out;
		}();
		if (Tries.Num())                                  // what each setting costs: with it and without it by turns, in one run
		{
			constexpr double Each = 1.6, Settle = 0.45;
			constexpr int32 Turns = 6;
			static double Sums[2][4] = {};
			static int32 At = -1;
			static FString Was, Became;
			const double T = Now - Tour.Began - 3.0;
			if (T < 0.0) return;
			const int32 Turn = (int32)(T / Each), Which = Turn / Turns;
			FString Name, Value;
			if (Turn != At)
			{
				if (At >= 0 && Turn / Turns != At / Turns)
				{
					if (Tries[At / Turns].Split(TEXT(" "), &Name, &Value))
						if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(*Name)) V->Set(*Was, ECVF_SetByConsole);
					const auto Mean = [](int32 S, int32 K) { return Sums[S][K] / FMath::Max(1.0, Sums[S][3]); };
					UE_LOG(LogVillage, Log, TEXT("[Try] %-42s (%s to %s) frame %.2f to %.2f ms, drawing %.2f to %.2f, the graphics card %.2f to %.2f"), *Tries[At / Turns], *Was, *Became, Mean(0, 0), Mean(1, 0), Mean(0, 1), Mean(1, 1), Mean(0, 2), Mean(1, 2));
					FMemory::Memzero(Sums);
				}
				At = Turn;
				if (Turn % Turns == 0) Was = Became = TEXT("not found");
				if (Which >= Tries.Num()) { Tour.Step = 5; Tour.Next = Now; return; }
				if (Tries[Which].Split(TEXT(" "), &Name, &Value))
					if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(*Name))
					{
						if (Turn % Turns == 0) Was = V->GetString();
						V->Set(Turn % 2 ? *Value : *Was, ECVF_SetByConsole);
						if (Turn % 2) Became = V->GetString();
					}
			}
			if (T - Turn * Each > Settle)
			{
				double* S = Sums[Turn % 2];
				S[0] += 1000.0 * DeltaTime; S[1] += FPlatformTime::ToMilliseconds(GRenderThreadTime); S[2] += FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()); S[3] += 1.0;
			}
			return;
		}
		if (bStill)                                       // stands still, to tell the engine's own pauses from the game's
		{
			if (Now > Tour.Began + 82.0) { Tour.Step = 5; Tour.Next = Now; }
			return;
		}
		static const bool bFeet = FParse::Param(FCommandLine::Get(), TEXT("VillageFeet")), bFaces = FParse::Param(FCommandLine::Get(), TEXT("VillageFaces"));
		static const bool bDeeds = FParse::Param(FCommandLine::Get(), TEXT("VillageDeeds"));
		if (Now > Tour.Next) { Tour.Blow = 0; Shot(TEXT("start")); Tour.Step = bDeeds ? 9 : bFeet ? 8 : bFaces ? 3 : 2; Tour.Next = Now + 0.6; }
		return;
	}
	if (Tour.Step == 8) { if (Now > Tour.Next) FeetTick(Now); return; }
	if (Tour.Step == 9) { if (Now > Tour.Next) DeedsTick(Now); return; }
	if (Tour.Step == 2)                                  // along the lane, turning the head
	{
		static const bool bLook = FParse::Param(FCommandLine::Get(), TEXT("VillageLook"));       // only the walk and the view from above
		if (Now > Tour.Next + 14.0) { Tour.Step = bLook ? 4 : 3; Tour.Next = Now; Tour.Blow = bLook ? 1000 : 0; return; }
		LookBy(18.0 * DeltaTime * FMath::Sin(0.9 * (Now - Tour.Next)), 0.0);
		Me->AddMovementInput(FRotator(0.0, Village->GetStart().Rotator().Yaw, 0.0).Vector(), 1.0f);
		if (Now > Tour.Next + 3.4 * (Tour.Blow + 1)) { ++Tour.Blow; Shot(TEXT("walk")); }
		return;
	}
	if (Tour.Step == 3)                                  // one part of every kind, with the tool one would take
	{
		using namespace village;
		static const struct { const TCHAR* Name; Kind What; int32 Front; EVillageTool With; double Far; } Parts[] = {
			{ TEXT("old_brick"), Kind::Wall, OldBrick, EVillageTool::Hammer, 260 }, { TEXT("red_brick"), Kind::Wall, RedBrick, EVillageTool::Hammer, 260 },
			{ TEXT("grey_stone"), Kind::Wall, GreyStone, EVillageTool::Pickaxe, 260 }, { TEXT("field_stone"), Kind::Wall, FieldStone, EVillageTool::Pickaxe, 260 },
			{ TEXT("white_brick"), Kind::Wall, WhiteBrick, EVillageTool::Hammer, 260 },
			{ TEXT("cut_stone"), Kind::Wall, Ashlar, EVillageTool::Pickaxe, 260 }, { TEXT("plaster"), Kind::Wall, ClayPlaster, EVillageTool::Hammer, 260 },
			{ TEXT("grey_plaster"), Kind::Wall, GreyPlaster, EVillageTool::Pickaxe, 230 }, { TEXT("rotten_wall"), Kind::Wall, RottenWood, EVillageTool::Axe, 240 },
			{ TEXT("painted_planks"), Kind::Wall, PaintedPlanks, EVillageTool::Axe, 240 }, { TEXT("clay_tiles"), Kind::Roof, ClayTile, EVillageTool::Hammer, 280 },
			{ TEXT("slate"), Kind::Roof, SlateTile, EVillageTool::Pickaxe, 280 }, { TEXT("floor"), Kind::Floor, FloorPlanks, EVillageTool::Axe, 170 },
			{ TEXT("door"), Kind::Door, -1, EVillageTool::Axe, 200 }, { TEXT("chimney"), Kind::Chimney, -1, EVillageTool::Hammer, 250 }, { TEXT("garden_wall"), Kind::Garden, -1, EVillageTool::Hammer, 260 },
			{ TEXT("field_wall"), Kind::Garden, FieldStone, EVillageTool::Hammer, 260 } };
		constexpr int32 Blows = 7;
		if (Now < Tour.Next || (!FParse::Param(FCommandLine::Get(), TEXT("VillageShine")) && SwingAt >= 0.0 && Now < SwingAt + SwingTook)) return;
		if (Tour.House >= (int32)UE_ARRAY_COUNT(Parts)) { Tour.Step = 4; Tour.Blow = 0; Tour.Next = Now + 1.0; return; }
		static const bool bShine = FParse::Param(FCommandLine::Get(), TEXT("VillageShine"));      // three swings in slow motion, picture by picture
		if (bShine)
		{
			static const float Times[] = { 0.08f, 0.12f, 0.15f, 0.17f, 0.19f, 0.21f, 0.23f, 0.25f, 0.59f, 0.61f, 0.66f, 0.70f };
			static const EVillageTool With[] = { EVillageTool::Hammer, EVillageTool::Pickaxe, EVillageTool::Axe };
			constexpr int32 Num = (int32)UE_ARRAY_COUNT(Times);
			if (Tour.House > 2) { UGameplayStatics::SetGlobalTimeDilation(this, 1.0f); Tour.Step = 5; Tour.Next = Now + 1.0; return; }
			if (Tour.Blow == 0)
			{
				FTransform At;
				if (!Village->FindPart((int32)Kind::Wall, Tour.House == 2 ? RottenWood : -1, 230.0, At)) { ++Tour.House; return; }
				SetTool(With[Tour.House]);
				Move->SetMovementMode(MOVE_Flying);
				At.AddToTranslation(FVector(0, 0, -Cast<AVillageWalker>(Me)->Eyes->GetRelativeLocation().Z));
				Stand(At);
				Move->StopMovementImmediately();
				Tour.Next = Now + 0.5;
				Tour.Blow = 1;
			}
			else if (Tour.Blow == 1)
			{
				UGameplayStatics::SetGlobalTimeDilation(this, 0.08f);
				Reach = 420.0;
				if (Swing(Tour.House == 1)) Tour.Blow = 2;
			}
			else if (Tour.Blow < 2 + Num)
			{
				if ((Now - SwingAt) / SwingTook >= Times[Tour.Blow - 2]) { Shot(FString::Printf(TEXT("shine_%d_%02d"), Tour.House, (int32)(100.0f * Times[Tour.Blow - 2] + 0.5f))); ++Tour.Blow; }
			}
			else { UGameplayStatics::SetGlobalTimeDilation(this, 1.0f); Tour.Blow = 0; ++Tour.House; Tour.Next = Now + 1.0; }
			return;
		}
		const auto& Part = Parts[Tour.House];
		static const bool bFaces = FParse::Param(FCommandLine::Get(), TEXT("VillageFaces"));      // every surface close by, from the front and aslant
		if (bFaces)
		{
			static FTransform Face;
			if (Tour.Blow == 0 && !Village->FindPart((int32)Part.What, Part.Front, 210.0, Face)) { ++Tour.House; return; }
			if (Tour.Blow % 2 == 1) Shot(FString(Part.Name) + (Tour.Blow == 1 ? TEXT("_front") : TEXT("_aslant")));
			else if (Tour.Blow < 4)
			{
				const FVector Spot = Face.GetLocation() + 210.0 * Face.GetRotation().GetForwardVector();
				const FRotator Look = (Face.GetRotation() * FRotator(0.0, Tour.Blow == 0 ? 0.0 : 58.0, 0.0).Quaternion()).Rotator();
				Move->SetMovementMode(MOVE_Flying);
				Stand(FTransform(Look, Spot - (Tour.Blow == 0 ? 210.0 : 170.0) * Look.Vector() - FVector(0, 0, Cast<AVillageWalker>(Me)->Eyes->GetRelativeLocation().Z)));
				Move->StopMovementImmediately();
			}
			Tour.Next = Now + (Tour.Blow % 2 ? 0.25 : 0.7);
			if (++Tour.Blow > 4) { Tour.Blow = 0; ++Tour.House; }
			return;
		}
		if (Tour.Blow == 0)
		{
			FTransform At;
			if (!Village->FindPart((int32)Part.What, Part.Front, Part.Far, At)) { ++Tour.House; return; }
			SetTool(Part.With);
			Move->SetMovementMode(MOVE_Flying);
			At.AddToTranslation(FVector(0, 0, -Cast<AVillageWalker>(Me)->Eyes->GetRelativeLocation().Z));     // the eyes there, not the middle of the body
			Stand(At);
			Tour.Look = GetControlRotation();
			Move->StopMovementImmediately();
		}
		else if (Tour.Blow <= Blows)
		{
			const FRotator Look = Tour.Look + FRotator(4.0 * ((Tour.Blow % 3) - 1), 5.0 * ((Tour.Blow % 2) * 2 - 1), 0.0);
			if (Tour.Blow == 3) Shot(FString(Part.Name) + TEXT("_two_blows"));
			SetControlRotation(Look);
			Reach = 420.0;
			Swing(Tour.Blow % 3 == 0);
		}
		else if (Tour.Blow == Blows + 1)
		{
			UE_LOG(LogVillage, Log, TEXT("[Tour] %s, %d pieces, %d moving, the last blow took %.1f ms in the background and %.2f ms to place."), Part.Name, Village->NumPieces(), Village->NumMoving(), Village->GetWorkMs(), Village->GetPlaceMs());
			SetControlRotation(Tour.Look);
			Shot(FString(Part.Name) + TEXT("_seven"));
		}
		else { Tour.Blow = 0; ++Tour.House; Tour.Next = Now + 0.3; return; }
		Tour.Next = Now + (Tour.Blow == 0 ? 0.8 : Tour.Blow == Blows ? 2.2 : 0.55);
		++Tour.Blow;
		return;
	}
	if (Tour.Step == 4 && Now > Tour.Next)
	{
		static const int32 Rooms[][2] = { { 0, 0 }, { 1, 0 }, { 3, 0 }, { 5, 0 }, { 6, 0 }, { 8, 0 }, { 6, 1 }, { 11, 0 } };
		if (Tour.Blow < 2 * (int32)UE_ARRAY_COUNT(Rooms))         // indoors
		{
			if (Tour.Blow % 2 == 0)
			{
				Move->SetMovementMode(MOVE_Flying);
				Stand(Village->GetInside(Rooms[Tour.Blow / 2][0], Rooms[Tour.Blow / 2][1]));
			}
			else Shot(TEXT("inside"));
			++Tour.Blow;
			Tour.Next = Now + 0.8;
			return;
		}
		Move->SetMovementMode(MOVE_Flying);
		FTransform At = Village->GetStart();
		At.AddToTranslation(FVector(0, 0, 1500) - At.GetRotation().GetForwardVector() * 900.0);
		At.SetRotation(FRotator(-24.0, At.Rotator().Yaw, 0.0).Quaternion());
		Stand(At);
		Tour.Step = 5;
		Tour.Next = Now + 1.2;
		return;
	}
	if (Tour.Step == 5 && Now > Tour.Next)
	{
		Shot(TEXT("above"));
		Report(TEXT("calm"), Tour.Frames);
		Report(TEXT("while things break and fall"), Tour.Busy);
		const AVillageActor::FTally& Sum = Village->GetTally();
		UE_LOG(LogVillage, Log, TEXT("[Tour] of %d blows on walls %d broke them in the frame they landed, the others %.0f ms later on average, %.0f at most.  The tool waited in the air %d times, %.0f ms at most."),
			Sum.Blows, Sum.AtOnce, Sum.Sum / FMath::Max(1, Sum.Blows - Sum.AtOnce), Sum.Longest, HeldTimes, 1000.0 * HeldMost);
		UE_LOG(LogVillage, Log, TEXT("[Tour] of a frame the game takes %.1f ms, its drawing %.1f, the graphics card %.1f."), Tour.Parts.X / Tour.Parts.W, Tour.Parts.Y / Tour.Parts.W, Tour.Parts.Z / Tour.Parts.W);
		Tour.Step = 6;
		Tour.Next = Now + 1.5;
		return;
	}
	if (Tour.Step == 6 && Now > Tour.Next)
	{
		static int32 Rounds = [] { int32 R = 1; FParse::Value(FCommandLine::Get(), TEXT("VillageRounds="), R); return R; }();
		if (--Rounds > 0)                                 // one village after another, as somebody trying seeds would
		{
			UE_LOG(LogVillage, Log, TEXT("[Tour] %d more to go; the game holds %.0f MB, at most %.0f."), Rounds, FPlatformMemory::GetStats().UsedPhysical / 1048576.0, FPlatformMemory::GetStats().PeakUsedPhysical / 1048576.0);
			const int32 Shots = Tour.Shots;
			Tour = FTour();
			Tour.bOn = true;
			Tour.Shots = Shots;
			NewVillage(Village->Seed + 1);
			return;
		}
		UE_LOG(LogVillage, Log, TEXT("[Tour] finished."));
		Tour.Step = 7;
		UKismetSystemLibrary::QuitGame(this, this, EQuitPreference::Quit, false);
	}
}

AVillageGameMode::AVillageGameMode()
{
	DefaultPawnClass = AVillageWalker::StaticClass();
	PlayerControllerClass = AVillageController::StaticClass();
	HUDClass = AVillageHUD::StaticClass();
}
