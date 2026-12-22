#include "SliceDemo.h"
#include "Camera/CameraComponent.h"
#include "Components/CapsuleComponent.h"
#include "Engine/World.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/PlayerInput.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "EngineUtils.h"
#include "GameFramework/SpringArmComponent.h"
#include "InputCoreTypes.h"
#include "Misc/ConfigCacheIni.h"
#include "Framework/Application/SlateApplication.h"
#include "GenericPlatform/ICursor.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformApplicationMisc.h"
#include "RenderTimer.h"
#include "RHI.h"
#include "SliceHash.h"

ASliceDemoPawn::ASliceDemoPawn()
{
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	Arm = CreateDefaultSubobject<USpringArmComponent>(TEXT("Arm"));
	Arm->SetupAttachment(RootComponent);
	Arm->bDoCollisionTest = false;
	Arm->bEnableCameraLag = false;
	Camera = CreateDefaultSubobject<UCameraComponent>(TEXT("Camera"));
	Camera->SetupAttachment(Arm);
}

ASliceDemoWalker::ASliceDemoWalker()
{
	GetCapsuleComponent()->InitCapsuleSize(28.0f, 0.5f * Tall);
	Eyes = CreateDefaultSubobject<UCameraComponent>(TEXT("Eyes"));
	Eyes->SetupAttachment(GetCapsuleComponent());
	Eyes->SetRelativeLocation(FVector(0.0, 0.0, 0.5 * Tall - 11.0));   // the eyes are about 11 cm under the top of the head
	Eyes->bUsePawnControlRotation = true;
	bUseControllerRotationYaw = true;
	UCharacterMovementComponent* Move = GetCharacterMovement();
	Move->MaxWalkSpeed = 280.0f;
	Move->JumpZVelocity = 400.0f;   // about 0.8 m off the ground
	Move->AirControl = 0.4f;
	Move->BrakingDecelerationWalking = 1600.0f;
	Move->GetNavAgentPropertiesRef().bCanCrouch = true;   // sneaking: slower, 17.5 cm lower, and not off an edge
	Move->SetCrouchedHalfHeight(0.5f * Tall - 17.5f);
	Move->MaxWalkSpeedCrouched = 110.0f;
}

// ---- the controller --------------------------------------------------------------------------------------

namespace
{
	// What the person on foot carries, on the keys 1 to 9 and the mouse wheel.  The number keys are taken by
	// this, so there is a hammer for each strength.
	struct FSlot
	{
		ESliceDemoTool Tool;
		double Power;   // 0: the tool has none of its own
		const TCHAR* Name;
		const TCHAR* Detail;
	};
	const FSlot Slots[] = {
		{ ESliceDemoTool::Hammer, 0.5, TEXT("Hammer"), TEXT("tap") }, { ESliceDemoTool::Hammer, 0.8, TEXT("Hammer"), TEXT("light") },
		{ ESliceDemoTool::Hammer, 1.5, TEXT("Hammer"), TEXT("medium") }, { ESliceDemoTool::Hammer, 2.4, TEXT("Hammer"), TEXT("hard") },
		{ ESliceDemoTool::Chisel, 0.0, TEXT("Chisel"), TEXT("") }, { ESliceDemoTool::Saw, 0.0, TEXT("Saw"), TEXT("") },
		{ ESliceDemoTool::Trace, 0.0, TEXT("Trace"), TEXT("a line") }, { ESliceDemoTool::Pick, 0.0, TEXT("Pick"), TEXT("a piece") },
		{ ESliceDemoTool::Delete, 0.0, TEXT("Delete"), TEXT("a piece") } };
	constexpr int32 NumSlots = UE_ARRAY_COUNT(Slots);

	int32 SlotOf(ESliceDemoTool Tool, double Power)
	{
		if (Tool == ESliceDemoTool::Hammer) return Power < 0.7 ? 0 : (Power < 1.15 ? 1 : (Power < 1.95 ? 2 : 3));
		for (int32 I = 4; I < NumSlots; ++I) if (Slots[I].Tool == Tool) return I;
		return 0;
	}

	// A slider of the menu runs from a quarter of the usual speed to four times it, in steps of 5%, with the usual
	// in the middle, where it catches.
	double SpeedOfShare(double Share)
	{
		Share = FMath::Clamp(Share, 0.0, 1.0);
		return FMath::Abs(Share - 0.5) < 0.03 ? 1.0 : FMath::RoundToDouble(20.0 * FMath::Pow(4.0, 2.0 * Share - 1.0)) / 20.0;
	}
	const TCHAR* const KeptSection = TEXT("SliceSim.Demo");
	double ShareOfSpeed(double Speed) { return FMath::Clamp(0.5 + 0.5 * FMath::Loge(FMath::Max(Speed, 0.01)) / FMath::Loge(4.0), 0.0, 1.0); }

	// Fast graphics: what is switched off or turned down.  On a laptop's integrated graphics (Iris Xe, a view of
	// 1355 by 539) these took the graphics card's frame from 48 ms to 33 ms, and the picture from 20 frames a
	// second to 30; the stones and the ground look the same, the sky loses its clouds.
	struct FFastSetting
	{
		const TCHAR* Name;
		const TCHAR* Value;
	};
	const FFastSetting FastSettings[] = {
		{ TEXT("r.VolumetricCloud"), TEXT("0") }, { TEXT("r.AmbientOcclusionLevels"), TEXT("0") }, { TEXT("r.SSR.Quality"), TEXT("0") },
		{ TEXT("r.MotionBlurQuality"), TEXT("0") }, { TEXT("r.BloomQuality"), TEXT("2") }, { TEXT("r.LensFlareQuality"), TEXT("0") },
		{ TEXT("r.DepthOfFieldQuality"), TEXT("0") }, { TEXT("r.Shadow.MaxCSMResolution"), TEXT("1024") },
		{ TEXT("r.Shadow.CSM.MaxCascades"), TEXT("2") } };
	FName FastTag() { return FName(TEXT("SliceSimFastGraphics")); }
	TAutoConsoleVariable<int32> CVarLogFrames(TEXT("slice.LogFrames"), 0,
		TEXT("Write the demo's frames a second to the log every this many seconds (0: never)."));

	// A crosshair in white with a black edge, which shows over light and dark alike.  Windows' own crosshair
	// inverts what is under it, and over the grey floor that is grey again, so it all but vanishes.  Its size
	// follows the screen's scaling, as Windows' own cursors do.
	void* MakeCrosshair(ICursor& Cursor)
	{
		const double Scale = FMath::Max(1.0, (double)FPlatformApplicationMisc::GetDPIScaleFactorAtPoint(0.0f, 0.0f));
		const int32 Mid = FMath::RoundToInt(16.0 * Scale), Size = 2 * Mid + 1;   // odd: the hot spot is one pixel
		const int32 Half = FMath::FloorToInt(0.5 * Scale + 0.25);   // half the white line's width, past its middle
		const int32 Edge = FMath::Max(1, FMath::RoundToInt(Scale));
		const int32 Gap = Half + 2 * Edge + FMath::RoundToInt(2.0 * Scale) + 1;   // a clear ring around the middle dot
		const int32 Arm = FMath::RoundToInt(12.0 * Scale);
		auto White = [&](int32 X, int32 Y)
		{
			const int32 DX = FMath::Abs(X - Mid), DY = FMath::Abs(Y - Mid);
			return (DX <= Half && DY <= Half) || (DY <= Half && DX >= Gap && DX <= Arm) || (DX <= Half && DY >= Gap && DY <= Arm);
		};
		TArray<FColor> Pixels;
		Pixels.Init(FColor(0, 0, 0, 0), Size * Size);
		for (int32 Y = 0; Y < Size; ++Y)
		{
			for (int32 X = 0; X < Size; ++X)
			{
				if (White(X, Y)) { Pixels[Y * Size + X] = FColor::White; continue; }
				bool bNear = false;
				for (int32 V = -Edge; V <= Edge && !bNear; ++V)
					for (int32 U = -Edge; U <= Edge && !bNear; ++U) bNear = White(X + U, Y + V);
				if (bNear) Pixels[Y * Size + X] = FColor::Black;
			}
		}
		void* Made = Cursor.CreateCursorFromRGBABuffer(Pixels.GetData(), Size, Size, FVector2D((double)Mid / Size, (double)Mid / Size));
		UE_LOG(LogSliceSim, Log, TEXT("Crosshair cursor: %d x %d pixels%s"), Size, Size, Made ? TEXT("") : TEXT(", which Windows would not make"));
		return Made;
	}
}

// Over the game, Crosshairs shows the crosshair above, for as long as the game runs.
void ASliceDemoController::UseCrosshair(bool bOn)
{
	if (!IsLocalController() || !FSlateApplication::IsInitialized()) return;
	const TSharedPtr<ICursor> Cursor = FSlateApplication::Get().GetPlatformCursor();
	if (!Cursor.IsValid() || !Cursor->IsCreateCursorFromRGBABufferSupported()) return;
	static void* Crosshair = nullptr;   // made once, and kept until the program closes
	if (bOn && !Crosshair) Crosshair = MakeCrosshair(*Cursor);
	Cursor->SetTypeShape(EMouseCursor::Crosshairs, bOn ? Crosshair : nullptr);
}

ASliceDemoController::ASliceDemoController()
{
	bShowMouseCursor = true;
	bEnableClickEvents = false;
	DefaultMouseCursor = EMouseCursor::Crosshairs;
}

void ASliceDemoController::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	RestoreGraphics();
	UseCrosshair(false);
	Super::EndPlay(EndPlayReason);
}

ASliceBlockActor* ASliceDemoController::FindBlock()
{
	if (!Block.IsValid() && GetWorld())
	{
		Stones.Reset();
		for (TActorIterator<ASliceBlockActor> It(GetWorld()); It; ++It)
		{
			Stones.Add(*It);
			if (!Block.IsValid() || (Block->bStartAsStatue && !It->bStartAsStatue)) Block = *It;   // start on a whole block, where there is one
		}
	}
	return Block.Get();
}

ASliceBlockActor* ASliceDemoController::StoneAlong(const FVector& Origin, const FVector& Direction)
{
	ASliceBlockActor* Best = nullptr;
	double Nearest = TNumericLimits<double>::Max();
	for (const TWeakObjectPtr<ASliceBlockActor>& S : Stones)
	{
		FVector Point;
		double Far = 0.0;
		int32 Piece = -1;
		if (S.IsValid() && S->HitAt(Origin, Direction, Point, Far, Piece) && Far < Nearest)
		{
			Nearest = Far;
			Best = S.Get();
		}
	}
	return Best;
}

void ASliceDemoController::SetStone(ASliceBlockActor* Stone)
{
	ASliceBlockActor* Was = FindBlock();
	if (!Stone || Stone == Was) return;
	StopTracing();
	if (Was)
	{
		Was->SetHighlight(-1);
		Stone->Power = Was->Power;   // what is in hand stays in hand
	}
	Block = Stone;
}

void ASliceDemoController::LetStonesWork()
{
	bool bWork = false;
	for (const TWeakObjectPtr<ASliceBlockActor>& S : Stones) bWork |= S.IsValid() && S->IsWorking();
	if (bWork == bGaveWay) return;
	bGaveWay = bWork;
	for (const TWeakObjectPtr<AActor>& A : GiveWay) if (A.IsValid()) A->SetActorTickEnabled(!bWork);
}

void ASliceDemoController::SetMouseSpeed(double LeftRight, double UpDown)
{
	MouseSpeedX = FMath::Clamp(LeftRight, 0.25, 4.0);
	MouseSpeedY = FMath::Clamp(UpDown, 0.25, 4.0);
	KeepMouseSpeed();
}

// Written with the player's other settings, and read again when play starts.
void ASliceDemoController::KeepMouseSpeed()
{
	if (!GConfig) return;
	GConfig->SetDouble(KeptSection, TEXT("MouseSpeedX"), MouseSpeedX, GGameUserSettingsIni);
	GConfig->SetDouble(KeptSection, TEXT("MouseSpeedY"), MouseSpeedY, GGameUserSettingsIni);
	GConfig->Flush(false, GGameUserSettingsIni);
}

void ASliceDemoController::SetSetting(const TCHAR* Name, const FString& Value)
{
	IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(Name);
	if (!V) return;
	if (!KeptSettings.ContainsByPredicate([Name](const FKeptSetting& K) { return K.Name == Name; })) KeptSettings.Add({ Name, V->GetString() });
	V->Set(*Value, ECVF_SetByCode, FastTag());
}

// Put every setting back as it was.  Where the engine keeps what each setting was before (it does in the editor),
// taking this one away restores that too, with its place among the project's and the player's settings.
void ASliceDemoController::RestoreGraphics()
{
	for (const FKeptSetting& K : KeptSettings)
	{
		IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(*K.Name);
		if (!V) continue;
		V->Unset(ECVF_SetByCode, FastTag());
		if (V->GetString() != K.Was) V->Set(*K.Was, ECVF_SetByCode);
	}
	KeptSettings.Reset();
}

void ASliceDemoController::ApplyGraphics()
{
	if (!IsLocalController()) return;
	RestoreGraphics();
	if (!bFastGraphics) return;
	for (const FFastSetting& F : FastSettings) SetSetting(F.Name, F.Value);
}

void ASliceDemoController::SetFastGraphics(bool bFast)
{
	bFastGraphics = bFast;
	ApplyGraphics();
	if (!GConfig) return;
	GConfig->SetString(KeptSection, TEXT("Graphics"), bFast ? TEXT("Fast") : TEXT("Full"), GGameUserSettingsIni);
	GConfig->Flush(false, GGameUserSettingsIni);
}

// Frames a second by the clock, every half second, for the menu; and to the log, where slice.LogFrames asks.
void ASliceDemoController::CountFrame()
{
	const double Now = FPlatformTime::Seconds();
	if (FrameClock <= 0.0)
	{
		FrameClock = LoggedClock = Now;
		return;
	}
	++FrameCount;
	++LoggedFrames;
	if (Now - FrameClock >= 0.5)
	{
		FramesPerSecond = FrameCount / (Now - FrameClock);
		FrameClock = Now;
		FrameCount = 0;
	}
	const int32 Every = CVarLogFrames.GetValueOnGameThread();
	if (Every > 0 && Now - LoggedClock >= Every)
	{
		int32 W = 0, H = 0;
		GetViewportSize(W, H);
		UE_LOG(LogSliceSim, Log, TEXT("Frames: %.1f a second over %.0f s; %s graphics, view %d x %d; last frame: game thread %.1f ms, graphics card %.1f ms."),
			LoggedFrames / (Now - LoggedClock), Now - LoggedClock, bFastGraphics ? TEXT("fast") : TEXT("full"), W, H,
			FPlatformTime::ToMilliseconds(GGameThreadTime), FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()));
		LoggedClock = Now;
		LoggedFrames = 0;
	}
	else if (Every <= 0)
	{
		LoggedClock = Now;
		LoggedFrames = 0;
	}
}

void ASliceDemoController::BeginPlay()
{
	Super::BeginPlay();
	// Integrated graphics start with the fast graphics, unless the player chose otherwise in an earlier run.
	bFastGraphics = GRHIDeviceIsIntegrated;
	if (FString Kept; GConfig && GConfig->GetString(KeptSection, TEXT("Graphics"), Kept, GGameUserSettingsIni)) bFastGraphics = Kept != TEXT("Full");
	ApplyGraphics();
	UE_LOG(LogSliceSim, Log, TEXT("Graphics: %s%s."), bFastGraphics ? TEXT("fast") : TEXT("full"), GRHIDeviceIsIntegrated ? TEXT(", on integrated graphics") : TEXT(""));
	if (double Kept = 1.0; GConfig && GConfig->GetDouble(KeptSection, TEXT("MouseSpeedX"), Kept, GGameUserSettingsIni)) MouseSpeedX = FMath::Clamp(Kept, 0.25, 4.0);
	if (double Kept = 1.0; GConfig && GConfig->GetDouble(KeptSection, TEXT("MouseSpeedY"), Kept, GGameUserSettingsIni)) MouseSpeedY = FMath::Clamp(Kept, 0.25, 4.0);
	TakeMouse(false);
	UseCrosshair(true);
	if (ASliceBlockActor* B = FindBlock())
	{
		for (const TWeakObjectPtr<ASliceBlockActor>& S : Stones) if (S.IsValid()) S->bPrintStatus = false;   // the menu shows it
		Distance = 3.2 * FMath::Max(100.0, B->GetBlockExtent().Size());
	}
	// The stones work their toughness out as play starts: whatever gives way waits from the first frame on.
	for (TActorIterator<AActor> It(GetWorld()); It; ++It)
	{
		if (!It->ActorHasTag(TEXT("SliceGivesWay"))) continue;
		GiveWay.Add(*It);
		It->SetActorTickEnabled(false);
	}
	bGaveWay = GiveWay.Num() > 0;
	Frame(0.0f);
}

// Orbit the middle of what is shown: the block's place, or the pieces zoomed in on, following them as they fall.
void ASliceDemoController::Frame(float DeltaTime)
{
	ASliceDemoPawn* Me = Cast<ASliceDemoPawn>(GetPawn());
	ASliceBlockActor* B = FindBlock();
	if (!Me || !B) return;
	float Radius = 0.0f;
	const FVector Target = B->GetViewCenter(Radius);
	Center = bFramed && DeltaTime > 0.0f ? FMath::VInterpTo(Center, Target, DeltaTime, 8.0f) : Target;
	bFramed = true;
	Me->SetActorLocation(Center);
	Me->Arm->TargetArmLength = Distance;
	Me->Arm->SetWorldRotation(FRotator(Pitch, Yaw, 0.0));
}

void ASliceDemoController::Reframe()
{
	if (ASliceBlockActor* B = FindBlock())
	{
		float Radius = 0.0f;
		B->GetViewCenter(Radius);
		Distance = FMath::Clamp(3.2 * FMath::Max(30.0, (double)Radius), 80.0, 20000.0);
	}
}

// On foot the game takes the mouse, as first-person games do: it is hidden, kept in the window, and turns the
// head.  From outside, and with the menu open, it is a pointer.
void ASliceDemoController::TakeMouse(bool bTake)
{
	if (bTake && !bCaptureMouse) return;
	bShowMouseCursor = !bTake;
	if (bTake)
	{
		SetInputMode(FInputModeGameOnly());
		return;
	}
	FInputModeGameAndUI Mode;
	Mode.SetHideCursorDuringCapture(false);
	SetInputMode(Mode);
}

void ASliceDemoController::StopTracing()
{
	if (!bTracing) return;
	if (ASliceBlockActor* B = FindBlock()) B->CancelTrace();
	bTracing = false;
	Trace.Reset();
}

void ASliceDemoController::SetMenuOpen(bool bOpen)
{
	if (!bWalking || bOpen == bMenu) return;
	StopTracing();
	StopCarrying();
	if (Sliding >= 0) KeepMouseSpeed();
	Sliding = -1;
	bMenu = bOpen;
	TakeMouse(!bOpen);
}

void ASliceDemoController::LookBy(double Right, double Up)
{
	FRotator Look = GetControlRotation();
	Look.Yaw += Right;
	Look.Pitch = FMath::Clamp(FRotator::NormalizeAxis(Look.Pitch) + Up, -89.0, 89.0);
	SetControlRotation(Look);
}

void ASliceDemoController::SetSlot(int32 Slot)
{
	ASliceBlockActor* B = FindBlock();
	if (!B || Slot < 0 || Slot >= NumSlots) return;
	if (Slots[Slot].Tool != Tool) StopTracing();
	Tool = Slots[Slot].Tool;
	if (Slots[Slot].Power > 0.0) B->Power = Slots[Slot].Power;
}

int32 ASliceDemoController::GetSlot()
{
	const ASliceBlockActor* B = FindBlock();
	return SlotOf(Tool, B ? B->Power : 1.5);
}

// On foot: the person is put down beside the block, on the side the view was on, standing on whatever is under
// there, and looks at the block.  Going back to the view from outside leaves them where they stand.
void ASliceDemoController::SetWalking(bool bOn)
{
	ASliceBlockActor* B = FindBlock();
	UWorld* World = GetWorld();
	if (!B || !World || bOn == bWalking) return;
	StopTracing();
	StopCarrying();
	if (Sliding >= 0) KeepMouseSpeed();
	Sliding = -1;
	bMenu = false;
	if (!bOn)
	{
		bWalking = false;
		if (Orbit.IsValid()) Possess(Orbit.Get());
		TakeMouse(false);
		return;
	}
	if (ASliceDemoPawn* Me = Cast<ASliceDemoPawn>(GetPawn())) Orbit = Me;
	if (!Walker.IsValid())
	{
		const FVector Middle = B->GetActorLocation(), Extent = B->GetStoneExtent();
		const FVector Away = -FRotator(0.0, Yaw, 0.0).Vector();   // from the block towards where the view is
		FVector At = Middle + Away * (FVector2D(Extent.X, Extent.Y).Size() + 200.0);
		double Floor = Middle.Z - Extent.Z;
		FHitResult Hit;
		const FCollisionQueryParams Params(SCENE_QUERY_STAT(SliceWalker), false, B);
		if (World->LineTraceSingleByChannel(Hit, At + FVector(0.0, 0.0, 1000.0), At - FVector(0.0, 0.0, 100000.0), ECC_WorldStatic, Params))
		{
			Floor = Hit.ImpactPoint.Z;
		}
		At.Z = Floor + 0.5 * ASliceDemoWalker::Tall + 2.0;
		FActorSpawnParameters Spawn;
		Spawn.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AdjustIfPossibleButAlwaysSpawn;
		Walker = World->SpawnActor<ASliceDemoWalker>(At, FRotator(0.0, Yaw, 0.0), Spawn);
		if (!Walker.IsValid()) return;
		SetControlRotation(FRotator(0.0, (Middle - At).Rotation().Yaw, 0.0));
	}
	bWalking = true;
	Possess(Walker.Get());
	TakeMouse(true);
}

// A drag of the mouse turns the view: around the block from outside, and the head on foot with the menu open.
void ASliceDemoController::Turn(double Dx, double Dy)
{
	if (!bWalking)
	{
		Yaw += 0.3 * MouseSpeedX * Dx;
		Pitch = FMath::Clamp(Pitch - 0.3 * MouseSpeedY * Dy, -85.0, 85.0);
		return;
	}
	LookBy(0.25 * MouseSpeedX * Dx, -0.25 * MouseSpeedY * Dy);
}

void ASliceDemoController::Walk()
{
	ASliceDemoWalker* Me = Walker.Get();
	if (!Me)   // fell out of the world: start again beside the block
	{
		bWalking = false;
		SetWalking(true);
		return;
	}
	KeepOnFloor(*Me);
	const FRotator Facing(0.0, GetControlRotation().Yaw, 0.0);
	const float Ahead = (IsInputKeyDown(EKeys::W) ? 1.0f : 0.0f) - (IsInputKeyDown(EKeys::S) ? 1.0f : 0.0f);
	const float Aside = (IsInputKeyDown(EKeys::D) ? 1.0f : 0.0f) - (IsInputKeyDown(EKeys::A) ? 1.0f : 0.0f);
	if (Ahead != 0.0f) Me->AddMovementInput(Facing.Vector(), Ahead);
	if (Aside != 0.0f) Me->AddMovementInput(FRotationMatrix(Facing).GetUnitAxis(EAxis::Y), Aside);
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	Move->MaxWalkSpeed = IsInputKeyDown(EKeys::LeftControl) ? 520.0f : 280.0f;
	if (IsInputKeyDown(EKeys::LeftShift)) Me->Crouch();
	else Me->UnCrouch();
	if (IsInputKeyDown(EKeys::SpaceBar) && !Move->IsFalling()) Me->Jump();   // held, it jumps again on landing
	if (WasInputKeyJustReleased(EKeys::SpaceBar)) Me->StopJumping();
}

// Pieces made under the feet, or thrown at them, can push the person down through the floor, and from there the
// fall lasts minutes.  Everything in the level stands on the one floor, so anyone under it is set back on it, or
// on the stone that lies on it there.
void ASliceDemoController::KeepOnFloor(ASliceDemoWalker& Me)
{
	UWorld* World = GetWorld();
	const UCapsuleComponent* Body = Me.GetCapsuleComponent();
	if (!World || !Body) return;
	const FVector At = Me.GetActorLocation();
	const double HalfTall = Body->GetScaledCapsuleHalfHeight();
	FCollisionQueryParams NoStones(SCENE_QUERY_STAT(SliceFloorOver), false, &Me);
	for (const TWeakObjectPtr<ASliceBlockActor>& S : Stones) if (S.IsValid()) NoStones.AddIgnoredActor(S.Get());
	// The floor's top is over the feet by more than a step: found from high above, down to the feet.
	FHitResult Floor;
	const FVector Feet(At.X, At.Y, At.Z - HalfTall + 20.0);
	if (!World->LineTraceSingleByChannel(Floor, Feet + FVector(0.0, 0.0, 100000.0), Feet, ECC_WorldStatic, NoStones)) return;
	FVector Stand(At.X, At.Y, Floor.ImpactPoint.Z + HalfTall + 2.0);
	FHitResult Rest;   // on top of what lies there: the person's own shape, let down from well above it
	const FCollisionQueryParams NotMe(SCENE_QUERY_STAT(SliceStandOn), false, &Me);
	if (World->SweepSingleByChannel(Rest, Stand + FVector(0.0, 0.0, 1000.0), Stand, FQuat::Identity, ECC_Pawn, Body->GetCollisionShape(), NotMe)
		&& !Rest.bStartPenetrating)
	{
		Stand = Rest.Location + FVector(0.0, 0.0, 2.0);
	}
	UE_LOG(LogSliceSim, Log, TEXT("The person was %.0f under the floor: set back on it."), Floor.ImpactPoint.Z - (At.Z - HalfTall));
	Me.GetCharacterMovement()->StopMovementImmediately();
	Me.TeleportTo(Stand, Me.GetActorRotation(), false, true);
}

void ASliceDemoController::StopCarrying()
{
	if (ASliceBlockActor* Held = Carrying.Get()) Held->EndDrag();
	Carrying.Reset();
}

void ASliceDemoController::Run(ESliceDemoCommand Command)
{
	ASliceBlockActor* B = FindBlock();
	if (!B) return;
	switch (Command)
	{
	case ESliceDemoCommand::Hammer: Tool = ESliceDemoTool::Hammer; break;
	case ESliceDemoCommand::Chisel: Tool = ESliceDemoTool::Chisel; break;
	case ESliceDemoCommand::Saw: Tool = ESliceDemoTool::Saw; break;
	case ESliceDemoCommand::Pick: Tool = ESliceDemoTool::Pick; break;
	case ESliceDemoCommand::Trace: Tool = ESliceDemoTool::Trace; break;
	case ESliceDemoCommand::Block:
	case ESliceDemoCommand::Statue:
		if (B->IsStatue() != (Command == ESliceDemoCommand::Statue) && B->SetStatue(Command == ESliceDemoCommand::Statue))
		{
			Reframe();
			if (bWalking && Walker.IsValid())   // the stone has changed shape: the person starts beside it again
			{
				const bool bMenuWas = bMenu;
				Walker->Destroy();
				Walker.Reset();
				bWalking = false;
				SetWalking(true);
				SetMenuOpen(bMenuWas);
			}
		}
		break;
	case ESliceDemoCommand::Orbit: SetWalking(false); break;
	case ESliceDemoCommand::Walk: SetWalking(true); break;
	case ESliceDemoCommand::Tap: B->Power = 0.5; break;   // plain stone holds under it; a scored line splits
	case ESliceDemoCommand::Light: B->Power = 0.8; break;
	case ESliceDemoCommand::Medium: B->Power = 1.5; break;
	case ESliceDemoCommand::Hard: B->Power = 2.4; break;
	case ESliceDemoCommand::Gravity:   // for every stone of the level alike, as with the chips
	{
		const bool bOn = !B->bPhysics;
		for (const TWeakObjectPtr<ASliceBlockActor>& S : Stones) if (S.IsValid()) S->SetPhysics(bOn);
		break;
	}
	case ESliceDemoCommand::Chips:
	{
		const bool bOn = !B->bChipsDeleteThemselves;
		for (const TWeakObjectPtr<ASliceBlockActor>& S : Stones) if (S.IsValid()) S->bChipsDeleteThemselves = bOn;
		break;
	}
	case ESliceDemoCommand::Open:
		if (!B->bPhysics) B->SetOpen(B->Open > 0.0 ? 0.0 : 100.0);
		break;
	case ESliceDemoCommand::Delete:   // the picked piece, else the one under the mouse
		if (B->GetPicked() >= 0) B->DeletePicked();
		else if (B->GetHighlight() >= 0) B->DeletePiece(B->GetHighlight());
		else B->DeletePicked();
		if (!B->IsFocused()) Reframe();
		break;
	case ESliceDemoCommand::Zoom:
		if (B->IsFocused()) B->SetFocus(-1);
		else if (B->GetPicked() >= 0) { B->SetFocus(B->GetPicked()); B->SetPicked(-1); }
		Reframe();
		break;
	case ESliceDemoCommand::Fast: SetFastGraphics(true); break;
	case ESliceDemoCommand::Full: SetFastGraphics(false); break;
	case ESliceDemoCommand::Undo: B->UndoLast(); break;
	case ESliceDemoCommand::NewBlock: B->ResetBlock(); Reframe(); break;
	default: break;
	}
}

// One ray of the line being traced.  The place it reached is kept in the world, for the menu to draw.
bool ASliceDemoController::TraceRay(ASliceBlockActor& B, const FVector& Origin, const FVector& Direction, bool bWithinReach)
{
	FVector Point;
	double Far = 0.0;
	int32 Piece = -1;
	if (bWithinReach && Reach > 0.0 && !(B.HitAt(Origin, Direction, Point, Far, Piece) && Far <= Reach)) return false;
	bool bJoined = false;
	if (!B.TraceTo(Origin, Direction) || !B.GetTraceEnd(Point, bJoined)) return false;
	if (Trace.Num() && FVector::DistSquared(Trace.Last().At, Point) < 0.01) return true;   // the hand has hardly moved
	if (Trace.Num() < 8192) Trace.Add({ Point, bJoined && Trace.Num() > 0 });
	return true;
}

// The line being traced, from one place of the screen to the next.  The mouse is read once a frame, so the stretch
// between is walked in short steps: each is a ray onto the block.
void ASliceDemoController::TraceOver(ASliceBlockActor& B, const FVector2D& From, const FVector2D& To)
{
	const int32 Steps = FMath::Clamp(FMath::CeilToInt32(FVector2D::Distance(From, To) / 4.0), 1, 32);
	for (int32 S = 1; S <= Steps; ++S)
	{
		const FVector2D At = FMath::Lerp(From, To, (double)S / Steps);
		FVector Origin, Direction;
		if (DeprojectScreenPositionToWorld(At.X, At.Y, Origin, Direction)) TraceRay(B, Origin, Direction, false);
	}
}

void ASliceDemoController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);
	CountFrame();
	ASliceBlockActor* B = FindBlock();
	if (!B) return;
	LetStonesWork();

	// With several stones in the level the tools and the menu work on the one looked at on foot, or the one a
	// click from outside lands on.
	if (Stones.Num() > 1 && !bTracing)
	{
		FVector Origin, Direction;
		bool bRay = false;
		if (IsLooking())
		{
			FRotator Facing;
			GetPlayerViewPoint(Origin, Facing);
			Direction = Facing.Vector();
			bRay = true;
		}
		else if (!bWalking && WasInputKeyJustPressed(EKeys::LeftMouseButton))
		{
			FVector2D Mouse;
			const ASliceDemoHUD* Hud = Cast<ASliceDemoHUD>(GetHUD());
			bRay = GetMousePosition(Mouse.X, Mouse.Y) && !(Hud && Hud->IsOnMenu(Mouse)) && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction);
		}
		if (ASliceBlockActor* Seen = bRay ? StoneAlong(Origin, Direction) : nullptr; Seen && Seen != B)
		{
			SetStone(Seen);
			B = Seen;
		}
	}

	const struct { FKey Key; ESliceDemoCommand Command; } Keys[] = {
		{ EKeys::H, ESliceDemoCommand::Hammer }, { EKeys::C, ESliceDemoCommand::Chisel }, { EKeys::S, ESliceDemoCommand::Saw },
		{ EKeys::V, ESliceDemoCommand::Pick }, { EKeys::T, ESliceDemoCommand::Trace },
		{ EKeys::G, ESliceDemoCommand::Gravity }, { EKeys::O, ESliceDemoCommand::Open },
		{ EKeys::K, ESliceDemoCommand::Chips }, { EKeys::X, ESliceDemoCommand::Delete }, { EKeys::Delete, ESliceDemoCommand::Delete }, { EKeys::BackSpace, ESliceDemoCommand::Delete },
		{ EKeys::F, ESliceDemoCommand::Zoom }, { EKeys::Z, ESliceDemoCommand::Undo }, { EKeys::R, ESliceDemoCommand::NewBlock } };
	for (const auto& K : Keys)
	{
		if (bWalking && K.Key == EKeys::S) continue;   // on foot S walks backwards, and the saw is on Q and on 6
		if (WasInputKeyJustPressed(K.Key)) Run(K.Command);
	}
	// The number keys: from outside how hard the blow is, on foot what the person carries.
	const FKey Numbers[] = { EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four, EKeys::Five, EKeys::Six, EKeys::Seven, EKeys::Eight, EKeys::Nine };
	const ESliceDemoCommand HowHard[] = { ESliceDemoCommand::Tap, ESliceDemoCommand::Light, ESliceDemoCommand::Medium, ESliceDemoCommand::Hard };
	for (int32 I = 0; I < UE_ARRAY_COUNT(Numbers); ++I)
	{
		if (!WasInputKeyJustPressed(Numbers[I])) continue;
		if (bWalking) SetSlot(I);
		else if (I < UE_ARRAY_COUNT(HowHard)) Run(HowHard[I]);
	}
	if (bWalking && WasInputKeyJustPressed(EKeys::Q)) Run(ESliceDemoCommand::Saw);
	if (WasInputKeyJustPressed(EKeys::Tab)) SetWalking(!bWalking);
	if (bWalking && WasInputKeyJustPressed(EKeys::E)) SetMenuOpen(!bMenu);
	if (WasInputKeyJustPressed(EKeys::B)) Run(B->IsStatue() ? ESliceDemoCommand::Block : ESliceDemoCommand::Statue);
	if (bWalking) Walk();

	if (IsLooking()) LookTick(*B);
	else CursorTick(*B);
	Frame(DeltaTime);
}

// On foot.  The mouse turns the head, and the tools work where the middle of the view meets the stone, as far as
// the person can reach.  The left button uses the tool when it goes down; with the trace tool it draws for as long
// as it is held.  The right or the middle button picks the piece.  The wheel goes through what is carried.
void ASliceDemoController::LookTick(ASliceBlockActor& B)
{
	if (PlayerInput && bCaptureMouse)   // counts of the mouse since the last frame, up positive
	{
		const double Dx = PlayerInput->GetRawKeyValue(EKeys::MouseX), Dy = PlayerInput->GetRawKeyValue(EKeys::MouseY);
		if (Dx != 0.0 || Dy != 0.0) LookBy(LookSpeed * MouseSpeedX * Dx, LookSpeed * MouseSpeedY * Dy);
	}
	if (WasInputKeyJustPressed(EKeys::MouseScrollDown)) SetSlot((GetSlot() + 1) % NumSlots);
	if (WasInputKeyJustPressed(EKeys::MouseScrollUp)) SetSlot((GetSlot() + NumSlots - 1) % NumSlots);

	// The ray through the crosshair, as the view was last drawn.
	FVector Origin;
	FRotator Facing;
	GetPlayerViewPoint(Origin, Facing);
	const FVector Direction = Facing.Vector();
	FVector Point;
	double Far = 0.0;
	int32 Piece = -1;
	const bool bHit = B.HitAt(Origin, Direction, Point, Far, Piece);
	const bool bNear = bHit && (Reach <= 0.0 || Far <= Reach);

	if (WasInputKeyJustPressed(EKeys::LeftMouseButton))
	{
		StopTracing();
		if (bHit && !bNear)
		{
			B.Tell(TEXT("Too far to reach. Walk up to the stone."));
		}
		else if (Tool == ESliceDemoTool::Pick && bNear && B.BeginDrag(Origin, Direction))
		{
			// Held, the pick tool carries the piece in front of the person; let go at once, it picks it (below).
			Carrying = &B;
			CarryStart = FPlatformTime::Seconds();
		}
		else if (Tool != ESliceDemoTool::Trace)
		{
			B.UseTool(Tool, Origin, Direction);   // a miss says so
		}
		else if (bNear)
		{
			bTracing = true;
			B.BeginTrace();
			TraceRay(B, Origin, Direction, true);
			LookedFrom = Origin;
			LookedAlong = Direction;
		}
		else
		{
			B.Tell(TEXT("Hold the button down on the stone and look along where the line should go."));
		}
	}
	else if (bTracing && IsInputKeyDown(EKeys::LeftMouseButton))
	{
		// The head has turned, or the person has stepped, since the last frame: the stretch between is walked in
		// rays about a third of a degree apart.
		const double Angle = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FVector::DotProduct(LookedAlong, Direction), -1.0, 1.0)));
		if (Angle > 0.02 || !Origin.Equals(LookedFrom, 0.5))
		{
			const int32 Steps = FMath::Clamp(FMath::CeilToInt32(Angle / 0.35), 1, 32);
			for (int32 S = 1; S <= Steps; ++S)
			{
				const double T = (double)S / Steps;
				TraceRay(B, FMath::Lerp(LookedFrom, Origin, T), FMath::Lerp(LookedAlong, Direction, T).GetSafeNormal(), true);
			}
			LookedFrom = Origin;
			LookedAlong = Direction;
		}
	}
	if (bTracing && !IsInputKeyDown(EKeys::LeftMouseButton))
	{
		B.EndTrace();
		bTracing = false;
		Trace.Reset();
	}
	if (ASliceBlockActor* Held = Carrying.Get())
	{
		if (IsInputKeyDown(EKeys::LeftMouseButton) && Held->GetDragged() >= 0)
		{
			// Along where the eyes look now, after this frame's turn of the head: the view that was last drawn
			// is a frame old, and a piece set by it trails the crosshair by a frame's turn.  The person has yet
			// to take this frame's step, and the piece takes it with them.
			const APawn* Me = GetPawn();
			Held->DragTo(Origin, GetControlRotation().Vector(), Me ? Me->GetVelocity() : FVector::ZeroVector);
		}
		else
		{
			StopCarrying();
			if (FPlatformTime::Seconds() - CarryStart < 0.25) Held->UseTool(ESliceDemoTool::Pick, Origin, Direction);   // a click
		}
	}
	if ((WasInputKeyJustPressed(EKeys::RightMouseButton) || WasInputKeyJustPressed(EKeys::MiddleMouseButton)) && !bTracing)
	{
		if (bNear) B.UseTool(ESliceDemoTool::Pick, Origin, Direction);
		else B.SetPicked(-1);
	}
	if (!B.IsBusy()) B.SetHighlight(bNear ? Piece : -1);   // light up the piece under the crosshair
}

// The mouse as a pointer: from outside, and on foot with the menu open.
void ASliceDemoController::CursorTick(ASliceBlockActor& B)
{
	FVector2D Mouse;
	GetMousePosition(Mouse.X, Mouse.Y);
	const ASliceDemoHUD* Hud = Cast<ASliceDemoHUD>(GetHUD());
	const bool bOverMenu = Hud && Hud->IsOnMenu(Mouse);

	if (WasInputKeyJustPressed(EKeys::LeftMouseButton))
	{
		Down = Last = Mouse;
		bDragging = false;
		bOnMenu = bOverMenu;
		Sliding = bOverMenu && Hud ? Hud->SliderAt(Mouse) : -1;
		// With the trace tool a drag that starts on the block draws a line over it.  One that starts beside the
		// block turns the view, as with every other tool.
		StopTracing();
		FVector Origin, Direction;
		bTracing = Tool == ESliceDemoTool::Trace && !bOnMenu && !bWalking && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)
			&& B.PickPiece(Origin, Direction) >= 0;
		if (bTracing)
		{
			B.BeginTrace();
			TraceOver(B, Mouse, Mouse);
		}
		// With the pick tool a drag that starts on a piece carries it; a click without a drag picks it, as before.
		StopCarrying();
		if (Tool == ESliceDemoTool::Pick && !bOnMenu && !bWalking && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)
			&& B.BeginDrag(Origin, Direction))
		{
			Carrying = &B;
		}
	}
	if (Sliding >= 0 && Hud && IsInputKeyDown(EKeys::LeftMouseButton))   // a slider follows the mouse while the button is held
	{
		(Sliding == 0 ? MouseSpeedX : MouseSpeedY) = SpeedOfShare(Hud->SliderShare(Sliding, Mouse.X));
	}
	if (IsInputKeyDown(EKeys::LeftMouseButton) && !bOnMenu)
	{
		if (FVector2D::Distance(Mouse, Down) > 6.0) bDragging = true;
		if (bTracing)
		{
			if (Mouse != Last) TraceOver(B, Last, Mouse);
		}
		else if (ASliceBlockActor* Held = Carrying.Get())
		{
			FVector Origin, Direction;   // the piece follows the mouse, as far from the eye as it was taken hold of
			if (bDragging && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) Held->DragTo(Origin, Direction);
		}
		else if (bDragging)
		{
			Turn(Mouse.X - Last.X, Mouse.Y - Last.Y);
		}
		Last = Mouse;
	}
	if (Carrying.IsValid() && !IsInputKeyDown(EKeys::LeftMouseButton)) StopCarrying();
	if (WasInputKeyJustPressed(EKeys::RightMouseButton)) Turned = Mouse;
	if (IsInputKeyDown(EKeys::RightMouseButton) && !bTracing)   // the right button turns the view with any tool
	{
		Turn(Mouse.X - Turned.X, Mouse.Y - Turned.Y);
		Turned = Mouse;
	}
	if (WasInputKeyJustReleased(EKeys::LeftMouseButton) && Sliding >= 0)
	{
		KeepMouseSpeed();   // and no button under where the mouse was let go
		Sliding = -1;
	}
	else if (WasInputKeyJustReleased(EKeys::LeftMouseButton) && bTracing)
	{
		B.EndTrace();
		bTracing = false;
		Trace.Reset();
	}
	else if (WasInputKeyJustReleased(EKeys::LeftMouseButton) && !bDragging)
	{
		if (bOnMenu)
		{
			if (Hud) Run(Hud->CommandAt(Mouse));
		}
		else if (bWalking)
		{
			SetMenuOpen(false);   // a click beside the menu goes back to the game
		}
		else
		{
			FVector Origin, Direction;
			if (DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) B.UseTool(Tool, Origin, Direction);
		}
	}
	if (!bOverMenu && !bWalking && WasInputKeyJustPressed(EKeys::MouseScrollUp)) Distance = FMath::Max(50.0, Distance * 0.9);
	if (!bOverMenu && !bWalking && WasInputKeyJustPressed(EKeys::MouseScrollDown)) Distance = FMath::Min(20000.0, Distance / 0.9);

	FVector Origin, Direction;   // light up the piece under the mouse
	if (bOverMenu || bWalking) B.SetHighlight(-1);
	else if (!B.IsBusy() && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) B.SetHighlight(B.PickPiece(Origin, Direction));
}

// ---- the menu --------------------------------------------------------------------------------------------

ESliceDemoCommand ASliceDemoHUD::CommandAt(const FVector2D& Point) const
{
	for (const FButton& B : Buttons) if (B.Box.IsInside(Point)) return B.Command;
	return ESliceDemoCommand::None;
}

int32 ASliceDemoHUD::SliderAt(const FVector2D& Point) const
{
	for (int32 I = 0; I < Sliders.Num(); ++I) if (Sliders[I].Box.IsInside(Point)) return I;
	return -1;
}

bool ASliceDemoHUD::GetSliderTrack(int32 Slider, FVector2D& OutFrom, FVector2D& OutTo) const
{
	if (!Sliders.IsValidIndex(Slider)) return false;
	const double Mid = Sliders[Slider].Box.GetCenter().Y;
	OutFrom = FVector2D(Sliders[Slider].From, Mid);
	OutTo = FVector2D(Sliders[Slider].To, Mid);
	return true;
}

double ASliceDemoHUD::SliderShare(int32 Slider, double X) const
{
	if (!Sliders.IsValidIndex(Slider) || Sliders[Slider].To <= Sliders[Slider].From) return 0.5;
	return FMath::Clamp((X - Sliders[Slider].From) / (Sliders[Slider].To - Sliders[Slider].From), 0.0, 1.0);
}

void ASliceDemoHUD::DrawHUD()
{
	Super::DrawHUD();
	Buttons.Reset();
	Sliders.Reset();
	Panel = FBox2D(ForceInit);
	ASliceDemoController* PC = Cast<ASliceDemoController>(GetOwningPlayerController());
	ASliceBlockActor* B = PC ? PC->FindBlock() : nullptr;
	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
	if (!Canvas || !PC || !B || !Font) return;

	// Sizes follow the height of the view; the font is scaled to fit a row.
	const float S = FMath::Clamp(Canvas->ClipY / 900.0f, 0.5f, 2.0f);   // the whole menu is up to about 870 of these 900 tall
	const float Pad = 12.0f * S, Gap = 6.0f * S, Width = 340.0f * S, Row = 28.0f * S, Line = 22.0f * S;
	float Tw = 0.0f, Th = 0.0f;
	GetTextSize(TEXT("Ag"), Tw, Th, Font, 1.0f);
	const float Ts = Th > 0.0f ? 0.6f * Row / Th : 1.0f;
	const float X0 = Canvas->ClipX - Width - 16.0f * S, Y0 = 16.0f * S, Inner = Width - 2.0f * Pad;
	FVector2D Mouse;
	PC->GetMousePosition(Mouse.X, Mouse.Y);

	const FLinearColor Back(0.015f, 0.015f, 0.015f, 0.78f), Ink(0.93f, 0.93f, 0.93f), Faint(0.62f, 0.62f, 0.62f);
	const FLinearColor Chosen(0.93f, 0.93f, 0.93f, 0.95f), ChosenInk(0.03f, 0.03f, 0.03f), Plain(0.2f, 0.2f, 0.2f, 0.95f), Over(0.33f, 0.33f, 0.33f, 0.95f);

	// The line being traced, in white with a dark edge so it shows on any stone.  Its points are kept in the
	// world, so on foot it stays on the stone while the head turns.
	const TArray<ASliceDemoController::FTraceMark>& Drawn = PC->GetTrace();
	TArray<FVector2D> Seen;
	TArray<bool> bSeen;
	Seen.SetNum(Drawn.Num());
	bSeen.SetNum(Drawn.Num());
	for (int32 I = 0; I < Drawn.Num(); ++I) bSeen[I] = PC->ProjectWorldLocationToScreen(Drawn[I].At, Seen[I], false);
	for (int32 Pass = 0; Pass < 2; ++Pass)
	{
		for (int32 I = 1; I < Drawn.Num(); ++I)
		{
			if (!Drawn[I].bJoined || !bSeen[I - 1] || !bSeen[I]) continue;
			DrawLine((float)Seen[I - 1].X, (float)Seen[I - 1].Y, (float)Seen[I].X, (float)Seen[I].Y,
				Pass ? FLinearColor::White : FLinearColor::Black, (Pass ? 2.0f : 5.0f) * S);
		}
	}

	const ESliceDemoTool Tool = PC->Tool;
	const int32 Pieces = B->NumPieces(), Picked = B->GetPicked(), Under = B->GetHighlight();
	const double Power = B->Power;
	const bool bOnFoot = PC->IsWalking(), bLook = PC->IsLooking();
	auto Share = [B](int32 Id)
	{
		const float P = B->PieceShare(Id);
		return P < 0.01f ? FString(TEXT("a chip, under 1% of the block")) : FString::Printf(TEXT("about %.0f%% of the block"), 100.0f * P);
	};
	auto Centred = [&](const FString& Text, const FLinearColor& Color, float Cx, float Cy, float Scale)
	{
		float W = 0.0f, H = 0.0f;
		GetTextSize(Text, W, H, Font, Scale);
		DrawText(Text, Color, Cx - 0.5f * W, Cy - 0.5f * H, Font, Scale);
	};

	// What the person on foot carries, along the bottom, with a white frame around what is in hand.
	auto Hotbar = [&]()
	{
		const float Box = 64.0f * S, G = 4.0f * S, Frame = 3.0f * S, Wide = NumSlots * Box + (NumSlots - 1) * G;
		const float Hx = FMath::RoundToFloat(0.5f * (Canvas->ClipX - Wide)), Hy = FMath::RoundToFloat(Canvas->ClipY - Box - 16.0f * S);
		DrawRect(Back, Hx - G, Hy - G, Wide + 2.0f * G, Box + 2.0f * G);
		const int32 Now = SlotOf(Tool, Power);
		for (int32 I = 0; I < NumSlots; ++I)
		{
			const float X = Hx + I * (Box + G);
			const bool bNow = I == Now;
			if (bNow) DrawRect(FLinearColor::White, X - G * 0.5f, Hy - G * 0.5f, Box + G, Box + G);
			DrawRect(bNow ? FLinearColor(0.07f, 0.07f, 0.07f, 1.0f) : Plain, X + (bNow ? Frame - G * 0.5f : 0.0f), Hy + (bNow ? Frame - G * 0.5f : 0.0f),
				Box - (bNow ? 2.0f * Frame - G : 0.0f), Box - (bNow ? 2.0f * Frame - G : 0.0f));
			DrawText(FString::FromInt(I + 1), bNow ? Ink : Faint, X + 6.0f * S, Hy + 4.0f * S, Font, 0.7f * Ts);
			float W = 0.0f, H = 0.0f;
			GetTextSize(Slots[I].Name, W, H, Font, Ts);
			const float Fit = Ts * FMath::Min(0.85f, (Box - 12.0f * S) / FMath::Max(W, 1.0f));
			const bool bDetail = Slots[I].Detail[0] != 0;
			Centred(Slots[I].Name, bNow ? Ink : FLinearColor(0.82f, 0.82f, 0.82f), X + 0.5f * Box, Hy + (bDetail ? 0.5f : 0.57f) * Box, Fit);
			if (bDetail) Centred(Slots[I].Detail, Faint, X + 0.5f * Box, Hy + 0.77f * Box, 0.68f * Ts);
		}
	};

	// The last news, broken into lines that fit: along the bottom, or at the top where the bottom is taken.
	auto News = [&](bool bTop)
	{
		const FString Said = B->GetStatus();
		if (Said.IsEmpty()) return;
		const float Most = FMath::Min(Canvas->ClipX - 48.0f * S, 900.0f * S);
		TArray<FString> Words, Lines;
		Said.ParseIntoArrayWS(Words);
		FString Current;
		for (const FString& Word : Words)
		{
			const FString Next = Current.IsEmpty() ? Word : Current + TEXT(" ") + Word;
			float W = 0.0f, H = 0.0f;
			GetTextSize(Next, W, H, Font, Ts);
			if (W > Most - 2.0f * Pad && !Current.IsEmpty()) { Lines.Add(Current); Current = Word; }
			else Current = Next;
		}
		if (!Current.IsEmpty()) Lines.Add(Current);
		float Widest = 0.0f;
		for (const FString& L : Lines) { float W = 0.0f, H = 0.0f; GetTextSize(L, W, H, Font, Ts); Widest = FMath::Max(Widest, W); }
		const float Bh = Lines.Num() * Line + 2.0f * Pad * 0.6f, Bx = 16.0f * S, By = bTop ? 16.0f * S : Canvas->ClipY - Bh - 16.0f * S;
		DrawRect(Back, Bx, By, Widest + 2.0f * Pad, Bh);
		for (int32 I = 0; I < Lines.Num(); ++I) DrawText(Lines[I], Ink, Bx + Pad, By + Pad * 0.6f + I * Line + 0.5f * (Line - Th * Ts), Font, Ts);
	};

	if (bLook)
	{
		// On foot the screen is the view: a crosshair in its middle, where the tools work, what is carried along
		// the bottom, the news, and the keys in the corner.  The crosshair is white with a dark edge, so it shows
		// on light stone and on dark.
		const float Cx = FMath::RoundToFloat(0.5f * Canvas->ClipX), Cy = FMath::RoundToFloat(0.5f * Canvas->ClipY);
		const float Arm = FMath::RoundToFloat(10.0f * S), Half = FMath::Max(1.0f, FMath::RoundToFloat(S)), Edge = FMath::Max(1.0f, FMath::RoundToFloat(S));
		const FLinearColor Dark(0.0f, 0.0f, 0.0f, 0.85f);
		DrawRect(Dark, Cx - Arm - Edge, Cy - Half - Edge, 2.0f * (Arm + Edge), 2.0f * (Half + Edge));
		DrawRect(Dark, Cx - Half - Edge, Cy - Arm - Edge, 2.0f * (Half + Edge), 2.0f * (Arm + Edge));
		DrawRect(FLinearColor::White, Cx - Arm, Cy - Half, 2.0f * Arm, 2.0f * Half);
		DrawRect(FLinearColor::White, Cx - Half, Cy - Arm, 2.0f * Half, 2.0f * Arm);
		if (Under >= 0 && Pieces > 1) Centred(FString::Printf(TEXT("Piece %d, %s"), Under, *Share(Under)), Ink, Cx, Cy + Arm + 16.0f * S, 0.8f * Ts);

		Hotbar();
		News(true);
		const FString Keys[] = { TEXT("Left click uses what you hold. Right click picks a piece."), TEXT("1 to 9 or the wheel: what you hold."),
			TEXT("Pick (8), held on a piece, carries it."),
			TEXT("E: menu.  Tab: view from outside.  Z: undo."),
			FString::Printf(TEXT("%.0f frames a second, %s graphics."), PC->GetFramesPerSecond(), PC->IsFastGraphics() ? TEXT("fast") : TEXT("full")) };
		const float Small = 0.85f * Ts;
		float Widest = 0.0f;
		for (const FString& K : Keys) { float W = 0.0f, H = 0.0f; GetTextSize(K, W, H, Font, Small); Widest = FMath::Max(Widest, W); }
		const float Kw = Widest + 2.0f * Pad, Kx = Canvas->ClipX - Kw - 16.0f * S;
		DrawRect(Back, Kx, Y0, Kw, UE_ARRAY_COUNT(Keys) * Line + 1.2f * Pad);
		for (int32 I = 0; I < UE_ARRAY_COUNT(Keys); ++I) DrawText(Keys[I], Faint, Kx + Pad, Y0 + 0.6f * Pad + I * Line + 0.5f * (Line - Th * Small), Font, Small);
		return;
	}

	struct FLabelDraw { FString Text; FLinearColor Color; float X, Y; };
	struct FButtonDraw { FBox2D Box; FString Text; bool bChosen, bEnabled; ESliceDemoCommand Command; };
	TArray<FLabelDraw> Texts;
	TArray<FButtonDraw> Boxes;
	float Y = Y0 + Pad;
	auto Label = [&](const FString& Text, const FLinearColor& Color)
	{
		Texts.Add({ Text, Color, X0 + Pad, Y + 0.5f * (Line - Th * Ts) });
		Y += Line;
	};
	struct FSliderDraw { FString Text, Value; float Y; double Share; };
	TArray<FSliderDraw> Bars;
	auto Slider = [&](const FString& Text, double Speed)
	{
		Bars.Add({ Text, FString::Printf(TEXT("%.0f%%"), 100.0 * Speed), Y, ShareOfSpeed(Speed) });
		Y += Row + Gap;
	};
	struct FChoice { const TCHAR* Text; ESliceDemoCommand Command; bool bChosen; bool bEnabled; };
	auto Choices = [&](std::initializer_list<FChoice> List)
	{
		const int32 N = (int32)List.size();
		const float W = (Inner - (N - 1) * Gap) / N;
		float X = X0 + Pad;
		for (const FChoice& C : List)
		{
			Boxes.Add({ FBox2D(FVector2D(X, Y), FVector2D(X + W, Y + Row)), C.Text, C.bChosen, C.bEnabled, C.Command });
			X += W + Gap;
		}
		Y += Row + Gap;
	};

	const bool bSeveral = PC->NumStones() > 1;
	Label(FString::Printf(TEXT("%s%s, %d %s"), *B->GetBlockLabel(), !bSeveral ? TEXT("") : (B->IsStatue() ? TEXT(": the statue") : TEXT(": the block")),
		Pieces, Pieces == 1 ? TEXT("piece") : TEXT("pieces")), Ink);
	if (bSeveral) Label(bOnFoot ? TEXT("Look at a stone to work on it.") : TEXT("Click a stone to work on it."), Faint);
	Y += Gap;
	Label(TEXT("Tool"), Faint);   // on foot the keys are those of what the person carries
	Choices({ { bOnFoot ? TEXT("Hammer (1 to 4)") : TEXT("Hammer (H)"), ESliceDemoCommand::Hammer, Tool == ESliceDemoTool::Hammer, true },
		{ bOnFoot ? TEXT("Chisel (5)") : TEXT("Chisel (C)"), ESliceDemoCommand::Chisel, Tool == ESliceDemoTool::Chisel, true } });
	Choices({ { bOnFoot ? TEXT("Saw (6)") : TEXT("Saw (S)"), ESliceDemoCommand::Saw, Tool == ESliceDemoTool::Saw, true },
		{ bOnFoot ? TEXT("Trace a line (7)") : TEXT("Trace a line (T)"), ESliceDemoCommand::Trace, Tool == ESliceDemoTool::Trace, true } });
	Choices({ { bOnFoot ? TEXT("Pick a piece (8)") : TEXT("Pick a piece (V)"), ESliceDemoCommand::Pick, Tool == ESliceDemoTool::Pick, true } });
	Label(TEXT("Start from (B)"), Faint);
	Choices({ { TEXT("A block"), ESliceDemoCommand::Block, !B->IsStatue(), true },
		{ TEXT("A statue"), ESliceDemoCommand::Statue, B->IsStatue(), B->HasStatue() } });
	Label(TEXT("View (Tab)"), Faint);
	Choices({ { TEXT("From outside"), ESliceDemoCommand::Orbit, !bOnFoot, true },
		{ TEXT("On foot"), ESliceDemoCommand::Walk, bOnFoot, true } });
	Label(bOnFoot ? TEXT("How hard") : TEXT("How hard (1, 2, 3, 4)"), Faint);
	Choices({ { TEXT("Tap"), ESliceDemoCommand::Tap, Power < 0.7, true },
		{ TEXT("Light"), ESliceDemoCommand::Light, Power >= 0.7 && Power < 1.15, true },
		{ TEXT("Medium"), ESliceDemoCommand::Medium, Power >= 1.15 && Power < 1.95, true },
		{ TEXT("Hard"), ESliceDemoCommand::Hard, Power >= 1.95, true } });
	Label(TEXT("Gravity (G)"), Faint);
	Choices({ { TEXT("On: pieces fall"), ESliceDemoCommand::Gravity, B->bPhysics, !B->bPhysics },
		{ TEXT("Off: they hold still"), ESliceDemoCommand::Gravity, !B->bPhysics, B->bPhysics } });
	if (!B->bPhysics)
	{
		Label(TEXT("Pieces (O)"), Faint);
		const bool bApart = B->Open > 0.0;
		Choices({ { TEXT("Apart"), ESliceDemoCommand::Open, bApart, !bApart }, { TEXT("Together"), ESliceDemoCommand::Open, !bApart, bApart } });
	}
	Label(TEXT("Chisel chips (K)"), Faint);
	const bool bChipsGo = B->bChipsDeleteThemselves;
	Choices({ { TEXT("Delete themselves"), ESliceDemoCommand::Chips, bChipsGo, !bChipsGo },
		{ TEXT("Stay"), ESliceDemoCommand::Chips, !bChipsGo, bChipsGo } });
	Label(TEXT("Picked piece"), Faint);
	Label(Picked >= 0 ? FString::Printf(TEXT("Piece %d, %s"), Picked, *Share(Picked))
		: FString(bOnFoot ? TEXT("None. Right click a piece to pick it.") : TEXT("None. Choose Pick a piece, then click one.")), Ink);
	const bool bCanDelete = (Picked >= 0 || Under >= 0) && Pieces > 1;
	Choices({ { TEXT("Delete it (X)"), ESliceDemoCommand::Delete, false, bCanDelete },
		{ B->IsFocused() ? TEXT("Show all (F)") : TEXT("Zoom in on it (F)"), ESliceDemoCommand::Zoom, false, B->IsFocused() || Picked >= 0 } });
	if (!bOnFoot) Label(Under >= 0 ? FString::Printf(TEXT("Under the mouse: piece %d, %s"), Under, *Share(Under)) : FString(TEXT("Under the mouse: nothing")), Faint);
	Label(TEXT("Mouse speed"), Faint);
	Slider(TEXT("Left and right"), PC->MouseSpeedX);
	Slider(TEXT("Up and down"), PC->MouseSpeedY);
	Label(FString::Printf(TEXT("Graphics: %.0f frames a second"), PC->GetFramesPerSecond()), Faint);
	const bool bFast = PC->IsFastGraphics();
	Choices({ { TEXT("Fast"), ESliceDemoCommand::Fast, bFast, !bFast }, { TEXT("Full"), ESliceDemoCommand::Full, !bFast, bFast } });
	Choices({ { TEXT("Undo (Z)"), ESliceDemoCommand::Undo, false, true }, { TEXT("New block (R)"), ESliceDemoCommand::NewBlock, false, true } });
	if (bOnFoot)
	{
		Label(TEXT("W A S D walk, Space jumps, Ctrl runs, Shift sneaks."), Faint);
		Label(TEXT("E, or a click beside this menu, goes back."), Faint);
	}
	else if (Tool == ESliceDemoTool::Trace)
	{
		Label(TEXT("Drag on the block to draw a line."), Faint);
		Label(TEXT("Drag beside it, or with the right button, to turn."), Faint);
	}
	else
	{
		Label(TEXT("Drag to turn, wheel to come closer."), Faint);
		if (PC->Tool == ESliceDemoTool::Pick) Label(TEXT("Pick: drag a piece to carry it."), Faint);
	}
	Y += Pad - Gap;

	Panel = FBox2D(FVector2D(X0, Y0), FVector2D(X0 + Width, Y));
	DrawRect(Back, X0, Y0, Width, Y - Y0);
	for (const FButtonDraw& Box : Boxes)
	{
		const bool bOver = Box.bEnabled && Box.Box.IsInside(Mouse);
		const float Bx = (float)Box.Box.Min.X, By = (float)Box.Box.Min.Y, Bw = (float)Box.Box.GetSize().X, Bh = (float)Box.Box.GetSize().Y;
		DrawRect(Box.bChosen ? Chosen : (bOver ? Over : Plain), Bx, By, Bw, Bh);
		float W = 0.0f, H = 0.0f;
		GetTextSize(Box.Text, W, H, Font, Ts);
		const FLinearColor Color = Box.bChosen ? ChosenInk : (Box.bEnabled ? Ink : Faint);
		DrawText(Box.Text, Color, Bx + 0.5f * (Bw - W), By + 0.5f * (Bh - H), Font, Ts);
		if (Box.bEnabled && !Box.bChosen) Buttons.Add({ Box.Box, Box.Command });
	}
	for (const FLabelDraw& T : Texts) DrawText(T.Text, T.Color, T.X, T.Y, Font, Ts);
	// A slider: its name, a track with a mark at the usual speed, a knob, and the speed in per cent.
	const float From = X0 + Pad + 0.46f * Inner, To = X0 + Pad + 0.82f * Inner, KnobW = 10.0f * S, KnobH = 0.72f * Row;
	for (const FSliderDraw& Bar : Bars)
	{
		const float Mid = Bar.Y + 0.5f * Row, Thick = FMath::Max(2.0f, 4.0f * S), TextY = Bar.Y + 0.5f * (Row - Th * Ts);
		const FBox2D Hold(FVector2D(From - KnobW, Bar.Y), FVector2D(To + KnobW, Bar.Y + Row));
		DrawText(Bar.Text, Ink, X0 + Pad, TextY, Font, Ts);
		DrawRect(Plain, From, Mid - 0.5f * Thick, To - From, Thick);
		DrawRect(Faint, 0.5f * (From + To) - 0.5f * FMath::Max(1.0f, S), Mid - 0.3f * Row, FMath::Max(1.0f, S), 0.6f * Row);
		DrawRect(Hold.IsInside(Mouse) ? FLinearColor::White : Chosen, FMath::Lerp(From, To, (float)Bar.Share) - 0.5f * KnobW, Mid - 0.5f * KnobH, KnobW, KnobH);
		DrawText(Bar.Value, Ink, To + KnobW + 4.0f * S, TextY, Font, Ts);
		Sliders.Add({ Hold, From, To });
	}

	if (bOnFoot) Hotbar();
	News(bOnFoot);
}

ASliceDemoGameMode::ASliceDemoGameMode()
{
	DefaultPawnClass = ASliceDemoPawn::StaticClass();
	PlayerControllerClass = ASliceDemoController::StaticClass();
	HUDClass = ASliceDemoHUD::StaticClass();
}
