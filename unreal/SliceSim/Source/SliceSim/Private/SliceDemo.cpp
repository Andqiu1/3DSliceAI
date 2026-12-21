#include "SliceDemo.h"
#include "Camera/CameraComponent.h"
#include "Components/CapsuleComponent.h"
#include "Engine/World.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "EngineUtils.h"
#include "GameFramework/SpringArmComponent.h"
#include "InputCoreTypes.h"
#include "Framework/Application/SlateApplication.h"
#include "GenericPlatform/ICursor.h"
#include "HAL/PlatformApplicationMisc.h"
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
}

// ---- the controller --------------------------------------------------------------------------------------

namespace
{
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
	UseCrosshair(false);
	Super::EndPlay(EndPlayReason);
}

ASliceBlockActor* ASliceDemoController::FindBlock()
{
	if (!Block.IsValid() && GetWorld())
	{
		if (TActorIterator<ASliceBlockActor> It(GetWorld()); It) { Block = *It; }
	}
	return Block.Get();
}

void ASliceDemoController::BeginPlay()
{
	Super::BeginPlay();
	FInputModeGameAndUI Mode;
	Mode.SetHideCursorDuringCapture(false);
	SetInputMode(Mode);
	UseCrosshair(true);
	if (ASliceBlockActor* B = FindBlock())
	{
		B->bPrintStatus = false;   // the menu shows it
		Distance = 3.2 * FMath::Max(100.0, B->GetBlockExtent().Size());
	}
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

// On foot: the person is put down beside the block, on the side the view was on, standing on whatever is under
// there, and looks at the block.  Going back to the view from outside leaves them where they stand.
void ASliceDemoController::SetWalking(bool bOn)
{
	ASliceBlockActor* B = FindBlock();
	UWorld* World = GetWorld();
	if (!B || !World || bOn == bWalking) return;
	if (!bOn)
	{
		bWalking = false;
		if (Orbit.IsValid()) Possess(Orbit.Get());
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
}

// A drag of the mouse turns the view: around the block from outside, and the head on foot.
void ASliceDemoController::Turn(double Dx, double Dy)
{
	if (!bWalking)
	{
		Yaw += 0.3 * Dx;
		Pitch = FMath::Clamp(Pitch - 0.3 * Dy, -85.0, 85.0);
		return;
	}
	FRotator Look = GetControlRotation();
	Look.Yaw += 0.25 * Dx;
	Look.Pitch = FMath::Clamp(FRotator::NormalizeAxis(Look.Pitch) - 0.25 * Dy, -85.0, 85.0);
	SetControlRotation(Look);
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
	const FRotator Facing(0.0, GetControlRotation().Yaw, 0.0);
	const float Ahead = (IsInputKeyDown(EKeys::W) ? 1.0f : 0.0f) - (IsInputKeyDown(EKeys::S) ? 1.0f : 0.0f);
	const float Aside = (IsInputKeyDown(EKeys::D) ? 1.0f : 0.0f) - (IsInputKeyDown(EKeys::A) ? 1.0f : 0.0f);
	if (Ahead != 0.0f) Me->AddMovementInput(Facing.Vector(), Ahead);
	if (Aside != 0.0f) Me->AddMovementInput(FRotationMatrix(Facing).GetUnitAxis(EAxis::Y), Aside);
	Me->GetCharacterMovement()->MaxWalkSpeed = IsInputKeyDown(EKeys::LeftShift) ? 520.0f : 280.0f;
	if (WasInputKeyJustPressed(EKeys::SpaceBar)) Me->Jump();
	if (WasInputKeyJustReleased(EKeys::SpaceBar)) Me->StopJumping();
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
				Walker->Destroy();
				Walker.Reset();
				bWalking = false;
				SetWalking(true);
			}
		}
		break;
	case ESliceDemoCommand::Orbit: SetWalking(false); break;
	case ESliceDemoCommand::Walk: SetWalking(true); break;
	case ESliceDemoCommand::Tap: B->Power = 0.5; break;   // plain stone holds under it; a scored line splits
	case ESliceDemoCommand::Light: B->Power = 0.8; break;
	case ESliceDemoCommand::Medium: B->Power = 1.5; break;
	case ESliceDemoCommand::Hard: B->Power = 2.4; break;
	case ESliceDemoCommand::Gravity: B->SetPhysics(!B->bPhysics); break;
	case ESliceDemoCommand::Chips: B->bChipsDeleteThemselves = !B->bChipsDeleteThemselves; break;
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
	case ESliceDemoCommand::Undo: B->UndoLast(); break;
	case ESliceDemoCommand::NewBlock: B->ResetBlock(); Reframe(); break;
	default: break;
	}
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
		if (DeprojectScreenPositionToWorld(At.X, At.Y, Origin, Direction) && B.TraceTo(Origin, Direction))
		{
			Trace.Add({ At, Trace.Num() > 0 && !bTraceGap });
			bTraceGap = false;
		}
		else
		{
			bTraceGap = true;   // off the block: the line breaks off here
		}
	}
}

void ASliceDemoController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);
	ASliceBlockActor* B = FindBlock();
	if (!B) return;
	FVector2D Mouse;
	GetMousePosition(Mouse.X, Mouse.Y);
	const ASliceDemoHUD* Hud = Cast<ASliceDemoHUD>(GetHUD());
	const bool bOverMenu = Hud && Hud->IsOnMenu(Mouse);

	const struct { FKey Key; ESliceDemoCommand Command; } Keys[] = {
		{ EKeys::H, ESliceDemoCommand::Hammer }, { EKeys::C, ESliceDemoCommand::Chisel }, { EKeys::S, ESliceDemoCommand::Saw },
		{ EKeys::V, ESliceDemoCommand::Pick }, { EKeys::T, ESliceDemoCommand::Trace }, { EKeys::One, ESliceDemoCommand::Tap },
		{ EKeys::Two, ESliceDemoCommand::Light }, { EKeys::Three, ESliceDemoCommand::Medium }, { EKeys::Four, ESliceDemoCommand::Hard },
		{ EKeys::G, ESliceDemoCommand::Gravity }, { EKeys::O, ESliceDemoCommand::Open },
		{ EKeys::K, ESliceDemoCommand::Chips }, { EKeys::X, ESliceDemoCommand::Delete }, { EKeys::Delete, ESliceDemoCommand::Delete }, { EKeys::BackSpace, ESliceDemoCommand::Delete },
		{ EKeys::F, ESliceDemoCommand::Zoom }, { EKeys::Z, ESliceDemoCommand::Undo }, { EKeys::R, ESliceDemoCommand::NewBlock } };
	for (const auto& K : Keys)
	{
		if (bWalking && K.Key == EKeys::S) continue;   // on foot S walks backwards, and the saw is on Q
		if (WasInputKeyJustPressed(K.Key)) Run(K.Command);
	}
	if (bWalking && WasInputKeyJustPressed(EKeys::Q)) Run(ESliceDemoCommand::Saw);
	if (WasInputKeyJustPressed(EKeys::Tab)) SetWalking(!bWalking);
	if (WasInputKeyJustPressed(EKeys::B)) Run(B->IsStatue() ? ESliceDemoCommand::Block : ESliceDemoCommand::Statue);
	if (bWalking) Walk();

	if (WasInputKeyJustPressed(EKeys::LeftMouseButton))
	{
		Down = Last = Mouse;
		bDragging = false;
		bOnMenu = bOverMenu;
		// With the trace tool a drag that starts on the block draws a line over it.  One that starts beside the
		// block turns the view, as with every other tool.
		FVector Origin, Direction;
		bTracing = Tool == ESliceDemoTool::Trace && !bOnMenu && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)
			&& B->PickPiece(Origin, Direction) >= 0;
		Trace.Reset();
		bTraceGap = false;
		if (bTracing)
		{
			B->BeginTrace();
			TraceOver(*B, Mouse, Mouse);
		}
	}
	if (IsInputKeyDown(EKeys::LeftMouseButton) && !bOnMenu)
	{
		if (FVector2D::Distance(Mouse, Down) > 6.0) bDragging = true;
		if (bTracing)
		{
			if (Mouse != Last) TraceOver(*B, Last, Mouse);
		}
		else if (bDragging)
		{
			Turn(Mouse.X - Last.X, Mouse.Y - Last.Y);
		}
		Last = Mouse;
	}
	if (WasInputKeyJustPressed(EKeys::RightMouseButton)) Turned = Mouse;
	if (IsInputKeyDown(EKeys::RightMouseButton) && !bTracing)   // the right button turns the view with any tool
	{
		Turn(Mouse.X - Turned.X, Mouse.Y - Turned.Y);
		Turned = Mouse;
	}
	if (WasInputKeyJustReleased(EKeys::LeftMouseButton) && bTracing)
	{
		B->EndTrace();
		bTracing = false;
		Trace.Reset();
	}
	else if (WasInputKeyJustReleased(EKeys::LeftMouseButton) && !bDragging)
	{
		if (bOnMenu)
		{
			if (Hud) Run(Hud->CommandAt(Mouse));
		}
		else
		{
			FVector Origin, Direction;
			if (DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) B->UseTool(Tool, Origin, Direction);
		}
	}
	if (!bOverMenu && !bWalking && WasInputKeyJustPressed(EKeys::MouseScrollUp)) Distance = FMath::Max(50.0, Distance * 0.9);
	if (!bOverMenu && !bWalking && WasInputKeyJustPressed(EKeys::MouseScrollDown)) Distance = FMath::Min(20000.0, Distance / 0.9);

	FVector Origin, Direction;   // light up the piece under the mouse
	if (bOverMenu) B->SetHighlight(-1);
	else if (!B->IsBusy() && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) B->SetHighlight(B->PickPiece(Origin, Direction));
	Frame(DeltaTime);
}

// ---- the menu --------------------------------------------------------------------------------------------

ESliceDemoCommand ASliceDemoHUD::CommandAt(const FVector2D& Point) const
{
	for (const FButton& B : Buttons) if (B.Box.IsInside(Point)) return B.Command;
	return ESliceDemoCommand::None;
}

void ASliceDemoHUD::DrawHUD()
{
	Super::DrawHUD();
	Buttons.Reset();
	Panel = FBox2D(ForceInit);
	ASliceDemoController* PC = Cast<ASliceDemoController>(GetOwningPlayerController());
	ASliceBlockActor* B = PC ? PC->FindBlock() : nullptr;
	UFont* Font = GEngine ? GEngine->GetMediumFont() : nullptr;
	if (!Canvas || !PC || !B || !Font) return;

	// Sizes follow the height of the view; the font is scaled to fit a row.
	const float S = FMath::Clamp(Canvas->ClipY / 900.0f, 0.8f, 2.0f);
	const float Pad = 12.0f * S, Gap = 6.0f * S, Width = 340.0f * S, Row = 28.0f * S, Line = 22.0f * S;
	float Tw = 0.0f, Th = 0.0f;
	GetTextSize(TEXT("Ag"), Tw, Th, Font, 1.0f);
	const float Ts = Th > 0.0f ? 0.6f * Row / Th : 1.0f;
	const float X0 = Canvas->ClipX - Width - 16.0f * S, Y0 = 16.0f * S, Inner = Width - 2.0f * Pad;
	FVector2D Mouse;
	PC->GetMousePosition(Mouse.X, Mouse.Y);

	const FLinearColor Back(0.015f, 0.015f, 0.015f, 0.78f), Ink(0.93f, 0.93f, 0.93f), Faint(0.62f, 0.62f, 0.62f);
	const FLinearColor Chosen(0.93f, 0.93f, 0.93f, 0.95f), ChosenInk(0.03f, 0.03f, 0.03f), Plain(0.2f, 0.2f, 0.2f, 0.95f), Over(0.33f, 0.33f, 0.33f, 0.95f);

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

	// The line being traced, in white with a dark edge so it shows on any stone.
	const TArray<ASliceDemoController::FTraceMark>& Drawn = PC->GetTrace();
	for (int32 Pass = 0; Pass < 2; ++Pass)
	{
		for (int32 I = 1; I < Drawn.Num(); ++I)
		{
			if (!Drawn[I].bJoined) continue;
			DrawLine((float)Drawn[I - 1].At.X, (float)Drawn[I - 1].At.Y, (float)Drawn[I].At.X, (float)Drawn[I].At.Y,
				Pass ? FLinearColor::White : FLinearColor::Black, (Pass ? 2.0f : 5.0f) * S);
		}
	}

	const ESliceDemoTool Tool = PC->Tool;
	const int32 Pieces = B->NumPieces(), Picked = B->GetPicked(), Under = B->GetHighlight();
	const double Power = B->Power;
	auto Share = [B](int32 Id)
	{
		const float P = B->PieceShare(Id);
		return P < 0.01f ? FString(TEXT("a chip, under 1% of the block")) : FString::Printf(TEXT("about %.0f%% of the block"), 100.0f * P);
	};
	Label(FString::Printf(TEXT("%s, %d %s"), *B->GetBlockLabel(), Pieces, Pieces == 1 ? TEXT("piece") : TEXT("pieces")), Ink);
	Y += Gap;
	Label(TEXT("Tool"), Faint);
	Choices({ { TEXT("Hammer (H)"), ESliceDemoCommand::Hammer, Tool == ESliceDemoTool::Hammer, true },
		{ TEXT("Chisel (C)"), ESliceDemoCommand::Chisel, Tool == ESliceDemoTool::Chisel, true } });
	Choices({ { PC->IsWalking() ? TEXT("Saw (Q)") : TEXT("Saw (S)"), ESliceDemoCommand::Saw, Tool == ESliceDemoTool::Saw, true },
		{ TEXT("Trace a line (T)"), ESliceDemoCommand::Trace, Tool == ESliceDemoTool::Trace, true } });
	Choices({ { TEXT("Pick a piece (V)"), ESliceDemoCommand::Pick, Tool == ESliceDemoTool::Pick, true } });
	Label(TEXT("Start from (B)"), Faint);
	Choices({ { TEXT("A block"), ESliceDemoCommand::Block, !B->IsStatue(), true },
		{ TEXT("A statue"), ESliceDemoCommand::Statue, B->IsStatue(), B->HasStatue() } });
	Label(TEXT("View (Tab)"), Faint);
	Choices({ { TEXT("From outside"), ESliceDemoCommand::Orbit, !PC->IsWalking(), true },
		{ TEXT("On foot"), ESliceDemoCommand::Walk, PC->IsWalking(), true } });
	Label(TEXT("How hard (1, 2, 3, 4)"), Faint);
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
	Label(Picked >= 0 ? FString::Printf(TEXT("Piece %d, %s"), Picked, *Share(Picked)) : FString(TEXT("None. Choose Pick a piece, then click one.")), Ink);
	const bool bCanDelete = (Picked >= 0 || Under >= 0) && Pieces > 1;
	Choices({ { TEXT("Delete it (X)"), ESliceDemoCommand::Delete, false, bCanDelete },
		{ B->IsFocused() ? TEXT("Show all (F)") : TEXT("Zoom in on it (F)"), ESliceDemoCommand::Zoom, false, B->IsFocused() || Picked >= 0 } });
	Label(Under >= 0 ? FString::Printf(TEXT("Under the mouse: piece %d, %s"), Under, *Share(Under)) : FString(TEXT("Under the mouse: nothing")), Faint);
	Y += Gap;
	Choices({ { TEXT("Undo (Z)"), ESliceDemoCommand::Undo, false, true }, { TEXT("New block (R)"), ESliceDemoCommand::NewBlock, false, true } });
	if (PC->IsWalking())
	{
		Label(TEXT("W A S D walk, Space jumps, Shift runs."), Faint);
		Label(Tool == ESliceDemoTool::Trace ? TEXT("Drag on the block to draw, right button to look.")
			: TEXT("Drag, or hold the right button, to look around."), Faint);
	}
	else if (Tool == ESliceDemoTool::Trace)
	{
		Label(TEXT("Drag on the block to draw a line."), Faint);
		Label(TEXT("Drag beside it, or with the right button, to turn."), Faint);
	}
	else
	{
		Label(TEXT("Drag to turn, wheel to come closer."), Faint);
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

	// The last news, along the bottom, broken into lines that fit.
	const FString News = B->GetStatus();
	if (News.IsEmpty()) return;
	const float Most = FMath::Min(Canvas->ClipX - 48.0f * S, 900.0f * S);
	TArray<FString> Words, Lines;
	News.ParseIntoArrayWS(Words);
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
	const float Bh = Lines.Num() * Line + 2.0f * Pad * 0.6f, Bx = 16.0f * S, By = Canvas->ClipY - Bh - 16.0f * S;
	DrawRect(Back, Bx, By, Widest + 2.0f * Pad, Bh);
	for (int32 I = 0; I < Lines.Num(); ++I) DrawText(Lines[I], Ink, Bx + Pad, By + Pad * 0.6f + I * Line + 0.5f * (Line - Th * Ts), Font, Ts);
}

ASliceDemoGameMode::ASliceDemoGameMode()
{
	DefaultPawnClass = ASliceDemoPawn::StaticClass();
	PlayerControllerClass = ASliceDemoController::StaticClass();
	HUDClass = ASliceDemoHUD::StaticClass();
}
