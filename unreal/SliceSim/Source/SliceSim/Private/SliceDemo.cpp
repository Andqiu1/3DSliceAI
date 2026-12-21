#include "SliceDemo.h"
#include "Camera/CameraComponent.h"
#include "Engine/Engine.h"
#include "EngineUtils.h"
#include "GameFramework/SpringArmComponent.h"
#include "InputCoreTypes.h"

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

ASliceDemoController::ASliceDemoController()
{
	bShowMouseCursor = true;
	bEnableClickEvents = false;
	DefaultMouseCursor = EMouseCursor::Crosshairs;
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
	if (ASliceBlockActor* B = FindBlock()) Distance = 3.2 * FMath::Max(100.0, B->GetBlockExtent().Size());
	Frame();
}

void ASliceDemoController::Frame()
{
	ASliceDemoPawn* Me = Cast<ASliceDemoPawn>(GetPawn());
	ASliceBlockActor* B = FindBlock();
	if (!Me || !B) return;
	Me->SetActorLocation(B->GetActorLocation());
	Me->Arm->TargetArmLength = Distance;
	Me->Arm->SetWorldRotation(FRotator(Pitch, Yaw, 0.0));
}

void ASliceDemoController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);
	ASliceBlockActor* B = FindBlock();
	if (!B) return;
	FVector2D Mouse;
	GetMousePosition(Mouse.X, Mouse.Y);

	const struct { FKey Key; ESliceDemoTool Tool; const TCHAR* Name; } Tools[] = {
		{ EKeys::H, ESliceDemoTool::Hammer, TEXT("Hammer: a blow that can split the piece") },
		{ EKeys::C, ESliceDemoTool::Chisel, TEXT("Chisel: takes a chip off where you click") },
		{ EKeys::S, ESliceDemoTool::Saw, TEXT("Saw: a flat cut through the piece you click") },
		{ EKeys::X, ESliceDemoTool::Delete, TEXT("Delete: takes away the piece you click") } };
	for (const auto& T : Tools)
	{
		if (WasInputKeyJustPressed(T.Key)) { Tool = T.Tool; if (GEngine) GEngine->AddOnScreenDebugMessage(7302, 3.0f, FColor::Cyan, T.Name); }
	}
	if (WasInputKeyJustPressed(EKeys::Z)) B->UndoLast();
	if (WasInputKeyJustPressed(EKeys::R)) B->ResetBlock();
	if (WasInputKeyJustPressed(EKeys::O)) { bOpen = !bOpen; B->SetOpen(bOpen ? 60.0 : 0.0); }
	if (WasInputKeyJustPressed(EKeys::One)) B->Power = 0.8;
	if (WasInputKeyJustPressed(EKeys::Two)) B->Power = 1.5;
	if (WasInputKeyJustPressed(EKeys::Three)) B->Power = 2.4;

	if (WasInputKeyJustPressed(EKeys::LeftMouseButton)) { Down = Last = Mouse; bDragging = false; }
	if (IsInputKeyDown(EKeys::LeftMouseButton))
	{
		if (FVector2D::Distance(Mouse, Down) > 6.0) bDragging = true;
		if (bDragging)
		{
			Yaw += 0.3 * (Mouse.X - Last.X);
			Pitch = FMath::Clamp(Pitch - 0.3 * (Mouse.Y - Last.Y), -85.0, 85.0);
		}
		Last = Mouse;
	}
	if (WasInputKeyJustReleased(EKeys::LeftMouseButton) && !bDragging)
	{
		FVector Origin, Direction;
		if (DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) B->UseTool(Tool, Origin, Direction);
	}
	if (WasInputKeyJustPressed(EKeys::MouseScrollUp)) Distance = FMath::Max(50.0, Distance * 0.9);
	if (WasInputKeyJustPressed(EKeys::MouseScrollDown)) Distance = FMath::Min(20000.0, Distance / 0.9);

	FVector Origin, Direction;   // light up the piece under the mouse
	if (!B->IsBusy() && DeprojectScreenPositionToWorld(Mouse.X, Mouse.Y, Origin, Direction)) B->SetHighlight(B->PickPiece(Origin, Direction));
	Frame();
}

ASliceDemoGameMode::ASliceDemoGameMode()
{
	DefaultPawnClass = ASliceDemoPawn::StaticClass();
	PlayerControllerClass = ASliceDemoController::StaticClass();
}
