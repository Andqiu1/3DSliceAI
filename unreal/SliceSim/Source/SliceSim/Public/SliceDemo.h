// A small way to try the sim in Play: a camera that orbits the block, the browser demo's tools, and a menu in the
// corner that shows what is chosen and can be clicked.
//   left click  use the tool, or a button of the menu     left drag  turn around the block     wheel  closer or further
//   right drag  turn around the block, with any tool
//   H hammer   C chisel   S saw   V pick a piece   X or Delete  delete the picked piece (or the one under the mouse)
//   T trace: a left drag that starts on the block draws a line over it, which is scored into the stone
//   F zoom in on the picked piece, or show them all again   Z undo   R new block   G gravity on or off
//   O open or close (without gravity)   1 2 3 4 how hard: tap, light, medium, hard
//   B  start from a statue in place of the block, or from the block again
//   Tab  walk around the block on foot, or go back to the view from outside.  On foot: W A S D walk, Space jumps,
//   Shift runs, the right button (or a left drag that starts beside the block) looks around, the tools work at
//   the mouse as they do from outside, and the saw is on Q, since S walks backwards.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Character.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/HUD.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/PlayerController.h"
#include "SliceBlockActor.h"
#include "SliceDemo.generated.h"

class UCameraComponent;
class USpringArmComponent;

/** What a button of the menu does. */
UENUM()
enum class ESliceDemoCommand : uint8
{
	None, Hammer, Chisel, Saw, Pick, Light, Medium, Hard, Gravity, Open, Delete, Zoom, Undo, NewBlock, Chips, Trace, Tap, Orbit, Walk,
	Block, Statue
};

UCLASS()
class SLICESIM_API ASliceDemoPawn : public APawn
{
	GENERATED_BODY()
public:
	ASliceDemoPawn();
	UPROPERTY(VisibleAnywhere, Category = "Slice") TObjectPtr<USpringArmComponent> Arm;
	UPROPERTY(VisibleAnywhere, Category = "Slice") TObjectPtr<UCameraComponent> Camera;
};

/** The person who walks around the block: 1.75 m tall, seen through their own eyes. */
UCLASS()
class SLICESIM_API ASliceDemoWalker : public ACharacter
{
	GENERATED_BODY()
public:
	ASliceDemoWalker();
	/** How tall the person is, in Unreal units (centimetres). */
	static constexpr float Tall = 175.0f;
	UPROPERTY(VisibleAnywhere, Category = "Slice") TObjectPtr<UCameraComponent> Eyes;
};

UCLASS()
class SLICESIM_API ASliceDemoController : public APlayerController
{
	GENERATED_BODY()
public:
	ASliceDemoController();
	virtual void PlayerTick(float DeltaTime) override;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") ESliceDemoTool Tool = ESliceDemoTool::Hammer;

	/** On foot beside the block (W A S D, Space to jump), or back to the view that turns around it. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetWalking(bool bOn);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsWalking() const { return bWalking; }

	ASliceBlockActor* FindBlock();
	void Run(ESliceDemoCommand Command);
	/** A place on the screen the line being traced has passed; bJoined: it runs on from the place before. */
	struct FTraceMark
	{
		FVector2D At = FVector2D::ZeroVector;
		bool bJoined = false;
	};
	/** The line being traced, for the menu to draw. */
	const TArray<FTraceMark>& GetTrace() const { return Trace; }

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
	TWeakObjectPtr<ASliceBlockActor> Block;
	FVector2D Down = FVector2D::ZeroVector, Last = FVector2D::ZeroVector, Turned = FVector2D::ZeroVector;
	bool bDragging = false, bOnMenu = false, bFramed = false, bTracing = false, bTraceGap = false;
	TArray<FTraceMark> Trace;
	void TraceOver(ASliceBlockActor& B, const FVector2D& From, const FVector2D& To);
	bool bWalking = false;
	TWeakObjectPtr<ASliceDemoPawn> Orbit;
	TWeakObjectPtr<ASliceDemoWalker> Walker;
	void Turn(double Dx, double Dy);   // the view, by a drag of the mouse
	void Walk();
	double Yaw = -35.0, Pitch = -25.0, Distance = 600.0;
	FVector Center = FVector::ZeroVector;
	void Frame(float DeltaTime);
	void Reframe();
	void UseCrosshair(bool bOn);
};

/** The menu: the tool, how hard, gravity, the picked piece and what can be done with it, and the last news. */
UCLASS()
class SLICESIM_API ASliceDemoHUD : public AHUD
{
	GENERATED_BODY()
public:
	virtual void DrawHUD() override;
	/** The button at a point of the screen, or None. */
	ESliceDemoCommand CommandAt(const FVector2D& Point) const;
	/** Whether a point of the screen is on the menu, so a click there is not a tool. */
	bool IsOnMenu(const FVector2D& Point) const { return Panel.bIsValid && Panel.IsInside(Point); }

private:
	struct FButton
	{
		FBox2D Box;
		ESliceDemoCommand Command;
	};
	TArray<FButton> Buttons;
	FBox2D Panel = FBox2D(ForceInit);
};

UCLASS()
class SLICESIM_API ASliceDemoGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	ASliceDemoGameMode();
};
