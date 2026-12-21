// A small way to try the sim in Play: a camera that orbits the block, the browser demo's tools, and a menu in the
// corner that shows what is chosen and can be clicked.
//   left click  use the tool, or a button of the menu     left drag  turn around the block     wheel  closer or further
//   H hammer   C chisel   S saw   V pick a piece   X or Delete  delete the picked piece (or the one under the mouse)
//   F zoom in on the picked piece, or show them all again   Z undo   R new block   G gravity on or off
//   O open or close (without gravity)   1 2 3 how hard
#pragma once

#include "CoreMinimal.h"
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
	None, Hammer, Chisel, Saw, Pick, Light, Medium, Hard, Gravity, Open, Delete, Zoom, Undo, NewBlock, Chips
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

UCLASS()
class SLICESIM_API ASliceDemoController : public APlayerController
{
	GENERATED_BODY()
public:
	ASliceDemoController();
	virtual void PlayerTick(float DeltaTime) override;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") ESliceDemoTool Tool = ESliceDemoTool::Hammer;

	ASliceBlockActor* FindBlock();
	void Run(ESliceDemoCommand Command);

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
	TWeakObjectPtr<ASliceBlockActor> Block;
	FVector2D Down = FVector2D::ZeroVector, Last = FVector2D::ZeroVector;
	bool bDragging = false, bOnMenu = false, bFramed = false;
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
