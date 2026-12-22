// A small way to try the sim in Play: a camera that orbits the block, the browser demo's tools, and a menu in the
// corner that shows what is chosen and can be clicked.
//   left click  use the tool, or a button of the menu     left drag  turn around the block     wheel  closer or further
//   right drag  turn around the block, with any tool
//   H hammer   C chisel   S saw   V pick a piece   X or Delete  delete the picked piece (or the one under the mouse)
//   T trace: a left drag that starts on the block draws a line over it, which is scored into the stone
//   F zoom in on the picked piece, or show them all again   Z undo   R new block   G gravity on or off
//   O open or close (without gravity)   1 2 3 4 how hard: tap, light, medium, hard
//   B  start from a statue in place of the block, or from the block again
//   Tab  walk around the block on foot, or go back to the view from outside.
// On foot it plays as first-person block games do.  The mouse looks around and a crosshair marks the middle of the
// view, which is where the tools work, within reach.
//   W A S D walk   Space jumps (held: again on landing)   Ctrl runs   Shift sneaks: slower, lower, not off an edge
//   left click  use the tool (the trace tool draws while the button is held)   right or middle click  pick a piece
//   1 to 9 or the wheel  what the person carries: four hammers (tap, light, medium, hard), chisel, saw, trace,
//   pick, delete        E  the menu, with the mouse free; E again or a click beside it goes back
// The menu has two sliders for how fast the mouse turns the view, left and right and up and down; they are kept
// from one run to the next.  A level may hold several stones (a block and a statue, say): the tools and the menu
// work on the one looked at on foot, or clicked from outside.
// The menu also chooses the graphics, fast or full, and shows the frames a second.  Fast switches the costly effects
// off; it is what integrated graphics start with.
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
	Block, Statue, Fast, Full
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

	/** On foot: how far from the eyes a tool reaches.  0 reaches as far as the person sees. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0")) double Reach = 450.0;
	/** On foot: how many degrees the head turns for one count of the mouse. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.01")) double LookSpeed = 0.1;
	/** On foot the game takes the mouse: it is hidden, kept in the window, and turns the head.  Off leaves the
	 * mouse alone, for a test that turns the head with LookBy. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bCaptureMouse = true;
	/** On foot: the menu with the mouse free, or back to the game. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetMenuOpen(bool bOpen);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsMenuOpen() const { return bWalking && bMenu; }
	/** On foot with the mouse turning the head: the tools then work at the middle of the view. */
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsLooking() const { return bWalking && !bMenu; }
	/** Turn the head, in degrees: to the right, and up. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void LookBy(double Right, double Up);
	/** How fast the mouse turns the view, as a multiple of the usual: left and right, and up and down.  The menu's
	 * sliders set them, and they are kept from one run to the next, with the player's other settings
	 * (GameUserSettings.ini, section SliceSim.Demo). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.25", ClampMax = "4")) double MouseSpeedX = 1.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.25", ClampMax = "4")) double MouseSpeedY = 1.0;
	/** Set them, each between a quarter of the usual and four times it, and keep them for the next run. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetMouseSpeed(double LeftRight, double UpDown);
	/** Fast graphics: volumetric clouds, ambient occlusion, screen-space reflections, motion blur, lens flares and
	 * depth of field off, less bloom, and two shadow cascades.  The share of pixels drawn (r.ScreenPercentage) is left
	 * alone: with it under 100 a click from outside no longer reached the block, and the cause is not found yet.
	 * Full leaves the project's settings as they are.  Integrated graphics
	 * start fast unless the player chose otherwise; the choice is kept from one run to the next, and the engine's
	 * settings come back as they were when play ends. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetFastGraphics(bool bFast);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsFastGraphics() const { return bFastGraphics; }
	/** Frames a second, over about the last half second. */
	UFUNCTION(BlueprintPure, Category = "Slice") double GetFramesPerSecond() const { return FramesPerSecond; }
	/** With several stones in the level: the one the tools and the menu work on. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetStone(ASliceBlockActor* Stone);
	UFUNCTION(BlueprintPure, Category = "Slice") int32 NumStones() const { return Stones.Num(); }
	UFUNCTION(BlueprintCallable, Category = "Slice") ASliceBlockActor* GetStone() { return FindBlock(); }
	/** What the person on foot carries, 0 to 8: four hammers, chisel, saw, trace, pick, delete. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetSlot(int32 Slot);
	UFUNCTION(BlueprintCallable, Category = "Slice") int32 GetSlot();

	ASliceBlockActor* FindBlock();
	void Run(ESliceDemoCommand Command);
	/** A place on the screen the line being traced has passed; bJoined: it runs on from the place before. */
	struct FTraceMark
	{
		FVector At = FVector::ZeroVector;   // in the world, so the line stays on the stone as the view turns
		bool bJoined = false;
	};
	/** The line being traced, for the menu to draw. */
	const TArray<FTraceMark>& GetTrace() const { return Trace; }

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
	TWeakObjectPtr<ASliceBlockActor> Block;                 // the stone the tools and the menu work on
	TArray<TWeakObjectPtr<ASliceBlockActor>> Stones;        // every stone of the level
	ASliceBlockActor* StoneAlong(const FVector& Origin, const FVector& Direction);   // the stone a ray meets first
	// Actors tagged SliceGivesWay do their own work in the background (the ground making its tiles, say).  Their
	// ticks rest for as long as a stone is being worked on, so a break has the processor to itself.
	TArray<TWeakObjectPtr<AActor>> GiveWay;
	bool bGaveWay = false;
	void LetStonesWork();
	int32 Sliding = -1;   // the slider of the menu being dragged
	void KeepMouseSpeed();
	bool bFastGraphics = false;
	struct FKeptSetting
	{
		FString Name, Was;
	};
	TArray<FKeptSetting> KeptSettings;          // the engine's settings as they were before fast graphics changed them
	void SetSetting(const TCHAR* Name, const FString& Value);
	void ApplyGraphics();
	void RestoreGraphics();
	double FramesPerSecond = 0.0, FrameClock = 0.0, LoggedClock = 0.0;
	int32 FrameCount = 0, LoggedFrames = 0;
	void CountFrame();
	FVector2D Down = FVector2D::ZeroVector, Last = FVector2D::ZeroVector, Turned = FVector2D::ZeroVector;
	bool bDragging = false, bOnMenu = false, bFramed = false, bTracing = false;
	TArray<FTraceMark> Trace;
	void TraceOver(ASliceBlockActor& B, const FVector2D& From, const FVector2D& To);
	bool TraceRay(ASliceBlockActor& B, const FVector& Origin, const FVector& Direction, bool bWithinReach);
	bool bWalking = false, bMenu = false;
	FVector LookedFrom = FVector::ZeroVector, LookedAlong = FVector::ForwardVector;   // the last ray of a line traced on foot
	void TakeMouse(bool bTake);
	void StopTracing();
	void CursorTick(ASliceBlockActor& B);   // the mouse as a pointer: from outside, and with the menu open
	void LookTick(ASliceBlockActor& B);     // the mouse turns the head: on foot
	TWeakObjectPtr<ASliceDemoPawn> Orbit;
	TWeakObjectPtr<ASliceDemoWalker> Walker;
	void Turn(double Dx, double Dy);   // the view, by a drag of the mouse
	void Walk();
	void KeepOnFloor(ASliceDemoWalker& Me);   // back onto the floor, should the person have been pushed under it
	// The pick tool carries a piece for as long as the left button is held; a click still picks it.
	TWeakObjectPtr<ASliceBlockActor> Carrying;
	double CarryStart = 0.0;
	void StopCarrying();
	double Yaw = -35.0, Pitch = -25.0, Distance = 600.0;
	FVector Center = FVector::ZeroVector;
	void Frame(float DeltaTime);
	void Reframe();
	void UseCrosshair(bool bOn);
};

/** The menu: the tool, how hard, gravity, the picked piece and what can be done with it, and the last news.  On
 * foot, with the mouse turning the head: a crosshair, what the person carries, and the news. */
UCLASS()
class SLICESIM_API ASliceDemoHUD : public AHUD
{
	GENERATED_BODY()
public:
	virtual void DrawHUD() override;
	/** The button at a point of the screen, or None. */
	ESliceDemoCommand CommandAt(const FVector2D& Point) const;
	/** The slider at a point of the screen (0: left and right, 1: up and down), or -1. */
	int32 SliderAt(const FVector2D& Point) const;
	/** The ends of a slider's track on the screen, as the menu was last drawn.  False when it is not shown. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool GetSliderTrack(int32 Slider, FVector2D& OutFrom, FVector2D& OutTo) const;
	/** How far along a slider a place of the screen is, 0 to 1. */
	double SliderShare(int32 Slider, double X) const;
	/** Whether a point of the screen is on the menu, so a click there is not a tool. */
	bool IsOnMenu(const FVector2D& Point) const { return Panel.bIsValid && Panel.IsInside(Point); }

private:
	struct FButton
	{
		FBox2D Box;
		ESliceDemoCommand Command;
	};
	TArray<FButton> Buttons;
	struct FSlider
	{
		FBox2D Box;             // where a press takes hold of it
		double From, To;        // the ends of its track
	};
	TArray<FSlider> Sliders;
	FBox2D Panel = FBox2D(ForceInit);
};

UCLASS()
class SLICESIM_API ASliceDemoGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	ASliceDemoGameMode();
};
