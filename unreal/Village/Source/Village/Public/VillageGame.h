// Walking about the village, with a hammer, a pickaxe and an axe.
//   W A S D walk   Space jumps   Shift runs   Ctrl or C crouches   the mouse looks around
//   left click  a blow with the tool in hand (held: blow after blow)     right click  a heavy one, slower
//   1 hammer  2 pickaxe  3 axe  4 hands, or the wheel.  With the hands: left click takes hold of a loose piece and lets
//   it go again, right click throws it
//   E or Esc  the menu: a village from a seed of your own or a random one, the mouse's speed, the graphics
// With -VillageTour on the command line the game plays itself: it goes from house to house, breaks walls with every tool,
// saves pictures and writes the frame times to the log (for tests, and for measuring a packaged game).
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Character.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/HUD.h"
#include "GameFramework/PlayerController.h"
#include "VillageActor.h"
#include "VillageGame.generated.h"

class UCameraComponent;
class USoundAttenuation;
class SWidget;

UCLASS()
class VILLAGE_API AVillageWalker : public ACharacter
{
	GENERATED_BODY()
public:
	AVillageWalker();
	static constexpr float Tall = 175.0f;
	UPROPERTY(VisibleAnywhere, Category = "Village") TObjectPtr<UCameraComponent> Eyes;
	UPROPERTY(VisibleAnywhere, Category = "Village") TObjectPtr<UVillageMeshComponent> InHand;
	virtual void Tick(float DeltaTime) override;
private:
	double EyesLag = 0.0, LastZ = 0.0;            // steps of a stair are smoothed for the eyes
};

UCLASS()
class VILLAGE_API AVillageController : public APlayerController
{
	GENERATED_BODY()
public:
	AVillageController();
	virtual void PlayerTick(float DeltaTime) override;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") double Reach = 240.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") double LookSpeed = 0.1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") double MouseSpeedX = 1.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") double MouseSpeedY = 1.0;
	/** Off leaves the mouse alone, for tests that turn the head with LookBy. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") bool bCaptureMouse = true;

	UFUNCTION(BlueprintCallable, Category = "Village") void LookBy(double Right, double Up);
	UFUNCTION(BlueprintCallable, Category = "Village") void SetTool(EVillageTool New);
	UFUNCTION(BlueprintPure, Category = "Village") EVillageTool GetTool() const { return Tool; }
	/** Swings the tool.  A shine runs up it first, while the blow is worked out; it lands after 0.4 s (a hard one 0.7).  False while the last swing is still going. */
	UFUNCTION(BlueprintCallable, Category = "Village") bool Swing(bool bHeavy);
	UFUNCTION(BlueprintCallable, Category = "Village") void SetMenuOpen(bool bOpen);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsMenuOpen() const { return Menu.IsValid(); }
	UFUNCTION(BlueprintCallable, Category = "Village") void NewVillage(int64 Seed);
	UFUNCTION(BlueprintCallable, Category = "Village") void SetFastGraphics(bool bFast);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsFastGraphics() const { return bFastGraphics; }
	/** How many pixels are drawn: 0 all of them, 3 the fewest. */
	void SetSharpness(int32 To);
	UFUNCTION(BlueprintPure, Category = "Village") double GetFramesPerSecond() const { return FramesPerSecond; }
	UFUNCTION(BlueprintPure, Category = "Village") AVillageActor* GetVillage() const { return Village.Get(); }
	bool IsLoadingShown() const { return Loading.IsValid(); }
	/** Where something shines on the screen: the head of the tool as the shine reaches it, and where a blow has just landed. */
	struct FGlint { FVector At = FVector::ZeroVector; float Bright = 0.0f, Size = 1.0f, Turn = 0.0f; };
	const FGlint& GetHeadGlint() const { return HeadGlint; }
	const FGlint& GetBlowGlint() const { return BlowGlint; }
	double SinceArrival() const { return ArrivedAt > 0.0 ? FPlatformTime::Seconds() - ArrivedAt : 0.0; }
	void KeepSettings() const;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	TWeakObjectPtr<AVillageActor> Village;
	EVillageTool Tool = EVillageTool::Hammer;
	FVillageMeshPtr ToolMeshes[3];
	bool bArrived = false, bHeavy = false, bLanded = true, bFastGraphics = false;
	double ArrivedAt = 0.0, SwingAt = -1.0, SwingTook = 0.5, Bob = 0.0, Stride = 0.0;
	TSharedPtr<SWidget> Menu;

	// The loading screen: up until the village stands and its textures are made, and a few frames more, while the first ones are drawn behind it.
	TSharedPtr<SWidget> Loading;
	double LoadedAt = 0.0;
	int32 FramesBehind = 0;
	void TickLoading();
	void EndLoading();
	TSharedRef<SWidget> MakeLoading();

	void Arrive();
	void Walk(float DeltaTime);
	void HoldTool(float DeltaTime);
	void TakeMouse(bool bTake);
	TSharedRef<SWidget> MakeMenu();

	struct FKept { FString Name, Was; };
	TArray<FKept> Kept;
	void ApplyGraphics();
	void RestoreGraphics();
	FGlint HeadGlint, BlowGlint;
	UPROPERTY(Transient) TObjectPtr<UMaterialInstanceDynamic> Shiny;
	double SwingHeld = 0.0, FlashAt = -9.0, HeldMost = 0.0;
	int32 HeldTimes = 0;
	bool bStriking = false;
	void OnStruck(const FVector& At, int32 Material, double Power);
	int32 Sharpness = 1;
	int32 CardFrames = 0;
	double CardTime = 0.0, SharpnessNext = 0.0, SharpnessUp = 0.0;
	void TickSharpness(double Now);
	double FramesPerSecond = 0.0, FrameClock = 0.0;
	int32 FrameCount = 0;

	UPROPERTY(Transient) TObjectPtr<USoundAttenuation> Fading;
	void PlayAt(const FVector& At, const TArray<int16>& Sound, float Loud);
	void SoundOfBlow(const FVector& At, int32 Material, double Power);

	// The tour of a test.
	struct FTour { bool bOn = false; int32 Step = 0, House = 0, Blow = 0, Shots = 0; double Next = 0.0, Began = 0.0, ShotAt = -9.0; FVector4 Parts = FVector4(0, 0, 0, 0); TArray<float> Frames, Busy; FString Folder; FVector Eye = FVector::ZeroVector; FRotator Look = FRotator::ZeroRotator; } Tour;
	void TourTick(float DeltaTime);
	void TourLoading();
	void FeetTick(double Now);
	void Shot(const FString& Name);
};

UCLASS()
class VILLAGE_API AVillageHUD : public AHUD
{
	GENERATED_BODY()
public:
	virtual void DrawHUD() override;
};

UCLASS()
class VILLAGE_API AVillageGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	AVillageGameMode();
};
