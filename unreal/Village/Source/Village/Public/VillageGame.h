// Walking about the village, with a hammer, a pickaxe and an axe.
//   The keys are listed where the game shows them: the table under "Keys" in the menu (MakeMenu in VillageScreens.cpp).
//   The repository's unreal/Village/README.md has the same list with more words ("Keys"), and HOW in
//   unreal/make_village_game.py becomes the game's "How to play.txt": change the three together.
// With -VillageTour on the command line the game plays itself: it goes from house to house, breaks walls with every tool,
// saves pictures and writes the frame times to the log (for tests, and for measuring a packaged game).  With -VillageDeeds
// too it fells trees, breaks fences, floors and roofs, uses its hands, and is put into walls and under falling stones.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/HUD.h"
#include "GameFramework/PlayerController.h"
#include "VillageActor.h"
#include "VillageGolems.h"
#include "VillageScenery.h"
#include "VillageGame.generated.h"

class UCameraComponent;
class UCapsuleComponent;
class USoundAttenuation;
class SWidget;
class FVillageMouse;

/** Walks as anybody does, but a loose stone that tips or rolls away under the feet does not take the person along. */
UCLASS()
class VILLAGE_API UVillageWalk : public UCharacterMovementComponent
{
	GENERATED_BODY()
protected:
	virtual void UpdateBasedMovement(float DeltaSeconds) override;
};

UCLASS()
class VILLAGE_API AVillageWalker : public ACharacter
{
	GENERATED_BODY()
public:
	AVillageWalker(const FObjectInitializer& With);
	static constexpr float Tall = 175.0f;
	UPROPERTY(VisibleAnywhere, Category = "Village") TObjectPtr<UCameraComponent> Eyes;
	UPROPERTY(VisibleAnywhere, Category = "Village") TObjectPtr<UVillageMeshComponent> InHand;
	UPROPERTY(VisibleAnywhere, Category = "Village") TObjectPtr<UVillageMeshComponent> OffHand;
	/** What falling pieces bounce off.  The walker's own capsule lets small ones pass, or rubble would stop every step. */
	UPROPERTY(VisibleAnywhere, Category = "Village") TObjectPtr<UCapsuleComponent> Shell;
	virtual void Tick(float DeltaTime) override;
	virtual void BeginPlay() override;
	UFUNCTION() void OnMoved(float DeltaTime, FVector From, FVector Speed);
	FVector StandsAt = FVector::ZeroVector;
	bool bStands = false;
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
	UFUNCTION(BlueprintPure, Category = "Village") bool IsMenuOpen() const { return Menu.IsValid() || BankMenu.IsValid(); }
	/** The bank, and what can be made of what is in it. */
	UFUNCTION(BlueprintCallable, Category = "Village") void SetBankOpen(bool bOpen);
	/** Takes the loose thing in the hands, or the one looked at, into the bank.  False if there is none, or it is too heavy. */
	UFUNCTION(BlueprintCallable, Category = "Village") bool Salvage();
	AVillageGolemKeeper* GetKeeper() const { return Keeper.Get(); }
	/** Lines of text that rise and fade: what came into the bank, and what the golems were told. */
	struct FNote { FString Text; double At = 0.0; FLinearColor Color = FLinearColor::White; double Stays = 0.0; };      // seconds longer than usual
	const TArray<FNote>& GetNotes() const { return Notes; }
	double SinceBanked() const;
	UFUNCTION(BlueprintCallable, Category = "Village") void NewVillage(int64 Seed);
	/** The same for a kind of place.  NewVillage keeps the kind that is there. */
	UFUNCTION(BlueprintCallable, Category = "Village") void NewPlace(EVillagePlace Kind, int64 Seed);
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
	/** What is in the middle of the screen, in words, where that needs saying; in the colour of what cannot be done if it tells why not. */
	const FString& GetHint() const { return Hint; }
	bool IsHintBad() const { return bHintBad; }
	/** What the keys do with it, and what they do in the state one is in (building, carrying): "Key|what;Key|what", as VillageLook.h draws it. */
	const FString& GetHintKeys() const { return HintKeys; }
	const FString& GetStateKeys() const { return StateKeys; }
	FString HintInWords() const;
	/** Two ways to play: the free village as ever, or a wrecking day in it, with jobs and a clock (VillageRush.h).  Either begins with a whole village. */
	UFUNCTION(BlueprintCallable, Category = "Village") void PlayRush(int64 Seed);
	UFUNCTION(BlueprintCallable, Category = "Village") void PlayRushIn(EVillagePlace Kind, int64 Seed);
	UFUNCTION(BlueprintCallable, Category = "Village") void PlayFree();
	const class FVillageRush* GetRush() const { return Rush.Get(); }
	void Tell(const FString& Text, const FLinearColor& Color) { Note(Text, Color); }
	void OnBoom(const FVector& At, double Radius);
	/** Slot 5: the hands build.  The place of what would be built is drawn with its edges, green where it can stand. */
	UFUNCTION(BlueprintCallable, Category = "Village") void SetBuilding(bool bOn);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsBuilding() const { return bBuilding; }
	bool GetBuildBox(FTransform& At, FVector& Size, bool& bFits) const;
	double SinceArrival() const { return ArrivedAt > 0.0 ? FPlatformTime::Seconds() - ArrivedAt : 0.0; }
	void KeepSettings() const;

protected:
	virtual void PostInitializeComponents() override;
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	TWeakObjectPtr<AVillageActor> Village;
	EVillageTool Tool = EVillageTool::Hammer;
	FVillageMeshPtr ToolMeshes[3];
	bool bArrived = false, bHeavy = false, bLanded = true, bFastGraphics = false;
	double ArrivedAt = 0.0, SwingAt = -1.0, SwingTook = 0.5, Bob = 0.0, Stride = 0.0;
	TSharedPtr<SWidget> Menu, BankMenu;
	UPROPERTY(Transient) TObjectPtr<AVillageGolemKeeper> Keeper;
	TArray<FNote> Notes;
	double BankedAt = -99.0, SalvageNext = 0.0, EarnedNext = 0.0;
	void Note(const FString& Text, const FLinearColor& Color);
	void TellGolems();
	bool MakeGolem(village::Stock Of, bool bWorker);
	// The wrecking day.  The menu shows one of four faces.
	enum class EFace : uint8 { Menu, Modes, Over, Places };
	EFace Face = EFace::Menu;
	TSharedPtr<class FVillageRush> Rush;
	bool bRushDue = false, bAsked = false, bRushHeld = false;
	bool bBeenIn = false;                                       // the person has stood in the world that is there: it may no longer be whole
	FVillageKey FreeKey;                                        // the world to go back to
	struct FOver { double Points = 0.0, Broken = 0.0, Best = 0.0, BestHere = 0.0; int32 Won = 0, Missed = 0, Level = 1, Blasts = 0; FVillageKey Key; } Over;
	void OpenFace(EFace Which);
	TSharedRef<SWidget> MakeModes();
	TSharedRef<SWidget> MakeOver();
	// A new world is to be made: the sheet asks of which kind, and what was wanted waits here for the answer.
	struct FWanted { int64 Seed = 1; bool bRush = false; } Wanted;
	void AskPlace(int64 Seed, bool bRush);
	TSharedRef<SWidget> MakePlaces();
	static bool ReadPlace(const FString& Text, EVillagePlace& Out);       // "village", "offices": as on the command line
	void EndRush();
	// Building, with bare hands: what, of which stuff, how far turned, and where it would stand now.
	int32 BuildShape = 2, BuildStock = 0, BuildTurn = 0;
	bool bBuilding = false, bBuildFits = false;
	FTransform BuildAt;
	FString BuildWhy;
	double BuildClock = 0.0;
	void TickBuild(const FVector& Eyes, const FVector& Way);
	void NextStock(int32 Step);
	bool PutUp();
	bool TakeBack(const FVector& Eyes, const FVector& Way);
	int32 GolemAhead(const FVector& Eyes, const FVector& Way) const;
	TSharedRef<SWidget> MakeBank();
	void OnGolem(const FVector& At, village::Stock Of, AVillageGolemKeeper::ESound What, double Mood);

	// The loading screen: up until the village stands and its textures are made, and a few frames more, while the first ones are drawn behind it.
	TSharedPtr<SWidget> Loading;
	double LoadedAt = 0.0;
	int32 FramesBehind = 0;
	void TickLoading();
	void EndLoading();
	TSharedRef<SWidget> MakeLoading();

	// Bare hands, right and left.  They pass from one pose to the next: a new mesh in every frame in which the fingers move.
	village::HandScan Scan;
	struct FHand { FVector At = FVector(40.0, 16.0, -34.0); FRotator Turn = FRotator::ZeroRotator; double Share[village::HandScan::Poses] = { 0.0, 1.0, 0.0, 0.0 }; bool bDrawn = false; };
	FHand Hands[2];
	FString Hint, HintKeys, StateKeys;
	bool bHintBad = false;
	double GripClock = 0.0, PushedAt = -9.0, TookAt = -9.0, HeldHalf = 0.2;
	bool bCanGrip = false;
	void UseHands(const FVector& Eyes, const FVector& Way);
	void PushOrThrow(const FVector& Eyes, const FVector& Way);
	bool IsKept(const FVector& Eyes, const FVector& Way, double Far);
	void HoldHands(float DeltaTime);
	void FeelAhead(const FVector& Eyes, const FVector& Way);

	// Nobody stays inside a wall: out of it by the shortest way, or back to where there was room.
	TArray<FVector> Frees;                        // where the feet were free, the last one last
	double StuckSince = 0.0, PressedSince = 0.0;
	double UnderSince = 0.0;                // since when the person has been half in the land
	int32 TimesStuck = 0, TimesBack = 0;
	void KeepFree(double Now, float DeltaTime);
	// Something ran into the person: the head jerks, and comes back.
	FVector2D Jerk = FVector2D::ZeroVector, Jerked = FVector2D::ZeroVector;
	int32 TimesBumped = 0;
	void OnBumped(const FVector& From, const FVector& Speed, double Kg);
	void OnHinge(const FVector& At, double Seconds);
	void OnFell(const FVector& At);

	void Arrive();
	void Walk(float DeltaTime);
	void HoldTool(float DeltaTime);
	void TakeMouse(bool bTake);
	TSharedPtr<FVillageMouse> Mouse;              // held in the middle of the window while it turns the head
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
	bool bFilming = false;
	void TourTick(float DeltaTime);
	void TourLoading();
	bool TourNext();
	int32 PlacesOffered = 0;                  // how many kinds of place the sheet that asks for one had buttons for: the tour reads it
	void FeetTick(double Now);
	void DeedsTick(double Now);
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
