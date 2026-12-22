// The village in the level: made from a seed, drawn, and broken.
//
// Everything that takes time runs on a worker thread, one piece of work after another: planning a village, working out
// what a blow breaks, what then comes down, and the new triangles.  The game thread only hands work over and puts the
// results in place, so a frame never waits for a break.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Tasks/Task.h"
#include "VillageMesh.h"
#include "VillageTextures.h"
#include "VillageActor.generated.h"

class UInstancedStaticMeshComponent;
class UMaterialInstanceDynamic;
class UTexture2DArray;

UENUM(BlueprintType)
enum class EVillageTool : uint8 { Hammer, Pickaxe, Axe, Hands };

struct FVillageWorld;
struct FVillageNews;

UCLASS()
class VILLAGE_API AVillageActor : public AActor
{
	GENERATED_BODY()
public:
	AVillageActor();
	virtual ~AVillageActor() override;

	/** The number the whole village comes from: its land, lanes, houses, decay and textures. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") int64 Seed = 1;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> Material;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> GroundMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> CrumbMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> DustMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UStaticMesh> DustMesh;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> PlantMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> ToolMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UStaticMesh> CrumbMesh;
	/** How many broken pieces may lie about; beyond it the oldest small ones go. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village", meta = (ClampMin = "10")) int32 MaxPieces = 140;
	/** Threads that make a new seed's textures, at most: never more than the processor has cores or the memory room for. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village", meta = (ClampMin = "0", ClampMax = "16")) int32 TextureThreads = 8;

	/** Whether the networks that make textures and breaks run on the graphics card.  Kept for the next time; not while the village is made. */
	UFUNCTION(BlueprintCallable, Category = "Village") void SetNetworksOnCard(bool bOnCard);
	UFUNCTION(BlueprintPure, Category = "Village") bool AreNetworksOnCard() const { return bNetworksOnCard; }

	/** Makes the village of a seed, in place of the one that is there. */
	UFUNCTION(BlueprintCallable, Category = "Village") void Build(int64 NewSeed);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsReady() const { return bReady; }
	/** The village stands and all of its textures are there: until then one looks at a loading screen. */
	UFUNCTION(BlueprintPure, Category = "Village") bool IsLoading() const;
	UFUNCTION(BlueprintPure, Category = "Village") FString GetPlaceName() const { return PlaceName; }
	/** Where a player begins: on the lane into the village, looking at it. */
	UFUNCTION(BlueprintPure, Category = "Village") FTransform GetStart() const { return Start; }
	/** How many of this seed's textures are finished, how far they are in all (0 to 1), and about how long is left in seconds (below 0: too early to say). */
	UFUNCTION(BlueprintPure, Category = "Village") int32 GetTexturesDone() const { return TexturesDone; }
	UFUNCTION(BlueprintPure, Category = "Village") int32 GetTexturesDue() const { return TexturesDue; }
	double GetTextureProgress(double& SecondsLeft) const;

	/** While a tool is on its way: works out what its blow will do, on a copy of the wall, so that the wall breaks in the frame the
	 *  blow lands.  Call it every frame of the swing: it starts anew when the aim moves on. */
	UFUNCTION(BlueprintCallable, Category = "Village") void Aim(const FVector& Eyes, const FVector& Way, const FVector& Up, EVillageTool Tool, double Power, double Reach);
	/** Nothing is left to work out for the blow aimed at: it may land. */
	UFUNCTION(BlueprintPure, Category = "Village") bool IsAimReady() const;
	/** Of the blows on walls since the start: how many, how many could be shown at once, and the longest wait of the others in milliseconds. */
	struct FTally { int32 Blows = 0, AtOnce = 0; double Sum = 0.0, Longest = 0.0; };
	const FTally& GetTally() const { return Tally; }
	UFUNCTION(BlueprintCallable, Category = "Village") void DropAim() { bAimed = false; }
	/** A blow from the eyes along a direction.  Power 1 is a firm blow.  True if it met something within reach. */
	UFUNCTION(BlueprintCallable, Category = "Village") bool Strike(const FVector& Eyes, const FVector& Way, const FVector& Up, EVillageTool Tool, double Power, double Reach);
	/** Takes hold of the loose piece looked at, and carries it to where it is told each frame. */
	UFUNCTION(BlueprintCallable, Category = "Village") bool Grab(const FVector& Eyes, const FVector& Way, double Reach);
	UFUNCTION(BlueprintCallable, Category = "Village") void Carry(const FVector& To, const FRotator& Turn, float DeltaTime);
	UFUNCTION(BlueprintCallable, Category = "Village") void LetGo(const FVector& Push);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsCarrying() const { return Held != INDEX_NONE; }

	/** Blows and falls still being worked out. */
	UFUNCTION(BlueprintPure, Category = "Village") bool IsBusy() const;
	UFUNCTION(BlueprintPure, Category = "Village") int32 NumPieces() const { return NumLoose; }
	UFUNCTION(BlueprintPure, Category = "Village") int32 NumMoving() const;
	/** Of the last blow: how long the worker took and how long the game thread took to put it in place, in milliseconds. */
	UFUNCTION(BlueprintPure, Category = "Village") double GetWorkMs() const { return WorkMs; }
	UFUNCTION(BlueprintPure, Category = "Village") double GetPlaceMs() const { return PlaceMs; }
	/** For tests and pictures: a place in front of the middle of a wall of a building, and the way to look at it. */
	UFUNCTION(BlueprintCallable, Category = "Village") FTransform GetViewOf(int32 Building, int32 Wall, double Distance) const;
	/** A place to stand before some part of a kind and a front material (any if below 0); and one inside a house. */
	bool FindPart(int32 KindOf, int32 Front, double Distance, FTransform& View) const;
	/** How finely the height maps are followed (the materials' "Steps"), and a number of the walls' material for tests. */
	void SetDepthSteps(int32 Steps);
	/** Ways a player should be able to walk, for testing: in at every door, up every stair, along every lane.  Points on the ground. */
	struct FWay { FString Name; TArray<FVector> Points; };
	TArray<FWay> GetWays() const;
	FString Describe(const UPrimitiveComponent* Part) const;
	FTransform GetInside(int32 BuildingIndex, int32 Storey = 0) const;
	UFUNCTION(BlueprintPure, Category = "Village") int32 NumBuildings() const;

	UMaterialInstanceDynamic* GetMaterial() const { return Skin; }
	const FVillageTextures* GetTextures() const { return Textures.Get(); }
	double GroundAt(const FVector& P) const;

	DECLARE_MULTICAST_DELEGATE_ThreeParams(FOnBlow, const FVector&, int32 /* material */, double /* power */);
	FOnBlow OnBlow;                              // what was hit, for the sound of it

	virtual void Tick(float DeltaTime) override;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	struct FPiece
	{
		TWeakObjectPtr<UVillageMeshComponent> Part;
		std::shared_ptr<village::Slab> Slab;
		FVector Origin = FVector::ZeroVector;      // where its zero lay when it was still in the wall
		double Volume = 0.0, Still = 0.0, Born = 0.0, Knock = 0.0;
		FVector Speed = FVector::ZeroVector;       // a frame ago: a sudden change is a knock against something
		bool bFrozen = false, bThrough = false;
	};
	struct FCrumb
	{
		FVector At, Way;
		FRotator Turn, Spin;
		FVector Size;
		FLinearColor Color;
		float Life = 0.0f;
		double Floor = -1.0e9;                    // of the house it falls in
	};
	/** A puff of dust: a soft disc that faces the eyes, grows and fades. */
	struct FPuff { FVector At, Way; FLinearColor Color; float Age = 0.0f, Life = 1.0f, Size = 20.0f, Grow = 60.0f, Turn = 0.0f, Salt = 0.0f, Thick = 0.5f; };
	struct FWork
	{
		int32 Panel = INDEX_NONE, Piece = INDEX_NONE;       // a blow on a wall, on a loose piece, or neither: see what falls
		double U = 0.0, V = 0.0, Angle = 0.0, Power = 1.0, At = 0.0;
		bool bBack = false, bAhead = false;                 // bAhead: worked out before the blow lands
		village::Tool Tool = village::Tool::Hammer;
		FVector Way = FVector::ForwardVector, Hit = FVector::ZeroVector;
		std::vector<int> Touched;
		std::shared_ptr<village::Slab> Slab;
	};

	bool bReady = false;
	FString PlaceName;
	FTransform Start;
	TSharedPtr<FVillageWorld, ESPMode::ThreadSafe> World3;
	TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> Textures;
	TSharedPtr<FVillagePanelNet, ESPMode::ThreadSafe> Net;
	bool bNetworksOnCard = false;
	int64 ChangesSeen = -1;
	double MovesUntil = 0.0;
	void TickRest(double Now);
	void LoadNetworks();

	UPROPERTY(Transient) TObjectPtr<USceneComponent> Root;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Groups;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageBody>> Bodies;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Grounds;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Loose;
	UPROPERTY(Transient) TObjectPtr<UInstancedStaticMeshComponent> CrumbPart;
	UPROPERTY(Transient) TObjectPtr<UInstancedStaticMeshComponent> DustPart;
	int32 DepthSteps = 14;
	UPROPERTY(Transient) TObjectPtr<UMaterialInstanceDynamic> Skin;
	UPROPERTY(Transient) TObjectPtr<UMaterialInstanceDynamic> GroundSkin;
	UPROPERTY(Transient) TObjectPtr<UTexture2DArray> Colors;
	UPROPERTY(Transient) TObjectPtr<UTexture2DArray> Normals;

	TArray<FPiece> Pieces;
	int32 NumLoose = 0, Held = INDEX_NONE;
	FQuat HeldTurn = FQuat::Identity;
	TArray<FCrumb> Crumbs;
	TArray<FPuff> Puffs;
	double KnockClock = 0.0;
	bool bSkyDue = false;                       // the sky's light is taken anew once the village can be seen
	int32 WarmUp = 0;                           // frames until dust and crumbs are drawn once, unseen, so that the first blow need not wait for it
	TArray<FWork> Waiting;
	UE::Tasks::TTask<TSharedPtr<FVillageNews, ESPMode::ThreadSafe>> Running;
	FWork RunningWork;
	// The blow a tool in the air is aimed at, and what was worked out for it.
	FWork Aimed, AheadWork;
	TSharedPtr<FVillageNews, ESPMode::ThreadSafe> Ahead;
	bool bAimed = false;
	double StruckAt = 0.0;                      // when the last blow landed, until its outcome can be seen
	FTally Tally;
	bool ReadBlow(const FVector& Eyes, const FVector& Way, const FVector& Up, EVillageTool Tool, double Power, double Reach, FHitResult& Hit, FWork& Out) const;
	bool IsAheadFor(const FWork& W) const;      // Ahead is there, for this blow, and nothing has changed since
	void StartAhead();
	void Finish(FVillageNews& News);
	double WorkMs = 0.0, PlaceMs = 0.0, SleepClock = 0.0;

	struct FTextureWork;
	TSharedPtr<FTextureWork, ESPMode::ThreadSafe> TextureWork;
	TArray<UE::Tasks::FTask> Stopping;          // threads of the seed before, which finish the part they are at
	int32 TexturesDone = 0, TexturesDue = 0;    // both 0 without networks
	void StartTextures();
	void MakeTextures();
	void TickTextures();

	void Clear();
	void PlaceVillage(FVillageNews& News);
	void Apply(FVillageNews& News);
	void Begin(FWork&& Work);
	int32 AddPiece(const struct FVillageNewPiece& New, const FTransform& From, const FVector& Speed);
	void RemovePiece(int32 Index);
	void Freeze(int32 Index, bool bOn);
	void WakeOn(const FBox& Was);                 // what lay on something that has gone or changed moves again
	void TickCrumbs(float DeltaTime);
	void AddDust(const FVector& At, const FVector& Out, int32 Of, double Much);
	void TickDust(float DeltaTime);
	void TickKnocks(double Now);                 // what lands is heard, and raises dust
	UVillageMeshComponent* NewPart(UMaterialInterface* With);
	bool Trace(const FVector& Eyes, const FVector& Way, double Reach, FHitResult& Hit) const;
};
