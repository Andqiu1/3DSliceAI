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
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> PlantMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> ToolMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UStaticMesh> CrumbMesh;
	/** How many broken pieces may lie about; beyond it the oldest small ones go. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village", meta = (ClampMin = "10")) int32 MaxPieces = 140;
	/** Threads that make a new seed's textures while one plays. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village", meta = (ClampMin = "0", ClampMax = "8")) int32 TextureThreads = 2;

	/** Makes the village of a seed, in place of the one that is there. */
	UFUNCTION(BlueprintCallable, Category = "Village") void Build(int64 NewSeed);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsReady() const { return bReady; }
	UFUNCTION(BlueprintPure, Category = "Village") FString GetPlaceName() const { return PlaceName; }
	/** Where a player begins: on the lane into the village, looking at it. */
	UFUNCTION(BlueprintPure, Category = "Village") FTransform GetStart() const { return Start; }
	/** How many of the sixteen textures of this seed are finished. */
	UFUNCTION(BlueprintPure, Category = "Village") int32 GetTexturesDone() const { return TexturesDone; }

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
		double Volume = 0.0, Still = 0.0, Born = 0.0;
		bool bFrozen = false;
	};
	struct FCrumb
	{
		FVector At, Way;
		FRotator Turn, Spin;
		FVector Size;
		FLinearColor Color;
		float Life = 0.0f;
	};
	struct FWork
	{
		int32 Panel = INDEX_NONE, Piece = INDEX_NONE;       // a blow on a wall, on a loose piece, or neither: see what falls
		double U = 0.0, V = 0.0, Angle = 0.0, Power = 1.0, At = 0.0;
		bool bBack = false;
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

	UPROPERTY(Transient) TObjectPtr<USceneComponent> Root;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Groups;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageBody>> Bodies;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Grounds;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Loose;
	UPROPERTY(Transient) TObjectPtr<UInstancedStaticMeshComponent> CrumbPart;
	UPROPERTY(Transient) TObjectPtr<UMaterialInstanceDynamic> Skin;
	UPROPERTY(Transient) TObjectPtr<UMaterialInstanceDynamic> GroundSkin;
	UPROPERTY(Transient) TObjectPtr<UTexture2DArray> Colors;
	UPROPERTY(Transient) TObjectPtr<UTexture2DArray> Normals;

	TArray<FPiece> Pieces;
	int32 NumLoose = 0, Held = INDEX_NONE;
	FQuat HeldTurn = FQuat::Identity;
	TArray<FCrumb> Crumbs;
	TArray<FWork> Waiting;
	UE::Tasks::TTask<TSharedPtr<FVillageNews, ESPMode::ThreadSafe>> Running;
	FWork RunningWork;
	double WorkMs = 0.0, PlaceMs = 0.0, SleepClock = 0.0;

	struct FTextureWork;
	TSharedPtr<FTextureWork, ESPMode::ThreadSafe> TextureWork;
	int32 TexturesDone = 0;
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
	void TickCrumbs(float DeltaTime);
	UVillageMeshComponent* NewPart(UMaterialInterface* With);
	bool Trace(const FVector& Eyes, const FVector& Way, double Reach, FHitResult& Hit) const;
};
