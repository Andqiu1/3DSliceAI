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
#include "VillageTree.h"
#include "VillageTextures.h"
#include "VillageActor.generated.h"

class UInstancedStaticMeshComponent;
class UMaterialInstanceDynamic;
class UTexture2DArray;

UENUM(BlueprintType)
enum class EVillageTool : uint8 { Hammer, Pickaxe, Axe, Hands };

/** What kind of place a seed is made into: the kinds of village::Place, in their order. */
UENUM(BlueprintType)
enum class EVillagePlace : uint8 { Village, Offices };

/** A world: the kind of place, and the number it is made from.  It goes wherever a world is named: built, gone back to, kept under. */
struct FVillageKey
{
	EVillagePlace Place = EVillagePlace::Village;
	int64 Seed = 1;
	bool operator==(const FVillageKey& Other) const { return Place == Other.Place && Seed == Other.Seed; }
	bool operator!=(const FVillageKey& Other) const { return !(*this == Other); }
	/** For the names of what is kept.  A village's is its seed alone, as it was before there were other places ("12"); the others
	 *  put their kind before it ("offices_12"). */
	FString Name() const { return Place == EVillagePlace::Village ? FString::Printf(TEXT("%lld"), Seed) : FString::Printf(TEXT("%hs_%lld"), village::nameOf((village::Place)Place), Seed); }
};

/** The words of a kind of place, for every text a player reads about it. */
struct FVillageWords
{
	const TCHAR* Noun;                 // "village": this village, the free village
	const TCHAR* A;                    // "A village": the button that chooses it
	const TCHAR* Called;               // "Village": before its number
	const TCHAR* Abandoned;            // "Abandoned village": its title while it has no name yet
	const TCHAR* Houses;               // "houses": what is built in it
	const TCHAR* Wall;                 // "garden wall": a wall that stands by itself, as a job of the wrecking day
	const TCHAR* Loose;                // "loose bricks": what hands pull out of its walls
	const TCHAR* Stuffs;               // "stones, bricks and boards": what its textures are of
	const TCHAR* InOne;                // "" in a village, " in an office park": after "Your first day", as the best days are kept kind by kind
	const TCHAR* Anywhere;             // "anywhere", "in any office park": where the best day of all places of the kind was
};
VILLAGE_API const FVillageWords& VillageWords(EVillagePlace Kind);
/** A stuff as a text begins with it: "Sheet metal". */
VILLAGE_API FString VillageStuffName(uint8 Stuff);

struct FVillageWorld;
struct FVillageNews;

/** What bare hands can do with the thing in front of them. */
enum class EVillageGrip : uint8 { Nothing, PickUp, TooHeavy, Open, Shut, PullOut, Take };
struct FVillageGrip
{
	EVillageGrip What = EVillageGrip::Nothing;
	int32 Panel = INDEX_NONE, Piece = INDEX_NONE, Rest = INDEX_NONE;
	double U = 0.0, V = 0.0, Kg = 0.0;
	bool bBack = false;
	FVector At = FVector::ZeroVector;
};

UCLASS()
class VILLAGE_API AVillageActor : public AActor
{
	GENERATED_BODY()
public:
	AVillageActor();
	virtual ~AVillageActor() override;

	/** The number the whole village comes from: its land, lanes, houses, decay and textures. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") int64 Seed = 1;
	/** What kind of place the seed is made into: a village, unless somebody says otherwise. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") EVillagePlace PlaceKind = EVillagePlace::Village;
	/** Both together: the world that stands here or is being made. */
	FVillageKey GetKey() const { return { PlaceKind, Seed }; }
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> Material;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> GroundMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> CrumbMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> DustMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UStaticMesh> DustMesh;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> PlantMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UMaterialInterface> ToolMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village") TObjectPtr<UStaticMesh> CrumbMesh;
	/** What the golems are painted with, and their eyes.  Without them, the ones in Game/Village are taken. */
	UPROPERTY() TObjectPtr<UMaterialInterface> GolemMaterial;
	UPROPERTY() TObjectPtr<UMaterialInterface> GolemEyeMaterial;
	/** How many broken pieces may lie about; beyond it the oldest small ones go. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village", meta = (ClampMin = "10")) int32 MaxPieces = 140;
	/** Threads that make a new seed's textures, at most: never more than the processor has cores or the memory room for. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Village", meta = (ClampMin = "0", ClampMax = "16")) int32 TextureThreads = 8;

	/** Whether the networks that make textures and breaks run on the graphics card.  Kept for the next time; not while the village is made. */
	UFUNCTION(BlueprintCallable, Category = "Village") void SetNetworksOnCard(bool bOnCard);
	UFUNCTION(BlueprintPure, Category = "Village") bool AreNetworksOnCard() const { return bNetworksOnCard; }

	/** Makes the village of a seed, in place of the one that is there. */
	UFUNCTION(BlueprintCallable, Category = "Village") void Build(int64 NewSeed);
	/** The same for a kind of place, which is the actor's from then on.  Build(seed) alone keeps the kind it has. */
	UFUNCTION(BlueprintCallable, Category = "Village") void BuildPlace(EVillagePlace NewPlace, int64 NewSeed);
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
	/** What the hands would do with what is looked at, and doing it: a loose piece is taken up, a door or shutter opens or shuts, a brick
	 *  with little left to hold it is pulled out of its wall, a light board is taken off.  What is taken is then carried to where it is told each frame. */
	FVillageGrip Feel(const FVector& Eyes, const FVector& Way, double Reach) const;
	bool Use(const FVillageGrip& Grip, const FVector& Way);
	/** A push with both hands: loose pieces slide, doors fly open, rotten wood gives way.  True if it met something. */
	bool Shove(const FVector& Eyes, const FVector& Way, double Reach);
	static constexpr double MostKg = 120.0;                            // what can be carried
	static constexpr double MostPull = 60.0;                           // and pulled out of a wall
	UFUNCTION(BlueprintCallable, Category = "Village") void Carry(const FVector& To, const FRotator& Turn, float DeltaTime);
	UFUNCTION(BlueprintCallable, Category = "Village") void LetGo(const FVector& Push);
	UFUNCTION(BlueprintPure, Category = "Village") bool IsCarrying() const { return Held != INDEX_NONE; }
	double CarriedKg() const;
	/** How far what is carried reaches from its middle along a direction, in cm. */
	double CarriedReach(const FVector& Along) const;

	// For the golems: things light enough for them, which they pick up, carry and put down, and what is coming down.
	struct FLight { int32 Piece = INDEX_NONE; FVector At = FVector::ZeroVector; double Kg = 0.0; uint8 Of = 0; };
	void FindLight(const FVector& Near, double Far, double LeastKg, double MostKg, TArray<FLight>& Out, bool bWood = false) const;
	/** For a worker golem: something of its stuff that it can stand before and strike.  What is loose comes before what stands. */
	struct FQuarry { int32 Panel = INDEX_NONE, Piece = INDEX_NONE, Rest = INDEX_NONE, Plant = INDEX_NONE; FVector At = FVector::ZeroVector, Stand = FVector::ZeroVector, Eave = FVector::ZeroVector, Down = FVector::ZeroVector; bool bEave = false; TArray<FVector> Way; };     // a roof is out of reach: its worker strikes the wall below, and the eave above comes loose
	bool FindQuarry(uint8 Stock, const FVector& From, const FVector& Near, double Far, const TArray<FVector>& Not, FQuarry& Out, bool& bMore) const;       // bMore: it has not looked everywhere yet; ask again
	bool IsQuarryThere(const FQuarry& Q) const;
	/** What this is to a worker of that stuff, if it can break it; and a place that nobody small gets through for a while. */
	bool QuarryOf(const UPrimitiveComponent* C, uint8 Of, FQuarry& Out) const;
	void ShutWay(const FVector& At) const;

	// Building: walls, floors and such of one stuff, set up by the person.  Each stands as one thing, breaks where it is struck, and falls
	// when nothing carries it.
	enum EBuild : int32 { Block, LowWall, Wall, Doorway, Window, Pillar, Floor, Steps, NumBuilds };
	static const TCHAR* BuildName(int32 Shape);
	static FVector BuildSize(int32 Shape);                             // along it, through it, and up
	/** What it weighs, which is what it costs. */
	double BuildKg(uint8 Stock, int32 Shape) const;
	/** Where it would stand if one built where one looks, a quarter or part of a turn round, next to what is built there already.  False, and why, if it cannot. */
	bool PlaceBuild(int32 Shape, const FVector& Eyes, const FVector& Way, int32 Turn, FTransform& Out, FString& Why) const;
	int32 Build(uint8 Stock, int32 Shape, const FTransform& At, const TArray<uint8>* Cells = nullptr);
	/** The built thing looked at, or none; and taking it down.  Its whole weight comes back. */
	int32 BuiltAhead(const FVector& Eyes, const FVector& Way, double Reach) const;
	double TakeDown(int32 Piece, uint8& Stock);
	void ShowGhost(uint8 Stock, int32 Shape, const FTransform& At);
	void HideGhost();
	struct FBuilt { uint8 Stock = 0; int32 Shape = 0; FTransform At; TArray<uint8> Cells; };       // cells: only if something of it is gone
	void GetBuilt(TArray<FBuilt>& Out) const;
	int32 NumBuilt() const;
	double Weight(int32 Piece) const { return Pieces.IsValidIndex(Piece) ? Pieces[Piece].Kg : 0.0; }
	uint32 BuiltChanges = 0;
	static constexpr int32 MostBuilt = 200;
	void AddDust(const FVector& At, const FVector& Out, int32 Of, double Much);
	double LooseKg() const;                                           // what all the loose pieces weigh, without what is built
	/** Powder goes off: what is within the radius (in cm) flies outwards, and what it held up comes down. */
	void Blast(const FVector& At, double Radius);
	/** Something solid of one stuff is let go: a crate to throw, a boulder. */
	UVillageMeshComponent* LetFall(uint8 Stock, const FVector& Size, const FVector& At, const FVector& Speed);
	/** Takes a loose thing out of the world. */
	void TakeAway(const UVillageMeshComponent* Thing);
	int32 NumBuiltNear(const FVector& At, double Far) const;
	/** What was built within `Far` of `At` belongs to the village from now on. */
	void GiveAway(const FVector& At, double Far);
	bool IsGiven(int32 Piece) const { return Pieces.IsValidIndex(Piece) && Pieces[Piece].bGiven; }
	/** What has been broken off the village so far, in kg, and what still stands of some of its panels. */
	double GetBrokenKg() const { return BrokenKg; }
	double StandingKg(const TArray<int32>& Panels) const;
	/** Its houses and garden walls.  Where a building stands on a frame, the columns that stand on the ground: one of them cut brings down what it carried. */
	struct FColumn { int32 Panel = INDEX_NONE; FVector At = FVector::ZeroVector; double Kg = 0.0; };
	struct FSite { FString Name; FVector Middle = FVector::ZeroVector, Door = FVector::ZeroVector; TArray<int32> Panels; TArray<FColumn> Columns; double Kg = 0.0; uint8 Stock = 0; bool bHouse = false; };
	void GetSites(TArray<FSite>& Out) const;
	FVector GetSquare() const;
	/** So many kilograms of a stuff fall in pieces from here: a golem that was smashed. */
	void Scatter(const FVector& At, uint8 Stock, double Kg, int32 Parts, const FVector& Push);
	/** A way for something small over the land, round walls and fences, to whichever of these places costs least (its way and its own number, in cm): which one,
	 *  and the corners it goes by, the last of them where it ends.  INDEX_NONE if there is none, or a very long one. */
	int32 FindWay(const FVector& From, const TArray<TPair<FVector, double>>& To, TArray<FVector>& Out, bool& bMore) const;
	bool IsWayFree(const FVector& From, const FVector& To) const;
	/** Where a blow from here meets a loose thing that is somebody's quarry; false if there is no such place within reach. */
	bool AimAt(const FQuarry& Q, const FVector& Eyes, double Reach, FVector& At) const;
	/** Takes away a piece that a golem carries.  What it weighed, and what it was of. */
	double RemoveTaken(int32 Piece, uint8& Of);
	bool TakeUp(int32 Piece);
	void MoveTaken(int32 Piece, const FTransform& Middle);
	void PutDown(int32 Piece, const FVector& Speed);
	void FindFalling(TArray<FVector>& Out) const;
	/** Takes a loose thing out of the world, the one in the hands if there is one.  What it weighed, and what it was of.
	 *  `bCleared` tells that it was of a stuff of another kind of place that no account takes: it is gone all the same, so that it
	 *  does not lie about for ever, and nothing is to be credited for it.  A village's earth and straw stay where they lie, for 0 kg. */
	double Remove(const FVillageGrip& Grip, uint8& Of, bool& bCleared);
	/** Whether Remove would only clear that thing away, for nothing: so that nobody is promised the bank for it. */
	bool IsWorthNothing(const FVillageGrip& Grip) const;
	/** Whether Remove would leave that thing where it lies, for nothing (a village's earth and straw): no key is promised for it. */
	bool IsLeftLying(const FVillageGrip& Grip) const;
private:
	/** The stuff of the thing that Remove would take: for the two questions above. */
	uint8 StuffToRemove(const FVillageGrip& Grip) const;
public:

	/** Whether a body fits in somewhere.  Given `Out`, loose pieces in its way are told to let it through, and `Out` gets the way out of the walls it is in. */
	bool MakeRoom(const FVector& At, float Radius, float HalfHeight, FVector* Out, FString* What = nullptr);
	/** Someone who pushes on but does not move: loose pieces that touch them let them through. */
	void LetThroughNear(const FVector& At, float Radius, float HalfHeight);
	/** For tests: something of a kind that hands can use, and where to stand before it. */
	bool FindGrip(EVillageGrip What, int32 Skip, FTransform& View);

	/** Blows and falls still being worked out. */
	UFUNCTION(BlueprintPure, Category = "Village") bool IsBusy() const;
	bool AreWallsBusy() const { return Running.IsValid() && !RunningWork.Stones.Num(); }       // another thread is changing them: do not look into them now
	UFUNCTION(BlueprintPure, Category = "Village") int32 NumPieces() const { return NumLoose; }
	UFUNCTION(BlueprintPure, Category = "Village") int32 NumMoving() const;
	/** Of the last blow: how long the worker took and how long the game thread took to put it in place, in milliseconds. */
	UFUNCTION(BlueprintPure, Category = "Village") double GetWorkMs() const { return WorkMs; }
	UFUNCTION(BlueprintPure, Category = "Village") double GetPlaceMs() const { return PlaceMs; }
	/** For tests and pictures: a place in front of the middle of a wall of a building, and the way to look at it. */
	UFUNCTION(BlueprintCallable, Category = "Village") FTransform GetViewOf(int32 Building, int32 Wall, double Distance) const;
	/** A place to stand before some part of a kind and a front material (any if below 0), with `MostAbove` one where the eyes are
	    at most so far above the ground; and one inside a house. */
	bool FindPart(int32 KindOf, int32 Front, double Distance, FTransform& View, double MostAbove = 0.0) const;
	/** How finely the height maps are followed (the materials' "Steps"). */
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
	DECLARE_MULTICAST_DELEGATE_TwoParams(FOnHinge, const FVector&, double /* seconds */);
	FOnHinge OnHinge;                            // a door begins to swing
	DECLARE_MULTICAST_DELEGATE_OneParam(FOnFell, const FVector&);
	FOnFell OnFell;                              // a tree begins to fall
	DECLARE_MULTICAST_DELEGATE_ThreeParams(FOnBumped, const FVector& /* from where */, const FVector& /* its speed */, double /* kg */);
	FOnBumped OnBumped;                          // something loose has run into the person
	/** For tests: where to stand before a tree or bush, the `Skip`-th nearest to a place. */
	bool FindPlant(bool bBush, int32 Skip, const FVector& From, FTransform& View) const;
	/** For tests: something light enough to take up that fell by itself, before the player came or since, and where to stand before it. */
	bool FindFallen(bool bLongAgo, int32 Skip, FTransform& View);
	int32 NumRests() const;
	/** For tests: lets a heavy piece of a wall fall on a place. */
	bool DropOn(const FVector& At, double Side);
	/** A view of an open shutter of a house, from before its wall. */
	bool FindShutter(int32 House, int32 Skip, double Distance, FTransform& View) const;
	/** How many loose pieces reach into another one, and how many into a part of the village; -1 while something is being worked out. */
	void CountClipping(int32& Each, int32& Built) const;

	virtual void Tick(float DeltaTime) override;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

	/** For actors that are something else than a village (SliceKit's ABreakableStructure): what makes their plan, on a worker thread.
	 *  They have no land, leave the rest of the level alone, and share networks and textures with each other. */
	virtual TFunction<void(village::Plan&)> GetPlanner() const { return nullptr; }
	/** Something came off: how many pieces, and about where. */
	virtual void PiecesCameOff(int32 Num, const FVector& At) {}
	/** It stands. */
	virtual void Placed() {}
	/** Everything hangs on this, in the axes of the world. */
	UPROPERTY(Transient) TObjectPtr<USceneComponent> Root;

private:
	friend class AVillageGolemKeeper;             // it takes loose pieces up and raises dust
	mutable TMap<FIntPoint, double> WayShut;           // where nothing small can walk although the plan has nothing there, and until when that is believed
	mutable TMap<const village::Slab*, TPair<int32, uint8>> SlabStuff;      // what each part is mostly made of, and how many cells it had then
	bool bLand = true;                         // a village; not a structure of somebody's own
	TWeakObjectPtr<AVillageActor> Lender;      // another structure, whose textures these are, while it still makes them
	AVillageActor* FindLender(bool bSameSeed) const;
	struct FPiece
	{
		TWeakObjectPtr<UVillageMeshComponent> Part;
		std::shared_ptr<village::Slab> Slab;       // what it is a piece of: a slab, or
		std::shared_ptr<village::TreePart> Tree;   // a tree, with leaves that hang on it
		TWeakObjectPtr<UVillageMeshComponent> Leaves;
		FVector Along = FVector::ZeroVector;       // the way its trunk points, if it has one
		int32 Apart = 0;                           // how often it was pushed out of another
		int32 Blows = 0, Leaned = 0;               // how often it has broken what it fell on, and slid on because it leaned
		double Bump = -9.0;
		FVector Origin = FVector::ZeroVector;      // where its zero lay when it was still in the wall
		double Volume = 0.0, Still = 0.0, Born = 0.0, Knock = 0.0;
		FVector RestAt = FVector::ZeroVector;      // where it was when it last left its place or turned,
		FQuat RestTurn = FQuat::Identity;          // how it lay then,
		double Rested = 0.0;                       // and for how long it has stayed so: see Tick on pieces that tremble
		FVector Speed = FVector::ZeroVector;       // a frame ago: a sudden change is a knock against something
		bool bFrozen = false, bThrough = false;
		bool bUnderfoot = false;                   // the person stands on it, or did until a moment ago: their shell does not push it
		bool bTaken = false;                       // a golem carries it
		bool bKeep = false;                        // never taken away to make room for newer pieces: see LetFall
		bool bGiven = false;                       // built for a job: it is not taken back for its weight
		int32 Built = INDEX_NONE;                  // the person set it up: which shape,
		uint8 Stock = 0;                           // of what,
		FTransform BuiltAt;                        // and where.  Once it has fallen it is a piece like any other.
		double Kg = 0.0;                           // what it weighs.  The physics give the smallest chips more, so that they fall well.
		bool bPassing = false;                     // the person may pass through it until they are clear of it
	};
	/** A door on its way, in a part of its own.  At rest it belongs to its house. */
	struct FSwing { int32 Panel = INDEX_NONE; TWeakObjectPtr<UVillageMeshComponent> Part; double Start = 0.0, From = 0.0, To = 0.0, Now = 0.0, Time = 0.0, Took = 1.0, Waited = 0.0; bool bDone = false; };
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
	bool bPowder = false, bFewSteps = false;                // a blast went off in this village; physics takes fewer steps under its heap
	struct FPuff { FVector At, Way; FLinearColor Color; float Age = 0.0f, Life = 1.0f, Size = 20.0f, Grow = 60.0f, Turn = 0.0f, Salt = 0.0f, Thick = 0.5f; };
	struct FWork
	{
		int32 Panel = INDEX_NONE, Piece = INDEX_NONE;       // a blow on a wall, on a loose piece, or neither: see what falls
		double U = 0.0, V = 0.0, Angle = 0.0, Power = 1.0, At = 0.0;
		bool bBack = false, bAhead = false;                 // bAhead: worked out before the blow lands
		bool bBuilt = false;                                // the piece was built by the person and stands
		village::Tool Tool = village::Tool::Hammer;
		FVector Way = FVector::ForwardVector, Hit = FVector::ZeroVector;
		std::vector<int> Touched;
		std::shared_ptr<village::Slab> Slab;
		double Blast = 0.0;                                 // powder: how far it reaches
		bool bPull = false;                                 // by hand, not with a tool
		int32 Door = INDEX_NONE;                            // a door leaves its house to swing, or (bHome) is back at rest, `Angle` open
		bool bHome = false;
		double Took = 1.0, Aim = 0.0;                       // how long it will swing, and how far
		TArray<int32> Stones;                               // faces whose stones are to be made (2 x panel, + 1 for the back)
		int32 Plant = INDEX_NONE;                           // a tree or a bush that stands, or
		std::shared_ptr<village::TreePart> Tree;            // a part of one that lies about; `Local` and `LocalWay`: the blow as the tree grew
		village::V3 Local, LocalWay;
		bool IsDeed() const { return Panel != INDEX_NONE || Slab || Door != INDEX_NONE || Plant != INDEX_NONE || Tree || Blast > 0.0; }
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

	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Groups;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageBody>> Bodies;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Grounds;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Loose;
	UPROPERTY(Transient) TMap<int32, TObjectPtr<UVillageMeshComponent>> Stones;      // near by, the stones of the walls stand out of them, face by face
	double StonesClock = 0.0;
	void TickStones(double Now);
	void SetStones(int32 Face, const FVillageMeshPtr& Mesh);
	/** Trees that have been struck stand as parts of their own; the others belong to their square of the land. */
	struct FStanding { TWeakObjectPtr<UVillageMeshComponent> Wood, Leaves; };
	TMap<int32, FStanding> Standing;
	TMap<int32, FStanding> Greens;             // of every square of the land
	TSet<int32> Bared;                         // bushes that are cut
	TWeakObjectPtr<UVillageBody> EdgePart;     // the trunks, and the rim of the map
	int32 PlantAt(const FVector& Eyes, const FVector& Way, double Reach, const FHitResult* Hit, FVector& At) const;
	void SetGreen(FStanding& Parts, const FVector& At, const FVillageMeshPtr& Wood, const FVillageMeshPtr& Leaves);
	double CrashClock = 0.0, LastBump = -9.0;
	/** What fell before the player came is drawn house by house and only stands in the way.  Whatever is touched becomes a loose piece like any other. */
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> RestParts;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageBody>> RestBodies;
	int32 WakeRest(int32 Rest);
	void WakeHit(FHitResult& Hit);
	void Crash(FPiece& Q, const FVector& Was, double Hit);
	void TickBumps(double Now);
	TArray<FSwing> Swings;
	void TickSwings(float DeltaTime);
	bool SwingDoor(int32 Panel, double To, double Took);
	void DropSwing(int32 Panel);
	void LetThrough(int32 Index, const FVector& Away);
	bool MeetsBody(const FVector& At, float Radius, float HalfHeight, const UPrimitiveComponent* Part) const;
	bool BodyOfPerson(FVector& At, float& Radius, float& HalfHeight) const;
	mutable FVillageGrip Felt;
	double HeldAt = 0.0;
	/** The loose piece the person stands on is brought to rest, so that it does not carry, turn or throw them. */
	void TickFooting(float DeltaTime);
	int32 Underfoot = INDEX_NONE;
	double Steady = 0.0;                        // how long it has hardly moved
	bool IsClearOfWall(const FPiece& Q, float DeltaTime) const;
	void Hold(int32 Index);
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
	uint64 TexturesToMake = 0;                  // a bit for every slice that is due and that no thread has been given yet
	bool bPlanTextures = false;                 // the plan has been asked what the place is made of beside the village's materials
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
	bool PushApart(int32 I);
	bool PushOut(int32 I);
	void WakeOn(const FBox& Was);                 // what lay on something that has gone or changed moves again
	void TickCrumbs(float DeltaTime);
	void TickDust(float DeltaTime);
	void TickKnocks(double Now);                 // what lands is heard, and raises dust
	UVillageMeshComponent* NewPart(UMaterialInterface* With);
	std::shared_ptr<village::Slab> SlabFor(uint8 Stock, int32 Shape);
	TWeakObjectPtr<UVillageMeshComponent> Ghost;
	int32 GhostOf = INDEX_NONE;
	TArray<float> Standing3;                     // what each panel weighs now
	double BrokenKg = 0.0;
	double PanelKg(int32 Panel) const;
	bool Trace(const FVector& Eyes, const FVector& Way, double Reach, FHitResult& Hit) const;
};
