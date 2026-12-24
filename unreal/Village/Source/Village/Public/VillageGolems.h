// The golems in the game, and the bank they are paid from.
//
// AVillageGolem is one golem: a body of stiff parts that turn about their joints, moved by the engine's character movement.
// AVillageGolemKeeper keeps the bank, makes golems, and lets them live: five times a second it tells the plain C++ of
// VillageGolem.h what each of them sees and asks its network, 25 times a second it looks at what their hands meet.
// Nothing here says that they talk, spar or embrace: the networks move them, and what comes of it is read off their bodies.
// Workers cost five times as much.  They look for their own stuff, strike it with their tool and bring it into the bank.
// Bank and golems are kept in Saved/Village/golems.json: they come along into every village.
#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "VillageActor.h"
#include "Tasks/Task.h"
#include <atomic>
#include "VillageGolemRig.h"
#include "VillageGolems.generated.h"

class UVillageMeshComponent;

UCLASS(NotPlaceable)
class VILLAGE_API AVillageGolem : public ACharacter
{
	GENERATED_BODY()
public:
	AVillageGolem(const FObjectInitializer& With);
	static constexpr float Tall = 80.0f;
	static constexpr float Wide = 17.0f;
	/** Builds its body, on another thread; it is seen a few frames later.  `bBorn`: its parts come together out of the ground. */
	void Make(village::Stock Of, uint64 Salt, AVillageActor* Village, bool bBorn, bool bWorker);
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaTime) override;

	village::Stock Stock = village::Stock::OldBrick;
	uint64 Salt = 0;
	FString Called;
	bool bWorker = false;
	// What the keeper tells it.
	double WantTurn = 0.0, WantSpeed = 0.0;
	village::PoseInput Wants;                   // what its mind does with its body
	double Tempo = 1.0;
	village::V3 Shift[2];
	const village::GolemMotion* Motion = nullptr;
	bool bAims = false;
	FVector AimAt = FVector::ZeroVector;        // what it attends to
	bool bHolds = false;
	FVector LookAt = FVector::ZeroVector;
	bool bLooks = false;
	/** Half as wide as this is the stone it carries. */
	double Cracked = 0.0;                       // how much it has been struck; it mends by and by
	double LoadWide = 6.0;
	/** The person holds it up. */
	bool bCarried = false;
	void SetCarried(bool bOn, const FVector& Push = FVector::ZeroVector);
	/** Where a stone in its hands lies. */
	FTransform Hands() const;
	FVector Face() const { return GetActorTransform().TransformPosition(FVector(8.0, 0.0, 57.0 - 0.5 * Tall)); }
	bool IsBorn() const { return Parts.Num() > 0 && Rig.whole(); }
	/** A push in cm/s at a height: its springs feel it, and if `bOff` it is thrown off its feet too. */
	void Knock(const FVector& Push, double High, bool bOff);
	double Time() const { return Clock; }
	/** Its parts go to where it is at once, without waiting for its joints. */
	void Follow();
	/** Its joints, worked out; many golems at the same time, for each touches nothing but itself.  Then its parts are put there. */
	void Pose();
	void Show();
	bool bDue = false;                      // they are to be seen to in this frame
	/** Falls to pieces and puts itself together again elsewhere. */
	void Reform(const FVector& Feet);
	/** Its feelers, while other threads look. */
	FTraceHandle Feelers[village::GolemFeelers];
	village::V2 FeltAt;
	double FeltWay = 0.0;
	bool bFeels = false;
	/** For tests: how far the feet that stand have slid, in cm, and in how many frames one stood. */
	double Slid = 0.0;
	int32 Stood = 0;
	/** For tests: ms that all of them have taken together. */
	static double Spent;
	static double SpentJoints;

private:
	UPROPERTY(Transient) TObjectPtr<USceneComponent> Ground;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Parts;
	UPROPERTY(Transient) TArray<TObjectPtr<UVillageMeshComponent>> Paints;
	UPROPERTY(Transient) TObjectPtr<UVillageMeshComponent> Eyes;
	UPROPERTY(Transient) TObjectPtr<UVillageMeshComponent> ToolPart;
	TArray<int32> PaintOf;
	bool bPlain = false;
	UPROPERTY(Transient) TObjectPtr<UMaterialInstanceDynamic> EyeSkin;
	village::GolemRig Rig;                      // its joints and how they move
	village::RigInput Sensed;
	double EyeHigh = 0.0, Clock = 0.0, Behind = 0.0, Floored = 0.0;
	village::V3 WasSole[2];
	bool bWasDown[2] = {};
	village::RigInput Senses() const;
	/** What the other thread makes: the parts, and the triangles for the graphics card. */
	struct FMade { village::GolemBody Body; FVillageMeshPtr Skin[2][village::NumLimbs], Paint[2][village::NumLimbs], Eyes, Tool; };
	UE::Tasks::TTask<TSharedPtr<FMade, ESPMode::ThreadSafe>> Making;
	TSharedPtr<FMade, ESPMode::ThreadSafe> Looks;       // both of its looks: near by, and plainer from further off
	TWeakObjectPtr<AVillageActor> Village;
	bool bAppears = false;
	void Assemble(const FMade& M);
	bool GroundAt(const village::V3& Near, double& Z, village::V3& Normal) const;
	/** The ground that its feet have asked for lately. */
	struct FStep { village::V3 At, Normal; double Z = 0.0, Feet = 0.0, Until = -1.0; bool bAny = false; };
	mutable FStep Known[4];
	mutable int32 NextKnown = 0;
};

UCLASS(NotPlaceable)
class VILLAGE_API AVillageGolemKeeper : public AActor
{
	GENERATED_BODY()
public:
	AVillageGolemKeeper();
	virtual void Tick(float DeltaTime) override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

	static constexpr int32 Most = 20;
	static constexpr int32 MostWorkers = 5;                 // of all kinds together; workers count as golems too
	static double Price(bool bWorker) { return bWorker ? village::WorkerKg : village::GolemKg; }
	/** `bKeep` false: a test, which neither reads nor writes what the player has. */
	void Begin(AVillageActor* InVillage, bool bKeep);
	/** The player has come to a village: their golems with them. */
	void Arrive(const FVector& At);
	/** Before the village is made anew: they leave it. */
	void Leave();

	double Kg(village::Stock S) const { return Bank[(int32)S]; }
	double TotalKg() const;
	/** Takes a loose thing into the bank for four fifths of its weight.  Gives what was credited, 0 if it cannot be taken.
	 *  A thing of a stuff that no account takes may be cleared away for nothing (AVillageActor::Remove): `Cleared` is then that stuff,
	 *  and NumMaterials in every other case. */
	double Salvage(const FVillageGrip& Grip, village::Stock& Of, village::Material& Cleared);
	void Credit(village::Stock S, double Much) { Bank[(int32)S] += Much; bDirty = true; }
	/** Whether there is enough of a stuff, and room for another golem. */
	bool CanMake(village::Stock S, bool bWorker, FString* Why = nullptr) const;
	AVillageGolem* Buy(village::Stock S, bool bWorker, const FVector& Before, double Yaw);
	/** A golem goes back into the bank, for all that it cost.  Gives how much that was. */
	double Reclaim(int32 I);
	/** One in the hands of the person: it goes where it is told each frame, until it is put down or thrown. */
	bool PickUp(int32 I);
	bool IsCarrying() const { return Carried.IsValid(); }
	int32 CarriedOne() const { return Golems.IndexOfByPredicate([this](const TObjectPtr<AVillageGolem>& G) { return G && G == Carried.Get(); }); }
	void Carry(const FVector& Eyes, const FVector& To, double Yaw);
	void PutDown(const FVector& Push);
	int32 NumWorkers() const;
	/** What workers have brought in since this was last asked, by stuff. */
	bool TakeEarned(TArray<TPair<village::Stock, double>>& Out);
	int32 NumGolems() const { return Golems.Num(); }
	int32 NumOf(village::Stock S, bool bWorker) const;
	AVillageGolem* Golem(int32 I) const { return Golems.IsValidIndex(I) ? Golems[I].Get() : nullptr; }
	/** The golem someone looks at, and what there is to say about it. */
	int32 Seen(const FVector& Eyes, const FVector& Way, double Reach) const;
	FString Describe(int32 I) const;
	/** A push makes it stumble. */
	void Push(int32 I, const FVector& Way);
	/** They come along with the person, or stay about where they are told to. */
	void Call(const FVector& To);
	bool IsFollowing() const { return bFollow; }
	bool IsKeeping() const { return bKeeps; }                      // or another program held the file
	/** The person's tool comes down: better to stand back. */
	void OnSwing() { SwungAt = GetWorld()->GetTimeSeconds(); }

	enum class ESound : uint8_t { Voice, Murmur, Clap, Stone, Step, Born };
	DECLARE_MULTICAST_DELEGATE_FourParams(FOnSound, const FVector&, village::Stock, ESound, double);
	FOnSound OnSound;
	/** For tests: how often each thing has happened (GolemEvent::Kind), and the longest and the mean time a thought took, in ms. */
	int32 Did[village::GolemEvent::Count] = {};
	/** A blow with a tool: it cracks, and after two or three it falls to pieces, which lie there and weigh what it cost.  True if it did. */
	bool Smash(int32 I, const FVector& Way, EVillageTool Tool, double Power);
	/** What the person has built in this village is kept in a file of its own. */
	void WriteBuilt();
	/** For a test: all that is built is written to a file beside the real one, taken down, and read back.  What it weighed before and after. */
	void TryBuilt(double& Before, double& After);
	/** For a game of its own: the bank and the golems of the player wait aside, untouched and safe in their file, and come back after it.
	 *  Call it after Leave. */
	void SetApart(bool bOn);
	bool IsApart() const { return bApart; }
	/** Pays for something, if there is enough. */
	bool Spend(village::Stock S, double Kg);
	double Mined = 0.0;
	double ThoughtMost = 0.0, ThoughtSum = 0.0;
	int32 Thoughts = 0;
	double Spent = 0.0;
	/** For tests: asleep, they and all that moves them stand still. */
	/** What they have done so far, in words. */
	FString Deeds() const;
	void Rouse(bool bAwake, bool bSeen, bool bLives = true, bool bJoints = true);
	bool bNoLives = false, bNoJoints = false;
	const village::GolemYard& GetYard() const { return Yard; }
	bool HasMinds() const { return Minds.valid(); }

private:
	TWeakObjectPtr<AVillageActor> Village;
	UPROPERTY(Transient) TArray<TObjectPtr<AVillageGolem>> Golems;
	village::GolemYard Yard;                    // its souls are in the order of Golems
	village::GolemMinds Minds;
	village::GolemMotion Motion;
	village::Random Dice{ 1 };
	struct FKept { village::Stock Stock; uint64 Salt; FString Called; village::Soul Soul; bool bWorker = false; };
	struct FAside { double Bank[village::NumStocks] = {}; TArray<FKept> Waiting; TArray<float> Fond; bool bFollow = true, bDirty = false; } Aside;
	TArray<FKept> Waiting;                      // golems without a village just now
	TArray<float> KeptFond;                     // how they like each other, row by row
	TArray<int32> Loads;                        // the loose piece each one carries, or INDEX_NONE
	TArray<TWeakObjectPtr<UVillageMeshComponent>> LoadParts;
	TArray<FTransform> LoadFrom;                // where it was when it was taken,
	TArray<double> LoadAt;                      // and when
	TArray<int32> Stones;                       // of the yard's stones, which pieces they are
	TArray<double> Lost;                        // since when it has been away from the others
	/** What a worker is after. */
	struct FWork
	{
		AVillageActor::FQuarry Q;
		bool bHas = false;
		TArray<FVector> Not;                    // places it could not get to
		double Next = 0.0, Tries = 0.0, Checks = 0.0, Bags = -1.0, Least = 1.0e9, Idle = 0.0;     // when it looks again; how long it has come no nearer; when to see whether something is left; when what it holds goes into the bank
		TMap<int32, double> Tried, Shuns;       // how long it has been about a stone; until when it leaves one alone that it could not get
		double Gathers = -1.0, Blocked = 0.0;   // until when it picks up what its blows brought down; for how long it has walked and come nowhere
		int32 Struck = 0, Takes = 0;            // blows since it last picked anything up; how many pieces it will still take
		int32 Blows = 0, Vain = 0, Looks = 0;              // blows that it has struck there; how often it has looked for nothing
	};
	TArray<FWork> Works;
	bool bHunted = false;
	double NextSpot = 0.0;
	void Stow(int32 I);
	int32 MindsOf(bool bWorker) const;
	int32 FirstMind(village::Stock S, bool bWorker) const;
	TArray<double> Speaks;                      // when each may be heard again
	TArray<uint8> Guided;
	TWeakObjectPtr<AVillageGolem> Carried;
	double Earned[village::NumStocks] = {};
	double StruckAt = -9.0;
	int32 Beats = 0;
	std::vector<village::GolemEvent> Events;
	double Bank[village::NumStocks] = {};
	bool bKeeps = false, bDirty = false;
	double Clock = 0.0, KeepClock = 0.0, SwungAt = -9.0, CalledAt = -99.0;
	double Settled = 0.0;
	bool bFollow = true;
	FVector Home = FVector::ZeroVector, Middle = FVector::ZeroVector, HeapAt = FVector::ZeroVector;      // the zero of the yard's metres; about where they keep; and their heap of stones
	uint64 Made = 0;
	AVillageGolem* Spawn(const FKept& K, const FVector& Feet, double Yaw, bool bBorn);
	bool FreeSpot(const FVector& Near, double Far, FVector& Feet) const;
	void Think();
	void Beat();
	void Settle();
	void Hunt(int32 I);
	uint32 BuiltSeen = 0;
	double BuiltClock = 0.0;
	bool bTryBuilt = false, bApart = false, bKept = false;
	FString BuiltFile() const;
	void ReadBuilt();
	void Heed(int32 I);
	void Unblock(int32 I);
	void Blow(int32 I);
	void Tell(const village::GolemEvent& E);
	void Feel(int32 I);
	void Felt();
	void Drop(int32 I);
	bool IsLoad(int32 I) const;
	void Forget(int32 I);
	void Keep(TArray<FKept>& Out, TArray<float>& Fond) const;
	void Read();
	/** `bNow`: it is in the file when this returns; otherwise another thread writes it. */
	void Write(bool bNow = true);
	UE::Tasks::FTask Writing;
	TSharedRef<std::atomic<bool>> WriteFailed = MakeShared<std::atomic<bool>>(false);
	FString File() const;
	village::V2 Flat(const FVector& P) const { return { (P.X - Home.X) / 100.0, (P.Y - Home.Y) / 100.0 }; }
};
