// The wrecking day: a game of ten minutes in the village.  Destruction starts small and grows, from a light hammer to a boulder out of the
// sky, and there are always more jobs open than one person can do, each with its own clock: one has to choose.
// The rules only; keys and menus are in VillageGame.cpp.  docs/wrecking-day.md says how it plays.
#pragma once

#include "CoreMinimal.h"
#include "VillageActor.h"
#include "VillageGolem.h"

class AVillageController;
class AVillageGolemKeeper;
class AVillageHUD;
class UVillageMeshComponent;

class VILLAGE_API FVillageRush
{
public:
	FVillageRush(AVillageController* InPlayer, AVillageActor* InVillage, AVillageGolemKeeper* InKeeper);

	/** `Seconds` pass.  Gives false once the day is over. */
	bool Tick(double Seconds, const FVector& Eyes, const FVector& Way);

	static constexpr double Whole = 600.0;                      // seconds
	static constexpr int32 MostLevel = 5;
	static constexpr double MostAdded = 180.0;                  // seconds that won jobs can add to a day
	static double LevelAt(int32 Level);                         // kg to have broken
	static const TCHAR* LevelName(int32 Level);

	// What the person has in hand.
	double ToolPower() const;
	double SwingSpeed() const { return bQuick ? 0.75 : 1.0; }
	bool Throw(const FVector& Eyes, const FVector& Way);        // a crate of powder
	bool CallBoulder(const FVector& Eyes, const FVector& Way);
	bool HandOver();                                            // an order that can be filled from the bank
	bool HasOrder() const;
	/** The menu was open: what broke meanwhile does not count. */
	void Resume();
	/** The day is over: what still burns or flies is taken away. */
	void End();
	bool Choose(int32 Which);                                   // one of three gifts of a new level

	enum class EJob : uint8 { Wreck, Order, Lost, Fuse, Raise, Count };
	struct FJob
	{
		EJob Kind = EJob::Wreck;
		FString What, Doing;
		FVector At = FVector::ZeroVector;
		double Left = 60.0, Whole = 60.0, Need = 1.0, Done = 0.0, First = 0.0;
		int32 Points = 0;
		uint8 Stock = 0;
		TArray<int32> Panels;
		TWeakObjectPtr<UVillageMeshComponent> Thing;
		double Closed = -1.0;                                   // how long since it was won or lost
		bool bWon = false;
		bool IsOpen() const { return Closed < 0.0; }
	};
	const TArray<FJob>& GetJobs() const { return Jobs; }
	bool Offer(EJob Kind);                                      // a new job of this kind, if the village has a place for it

	void Draw(AVillageHUD& On, float W, float H, float S) const;

	double Left = Whole, Points = 0.0;
	int32 Level = 1, Crates = 0, Won = 0, Missed = 0, Chain = 0, Blasts = 0;
	double Broken() const { return BrokenKg; }
	const TArray<int32>& GetGifts() const { return Gifts; }
	/** Bright flashes, for the screen. */
	struct FFlash { FVector At; double Age = 0.0, Size = 1.0; };
	TArray<FFlash> Flashes;

private:
	TWeakObjectPtr<AVillageController> Player;
	TWeakObjectPtr<AVillageActor> Village;
	TWeakObjectPtr<AVillageGolemKeeper> Keeper;
	TArray<AVillageActor::FSite> Sites;
	TArray<FJob> Jobs;
	TArray<int32> Gifts;                                        // the three on offer
	int32 GiftsDue = 0;
	bool bQuick = false, bStrong = false, bSwift = false, bWide = false;
	double BrokenKg = 0.0, CrateClock = 0.0, BoulderClock = 0.0, OfferClock = 1.0, ChainClock = 0.0, Clock = 0.0, LevelUpAt = -99.0, Added = 0.0;
	EJob Last = EJob::Count;
	FVector Person = FVector::ZeroVector, Looks = FVector::ForwardVector;
	struct FCrate { TWeakObjectPtr<UVillageMeshComponent> Part; FVector At; double Fuse = 2.2, Radius = 120.0; FVector Speed = FVector::ZeroVector; bool bLanded = false; };
	TArray<FCrate> Flying;
	struct FBoulder { TWeakObjectPtr<UVillageMeshComponent> Part; FVector To; double Age = 0.0; };
	TArray<FBoulder> Boulders;

	int32 MostCrates() const { return Level >= 5 ? 4 : Level >= 4 ? 3 : 2; }
	double CrateRadius() const;
	void Boom(const FVector& At, double Radius);
	void Close(FJob& J, bool bWon);
	void NewGifts();
	static const TCHAR* GiftName(int32 Gift);
	static const TCHAR* GiftSays(int32 Gift);
	int32 Pick(bool bHouses, double LeastKg, double Near, double Far) const;
	bool IsTaken(const FVector& At) const;
};
