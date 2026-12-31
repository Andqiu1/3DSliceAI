// The wrecking day: a game of ten minutes in the village.  Destruction starts small and grows, from a light hammer to a boulder out of the
// sky, and there are always more jobs open than one person can do, each with its own clock: one has to choose.
// The rules, and the day's part of the playing screen (Draw); keys are in VillageGame.cpp, menus and sheets in VillageScreens.cpp.
// docs/wrecking-day.md says how it plays.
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
	/** The numbers of a day, a row for each kind of place, so that each can be set by playing it. */
	struct FNumbers
	{
		double LevelKg[MostLevel + 1];                          // kg to have broken for each level, from 1; the first is not used
		double WreckKg[MostLevel], WreckRate[MostLevel];        // something to bring down, by level: how much, and the kg a second that are fair to ask
		double OrderKg[MostLevel];                              // an order, by level
		double PointsPerKg;                                     // what comes off pays a little by itself
		double RankAt[4];                                       // the points from which a day earns the second rank, the third and so on
	};
	static const FNumbers& NumbersOf(EVillagePlace Of);
	/** What a day of so many points is called there: 0, an apprentice's, to 4. */
	static int32 RankOf(EVillagePlace Of, double Points);
	double LevelAt(int32 Level) const;                          // kg to have broken
	static const TCHAR* LevelName(int32 Level);

	// What the person has in hand.
	double ToolPower() const;
	double SwingSpeed() const { return bQuick ? 0.75 : 1.0; }
	bool Throw(const FVector& Eyes, const FVector& Way);        // a crate of powder
	bool CallBoulder(const FVector& Eyes, const FVector& Way);
	bool HandOver();                                            // an order that can be filled from the bank
	bool HasOrder() const;
	/** Every frame while the menu or the bank is open.  What was coming down when it was opened still counts, for a building takes
	 *  some seconds to fall; what breaks after that does not. */
	void Hold(double Seconds);
	/** The menu is closed again. */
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
		double Stood = 0.0;                                     // kg of its building when Hold ceased to count
		double Given = 0.0;                                     // so much of Need fell while the day stood still, and is not paid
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
	/** There is powder, or the level at which it comes by itself: its line on the screen is taken. */
	bool HasPowder() const { return Crates > 0 || Level >= 3; }
	/** A weight as it is read at a glance: kilograms, and tonnes from ten of them on (a block of offices weighs a thousand). */
	static FString Weight(double Kg);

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
	const FNumbers& Numbers;                                    // of the kind of place the day is in
	TArray<AVillageActor::FSite> Sites;
	bool bWalls = false;                                        // the place has walls that stand by themselves: the small jobs of the first levels
	TArray<FJob> Jobs;
	TArray<int32> Gifts;                                        // the three on offer
	int32 GiftsDue = 0;
	bool bQuick = false, bStrong = false, bSwift = false, bWide = false;
	double Skipped = 0.0;                                       // kg that had come off before the day, or while the menu was open
	double HeldFor = 0.0, HeldKg = 0.0;                         // how long the menu has been open, and the kg that had come off when Hold ceased to count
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
