#include "VillageRush.h"

#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "Engine/World.h"
#include "VillageGame.h"
#include "VillageGolems.h"
#include "VillageMesh.h"

using namespace village;

namespace
{
	/** The step in which a weight is written: a kilogram, from ten tonnes on a tenth of a tonne, from a hundred a whole one. */
	double WeightStep(double Kg) { return Kg < 10000.0 ? 1.0 : Kg < 100000.0 ? 100.0 : 1000.0; }
	/** A weight as it is read at a glance: kilograms, and tonnes from ten of them on (a block of offices weighs a thousand). */
	FString Weight(double Kg)
	{
		if (Kg < 10000.0) return FString::Printf(TEXT("%.0f kg"), Kg);
		return Kg < 100000.0 ? FString::Printf(TEXT("%.1f t"), Kg / 1000.0) : FString::Printf(TEXT("%.0f t"), Kg / 1000.0);
	}
	/** How far of how much, both in the unit of the whole.  What is done is never rounded up: it reads "200 of 200 t" only when it
	    is so.  For that the whole has to be a number of its steps, as the levels are and as a job's weight is made to be. */
	FString WeightOf(double Done, double Whole)
	{
		const double Step = WeightStep(Whole), Down = FMath::Clamp(Step * FMath::FloorToDouble(Done / Step + 1.0e-6), 0.0, Whole);
		if (Whole < 10000.0) return FString::Printf(TEXT("%.0f of %.0f kg"), Down, Whole);
		return Whole < 100000.0 ? FString::Printf(TEXT("%.1f of %.1f t"), Down / 1000.0, Whole / 1000.0) : FString::Printf(TEXT("%.0f of %.0f t"), Down / 1000.0, Whole / 1000.0);
	}
}

const FVillageRush::FNumbers& FVillageRush::NumbersOf(EVillagePlace Of)
{
	// A block of concrete weighs 400 to 1800 tonnes, a park 7000 and more, and one column cut on the ground brings down 20 to
	// 260 of them (a tenth of its block on average): among offices the levels and the jobs ask for more, and a tonne is worth
	// less.  With light tools there is glass, furniture, brick and thin concrete to break there, about 15 kg a second for someone
	// who keeps at it, as in a village: the first two levels ask what they ask there.  A column takes a pickaxe swung hard some
	// forty times on the first level, which gives powder at once but not more: the fourth level is beyond what one column
	// carries.  With powder a job asks for two or three columns, then four, then six or so, and a charge at a column brings
	// down three to five tonnes a second for someone who goes from one to the next: the numbers were set so that the tour's
	// player (the deed play) has as hard a day here as in a village.
	static const FNumbers Table[] = {
		{ { 0, 0, 800, 2500, 30000, 110000 }, { 150, 500, 6000, 13000, 28000 }, { 6, 13, 130, 250, 450 }, { 50, 90, 150, 240, 360 }, 0.010, { 1500, 3500, 6000, 9000 } },
		{ { 0, 0, 800, 2500, 300000, 1500000 }, { 250, 900, 200000, 400000, 650000 }, { 8, 18, 4000, 5500, 7000 }, { 50, 90, 150, 240, 360 }, 0.0004, { 1500, 3500, 6000, 9000 } } };
	static_assert((int32)UE_ARRAY_COUNT(Table) == (int32)village::Place::Count, "numbers for every kind of place");
	return Table[(int32)Of < (int32)UE_ARRAY_COUNT(Table) ? (int32)Of : 0];
}
int32 FVillageRush::RankOf(EVillagePlace Of, double Points)
{
	const FNumbers& N = NumbersOf(Of);
	int32 Rank = 0;
	while (Rank < (int32)UE_ARRAY_COUNT(N.RankAt) && Points >= N.RankAt[Rank]) ++Rank;
	return Rank;
}
double FVillageRush::LevelAt(int32 L) const { return Numbers.LevelKg[FMath::Clamp(L, 1, MostLevel)]; }
const TCHAR* FVillageRush::LevelName(int32 L) { static const TCHAR* N[] = { TEXT("Light hands"), TEXT("Big hammer"), TEXT("Powder"), TEXT("Thunder"), TEXT("Mountain") }; return N[FMath::Clamp(L, 1, MostLevel) - 1]; }

FVillageRush::FVillageRush(AVillageController* InPlayer, AVillageActor* InVillage, AVillageGolemKeeper* InKeeper) : Player(InPlayer), Village(InVillage), Keeper(InKeeper), Numbers(NumbersOf(InVillage->PlaceKind))
{
	Village->GetSites(Sites);
	bWalls = Sites.ContainsByPredicate([](const AVillageActor::FSite& Q) { return !Q.bHouse; });
	BrokenKg = 0.0;
}

double FVillageRush::ToolPower() const { static const double P[] = { 0.8, 1.2, 1.35, 1.5, 1.7 }; return P[Level - 1] * (bStrong ? 1.35 : 1.0); }
double FVillageRush::CrateRadius() const { return (Level >= 5 ? 230.0 : Level >= 4 ? 190.0 : Level >= 3 ? 145.0 : 80.0) * (bWide ? 1.25 : 1.0); }       // before powder is one's own, a found crate is a small charge

bool FVillageRush::Throw(const FVector& Eyes, const FVector& Way)
{
	if (Crates < 1 || !Village.IsValid()) return false;
	UVillageMeshComponent* C = Village->LetFall((uint8)Stock::Timber, FVector(32, 28, 32), Eyes + Way * 75.0, Way * 720.0 + FVector(0, 0, 170));
	if (!C) return false;
	--Crates;
	Flying.Add({ C, C->GetComponentLocation(), 2.2, CrateRadius(), Way * 720.0, false });
	return true;
}

bool FVillageRush::CallBoulder(const FVector& Eyes, const FVector& Way)
{
	if (Level < 5 || BoulderClock > 0.0 || !Village.IsValid()) return false;
	FHitResult Hit;
	FCollisionQueryParams Q(SCENE_QUERY_STAT(VillageBoulder), false, Player.IsValid() ? Player->GetPawn() : nullptr);
	if (!Village->GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + Way * 9000.0, ECC_Visibility, Q)) return false;
	UVillageMeshComponent* C = Village->LetFall((uint8)Stock::GreyStone, FVector(176, 150, 160), Hit.ImpactPoint + FVector(0, 0, 3600), FVector(0, 0, -3000));
	if (!C) return false;
	Boulders.Add({ C, Hit.ImpactPoint, 0.0 });
	BoulderClock = bSwift ? 26.0 : 45.0;
	return true;
}

void FVillageRush::Boom(const FVector& At, double Radius)
{
	++Blasts;
	Village->Blast(At, Radius);
	Flashes.Add({ At, 0.0, Radius / 120.0 });
	if (Player.IsValid()) Player->OnBoom(At, Radius);
	// Whoever of the golems is near is thrown over.
	for (int32 I = Keeper.IsValid() ? Keeper->NumGolems() - 1 : -1; I >= 0; --I)
		if (const AVillageGolem* G = Keeper->Golem(I); G && FVector::Dist(G->GetActorLocation(), At) < 1.6 * Radius) Keeper->Push(I, (G->GetActorLocation() - At).GetSafeNormal());
	// Powder sets powder off.
	for (FCrate& C : Flying) if (FVector::Dist(C.At, At) < 1.2 * Radius) C.Fuse = FMath::Min(C.Fuse, 0.12);
	for (FJob& J : Jobs) if (J.IsOpen() && J.Kind == EJob::Fuse && FVector::Dist(J.At, At) < Radius) J.Left = FMath::Min(J.Left, 0.12);
}

bool FVillageRush::HasOrder() const { return Jobs.ContainsByPredicate([](const FJob& J) { return J.IsOpen() && J.Kind == EJob::Order; }); }

void FVillageRush::Resume() { if (Village.IsValid()) BrokenKg = Village->GetBrokenKg(); }

void FVillageRush::End()
{
	if (!Village.IsValid()) return;
	for (const FCrate& C : Flying) if (C.Part.IsValid()) Village->TakeAway(C.Part.Get());
	for (const FBoulder& B : Boulders) if (B.Part.IsValid()) Village->TakeAway(B.Part.Get());
	for (const FJob& J : Jobs) if (J.IsOpen() && J.Kind == EJob::Fuse && J.Thing.IsValid()) Village->TakeAway(J.Thing.Get());
	Flying.Reset();
	Boulders.Reset();
}

bool FVillageRush::HandOver()
{
	for (FJob& J : Jobs)
		if (J.IsOpen() && J.Kind == EJob::Order && Keeper.IsValid() && Keeper->Spend((Stock)J.Stock, J.Need)) { Close(J, true); return true; }
	return false;
}

void FVillageRush::Close(FJob& J, bool bWon)
{
	J.Closed = 0.0;
	J.bWon = bWon;
	if (!bWon) { ++Missed; return; }                            // a job one decided against costs nothing but its points
	++Won;
	Chain = ChainClock > 0.0 ? Chain + 1 : 1;
	ChainClock = 45.0;
	const double Times = 1.0 + 0.25 * FMath::Min(Chain - 1, 8);
	Points += J.Points * Times;
	const double More = FMath::Min(15.0, MostAdded - Added);
	Added += More;
	Left += More;
	// What was built for a job stays: it cannot be taken back for its weight.
	if (J.Kind == EJob::Raise && Village.IsValid()) Village->GiveAway(J.At, 700.0);
	const FString Row = Chain > 1 ? FString::Printf(TEXT(" (x%.2f)"), Times) : FString(), Time = More > 0.0 ? FString::Printf(TEXT(", %.0f seconds more"), More) : FString();
	if (Player.IsValid()) Player->Tell(FString::Printf(TEXT("%s: +%.0f points%s%s"), *J.What, J.Points * Times, *Row, *Time), FLinearColor(0.80f, 0.95f, 0.66f));
}

// ---- Gifts ---------------------------------------------------------------------------------------------------------------------

const TCHAR* FVillageRush::GiftName(int32 G)
{
	static const TCHAR* N[] = { TEXT("Strong arm"), TEXT("Quick hands"), TEXT("A worker"), TEXT("One more minute"), TEXT("A full cart"), TEXT("Swift powder"), TEXT("Wide blasts"), TEXT("Patience") };
	return N[G];
}
const TCHAR* FVillageRush::GiftSays(int32 G)
{
	static const TCHAR* N[] = { TEXT("tools hit a third harder"), TEXT("tools swing a third faster"), TEXT("joins you and brings in its stuff"), TEXT("on the clock of the day"), TEXT("300 kg of a stuff that no order asks for"), TEXT("crates and boulder come back sooner"), TEXT("powder reaches a quarter further"), TEXT("40 seconds more for every open job") };
	return N[G];
}

void FVillageRush::NewGifts()
{
	TArray<int32> All = { 2, 3, 4, 7 };
	if (!bStrong) All.Add(0);
	if (!bQuick) All.Add(1);
	if (Level >= 3 && !bSwift) All.Add(5);
	if (Level >= 3 && !bWide) All.Add(6);
	Gifts.Reset();
	while (Gifts.Num() < 3) { const int32 K = FMath::RandHelper(All.Num()); Gifts.Add(All[K]); All.RemoveAt(K); }
}

bool FVillageRush::Choose(int32 Which)
{
	if (!Gifts.IsValidIndex(Which) || !Keeper.IsValid() || !Village.IsValid()) return false;
	const int32 G = Gifts[Which];
	// Of a stuff that no open order asks for: a gift does not do a job.
	TArray<uint8> May;
	for (const AVillageActor::FSite& Q : Sites)
		if (!Jobs.ContainsByPredicate([&](const FJob& J) { return J.IsOpen() && J.Kind == EJob::Order && J.Stock == Q.Stock; })) May.AddUnique(Q.Stock);
	const Stock Of = (Stock)(May.Num() ? May[FMath::RandHelper(May.Num())] : Sites.Num() ? Sites[0].Stock : 0);
	switch (G)
	{
	case 0: bStrong = true; break;
	case 1: bQuick = true; break;
	case 2:
		Keeper->Credit(Of, WorkerKg);
		if (!Keeper->Buy(Of, true, Person + Looks.GetSafeNormal2D() * 160.0, Looks.Rotation().Yaw + 180.0) && Player.IsValid()) Player->Tell(TEXT("No room for a worker here: its 500 kg are in the bank"), FLinearColor::White);
		break;
	case 3: Left += 60.0; break;
	case 4: Keeper->Credit(Of, 300.0); break;
	case 5: bSwift = true; CrateClock = FMath::Min(CrateClock, 3.0); break;
	case 6: bWide = true; break;
	default: for (FJob& J : Jobs) if (J.IsOpen()) { J.Left += 40.0; J.Whole = FMath::Max(J.Whole, J.Left); }
	}
	const FString Says = G == 4 ? FString::Printf(TEXT("300 kg of %s"), *FString(nameOf(Of)).ToLower()) : FString(GiftSays(G));
	if (Player.IsValid()) Player->Tell(FString::Printf(TEXT("%s: %s"), GiftName(G), *Says), FLinearColor(1.0f, 0.88f, 0.55f));
	Gifts.Reset();
	if (--GiftsDue > 0) NewGifts();
	return true;
}

// ---- Jobs ----------------------------------------------------------------------------------------------------------------------

bool FVillageRush::IsTaken(const FVector& At) const { return Jobs.ContainsByPredicate([&](const FJob& J) { return J.IsOpen() && FVector::Dist2D(J.At, At) < 700.0; }); }

int32 FVillageRush::Pick(bool bHouses, double LeastKg, double Near, double Far) const
{
	// One of the nearer places that will do, not always the nearest.
	TArray<TPair<double, int32>> May;
	for (int32 I = 0; I < Sites.Num(); ++I)
	{
		const double D = FVector::Dist2D(Sites[I].Middle, Person);
		if (Sites[I].bHouse == bHouses && D > Near && D < Far && !IsTaken(bHouses ? Sites[I].Door : Sites[I].Middle) && Village->StandingKg(Sites[I].Panels) > LeastKg) May.Emplace(D, I);
	}
	if (!May.Num()) return INDEX_NONE;
	May.Sort([](const TPair<double, int32>& A, const TPair<double, int32>& B) { return A.Key < B.Key; });
	return May[FMath::RandHelper(FMath::Min(5, May.Num()))].Value;
}

bool FVillageRush::Offer(EJob Kind)
{
	FJob J;
	J.Kind = Kind;
	const auto Walk = [&] { return FVector::Dist2D(J.At, Person) / 380.0; };       // seconds, half running
	switch (Kind)
	{
	case EJob::Wreck:
	{
		// As much as this level can do in a minute or so.
		// The first level begins with a wall that stands by itself; where a place has none, with a building.
		double Need = Numbers.WreckKg[Level - 1] * FMath::FRandRange(0.8, 1.25);
		int32 S = Pick(Level > 1 || !bWalls, Need / 0.6, 0.0, 7000.0);
		if (S == INDEX_NONE) S = Pick(true, Need / 0.75, 0.0, 14000.0);
		if (S == INDEX_NONE) S = Pick(true, 0.5 * Need, 0.0, 14000.0);
		if (S == INDEX_NONE)
		{
			// Little is left: whatever still stands the most.
			double Most = 300.0;
			for (int32 I = 0; I < Sites.Num(); ++I)
				if (const double Kg = Village->StandingKg(Sites[I].Panels); Kg > Most && !IsTaken(Sites[I].bHouse ? Sites[I].Door : Sites[I].Middle)) { Most = Kg; S = I; }
		}
		if (S == INDEX_NONE) return false;
		J.First = Village->StandingKg(Sites[S].Panels);
		// In whole steps of the weight as it is written, and in tens of kilograms where that is finer.
		J.Need = FMath::Min(Need, 0.7 * J.First);
		const double Step = FMath::Max(10.0, WeightStep(J.Need));
		J.Need = Step * FMath::RoundToDouble(J.Need / Step);
		J.Panels = Sites[S].Panels;
		J.At = Sites[S].bHouse ? FMath::Lerp(Sites[S].Middle, Sites[S].Door + FVector(0, 0, 120), 0.6) : Sites[S].Middle;
		J.What = J.Need > 0.4 * J.First ? FString::Printf(TEXT("Bring the %s down"), *Sites[S].Name) : FString::Printf(TEXT("Break into the %s"), *Sites[S].Name);
		J.Doing = FString::Printf(TEXT("%s have to come off"), *Weight(J.Need));
		// With powder, a building on a frame is brought down at a column: the job points at one by its door that still stands whole.
		// (By its door: that is where a building is known to have a job, see IsTaken.)
		if (Level >= 3)
		{
			double Best = FMath::Square(690.0);
			for (const AVillageActor::FColumn& C : Sites[S].Columns)
				if (const double D = FVector::DistSquared2D(C.At, Sites[S].Door); D < Best && Village->StandingKg({ C.Panel }) > 0.9 * C.Kg) { Best = D; J.At = C.At; }
			if (Best < FMath::Square(690.0)) J.Doing += TEXT(": powder at a column");
		}
		J.Whole = 25.0 + Walk() + J.Need / Numbers.WreckRate[Level - 1];
		// Worth what the job of this level is worth in a village, more or less by its size: not more for the weight of concrete.
		J.Points = 10 * FMath::RoundToInt32(6.0 + 6.0 * Level + 0.35 * FMath::Sqrt(J.Need * NumbersOf(EVillagePlace::Village).WreckKg[Level - 1] / Numbers.WreckKg[Level - 1]));
		break;
	}
	case EJob::Order:
	{
		const int32 S = Pick(FMath::RandBool() || Level > 2 || !bWalls, 1000.0, 0.0, 6000.0);
		if (S == INDEX_NONE || !Keeper.IsValid()) return false;
		J.Stock = Sites[S].Stock;
		J.Need = 10.0 * FMath::RoundToDouble(0.1 * Numbers.OrderKg[Level - 1] * FMath::FRandRange(0.8, 1.3));
		if (Keeper->Kg((Stock)J.Stock) > 0.6 * J.Need) return false;       // not one that is as good as filled: another stuff next time
		J.At = Sites[S].bHouse ? Sites[S].Door + FVector(0, 0, 130) : Sites[S].Middle;
		J.What = FString::Printf(TEXT("Deliver %.0f kg of %s"), J.Need, *FString(nameOf((Stock)J.Stock)).ToLower());
		J.Doing = TEXT("break some, F takes it, H hands it over");
		J.Whole = FMath::Min(150.0, 40.0 + Walk() + 0.55 * J.Need);
		J.Points = 10 * FMath::RoundToInt32(8.0 + 5.0 * Level + 0.06 * J.Need);
		break;
	}
	case EJob::Lost:
	{
		const int32 S = Pick(true, 0.0, 1800.0, 6000.0);
		if (S == INDEX_NONE || !Keeper.IsValid() || Keeper->NumGolems() >= 12) return false;
		J.Stock = Sites[S].Stock;
		J.At = Sites[S].Door + FVector(0, 0, 60);
		J.What = TEXT("A golem is lost");
		J.Doing = TEXT("get there in time and it joins you");
		J.Whole = 14.0 + 1.25 * Walk();
		J.Points = 60 + 30 * Level;
		break;
	}
	case EJob::Fuse:
	{
		const int32 S = Pick(true, 3000.0, 1500.0, 5500.0);
		if (S == INDEX_NONE) return false;
		// Somebody left a crate at the door, and the fuse burns.
		const FVector In = (Sites[S].Middle - Sites[S].Door).GetSafeNormal2D();
		J.At = Sites[S].Door + In * 90.0 + FVector(0, 0, 25);
		J.Thing = Village->LetFall((uint8)Stock::RottenWood, FVector(36, 32, 40), J.At, FVector::ZeroVector);
		if (!J.Thing.IsValid()) return false;
		J.What = FString::Printf(TEXT("A fuse burns at the %s"), *Sites[S].Name);
		J.Doing = TEXT("get there and the powder is yours, or let it blow");
		J.Whole = 12.0 + 1.2 * Walk();
		J.Points = 50 + 30 * Level;
		break;
	}
	case EJob::Raise:
	{
		if (!Keeper.IsValid() || (Keeper->TotalKg() < 150.0 && Level < 3)) return false;
		J.At = Village->GetSquare();
		// Near by the person, if the square is far.
		if (FVector::Dist2D(J.At, Person) > 4500.0) { const int32 S = Pick(true, 0.0, 500.0, 4500.0); if (S == INDEX_NONE) return false; J.At = Sites[S].Door; }
		if (IsTaken(J.At)) return false;
		J.At.Z = Village->GroundAt(J.At) + 120.0;
		J.Need = FMath::Min(6, 1 + Level);
		J.First = Village->NumBuiltNear(J.At, 700.0);
		J.What = FString::Printf(TEXT("Build %.0f parts here"), J.Need);
		J.Doing = TEXT("5 builds with what is in the bank");
		J.Whole = 45.0 + Walk() + 12.0 * J.Need;
		J.Points = 10 * FMath::RoundToInt32(8.0 + 5.0 * J.Need);
		break;
	}
	default: return false;
	}
	J.Whole = 5.0 * FMath::CeilToDouble(0.2 * J.Whole);
	J.Left = J.Whole;
	// In the place of one that is over, so that the others keep theirs on the screen.
	if (const int32 K = Jobs.IndexOfByPredicate([](const FJob& Q) { return !Q.IsOpen() && Q.Closed > 2.5; }); K != INDEX_NONE) Jobs[K] = MoveTemp(J); else Jobs.Add(MoveTemp(J));
	Last = Kind;
	return true;
}

bool FVillageRush::Tick(double Seconds, const FVector& Eyes, const FVector& Way)
{
	if (!Village.IsValid() || !Village->IsReady() || Left <= 0.0) return false;
	Clock += Seconds;
	Left -= Seconds;
	ChainClock -= Seconds;
	BoulderClock = FMath::Max(0.0, BoulderClock - Seconds);
	Person = Eyes; Looks = Way;
	for (FFlash& F : Flashes) F.Age += Seconds;
	Flashes.RemoveAll([](const FFlash& F) { return F.Age > 0.35; });

	// What has come off the village counts, and lifts the level.
	const double Now = Village->GetBrokenKg();
	Points += Numbers.PointsPerKg * (Now - BrokenKg);                // the jobs are worth more
	BrokenKg = Now;
	while (Level < MostLevel && BrokenKg >= LevelAt(Level + 1))
	{
		++Level;
		LevelUpAt = Clock;
		if (Level == 3) Crates = FMath::Max(Crates, 2);
		if (++GiftsDue == 1) NewGifts();
	}
	if (Level >= 3 && Crates < MostCrates()) { if ((CrateClock -= Seconds) <= 0.0) { ++Crates; CrateClock = bSwift ? 7.0 : 13.0; } }
	else CrateClock = bSwift ? 7.0 : 13.0;

	for (int32 I = 0; I < Flying.Num(); ++I)
	{
		FCrate& C = Flying[I];
		if (C.Part.IsValid()) C.At = C.Part->Bounds.Origin; else C.Fuse = 0.0;       // someone broke it
		// It stays by what it hits, and does not spring back to the one who threw it.
		if (C.Part.IsValid() && !C.bLanded)
		{
			const FVector V = C.Part->GetPhysicsLinearVelocity();
			if (C.Speed.Size2D() > 150.0 && FVector::DotProduct(V.GetSafeNormal2D(), C.Speed.GetSafeNormal2D()) * V.Size2D() < 0.65 * C.Speed.Size2D())
			{
				C.bLanded = true;
				C.Part->SetPhysicsLinearVelocity(FVector(0.08 * V.X, 0.08 * V.Y, FMath::Min(V.Z, 0.0)));
				C.Part->SetPhysicsAngularVelocityInDegrees(C.Part->GetPhysicsAngularVelocityInDegrees() * 0.2);
			}
			C.Speed = V;
		}
		if ((C.Fuse -= Seconds) > 0.0) continue;
		const FVector At = C.At;
		const double R = C.Radius;
		if (C.Part.IsValid()) Village->TakeAway(C.Part.Get());
		Flying.RemoveAt(I--);
		Boom(At, R);
	}
	for (int32 I = 0; I < Boulders.Num(); ++I)
	{
		FBoulder& B = Boulders[I];
		B.Age += Seconds;
		if (B.Part.IsValid() && B.Age < 2.0 && B.Part->Bounds.Origin.Z > B.To.Z + 150.0) continue;
		const FVector At = B.To;
		// It bursts, for wedged into what it broke it would keep every piece there moving.
		if (B.Part.IsValid()) Village->TakeAway(B.Part.Get());
		Boulders.RemoveAt(I--);
		Boom(At + FVector(0, 0, 40), 330.0 * (bWide ? 1.2 : 1.0));
		Village->Scatter(At + FVector(0, 0, 200), (uint8)Stock::GreyStone, 1400.0, 6, FVector(0, 0, 120));
	}

	int32 Open = 0;
	for (int32 I = 0; I < Jobs.Num(); ++I)
	{
		FJob& J = Jobs[I];
		if (!J.IsOpen()) { J.Closed += Seconds; continue; }
		J.Left -= Seconds;
		const double Far = FVector::Dist(J.At, Eyes);
		bool bDone = false;
		switch (J.Kind)
		{
		case EJob::Wreck: J.Done = FMath::Max(0.0, J.First - Village->StandingKg(J.Panels)); bDone = J.Done >= J.Need; break;
		case EJob::Order: J.Done = Keeper.IsValid() ? FMath::Min(J.Need, Keeper->Kg((Stock)J.Stock)) : 0.0; break;       // it is up to the person whether to hand it over
		case EJob::Raise:
		{
			// What was built since; a blast may have taken parts that stood there before.
			const double Stand = Village->NumBuiltNear(J.At, 700.0);
			J.First = FMath::Min(J.First, Stand);
			J.Done = Stand - J.First;
			bDone = J.Done >= J.Need;
			break;
		}
		case EJob::Lost:
			if (Far < 330.0)
			{
				bDone = true;
				Keeper->Credit((Stock)J.Stock, GolemKg);
				Keeper->Buy((Stock)J.Stock, false, J.At, (Eyes - J.At).Rotation().Yaw);
			}
			break;
		default:
			if (J.Thing.IsValid()) J.At = J.Thing->Bounds.Origin;
			else J.Left = 0.0;                                      // struck: it goes off
			if (Far < 260.0 && J.Left > 0.0) { bDone = true; ++Crates; Village->TakeAway(J.Thing.Get()); }
		}
		if (bDone) Close(J, true);
		else if (J.Left <= 0.0)
		{
			const bool bFuse = J.Kind == EJob::Fuse;
			const FVector At = J.At;
			if (bFuse && J.Thing.IsValid()) Village->TakeAway(J.Thing.Get());
			Close(J, false);
			if (bFuse) Boom(At + FVector(0, 0, 30), Level >= 3 ? 170.0 : 80.0);
		}
		else ++Open;
	}
	// Always more than one can do.
	if (Open < (Level >= 3 ? 4 : 3) && (OfferClock -= Seconds) <= 0.0 && Left > 25.0)
	{
		OfferClock = 1.5;
		TArray<EJob> May;
		const auto Num = [&](EJob K) { int32 N = 0; for (const FJob& J : Jobs) N += J.IsOpen() && J.Kind == K; return N; };
		if (Num(EJob::Wreck) < (Clock < 40.0 ? 1 : 2)) May.Append({ EJob::Wreck, EJob::Wreck, EJob::Wreck });
		if (!Num(EJob::Order)) May.Append({ EJob::Order, EJob::Order });
		if (!Num(EJob::Lost)) May.Add(EJob::Lost);
		if (!Num(EJob::Fuse)) May.Append({ EJob::Fuse, EJob::Fuse });
		if (!Num(EJob::Raise)) May.Add(EJob::Raise);
		bool bOffered = !Num(EJob::Wreck) && Offer(EJob::Wreck);     // there is always something to break, while enough stands
		if (!bOffered)
		{
			if (May.Num() > 1) May.RemoveAll([this](EJob K) { return K == Last && K != EJob::Wreck; });
			bOffered = May.Num() && Offer(May[FMath::RandHelper(May.Num())]);
		}
		if (bOffered) OfferClock = 3.0;
	}
	return Left > 0.0;
}

// ---- On the screen -------------------------------------------------------------------------------------------------------------

void FVillageRush::Draw(AVillageHUD& On, float W, float H, float S) const
{
	UFont *Font = GEngine->GetMediumFont(), *Large = GEngine->GetLargeFont();
	const FLinearColor Ink(0.95f, 0.93f, 0.88f), Dark(0.03f, 0.03f, 0.03f, 0.58f), Gold(1.0f, 0.82f, 0.40f), Red(1.0f, 0.38f, 0.26f), Green(0.62f, 0.90f, 0.45f);
	static const FLinearColor Of[] = { FLinearColor(1.0f, 0.55f, 0.28f), FLinearColor(0.55f, 0.80f, 1.0f), FLinearColor(0.70f, 0.95f, 0.55f), FLinearColor(1.0f, 0.38f, 0.26f), FLinearColor(0.90f, 0.72f, 1.0f) };
	const auto Wide = [&](const FString& T, float Scale, UFont* F) { float Tw = 0.0f, Th = 0.0f; On.GetTextSize(T, Tw, Th, F, Scale); return Tw; };
	const auto Text = [&](const FString& T, float X, float Y, float Scale, const FLinearColor& C, UFont* F)
	{
		On.DrawText(T, FLinearColor(0, 0, 0, 0.6f * C.A), X + 1.5f, Y + 1.5f, F, Scale);
		On.DrawText(T, C, X, Y, F, Scale);
	};
	const auto Middle = [&](const FString& T, float X, float Y, float Scale, const FLinearColor& C, UFont* F) { Text(T, X - 0.5f * Wide(T, Scale, F), Y, Scale, C, F); };
	const auto Bar = [&](float X, float Y, float Bw, float Bh, double Share, const FLinearColor& C)
	{
		On.DrawRect(FLinearColor(0, 0, 0, 0.55f), X, Y, Bw, Bh);
		On.DrawRect(C, X, Y, Bw * (float)FMath::Clamp(Share, 0.0, 1.0), Bh);
	};

	// The day: how long it lasts, points, and how big one may go.
	const int32 Sec = FMath::CeilToInt32(FMath::Max(0.0, Left));
	On.DrawRect(Dark, 0.5f * W - 230 * S, 14 * S, 460 * S, 104 * S);
	Middle(FString::Printf(TEXT("%d:%02d"), Sec / 60, Sec % 60), 0.5f * W - 120 * S, 20 * S, 2.1f * S, Left < 30.0 ? Red : Ink, Large);
	Middle(FString::Printf(TEXT("%.0f points"), FMath::FloorToDouble(Points)), 0.5f * W + 95 * S, 28 * S, 1.6f * S, Gold, Font);
	const double From = LevelAt(Level), To = Level < MostLevel ? LevelAt(Level + 1) : BrokenKg;
	Bar(0.5f * W - 212 * S, 70 * S, 424 * S, 9 * S, Level < MostLevel ? (BrokenKg - From) / (To - From) : 1.0, Gold);
	Middle(Level < MostLevel ? FString::Printf(TEXT("Level %d, %s     %s to %s"), Level, LevelName(Level), *WeightOf(BrokenKg, To), LevelName(Level + 1)) : FString::Printf(TEXT("Level %d, %s     %s broken"), Level, LevelName(Level), *Weight(BrokenKg)), 0.5f * W, 86 * S, 1.15f * S, Ink, Font);
	if (Chain > 1 && ChainClock > 0.0) Middle(FString::Printf(TEXT("%d jobs in a row: the next within %.0f s is worth more"), Chain, FMath::CeilToDouble(ChainClock)), 0.5f * W, 124 * S, 1.2f * S, Gold, Font);

	// The jobs.
	const float Cw = 356 * S, Ch = 82 * S, X = 18 * S;
	for (int32 I = 0; I < Jobs.Num(); ++I)
	{
		const FJob& J = Jobs[I];
		if (!J.IsOpen() && J.Closed > 2.5) continue;
		const float Y = 20 * S + I * (Ch + 9 * S), A = J.IsOpen() ? 1.0f : (float)FMath::Clamp(2.5 - J.Closed, 0.0, 1.0);
		const FLinearColor C = J.IsOpen() ? Of[(int32)J.Kind] : J.bWon ? Green : FLinearColor(0.6f, 0.6f, 0.6f);
		On.DrawRect(FLinearColor(Dark.R, Dark.G, Dark.B, 0.62f * A), X, Y, Cw, Ch);
		On.DrawRect(FLinearColor(C.R, C.G, C.B, A), X, Y, 5 * S, Ch);
		Text(J.What, X + 16 * S, Y + 7 * S, 1.25f * S, FLinearColor(C.R, C.G, C.B, A), Font);
		const FString Worth = J.IsOpen() ? FString::Printf(TEXT("%d"), J.Points) : FString(J.bWon ? TEXT("done") : J.Kind == EJob::Fuse ? TEXT("boom") : TEXT("missed"));
		Text(Worth, X + Cw - 12 * S - Wide(Worth, 1.25f * S, Font), Y + 7 * S, 1.25f * S, FLinearColor(Gold.R, Gold.G, Gold.B, A), Font);
		const bool bReady = J.IsOpen() && J.Kind == EJob::Order && J.Done >= J.Need;
		Text(!J.IsOpen() ? FString() : bReady ? FString(TEXT("H: hand it over")) : J.Kind == EJob::Raise ? (J.Done > 0.0 ? FString::Printf(TEXT("%.0f of %.0f"), J.Done, J.Need) : J.Doing) : J.Done >= WeightStep(J.Need) ? WeightOf(J.Done, J.Need) : J.Doing, X + 16 * S, Y + 31 * S, 1.0f * S, bReady ? FLinearColor(Green.R, Green.G, Green.B, A) : FLinearColor(Ink.R, Ink.G, Ink.B, 0.85f * A), Font);
		if (!J.IsOpen()) continue;
		Bar(X + 16 * S, Y + 55 * S, Cw - 84 * S, 6 * S, J.Done / J.Need, C);
		const bool bLate = J.Left < 10.0;
		Bar(X + 16 * S, Y + 66 * S, Cw - 84 * S, 4 * S, J.Left / J.Whole, bLate ? Red : Ink);
		const FString Time = FString::Printf(TEXT("%.0f s"), FMath::CeilToDouble(J.Left));
		Text(Time, X + Cw - 12 * S - Wide(Time, 1.1f * S, Font), Y + 53 * S, 1.1f * S, bLate && FMath::Fmod(J.Left, 0.5) < 0.2 ? Red : Ink, Font);

		// And where it is: a mark in the world, or at the edge of the screen on its side.
		const FVector To3 = J.At - Person;
		const double Far = To3.Size() / 100.0;
		FVector P = On.Project(J.At + FVector(0, 0, 40), false);
		const FVector Right = FVector::CrossProduct(FVector::UpVector, Looks).GetSafeNormal();
		const bool bAhead = FVector::DotProduct(To3, Looks) > 0.0;
		const float Edge = Gifts.Num() ? 400 * S : 70 * S, Left0 = X + Cw + 60 * S;       // clear of the cards on both sides
		if (!bAhead) P = FVector(FVector::DotProduct(To3, Right) > 0.0 ? W : 0.0, 0.5 * H + (I - 1.5) * 44.0 * S, 0.0);       // each on a line of its own
		const bool bOff = !bAhead || P.X < Left0 || P.X > W - Edge || P.Y < 150 * S || P.Y > H - 170 * S;
		P.X = FMath::Clamp(P.X, (double)Left0, (double)(W - Edge)); P.Y = FMath::Clamp(P.Y, 150.0 * S, (double)(H - 170 * S));
		const float R = (bOff ? 7.0f : 9.0f) * S;
		On.DrawRect(FLinearColor(0, 0, 0, 0.7f), P.X - R - 2 * S, P.Y - R - 2 * S, 2 * R + 4 * S, 2 * R + 4 * S);
		On.DrawRect(C, P.X - R, P.Y - R, 2 * R, 2 * R);
		Middle(bOff ? FString::Printf(TEXT("%s %.0f m"), !bAhead ? (P.X < 0.5 * W ? TEXT("<") : TEXT(">")) : TEXT(""), Far) : FString::Printf(TEXT("%s, %.0f m"), *J.What, Far), P.X, P.Y + R + 4 * S, 1.05f * S, C, Font);
	}

	// Powder.
	FString Has;
	if (Crates > 0 || Level >= 3) Has = FString::Printf(TEXT("Q  powder x%d"), Crates) + (Level >= 3 && Crates < MostCrates() ? FString::Printf(TEXT(" (%.0f s)"), FMath::CeilToDouble(CrateClock)) : FString());
	if (Level >= 5) Has += BoulderClock > 0.0 ? FString::Printf(TEXT("     X  boulder in %.0f s"), FMath::CeilToDouble(BoulderClock)) : FString(TEXT("     X  boulder"));
	if (Has.Len())
	{
		const float Tw = Wide(Has, 1.35f * S, Font), Y = H - 104 * S;
		On.DrawRect(Dark, 0.5f * (W - Tw) - 12 * S, Y, Tw + 24 * S, 32 * S);
		Text(Has, 0.5f * (W - Tw), Y + 5 * S, 1.35f * S, Gold, Font);
	}

	// How it begins.
	if (Clock < 7.0)
	{
		const float A = (float)FMath::Clamp(FMath::Min(Clock / 0.3, (7.0 - Clock) / 1.0), 0.0, 1.0);
		const float Y = 0.20f * H + 112 * S;                        // under the name of the place
		Middle(TEXT("Wrecking day"), 0.5f * W, Y, 2.2f * S, FLinearColor(Gold.R, Gold.G, Gold.B, A), Large);
		Middle(TEXT("Ten minutes. What you break makes you stronger."), 0.5f * W, Y + 48 * S, 1.5f * S, FLinearColor(Ink.R, Ink.G, Ink.B, A), Font);
		Middle(TEXT("The jobs on the left pay the most, and you cannot do them all."), 0.5f * W, Y + 76 * S, 1.5f * S, FLinearColor(Ink.R, Ink.G, Ink.B, A), Font);
	}
	// A new level.
	if (const double Ago = Clock - LevelUpAt; Ago < 3.5)
	{
		static const TCHAR* Says[] = { TEXT(""), TEXT("tools hit half as hard again"), TEXT("Q throws a crate of powder"), TEXT("powder tears walls open"), TEXT("X calls a boulder out of the sky") };
		const float A = (float)FMath::Clamp(FMath::Min(Ago / 0.2, (3.5 - Ago) / 0.8), 0.0, 1.0);
		Middle(FString::Printf(TEXT("Level %d: %s"), Level, LevelName(Level)), 0.5f * W, 0.23f * H, 2.7f * S, FLinearColor(Gold.R, Gold.G, Gold.B, A), Large);
		Middle(Says[Level - 1], 0.5f * W, 0.23f * H + 56 * S, 1.6f * S, FLinearColor(Ink.R, Ink.G, Ink.B, A), Font);
	}
	// Its gift: one of three.
	for (int32 I = 0; I < Gifts.Num(); ++I)
	{
		const float Gw = 300 * S, Gh = 62 * S, Gx = W - Gw - 18 * S, Gy = 176 * S + I * (Gh + 8 * S);
		if (!I) Text(TEXT("Choose one"), Gx, Gy - 28 * S, 1.3f * S, Gold, Font);
		On.DrawRect(FLinearColor(0.10f, 0.08f, 0.04f, 0.78f), Gx, Gy, Gw, Gh);
		On.DrawRect(Gold, Gx, Gy, 4 * S, Gh);
		Text(FString::Printf(TEXT("%d  %s"), 7 + I, GiftName(Gifts[I])), Gx + 14 * S, Gy + 8 * S, 1.3f * S, Gold, Font);
		Text(GiftSays(Gifts[I]), Gx + 14 * S, Gy + 34 * S, 1.0f * S, Ink, Font);
	}
	// What burns blinks.
	for (const FJob& J : Jobs)
		if (J.IsOpen() && J.Kind == EJob::Fuse && FMath::Fmod(J.Left, J.Left < 6.0 ? 0.24 : 0.6) > (J.Left < 6.0 ? 0.11 : 0.3))
			if (const FVector P = On.Project(J.At); P.Z > 0.0) { const float R = 5 * S; On.DrawRect(Gold, P.X - R, P.Y - R, 2 * R, 2 * R); }
	for (const FCrate& C : Flying)
		if (const FVector P = On.Project(C.At); P.Z > 0.0 && FMath::Fmod(C.Fuse, 0.24) > 0.11) { const float R = 6 * S; On.DrawRect(Red, P.X - R, P.Y - R, 2 * R, 2 * R); }
}
