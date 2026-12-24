// The game plays itself, to be tested and measured: -VillageTour, -VillageDeeds, -VillageFeet (see the README).
// Nothing here is needed to play.
#include "VillageGame.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Camera/CameraActor.h"
#include "ImageUtils.h"
#include "Tasks/Task.h"
#include "Camera/CameraComponent.h"
#include "Components/CapsuleComponent.h"
#include "CanvasItem.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/Font.h"
#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GlobalRenderResources.h"
#include "HAL/IConsoleManager.h"
#include "InputCoreTypes.h"
#include "Kismet/GameplayStatics.h"
#include "Kismet/KismetSystemLibrary.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/ConfigCacheIni.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "RHI.h"
#include "RenderTimer.h"
#include "TextureResource.h"
#include "UnrealClient.h"
#include "VillageRush.h"
#include "VillageTextures.h"

// ---- A tour that plays itself --------------------------------------------------------------------------------------------------

void AVillageController::Shot(const FString& Name)
{
	static const bool bNone = FParse::Param(FCommandLine::Get(), TEXT("VillageNoPictures"));
	if (bNone) return;
	Tour.ShotAt = GetWorld()->GetTimeSeconds();
	static const bool bPlain = FParse::Param(FCommandLine::Get(), TEXT("VillagePlain"));       // without the tool and the lines of text
	if (bPlain)
	{
		if (AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter())) { Me->InHand->SetVisibility(false, true); Me->OffHand->SetVisibility(false, true); }
		if (MyHUD) MyHUD->bShowHUD = false;
	}
	FScreenshotRequest::RequestScreenshot(Tour.Folder / FString::Printf(TEXT("%02d_%s.png"), Tour.Shots++, *Name), Menu.IsValid(), false);
}

// -VillageFeet: the player's own body goes in at every door, up every stair and along every lane, and says where it is stopped.
void AVillageController::FeetTick(double Now)
{
	static TArray<AVillageActor::FWay> Ways;
	static int32 Way = -1, At = 0, Tries = 0, Blows = 0, Stopped = 0, Helped = 0, Broken = 0;
	static double Best = 0.0, Since = 0.0, Aside = 0.0;
	static bool bLeave = false;
	ACharacter* Me = GetCharacter();
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const double Half = Me->GetCapsuleComponent()->GetScaledCapsuleHalfHeight();
	const auto Next = [&]
	{
		if (++Way >= Ways.Num())
		{
			UE_LOG(LogVillage, Log, TEXT("[Feet] %d ways in %hs %lld: %d stopped, %d by stepping aside, %d by breaking a shut door."), Ways.Num(), village::nameOf((village::Place)Village->PlaceKind), Village->Seed, Stopped, Helped, Broken);
			Way = -1; Stopped = Helped = Broken = 0;
			Ways.Reset();
			Tour.Step = 6;
			Tour.Next = Now;
			return;
		}
		if (Ways[Way].Points.Num() < 2) return;
		const FVector A = Ways[Way].Points[0], To = Ways[Way].Points[1] - A;
		Move->StopMovementImmediately();
		Move->SetMovementMode(MOVE_Walking);
		Move->MaxWalkSpeed = Ways[Way].Name.StartsWith(TEXT("lane")) ? 520.0f : 300.0f;
		const FRotator Look(0.0, To.Rotation().Yaw, 0.0);
		Me->TeleportTo(A + FVector(0, 0, Half + 12.0), Look, false, true);
		SetControlRotation(Look);
		At = 1; Tries = Blows = 0; Best = 1e9; Since = Now; Aside = 0.0;
	};
	const auto Picture = [&] { Shot(TEXT("feet_") + Ways[Way].Name.Replace(TEXT(" "), TEXT("_"))); Tour.Next = Now + 0.4; bLeave = true; };
	if (Way < 0)
	{
		Ways = Village->GetWays();
		if (FString Only; FParse::Value(FCommandLine::Get(), TEXT("VillageFeetOnly="), Only)) Ways.RemoveAll([&](const AVillageActor::FWay& W) { return !Only.Contains(W.Name.Left(4)); });      // "door+stai"
		Next();
		return;
	}
	if (bLeave) { bLeave = false; Next(); return; }
	const TArray<FVector>& Points = Ways[Way].Points;
	if (At >= Points.Num()) { Next(); return; }
	const FVector Feet = Me->GetActorLocation() - FVector(0, 0, Half), To = Points[At] - Feet;
	const double Left = To.Size2D();
	// A lane may end at a wall, as a car park does: whoever stands a step before its last point has walked it.
	if (Left < (At == Points.Num() - 1 && Ways[Way].Name.StartsWith(TEXT("lane")) ? 60.0 : 28.0))
	{
		if (++At < Points.Num()) { Best = 1e9; Since = Now; return; }
		if (FMath::Abs(To.Z) > 45.0) { ++Stopped; UE_LOG(LogVillage, Warning, TEXT("[Feet] %s: came out %.0f cm off in height."), *Ways[Way].Name, -To.Z); Picture(); return; }
		if (Blows) { ++Broken; UE_LOG(LogVillage, Log, TEXT("[Feet] %s: was shut, open after %d blows with the axe."), *Ways[Way].Name, Blows); }
		else if (Tries) { ++Helped; UE_LOG(LogVillage, Log, TEXT("[Feet] %s: got through by stepping aside %d times."), *Ways[Way].Name, Tries); }
		Next();
		return;
	}
	if (Left < Best - 8.0) { Best = Left; Since = Now; }
	const FVector Ahead = To.GetSafeNormal2D();
	const auto InTheWay = [&]
	{
		FCollisionQueryParams Q;
		Q.AddIgnoredActor(Me);
		FString Out;
		for (const double Up : { 6.0, 45.0, 90.0, 150.0 })
		{
			FHitResult Hit;
			const FVector A = Feet + FVector(0, 0, Up);
			if (GetWorld()->SweepSingleByChannel(Hit, A, A + Ahead * 70.0, FQuat::Identity, ECC_Pawn, FCollisionShape::MakeSphere(5.0), Q)) Out += FString::Printf(TEXT("[%.0f cm up, %.0f cm away: %s] "), Up, Hit.Distance, *Village->Describe(Hit.GetComponent()));
		}
		return Out.IsEmpty() ? FString(TEXT("nothing straight ahead")) : Out;
	};
	if (Now - Since > 1.2 && Blows < 24 && Ways[Way].Name.StartsWith(TEXT("door")))
	{
		FVector Eyes;
		FRotator Look;
		GetPlayerViewPoint(Eyes, Look);
		Look = FRotator(-6.0 - 17.0 * (Blows % 4), Ahead.Rotation().Yaw + 9.0 * ((Blows / 4) % 3 - 1), 0.0);
		FCollisionQueryParams Q;                             // at the wood, not through the hole that is already there
		Q.AddIgnoredActor(Me);
		for (int32 K = 0; K < 15; ++K)
		{
			const int32 Turn = K + 4 * Blows;
			const FVector A = Feet + FVector(0, 0, 50.0 + 45.0 * (Turn % 3)) + FVector(-Ahead.Y, Ahead.X, 0.0) * (13.0 * ((Turn / 3) % 5 - 2));
			if (FHitResult Hit; GetWorld()->LineTraceSingleByChannel(Hit, A, A + Ahead * 90.0, ECC_Pawn, Q)) { Look = (Hit.ImpactPoint - Eyes).Rotation(); break; }
		}
		Village->Strike(Eyes, Look.Vector(), FRotationMatrix(Look).GetUnitAxis(EAxis::Z), EVillageTool::Axe, 1.9, 260.0);
		++Blows;
		if (Blows == 12) UE_LOG(LogVillage, Log, TEXT("[Feet] %s: still shut after 12 blows, feet at %s, %.0f cm to go, %.0f in height; in the way: %s"), *Ways[Way].Name, *Feet.ToCompactString(), Left, To.Z, *InTheWay());
		if (Blows == 12) Shot(TEXT("feet_hard_") + Ways[Way].Name.Replace(TEXT(" "), TEXT("_")));
		Since = Now - 0.5; Best = Left;
		return;
	}
	if (Now - Since > 1.2)
	{
		if (++Tries > 6)
		{
			++Stopped;
			UE_LOG(LogVillage, Warning, TEXT("[Feet] %s: stopped before point %d of %d at %s, %.0f cm to go, %.0f in height; in the way: %s."), *Ways[Way].Name, At, Points.Num(), *Feet.ToCompactString(), Left, To.Z, *InTheWay());
			Picture();
			return;
		}
		Aside = Tries % 2 ? 1.0 : -1.0;
		Since = Now; Best = 1e9;
		if (Tries > 2) Me->Jump();
	}
	if (Aside != 0.0 && Now - Since > 0.55) Aside = 0.0;
	SetControlRotation(FMath::RInterpTo(GetControlRotation(), FRotator(-6.0, Ahead.Rotation().Yaw, 0.0), GetWorld()->GetDeltaSeconds(), 9.0f));
	Me->AddMovementInput((Ahead * (Aside == 0.0 ? 1.0 : 0.25) + FVector(-Ahead.Y, Ahead.X, 0.0) * Aside).GetSafeNormal(), 1.0f);
}

// -VillageDeeds: trees, bushes, fences and floors are struck, the hands are used, and the person is put into walls and under what falls.
void AVillageController::DeedsTick(double Now)
{
	using namespace village;
	enum EDeed { Tree, Bush, Fence, GroundFloor, Fallen, Door, Pull, Push, Walls, Falling, Clip, Footing, Rubble, Shutter, Bank, Golems, Work, Smash, Raise, Day, Pace, Boom, Play, Film, End };
	static const TCHAR* Names[] = { TEXT("tree"), TEXT("bush"), TEXT("fence"), TEXT("ground_floor"), TEXT("fallen"), TEXT("door"), TEXT("pull"), TEXT("push"), TEXT("walls"), TEXT("falling"), TEXT("clip"), TEXT("footing"), TEXT("rubble"), TEXT("shutter"), TEXT("bank"), TEXT("golems"), TEXT("work"), TEXT("smash"), TEXT("raise"), TEXT("day"), TEXT("pace"), TEXT("boom"), TEXT("play"), TEXT("film") };
	static const int32 Rounds[] = { 3, 2, 2, 3, 6, 2, 3, 2, 12, 4, 5, 4, 6, 6, 1, 1, 3, 1, 1, 1, 1, 1, 1, 3 };
	static int32 Deed = 0, Round = 0, Phase = 0, Was = 0, Bad = 0, Skipped = 0;
	static FRotator Look;
	AVillageWalker* Me = Cast<AVillageWalker>(GetCharacter());
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const FVector Eyes = Me->Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
	const FString Name = Deed < End ? FString::Printf(TEXT("deed_%s_%d"), Names[Deed], Round) : FString();
	// -VillageHeaps=N: so many heaps of rubble to walk on.
	static const int32 Heaps = [] { int32 N = 0; FParse::Value(FCommandLine::Get(), TEXT("VillageHeaps="), N); return N; }();
	const auto Next = [&] { Phase = 0; Tour.Next = Now + 0.4; if (Village->IsCarrying()) Village->LetGo(FVector::ZeroVector); if (++Round >= (Deed == Rubble && Heaps ? Heaps : Rounds[Deed])) { Round = 0; ++Deed; } };
	const auto Say = [&](const FString& Text) { UE_LOG(LogVillage, Log, TEXT("[Deeds] %s %d: %s"), Names[Deed], Round, *Text); };
	// What a deed looks for may be a thing of villages that another kind of place has not.  That is said with its reason and counted by
	// itself: it has neither gone badly nor been tried.
	const bool bVillage = Village->PlaceKind == EVillagePlace::Village;
	const auto Skip = [&](const FString& Why) { UE_LOG(LogVillage, Log, TEXT("[Deeds] %s %d: SKIPPED: %s"), Names[Deed], Round, *Why); ++Skipped; Next(); };
	const auto Stand = [&](FTransform At, bool bFly)
	{
		Move->StopMovementImmediately();
		Move->SetMovementMode(bFly ? MOVE_Flying : MOVE_Walking);
		At.AddToTranslation(FVector(0, 0, -Me->Eyes->GetRelativeLocation().Z));
		Me->TeleportTo(At.GetLocation(), FRotator(0.0, At.Rotator().Yaw, 0.0), false, true);
		SetControlRotation(At.Rotator());
		Look = At.Rotator();
	};
	// The start says where the middle of a person goes, `Stand` wants their eyes.
	const auto Eyed = [&](FTransform At) { At.AddToTranslation(FVector(0, 0, Me->Eyes->GetRelativeLocation().Z)); return At; };
	const auto Pieces = [&] { return FString::Printf(TEXT("%d pieces, %d of them moving"), Village->NumPieces(), Village->NumMoving()); };
	// What will not lie still, for a deed that waited for it.
	const auto WhatMoves = [&]
	{
		FString Out;
		TInlineComponentArray<UPrimitiveComponent*> Parts;
		Village->GetComponents(Parts);
		for (const UPrimitiveComponent* C : Parts)
			if (C->IsSimulatingPhysics()) Out += FString::Printf(TEXT("[%s at %s, %.1f cm/s, turning %.0f degrees a second] "), *Village->Describe(C), *C->Bounds.Origin.ToCompactString(), C->GetPhysicsLinearVelocity().Size(), C->GetPhysicsAngularVelocityInDegrees().Size());
		return Out.IsEmpty() ? FString(TEXT("nothing that is simulated")) : Out;
	};
	// A deed that counts what lies about begins on a swept place: beyond the most pieces that may lie about the oldest go, and its sums
	// would not agree; and what is built by the deed itself is not asked whether rubble is in its way, as a person's building is.
	const auto Sweep = [&]
	{
		TArray<AVillageActor::FLight> Loose;
		Village->FindLight(Me->GetActorLocation(), 1.0e6, 0.0, 1.0e9, Loose, true);
		for (const AVillageActor::FLight& L : Loose)
		{
			FVillageGrip G;
			G.What = EVillageGrip::PickUp; G.Piece = L.Piece;
			uint8 Of = 0;
			bool bCleared = false;
			Village->Remove(G, Of, bCleared);
		}
	};
	if (SwingAt >= 0.0 && Now < SwingAt + SwingTook) return;
	// -VillageDeed=tree+fence: only these.
	static const FString Only = [] { FString S; FParse::Value(FCommandLine::Get(), TEXT("VillageDeed="), S); return S; }();
	while (Deed < End && (Only.Len() ? !Only.Contains(Names[Deed]) : Deed == Film)) { ++Deed; Round = Phase = 0; }
	FTransform At;
	switch (Deed)
	{
	case Tree:
	case Bush:
		if (Phase == 0)
		{
			if (!Village->FindPlant(Deed == Bush, Round * 7, Village->GetStart().GetLocation(), At)) { Say(TEXT("none found")); Next(); return; }
			SetTool(EVillageTool::Axe);
			Stand(At, true);
			Was = Village->NumPieces();
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 9 && Village->NumPieces() == Was)
		{
			if (Phase == 3) Shot(Name + TEXT("_notch"));
			SetControlRotation(Look + FRotator(FMath::FRandRange(-1.0f, 1.0f), FMath::FRandRange(-1.0f, 1.0f), 0.0f));
			Swing(true);
			Tour.Next = Now + 1.25;
		}
		else if (Phase < 100)
		{
			Say(FString::Printf(TEXT("%s after %d blows; %s"), Village->NumPieces() > Was ? TEXT("cut") : TEXT("NOT cut"), Phase - 1, *Pieces()));
			Bad += Village->NumPieces() == Was;
			// A step back, to see it fall.
			Stand(FTransform(Look + FRotator(9.0, 0.0, 0.0), Eyes - Look.Vector().GetSafeNormal2D() * (Deed == Tree ? 420.0 : 100.0) + FVector(0, 0, 40)), true);
			Phase = 100;
			Tour.Next = Now + 0.25;
			return;
		}
		else if (Phase == 101) { Shot(Name + TEXT("_falls")); Tour.Next = Now + 1.1; }
		else if (Phase == 102) { Shot(Name + TEXT("_falls_on")); Tour.Next = Now + 3.4; }
		else if (Phase == 103) { Shot(Name + TEXT("_lies")); Say(Pieces()); Tour.Next = Now + 0.4; }
		else if (Phase == 104 && Deed == Tree)                               // the trunk on the ground, cut again
		{
			Was = Village->NumPieces();
			FHitResult Hit;
			FCollisionQueryParams Q;
			Q.AddIgnoredActor(Me);
			for (int32 K = 0; K < 60; ++K)
			{
				const FRotator Try = Look + FRotator(-10.0 - 0.7 * K, 9.0 * FMath::Sin(1.7 * K), 0.0);
				if (GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + Try.Vector() * 1500.0, ECC_Visibility, Q) && Village->Describe(Hit.GetComponent()).Contains(TEXT("piece")))
				{
					Stand(FTransform(FRotator(-55.0, Try.Yaw, 0.0), Hit.ImpactPoint - FRotator(-55.0, Try.Yaw, 0.0).Vector() * 170.0), true);
					break;
				}
			}
			Tour.Next = Now + 0.5;
		}
		else if (Phase <= 109 && Deed == Tree) { Swing(true); Tour.Next = Now + 1.2; }
		else { Shot(Name + TEXT("_cut_up")); Say(FString::Printf(TEXT("the log in %d more pieces; %s"), Village->NumPieces() - Was, *Pieces())); Next(); return; }
		++Phase;
		return;
	case Fence:
	case GroundFloor:
		if (Phase == 0)
		{
			static const int32 Fronts[] = { Cobble, Ashlar, FloorPlanks };
			const bool bFound = Deed == Fence ? Village->FindPart((int32)Kind::Fence, -1, Round ? 230.0 : 190.0, At) : Village->FindPart((int32)Kind::Floor, Fronts[Round], 165.0, At);
			if (!bFound && !bVillage) { Skip(Deed == Fence ? TEXT("this kind of place has no fences") : TEXT("this kind of place has no ground floor of cobble, cut stone or planks")); return; }
			if (!bFound) { Say(TEXT("none found")); ++Bad; Next(); return; }
			SetTool(Deed == Fence ? EVillageTool::Axe : EVillageTool::Pickaxe);
			Stand(At, true);
			Was = Village->NumPieces();
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 8) { SetControlRotation(Phase <= 2 ? Look : Look + FRotator(Deed == Fence ? -4.0 * (Phase % 5) : 0.0, 9.0 * (Phase % 3 - 1), 0.0)); Reach = 300.0; Swing(true); Tour.Next = Now + 1.2; }
		else if (Phase == 9) { SetControlRotation(Look); Tour.Next = Now + 1.5; }
		else { Shot(Name); Say(Pieces()); Bad += Village->NumPieces() <= Was; Next(); return; }
		++Phase;
		return;
	case Door:
	case Pull:
		SetTool(EVillageTool::Hands);
		Reach = 240.0;
		if (Phase == 0)
		{
			if (!Village->FindGrip(Deed == Door ? EVillageGrip::Open : EVillageGrip::PullOut, Round * 2, At))
			{
				if (bVillage) { Say(TEXT("none found")); Next(); }
				else Skip(Deed == Door ? TEXT("no door to open was found in this kind of place") : TEXT("nothing to pull out of a wall was found in this kind of place"));
				return;
			}
			Stand(At, true);
			Tour.Next = Now + 1.0;
		}
		else if (Phase == 1) { Shot(Name + TEXT("_before")); Say(TEXT("the hint says: ") + Hint); Tour.Next = Now + 0.3; }
		else if (Phase == 2) { Was = Village->NumPieces(); UseHands(Eyes, Way); Tour.Next = Now + 0.55; }
		else if (Phase == 3) { Shot(Name + TEXT("_during")); Tour.Next = Now + 1.4; }
		else if (Phase == 4)
		{
			Shot(Name + TEXT("_after"));
			const bool bHeld = Village->IsCarrying();
			Say(Deed == Door ? TEXT("the hint says: ") + Hint : bHeld ? FString::Printf(TEXT("holds %.1f kg"), Village->CarriedKg()) : FString(TEXT("holds NOTHING")));
			Bad += Deed == Pull && !bHeld;
			if (Deed == Door) UseHands(Eyes, Way); else PushOrThrow(Eyes, FRotator(12.0, Look.Yaw + 180.0, 0.0).Vector());
			if (Deed == Pull) SetControlRotation(FRotator(-8.0, Look.Yaw + 180.0, 0.0));
			Tour.Next = Now + 0.3;
		}
		else if (Phase == 5) { Shot(Name + TEXT("_last")); Tour.Next = Now + 1.4; }
		else { Say(TEXT("in the end the hint says: ") + Hint); Next(); return; }
		++Phase;
		return;
	case Fallen:                                                         // taken up: what fell before the player came, and what fell by itself since
		SetTool(EVillageTool::Hands);
		Reach = 240.0;
		if (Phase == 0)
		{
			if (!Village->FindFallen(Round % 2 == 0, Round * 3, At))
			{
				// A village has dozens of things that fell long ago; another kind of place may have a handful.
				if (!bVillage && Round % 2 == 0 && Round > 0) { Skip(TEXT("this kind of place has no more things that fell long ago")); return; }
				Say(TEXT("none found")); Bad += Round % 2 == 0; Next(); return;
			}
			Stand(At, true);
			Was = Village->NumRests();
			Tour.Next = Now + 0.8;
		}
		else if (Phase == 1) { Say(TEXT("the hint says: ") + Hint); UseHands(Eyes, Way); Tour.Next = Now + 0.7; }
		else if (Phase == 2)
		{
			SetControlRotation(FRotator(-8.0, Look.Yaw, 0.0));
			Tour.Next = Now + 0.8;
		}
		else if (Phase == 3)
		{
			Shot(Name + TEXT("_held"));
			Say(FString::Printf(TEXT("%s, %s; %d of %d old ones left"), Round % 2 ? TEXT("fell since") : TEXT("fell long ago"), Village->IsCarrying() ? *FString::Printf(TEXT("holds %.1f kg"), Village->CarriedKg()) : TEXT("holds NOTHING"), Village->NumRests(), Was));
			Bad += !Village->IsCarrying();
			PushOrThrow(Eyes, Way);
			Tour.Next = Now + 0.8;
		}
		else { Next(); return; }
		++Phase;
		return;
	case Push:
		SetTool(EVillageTool::Hands);
		if (Phase == 0)
		{
			if (!Village->FindGrip(EVillageGrip::Open, 5 + Round, At)) { if (bVillage) Next(); else Skip(TEXT("no door to push open was found in this kind of place")); return; }
			Stand(At, true); Tour.Next = Now + 0.8;
		}
		else if (Phase == 1) { PushOrThrow(Eyes, Way); Tour.Next = Now + 0.2; }
		else if (Phase == 2) { Shot(Name); Tour.Next = Now + 1.0; }
		else { Shot(Name + TEXT("_after")); Next(); return; }
		++Phase;
		return;
	case Walls:
	{
		float Radius, Half;
		Me->GetCapsuleComponent()->GetScaledCapsuleSize(Radius, Half);
		const int32 House = Round % FMath::Max(1, Village->NumBuildings());       // a place may have fewer buildings than there are rounds
		if (Phase == 0)
		{
			At = Village->GetViewOf(House, Round % 4, Round % 3 * 9.0 - 9.0);
			Was = TimesStuck;
			Stand(At, false);
			Tour.Next = Now + 1.6;
			++Phase;
			return;
		}
		FString What;
		const bool bFree = Village->MakeRoom(Me->GetActorLocation(), Radius - 3.0f, Half - 3.0f, nullptr, &What);
		Bad += !bFree;
		Say(FString::Printf(TEXT("%s, noticed %d times, now %.0f cm away from where it was put"), bFree ? TEXT("free") : *(TEXT("STILL INSIDE ") + What), TimesStuck - Was, FVector::Dist2D(Me->GetActorLocation(), Village->GetViewOf(House, Round % 4, Round % 3 * 9.0 - 9.0).GetLocation())));
		Next();
		return;
	}
	case Falling:
		if (Phase == 0)
		{
			At = Village->GetStart();
			At.AddToTranslation(FVector(0.0, 0.0, Me->Eyes->GetRelativeLocation().Z) + At.GetRotation().GetRightVector() * (130.0 * Round - 200.0));
			Stand(At, false);
			Was = TimesBumped;
			Tour.Next = Now + 0.8;
		}
		else if (Phase == 1)
		{
			static const double Sides[] = { 16.0, 26.0, 44.0, 70.0 };
			if (!Village->DropOn(Eyes + FVector(Round % 2 ? 9.0 : -7.0, 4.0, 260.0), Sides[Round])) { if (Tour.Blow++ < 40) return; Say(TEXT("nothing to drop")); Next(); return; }
			Tour.Blow = 0;
			Tour.Next = Now + 0.62;
		}
		else if (Phase == 2) { Shot(Name); Tour.Next = Now + 1.8; }
		else
		{
			Say(FString::Printf(TEXT("felt %d times; %s"), TimesBumped - Was, *Pieces()));
			Bad += TimesBumped == Was;
			Next();
			return;
		}
		++Phase;
		return;
	case Clip:                                                           // walls are broken: does what comes off end up inside other things?
		if (Phase == 0)
		{
			static const int32 What[] = { (int32)Kind::Wall, (int32)Kind::Wall, (int32)Kind::Garden, (int32)Kind::Roof, (int32)Kind::Wall };
			static const int32 Fronts[] = { -1, PaintedPlanks, -1, -1, GreyPlaster };
			if (!Village->FindPart(What[Round], Fronts[Round], 150.0, At) && !Village->FindPart((int32)Kind::Wall, -1, 150.0, At)) { Say(TEXT("none found")); Next(); return; }
			SetTool(Round == 1 ? EVillageTool::Axe : EVillageTool::Pickaxe);
			Stand(At, true);
			Was = Village->NumPieces();
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 12) { SetControlRotation(Look + FRotator(7.0 * (Phase % 3 - 1), 8.0 * (Phase % 4 - 1.5), 0.0)); Reach = 300.0; Swing(true); Tour.Next = Now + 1.2; }
		else if (Phase == 13) { SetControlRotation(Look); Tour.Next = Now + 2.5; }
		else
		{
			int32 Each, Built;
			Village->CountClipping(Each, Built);
			if (Each < 0) return;                                        // still at work
			Shot(Name);
			Say(FString::Printf(TEXT("%s; %d reach into each other, %d into the village"), *Pieces(), Each, Built));
			Next();
			return;
		}
		++Phase;
		return;
	case Footing:                                                        // on a piece that lies about, and another falls beside it: it should be like standing on a stone
	{
		static FVector Began, Most;
		static double Yaw, Turned, Until;
		const FVector Spot = Village->GetStart().GetLocation() + FVector(260.0, 260.0 * Round - 390.0, 0.0);
		const double Ground = Village->GroundAt(Spot);
		if (Phase == 0)
		{
			static const double Sides[] = { 40.0, 56.0, 70.0, 90.0 };
			if (!Village->DropOn(FVector(Spot.X, Spot.Y, Ground + 0.6 * Sides[Round]), Sides[Round])) { if (Tour.Blow++ < 60) return; Tour.Blow = 0; Say(TEXT("nothing to drop")); Next(); return; }
			Tour.Blow = 0;
			SetTool(EVillageTool::Hands);
			Stand(FTransform(FRotator::ZeroRotator, FVector(Spot.X, Spot.Y, Ground + 0.8 * Sides[Round] + 190.0)), false);
			Tour.Next = Now + 1.3;
			++Phase;
			return;
		}
		const FVector Here = Me->GetActorLocation();
		if (Phase == 1) { Began = Here; Most = FVector::ZeroVector; Turned = 0.0; Yaw = GetControlRotation().Yaw; Until = Now + 4.0; ++Phase; Village->DropOn(Here + FVector(75.0, 20.0, 60.0), 44.0); return; }
		Most.X = FMath::Max(Most.X, FVector::Dist2D(Here, Began));
		Most.Y = FMath::Max(Most.Y, Here.Z - Began.Z);
		Most.Z = FMath::Max(Most.Z, Me->GetVelocity().Size());
		Turned = FMath::Max(Turned, FMath::Abs(FRotator::NormalizeAxis(GetControlRotation().Yaw - Yaw)));
		if (Now < Until) return;
		Shot(Name);
		const UPrimitiveComponent* On = Cast<UPrimitiveComponent>(Me->GetMovementBaseObject());
		Say(FString::Printf(TEXT("moved %.0f cm, lifted %.0f cm, at most %.0f cm/s, turned %.1f degrees; stands on %s"), Most.X, Most.Y, Most.Z, Turned, On ? *Village->Describe(On) : TEXT("nothing")));
		Next();
		return;
	}
	case Rubble:                                                         // on a heap that has just come down: six seconds of walking about on it, then four of standing
	{
		static double Until, Turn, Walked, Fastest, Highest, Path;
		static int32 Thrown, Frames, Dropped;
		static FVector Last, Stood;
		static FRotator Faced;
		const FVector Spot = Village->GetStart().GetLocation() + FVector(260.0 + 300.0 * (Round / 6 % 4), 260.0 * (Round % 6) - 650.0, 0.0);
		const double Ground = Village->GroundAt(Spot);
		if (Phase == 0) { Dropped = 0; Tour.Blow = 0; SetTool(EVillageTool::Hands); ++Phase; return; }
		if (Phase == 1)
		{
			static const double Sides[] = { 40.0, 28.0, 60.0, 24.0, 48.0, 32.0, 72.0, 28.0, 36.0 };
			if (Dropped < 9 && Tour.Blow++ < 90) { if (Village->DropOn(FVector(Spot.X + 34.0 * FMath::Cos(2.4 * Dropped), Spot.Y + 34.0 * FMath::Sin(2.4 * Dropped), Ground + 40.0 + 34.0 * Dropped), Sides[Dropped])) ++Dropped; return; }
			Stand(FTransform(FRotator::ZeroRotator, FVector(Spot.X, Spot.Y, Ground + 400.0)), false);
			Until = Now + 11.0; Turn = 0.0; Fastest = Highest = Path = Walked = 0.0; Thrown = Frames = 0; Last = Me->GetActorLocation(); Faced = GetControlRotation(); ++Phase;
			return;
		}
		const FVector Here = Me->GetActorLocation(), V = Me->GetVelocity();
		const double Left = Until - Now;
		static TWeakObjectPtr<UPrimitiveComponent> Base;
		static FVector BaseWas;
		// Since the last look they have moved for as long as the last frame took, not this one.
		static double Took = 0.0;
		const double Then = Took;
		Took = GetWorld()->GetDeltaSeconds();
		const FVector BaseBy = Base.IsValid() ? Base->Bounds.Origin - BaseWas : FVector::ZeroVector;
		const TWeakObjectPtr<UPrimitiveComponent> Under = Base;
		Base = Cast<UPrimitiveComponent>(Me->GetMovementBaseObject());
		if (Base.IsValid()) BaseWas = Base->Bounds.Origin;
		if (Left < 10.0)                                                     // it has landed
		{
			++Frames;
			Fastest = FMath::Max(Fastest, V.Size2D());
			Highest = FMath::Max(Highest, V.Z);
			if (V.Size2D() > 330.0 || V.Z > 330.0 || FVector::Dist2D(Here, Last) > 7.0 + 330.0 * Then)
			{
				++Thrown;
				UE_LOG(LogVillage, Log, TEXT("[Deeds] rubble %d: thrown by %s in %.1f ms, mode %d, speed %s, on %s, %.1f s left; before on %s, which went %s"), Round, *(Here - Last).ToCompactString(), 1000.0 * Then, (int32)Move->MovementMode.GetValue(), *V.ToCompactString(), *Village->Describe(Move->CurrentFloor.HitResult.GetComponent()), Left, *Village->Describe(Under.Get()), *BaseBy.ToCompactString());
			}
			if (Left > 4.0)
			{
				// To and fro over the heap, never far from it.
				const FVector Out = (Spot - Here).GetSafeNormal2D();
				const double A = 2.3 * FMath::FloorToDouble(Left / 0.7) + Round;
				Me->AddMovementInput(FVector::Dist2D(Spot, Here) > 80.0 ? Out : FVector(FMath::Cos(A), FMath::Sin(A), 0.0), 1.0f);
				Stood = Here;
			}
			else if (Left > 3.4) Stood = Here;                              // time to come to a stop
			else
			{
				static int32 Told = 0;
				if (FVector::Dist(Here, Last) > 0.2 && ++Told < 60)
				{
					const FFindFloorResult& F = Move->CurrentFloor;
					UE_LOG(LogVillage, Log, TEXT("[Deeds] rubble %d: stirs by %s in %.1f ms, mode %d, speed %s, on %s (%s, %.2f cm under, normal %s)"), Round, *(Here - Last).ToCompactString(), 1000.0 * GetWorld()->GetDeltaSeconds(),
						(int32)Move->MovementMode.GetValue(), *V.ToCompactString(), *Village->Describe(F.HitResult.GetComponent()), F.bWalkableFloor ? TEXT("walkable") : TEXT("not walkable"), F.FloorDist, *F.HitResult.ImpactNormal.ToCompactString());
				}
				Path += FVector::Dist(Here, Last); Walked = FMath::Max(Walked, FVector::Dist(Here, Stood)); }
			Turn = FMath::Max(Turn, FMath::Abs(FRotator::NormalizeAxis(GetControlRotation().Yaw - Faced.Yaw)));
		}
		Last = Here;
		if (Left > 0.0) return;
		Shot(Name);
		Say(FString::Printf(TEXT("walking: at most %.0f cm/s along and %.0f up, thrown in %d of %d frames, turned %.1f degrees; standing: carried off %.0f cm, a way of %.0f cm in 3.4 s"), Fastest, Highest, Thrown, Frames, Turn, Walked, Path));
		Next();
		return;
	}
	case Shutter:                                                        // open shutters from near and from across the lane: do they flicker?
		if (Phase == 0)
		{
			if (!Village->FindShutter(FMath::Min(9, Village->NumBuildings() - 1), Round / 2, Round % 2 ? 1100.0 : 190.0, At))
			{
				if (bVillage) { Say(TEXT("none found")); Next(); } else Skip(TEXT("no open shutter was found in this kind of place"));
				return;
			}
			Stand(At, true);
			Tour.Next = Now + 1.5;
			++Phase;
			return;
		}
		Shot(Name);
		Next();
		return;
	case Bank:                                                           // a garden wall is broken, what comes off is salvaged, and a golem made of it
	{
		static double Before, Taken;
		static int32 Number;
		if (Phase == 0)
		{
			if (!Village->FindPart((int32)Kind::Garden, -1, 150.0, At) && !Village->FindPart((int32)Kind::Wall, -1, 150.0, At)) { Say(TEXT("none found")); Next(); return; }
			SetTool(EVillageTool::Pickaxe);
			Stand(At, true);
			Before = Keeper->TotalKg(); Taken = 0.0; Number = 0; Tour.Blow = 0;
			Tour.Next = Now + 0.6;
			++Phase;
		}
		else if (Phase <= 16) { SetControlRotation(Look + FRotator(9.0 * (Phase % 3 - 1), 9.0 * (Phase % 5 - 2.0), 0.0)); Swing(Phase % 2 == 0); Tour.Next = Now + 1.2; ++Phase; }
		else if (Phase == 17)                                            // everything that lies about and can be lifted
		{
			TArray<AVillageActor::FLight> Loose;
			Village->FindLight(Me->GetActorLocation(), 700.0, 0.0, AVillageActor::MostKg, Loose);
			if (!Loose.Num() || Tour.Blow++ > 60) { ++Phase; Tour.Next = Now + 0.3; return; }
			FVillageGrip G;
			G.What = EVillageGrip::PickUp;
			G.Piece = Loose[0].Piece;
			Stock Of = Stock::Count;
			village::Material Gone = village::NumMaterials;
			const double Got = Keeper->Salvage(G, Of, Gone);
			if (Gone != village::NumMaterials) return;                    // worth nothing and cleared away: it has no part in the sums
			if (FMath::Abs(Got - Salvaged * Loose[0].Kg) > 0.01) { ++Bad; Say(FString::Printf(TEXT("BAD: %.2f kg gave %.2f"), Loose[0].Kg, Got)); }
			Taken += Loose[0].Kg; ++Number;
			BankedAt = Now;
			if (Number == 3) Shot(TEXT("deed_bank_hud"));
			Tour.Next = Now + 0.05;
		}
		else if (Phase == 18)
		{
			Say(FString::Printf(TEXT("%d pieces of %.1f kg gave %.1f kg"), Number, Taken, Keeper->TotalKg() - Before));
			if (Number == 0 || FMath::Abs(Keeper->TotalKg() - Before - Salvaged * Taken) > 0.05) { ++Bad; Say(TEXT("BAD: the sums do not agree")); }
			int32 Rich = 0;
			for (int32 I = 1; I < NumStocks; ++I) if (Keeper->Kg((Stock)I) > Keeper->Kg((Stock)Rich)) Rich = I;
			if (Keeper->Kg((Stock)Rich) < GolemKg) { if (MakeGolem((Stock)Rich, false)) { ++Bad; Say(TEXT("BAD: a golem for less than 100 kg")); } Keeper->Credit((Stock)Rich, GolemKg); }
			Was = Rich;
			Before = Keeper->Kg((Stock)Rich);
			SetBankOpen(true);
			Tour.Next = Now + 0.5;
			++Phase;
		}
		else if (Phase == 19) { FScreenshotRequest::RequestScreenshot(Tour.Folder / TEXT("deed_bank_menu.png"), true, false); Tour.Next = Now + 0.8; ++Phase; }
		else if (Phase == 20)
		{
			SetBankOpen(false);
			Stand(Eyed(Village->GetStart()), false);
			SetControlRotation(FRotator(-28.0, Village->GetStart().Rotator().Yaw, 0.0));
			Tour.Next = Now + 0.5;
			++Phase;
		}
		else if (Phase == 21)
		{
			if (!MakeGolem((Stock)Was, false)) { ++Bad; Say(TEXT("BAD: no golem was made")); }
			else if (FMath::Abs(Before - Keeper->Kg((Stock)Was) - GolemKg) > 0.01) { ++Bad; Say(TEXT("BAD: it did not cost 100 kg")); }
			Tour.Next = Now + 0.75;
			++Phase;
		}
		else if (Phase == 22) { Shot(TEXT("deed_bank_born")); Tour.Next = Now + 1.6; ++Phase; }
		else { Shot(Name); Next(); }
		return;
	}
	case Golems:                                                         // one of every kind, in a row, and then a minute of their life
	{
		static TArray<float> Frames;
		static FVector Mid;
		static int32 Shots = 0;
		static double Began, Before0 = 0.0;
		const FTransform S0 = Village->GetStart();
		const FVector Ahead = S0.GetRotation().GetForwardVector(), Side = S0.GetRotation().GetRightVector(), Feet = S0.GetLocation() - FVector(0, 0, 90);
		if (Phase == 0)
		{
			SetTool(EVillageTool::Hands);
			while (Keeper->NumGolems()) Keeper->Reclaim(0);
			Stand(Eyed(S0), false);
			SetControlRotation(FRotator(-17.0, Ahead.Rotation().Yaw, 0.0));
			++Phase; Tour.Next = Now + 0.4; Tour.Blow = 0;
			return;
		}
		if (Phase <= NumStocks)
		{
			const Stock Of = (Stock)(Phase - 1);
			Keeper->Credit(Of, GolemKg);
			const double Bought = FPlatformTime::Seconds();
			if (!Keeper->Buy(Of, false, Feet + Ahead * (Phase % 2 ? 265.0 : 330.0) + Side * (Phase - 6) * 42.0, S0.Rotator().Yaw + 180.0) && !Keeper->Buy(Of, false, Feet, S0.Rotator().Yaw + 180.0)) { ++Bad; Say(FString::Printf(TEXT("BAD: no golem of %s"), *FString(nameOf(Of)))); }
			else Say(FString::Printf(TEXT("%s made in %.1f ms"), *FString(nameOf(Of)), 1000.0 * (FPlatformTime::Seconds() - Bought)));
			++Phase; Frames.Reset(); Shots = 0; Mid = Feet + Ahead * 300.0;
			if (Phase == NumStocks + 1) Tour.Next = Now + 0.4;
			return;
		}
		if (Phase <= NumStocks + 4 && Keeper->Golem(0)) { FVector Sum = FVector::ZeroVector; for (int32 I = 0; I < Keeper->NumGolems(); ++I) Sum += Keeper->Golem(I)->GetActorLocation(); SetControlRotation((Sum / Keeper->NumGolems() - Me->Eyes->GetComponentLocation()).Rotation()); }      // all of them
		if (Phase == NumStocks + 1) { Shot(TEXT("deed_golems_row")); Tour.Next = Now + 1.7; ++Phase; return; }
		if (Phase == NumStocks + 2)
		{
			// Something for them to carry.
			// Some for the workers, and some that the others can carry to their heap.
			for (int32 K = 0; K < 12; ++K) Village->DropOn(Mid + FVector(130.0 * FMath::Cos(K * 0.52), 130.0 * FMath::Sin(K * 0.52), 60.0), K % 2 ? 8.5 : 15.0);
			Shot(TEXT("deed_golems_whole")); Began = Now; ++Phase; return;
		}
		if (Phase == NumStocks + 3)
		{
			// Workers, as many as there can be, and golems up to the most there can be of all.
			static const Stock Kinds[] = { Stock::RedBrick, Stock::FieldStone, Stock::Timber, Stock::Sandstone, Stock::OldBrick };
			if (FParse::Param(FCommandLine::Get(), TEXT("VillageNoWorkers"))) { Tour.Next = Now + 2.6; ++Phase; return; }
			for (int32 K = 0; K < 5; ++K) { Keeper->Credit(Kinds[K], WorkerKg); if (!Keeper->Buy(Kinds[K], true, Mid + Side * (K - 2) * 60.0 - Ahead * 60.0, S0.Rotator().Yaw + 180.0)) { ++Bad; Say(TEXT("BAD: no worker")); } }
			Keeper->Credit(Stock::RedBrick, 2000.0);
			if (Keeper->CanMake(Stock::RedBrick, true)) { ++Bad; Say(TEXT("BAD: a sixth worker")); }
			for (int32 K = 0; K < 4; ++K) Keeper->Buy(Stock::RedBrick, false, Mid + Side * (K - 2) * 70.0 + Ahead * 90.0, 0.0);
			if (Keeper->NumGolems() != AVillageGolemKeeper::Most || Keeper->CanMake(Stock::RedBrick, false)) { ++Bad; Say(FString::Printf(TEXT("BAD: %d golems"), Keeper->NumGolems())); }
			Tour.Next = Now + 2.6; ++Phase; return;
		}
		if (Phase == NumStocks + 4) { Shot(TEXT("deed_golems_workers")); ++Phase; Began = Now; Frames.Reset(); Keeper->Spent = AVillageGolem::Spent = AVillageGolem::SpentJoints = 0.0; return; }
		const double T = Now - Began;
		Frames.Add(GetWorld()->GetDeltaSeconds() * 1000.0f);
		// The eyes go round them, now here, now there.
		static int32 Star = 0;
		Star = (int32)(T / 5.0) % 2 ? NumStocks + (int32)(T / 10.0) % 5 : ((int32)(T / 5.0) * 3) % NumStocks;
		if (const AVillageGolem* G = Keeper->Golem(Star))
		{
			const FVector To = G->GetActorLocation() + FVector(0, 0, 8.0), From = Me->Eyes->GetComponentLocation();
			const FVector Want = To - (To - From).GetSafeNormal2D() * 210.0;
			if (FVector::Dist2D(Want, From) > 60.0) Me->AddMovementInput((Want - From).GetSafeNormal2D(), 0.6f);
			SetControlRotation(FMath::RInterpTo(GetControlRotation(), (To - From).Rotation(), GetWorld()->GetDeltaSeconds(), 5.0f));
		}
		if (T > 3.6 + 5.0 * Shots && Phase == NumStocks + 5) { Shot(FString::Printf(TEXT("deed_golems_life_%d"), Shots)); ++Shots; }
		static const double Lasts = [] { double L = 75.0; FParse::Value(FCommandLine::Get(), TEXT("VillageGolemsFor="), L); return L; }();
		if (T < Lasts) return;
		// What they cost: the same picture with them, with them standing still, and without them.
		if (Phase == NumStocks + 5 && T < Lasts + 15.0)
		{
			static FVector4 Costs[5];
			static int32 Was9 = -1;
			const int32 Part = FMath::Min(4, (int32)((T - Lasts) / 3.0));
			if (Part != Was9) { Was9 = Part; Costs[Part] = FVector4(0, 0, 0, 0); Keeper->Rouse(Part < 3, Part < 4, Part < 1, Part < 2); }
			if (T - Lasts - 3.0 * Part > 1.0) Costs[Part] += FVector4(FPlatformTime::ToMilliseconds(GGameThreadTime), FPlatformTime::ToMilliseconds(GRenderThreadTime), FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()), 1.0);
			if (Part == 4 && T + 2.0 * GetWorld()->GetDeltaSeconds() > Lasts + 15.0 && Costs[4].W > 5.0)
			{
				const auto Mean = [&](int32 I) { return Costs[I] / FMath::Max(1.0, Costs[I].W); };
				const FVector4 A = Mean(0), L = Mean(1), J = Mean(2), Q = Mean(3), C = Mean(4);
				Say(FString::Printf(TEXT("a frame takes the game %.1f ms with them, %.1f without what they think and do, %.1f with stiff joints too, %.1f with them asleep, %.1f without them; its drawing %.1f, %.1f, %.1f; the graphics card %.1f, %.1f, %.1f"), A.X, L.X, J.X, Q.X, C.X, A.Y, Q.Y, C.Y, A.Z, Q.Z, C.Z));
				Costs[4].W = 0.0;                                            // said once
			}
			return;
		}
		if (Phase == NumStocks + 5) Keeper->Rouse(true, true);
		const FString All = Keeper->Deeds();
		Say(FString::Printf(TEXT("%d golems for %.0f s:%s %.1f kg brought in; they think %.2f ms, at most %.2f; a frame costs %.2f ms for their lives and %.2f for their bodies, %.2f of it their joints"), Keeper->NumGolems(), T, *All, Keeper->Mined, Keeper->ThoughtSum / FMath::Max(1, Keeper->Thoughts), Keeper->ThoughtMost, Keeper->Spent / FMath::Max(1, Frames.Num()), AVillageGolem::Spent / FMath::Max(1, Frames.Num()), AVillageGolem::SpentJoints / FMath::Max(1, Frames.Num())));
		if (!Keeper->HasMinds() || Keeper->Did[GolemEvent::Greeted] + Keeper->Did[GolemEvent::Told] + Keeper->Did[GolemEvent::Hit] == 0) { ++Bad; Say(TEXT("BAD: they do not live together")); }
		if (Phase == NumStocks + 5)
		{
			// One is picked up, held, and turned back into what it cost.
			if (!Keeper->PickUp(0)) { ++Bad; Say(TEXT("BAD: it cannot be picked up")); }
			Before0 = Keeper->Kg(Keeper->Golem(0)->Stock);
			++Phase; Tour.Next = Now + 1.6;
			return;
		}
		if (Phase == NumStocks + 6) { Shot(TEXT("deed_golems_held")); ++Phase; Tour.Next = Now + 0.4; return; }
		{
			const Stock Of = Keeper->Golem(0)->Stock;
			const int32 Had = Keeper->NumGolems();
			Before0 = Keeper->Kg(Of);                                   // a worker may have brought some in meanwhile
			if (!Salvage() || Keeper->NumGolems() != Had - 1 || FMath::Abs(Keeper->Kg(Of) - Before0 - GolemKg) > 0.01) { ++Bad; Say(TEXT("BAD: a golem did not give back 100 kg")); }
			for (int32 I = 0; I < Keeper->NumGolems(); ++I) if (Keeper->Golem(I)->bWorker) { const Stock Q = Keeper->Golem(I)->Stock; const double Kg = Keeper->Kg(Q); if (Keeper->Reclaim(I) != WorkerKg || FMath::Abs(Keeper->Kg(Q) - Kg - WorkerKg) > 0.01) { ++Bad; Say(TEXT("BAD: a worker did not give back 500 kg")); } break; }
		}
		while (Keeper->NumGolems()) Keeper->Reclaim(0);
		Next();
		return;
	}
	case Work:                                                           // a hole is knocked into a wall, and a worker of its stuff is bought before the rubble
	{
		static const int32 Fronts[] = { WhiteBrick, RedBrick, FieldStone, OldBrick, GreyStone, Ashlar, MossyBrick, MossyStone };
		static int32 Kind0 = 0, Blows0 = 0, Stuck = 0, Longest = 0, Now0 = 0;
		static double Began = 0.0, Mined0 = 0.0, BlowAt = 0.0, Sampled = 0.0;
		static TArray<FVector> Trail0;
		static bool bTried = false;                                      // a round of this deed has had a wall
		if (Phase == 0)
		{
			if (Round == 0) { Kind0 = 0; bTried = false; }
			// A wall that one stands before on the ground: a worker does not climb to a parapet (a block of offices has walls of
			// brick on its roof, and the worker of that round was bought on the ground under one).
			while (Kind0 < (int32)UE_ARRAY_COUNT(Fronts) && !Village->FindPart((int32)Kind::Wall, Fronts[Kind0], 170.0, At, 260.0)) ++Kind0;
			if (Kind0 >= (int32)UE_ARRAY_COUNT(Fronts))
			{
				// Once a round has had a wall this means that the rounds before had every kind there is.  In another kind of place
				// there may be none of them at all: then every round is one that was not tried.
				if (bVillage || bTried) { Say(TEXT("no more kinds of wall here")); Next(); }
				else Skip(TEXT("this place has no wall of the eight stuffs that workers are tried on"));
				return;
			}
			bTried = true;
			while (Keeper->NumGolems()) Keeper->Reclaim(0);
			SetTool(EVillageTool::Hammer);
			Stand(At, true);
			Tour.Next = Now + 0.6;
		}
		else if (Phase <= 10) { SetControlRotation(Look + FRotator(-26.0 + 11.0 * (Phase % 4), 11.0 * (Phase % 3 - 1), 0.0)); Swing(true); Tour.Next = Now + 1.2; }
		else if (Phase == 11) { Stand(FTransform(Look + FRotator(-18.0, 0.0, 0.0), Eyes - Look.Vector().GetSafeNormal2D() * 170.0), true); Tour.Next = Now + 2.5; }
		else if (Phase == 12)
		{
			const Stock Of = stockOf((Material)Fronts[Kind0]);
			const FVector Before = Eyes + Look.Vector().GetSafeNormal2D() * 200.0;
			Keeper->Credit(Of, WorkerKg);
			if (!Keeper->Buy(Of, true, FVector(Before.X, Before.Y, Village->GroundAt(Before)), Look.Yaw)) { ++Bad; Say(TEXT("BAD: no worker")); ++Kind0; Next(); return; }
			Began = BlowAt = Sampled = Now; Blows0 = Now0 = Keeper->Did[GolemEvent::Blow]; Mined0 = Keeper->Mined; Stuck = Longest = 0; Trail0.Reset();
		}
		else
		{
			// Stuck: for eight seconds it has neither struck nor come away from where it was.
			static const double Lasts = [] { double L = 45.0; FParse::Value(FCommandLine::Get(), TEXT("VillageWorkFor="), L); return L; }();
			const AVillageGolem* G = Keeper->Golem(0);
			if (!G) { ++Bad; Say(TEXT("BAD: the worker is gone")); ++Kind0; Next(); return; }
			SetControlRotation((G->GetActorLocation() - Eyes).Rotation());
			if (Now < Sampled + 1.0) return;
			Sampled = Now;
			Trail0.Add(G->GetActorLocation());
			if (Keeper->Did[GolemEvent::Blow] != Now0) { Now0 = Keeper->Did[GolemEvent::Blow]; BlowAt = Now; }
			Longest = FMath::Max(Longest, (int32)(Now - BlowAt));
			if (Now - BlowAt > 8.0 && Trail0.Num() > 8 && FVector::Dist2D(Trail0.Last(), Trail0[Trail0.Num() - 9]) < 60.0) ++Stuck;
			if (Trail0.Num() == 12 || Trail0.Num() == 30) Shot(FString::Printf(TEXT("%s_%d"), *Name, Trail0.Num()));
			if (Now - Began < Lasts) return;
			const int32 Blows = Now0 - Blows0;
			const bool bWell = Blows >= (int32)(Lasts / 15.0) && Stuck <= (int32)(Lasts / 9.0);
			Bad += !bWell;
			Say(FString::Printf(TEXT("%s%s worker: %d blows in %.0f s, the longest pause %d s, stuck for %d s, %.1f kg brought in"), bWell ? TEXT("") : TEXT("BAD: "), *FString(nameOf(G->Stock)), Blows, Now - Began, Longest, Stuck, Keeper->Mined - Mined0));
			while (Keeper->NumGolems()) Keeper->Reclaim(0);
			++Kind0; Next();
			return;
		}
		++Phase;
		return;
	}
	case Smash:                                                          // golems of a few kinds are smashed: what falls out of them weighs what they cost
	{
		static const Stock Kinds[] = { Stock::RedBrick, Stock::Timber, Stock::FieldStone, Stock::Slate, Stock::RottenWood };
		static int32 Kind0 = 0, Blows = 0;
		const FTransform S0 = Village->GetStart();
		const auto Around = [&](double& Kg) { Kg = Village->LooseKg(); return Village->NumPieces(); };
		static double Before = 0.0;
		if (Phase == 0) { Kind0 = 0; while (Keeper->NumGolems()) Keeper->Reclaim(0); Sweep(); SetTool(EVillageTool::Hammer); Stand(Eyed(S0), false); Tour.Next = Now + 0.6; Phase = 1; return; }
		if (Phase == 1)
		{
			if (Kind0 > (int32)UE_ARRAY_COUNT(Kinds)) { Next(); return; }
			const bool bWork = Kind0 == (int32)UE_ARRAY_COUNT(Kinds);
			const Stock Of = bWork ? Stock::OldBrick : Kinds[Kind0];
			Around(Before);
			Keeper->Credit(Of, WorkerKg);
			if (!Keeper->Buy(Of, bWork, Me->GetActorLocation() + Look.Vector().GetSafeNormal2D() * 130.0 - FVector(0, 0, 90), Look.Yaw + 180.0)) { ++Bad; Say(TEXT("BAD: no golem")); Next(); return; }
			Blows = 0; Phase = 2; Tour.Next = Now + 1.5;
			return;
		}
		if (Phase == 2)
		{
			const AVillageGolem* G = Keeper->Golem(0);
			if (!G)
			{
				if (Kind0 == 0) Shot(TEXT("deed_smash_falls"));
				Phase = 3; Tour.Next = Now + 3.5;
				return;
			}
			// It is held at arm's length, or it would have run away by now.
			const FVector To = G->GetActorLocation() - Eyes;
			if (To.Size() > Reach - 20.0) { Me->TeleportTo(G->GetActorLocation() - To.GetSafeNormal2D() * 130.0 + FVector(0, 0, 55), Me->GetActorRotation(), false, true); Tour.Next = Now + 0.1; return; }
			SetControlRotation(To.Rotation());
			if (Blows == 1 && Kind0 == 0) Shot(TEXT("deed_smash_cracked"));
			if (Swing(false)) ++Blows;
			if (Blows > 14) { ++Bad; Say(TEXT("BAD: it does not break")); Next(); return; }
			Tour.Next = Now + 0.2;
			return;
		}
		double Kg = 0.0;
		const int32 N = Around(Kg);
		const double Cost = Kind0 == (int32)UE_ARRAY_COUNT(Kinds) ? WorkerKg : GolemKg;
		const bool bWell = FMath::Abs(Kg - Before - Cost) < 0.12 * Cost;       // a corner may break off in the fall and turn to dust
		Bad += !bWell;
		Say(FString::Printf(TEXT("%s%d: smashed after %d swings, %.1f kg of its %.0f lie there, %d loose pieces about"), bWell ? TEXT("") : TEXT("BAD: "), Kind0, Blows, Kg - Before, Cost, N));
		if (Kind0 < 2) Shot(FString::Printf(TEXT("deed_smash_lies_%d"), Kind0));
		++Kind0; Phase = 1; Tour.Next = Now + 0.4;
		return;
	}
	case Raise:                                                          // a small house is built, looked at, broken into, and taken down
	{
		static double Paid = 0.0, Weight = 0.0;
		static int32 Pillar0 = INDEX_NONE, Before = 0;
		static FTransform Site;
		const FTransform S0 = Village->GetStart();
		const FVector Ahead = S0.GetRotation().GetForwardVector();
		const auto Put = [&](Stock Of, int32 Shape, const FVector& At0, double Turn)
		{
			const FTransform T(FRotator(0.0, Site.Rotator().Yaw + Turn, 0.0), Site.TransformPosition(At0));
			const double Kg = Village->BuildKg((uint8)Of, Shape);
			Keeper->Credit(Of, Kg);
			const int32 I = Village->Build((uint8)Of, Shape, T);
			if (I == INDEX_NONE || !Keeper->Spend(Of, Kg)) { ++Bad; Say(FString::Printf(TEXT("BAD: no %s"), AVillageActor::BuildName(Shape))); }
			else { Paid += Kg; Weight += Village->Weight(I); }
			return I;
		};
		if (Phase == 0)
		{
			while (Keeper->NumGolems()) Keeper->Reclaim(0);
			// What the deed before left in the air comes to rest first: the sweep takes only what lies, and this house is not asked
			// whether rubble is in its way.
			// A piece may slide down a slope for a while: after 15 s it is named, so that the log shows whether it goes anywhere, and
			// only one that is still not at rest after 30 s is something wrong.
			static double Since = 0.0;
			static bool bTold = false;
			if (Since == 0.0) { Since = Now; bTold = false; }
			if (Village->NumMoving() && Now - Since < 30.0)
			{
				if (!bTold && Now - Since > 15.0) { bTold = true; Say(FString::Printf(TEXT("after 15 s %d still move: %s"), Village->NumMoving(), *WhatMoves())); }
				Tour.Next = Now + 0.5;
				return;
			}
			if (Village->NumMoving()) { ++Bad; Say(FString::Printf(TEXT("BAD: after 30 s %d still move: %s"), Village->NumMoving(), *WhatMoves())); }
			Since = 0.0;
			Sweep();
			Paid = Weight = 0.0;
			const FVector P = S0.GetLocation() + Ahead * 480.0;
			double Most = -1.0e9;
			for (int32 K = 0; K < 9; ++K) Most = FMath::Max(Most, Village->GroundAt(P + FVector((K % 3 - 1) * 130.0, (K / 3 - 1) * 130.0, 0.0)));
			Site = FTransform(FRotator(0.0, Ahead.Rotation().Yaw - 90.0, 0.0), FVector(P.X, P.Y, Most - 8.0));
			// Walls about a floor of 2.4 by 2.4 m, of one stuff each side, with a floor of boards for a roof.
			Put(Stock::RedBrick, AVillageActor::Doorway, FVector(-60, -126, 0), 0.0); Put(Stock::RedBrick, AVillageActor::Window, FVector(60, -126, 0), 0.0);
			Put(Stock::FieldStone, AVillageActor::Wall, FVector(-60, 126, 0), 0.0); Put(Stock::FieldStone, AVillageActor::Wall, FVector(60, 126, 0), 0.0);
			Put(Stock::Timber, AVillageActor::Wall, FVector(-126, -60, 0), 90.0); Put(Stock::Timber, AVillageActor::Window, FVector(-126, 60, 0), 90.0);
			Put(Stock::Sandstone, AVillageActor::Wall, FVector(126, -60, 0), 90.0); Put(Stock::Plaster, AVillageActor::Wall, FVector(126, 60, 0), 90.0);
			for (const double X : { -66.0, 54.0 }) for (const double Y : { -66.0, 54.0 }) Put(X < 0 ? Stock::Timber : Stock::Slate, AVillageActor::Floor, FVector(X, Y, 240), 0.0);
			Put(Stock::GreyStone, AVillageActor::Steps, FVector(-60, -230, 0), 90.0); Put(Stock::ClayTile, AVillageActor::LowWall, FVector(230, -126, 0), 0.0);
			Pillar0 = Put(Stock::OldBrick, AVillageActor::Pillar, FVector(230, 0, 0), 0.0); Put(Stock::WhiteBrick, AVillageActor::Block, FVector(230, -126, 60), 0.0);
			if (FMath::Abs(Paid - Weight) > 0.01 * Paid) { ++Bad; Say(FString::Printf(TEXT("BAD: %.1f kg paid for %.1f"), Paid, Weight)); }
			SetTool(EVillageTool::Hammer);
			Stand(FTransform(FRotator(-6.0, Ahead.Rotation().Yaw, 0.0), Site.TransformPosition(FVector(40, -560, 190))), true);
			Before = Village->NumBuilt();
			Tour.Next = Now + 1.2;
		}
		else if (Phase == 1) { Shot(TEXT("deed_raise_house")); Stand(FTransform(FRotator(-28.0, Ahead.Rotation().Yaw + 35.0, 0.0), Site.TransformPosition(FVector(330, -420, 420))), true); Tour.Next = Now + 0.5; }
		else if (Phase == 2) { Shot(TEXT("deed_raise_above")); Tour.Next = Now + 6.0; }
		else if (Phase == 3)
		{
			// Nothing falls by itself.
			if (Village->NumBuilt() != Before || Village->NumMoving()) { ++Bad; Say(FString::Printf(TEXT("BAD: %d of %d still stand, %d move: %s"), Village->NumBuilt(), Before, Village->NumMoving(), *WhatMoves())); }
			// The way a person builds: looked at, placed, paid for, taken back.
			Stand(FTransform(FRotator(-30.0, Ahead.Rotation().Yaw + 180.0, 0.0), Site.TransformPosition(FVector(0, -330, 165))), true);
			Keeper->Credit(Stock::RedBrick, 5000.0);
			SetBuilding(true); BuildStock = (int32)Stock::RedBrick; BuildShape = AVillageActor::Wall;
			Tour.Next = Now + 0.4;
		}
		else if (Phase == 4)
		{
			Shot(TEXT("deed_raise_ghost"));
			const double Had = Keeper->TotalKg();
			const int32 N = Village->NumBuilt();
			const bool bPut = PutUp();
			const double Cost = Had - Keeper->TotalKg();
			if (!bPut || Village->NumBuilt() != N + 1 || FMath::Abs(Cost - Village->BuildKg((uint8)Stock::RedBrick, AVillageActor::Wall)) > 0.01) { ++Bad; Say(TEXT("BAD: it cannot be built by hand: ") + BuildWhy); }
			Tour.Next = Now + 0.5;
			Paid = Had;
		}
		else if (Phase == 5)
		{
			// The next one goes beside it, edge to edge.
			SetControlRotation(GetControlRotation() + FRotator(4.0, 24.0, 0.0));
			Tour.Next = Now + 0.3;
		}
		else if (Phase == 6)
		{
			Shot(TEXT("deed_raise_beside"));
			Say(FString::Printf(TEXT("beside it: %s"), bBuildFits ? TEXT("fits") : *BuildWhy));
			SetControlRotation(GetControlRotation() - FRotator(4.0, 24.0, 0.0));
			if (!TakeBack(Eyes, Look.Vector()) || FMath::Abs(Keeper->TotalKg() - Paid) > 0.01) { ++Bad; Say(TEXT("BAD: it does not come back whole")); }
			SetTool(EVillageTool::Hammer);
			Was = Village->NumPieces(); Before = Village->NumBuilt();
			Stand(FTransform(FRotator(0.0, Ahead.Rotation().Yaw, 0.0), Site.TransformPosition(FVector(60, -300, 60))), true);
			Tour.Next = Now + 0.6;
		}
		else if (Phase == 7) { Swing(false); Tour.Next = Now + 1.4; }        // under the window: a hole, and the wall stays
		else if (Phase == 8)
		{
			Shot(TEXT("deed_raise_hole"));
			if (Village->NumPieces() <= Was || Village->NumBuilt() != Before) { ++Bad; Say(FString::Printf(TEXT("BAD: a blow made %d pieces, %d of %d stand"), Village->NumPieces() - Was, Village->NumBuilt(), Before)); }
			else Say(FString::Printf(TEXT("a blow knocked %d pieces out, and the wall stands"), Village->NumPieces() - Was));
			Tour.Next = Now + 0.4;
		}
		else if (Phase == 9)
		{
			Stand(FTransform(FRotator(-10.0, Ahead.Rotation().Yaw, 0.0), Site.TransformPosition(FVector(230, -130, 90))), true);
			Tour.Next = Now + 0.5; Tour.Blow = 0;
		}
		else if (Phase < 15) { Swing(true); Tour.Next = Now + 1.5; }          // the pillar comes down
		else if (Phase == 15)
		{
			Shot(TEXT("deed_raise_pillar"));
			if (Village->NumBuilt() >= Before) { ++Bad; Say(TEXT("BAD: the pillar still stands")); }
			Say(FString::Printf(TEXT("%d of %d stand after five hard blows on the pillar"), Village->NumBuilt(), Before));
			double Kg0 = 0.0, Kg1 = 0.0;
			Before = Village->NumBuilt();
			Keeper->TryBuilt(Kg0, Kg1);
			const bool bSame = Kg0 > 1000.0 && FMath::Abs(Kg0 - Kg1) < 0.01 * Kg0 && Village->NumBuilt() == Before;
			Bad += !bSame;
			Say(FString::Printf(TEXT("%skept and read back: %.0f kg, then %.0f"), bSame ? TEXT("") : TEXT("BAD: "), Kg0, Kg1));
			Tour.Next = Now + 0.4;
		}
		else { Next(); return; }
		++Phase;
		return;
	}
	case Day:                                                            // the wrecking day: every blast, every kind of job, every gift, its end, and the way back
	{
		using EJob = FVillageRush::EJob;
		static double Kg0 = 0.0, Worst = 0.0, Mine = 0.0;
		static int32 Size = 0, Won0 = 0, Kind0 = 0;
		static TArray<AVillageActor::FSite> Sites;
		static const double Radii[] = { 145.0, 190.0, 230.0, 330.0 };
		const auto Fail = [&](const FString& Why) { ++Bad; Say(TEXT("BAD: ") + Why); };
		const auto See = [&](const FVector& P, double Off, double High) { const FVector Out = (Village->GetSquare() - P).GetSafeNormal2D(); const FVector From = P + Out * Off + FVector(0, 0, High); Stand(FTransform((P - From).Rotation(), From), true); };
		static int32 From[2] = {};
		// The heaviest houses, each for a blast of its own; a place with fewer of them than blasts gives its lightest again.
		const auto Site = [&](int32 I) -> const AVillageActor::FSite& { return Sites[FMath::Min(I, Sites.Num() - 1)]; };
		if (Phase == 0)
		{
			while (Keeper->NumGolems()) Keeper->Reclaim(0);
			Rush = MakeShared<FVillageRush>(this, Village.Get(), Keeper.Get());
			Stand(FTransform(Village->GetStart().GetRotation(), Village->GetStart().GetLocation() + FVector(0, 0, 70)), true);
			SetTool(EVillageTool::Hammer);
			Sites.Reset(); Village->GetSites(Sites);
			Sites.RemoveAll([](const AVillageActor::FSite& Q) { return !Q.bHouse; });
			Sites.Sort([](const AVillageActor::FSite& A, const AVillageActor::FSite& B) { return A.Kg > B.Kg; });
			if (!Sites.Num()) { Rush.Reset(); Skip(TEXT("no building stands in this place")); return; }
			Size = 0; Kind0 = 0;
			Tour.Next = Now + 14.0; Phase = 1;
			return;
		}
		if (Phase == 1)
		{
			Shot(TEXT("deed_day_jobs"));
			FString All;
			int32 Open = 0;
			for (const FVillageRush::FJob& J : Rush->GetJobs()) { Open += J.IsOpen(); All += FString::Printf(TEXT("; %s (%.0f s, %d points, %.0f m)"), *J.What, J.Whole, J.Points, FVector::Dist(J.At, Eyes) / 100.0); }
			if (Open < 3) Fail(FString::Printf(TEXT("only %d jobs are open"), Open));
			Say(FString::Printf(TEXT("%d jobs%s"), Open, *All));
			Phase = 2; Tour.Next = Now + 0.4;
			return;
		}
		if (Phase == 2)                                                  // four sizes, each at a house of its own
		{
			if (Size >= 4) { Phase = 5; return; }
			const AVillageActor::FSite& Q = Site(Size);
			See(Q.Door + FVector(0, 0, 150), 900.0, 260.0);
			Phase = 3; Tour.Next = Now + 0.8;
			return;
		}
		if (Phase == 3)
		{
			Kg0 = Village->GetBrokenKg(); Worst = 0.0;
			From[0] = Tour.Frames.Num(); From[1] = Tour.Busy.Num();
			Was = Village->NumPieces();
			const AVillageActor::FSite& Q = Site(Size);
			if (Size == 3) { Rush->Level = 5; if (!Rush->CallBoulder(Eyes, Look.Vector())) Fail(TEXT("no boulder")); }
			else { const FVector In = (Q.Middle - Q.Door).GetSafeNormal2D(), P = Q.Door + In * 100.0 + FVector(-In.Y, In.X, 0) * 150.0 + FVector(0, 0, 70); Village->Blast(P, Radii[Size]); OnBoom(P, Radii[Size]); Rush->Flashes.Add({ P, 0.0, Radii[Size] / 120.0 }); }
			Phase = 4; Tour.Blow = 0; Tour.Next = Now + (Size == 3 ? 1.5 : 0.15);
			return;
		}
		if (Phase == 4)
		{
			if (++Tour.Blow == 1) { Shot(FString::Printf(TEXT("deed_day_blast_%d"), Size)); Tour.Next = Now + 0.5; return; }
			if (Tour.Blow == 2) { Shot(FString::Printf(TEXT("deed_day_flies_%d"), Size)); Tour.Next = Now + 5.0; return; }
			if (Tour.Blow == 3) { Shot(FString::Printf(TEXT("deed_day_after_%d"), Size)); Tour.Next = Now + 0.4; return; }
			const double Kg = Village->GetBrokenKg() - Kg0;
			for (int32 K = From[0]; K < Tour.Frames.Num(); ++K) Worst = FMath::Max(Worst, (double)Tour.Frames[K]);
			for (int32 K = From[1]; K < Tour.Busy.Num(); ++K) Worst = FMath::Max(Worst, (double)Tour.Busy[K]);
			if (Kg < 100.0) Fail(TEXT("a blast broke nothing"));
			Say(FString::Printf(TEXT("a blast of %.0f cm: %.0f kg came off the %s of %.0f, %d loose pieces, the longest frame %.0f ms"), Radii[Size], Kg, *Site(Size).Name, Site(Size).Kg, Village->NumPieces(), Worst));
			++Size; Phase = 2;
			return;
		}
		if (Phase == 5)                                                  // its levels have come, and gifts with them
		{
			if (Rush->Level < 3 || !Rush->GetGifts().Num()) Fail(FString::Printf(TEXT("level %d, %d gifts"), Rush->Level, Rush->GetGifts().Num()));
			Shot(TEXT("deed_day_gifts"));
			Rush->Crates = 2;
			Phase = 6; Tour.Next = Now + 0.4;
			return;
		}
		if (Phase == 6)
		{
			for (int32 K = 0; K < 6 && Rush->GetGifts().Num(); ++K) Rush->Choose(K % 3);
			See(Site(4).Door + FVector(0, 0, 130), 600.0, 60.0);
			Kg0 = Village->GetBrokenKg();
			Phase = 7; Tour.Next = Now + 0.6;
			return;
		}
		if (Phase == 7) { if (!Rush->Throw(Eyes, (Look + FRotator(8.0, 0.0, 0.0)).Vector())) Fail(TEXT("no crate to throw")); Rush->Throw(Eyes, (Look + FRotator(8.0, 8.0, 0.0)).Vector()); Phase = 8; Tour.Next = Now + 0.5; return; }
		if (Phase == 8) { Shot(TEXT("deed_day_crate")); Won0 = Rush->Blasts; Phase = 9; Tour.Next = Now + 4.0; return; }
		if (Phase == 9)
		{
			if (Rush->Blasts < Won0 + 2) Fail(TEXT("a crate did not go off"));
			if (Village->GetBrokenKg() - Kg0 < 500.0) Fail(TEXT("the crates did no harm"));
			Say(FString::Printf(TEXT("two crates: %.0f kg"), Village->GetBrokenKg() - Kg0));
			Phase = 10;
			return;
		}
		if (Phase == 10)                                                 // each kind of job is offered and done
		{
			if (Kind0 == (int32)EJob::Count) { Phase = 13; return; }
			Stand(FTransform(Village->GetStart().GetRotation(), Village->GetStart().GetLocation() + FVector(0, 0, 70)), true);
			// Brick to build with, for the job that asks for building only: an order is never for a stuff that the bank is full of.
			if ((EJob)Kind0 == EJob::Raise) Keeper->Credit(Stock::OldBrick, 3000.0);
			Rush->Left = 500.0;
			Phase = 11; Tour.Blow = 0; Tour.Next = Now + 0.3;
			return;
		}
		if (Phase == 11 || Phase == 12)
		{
			const EJob K = (EJob)Kind0;
			const FVillageRush::FJob* J = Rush->GetJobs().FindByPredicate([K](const FVillageRush::FJob& Q) { return Q.IsOpen() && Q.Kind == K; });
			if (Phase == 11)
			{
				if (!J && (Rush->GetJobs().Num() > 12 || !Rush->Offer(K))) { Say(FString::Printf(TEXT("kind %d: no place for it just now"), Kind0)); if (++Tour.Blow > 5) { Fail(TEXT("it is never offered")); ++Kind0; Phase = 10; } Tour.Next = Now + 1.0; return; }
				if (!J) { Tour.Next = Now + 0.1; return; }
				Won0 = Rush->Won; Phase = 12; Tour.Blow = 0;
				const FVector At0 = J->At;
				if (K == EJob::Order) { Keeper->Credit((Stock)J->Stock, J->Need); Rush->HandOver(); }
				else if (K == EJob::Raise) for (int32 I = 0; I < 6; ++I) Village->Build((uint8)Stock::OldBrick, AVillageActor::Block, FTransform(FRotator::ZeroRotator, FVector(At0.X + 60.0 * I, At0.Y + 150.0, Village->GroundAt(FVector(At0.X + 60.0 * I, At0.Y + 150.0, At0.Z)) - 4.0)));
				else if (K == EJob::Wreck) { const TArray<int32> P = J->Panels; Village->Blast(At0, 330.0); }
				else Stand(FTransform(Look, At0 + FVector(0, 0, 110)), true);
				Tour.Next = Now + 1.0;
				return;
			}
			if (Rush->Won == Won0 && K == EJob::Wreck && J && ++Tour.Blow < 7) { Village->Blast(J->At + FVector(FMath::FRandRange(-250.0, 250.0), FMath::FRandRange(-250.0, 250.0), 0), 330.0); Tour.Next = Now + 1.5; return; }
			if (Rush->Won == Won0) Fail(FString::Printf(TEXT("a job of kind %d does not end when it is done"), Kind0));
			Say(FString::Printf(TEXT("kind %d: %d won, %d missed, %.0f points"), Kind0, Rush->Won, Rush->Missed, Rush->Points));
			++Kind0; Phase = 10; Tour.Next = Now + 0.3;
			return;
		}
		if (Phase == 13) { Shot(TEXT("deed_day_late")); Rush->Left = 0.3; Phase = 14; Tour.Next = Now + 1.0; return; }
		if (Phase == 14)
		{
			if (Rush || !Menu.IsValid()) Fail(TEXT("the day does not end"));
			Shot(TEXT("deed_day_over"));
			Mine = Keeper->TotalKg();
			Phase = 18; Tour.Next = Now + 0.6;
			return;
		}
		if (Phase == 18) { OpenFace(EFace::Modes); Phase = 19; Tour.Next = Now + 0.4; return; }
		if (Phase == 19) { Shot(TEXT("deed_day_modes")); Phase = 21; Tour.Next = Now + 0.6; return; }
		// The sheet that asks for the kind of place, which a tour is never shown by itself: a button for each kind there is.
		if (Phase == 21) { Wanted = { Village->Seed, true }; PlacesOffered = 0; OpenFace(EFace::Places); Phase = 22; Tour.Next = Now + 0.4; return; }
		if (Phase == 22)
		{
			if (!Menu.IsValid() || Face != EFace::Places || PlacesOffered != (int32)village::Place::Count) Fail(FString::Printf(TEXT("the sheet that asks for the kind of place offers %d kinds of %d"), PlacesOffered, (int32)village::Place::Count));
			Shot(TEXT("deed_day_places")); Phase = 20; Tour.Next = Now + 0.6;
			return;
		}
		if (Phase == 20)
		{
			SetMenuOpen(false);
			Phase = 15; Tour.Next = Now + 0.5;
			PlayRush(Village->Seed);                                     // into a whole village, with a bank of its own
			return;
		}
		if (Phase == 15)
		{
			if (!Rush || !Keeper->IsApart() || Keeper->TotalKg() > 0.0 || Keeper->NumGolems()) Fail(TEXT("the day does not begin with nothing"));
			Keeper->Credit(Stock::Slate, 77.0);
			Phase = 16; Tour.Next = Now + 0.5;
			PlayRush(Village->Seed);
			return;
		}
		if (Phase == 16)
		{
			if (!Rush || Keeper->TotalKg() > 0.0) Fail(TEXT("a second day keeps what the first one had"));
			Phase = 17; Tour.Next = Now + 0.5;
			PlayFree();
			return;
		}
		if (Rush || Keeper->IsApart() || FMath::Abs(Keeper->TotalKg() - Mine) > 0.01) Fail(FString::Printf(TEXT("the free village has %.1f kg instead of %.1f"), Keeper->TotalKg(), Mine));
		else Say(FString::Printf(TEXT("back in the free village with its %.1f kg"), Mine));
		Next();
		return;
	}
	case Pace:                                                           // how fast tools alone lift the level: a garden wall, then houses, without a pause but for the way
	{
		static TArray<AVillageActor::FSite> Sites;
		static int32 At0 = 0, Was0 = 1;
		static double Since = 0.0;
		if (Phase == 0)
		{
			Rush = MakeShared<FVillageRush>(this, Village.Get(), Keeper.Get());
			Village->GetSites(Sites);
			Sites.RemoveAll([](const AVillageActor::FSite& Q) { return Q.bHouse; });
			if (!Sites.Num() && !bVillage) { Rush.Reset(); Skip(TEXT("this kind of place has no walls that stand by themselves, which this deed strikes")); return; }
			SetTool(EVillageTool::Hammer);
			At0 = 0; Was0 = 1; Since = Now; Phase = 1; Tour.Blow = 0;
			return;
		}
		if (Rush->Level != Was0) { Was0 = Rush->Level; Say(FString::Printf(TEXT("level %d after %.0f s, %.0f kg"), Rush->Level, Now - Since, Rush->Broken())); }
		if (Now - Since > 80.0 || Rush->Level >= 3 || !Sites.Num()) { Say(FString::Printf(TEXT("%.0f kg in %.0f s, %d blows"), Rush->Broken(), Now - Since, Tour.Blow)); Rush.Reset(); Next(); return; }
		if (Tour.Blow % 12 == 0 && SwingAt >= 0.0 && Now >= SwingAt + SwingTook)
		{
			const AVillageActor::FSite& Q = Sites[At0++ % Sites.Num()];
			const FVector Out = (Q.Door - Q.Middle).GetSafeNormal2D(), From = Q.Middle + Out * 170.0 + FVector(0, 0, 40);
			Stand(FTransform((Q.Middle - From).Rotation(), From), true);
			++Tour.Blow; Tour.Next = Now + 3.0;                          // the way there
			return;
		}
		SetControlRotation(Look + FRotator(0.0, Tour.Blow % 2 ? 9.0 : -8.0, 0.0));
		if (Swing(true)) ++Tour.Blow;
		Tour.Next = Now + 0.1;
		return;
	}
	case Boom:                                                           // the largest blast, three times: how smoothly it goes
	{
		static TArray<AVillageActor::FSite> Sites;
		static int32 At0 = 0, From[2] = {};
		static double Moved = 0.0;
		if (Phase == 0)
		{
			Village->GetSites(Sites);
			Sites.RemoveAll([](const AVillageActor::FSite& Q) { return !Q.bHouse; });
			Sites.Sort([](const AVillageActor::FSite& A, const AVillageActor::FSite& B) { return A.Kg > B.Kg; });
			At0 = 1; Phase = 1;
		}
		if (!Sites.Num()) { Skip(TEXT("no building stands in this place")); return; }
		const AVillageActor::FSite& Q = Sites[FMath::Min(At0, Sites.Num() - 1)];
		const FVector Out = (Q.Door - Q.Middle).GetSafeNormal2D(), P = Q.Door - Out * 100.0 + FVector(0, 0, 90);
		if (Phase == 1)
		{
			if (At0 > 3 || At0 >= Sites.Num()) { Next(); return; }
			const FVector E = P + Out * 900.0 + FVector(0, 0, 200);
			Stand(FTransform((P - E).Rotation(), E), true);
			Phase = 2; Tour.Next = Now + 1.5;
			return;
		}
		if (Phase == 2) { From[0] = Tour.Frames.Num(); From[1] = Tour.Busy.Num(); Moved = Village->GetBrokenKg(); Was = 0; Village->Blast(P, 330.0); OnBoom(P, 330.0); Phase = 3; Tour.Blow = 0; return; }
		if (++Tour.Blow; Phase == 3)
		{
			Was = FMath::Max(Was, Village->NumMoving());
			double Sum = 0.0, Long = 0.0;
			int32 N = 0, Over = 0;
			const auto Add = [&](const TArray<float>& F, int32 K) { for (; K < F.Num(); ++K) { Sum += F[K]; ++N; Long = FMath::Max(Long, (double)F[K]); Over += F[K] > 50.0f; } };
			Add(Tour.Frames, From[0]); Add(Tour.Busy, From[1]);
			if (Sum < 7000.0) return;
			Say(FString::Printf(TEXT("%.0f kg, at most %d moving: %d frames in %.1f s, mean %.0f ms, longest %.0f, %d over 50 ms"), Village->GetBrokenKg() - Moved, Was, N, Sum / 1000.0, Sum / N, Long, Over));
			++At0; Phase = 1;
		}
		return;
	}
	case Play:                                                           // a whole wrecking day by a simple player: it goes for the job that pays best for its time, breaks with what it has, runs to golems and fuses.  It neither salvages nor builds
	{
		using EJob = FVillageRush::EJob;
		static TArray<AVillageActor::FSite> Sites;
		static TArray<FVector> GivenUp;
		static FVector JobAt, Near, Far, Aim, Charge;                    // Aim: where the tools strike; Charge: where the powder goes
		static FString JobWhat;
		static double Arrive = 0.0, Seen = 0.0, SeenAt = 0.0, NextShot = 0.0, NextThrow = 0.0, Since = 0.0;
		static int32 Level0 = 1, Blows = 0;
		static bool bThere = false;
		// It strikes the part of the job that it sees most of, and where four blows gave nothing it looks for another place.
		static TArray<FVector> Dull;
		static int32 AimBlows = 0, Stands = 0;
		static const bool bTell = FParse::Param(FCommandLine::Get(), TEXT("VillagePlayTells"));      // every part it chooses and leaves, in the log
		static double AimSeen = 0.0, NextLook = 0.0, AimPanelKg = 0.0;
		static int32 AimPanel = INDEX_NONE, SiteOf = INDEX_NONE, ChargeAt = INDEX_NONE;
		static TMap<int32, int32> Thrown;                                 // the charges each column has had
		static bool bAimed = false;
		if (Phase == 0) { JobWhat.Reset(); GivenUp.Reset(); Level0 = 1; Blows = 0; Phase = 1; Tour.Next = Now + 1.0; PlayRush(Village->Seed); return; }
		if (Phase == 1)
		{
			if (!Rush) { Tour.Next = Now + 0.5; return; }
			Village->GetSites(Sites);
			Since = Now; NextShot = Now + 20.0; Phase = 2;
			// -VillagePlayLevel=3: the day begins on that level, to see the later ones without the wait.  Such a day says nothing of the pace.
			if (int32 From = 0; FParse::Value(FCommandLine::Get(), TEXT("VillagePlayLevel="), From)) { Rush->Level = FMath::Clamp(From, 1, FVillageRush::MostLevel); if (Rush->Level >= 3) Rush->Crates = FMath::Max(Rush->Crates, 2); }
			return;
		}
		if (Phase == 3) { SetMenuOpen(false); PlayFree(); Phase = 4; Tour.Next = Now + 1.0; return; }
		if (Phase == 4) { Next(); return; }
		if (!Rush)
		{
			Say(FString::Printf(TEXT("the day: %.0f points, %d jobs done, %d missed, %.1f t broken, %d blasts, level %d, %d blows, %.0f s"), Over.Points, Over.Won, Over.Missed, Over.Broken / 1000.0, Over.Blasts, Over.Level, Blows, Now - Since));
			if (!Menu.IsValid()) { ++Bad; Say(TEXT("BAD: no panel at the end of the day")); }
			if (Over.Won < 3) { ++Bad; Say(TEXT("BAD: a player who tries wins fewer than three jobs")); }
			if (Over.Level < 3) { ++Bad; Say(TEXT("BAD: a player who tries never gets powder")); }
			Shot(TEXT("deed_play_over"));
			Phase = 3; Tour.Next = Now + 1.0;
			return;
		}
		Tour.Next = Now + 0.12;
		if (Rush->Level != Level0) { Level0 = Rush->Level; Say(FString::Printf(TEXT("%.0f s: level %d, %.1f t broken, %.0f points, %d jobs done, %d missed"), Now - Since, Rush->Level, Rush->Broken() / 1000.0, Rush->Points, Rush->Won, Rush->Missed)); }
		if (Rush->GetGifts().Num()) Rush->Choose(0);
		if (Now > NextShot) { NextShot = Now + 75.0; Shot(TEXT("deed_play")); }
		Rush->HandOver();
		const FVector Here = Me->GetActorLocation();
		const FVillageRush::FJob* J = JobWhat.IsEmpty() ? nullptr : Rush->GetJobs().FindByPredicate([&](const FVillageRush::FJob& Q) { return Q.IsOpen() && Q.What == JobWhat && Q.At.Equals(JobAt, 400.0); });
		if (!J)
		{
			if (bTell && !JobWhat.IsEmpty()) Say(FString::Printf(TEXT("   that job is over: %d done, %d missed so far"), Rush->Won, Rush->Missed));
			JobWhat.Reset();
			double Best = 0.0;
			for (const FVillageRush::FJob& Q : Rush->GetJobs())
			{
				if (!Q.IsOpen() || Q.Kind == EJob::Order || Q.Kind == EJob::Raise || GivenUp.ContainsByPredicate([&](const FVector& P) { return P.Equals(Q.At, 50.0); })) continue;
				// What it thinks it breaks in a second: so much in a village, and elsewhere as much more as that place asks for.
				const double Fair = FVillageRush::NumbersOf(Village->PlaceKind).WreckRate[Rush->Level - 1] / FVillageRush::NumbersOf(EVillagePlace::Village).WreckRate[Rush->Level - 1];
				const double Walk = FVector::Dist2D(Q.At, Here) / 420.0, Work = Q.Kind == EJob::Wreck ? (Q.Need - Q.Done) / ((Rush->Level >= 3 ? 400.0 : 40.0) * Fair) : 0.0;
				if (Walk + Work > Q.Left) continue;
				if (const double Worth = Q.Points / (5.0 + Walk + Work); Worth > Best) { Best = Worth; J = &Q; Arrive = Now + Walk; }
			}
			if (!J) return;
			JobWhat = J->What; JobAt = J->At; bThere = false; Seen = J->Done;
			Near = Far = Aim = J->At + FVector(0, 0, 40);
			Dull.Reset(); bAimed = false; NextLook = 0.0; Stands = 0;
			Thrown.Reset(); ChargeAt = INDEX_NONE;
			SiteOf = J->Kind == EJob::Wreck ? Sites.IndexOfByPredicate([&](const AVillageActor::FSite& Q) { return Q.Panels.Num() && Q.Panels[0] == J->Panels[0]; }) : INDEX_NONE;
			if (J->Kind == EJob::Wreck)
				if (const AVillageActor::FSite* S = Sites.IsValidIndex(SiteOf) ? &Sites[SiteOf] : nullptr)
				{
					const FVector In = (S->Middle - S->Door).GetSafeNormal2D();
					Near = S->Door + FVector(0, 0, 100);
					Far = S->Door - In * 420.0;
					Aim = S->bHouse ? S->Door + In * 140.0 + FVector(-In.Y, In.X, 0) * 130.0 + FVector(0, 0, 120) : S->Middle;
					// Where the job points at a column, the powder goes there.
					if (S->Columns.ContainsByPredicate([&](const AVillageActor::FColumn& C) { return C.At.Equals(J->At, 1.0); })) { Aim = J->At; Far = J->At - In * 420.0; }
					Far.Z = Village->GroundAt(Far) + 100.0;
				}
			Charge = Aim;
			Say(FString::Printf(TEXT("%.0f s: goes for \"%s\" (%d points, %.0f s left, %.0f s away)"), Now - Since, *J->What, J->Points, J->Left, Arrive - Now));
			return;
		}
		if (Now < Arrive) return;                                        // on its way
		const bool bPowder = J->Kind == EJob::Wreck && Rush->Level >= 3 && (Rush->Crates > 0 || Now < NextThrow);
		if (bPowder && Now >= NextThrow && Sites.IsValidIndex(SiteOf) && Sites[SiteOf].Columns.Num())
		{
			// A building on a frame comes down column by column: the next charge is for the whole column nearest to the last one
			// that it can stand before and see, as a person goes along a block.  Two charges that leave a column standing are enough.
			const AVillageActor::FSite& S = Sites[SiteOf];
			const UCapsuleComponent* Body = Me->GetCapsuleComponent();
			const FCollisionShape Shape = FCollisionShape::MakeCapsule(Body->GetScaledCapsuleRadius(), Body->GetScaledCapsuleHalfHeight());
			const FVector Down(0, 0, Me->Eyes->GetRelativeLocation().Z);
			FCollisionQueryParams Not(SCENE_QUERY_STAT(VillagePlayCharge), false, Me);
			const auto Whole = [&](const AVillageActor::FColumn& C) { return Village->StandingKg({ C.Panel }) > 0.9 * C.Kg && Thrown.FindRef(C.Panel) < 2; };
			if (!S.Columns.IsValidIndex(ChargeAt) || !Whole(S.Columns[ChargeAt]))
			{
				TArray<int32> Order;
				for (int32 K = 0; K < S.Columns.Num(); ++K) if (Whole(S.Columns[K])) Order.Add(K);
				Order.Sort([&](int32 A, int32 B) { return FVector::DistSquared2D(S.Columns[A].At, Charge) < FVector::DistSquared2D(S.Columns[B].At, Charge); });
				ChargeAt = INDEX_NONE;
				for (const int32 K : Order)
				{
					const FVector At = S.Columns[K].At, Out = (At - S.Middle).GetSafeNormal2D();
					for (const FVector& Way : { Out, FVector(-Out.Y, Out.X, 0.0), FVector(Out.Y, -Out.X, 0.0), -Out })
					{
						FHitResult Floor, Seen;
						const FVector From = At + Way * 420.0;
						if (!GetWorld()->LineTraceSingleByChannel(Floor, From + FVector(0, 0, 150), From - FVector(0, 0, 400), ECC_Visibility, Not)) continue;
						const FVector Middle = Floor.ImpactPoint + FVector(0, 0, Shape.GetCapsuleHalfHeight() + 3.0);
						if (GetWorld()->OverlapBlockingTestByChannel(Middle, FQuat::Identity, ECC_Pawn, Shape, Not)) continue;
						if (GetWorld()->LineTraceSingleByChannel(Seen, Middle + Down, At, ECC_Visibility, Not) && FVector::Dist(Seen.ImpactPoint, At) > 70.0) continue;
						ChargeAt = K; Charge = At; Far = Middle + Down;
						break;
					}
					if (ChargeAt != INDEX_NONE) break;
				}
				if (ChargeAt != INDEX_NONE)
				{
					if (bTell) Say(FString::Printf(TEXT("   a charge for the column %d, %.0f t, %.0f cm from where it stands"), S.Columns[ChargeAt].Panel, S.Columns[ChargeAt].Kg / 1000.0, FVector::Dist2D(Here, Far)));
					if (bThere) Arrive = Now + FVector::Dist2D(Here, Far) / 420.0;      // the way to the building is counted already
					bThere = false;
					return;
				}
			}
		}
		const FVector Post = bPowder ? Far : Near;
		if (!bThere || FVector::Dist2D(Here, Post) > 130.0)
		{
			// Where the game does not let a person stand, it has moved them out: after the third time that place is given up.
			if (bAimed && ++Stands > 3) { Dull.Add(Aim); bAimed = false; Stands = 0; Near = Here + FVector(0, 0, Me->Eyes->GetRelativeLocation().Z); return; }
			Stand(FTransform(((bPowder ? Charge : Aim) - Post).Rotation(), Post), true);
			if (!bThere) SeenAt = Now;
			bThere = true;
			Tour.Next = Now + 0.5;
			return;
		}
		Stands = 0;
		if (J->Kind != EJob::Wreck) { if (Now - SeenAt > 4.0) { GivenUp.Add(J->At); JobWhat.Reset(); } return; }
		if (J->Done > Seen + 1.0) { Seen = J->Done; SeenAt = Now; }
		if (Now - SeenAt > 16.0) { Say(TEXT("gives it up: nothing more comes off")); GivenUp.Add(J->At); JobWhat.Reset(); return; }
		if (!bPowder)
		{
			// Where a blow or two have taken nothing there is a hole, or something that does not give: it looks for another place, as a
			// person does who sees it.  (A swing is counted when it begins, so the one before it has landed.)
			if (bAimed && AimBlows >= 2)
			{
				if (J->Done < AimSeen + 4.0) { if (bTell) Say(FString::Printf(TEXT("   leaves it: the last blows took %.0f kg (the job: %.0f of %.0f kg, of %.0f the building has %.0f; the part %d had %.0f kg and has %.0f; %.0f kg broken in all)"), J->Done - AimSeen, J->Done, J->Need, J->First, Village->StandingKg(J->Panels), AimPanel, AimPanelKg, Village->StandingKg({ AimPanel }), Village->GetBrokenKg())); Dull.Add(Aim); bAimed = false; }
				else { AimBlows = 0; AimSeen = J->Done; }
			}
			if (!bAimed && Now >= NextLook)
			{
				// All round, from the feet to a little above the eyes: the upright part of the job of which the most is seen, rather a
				// near and a heavy one, and on it the nearest place that has not been tried and has room to stand before it.  A column
				// is narrow, so it comes late; a pane of glass weighs nothing, so it comes last.
				struct FSeen { int32 Rays = 0; bool bAny = false; FHitResult Nearest; FVector From = FVector::ZeroVector; };
				const UCapsuleComponent* Body = Me->GetCapsuleComponent();
				const FCollisionShape Shape = FCollisionShape::MakeCapsule(Body->GetScaledCapsuleRadius(), Body->GetScaledCapsuleHalfHeight());
				const FVector Down(0, 0, Me->Eyes->GetRelativeLocation().Z);
				TMap<int32, FSeen> Parts;
				FCollisionQueryParams Not(SCENE_QUERY_STAT(VillagePlay), false, Me);
				static const double Pitches[] = { -40.0, -28.0, -12.0, 0.0, 6.0 };      // the steepest sees a low wall from where it stands to strike it
				for (int32 K = 0; K < 48 * (int32)UE_ARRAY_COUNT(Pitches); ++K)
				{
					FHitResult Hit;
					if (!GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + FRotator(Pitches[K % UE_ARRAY_COUNT(Pitches)], 7.5 * (K / (int32)UE_ARRAY_COUNT(Pitches)), 0.0).Vector() * 1500.0, ECC_Visibility, Not)) continue;
					const UVillageBody* B = Cast<UVillageBody>(Hit.GetComponent());
					if (!B || B->Panel == INDEX_NONE || FMath::Abs(Hit.ImpactNormal.Z) > 0.5 || !J->Panels.Contains(B->Panel)) continue;
					FSeen& P = Parts.FindOrAdd(B->Panel);
					++P.Rays;
					if (Dull.ContainsByPredicate([&](const FVector& D) { return FVector::DistSquared(D, Hit.ImpactPoint) < FMath::Square(60.0); })) continue;
					if (P.bAny && Hit.Distance >= P.Nearest.Distance) continue;
					for (const double Far0 : { 150.0, 115.0, 190.0 })
					{
						// On its feet before the place, on whatever floor is there.
						const FVector From = Hit.ImpactPoint + Hit.ImpactNormal.GetSafeNormal2D() * Far0;
						FHitResult Floor;
						if (!GetWorld()->LineTraceSingleByChannel(Floor, From + FVector(0, 0, 60), From - FVector(0, 0, 400), ECC_Visibility, Not)) continue;
						const FVector Middle = Floor.ImpactPoint + FVector(0, 0, Shape.GetCapsuleHalfHeight() + 3.0);
						if (FVector::Dist(Middle + Down, Hit.ImpactPoint) > Reach - 15.0 || GetWorld()->OverlapBlockingTestByChannel(Middle, FQuat::Identity, ECC_Pawn, Shape, Not)) continue;
						P.Nearest = Hit; P.From = Middle + Down; P.bAny = true;
						break;
					}
				}
				double Most = 0.0;
				const FSeen* Pick = nullptr;
				for (const TPair<int32, FSeen>& P : Parts)
					if (const double Good = P.Value.Rays * FMath::Sqrt(FMath::Clamp(Village->StandingKg({ P.Key }), 1.0, 3000.0)) / (200.0 + P.Value.Nearest.Distance); P.Value.bAny && Good > Most) { Most = Good; Pick = &P.Value; }
				NextLook = Now + 2.0;
				if (Pick)
				{
					Aim = Pick->Nearest.ImpactPoint;
					Near = Pick->From;
					if (bTell) Say(FString::Printf(TEXT("   strikes %s, of which it sees %d rays, %.0f cm away"), *Village->Describe(Pick->Nearest.GetComponent()), Pick->Rays, Pick->Nearest.Distance));
					if (const UVillageBody* Its = Cast<UVillageBody>(Pick->Nearest.GetComponent())) { AimPanel = Its->Panel; AimPanelKg = Village->StandingKg({ AimPanel }); }
					bAimed = true; AimBlows = 0; AimSeen = J->Done; SeenAt = Now;
					Arrive = Now + FVector::Dist2D(Here, Near) / 420.0;
					return;
				}
			}
		}
		const FRotator To = ((bPowder ? Charge : Aim) - Eyes).Rotation();
		if (bPowder)
		{
			if (Now < NextThrow) return;
			SetControlRotation(To + FRotator(7.0, 0.0, 0.0));
			if (Rush->Throw(Eyes, (To + FRotator(7.0, FMath::FRandRange(-6.0, 6.0), 0.0)).Vector()))
			{
				NextThrow = Now + 3.2;
				if (Sites.IsValidIndex(SiteOf) && Sites[SiteOf].Columns.IsValidIndex(ChargeAt)) ++Thrown.FindOrAdd(Sites[SiteOf].Columns[ChargeAt].Panel);
			}
			return;
		}
		const double Wide = bAimed ? 0.5 : 1.0;                           // at a place it chose it aims; else it strikes about
		SetControlRotation(To + FRotator(Wide * FMath::FRandRange(-9.0, 6.0), Wide * FMath::FRandRange(-12.0, 12.0), 0.0));
		if (Swing(true)) { ++Blows; ++AimBlows; }
		return;
	}
	case Film:                                                           // only if asked for: every kind near by, workers at work, and company; -VillageFilm keeps every other frame
	{
		static TWeakObjectPtr<ACameraActor> Eye;
		static double Began = 0.0, Cut = -9.0;
		static FVector At0, To0;
		static int32 Star = 0, Other = 0, Shots = 0;
		const FTransform S0 = Village->GetStart();
		const FVector Ahead = S0.GetRotation().GetForwardVector(), Side = S0.GetRotation().GetRightVector(), Mid = S0.GetLocation() - FVector(0, 0, 90) + Ahead * 330.0;
		const double Dt = GetWorld()->GetDeltaSeconds(), T = Now - Began;
		if (!Eye.IsValid())
		{
			Eye = GetWorld()->SpawnActor<ACameraActor>(Mid, FRotator::ZeroRotator);
			Eye->GetCameraComponent()->SetFieldOfView(50.0f);
			Eye->GetCameraComponent()->bConstrainAspectRatio = false;
			SetViewTarget(Eye.Get());
			if (MyHUD) MyHUD->bShowHUD = false;
			SetTool(EVillageTool::Hands);
			Me->SetActorHiddenInGame(true);
		}
		// The camera stands so far off a golem, at an angle, and is slow to follow.
		const auto Watch = [&](const FVector& Of, double Yaw, double Far, double High, bool bJump)
		{
			FVector Q = Of;
			FHitResult Hit;
			static double Turned = 0.0;
			FCollisionQueryParams Not(SCENE_QUERY_STAT(GolemFilm), false);
			for (int32 K = 0; K < Keeper->NumGolems(); ++K) if (Keeper->Golem(K)) Not.AddIgnoredActor(Keeper->Golem(K));
			Not.AddIgnoredActor(Me);
			// From wherever nothing is in the way, and rather from where it has been.
			double Most = -1.0;
			const double Was0 = Turned;
			for (const double Off : { 0.0, 0.6, -0.6, 1.2, -1.2, 1.9, -1.9, 2.6, -2.6, 3.14 })
			{
				const FVector P = Of + FVector(Far * FMath::Cos(Yaw + Off), Far * FMath::Sin(Yaw + Off), High);
				const double Free = GetWorld()->LineTraceSingleByChannel(Hit, Of + FVector(0, 0, 25), P, ECC_Pawn, Not) ? Hit.Time : 1.0, Clear = Free - 0.06 * FMath::Abs(Off) + (Off == Was0 && !bJump ? 0.25 : 0.0);
				double Good = Clear;
				for (int32 K = 0; K < Keeper->NumGolems(); ++K)            // nobody's back before the lens
					if (const AVillageGolem* G = Keeper->Golem(K); G && K != Star && K != Other && FMath::PointDistToSegment(G->GetActorLocation(), P, Of) < 45.0) Good -= FVector::Dist2D(G->GetActorLocation(), Of) > 60.0 ? 0.45 : 0.1;
				if (Good > Most) { Most = Good; Turned = Off; Q = Of + (P - Of) * FMath::Max(0.35, Free - 0.06); }
			}
			At0 = bJump ? Q : FMath::VInterpTo(At0, Q, Dt, 2.2f);
			To0 = bJump ? Of : FMath::VInterpTo(To0, Of, Dt, 5.0f);
			Eye->SetActorLocationAndRotation(At0, (To0 - At0).Rotation());
		};
		if (Phase == 0)
		{
			if (int32 First = 0; Round == 0 && FParse::Value(FCommandLine::Get(), TEXT("VillageFilmFrom="), First)) Round = FMath::Clamp(First, 0, 2);      // 1: the workers, 2: the company
			while (Keeper->NumGolems()) Keeper->Reclaim(0);
			Stand(Eyed(FTransform(S0.GetRotation(), S0.GetLocation() - Ahead * 60.0 + Side * 60.0)), false);
			++Phase; Shots = 0; Star = -1; Began = Now; Cut = -9.0;
			return;
		}
		bFilming = true;
		if (Round == 0)                                                    // one after another
		{
			constexpr double Each = 3.6;
			const int32 I = (int32)(T / Each);
			if (I >= NumStocks) { Next(); return; }
			if (I != Star) { Star = I; while (Keeper->NumGolems()) Keeper->Reclaim(0); Keeper->Credit((Stock)I, GolemKg); Keeper->Buy((Stock)I, false, Mid, S0.Rotator().Yaw + 180.0); }
			const AVillageGolem* G = Keeper->Golem(0);
			const double U = T - I * Each;
			if (G) Watch(G->GetActorLocation() + FVector(0, 0, 3), FMath::DegreesToRadians(G->GetActorRotation().Yaw) + 0.75 - 0.42 * U, 165.0, 28.0, U < 0.1);
			if (U > 2.6 && Shots == I) { Shot(FString::Printf(TEXT("film_%02d"), I)); ++Shots; }
			return;
		}
		if (Round == 1)                                                    // workers, each followed for a while
		{
			static const double Each = [] { double L = 24.0; FParse::Value(FCommandLine::Get(), TEXT("VillageWorkFor="), L); return L; }();
			// Those that find something of theirs here.
			static TArray<Stock> Kinds;
			if (Star < 0)
			{
				Kinds.Reset();
				const Stock All[] = { Stock::ClayTile, Stock::Slate, Stock::Timber, Stock::FieldStone, Stock::RedBrick, Stock::Plaster, Stock::GreyStone, Stock::OldBrick, Stock::Sandstone, Stock::WhiteBrick, Stock::RottenWood };
				for (int32 Pass = 0; Pass < 2; ++Pass) for (const Stock S : All)
				{
					AVillageActor::FQuarry Q;
					bool bMore = true, bHas = Pass > 0;
					for (int32 Try = 0; Try < 60 && bMore && !bHas; ++Try) bHas = Village->FindQuarry((uint8)S, Mid, Mid, 2600.0, {}, Q, bMore);
					if (bHas && Kinds.Num() < 5) Kinds.AddUnique(S);
				}
			}
			const int32 I = (int32)(T / Each);
			if (Star < 0) for (int32 K = 0; K < 5; ++K) { Keeper->Credit(Kinds[K], WorkerKg); Keeper->Buy(Kinds[K], true, Mid + Side * (K - 2) * 60.0, S0.Rotator().Yaw + 180.0); }
			if (I >= 5 || !Keeper->Golem(I)) { Say(FString::Printf(TEXT("%d blows, %.1f kg brought in"), Keeper->Did[GolemEvent::Blow], Keeper->Mined)); Next(); return; }
			const AVillageGolem* G = Keeper->Golem(I);
			const bool bNew = I != Star;
			if (bNew) { Star = I; Cut = FMath::DegreesToRadians(G->GetActorRotation().Yaw) + 0.9; }
			Cut += FMath::FindDeltaAngleRadians(Cut, FMath::DegreesToRadians(G->GetActorRotation().Yaw) + 0.9) * FMath::Min(1.0, 0.8 * Dt);
			Watch(G->GetActorLocation(), Cut, 230.0, 60.0, bNew);
			if (T > 3.0 + 6.0 * Shots) { Shot(FString::Printf(TEXT("film_work_%d"), Shots)); ++Shots; }
			return;
		}
		static const double Lasts = [] { double L = 60.0; FParse::Value(FCommandLine::Get(), TEXT("VillageGolemsFor="), L); return L; }();
		if (Star < 0) { while (Keeper->NumGolems()) Keeper->Reclaim(0); for (int32 K = 0; K < NumStocks; ++K) { Keeper->Credit((Stock)K, GolemKg); Keeper->Buy((Stock)K, false, Mid + Side * (K - 5) * 45.0 + Ahead * (K % 2) * 70.0, S0.Rotator().Yaw + 180.0); } Star = 0; }
		if (T > Lasts) { Next(); bFilming = false; SetViewTarget(Me); Me->SetActorHiddenInGame(false); if (MyHUD) MyHUD->bShowHUD = true; if (Eye.IsValid()) Eye->Destroy(); while (Keeper->NumGolems()) Keeper->Reclaim(0); return; }
		const bool bCut = Now > Cut + 6.0;
		if (bCut && T > 1.0)                                               // the two that are most taken up with one another
		{
			double Best = 1e9;
			for (int32 A = 0; A < Keeper->NumGolems(); ++A) for (int32 C = A + 1; C < Keeper->NumGolems(); ++C)
			{
				const AVillageGolem* G = Keeper->Golem(A), * H = Keeper->Golem(C);
				if (!G || !H) continue;
				const FVector D = (H->GetActorLocation() - G->GetActorLocation()).GetSafeNormal2D();
				const double Far = FVector::Dist2D(G->GetActorLocation(), H->GetActorLocation()) - 60.0 * (G->GetActorForwardVector() | D) + 60.0 * (H->GetActorForwardVector() | D) + (A == Star && C == Other ? 80.0 : 0.0)
					- 90.0 * (G->Wants.words[(int32)Move::Strike] + H->Wants.words[(int32)Move::Strike] + G->Wants.words[(int32)Move::Hug] + G->Wants.words[(int32)Move::Palms]);
				if (Far < Best) { Best = Far; Star = A; Other = C; }
			}
			Cut = Now;
		}
		if (const AVillageGolem* G = Keeper->Golem(Star), * H = Keeper->Golem(Other); G && H)
		{
			const FVector D = H->GetActorLocation() - G->GetActorLocation();
			Watch(0.5 * (G->GetActorLocation() + H->GetActorLocation()), FMath::Atan2(D.Y, D.X) + UE_HALF_PI, FMath::Clamp(140.0 + 0.9 * D.Size2D(), 180.0, 420.0), 55.0, bCut);
		}
		if (T > 3.0 + 6.0 * Shots) { Shot(FString::Printf(TEXT("film_life_%d"), Shots)); ++Shots; }
		return;
	}
	default:
		UE_LOG(LogVillage, Log, TEXT("[Deeds] all done, %d of them badly, %d skipped."), Bad, Skipped);
		Deed = Bad = Skipped = 0;
		Reach = 240.0;
		SetTool(EVillageTool::Hammer);
		static const bool bOnly = FParse::Param(FCommandLine::Get(), TEXT("VillageOnlyDeeds"));
		Tour.Step = bOnly ? 5 : 2;
		Tour.Blow = 0;
		Tour.Next = Now + 0.6;
	}
}

// -VillageNext=offices_3: the tour asks once for another place.  A number alone stays with the kind of place that is there; "offices_3"
// names the kind as well, as the names of kept files do.
static bool bNextAsked = false;

bool AVillageController::TourNext()
{
	FString Next;
	if (bNextAsked || !FParse::Value(FCommandLine::Get(), TEXT("VillageNext="), Next)) return false;
	bNextAsked = true;
	FVillageKey To = Village->GetKey();
	FString Named, Number;
	if (Next.Split(TEXT("_"), &Named, &Number) && ReadPlace(Named, To.Place)) To.Seed = FCString::Atoi64(*Number); else To.Seed = FCString::Atoi64(*Next);
	UE_LOG(LogVillage, Log, TEXT("[Tour] asks for %hs %lld from %s."), village::nameOf((village::Place)To.Place), To.Seed, Village->IsLoading() ? TEXT("a place that is being made") : TEXT("a place that stands"));
	NewPlace(To.Place, To.Seed);
	return true;
}

void AVillageController::TourLoading()
{
	const double Now = GetWorld()->GetTimeSeconds();
	static FString Next;
	static bool bShown = FParse::Param(FCommandLine::Get(), TEXT("VillageNoPictures"));
	if (!bShown && Now > 5.0)
	{
		bShown = true;
		Tour.Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("VillageTour"));
		FScreenshotRequest::RequestScreenshot(Tour.Folder / TEXT("loading.png"), true, false);
		return;
	}
	// The menu, as E would open it.  After the picture, also where both are due at once (a second place, asked for late): with a
	// menu over this screen, taking one never comes back.
	if (static bool bMenu = false; !bMenu && Now > 6.0 && !FScreenshotRequest::IsScreenshotRequested())
	{
		bMenu = true;
		if (FParse::Value(FCommandLine::Get(), TEXT("VillageNext="), Next)) { UE_LOG(LogVillage, Log, TEXT("[Tour] opens the menu while loading.")); SetMenuOpen(true); }
	}
	if (!bNextAsked && Now > 8.0 && TourNext()) return;                        // another place while this one's textures are being made
}

void AVillageController::TourTick(float DeltaTime)
{
	const double Now = GetWorld()->GetTimeSeconds();
	ACharacter* Me = GetCharacter();
	UCharacterMovementComponent* Move = Me->GetCharacterMovement();
	const auto Report = [](const TCHAR* What, TArray<float> F)
	{
		if (F.Num() < 3) return;
		F.Sort();
		double Sum = 0.0;
		int32 Slow = 0;
		for (const float X : F) { Sum += X; Slow += X > 50.0f; }
		UE_LOG(LogVillage, Log, TEXT("[Tour] %s: %d frames, mean %.1f ms (%.0f a second), middle %.1f, slowest hundredth %.1f, longest %.1f, over 50 ms: %d."),
			What, F.Num(), Sum / F.Num(), 1000.0 * F.Num() / Sum, F[F.Num() / 2], F[FMath::Min(F.Num() - 1, F.Num() * 99 / 100)], F.Last(), Slow);
	};
	// Pictures are packed and written on other threads: that takes far longer than the frame they show.
	if (static bool bBound = false; !bBound)
	{
		bBound = true;
		UGameViewportClient::OnScreenshotCaptured().AddLambda([](int32 W, int32 H, const TArray<FColor>& Pixels)
		{
			UE::Tasks::Launch(UE_SOURCE_LOCATION, [W, H, Pixels, File = FScreenshotRequest::GetFilename()]
			{
				TArray64<uint8> Packed;
				if (FImageUtils::CompressImage(Packed, *FPaths::GetExtension(File), FImageView(Pixels.GetData(), W, H), File.EndsWith(TEXT("jpg")) ? 90 : 0)) FFileHelper::SaveArrayToFile(Packed, *File);
			}, UE::Tasks::ETaskPriority::BackgroundNormal);
		});
	}
	// -VillageFilm: every other frame of a film is kept, for a run with a fixed time step; with -VillageFilmAll of whatever is done.
	static const bool bAll = FParse::Param(FCommandLine::Get(), TEXT("VillageFilmAll"));
	if (static const bool bFilm = FParse::Param(FCommandLine::Get(), TEXT("VillageFilm")); bFilm && (bFilming || (bAll && Tour.Step > 1)) && !FScreenshotRequest::IsScreenshotRequested())
	{
		static int32 Frame = 0;
		if (++Frame % 2) FScreenshotRequest::RequestScreenshot(Tour.Folder / TEXT("Film") / FString::Printf(TEXT("%05d.jpg"), Frame / 2), false, false);
	}
	const auto Stand = [&](const FTransform& At)
	{
		Me->TeleportTo(At.GetLocation(), At.Rotator(), false, true);
		SetControlRotation(At.Rotator());
	};
	if (Tour.Step == 0)
	{
		if (Loading.IsValid()) return;
		// A place whose textures were kept stands before the tour could ask for another while it was made.  Then it asks from the
		// place that stands, with rubble lying in it, as somebody does from the menu.
		if (static FString Next; !bNextAsked && FParse::Value(FCommandLine::Get(), TEXT("VillageNext="), Next))
		{
			static double Since = 0.0;
			if (Since == 0.0) { Since = Now; Village->Blast(Village->GetStart().GetLocation() + Village->GetStart().GetRotation().GetForwardVector() * 500.0, 230.0); }
			if (Now - Since > 4.0) TourNext();
			return;
		}
		Tour.Folder = FPaths::ConvertRelativePathToFull(FPaths::ProjectSavedDir() / TEXT("VillageTour"));
		Tour.Step = 1;
		Tour.Began = Now;
		Tour.Next = Now + 6.0;
		UE_LOG(LogVillage, Log, TEXT("[Tour] begins in %s, graphics %s."), *Village->GetPlaceName(), bFastGraphics ? TEXT("fast") : TEXT("full"));
	}
	// The menu that -VillageNext opened while the place was made stays for the first picture, which shows its title; then it is in the way.
	if (static bool bShut = false; !bShut && bNextAsked && Tour.Step > 1) { bShut = true; if (Menu.IsValid()) SetMenuOpen(false); }
	// Taking a picture stops the game for a moment, which is not the game's doing.
	if (Now - Tour.Began > 3.0 && Now - Tour.ShotAt > 0.8)
	{
		(Village->IsBusy() || Village->NumMoving() > 0 ? Tour.Busy : Tour.Frames).Add(1000.0f * DeltaTime);
		Tour.Parts += FVector4(FPlatformTime::ToMilliseconds(GGameThreadTime), FPlatformTime::ToMilliseconds(GRenderThreadTime), FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()), 1.0);
		if (DeltaTime > 0.06f) UE_LOG(LogVillage, Log, TEXT("[Tour] a slow frame of %.0f ms at step %d, house %d, blow %d; the game %.1f, drawing %.1f, the graphics card %.1f; %.1f s after the last picture."), 1000.0f * DeltaTime, Tour.Step, Tour.House, Tour.Blow, FPlatformTime::ToMilliseconds(GGameThreadTime), FPlatformTime::ToMilliseconds(GRenderThreadTime), FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()), Now - Tour.ShotAt);
	}
	if (Tour.Step == 1)                                  // a look around from where one starts
	{
		static const bool bStill = FParse::Param(FCommandLine::Get(), TEXT("VillageStill")), bProfile = FParse::Param(FCommandLine::Get(), TEXT("VillageProfile"));
		if (bProfile && Tour.Blow < 1 && Now > Tour.Began + 4.0) { ++Tour.Blow; ConsoleCommand(TEXT("r.ProfileGPU.ShowUI 0")); ConsoleCommand(TEXT("ProfileGPU")); }
		static const TArray<FString> Tries = []
		{
			FString Text;
			TArray<FString> Out;
			if (FParse::Value(FCommandLine::Get(), TEXT("VillageTry="), Text, false)) Text.ParseIntoArray(Out, TEXT("|"));
			return Out;
		}();
		if (Tries.Num())                                  // what each setting costs: with it and without it by turns, in one run
		{
			constexpr double Each = 1.6, Settle = 0.45;
			constexpr int32 Turns = 6;
			static double Sums[2][4] = {};
			static int32 At = -1;
			static FString Was, Became;
			const double T = Now - Tour.Began - 3.0;
			if (T < 0.0) return;
			const int32 Turn = (int32)(T / Each), Which = Turn / Turns;
			FString Name, Value;
			if (Turn != At)
			{
				if (At >= 0 && Turn / Turns != At / Turns)
				{
					if (Tries[At / Turns].Split(TEXT(" "), &Name, &Value))
						if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(*Name)) V->Set(*Was, ECVF_SetByConsole);
					const auto Mean = [](int32 S, int32 K) { return Sums[S][K] / FMath::Max(1.0, Sums[S][3]); };
					UE_LOG(LogVillage, Log, TEXT("[Try] %-42s (%s to %s) frame %.2f to %.2f ms, drawing %.2f to %.2f, the graphics card %.2f to %.2f"), *Tries[At / Turns], *Was, *Became, Mean(0, 0), Mean(1, 0), Mean(0, 1), Mean(1, 1), Mean(0, 2), Mean(1, 2));
					FMemory::Memzero(Sums);
				}
				At = Turn;
				if (Turn % Turns == 0) Was = Became = TEXT("not found");
				if (Which >= Tries.Num()) { Tour.Step = 5; Tour.Next = Now; return; }
				if (Tries[Which].Split(TEXT(" "), &Name, &Value))
					if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(*Name))
					{
						if (Turn % Turns == 0) Was = V->GetString();
						V->Set(Turn % 2 ? *Value : *Was, ECVF_SetByConsole);
						if (Turn % 2) Became = V->GetString();
					}
			}
			if (T - Turn * Each > Settle)
			{
				double* S = Sums[Turn % 2];
				S[0] += 1000.0 * DeltaTime; S[1] += FPlatformTime::ToMilliseconds(GRenderThreadTime); S[2] += FPlatformTime::ToMilliseconds(RHIGetGPUFrameCycles()); S[3] += 1.0;
			}
			return;
		}
		if (bStill)                                       // stands still, to tell the engine's own pauses from the game's
		{
			if (Now > Tour.Began + 82.0) { Tour.Step = 5; Tour.Next = Now; }
			return;
		}
		static const bool bFeet = FParse::Param(FCommandLine::Get(), TEXT("VillageFeet")), bFaces = FParse::Param(FCommandLine::Get(), TEXT("VillageFaces"));
		static const bool bDeeds = FParse::Param(FCommandLine::Get(), TEXT("VillageDeeds"));
		if (Now > Tour.Next) { Tour.Blow = 0; Shot(TEXT("start")); Tour.Step = bDeeds ? 9 : bFeet ? 8 : bFaces ? 3 : 2; Tour.Next = Now + 0.6; }
		return;
	}
	if (Tour.Step == 8) { if (Now > Tour.Next) FeetTick(Now); return; }
	if (Tour.Step == 9) { if (Now > Tour.Next) DeedsTick(Now); return; }
	if (Tour.Step == 2)                                  // along the lane, turning the head
	{
		static const bool bLook = FParse::Param(FCommandLine::Get(), TEXT("VillageLook"));       // only the walk and the view from above
		if (Now > Tour.Next + 14.0) { Tour.Step = bLook ? 4 : 3; Tour.Next = Now; Tour.Blow = bLook ? 1000 : 0; return; }
		LookBy(18.0 * DeltaTime * FMath::Sin(0.9 * (Now - Tour.Next)), 0.0);
		Me->AddMovementInput(FRotator(0.0, Village->GetStart().Rotator().Yaw, 0.0).Vector(), 1.0f);
		if (Now > Tour.Next + 3.4 * (Tour.Blow + 1)) { ++Tour.Blow; Shot(TEXT("walk")); }
		return;
	}
	if (Tour.Step == 3)                                  // one part of every kind, with the tool one would take
	{
		using namespace village;
		struct FPart { const TCHAR* Name; Kind What; int32 Front; EVillageTool With; double Far; };
		static const FPart OfVillage[] = {
			{ TEXT("old_brick"), Kind::Wall, OldBrick, EVillageTool::Hammer, 260 }, { TEXT("red_brick"), Kind::Wall, RedBrick, EVillageTool::Hammer, 260 },
			{ TEXT("grey_stone"), Kind::Wall, GreyStone, EVillageTool::Pickaxe, 260 }, { TEXT("field_stone"), Kind::Wall, FieldStone, EVillageTool::Pickaxe, 260 },
			{ TEXT("white_brick"), Kind::Wall, WhiteBrick, EVillageTool::Hammer, 260 },
			{ TEXT("cut_stone"), Kind::Wall, Ashlar, EVillageTool::Pickaxe, 260 }, { TEXT("plaster"), Kind::Wall, ClayPlaster, EVillageTool::Hammer, 260 },
			{ TEXT("grey_plaster"), Kind::Wall, GreyPlaster, EVillageTool::Pickaxe, 230 }, { TEXT("rotten_wall"), Kind::Wall, RottenWood, EVillageTool::Axe, 240 },
			{ TEXT("painted_planks"), Kind::Wall, PaintedPlanks, EVillageTool::Axe, 240 }, { TEXT("clay_tiles"), Kind::Roof, ClayTile, EVillageTool::Hammer, 280 },
			{ TEXT("slate"), Kind::Roof, SlateTile, EVillageTool::Pickaxe, 280 }, { TEXT("floor"), Kind::Floor, FloorPlanks, EVillageTool::Axe, 170 },
			{ TEXT("door"), Kind::Door, -1, EVillageTool::Axe, 200 }, { TEXT("chimney"), Kind::Chimney, -1, EVillageTool::Hammer, 250 }, { TEXT("garden_wall"), Kind::Garden, -1, EVillageTool::Hammer, 260 },
			{ TEXT("field_wall"), Kind::Garden, FieldStone, EVillageTool::Hammer, 260 } };
		// Among offices: the frame, what fills it, what lies on the floors, what was left in the rooms and what stands out of doors.
		static const FPart OfOffices[] = {
			{ TEXT("concrete"), Kind::Wall, Concrete, EVillageTool::Pickaxe, 260 }, { TEXT("stained_concrete"), Kind::Wall, StainedConcrete, EVillageTool::Pickaxe, 260 },
			{ TEXT("painted_concrete"), Kind::Wall, PaintedConcrete, EVillageTool::Hammer, 260 }, { TEXT("red_brick"), Kind::Wall, RedBrick, EVillageTool::Hammer, 300 },
			{ TEXT("white_brick"), Kind::Wall, WhiteBrick, EVillageTool::Hammer, 300 }, { TEXT("grey_plaster"), Kind::Wall, GreyPlaster, EVillageTool::Hammer, 300 },
			{ TEXT("warm_plaster"), Kind::Wall, WarmPlaster, EVillageTool::Hammer, 240 }, { TEXT("glass"), Kind::Trim, Glass, EVillageTool::Hammer, 220 },
			{ TEXT("carpet"), Kind::Floor, Carpet, EVillageTool::Pickaxe, 170 }, { TEXT("linoleum"), Kind::Floor, Linoleum, EVillageTool::Pickaxe, 170 },
			{ TEXT("terrazzo"), Kind::Floor, Terrazzo, EVillageTool::Pickaxe, 170 }, { TEXT("floor_tile"), Kind::Floor, FloorTile, EVillageTool::Pickaxe, 170 },
			{ TEXT("roof"), Kind::Roof, -1, EVillageTool::Pickaxe, 170 }, { TEXT("door"), Kind::Door, -1, EVillageTool::Axe, 200 },
			{ TEXT("laminate"), Kind::Prop, Laminate, EVillageTool::Axe, 180 }, { TEXT("veneer"), Kind::Prop, Veneer, EVillageTool::Axe, 180 },
			{ TEXT("grey_veneer"), Kind::Prop, GreyVeneer, EVillageTool::Axe, 180 }, { TEXT("leather"), Kind::Prop, Leather, EVillageTool::Axe, 160 },
			{ TEXT("sheet_metal"), Kind::Prop, SheetMetal, EVillageTool::Hammer, 180 }, { TEXT("iron_roof"), Kind::Fence, CorrugatedIron, EVillageTool::Hammer, 260 },
			{ TEXT("rusty_metal"), Kind::Fence, RustyMetal, EVillageTool::Hammer, 220 }, { TEXT("yard_wall"), Kind::Garden, -1, EVillageTool::Hammer, 260 } };
		const bool bOffices = Village->PlaceKind == EVillagePlace::Offices;
		const TArrayView<const FPart> Parts = bOffices ? TArrayView<const FPart>(OfOffices) : TArrayView<const FPart>(OfVillage);
		constexpr int32 Blows = 7;
		if (Now < Tour.Next || (!FParse::Param(FCommandLine::Get(), TEXT("VillageShine")) && SwingAt >= 0.0 && Now < SwingAt + SwingTook)) return;
		if (Tour.House >= Parts.Num()) { Tour.Step = 4; Tour.Blow = 0; Tour.Next = Now + 1.0; return; }
		static const bool bShine = FParse::Param(FCommandLine::Get(), TEXT("VillageShine"));      // three swings in slow motion, picture by picture
		if (bShine)
		{
			static const float Times[] = { 0.08f, 0.12f, 0.15f, 0.17f, 0.19f, 0.21f, 0.23f, 0.25f, 0.59f, 0.61f, 0.66f, 0.70f };
			static const EVillageTool With[] = { EVillageTool::Hammer, EVillageTool::Pickaxe, EVillageTool::Axe };
			constexpr int32 Num = (int32)UE_ARRAY_COUNT(Times);
			if (Tour.House > 2) { UGameplayStatics::SetGlobalTimeDilation(this, 1.0f); Tour.Step = 5; Tour.Next = Now + 1.0; return; }
			if (Tour.Blow == 0)
			{
				FTransform At;
				if (!Village->FindPart((int32)Kind::Wall, Tour.House == 2 ? RottenWood : -1, 230.0, At)) { ++Tour.House; return; }
				SetTool(With[Tour.House]);
				Move->SetMovementMode(MOVE_Flying);
				At.AddToTranslation(FVector(0, 0, -Cast<AVillageWalker>(Me)->Eyes->GetRelativeLocation().Z));
				Stand(At);
				Move->StopMovementImmediately();
				Tour.Next = Now + 0.5;
				Tour.Blow = 1;
			}
			else if (Tour.Blow == 1)
			{
				UGameplayStatics::SetGlobalTimeDilation(this, 0.08f);
				Reach = 420.0;
				if (Swing(Tour.House == 1)) Tour.Blow = 2;
			}
			else if (Tour.Blow < 2 + Num)
			{
				if ((Now - SwingAt) / SwingTook >= Times[Tour.Blow - 2]) { Shot(FString::Printf(TEXT("shine_%d_%02d"), Tour.House, (int32)(100.0f * Times[Tour.Blow - 2] + 0.5f))); ++Tour.Blow; }
			}
			else { UGameplayStatics::SetGlobalTimeDilation(this, 1.0f); Tour.Blow = 0; ++Tour.House; Tour.Next = Now + 1.0; }
			return;
		}
		const FPart& Part = Parts[Tour.House];
		static const bool bFaces = FParse::Param(FCommandLine::Get(), TEXT("VillageFaces"));      // every surface close by, from the front and aslant
		if (bFaces)
		{
			static FTransform Face;
			if (Tour.Blow == 0 && !Village->FindPart((int32)Part.What, Part.Front, 210.0, Face)) { UE_LOG(LogVillage, Log, TEXT("[Tour] no %s in this place: left out."), Part.Name); ++Tour.House; return; }
			if (Tour.Blow % 2 == 1) Shot(FString(Part.Name) + (Tour.Blow == 1 ? TEXT("_front") : TEXT("_aslant")));
			else if (Tour.Blow < 4)
			{
				const FVector Spot = Face.GetLocation() + 210.0 * Face.GetRotation().GetForwardVector();
				const FRotator Look = (Face.GetRotation() * FRotator(0.0, Tour.Blow == 0 ? 0.0 : 58.0, 0.0).Quaternion()).Rotator();
				Move->SetMovementMode(MOVE_Flying);
				Stand(FTransform(Look, Spot - (Tour.Blow == 0 ? 210.0 : 170.0) * Look.Vector() - FVector(0, 0, Cast<AVillageWalker>(Me)->Eyes->GetRelativeLocation().Z)));
				Move->StopMovementImmediately();
			}
			Tour.Next = Now + (Tour.Blow % 2 ? 0.25 : 0.7);
			if (++Tour.Blow > 4) { Tour.Blow = 0; ++Tour.House; }
			return;
		}
		if (Tour.Blow == 0)
		{
			FTransform At;
			if (!Village->FindPart((int32)Part.What, Part.Front, Part.Far, At)) { UE_LOG(LogVillage, Log, TEXT("[Tour] no %s in this place: left out."), Part.Name); ++Tour.House; return; }
			SetTool(Part.With);
			Move->SetMovementMode(MOVE_Flying);
			// Which part it is: the log names it, so that a blow that leaves no mark can be looked up.
			FHitResult Seen;
			FCollisionQueryParams Q;
			Q.AddIgnoredActor(Me);
			const FVector Eyes = At.GetLocation();
			const bool bSeen = GetWorld()->LineTraceSingleByChannel(Seen, Eyes, Eyes + At.GetRotation().GetForwardVector() * (Part.Far + 60.0), ECC_Visibility, Q);
			UE_LOG(LogVillage, Log, TEXT("[Tour] %s: stands before %s."), Part.Name, bSeen ? *Village->Describe(Seen.GetComponent()) : TEXT("nothing"));
			At.AddToTranslation(FVector(0, 0, -Cast<AVillageWalker>(Me)->Eyes->GetRelativeLocation().Z));     // the eyes there, not the middle of the body
			Stand(At);
			Tour.Look = GetControlRotation();
			Move->StopMovementImmediately();
		}
		else if (Tour.Blow <= Blows)
		{
			// Among offices the blows lie closer together: a wall there is often a pier of 40 cm between a window and a door.
			const FRotator Look = Tour.Look + FRotator(4.0 * ((Tour.Blow % 3) - 1), (bOffices ? 2.0 : 5.0) * ((Tour.Blow % 2) * 2 - 1), 0.0);
			if (Tour.Blow == 3) Shot(FString(Part.Name) + TEXT("_two_blows"));
			SetControlRotation(Look);
			Reach = 420.0;
			Swing(Tour.Blow % 3 == 0);
		}
		else if (Tour.Blow == Blows + 1)
		{
			UE_LOG(LogVillage, Log, TEXT("[Tour] %s, %d pieces, %d moving, the last blow took %.1f ms in the background and %.2f ms to place."), Part.Name, Village->NumPieces(), Village->NumMoving(), Village->GetWorkMs(), Village->GetPlaceMs());
			SetControlRotation(Tour.Look);
			Shot(FString(Part.Name) + TEXT("_seven"));
		}
		else { Tour.Blow = 0; ++Tour.House; Tour.Next = Now + 0.3; return; }
		Tour.Next = Now + (Tour.Blow == 0 ? 0.8 : Tour.Blow == Blows ? 2.2 : 0.55);
		++Tour.Blow;
		return;
	}
	if (Tour.Step == 4 && Now > Tour.Next)
	{
		static const int32 Rooms[][2] = { { 0, 0 }, { 1, 0 }, { 3, 0 }, { 5, 0 }, { 6, 0 }, { 8, 0 }, { 6, 1 }, { 11, 0 } };
		if (Tour.Blow < 2 * (int32)UE_ARRAY_COUNT(Rooms))         // indoors
		{
			if (Tour.Blow % 2 == 0)
			{
				Move->SetMovementMode(MOVE_Flying);
				Stand(Village->GetInside(Rooms[Tour.Blow / 2][0] % FMath::Max(1, Village->NumBuildings()), Rooms[Tour.Blow / 2][1]));       // a place may have fewer buildings than the rooms name
			}
			else Shot(TEXT("inside"));
			++Tour.Blow;
			Tour.Next = Now + 0.8;
			return;
		}
		Move->SetMovementMode(MOVE_Flying);
		FTransform At = Village->GetStart();
		At.AddToTranslation(FVector(0, 0, 1500) - At.GetRotation().GetForwardVector() * 900.0);
		At.SetRotation(FRotator(-24.0, At.Rotator().Yaw, 0.0).Quaternion());
		Stand(At);
		Tour.Step = 5;
		Tour.Next = Now + 1.2;
		return;
	}
	if (Tour.Step == 5 && Now > Tour.Next)
	{
		Shot(TEXT("above"));
		Report(TEXT("calm"), Tour.Frames);
		Report(TEXT("while things break and fall"), Tour.Busy);
		const AVillageActor::FTally& Sum = Village->GetTally();
		UE_LOG(LogVillage, Log, TEXT("[Tour] of %d blows on walls %d broke them in the frame they landed, the others %.0f ms later on average, %.0f at most.  The tool waited in the air %d times, %.0f ms at most."),
			Sum.Blows, Sum.AtOnce, Sum.Sum / FMath::Max(1, Sum.Blows - Sum.AtOnce), Sum.Longest, HeldTimes, 1000.0 * HeldMost);
		UE_LOG(LogVillage, Log, TEXT("[Tour] of a frame the game takes %.1f ms, its drawing %.1f, the graphics card %.1f."), Tour.Parts.X / Tour.Parts.W, Tour.Parts.Y / Tour.Parts.W, Tour.Parts.Z / Tour.Parts.W);
		Tour.Step = 6;
		Tour.Next = Now + 1.5;
		return;
	}
	if (Tour.Step == 6 && Now > Tour.Next)
	{
		static int32 Rounds = [] { int32 R = 1; FParse::Value(FCommandLine::Get(), TEXT("VillageRounds="), R); return R; }();
		if (--Rounds > 0)                                 // one village after another, as somebody trying seeds would
		{
			UE_LOG(LogVillage, Log, TEXT("[Tour] %d more to go; the game holds %.0f MB, at most %.0f."), Rounds, FPlatformMemory::GetStats().UsedPhysical / 1048576.0, FPlatformMemory::GetStats().PeakUsedPhysical / 1048576.0);
			const int32 Shots = Tour.Shots;
			Tour = FTour();
			Tour.bOn = true;
			Tour.Shots = Shots;
			NewVillage(Village->Seed + 1);
			return;
		}
		UE_LOG(LogVillage, Log, TEXT("[Tour] finished."));
		Tour.Step = 7;
		UKismetSystemLibrary::QuitGame(this, this, EQuitPreference::Quit, false);
	}
}
