// The game plays itself, to be tested and measured: -VillageTour, -VillageDeeds, -VillageFeet (see the README).
// Nothing here is needed to play.  What -VillageDeeds does is in VillageDeeds.cpp (DeedsTick).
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
