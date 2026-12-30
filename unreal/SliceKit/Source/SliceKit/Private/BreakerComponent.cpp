#include "BreakerComponent.h"

#include "Engine/World.h"
#include "GameFramework/Controller.h"
#include "GameFramework/Pawn.h"
#include "SliceKitLibrary.h"

UBreakerComponent::UBreakerComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
}

bool UBreakerComponent::Look(FVector& Eyes, FVector& Way, FVector& Up) const
{
	if (!GetOwner()) return false;
	FRotator Turn;
	const APawn* Me = Cast<APawn>(GetOwner());
	if (Me && Me->GetController()) Me->GetController()->GetPlayerViewPoint(Eyes, Turn);
	else GetOwner()->GetActorEyesViewPoint(Eyes, Turn);
	Way = Turn.Vector();
	Up = FRotationMatrix(Turn).GetUnitAxis(EAxis::Z);
	return true;
}

AVillageActor* UBreakerComponent::Facing(const FVector& Eyes, const FVector& Way) const
{
	FHitResult Hit;
	FCollisionQueryParams Q(SCENE_QUERY_STAT(Breaker), false, GetOwner());
	return GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + Way * Reach, ECC_Visibility, Q) ? Cast<AVillageActor>(Hit.GetActor()) : nullptr;
}

bool UBreakerComponent::Swing(float Power)
{
	if (Left >= 0.0 || Tool == EVillageTool::Hands || IsCarrying()) return false;
	Left = SwingSeconds;
	Strength = Power;
	return true;
}

bool UBreakerComponent::IsCarrying() const { return Carried.IsValid() && Carried->IsCarrying(); }

EBreakerGrip UBreakerComponent::LookAt() const
{
	FVector Eyes, Way, Up;
	if (IsCarrying() || !Look(Eyes, Way, Up)) return EBreakerGrip::Nothing;
	const AVillageActor* At = Facing(Eyes, Way);
	static_assert((int32)EBreakerGrip::TakeOff == (int32)EVillageGrip::Take);
	return At ? (EBreakerGrip)At->Feel(Eyes, Way, Reach).What : EBreakerGrip::Nothing;
}

bool UBreakerComponent::UseHands()
{
	FVector Eyes, Way, Up;
	if (!Look(Eyes, Way, Up)) return false;
	if (IsCarrying())
	{
		Carried->LetGo(FVector::ZeroVector);
		Carried.Reset();
		return true;
	}
	AVillageActor* At = Facing(Eyes, Way);
	if (!At || !At->Use(At->Feel(Eyes, Way, Reach), Way)) return false;
	Carried = At;                              // a brick that is pulled out comes to the hands a moment later
	return true;
}

bool UBreakerComponent::ThrowOrPush(float Speed)
{
	FVector Eyes, Way, Up;
	if (!Look(Eyes, Way, Up)) return false;
	if (IsCarrying())
	{
		// Heavy things do not fly as far.
		Carried->LetGo((Way + FVector(0.0, 0.0, 0.12)) * (Speed * FMath::Clamp(FMath::Sqrt(12.0 / FMath::Max(1.0, Carried->CarriedKg())), 0.25, 1.0)));
		Carried.Reset();
		return true;
	}
	AVillageActor* At = Facing(Eyes, Way);
	return At && At->Shove(Eyes, Way, Reach);
}

void UBreakerComponent::EndPlay(const EEndPlayReason::Type Reason)
{
	// Whoever goes puts down what they carry, or nobody else could take anything of this structure.
	if (IsCarrying()) Carried->LetGo(FVector::ZeroVector);
	Carried.Reset();
	if (Aimed.IsValid()) Aimed->DropAim();
	Aimed.Reset();
	Super::EndPlay(Reason);
}

void UBreakerComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	FVector Eyes, Way, Up;
	if (!Look(Eyes, Way, Up)) return;
	if (IsCarrying())
	{
		// Small things close by, large ones at arm's length, low enough to look over.
		const double Far = FMath::Clamp(52.0 + 1.1 * FMath::Max(Carried->CarriedReach(Way), 0.6 * Carried->CarriedReach(Way ^ Up)), 62.0, 130.0);
		Carried->Carry(Eyes + Way * Far - Up * (0.27 * Far), Way.Rotation(), DeltaTime);
	}
	if (Left < 0.0) return;
	AVillageActor* At = Facing(Eyes, Way);
	if (Aimed.IsValid() && Aimed != At) Aimed->DropAim();
	Aimed = At;
	if (At) At->Aim(Eyes, Way, Up, Tool, Strength, Reach);
	if ((Left -= DeltaTime) > 0.0) return;
	Left = -1.0;
	Aimed.Reset();
	AActor* What = nullptr;
	const bool bMet = USliceKitLibrary::StrikeAlong(GetOwner(), Eyes, Way, What, Tool, (float)Strength, Reach);
	OnLanded.Broadcast(bMet, What);
}
