// Gives a character something to break things with.  Add it to the pawn that the player controls and call Swing and Use Hands
// from your input; it aims where the player looks.
#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "VillageActor.h"
#include "BreakerComponent.generated.h"

UENUM(BlueprintType)
enum class EBreakerGrip : uint8 { Nothing, PickUp, TooHeavy, Open, Shut, PullOut, TakeOff };

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FBreakerLanded, bool, bMet, AActor*, What);

UCLASS(ClassGroup = (SliceKit), meta = (BlueprintSpawnableComponent, DisplayName = "Breaker"))
class SLICEKIT_API UBreakerComponent : public UActorComponent
{
	GENERATED_BODY()
public:
	UBreakerComponent();

	/** Hammer: breaks out pieces.  Pickaxe: goes deep in one spot; chisels a block.  Axe: splits wood along its grain; saws a block. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breaker") EVillageTool Tool = EVillageTool::Hammer;
	/** How far it reaches from the eyes, in cm. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breaker", meta = (ClampMin = "10")) float Reach = 230.0f;
	/** From the start of a swing until the blow lands: time for your animation.  Meanwhile the break is worked out, so that it shows
	 *  in the frame of the blow; that takes some hundredths of a second. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breaker", meta = (ClampMin = "0")) float SwingSeconds = 0.25f;

	/** Starts a blow; it lands after Swing Seconds.  Power 1 is a firm blow, 2 a heavy one.  False while the last one is still on its way. */
	UFUNCTION(BlueprintCallable, Category = "Breaker") bool Swing(float Power = 1.0f);
	UFUNCTION(BlueprintPure, Category = "Breaker") bool IsSwinging() const { return Left >= 0.0; }

	/** What bare hands could do with what the player looks at: for a hint on the screen. */
	UFUNCTION(BlueprintCallable, Category = "Breaker") EBreakerGrip LookAt() const;
	/** Does it: picks up a loose piece, opens or shuts a door, pulls a loose brick out.  Carrying something: puts it down. */
	UFUNCTION(BlueprintCallable, Category = "Breaker") bool UseHands();
	/** Throws what is carried, or pushes what is looked at. */
	UFUNCTION(BlueprintCallable, Category = "Breaker") bool ThrowOrPush(float Speed = 520.0f);
	UFUNCTION(BlueprintPure, Category = "Breaker") bool IsCarrying() const;

	/** A swing has ended: whether it met something, and what (empty for things that are not from this plugin). */
	UPROPERTY(BlueprintAssignable, Category = "Breaker") FBreakerLanded OnLanded;

	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	bool Look(FVector& Eyes, FVector& Way, FVector& Up) const;
	AVillageActor* Facing(const FVector& Eyes, const FVector& Way) const;
	double Left = -1.0, Strength = 1.0;
	TWeakObjectPtr<AVillageActor> Aimed, Carried;
};
