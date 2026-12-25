// The plugin tests itself: start a level with -SliceKitCheck, and everything in it is struck and looked at.
#pragma once

#include "Async/Future.h"
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "SliceKitCheck.generated.h"

class UTexture2D;

/** Strikes everything that can be broken in the level, one after the other, looks over the textures of every material, writes what it
 *  found into the log ("Check: good" or "Check: BAD") and quits.  The example's game mode makes one when the game was started with
 *  -SliceKitCheck; with -SliceKitPictures it also takes a picture of everything it struck.  It quits in the midst of making textures, to see that the game
 *  ends well then too; with -SliceKitOnlyClose it does nothing else. */
UCLASS(NotPlaceable)
class SLICEKIT_API ASliceKitCheck : public AActor
{
	GENERATED_BODY()
public:
	ASliceKitCheck();
	virtual void BeginPlay() override;
	virtual void Tick(float DeltaTime) override;

private:
	struct FThing { FString Name; FVector Eyes, At; TWeakObjectPtr<AActor> What; int32 Pieces = 0; double Longest = 0.0, Aside = 12.0; int32 Met = 0; };
	TArray<FThing> Things;
	int32 Turn = -1, Blows = 0, Failures = 0;
	double Began = 0.0, Next = 0.0;
	int32 TexturesIn = 0;
	/** What the textures of every material are like: worked out on another thread, a line for each. */
	TFuture<TArray<TPair<bool, FString>>> Looks;
	bool bLooked = false;

	void Say(bool bGood, const FString& What);
	void Picture(const FString& Name) const;
	void LookFrom(const FVector& Eyes, const FVector& At) const;
	bool FindThings();
	void CloseBusy(double Now);
	UFUNCTION() void Landed(bool bMet, AActor* What);
	UFUNCTION() void TexturesMade(UTexture2D* BaseColor, UTexture2D* Normal);
	UFUNCTION() void TexturesFailed(UTexture2D* BaseColor, UTexture2D* Normal);
};
