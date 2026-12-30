// Functions to call from Blueprints or C++: blows without a character, and textures for things of your own.
#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintAsyncActionBase.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "BreakableStructure.h"
#include "SliceKitLibrary.generated.h"

class UTexture2D;

UCLASS()
class SLICEKIT_API USliceKitLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()
public:
	/** A blow from a place along a direction, on whatever breakable thing it meets first within Reach.  False if it meets nothing.
	 *  What: the actor that was struck. */
	UFUNCTION(BlueprintCallable, Category = "SliceKit", meta = (WorldContext = "Context"))
	static bool StrikeAlong(const UObject* Context, FVector Origin, FVector Direction, AActor*& What, EVillageTool Tool = EVillageTool::Hammer, float Power = 1.0f, float Reach = 230.0f);

	/** An explosion: blows in all directions on everything breakable that is seen from Center, weaker further away.  Blows: how many at
	 *  most; each takes some hundredths of a second to work out, one after the other.  A block takes one blow of a burst.  Returns how many landed. */
	UFUNCTION(BlueprintCallable, Category = "SliceKit", meta = (WorldContext = "Context"))
	static int32 BreakAround(const UObject* Context, FVector Center, float Radius = 250.0f, float Power = 2.0f, int32 Blows = 10);

	/** A wall for Parts from one point to another; its front is on the left as one goes from From to To. */
	UFUNCTION(BlueprintPure, Category = "SliceKit")
	static FBreakablePart MakeWallPart(FVector From, FVector To, float Height = 280.0f, float Thickness = 36.0f, EBreakMaterial Material = EBreakMaterial::OldBrick);

	/** A flat slab for Parts, a floor or a flat roof, with its lowest X and Y at Corner and its top at Corner's height. */
	UFUNCTION(BlueprintPure, Category = "SliceKit")
	static FBreakablePart MakeFloorPart(FVector Corner, FVector2D Size, float Thickness = 12.0f, EBreakMaterial Material = EBreakMaterial::FloorPlanks, bool bOnGround = false);
};

namespace SliceKit
{
	/** The game closes: waits until no thread makes textures any more.  The module calls it. */
	SLICEKIT_API void FinishTextures();
}

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FMaterialTexturesMade, UTexture2D*, BaseColor, UTexture2D*, Normal);

/** The textures of one building material as ordinary textures that repeat without a seam, for your own meshes. */
UCLASS()
class SLICEKIT_API UMakeMaterialTextures : public UBlueprintAsyncActionBase
{
	GENERATED_BODY()
public:
	/** BaseColor (1024 x 1024, its height in the alpha) and Normal.  The same Seed gives the same textures; a new one takes the network some
	 *  seconds.  The game goes on meanwhile. */
	UFUNCTION(BlueprintCallable, Category = "SliceKit", meta = (BlueprintInternalUseOnly = "true", WorldContext = "Context", DisplayName = "Make Material Textures"))
	static UMakeMaterialTextures* MakeMaterialTextures(UObject* Context, EBreakMaterial Material, int64 Seed = 1);

	UPROPERTY(BlueprintAssignable) FMaterialTexturesMade OnMade;
	UPROPERTY(BlueprintAssignable) FMaterialTexturesMade OnFailed;
	virtual void Activate() override;

private:
	EBreakMaterial Of = EBreakMaterial::OldBrick;
	int64 From = 1;
};
