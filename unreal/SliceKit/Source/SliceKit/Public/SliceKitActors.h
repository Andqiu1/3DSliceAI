// The other things to put in a level, each with its material already set: a block of stone or wood that is solid all the way
// through, a ground without end, and the whole village of the village game.
#pragma once

#include "CoreMinimal.h"
#include "InfiniteTextureGround.h"
#include "SliceBlockActor.h"
#include "VillageActor.h"
#include "SliceKitActors.generated.h"

namespace SliceKit
{
	/** The materials and shapes that the village's code draws with, from the plugin's Content.  For constructors. */
	SLICEKIT_API void GiveMaterials(AVillageActor* To);
}

/** A block of marble, dark rock or pine (Block Name), or a statue of it (Start As Statue).  It can be broken, chiselled and sawn again
 *  and again, and shows the inside of the stone wherever it is opened.  Use Tool acts on it, and so does the Breaker component. */
UCLASS(meta = (DisplayName = "Breakable Block"))
class SLICEKIT_API ABreakableBlock : public ASliceBlockActor
{
	GENERATED_BODY()
public:
	ABreakableBlock();
};

/** A flat ground that goes on without end and never repeats, made around the camera as it moves. */
UCLASS(meta = (DisplayName = "Endless Ground"))
class SLICEKIT_API AEndlessGround : public AInfiniteTextureGround
{
	GENERATED_BODY()
public:
	AEndlessGround();
};

/** A whole abandoned village from one number (Seed), with its land.  It wants a level of its own: see the map SliceKit/Village/VillageMap. */
UCLASS(meta = (DisplayName = "Breakable Village"))
class SLICEKIT_API ABreakableVillage : public AVillageActor
{
	GENERATED_BODY()
public:
	ABreakableVillage();
};
