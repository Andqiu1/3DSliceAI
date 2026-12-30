#pragma once

#include "CoreMinimal.h"
#include "Templates/Atomic.h"

namespace InfiniteTexture
{
	/** How many other threads hold a network, and whether the game is closing.  Unreal takes the networks away when it closes, so the module
	 *  waits until nobody holds one (InfiniteTextureModule.cpp). */
	extern TAtomic<int32> NumJobs;
	extern TAtomic<bool> bClosing;
}
