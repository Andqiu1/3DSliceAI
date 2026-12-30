#pragma once

#include "CoreMinimal.h"

namespace InfiniteTexture
{
	/** Checks the C++ port against the regions scripts/unreal/export_unreal_texture.py stored with a model (selftest.json):
	 *  the hashed inputs, the network's output and the final maps, then that overlapping regions agree exactly and
	 *  that a far region comes out the same twice. Logs each line of the report. Game thread. */
	INFINITETEXTURE_API bool RunSelfTest(const FString& Model, TArray<FString>& OutReport);
}
