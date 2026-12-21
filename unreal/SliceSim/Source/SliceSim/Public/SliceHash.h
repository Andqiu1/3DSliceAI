// The hashes the browser demo uses, so a blow at the same point breaks the same way here.
#pragma once

#include "CoreMinimal.h"

DECLARE_LOG_CATEGORY_EXTERN(LogSliceSim, Log, All);

namespace SliceHash
{
	/** cut.js hash(a, b, c): a number from 0 to 1 fixed by three integers. */
	SLICESIM_API double Hash3(int32 A, int32 B, int32 C);

	/** Math.round as JavaScript does it: halves go up. */
	inline int32 JsRound(double X) { return (int32)FMath::FloorToDouble(X + 0.5); }

	/**
	 * texsynth.solid.noise_volume (and FractureModel.noiseVolume in fracture.js): a box of D x H x W lattice cells
	 * from (X0, Y0, Z0), 4 floats per cell of which the first `Channels` are set, uniform on [-sqrt3, sqrt3).
	 * HashZ is the z constant that comes with the network weights (model.json "hashZ").
	 */
	SLICESIM_API void NoiseVolume(int64 Seed, int64 X0, int64 Y0, int64 Z0, int32 W, int32 H, int32 D,
		int32 Channels, int32 Level, uint64 HashZ, TArray<float>& Out);

	/** Half floats, as fracture.js floats16 reads them. */
	SLICESIM_API void Floats16(const TArray<uint8>& Bytes, TArray<float>& Out);
}
