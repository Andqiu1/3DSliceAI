// The generator's input, built exactly as src/texsynth/noise.py and region.py build it.
//
// Every value is a pure function of absolute 64-bit lattice coordinates, the world seed and the channel, made from
// integer hashing (SplitMix64). Any window is therefore the crop of any larger window, which is what makes regions
// generated independently join without a seam. Change noise.py and this file together; the self-test
// (InfiniteTexture.SelfTest) compares the two on regions the export script stored.

#pragma once

#include "CoreMinimal.h"

namespace InfiniteTexture
{
	/** The parametric lattice of one texture, canonical form (noise.canon_params): pitches in 1/64 px. */
	struct FLattice
	{
		int64 Px = 0, Py = 0;      // spacing of the lines along x and along y, 1/64 px units; 0 = none
		int64 Num = 0, Den = 1;    // shift of each row against the previous one, as a fraction of the cell width
		int32 Vert = 0;            // 0: rows run along x; 1: rows run along y
		double Sx = 0.0, Sy = 0.0; // strength of the x and y structure

		bool IsOn() const { return Px != 0 || Py != 0; }
	};

	/** The inputs a model takes, from its model.json. */
	struct FNoiseConfig
	{
		uint64 Seed = 1234;
		int32 NoiseCh = 16;
		TArray<FIntPoint> Coarse;      // (cell width in stage-0 cells, channels) per coarse level
		bool bPLattice = false;        // the N_PL parametric-lattice channels at stage 0
		bool bPLatticeStages = false;  // ... and at every later stage
		int32 NoiseStages = 0;         // channels of white noise at every later stage
		int32 Stride = 4;              // output pixels per stage-0 cell

		int32 InChannels() const;
		int32 StageChannels() const;
	};

	namespace Noise
	{
		constexpr int32 NumPLattice = 10;       // noise.N_PL
		constexpr int64 StageNoiseLevel = 600;  // region.STAGE_NOISE_LEVEL

		/** SplitMix64 finalizer (noise._mix). */
		INFINITETEXTURE_API uint64 Mix(uint64 Z);

		/** noise.noise_field: Channels x H x W floats, uniform on [-sqrt 3, sqrt 3), written to Out. */
		INFINITETEXTURE_API void NoiseField(uint64 Seed, int64 X0, int64 Y0, int32 W, int32 H, int32 Channels, int64 Level, float* Out);

		/** noise.param_lattice_field: NumPLattice x H x W floats for cells Stride px wide, written to Out. */
		INFINITETEXTURE_API void ParamLatticeField(uint64 Seed, int64 X0, int64 Y0, int32 W, int32 H, const FLattice& Lattice, int32 Stride, float* Out);

		/** noise.build_input for the stage-0 window [X0, X0+W) x [Y0, Y0+H): InChannels() x H x W. */
		INFINITETEXTURE_API void BuildInput(const FNoiseConfig& Config, int64 X0, int64 Y0, int32 W, int32 H, const FLattice& Lattice, TArray<float>& Out);

		/** region.stage_inputs for one later stage (1, 2, ...) over its window: StageChannels() x H x W. */
		INFINITETEXTURE_API void StageInput(const FNoiseConfig& Config, int32 Stage, int64 X0, int64 Y0, int32 W, int32 H, const FLattice& Lattice, TArray<float>& Out);

		/** Floor division and the matching remainder (always in [0, B) for B > 0), as numpy's // and %. */
		inline int64 FloorDiv(int64 A, int64 B)
		{
			const int64 Q = A / B;
			return (A % B != 0 && ((A < 0) != (B < 0))) ? Q - 1 : Q;
		}
		inline int64 FloorMod(int64 A, int64 B) { return A - FloorDiv(A, B) * B; }
	}
}
