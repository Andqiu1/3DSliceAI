#include "SliceHash.h"
#include "Modules/ModuleManager.h"

DEFINE_LOG_CATEGORY(LogSliceSim);
IMPLEMENT_MODULE(FDefaultModuleImpl, SliceSim)

namespace
{
	constexpr uint64 G = 0x9E3779B97F4A7C15ull;
	constexpr uint64 CX = 0xD6E8FEB86659FD93ull;
	constexpr uint64 CY = 0xA0761D6478BD642Full;

	// The splitmix64 finalizer.
	inline uint64 Mix(uint64 X)
	{
		X ^= X >> 30; X *= 0xBF58476D1CE4E5B9ull;
		X ^= X >> 27; X *= 0x94D049BB133111EBull;
		X ^= X >> 31;
		return X;
	}
}

double SliceHash::Hash3(int32 A, int32 B, int32 C)
{
	uint32 H = ((uint32)A * 0x9E3779B1u) ^ ((uint32)B * 0x85EBCA77u) ^ ((uint32)C * 0xC2B2AE3Du);
	H = (H ^ (H >> 15)) * 0x2C1B3C6Du;
	H = (H ^ (H >> 12)) * 0x297A2D39u;
	return (double)(H ^ (H >> 15)) / 4294967296.0;
}

void SliceHash::NoiseVolume(int64 Seed, int64 X0, int64 Y0, int64 Z0, int32 W, int32 H, int32 D,
	int32 Channels, int32 Level, uint64 HashZ, TArray<float>& Out)
{
	const uint64 Base = Mix((uint64)Seed + G * (uint64)(Level + 1));
	auto Axis = [Base](int64 Start, int32 N, uint64 C, bool bXor, TArray<uint64>& Values)
	{
		Values.SetNumUninitialized(N);
		for (int32 I = 0; I < N; ++I)
		{
			const uint64 V = Mix((uint64)(Start + I) * G + C);
			Values[I] = bXor ? Mix(Base ^ V) : Mix(Base + V);
		}
	};
	TArray<uint64> Xs, Ys, Zs;
	Axis(X0, W, CX, true, Xs);
	Axis(Y0, H, CY, false, Ys);
	Axis(Z0, D, HashZ, true, Zs);

	Out.SetNumZeroed((int64)D * H * W * 4);
	const double Sqrt3 = (double)(float)FMath::Sqrt(3.0);          // float32, as noise.py's
	for (int32 J = 0; J < H; ++J)
	{
		for (int32 I = 0; I < W; ++I)
		{
			const uint64 P = Mix(Ys[J] ^ (Xs[I] * CX));
			for (int32 K = 0; K < D; ++K)
			{
				const uint64 Cell = Mix(P + Zs[K] * CY);
				for (int32 C = 0; C < Channels; ++C)
				{
					const uint64 V = Mix(Cell + (uint64)(C + 1) * G);
					Out[(((int64)K * H + J) * W + I) * 4 + C] = (float)(((double)(V >> 40) / 16777216.0 * 2.0 - 1.0) * Sqrt3);
				}
			}
		}
	}
}

void SliceHash::Floats16(const TArray<uint8>& Bytes, TArray<float>& Out)
{
	const int32 N = Bytes.Num() / 2;
	Out.SetNumUninitialized(N);
	for (int32 I = 0; I < N; ++I)
	{
		const uint16 Half = (uint16)Bytes[2 * I] | ((uint16)Bytes[2 * I + 1] << 8);
		const double S = (Half & 0x8000) ? -1.0 : 1.0;
		const int32 E = (Half >> 10) & 31, F = Half & 1023;
		Out[I] = (float)(E == 0 ? S * F * 5.960464477539063e-8 : S * (1.0 + F / 1024.0) * FMath::Pow(2.0, (double)(E - 15)));
	}
}
