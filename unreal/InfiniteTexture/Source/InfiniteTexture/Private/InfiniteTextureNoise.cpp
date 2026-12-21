#include "InfiniteTextureNoise.h"

#include <cmath>

// Each float operation rounds on its own, as in numpy and PyTorch, so the inputs match the Python ones bit for bit
// where the compiler allows it. Seams do not depend on this (every value is a function of its coordinates alone,
// whatever the rounding); only the self-test's comparison with Python does.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace InfiniteTexture
{
	int32 FNoiseConfig::InChannels() const
	{
		int32 N = NoiseCh + (bPLattice ? Noise::NumPLattice : 0);
		for (const FIntPoint& C : Coarse) N += C.Y;
		return N;
	}

	int32 FNoiseConfig::StageChannels() const
	{
		return (bPLatticeStages ? Noise::NumPLattice : 0) + NoiseStages;
	}

	namespace Noise
	{
		static constexpr uint64 Golden = 0x9E3779B97F4A7C15ull;
		static constexpr uint64 HashCX = 0xD6E8FEB86659FD93ull;
		static constexpr uint64 HashCY = 0xA0761D6478BD642Full;
		static constexpr int64 PLUnit = 64;                // noise.PL_UNIT
		static constexpr int64 PLatticeLevel = 900;        // param_lattice_field's _base(seed, 900)
		static constexpr double TwoPi = 6.283185307179586; // 2 * np.pi

		uint64 Mix(uint64 Z)
		{
			Z = (Z ^ (Z >> 30)) * 0xBF58476D1CE4E5B9ull;
			Z = (Z ^ (Z >> 27)) * 0x94D049BB133111EBull;
			return Z ^ (Z >> 31);
		}

		static uint64 Base(uint64 Seed, int64 Level)
		{
			return Mix(Seed + Golden * (uint64)(Level + 1));
		}

		/** One key of noise._hash_vals. */
		static uint64 HashKey(uint64 H, int64 Key)
		{
			return Mix(H ^ Mix((uint64)Key * Golden + HashCX));
		}

		/** noise._to_unit: the top 24 bits, which a float holds exactly, to [-sqrt 3, sqrt 3). */
		static float ToUnit(uint64 H)
		{
			static const float Sqrt3 = (float)1.7320508075688772; // np.float32(np.sqrt(3.0))
			const float U = (float)(int64)(H >> 40) / 16777216.0f;
			return (U * 2.0f - 1.0f) * Sqrt3;
		}

		void NoiseField(uint64 Seed, int64 X0, int64 Y0, int32 W, int32 H, int32 Channels, int64 Level, float* Out)
		{
			const uint64 B = Base(Seed, Level);
			TArray<uint64> HX, HY;
			HX.SetNumUninitialized(W);
			HY.SetNumUninitialized(H);
			for (int32 X = 0; X < W; ++X) HX[X] = Mix(B ^ Mix((uint64)(X0 + X) * Golden + HashCX));
			for (int32 Y = 0; Y < H; ++Y) HY[Y] = Mix(B + Mix((uint64)(Y0 + Y) * Golden + HashCY));
			const int64 Plane = (int64)W * H;
			for (int32 Y = 0; Y < H; ++Y)
			{
				for (int32 X = 0; X < W; ++X)
				{
					const uint64 Cell = Mix(HY[Y] ^ (HX[X] * HashCX));
					float* P = Out + (int64)Y * W + X;
					for (int32 C = 0; C < Channels; ++C)
					{
						P[C * Plane] = ToUnit(Mix(Cell + (uint64)(C + 1) * Golden));
					}
				}
			}
		}

		namespace
		{
			/** The four features of one axis of a cell (param_lattice_field's axis_feats). */
			struct FAxisFeats
			{
				float Tri, Border, Sin, Cos;
			};

			FAxisFeats AxisFeats(int64 Rem, int64 P)
			{
				const double Frac = (double)Rem / (double)P;
				const double Ang = Frac * TwoPi;
				const double Dpx = (double)FMath::Min(Rem, P - Rem) / (double)PLUnit;
				return { (float)(2.0 * FMath::Min(Frac, 1.0 - Frac)), (float)(FMath::Min(Dpx, 12.0) / 12.0),
				         (float)std::sin(Ang), (float)std::cos(Ang) };
			}
		}

		void ParamLatticeField(uint64 Seed, int64 X0, int64 Y0, int32 W, int32 H, const FLattice& L, int32 Stride, float* Out)
		{
			const int64 Plane = (int64)W * H;
			FMemory::Memzero(Out, sizeof(float) * NumPLattice * Plane);
			if (!L.IsOn()) return;

			// u runs along the rows, v across them.
			const int64 Pu = L.Vert == 0 ? L.Px : L.Py;
			const int64 Pv = L.Vert == 0 ? L.Py : L.Px;
			const uint64 B = Base(Seed, PLatticeLevel);
			const int64 OffU = Pu ? (int64)(HashKey(B, 1) % (uint64)Pu) : 0;
			const int64 OffV = Pv ? (int64)(HashKey(B, 2) % (uint64)Pv) : 0;
			const int64 BondShift = (Pu && Pv && L.Num) ? (Pu * L.Num) / L.Den : 0;
			const uint64 HCell = HashKey(B, 3), HRow = HashKey(B, 4);
			const float Sa = (float)FMath::Max(L.Sx, L.Sy), Sx = (float)L.Sx, Sy = (float)L.Sy;
			const float Inv = (float)(Stride * Stride);

			float Acc[NumPLattice];
			for (int32 Y = 0; Y < H; ++Y)
			{
				for (int32 X = 0; X < W; ++X)
				{
					for (float& A : Acc) A = 0.0f;
					// The mean over the cell's Stride x Stride pixels, rows outer, in noise.py's order.
					for (int32 I = 0; I < Stride; ++I)
					{
						for (int32 J = 0; J < Stride; ++J)
						{
							const int64 PX = (X0 + X) * Stride + J;
							const int64 PY = (Y0 + Y) * Stride + I;
							const int64 U = L.Vert == 0 ? PX : PY;
							const int64 V = L.Vert == 0 ? PY : PX;
							int64 R = 0, RemV = 0, C = 0, RemU = 0;
							if (Pv)
							{
								const int64 Vq = PLUnit * V + OffV;
								R = FloorDiv(Vq, Pv);
								RemV = Vq - R * Pv;
							}
							const int64 Shift = BondShift ? (FloorMod(R, Pu) * BondShift) % Pu : 0;
							if (Pu)
							{
								const int64 Uq = PLUnit * U + OffU + Shift;
								C = FloorDiv(Uq, Pu);
								RemU = Uq - C * Pu;
							}
							float F[NumPLattice] = {};
							F[0] = ToUnit(HashKey(HashKey(HCell, R), C)) * Sa;
							if (Pv) F[1] = ToUnit(HashKey(HRow, R)) * Sa;
							const bool bHasX = L.Vert == 0 ? Pu != 0 : Pv != 0;
							const bool bHasY = L.Vert == 0 ? Pv != 0 : Pu != 0;
							if (bHasX)
							{
								const FAxisFeats A = L.Vert == 0 ? AxisFeats(RemU, Pu) : AxisFeats(RemV, Pv);
								F[2] = A.Tri * Sx; F[4] = A.Border * Sx; F[6] = A.Sin * Sx; F[7] = A.Cos * Sx;
							}
							if (bHasY)
							{
								const FAxisFeats A = L.Vert == 0 ? AxisFeats(RemV, Pv) : AxisFeats(RemU, Pu);
								F[3] = A.Tri * Sy; F[5] = A.Border * Sy; F[8] = A.Sin * Sy; F[9] = A.Cos * Sy;
							}
							for (int32 K = 0; K < NumPLattice; ++K) Acc[K] = Acc[K] + F[K];
						}
					}
					for (int32 K = 0; K < NumPLattice; ++K) Out[K * Plane + (int64)Y * W + X] = Acc[K] / Inv;
				}
			}
		}

		void BuildInput(const FNoiseConfig& Config, int64 X0, int64 Y0, int32 W, int32 H, const FLattice& Lattice, TArray<float>& Out)
		{
			const int64 Plane = (int64)W * H;
			Out.SetNumUninitialized(Config.InChannels() * Plane);
			float* P = Out.GetData();
			NoiseField(Config.Seed, X0, Y0, W, H, Config.NoiseCh, 0, P);
			P += Config.NoiseCh * Plane;

			// Coarse levels: smoothstep-weighted bilinear value noise, rescaled to unit variance.
			TArray<float> Grid;
			for (int32 Lv = 1; Lv <= Config.Coarse.Num(); ++Lv)
			{
				const int64 F = Config.Coarse[Lv - 1].X;
				const int32 Ch = Config.Coarse[Lv - 1].Y;
				auto Axis = [F](int64 A0, int32 N, TArray<int64>& Cell, TArray<float>& S)
				{
					Cell.SetNumUninitialized(N);
					S.SetNumUninitialized(N);
					for (int32 I = 0; I < N; ++I)
					{
						const int64 A = A0 + I;
						Cell[I] = FloorDiv(A, F);
						const double T = (double)(A - Cell[I] * F) / (double)F;
						S[I] = (float)(T * T * (3.0 - 2.0 * T));
					}
				};
				TArray<int64> CX, CY;
				TArray<float> SX, SY;
				Axis(X0, W, CX, SX);
				Axis(Y0, H, CY, SY);
				const int64 CX0 = CX[0], CY0 = CY[0];
				const int32 GW = (int32)(CX.Last() - CX0 + 2), GH = (int32)(CY.Last() - CY0 + 2);
				Grid.SetNumUninitialized((int64)Ch * GW * GH);
				NoiseField(Config.Seed, CX0, CY0, GW, GH, Ch, Lv, Grid.GetData());
				for (int32 C = 0; C < Ch; ++C)
				{
					const float* G = Grid.GetData() + (int64)C * GW * GH;
					for (int32 Y = 0; Y < H; ++Y)
					{
						const int64 IY = CY[Y] - CY0;
						const float Sy = SY[Y], Ty = 1.0f - Sy;
						for (int32 X = 0; X < W; ++X)
						{
							const int64 IX = CX[X] - CX0;
							const float Sx = SX[X], Tx = 1.0f - Sx;
							const float C00 = G[IY * GW + IX], C01 = G[IY * GW + IX + 1];
							const float C10 = G[(IY + 1) * GW + IX], C11 = G[(IY + 1) * GW + IX + 1];
							const float Top = Tx * C00 + Sx * C01;
							const float Bot = Tx * C10 + Sx * C11;
							const float V = Ty * Top + Sy * Bot;
							const float Norm = std::sqrt((Tx * Tx + Sx * Sx) * (Ty * Ty + Sy * Sy));
							P[(int64)C * Plane + (int64)Y * W + X] = V / Norm;
						}
					}
				}
				P += Ch * Plane;
			}
			if (Config.bPLattice)
			{
				// build_input calls param_lattice_field with its default stride of 4 px, whatever the model's stride.
				ParamLatticeField(Config.Seed, X0, Y0, W, H, Lattice, 4, P);
			}
		}

		void StageInput(const FNoiseConfig& Config, int32 Stage, int64 X0, int64 Y0, int32 W, int32 H, const FLattice& Lattice, TArray<float>& Out)
		{
			const int64 Plane = (int64)W * H;
			Out.SetNumUninitialized(Config.StageChannels() * Plane);
			float* P = Out.GetData();
			if (Config.bPLatticeStages)
			{
				ParamLatticeField(Config.Seed, X0, Y0, W, H, Lattice, Config.Stride >> Stage, P);
				P += NumPLattice * Plane;
			}
			if (Config.NoiseStages)
			{
				NoiseField(Config.Seed, X0, Y0, W, H, Config.NoiseStages, StageNoiseLevel + Stage, P);
			}
		}
	}
}
