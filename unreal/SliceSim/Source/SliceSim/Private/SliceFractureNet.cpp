#include "SliceFractureNet.h"
#include "SliceHash.h"
#include "Async/ParallelFor.h"
#include "Dom/JsonObject.h"
#include "HAL/PlatformTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/ScopeLock.h"
#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNEStatus.h"
#include "NNETypes.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

namespace
{
	constexpr int32 LevelBase = 3000;
	constexpr float StrikeRadius = 28.0f, NotchRadius = 5.0f;
	const int32 GrainLevels[4][2] = { { 1, 64 }, { 2, 32 }, { 3, 8 }, { 8, 5 } };   // hash level, cell size
	const int32 FlawLevels[3][2] = { { 4, 4 }, { 5, 16 }, { 6, 64 } };

	int32 FloorDiv(int32 N, int32 S) { return (int32)FMath::FloorToDouble((double)N / S); }

	struct FLattice
	{
		TArray<float> Data;
		TArray<float> Points;   // grains: the point of each cell in cell units, 3 floats a cell
		int32 Nx = 0, Ny = 0, Nz = 0, OffX = 0, OffY = 0, S = 1;
	};

	// The 27 points around the last cell a voxel fell in, so a run of voxels in one cell reads them once.
	struct FGrainCache
	{
		int32 Cx = MIN_int32, Cy = 0, Cz = 0;
		float Q[27][3];
	};

	// The lattice of one grain or flaw level that covers the slab, as fracture.js uploads it.
	FLattice MakeLattice(int64 Seed, int32 U0, int32 V0, int32 W, int32 H, int32 D, int32 Level, int32 S, bool bGrains, uint64 HashZ)
	{
		FLattice L;
		L.S = S;
		const int32 Pad = bGrains ? 1 : 0, Cx = FloorDiv(U0, S), Cy = FloorDiv(V0, S);
		auto Count = [S, Pad](int32 Start, int32 N) { return FloorDiv(Start + N - 1, S) - FloorDiv(Start, S) + 2 + Pad; };
		L.Nx = Count(U0, W);
		L.Ny = Count(V0, H);
		L.Nz = Count(0, D);
		SliceHash::NoiseVolume(Seed, Cx - Pad, Cy - Pad, -Pad, L.Nx, L.Ny, L.Nz, bGrains ? 3 : 1, LevelBase + Level, HashZ, L.Data);
		L.OffX = U0 - Cx * S;
		L.OffY = V0 - Cy * S;
		if (bGrains)   // the shader's P / 3.464 + 0.5, once a cell instead of 27 times a voxel
		{
			const int64 Cells = (int64)L.Nx * L.Ny * L.Nz;
			L.Points.SetNumUninitialized(Cells * 3);
			for (int64 C = 0; C < Cells; ++C)
				for (int32 K = 0; K < 3; ++K) L.Points[C * 3 + K] = L.Data[C * 4 + K] / 3.464101615f + 0.5f;
		}
		return L;
	}

	// The gap between the nearest and the next grain centre (the shader's grain()), the same sums in the same order.
	float Grain(const FLattice& L, FGrainCache& Cache, int32 X, int32 Y, int32 Z)
	{
		const int32 S = L.S, Ax = X + L.OffX, Ay = Y + L.OffY, Az = Z;
		const int32 Cx = Ax / S, Cy = Ay / S, Cz = Az / S;
		const float Fx = (Ax - Cx * S + 0.5f) / S, Fy = (Ay - Cy * S + 0.5f) / S, Fz = (Az - Cz * S + 0.5f) / S;
		if (Cx != Cache.Cx || Cy != Cache.Cy || Cz != Cache.Cz)
		{
			Cache.Cx = Cx; Cache.Cy = Cy; Cache.Cz = Cz;
			int32 K = 0;
			for (int32 Dz = -1; Dz <= 1; ++Dz)
				for (int32 Dy = -1; Dy <= 1; ++Dy)
					for (int32 Dx = -1; Dx <= 1; ++Dx, ++K)
					{
						const float* P = &L.Points[(((int64)(Cz + Dz + 1) * L.Ny + (Cy + Dy + 1)) * L.Nx + (Cx + Dx + 1)) * 3];
						Cache.Q[K][0] = P[0] + Dx;
						Cache.Q[K][1] = P[1] + Dy;
						Cache.Q[K][2] = P[2] + Dz;
					}
		}
		float Near = 1e9f, Next = 1e9f;
		for (int32 K = 0; K < 27; ++K)
		{
			const float Ex = Cache.Q[K][0] - Fx, Ey = Cache.Q[K][1] - Fy, Ez = Cache.Q[K][2] - Fz;
			const float G = Ex * Ex + Ey * Ey + Ez * Ez;
			Next = FMath::Min(Next, FMath::Max(Near, G));
			Near = FMath::Min(Near, G);
		}
		return FMath::Sqrt(Next) - FMath::Sqrt(Near);
	}

	// Trilinear hashed noise (the shader's smoothNoise()).
	float SmoothNoise(const FLattice& L, int32 X, int32 Y, int32 Z)
	{
		const int32 S = L.S, Ax = X + L.OffX, Ay = Y + L.OffY, Az = Z;
		const int32 Cx = Ax / S, Cy = Ay / S, Cz = Az / S;
		const float Fx = (float)(Ax - Cx * S) / S, Fy = (float)(Ay - Cy * S) / S, Fz = (float)(Az - Cz * S) / S;
		float R = 0.0f;
		for (int32 Dz = 0; Dz <= 1; ++Dz)
			for (int32 Dy = 0; Dy <= 1; ++Dy)
				for (int32 Dx = 0; Dx <= 1; ++Dx)
				{
					const float V = L.Data[(((int64)(Cz + Dz) * L.Ny + (Cy + Dy)) * L.Nx + (Cx + Dx)) * 4];
					R += V * (Dx ? Fx : 1.0f - Fx) * (Dy ? Fy : 1.0f - Fy) * (Dz ? Fz : 1.0f - Fz);
				}
		return R / 1.732050808f;
	}

	float Edge(float Gap, float Width, float Low)
	{
		const float T = FMath::Clamp(Gap / Width, 0.0f, 1.0f);
		return Low + (1.0f - Low) * T * T * (3.0f - 2.0f * T);
	}

	// The 8 grid points around P and their weights, mirrored at the grid's sides.
	struct FCorners
	{
		int64 At[8];
		float Weight[8];
	};
	FORCEINLINE int32 Mirror(int32 I, int32 N)
	{
		if (I < 0) I = -I;
		if (I >= N) I = 2 * N - 2 - I;
		return FMath::Clamp(I, 0, N - 1);
	}
	FORCEINLINE void Locate(const FIntVector& Size, const FVector3f& P, FCorners& Out)
	{
		const int32 X = FMath::FloorToInt32(P.X), Y = FMath::FloorToInt32(P.Y), Z = FMath::FloorToInt32(P.Z);
		const float Fx = P.X - X, Fy = P.Y - Y, Fz = P.Z - Z;
		const int64 X0 = Mirror(X, Size.X), X1 = Mirror(X + 1, Size.X);
		const int64 Y0 = Mirror(Y, Size.Y) * Size.X, Y1 = Mirror(Y + 1, Size.Y) * Size.X;
		const int64 Plane = (int64)Size.X * Size.Y, Z0 = Mirror(Z, Size.Z) * Plane, Z1 = Mirror(Z + 1, Size.Z) * Plane;
		Out.At[0] = Z0 + Y0 + X0; Out.At[1] = Z0 + Y0 + X1; Out.At[2] = Z0 + Y1 + X0; Out.At[3] = Z0 + Y1 + X1;
		Out.At[4] = Z1 + Y0 + X0; Out.At[5] = Z1 + Y0 + X1; Out.At[6] = Z1 + Y1 + X0; Out.At[7] = Z1 + Y1 + X1;
		const float Ax = 1.0f - Fx, Ay = 1.0f - Fy, Az = 1.0f - Fz;
		Out.Weight[0] = Az * Ay * Ax; Out.Weight[1] = Az * Ay * Fx; Out.Weight[2] = Az * Fy * Ax; Out.Weight[3] = Az * Fy * Fx;
		Out.Weight[4] = Fz * Ay * Ax; Out.Weight[5] = Fz * Ay * Fx; Out.Weight[6] = Fz * Fy * Ax; Out.Weight[7] = Fz * Fy * Fx;
	}

	// fracnet.lower_cost: Adam on the fracture energy of the surface, in place.  Each pixel's gradient gathers its
	// own term and those its left and upper neighbours hand on, so the rows can run at once.
	void LowerCost(TArray<float>& Z, const TArray<float>& Tough, int32 W, int32 H, int32 D, int32 Steps, double Rate, EParallelForFlags Flags)
	{
		const int32 N = W * H;
		TArray<float> M, V, C, Own, Fx, Fy;
		M.SetNumZeroed(N); V.SetNumZeroed(N); C.SetNumZeroed(N); Own.SetNumZeroed(N); Fx.SetNumZeroed(N); Fy.SetNumZeroed(N);
		const double Scale = 1.0 / ((double)(W - 1) * (H - 1)), Top = D - 0.5;
		for (int32 I = 0; I < N; ++I) C[I] = (float)FMath::Clamp((double)Z[I], 0.5, Top);
		for (int32 S = 1; S <= Steps; ++S)
		{
			ParallelFor(H - 1, [&](int32 Y)
			{
				for (int32 X = 0; X < W - 1; ++X)
				{
					const int32 I = Y * W + X;
					const double At = C[I] - 0.5;
					const int32 K = FMath::Min(D - 2, (int32)FMath::FloorToDouble(At));
					const double T = At - K;
					const double A0 = Tough[I * D + K], A1 = Tough[I * D + K + 1], Cost = A0 * (1 - T) + A1 * T;
					const double Sx = (double)C[I + 1] - C[I], Sy = (double)C[I + W] - C[I];
					const double Area = FMath::Sqrt(1 + Sx * Sx + Sy * Sy), F = Cost / Area;
					Own[I] = (float)((A1 - A0) * Area - F * (Sx + Sy));
					Fx[I] = (float)(F * Sx);
					Fy[I] = (float)(F * Sy);
				}
			}, Flags);
			const double B1 = 1 - FMath::Pow(0.9, (double)S), B2 = 1 - FMath::Pow(0.999, (double)S);
			ParallelFor(H, [&](int32 Y)
			{
				for (int32 X = 0; X < W; ++X)
				{
					const int32 I = Y * W + X;
					const double G = (double)Own[I] + (X > 0 ? Fx[I - 1] : 0.0f) + (Y > 0 ? Fy[I - W] : 0.0f);
					const double Dv = (Z[I] < 0.5f || Z[I] > Top) ? 0.0 : G * Scale;
					M[I] = (float)(0.9 * M[I] + 0.1 * Dv);
					V[I] = (float)(0.999 * V[I] + 0.001 * Dv * Dv);
					Z[I] = (float)(Z[I] - Rate * (M[I] / B1) / (FMath::Sqrt(V[I] / B2) + 1e-8));
					C[I] = (float)FMath::Clamp((double)Z[I], 0.5, Top);
				}
			}, Flags);
		}
		for (int32 I = 0; I < N; ++I) Z[I] = C[I];
	}
}

FSliceFractureNet::FSliceFractureNet() = default;
FSliceFractureNet::~FSliceFractureNet() = default;

bool FSliceFractureNet::Load(const FString& WebDirectory, const FString& OnnxPath, FString& OutError)
{
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *(WebDirectory / TEXT("model.json"))))
	{
		OutError = FString::Printf(TEXT("no model.json in %s"), *WebDirectory);
		return false;
	}
	TSharedPtr<FJsonObject> Man;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	if (!FJsonSerializer::Deserialize(Reader, Man) || !Man.IsValid())
	{
		OutError = TEXT("could not read the fracture network's model.json");
		return false;
	}
	Depth = (int32)Man->GetNumberField(TEXT("depth"));
	PolishSteps = (int32)Man->GetNumberField(TEXT("polish"));
	Disorder = Man->GetNumberField(TEXT("disorder"));
	Params = (int32)Man->GetNumberField(TEXT("params"));
	// A preview network reads the middle pixel of each block, unless its model.json says it reads each block's mean.
	const TSharedPtr<FJsonObject>* PreviewInfo = nullptr;
	FString PreviewInput;
	if (bSampled && Man->TryGetObjectField(TEXT("preview"), PreviewInfo) && (*PreviewInfo)->TryGetStringField(TEXT("input"), PreviewInput))
	{
		bSampled = PreviewInput != TEXT("mean");
	}
	const TArray<TSharedPtr<FJsonValue>>& Z = Man->GetArrayField(TEXT("hashZ"));
	HashZ = ((uint64)Z[0]->AsNumber() << 32) | (uint64)Z[1]->AsNumber();
	Luminance.Reset();
	for (const auto& Pair : Man->GetObjectField(TEXT("luminance"))->Values)
	{
		const TArray<TSharedPtr<FJsonValue>>& Range = Pair.Value->AsArray();
		Luminance.Add(FString(Pair.Key), FVector2d(Range[0]->AsNumber(), Range[1]->AsNumber()));
	}

	TArray<uint8> Onnx;
	if (!FFileHelper::LoadFileToArray(Onnx, *OnnxPath))
	{
		OutError = FString::Printf(TEXT("no network at %s"), *OnnxPath);
		return false;
	}
	TWeakInterfacePtr<INNERuntimeCPU> Runtime = UE::NNE::GetRuntime<INNERuntimeCPU>(TEXT("NNERuntimeORTCpu"));
	if (!Runtime.IsValid())
	{
		OutError = TEXT("ONNX Runtime on the CPU (the NNERuntimeORT plugin) is not available");
		return false;
	}
	ModelData.Reset(NewObject<UNNEModelData>());
	ModelData->Init(TEXT("onnx"), TConstArrayView64<uint8>(Onnx.GetData(), Onnx.Num()));
	Model = Runtime->CreateModelCPU(ModelData.Get());
	if (!Model.IsValid())
	{
		OutError = TEXT("ONNX Runtime could not load the fracture network");
		return false;
	}
	Instance = Model->CreateModelInstanceCPU();
	BackInstance = Model->CreateModelInstanceCPU();
	if (!Instance.IsValid() || !BackInstance.IsValid())
	{
		OutError = TEXT("ONNX Runtime could not make an instance of the fracture network");
		return false;
	}
	return true;
}

bool FSliceFractureNet::LoadPreview(const FString& WebDirectory, const FString& OnnxPath, FString& OutError, int32 OnlyStep)
{
	const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Net = MakeShared<FSliceFractureNet, ESPMode::ThreadSafe>();
	Net->bSampled = true;
	if (!Net->Load(WebDirectory, OnnxPath, OutError)) return false;
	(OnlyStep == 4 ? Preview4 : Preview) = Net;
	return true;
}

void FSliceFractureNet::LogToughness(const FArgs& A, TArray<float>& OutSlab, int32 Step) const
{
	const int32 W = A.W, H = A.H, D = Depth;
	Step = FMath::Max(1, Step);
	const int32 Wc = Step == 1 ? W : ((W + Step - 1) / Step + 3) / 4 * 4, Hc = Step == 1 ? H : ((H + Step - 1) / Step + 3) / 4 * 4;
	auto Along = [Step](int32 C, int32 N) { return FMath::Min(C * Step + Step / 2, N - 1); };   // the pixel a sample reads
	const EParallelForFlags Flags = A.bBackground ? EParallelForFlags::BackgroundPriority : EParallelForFlags::None;
	const FVector2d& Range = Luminance.FindChecked(A.Material);
	// Dark veins are weak: brightness against the material's own range, blurred over 3 x 3 pixels.
	TArray<float> Dark, Seam;
	Dark.SetNumUninitialized(W * H);
	Seam.SetNumUninitialized(W * H);
	for (int32 I = 0; I < W * H; ++I)
	{
		const double Y = (0.299 * A.Color[4 * I] + 0.587 * A.Color[4 * I + 1] + 0.114 * A.Color[4 * I + 2]) / 255.0;
		Dark[I] = (float)(1.0 - FMath::Clamp((Y - Range.X) / (Range.Y - Range.X), 0.0, 1.0));
	}
	for (int32 Y = 0; Y < H; ++Y)
	{
		for (int32 X = 0; X < W; ++X)
		{
			double S = 0.0;
			for (int32 J = -1; J <= 1; ++J)
				for (int32 I = -1; I <= 1; ++I)
					S += Dark[FMath::Clamp(Y + J, 0, H - 1) * W + FMath::Clamp(X + I, 0, W - 1)];
			const double T = FMath::Clamp((S / 9.0 - 0.4) / 0.4, 0.0, 1.0);
			Seam[Y * W + X] = (float)(1.0 - 0.8 * T * T * (3.0 - 2.0 * T));
		}
	}
	const float Sx = (float)(A.Strike.X - A.U0), Sy = (float)(A.Strike.Y - A.V0), Energy = (float)A.Strike.Z;
	// Far from the blow its zone and notch change the toughness by less than a float can show, so they are skipped there.
	const float Reach = StrikeRadius * StrikeRadius * Energy * 16.2f, NotchReach = NotchRadius * NotchRadius * 16.2f;
	OutSlab.SetNumUninitialized(D * Wc * Hc);
	if (A.Grid && CanRead(*A.Grid))   // read from the block's toughness
	{
		const FSliceToughness& T = *A.Grid;
		for (float& S : Seam) S = FMath::Loge(S);
		const FVector3f At(A.GridAt), U(A.GridU), V(A.GridV), N(A.GridN);
		ParallelFor(Hc, [&](int32 Yc)
		{
			const int32 Y = Along(Yc, H);
			FCorners C;
			for (int32 Z = 0; Z < D; ++Z)
			{
				const float Zc = Z - (D - 1.0f) / 2.0f;
				float* Out = &OutSlab[((int64)Z * Hc + Yc) * Wc];
				for (int32 Xc = 0; Xc < Wc; ++Xc)
				{
					const int32 X = Along(Xc, W), K = Y * W + X;
					Locate(T.Size, At + U * (float)X + V * (float)Y + N * ((A.Lift ? A.Lift[K] : 0.0f) + Zc), C);
					float E = Seam[K];
					for (int32 I = 0; I < 8; ++I) E += C.Weight[I] * T.Base[C.At[I]];
					if (Energy > 0.0f)
					{
						const float Dx = X - Sx, Dy = Y - Sy, R2 = Dx * Dx + Dy * Dy;
						if (R2 < Reach)
						{
							float Shard = 0.0f;
							for (int32 I = 0; I < 8; ++I) Shard += C.Weight[I] * T.Shards[C.At[I]];
							const float Zone = FMath::Exp(-R2 / (StrikeRadius * StrikeRadius * Energy));
							E += FMath::Loge((1.0f - Zone) + Zone * 0.7f * (0.15f + Shard * (0.85f / 255.0f)));
						}
						if (R2 < NotchReach) E += FMath::Loge(1.0f - 0.9f * FMath::Exp(-(R2 + Zc * Zc) / (NotchRadius * NotchRadius)));
					}
					Out[Xc] = E;
				}
			}
		}, Flags);
		return;
	}
	FLattice G[4], F[3];
	for (int32 K = 0; K < 4; ++K) G[K] = MakeLattice(A.Seed, A.U0, A.V0, W, H, D, GrainLevels[K][0], GrainLevels[K][1], true, HashZ);
	for (int32 K = 0; K < 3; ++K) F[K] = MakeLattice(A.Seed, A.U0, A.V0, W, H, D, FlawLevels[K][0], FlawLevels[K][1], false, HashZ);
	const float FlawScale = (float)FMath::Sqrt(3.0 * (1.0 / 3.0) * FMath::Pow(2.0 / 3.0, 3.0));
	const float Dis = (float)Disorder;
	ParallelFor(Hc, [&](int32 Yc)
	{
		FGrainCache C[4];
		const int32 Y = Along(Yc, H);
		for (int32 Z = 0; Z < D; ++Z)
		{
			const float Zc = Z - (D - 1.0f) / 2.0f;
			float* Out = &OutSlab[((int64)Z * Hc + Yc) * Wc];
			for (int32 Xc = 0; Xc < Wc; ++Xc)
			{
				const int32 X = Along(Xc, W);
				const float T = Seam[Y * W + X] * Edge(Grain(G[0], C[0], X, Y, Z), 0.06f, 0.4f) * Edge(Grain(G[1], C[1], X, Y, Z), 0.12f, 0.3f)
					* Edge(Grain(G[2], C[2], X, Y, Z), 0.3f, 0.5f);
				const float Flaws = (SmoothNoise(F[0], X, Y, Z) + SmoothNoise(F[1], X, Y, Z) + SmoothNoise(F[2], X, Y, Z)) / FlawScale;
				float E = FMath::Loge(T) + Dis * Flaws;
				if (Energy > 0.0f)
				{
					const float Dx = X - Sx, Dy = Y - Sy, R2 = Dx * Dx + Dy * Dy;
					if (R2 < Reach)
					{
						const float Zone = FMath::Exp(-R2 / (StrikeRadius * StrikeRadius * Energy));
						E += FMath::Loge((1.0f - Zone) + Zone * 0.7f * Edge(Grain(G[3], C[3], X, Y, Z), 0.35f, 0.15f));
					}
					if (R2 < NotchReach) E += FMath::Loge(1.0f - 0.9f * FMath::Exp(-(R2 + Zc * Zc) / (NotchRadius * NotchRadius)));
				}
				Out[Xc] = E;
			}
		}
	}, Flags);
}

bool FSliceFractureNet::CanRead(const FSliceToughness& T) const
{
	return T.HashZ == HashZ && FMath::IsNearlyEqual(T.Disorder, Disorder, 1e-6) && (!Preview.IsValid() || Preview->CanRead(T))
		&& (!Preview4.IsValid() || Preview4->CanRead(T));
}

TSharedPtr<const FSliceToughness, ESPMode::ThreadSafe> FSliceFractureNet::MakeToughness(const FIntVector& Size, double Vox, int64 Seed, int32 Margin) const
{
	const double Start = FPlatformTime::Seconds();
	const TSharedPtr<FSliceToughness, ESPMode::ThreadSafe> T = MakeShared<FSliceToughness, ESPMode::ThreadSafe>();
	T->Size = Size + FIntVector(2 * Margin);
	T->Spacing = Vox;
	T->Origin = FVector3d(-(Size.X * 0.5 + Margin - 0.5), -(Size.Y * 0.5 + Margin - 0.5), -(Size.Z * 0.5 + Margin - 0.5)) * Vox;
	T->Disorder = Disorder;
	T->HashZ = HashZ;
	const int32 Nx = T->Size.X, Ny = T->Size.Y, Nz = T->Size.Z;
	FLattice G[4], F[3];
	for (int32 K = 0; K < 4; ++K) G[K] = MakeLattice(Seed, 0, 0, Nx, Ny, Nz, GrainLevels[K][0], GrainLevels[K][1], true, HashZ);
	for (int32 K = 0; K < 3; ++K) F[K] = MakeLattice(Seed, 0, 0, Nx, Ny, Nz, FlawLevels[K][0], FlawLevels[K][1], false, HashZ);
	const float FlawScale = (float)FMath::Sqrt(3.0 * (1.0 / 3.0) * FMath::Pow(2.0 / 3.0, 3.0));
	const float Dis = (float)Disorder;
	T->Base.SetNumUninitialized((int64)Nx * Ny * Nz);
	T->Shards.SetNumUninitialized((int64)Nx * Ny * Nz);
	ParallelFor(Ny * Nz, [&](int32 Row)
	{
		const int32 Y = Row % Ny, Z = Row / Ny;
		FGrainCache C[4];
		float* Base = &T->Base[(int64)Row * Nx];
		uint8* Shards = &T->Shards[(int64)Row * Nx];
		for (int32 X = 0; X < Nx; ++X)
		{
			const float Tg = Edge(Grain(G[0], C[0], X, Y, Z), 0.06f, 0.4f) * Edge(Grain(G[1], C[1], X, Y, Z), 0.12f, 0.3f)
				* Edge(Grain(G[2], C[2], X, Y, Z), 0.3f, 0.5f);
			const float Flaws = (SmoothNoise(F[0], X, Y, Z) + SmoothNoise(F[1], X, Y, Z) + SmoothNoise(F[2], X, Y, Z)) / FlawScale;
			Base[X] = FMath::Loge(Tg) + Dis * Flaws;
			Shards[X] = (uint8)FMath::RoundToInt32((Edge(Grain(G[3], C[3], X, Y, Z), 0.35f, 0.15f) - 0.15f) * (255.0f / 0.85f));
		}
	}, EParallelForFlags::BackgroundPriority);
	T->Seconds = FPlatformTime::Seconds() - Start;
	return T;
}

bool FSliceFractureNet::Predict(const FArgs& A, TArray<float>& OutHeight, FSliceNetTimes& OutTimes, FString& OutError, TArray<float>* OutSlab) const
{
	if (!Instance.IsValid()) { OutError = TEXT("the fracture network is not loaded"); return false; }
	if (A.W % 4 || A.H % 4 || A.W <= 0 || A.H <= 0) { OutError = TEXT("the sides of the face must be multiples of 4"); return false; }
	if (!Luminance.Contains(A.Material)) { OutError = TEXT("the network was not trained on ") + A.Material; return false; }
	if (A.Slab && A.Slab->Num() != Depth * A.W * A.H) { OutError = TEXT("the slab given does not fit the face"); return false; }
	const int32 Fw = A.W, Fh = A.H, D = Depth;
	const int32 Step = A.Step >= 4 ? 4 : (A.Step >= 2 ? 2 : 1);
	// A first look goes to the preview network for its step, at its own polish.
	const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe>& Look = Step == 4 && Preview4.IsValid() ? Preview4 : Preview;
	if (Step > 1 && Look.IsValid() && !A.Slab)
	{
		FArgs B = A;
		B.Polish = -1;
		return Look->Predict(B, OutHeight, OutTimes, OutError);
	}
	const bool bSample = Step > 1 && bSampled && !A.Slab;
	const EParallelForFlags Flags = A.bBackground ? EParallelForFlags::BackgroundPriority : EParallelForFlags::None;
	const double Start = FPlatformTime::Seconds();
	// At a coarser step the sides are rounded up to multiples of 4 for the network.
	const int32 W = Step == 1 ? Fw : ((Fw + Step - 1) / Step + 3) / 4 * 4, H = Step == 1 ? Fh : ((Fh + Step - 1) / Step + 3) / 4 * 4;
	TArray<float> Own;
	if (!A.Slab)
	{
		LogToughness(A, Own, bSample ? Step : 1);
		OutTimes.Voxels += bSample ? (int64)W * H * D : (int64)Fw * Fh * D;
	}
	const TArray<float>& Full = A.Slab ? *A.Slab : Own;
	// Without a preview network each coarse pixel is the mean of Step x Step pixels (the last ones repeat past the edge).
	TArray<float> Pooled;
	if (Step > 1 && !bSample)
	{
		Pooled.SetNumUninitialized(D * W * H);
		ParallelFor(D * H, [&](int32 Row)
		{
			const int32 L = Row / H, Y = Row % H;
			for (int32 X = 0; X < W; ++X)
			{
				float Sum = 0.0f;
				for (int32 J = 0; J < Step; ++J)
				{
					const float* Src = &Full[((int64)L * Fh + FMath::Min(Y * Step + J, Fh - 1)) * Fw];
					for (int32 I = 0; I < Step; ++I) Sum += Src[FMath::Min(X * Step + I, Fw - 1)];
				}
				Pooled[((int64)L * H + Y) * W + X] = Sum / (Step * Step);
			}
		}, Flags);
	}
	const TArray<float>& Slab = Step > 1 && !bSample ? Pooled : Full;
	const double Built = FPlatformTime::Seconds();

	TArray<float> Raw;
	Raw.SetNumZeroed(W * H);
	double Waited = 0.0;
	{
		const bool bBack = A.bBackground;
		FScopeLock Guard(bBack ? &BackLock : &Lock);
		UE::NNE::IModelInstanceCPU* const Run = bBack ? BackInstance.Get() : Instance.Get();
		Waited = FPlatformTime::Seconds();
		const uint32 Dims[4] = { 1u, (uint32)D, (uint32)H, (uint32)W };
		const UE::NNE::FTensorShape Shape = UE::NNE::FTensorShape::Make(MakeArrayView(Dims, 4));
		if (Run->SetInputTensorShapes(MakeArrayView(&Shape, 1)) != UE::NNE::EResultStatus::Ok)
		{
			OutError = TEXT("ONNX Runtime refused the size of the slab");
			return false;
		}
		const UE::NNE::FTensorBindingCPU In{ const_cast<float*>(Slab.GetData()), (uint64)Slab.Num() * sizeof(float) };
		const UE::NNE::FTensorBindingCPU Out{ Raw.GetData(), (uint64)Raw.Num() * sizeof(float) };
		if (Run->RunSync(MakeArrayView(&In, 1), MakeArrayView(&Out, 1)) != UE::NNE::EResultStatus::Ok)
		{
			OutError = TEXT("the fracture network did not run");
			return false;
		}
	}
	const double Network = FPlatformTime::Seconds();
	// The exported network already adds half the depth (fracnet.FractureNet.forward).
	OutHeight.SetNumUninitialized(W * H);
	for (int32 I = 0; I < W * H; ++I) OutHeight[I] = FMath::Clamp(Raw[I], 0.5f, D - 0.5f);
	const int32 Steps = A.Polish < 0 ? PolishSteps : A.Polish;
	if (Steps > 0 && W * H > 0)
	{
		TArray<float> Tough;   // [pixel][layer], for the polish
		Tough.SetNumUninitialized(D * W * H);
		ParallelFor(H, [&](int32 Y)
		{
			for (int32 I = Y * W; I < (Y + 1) * W; ++I)
				for (int32 L = 0; L < D; ++L) Tough[I * D + L] = FMath::Exp(Slab[(int64)L * W * H + I]);
		}, Flags);
		LowerCost(OutHeight, Tough, W, H, D, Steps, 0.15, Flags);
	}
	for (float& V : OutHeight) V -= D / 2.0f;
	if (Step > 1)   // spread the coarse heights over the face again, linearly between pixel centres
	{
		TArray<float> Coarse = MoveTemp(OutHeight);
		OutHeight.SetNumUninitialized(Fw * Fh);
		ParallelFor(Fh, [&](int32 Y)
		{
			const float Cy = FMath::Clamp((Y + 0.5f) / Step - 0.5f, 0.0f, H - 1.0f);
			const int32 Y0 = FMath::Min((int32)Cy, H - 2 < 0 ? 0 : H - 2), Y1 = FMath::Min(Y0 + 1, H - 1);
			const float Ty = Cy - Y0;
			for (int32 X = 0; X < Fw; ++X)
			{
				const float Cx = FMath::Clamp((X + 0.5f) / Step - 0.5f, 0.0f, W - 1.0f);
				const int32 X0 = FMath::Min((int32)Cx, W - 2 < 0 ? 0 : W - 2), X1 = FMath::Min(X0 + 1, W - 1);
				const float Tx = Cx - X0;
				const float Top = FMath::Lerp(Coarse[Y0 * W + X0], Coarse[Y0 * W + X1], Tx);
				const float Bottom = FMath::Lerp(Coarse[Y1 * W + X0], Coarse[Y1 * W + X1], Tx);
				OutHeight[Y * Fw + X] = FMath::Lerp(Top, Bottom, Ty);
			}
		}, Flags);
	}
	if (OutSlab && !A.Slab && !bSample) *OutSlab = MoveTemp(Own);
	OutTimes.SlabMs += (Built - Start) * 1000.0;
	OutTimes.WaitMs += (Waited - Built) * 1000.0;
	OutTimes.NetworkMs += (Network - Waited) * 1000.0;
	OutTimes.PolishMs += (FPlatformTime::Seconds() - Network) * 1000.0;
	return true;
}
