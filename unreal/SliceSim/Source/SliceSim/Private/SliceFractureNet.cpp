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

	// fracnet.lower_cost: Adam on the fracture energy of the surface, in place.  Each pixel's gradient gathers its
	// own term and those its left and upper neighbours hand on, so the rows can run at once.
	void LowerCost(TArray<float>& Z, const TArray<float>& Tough, int32 W, int32 H, int32 D, int32 Steps, double Rate)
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
			});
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
			});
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
	if (!Instance.IsValid())
	{
		OutError = TEXT("ONNX Runtime could not make an instance of the fracture network");
		return false;
	}
	return true;
}

void FSliceFractureNet::LogToughness(const FArgs& A, TArray<float>& OutSlab) const
{
	const int32 W = A.W, H = A.H, D = Depth;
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
	FLattice G[4], F[3];
	for (int32 K = 0; K < 4; ++K) G[K] = MakeLattice(A.Seed, A.U0, A.V0, W, H, D, GrainLevels[K][0], GrainLevels[K][1], true, HashZ);
	for (int32 K = 0; K < 3; ++K) F[K] = MakeLattice(A.Seed, A.U0, A.V0, W, H, D, FlawLevels[K][0], FlawLevels[K][1], false, HashZ);
	const float FlawScale = (float)FMath::Sqrt(3.0 * (1.0 / 3.0) * FMath::Pow(2.0 / 3.0, 3.0));
	const float Dis = (float)Disorder;
	const float Sx = (float)(A.Strike.X - A.U0), Sy = (float)(A.Strike.Y - A.V0), Energy = (float)A.Strike.Z;

	// Far from the blow its zone and notch change the toughness by less than a float can show, so they are skipped there.
	const float Reach = StrikeRadius * StrikeRadius * Energy * 16.2f, NotchReach = NotchRadius * NotchRadius * 16.2f;
	OutSlab.SetNumUninitialized(D * W * H);
	ParallelFor(H, [&](int32 Y)
	{
		FGrainCache C[4];
		for (int32 Z = 0; Z < D; ++Z)
		{
			const float Zc = Z - (D - 1.0f) / 2.0f;
			float* Out = &OutSlab[((int64)Z * H + Y) * W];
			for (int32 X = 0; X < W; ++X)
			{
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
				Out[X] = E;
			}
		}
	});
}

bool FSliceFractureNet::Predict(const FArgs& A, TArray<float>& OutHeight, FSliceNetTimes& OutTimes, FString& OutError, TArray<float>* OutSlab) const
{
	if (!Instance.IsValid()) { OutError = TEXT("the fracture network is not loaded"); return false; }
	if (A.W % 4 || A.H % 4 || A.W <= 0 || A.H <= 0) { OutError = TEXT("the sides of the face must be multiples of 4"); return false; }
	if (!Luminance.Contains(A.Material)) { OutError = TEXT("the network was not trained on ") + A.Material; return false; }
	if (A.Slab && A.Slab->Num() != Depth * A.W * A.H) { OutError = TEXT("the slab given does not fit the face"); return false; }
	const int32 Fw = A.W, Fh = A.H, D = Depth;
	const int32 Step = A.Step >= 4 ? 4 : (A.Step >= 2 ? 2 : 1);
	const double Start = FPlatformTime::Seconds();
	TArray<float> Own;
	if (!A.Slab)
	{
		LogToughness(A, Own);
		OutTimes.Voxels += (int64)Fw * Fh * D;
	}
	const TArray<float>& Full = A.Slab ? *A.Slab : Own;
	// At a coarser step each pixel is the mean of Step x Step pixels (the last ones repeat past the edge), and the
	// sides are rounded up to multiples of 4 for the network.
	const int32 W = Step == 1 ? Fw : ((Fw + Step - 1) / Step + 3) / 4 * 4, H = Step == 1 ? Fh : ((Fh + Step - 1) / Step + 3) / 4 * 4;
	TArray<float> Pooled;
	if (Step > 1)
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
		});
	}
	const TArray<float>& Slab = Step > 1 ? Pooled : Full;
	const double Built = FPlatformTime::Seconds();

	TArray<float> Raw;
	Raw.SetNumZeroed(W * H);
	double Waited = 0.0;
	{
		FScopeLock Guard(&Lock);
		Waited = FPlatformTime::Seconds();
		const uint32 Dims[4] = { 1u, (uint32)D, (uint32)H, (uint32)W };
		const UE::NNE::FTensorShape Shape = UE::NNE::FTensorShape::Make(MakeArrayView(Dims, 4));
		if (Instance->SetInputTensorShapes(MakeArrayView(&Shape, 1)) != UE::NNE::EResultStatus::Ok)
		{
			OutError = TEXT("ONNX Runtime refused the size of the slab");
			return false;
		}
		const UE::NNE::FTensorBindingCPU In{ const_cast<float*>(Slab.GetData()), (uint64)Slab.Num() * sizeof(float) };
		const UE::NNE::FTensorBindingCPU Out{ Raw.GetData(), (uint64)Raw.Num() * sizeof(float) };
		if (Instance->RunSync(MakeArrayView(&In, 1), MakeArrayView(&Out, 1)) != UE::NNE::EResultStatus::Ok)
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
		});
		LowerCost(OutHeight, Tough, W, H, D, Steps, 0.15);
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
		});
	}
	if (OutSlab && !A.Slab) *OutSlab = MoveTemp(Own);
	OutTimes.SlabMs += (Built - Start) * 1000.0;
	OutTimes.WaitMs += (Waited - Built) * 1000.0;
	OutTimes.NetworkMs += (Network - Waited) * 1000.0;
	OutTimes.PolishMs += (FPlatformTime::Seconds() - Network) * 1000.0;
	return true;
}
