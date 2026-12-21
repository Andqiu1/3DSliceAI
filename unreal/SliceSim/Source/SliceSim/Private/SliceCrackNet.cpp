#include "SliceCrackNet.h"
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
#include "Serialization/JsonReader.h"
#include "UObject/StrongObjectPtr.h"

struct FSliceCrackOnnx
{
	TStrongObjectPtr<UNNEModelData> Data;
	TSharedPtr<UE::NNE::IModelCPU> Model;
	TSharedPtr<UE::NNE::IModelInstanceCPU> Instance;
	FCriticalSection Lock;
};
#include "Serialization/JsonSerializer.h"

namespace
{
	// Layer weights of the toughness below the point: cracks start at the top, so the top counts more.
	const TArray<double>& DepthWeights()
	{
		static const TArray<double> Weights = []()
		{
			TArray<double> W;
			double Sum = 0.0;
			for (int32 K = 0; K < FSliceCrackNet::Depths; ++K)
			{
				W.Add(FMath::Exp(-2.0 * (K + 0.5) / FSliceCrackNet::Depths));
				Sum += W.Last();
			}
			for (double& V : W) V /= Sum;
			return W;
		}();
		return Weights;
	}

	const int32 FlawLevels[2][2] = { { 12, 3020 }, { 40, 3021 } };   // cell size, hash level

	uint64 ReadHashZ(const TSharedPtr<FJsonObject>& Man)
	{
		const TArray<TSharedPtr<FJsonValue>>& Z = Man->GetArrayField(TEXT("hashZ"));
		return ((uint64)Z[0]->AsNumber() << 32) | (uint64)Z[1]->AsNumber();
	}
}

bool FSliceCrackNet::Load(const FString& Directory, FString& OutError)
{
	FString Text;
	TArray<uint8> Bin;
	if (!FFileHelper::LoadFileToString(Text, *(Directory / TEXT("model.json"))) ||
		!FFileHelper::LoadFileToArray(Bin, *(Directory / TEXT("model.bin"))))
	{
		OutError = FString::Printf(TEXT("the crack network is not in %s (model.json and model.bin)"), *Directory);
		return false;
	}
	TSharedPtr<FJsonObject> Man;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	if (!FJsonSerializer::Deserialize(Reader, Man) || !Man.IsValid())
	{
		OutError = TEXT("could not read the crack network's model.json");
		return false;
	}
	Likely = Man->GetNumberField(TEXT("likely"));
	Disorder = Man->GetNumberField(TEXT("disorder"));
	BiasAt = (int32)Man->GetNumberField(TEXT("biasAt"));
	Params = (int32)Man->GetNumberField(TEXT("params"));
	HashZ = ReadHashZ(Man);
	Widths.Reset();
	for (const TSharedPtr<FJsonValue>& V : Man->GetArrayField(TEXT("widths"))) Widths.Add((int32)V->AsNumber());
	Luminance.Reset();
	for (const auto& Pair : Man->GetObjectField(TEXT("luminance"))->Values)
	{
		const TArray<TSharedPtr<FJsonValue>>& Range = Pair.Value->AsArray();
		Luminance.Add(FString(Pair.Key), FVector2d(Range[0]->AsNumber(), Range[1]->AsNumber()));
	}
	Vein.Reset();
	const TSharedPtr<FJsonObject>* VeinObject = nullptr;
	if (Man->TryGetObjectField(TEXT("vein"), VeinObject))
	{
		for (const auto& Pair : (*VeinObject)->Values) Vein.Add(FString(Pair.Key), Pair.Value->AsNumber());
	}
	Ops.Reset();
	for (const auto& Pair : Man->GetObjectField(TEXT("ops"))->Values)
	{
		const TSharedPtr<FJsonObject> O = Pair.Value->AsObject();
		FOp Op;
		Op.Cin = (int32)O->GetNumberField(TEXT("cin"));
		Op.Cout = (int32)O->GetNumberField(TEXT("cout"));
		Op.W = (int32)O->GetNumberField(TEXT("w"));
		Op.B = (int32)O->GetNumberField(TEXT("b"));
		Ops.Add(FString(Pair.Key), Op);
	}
	SliceHash::Floats16(Bin, Weights);
	if (Widths.Num() != 3 || !Ops.Contains(TEXT("out")) || Weights.Num() < BiasAt)
	{
		OutError = TEXT("the crack network's files do not match each other");
		Weights.Reset();
		return false;
	}

	// The same network for ONNX Runtime, when it is there: much quicker than the loops in Conv.
	Onnx.Reset();
	TArray<uint8> OnnxBytes;
	TWeakInterfacePtr<INNERuntimeCPU> Runtime = UE::NNE::GetRuntime<INNERuntimeCPU>(TEXT("NNERuntimeORTCpu"));
	if (FFileHelper::LoadFileToArray(OnnxBytes, *(Directory / TEXT("cracks.onnx")), FILEREAD_Silent) && Runtime.IsValid())
	{
		const TSharedPtr<FSliceCrackOnnx, ESPMode::ThreadSafe> Run = MakeShared<FSliceCrackOnnx, ESPMode::ThreadSafe>();
		Run->Data.Reset(NewObject<UNNEModelData>());
		Run->Data->Init(TEXT("onnx"), TConstArrayView64<uint8>(OnnxBytes.GetData(), OnnxBytes.Num()));
		Run->Model = Runtime->CreateModelCPU(Run->Data.Get());
		if (Run->Model.IsValid()) Run->Instance = Run->Model->CreateModelInstanceCPU();
		const uint32 Dims[4] = { 1u, (uint32)NumChannels, (uint32)Rings, (uint32)Angles };
		const UE::NNE::FTensorShape Shape = UE::NNE::FTensorShape::Make(MakeArrayView(Dims, 4));
		if (Run->Instance.IsValid() && Run->Instance->SetInputTensorShapes(MakeArrayView(&Shape, 1)) == UE::NNE::EResultStatus::Ok) Onnx = Run;
	}
	return true;
}

void FSliceCrackNet::Drive(const FVector3d& D, const FVector3d& N, FVector3d& OutD, double& OutShare)
{
	const double Steep = 45.0 * UE_DOUBLE_PI / 180.0;
	const double Straight = -FVector3d::DotProduct(D, N), Bite = FMath::Cos(Steep);
	if (Straight >= Bite)
	{
		OutD = D;
		OutShare = 1.0;
		return;
	}
	const FVector3d Side = D + Straight * N;
	const double Long = Side.Length();
	OutD = Side / Long * FMath::Sin(Steep) - N * Bite;
	OutShare = FMath::Max(0.0, Straight) / Bite;
}

double FSliceCrackNet::Softness(int32 R, int32 G, int32 B, const FString& Material) const
{
	const FVector2d* Range = Luminance.Find(Material);
	if (!Range) return 1.0;
	const double* VeinOf = Vein.Find(Material);
	const double V = (VeinOf && *VeinOf != 0.0) ? *VeinOf : 0.8;
	const double Dark = 1.0 - FMath::Clamp(((R * 0.299 + G * 0.587 + B * 0.114) / 255.0 - Range->X) / (Range->Y - Range->X), 0.0, 1.0);
	const double T = FMath::Clamp((Dark - 0.4) / 0.4, 0.0, 1.0);
	return 1.0 - V * T * T * (3.0 - 2.0 * T);
}

// Smooth hashed noise of about unit variance at the points (Us[i], Vs[i]), in voxels.
void FSliceCrackNet::Flaws(int64 Seed, const TArray<double>& Us, const TArray<double>& Vs, TArray<double>& Out) const
{
	Out.SetNumZeroed(Us.Num());
	for (const int32* Flaw : FlawLevels)
	{
		const double Size = Flaw[0];
		int64 I0 = TNumericLimits<int64>::Max(), I1 = TNumericLimits<int64>::Lowest(), J0 = I0, J1 = I1;
		for (int32 N = 0; N < Us.Num(); ++N)
		{
			const int64 I = (int64)FMath::FloorToDouble(Us[N] / Size), J = (int64)FMath::FloorToDouble(Vs[N] / Size);
			I0 = FMath::Min(I0, I); I1 = FMath::Max(I1, I); J0 = FMath::Min(J0, J); J1 = FMath::Max(J1, J);
		}
		const int32 W = (int32)(I1 - I0 + 2);
		TArray<float> Lattice;
		SliceHash::NoiseVolume(Seed, I0, J0, 0, W, (int32)(J1 - J0 + 2), 1, 1, Flaw[1], HashZ, Lattice);
		for (int32 N = 0; N < Us.Num(); ++N)
		{
			const double X = Us[N] / Size, Y = Vs[N] / Size;
			const double I = FMath::FloorToDouble(X), J = FMath::FloorToDouble(Y), Fx = X - I, Fy = Y - J;
			const int64 K = ((int64)J - J0) * W + (int64)I - I0;
			auto At = [&Lattice](int64 M) { return (double)Lattice[4 * M]; };
			Out[N] += (At(K) * (1 - Fx) + At(K + 1) * Fx) * (1 - Fy) + (At(K + W) * (1 - Fx) + At(K + W + 1) * Fx) * Fy;
		}
	}
	const double Scale = FMath::Sqrt(2.0) * 2.0 / 3.0;
	for (double& V : Out) V /= Scale;
}

TArray<float> FSliceCrackNet::Features(const FFeatureArgs& A) const
{
	const int32 R = Rings * Sub, AA = Angles * Sub, N = Rings * Angles;
	TArray<double> Us, Vs;
	Us.SetNumUninitialized(R * AA);
	Vs.SetNumUninitialized(R * AA);
	for (int32 K = 0; K < R; ++K)
	{
		const double Radius = First * FMath::Exp(((K + 0.5) / Sub - 0.5) * Turn());
		for (int32 J = 0; J < AA; ++J)
		{
			const double T = ((J + 0.5) / Sub - 0.5) * Turn();
			Us[K * AA + J] = A.At.X + Radius * FMath::Cos(T);
			Vs[K * AA + J] = A.At.Y + Radius * FMath::Sin(T);
		}
	}
	TArray<double> Flaw;
	Flaws(A.Seed, Us, Vs, Flaw);

	// Each sample on its own (the lines through the piece are the slow part), then summed in order.
	TArray<uint8> In;
	TArray<double> Value;
	In.SetNumZeroed(Us.Num());
	Value.SetNumZeroed(Us.Num());
	const TArray<double>& Weight = DepthWeights();
	// Softness() for this material, looked up once instead of at every sample.
	const FVector2d* Range = Luminance.Find(A.Material);
	const double* VeinOf = Vein.Find(A.Material);
	const double VeinHere = (VeinOf && *VeinOf != 0.0) ? *VeinOf : 0.8;
	ParallelFor(Us.Num(), [&](int32 I)
	{
		FVector2d Stretch;
		if (!A.Inside(Us[I], Vs[I], Stretch)) return;
		auto Soft = [&](int32 K)
		{
			if (!Range) return 1.0;
			const FIntVector C = A.Color(Us[I], Vs[I], K, Stretch);
			const double Dark = 1.0 - FMath::Clamp(((C.X * 0.299 + C.Y * 0.587 + C.Z * 0.114) / 255.0 - Range->X) / (Range->Y - Range->X), 0.0, 1.0);
			const double T = FMath::Clamp((Dark - 0.4) / 0.4, 0.0, 1.0);
			return 1.0 - VeinHere * T * T * (3.0 - 2.0 * T);
		};
		double Tough = 0.5 * Soft(-1);
		for (int32 K = 0; K < Depths; ++K) Tough += 0.5 * Weight[K] * Soft(K);
		In[I] = 1;
		Value[I] = FMath::Loge(Tough) + Disorder * Flaw[I];
	});
	TArray<double> Area, Sum;
	Area.SetNumZeroed(N);
	Sum.SetNumZeroed(N);
	for (int32 I = 0; I < Us.Num(); ++I)
	{
		if (!In[I]) continue;
		const int32 Cell = (I / AA / Sub) * Angles + (I % AA) / Sub;
		Area[Cell] += 1.0 / (Sub * Sub);
		Sum[Cell] += Value[I] / (Sub * Sub);
	}
	TArray<float> X;
	X.SetNumZeroed(NumChannels * N);
	const double Strong = A.Grain.X * A.Grain.X + A.Grain.Y * A.Grain.Y, Lead = FMath::Atan2(A.Grain.Y, A.Grain.X);
	for (int32 K = 0; K < Rings; ++K)
	{
		for (int32 J = 0; J < Angles; ++J)
		{
			const int32 I = K * Angles + J;
			const double Along = 2.0 * (J * Turn() - Lead);
			X[I] = (float)(Sum[I] / FMath::Max(Area[I], 1e-6));
			X[N + I] = (float)Area[I];
			X[2 * N + I] = (float)FMath::Loge(A.Energy);
			X[3 * N + I] = (float)(-1.0 + 2.0 * K / (Rings - 1));
			X[4 * N + I] = (float)(Strong * FMath::Cos(Along));
			X[5 * N + I] = (float)(Strong * FMath::Sin(Along));
		}
	}
	return X;
}

// One 3 x 3 convolution.  Directions (columns) wrap around, distances (rows) are padded with zeros.
TArray<float> FSliceCrackNet::Conv(const TCHAR* Name, const TArray<float>& X, int32 H, int32 W, int32 Stride, bool bAct) const
{
	const FOp& Op = Ops.FindChecked(Name);
	const int32 Ho = H / Stride, Wo = W / Stride, P = W + 2;
	TArray<float> Pad;
	Pad.SetNumZeroed(Op.Cin * (H + 2) * P);
	for (int32 C = 0; C < Op.Cin; ++C)
	{
		for (int32 J = 0; J < H; ++J)
		{
			const int32 From = (C * H + J) * W, To = (C * (H + 2) + J + 1) * P;
			FMemory::Memcpy(&Pad[To + 1], &X[From], W * sizeof(float));
			Pad[To] = X[From + W - 1];
			Pad[To + W + 1] = X[From];
		}
	}
	TArray<float> Out;
	Out.SetNumUninitialized(Op.Cout * Ho * Wo);
	const float* Wt = Weights.GetData();
	ParallelFor(Op.Cout, [&](int32 O)
	{
		const float Bias = Wt[BiasAt + Op.B + O];
		float* Row = &Out[O * Ho * Wo];
		for (int32 I = 0; I < Ho * Wo; ++I) Row[I] = Bias;
		for (int32 C = 0; C < Op.Cin; ++C)
		{
			for (int32 T = 0; T < 3; ++T)
			{
				const int32 K = Op.W + ((O * Op.Cin + C) * 3 + T) * 3;
				const double K0 = Wt[K], K1 = Wt[K + 1], K2 = Wt[K + 2];
				for (int32 J = 0; J < Ho; ++J)
				{
					const float* Q = &Pad[(C * (H + 2) + J * Stride + T) * P];
					float* R = Row + J * Wo;
					for (int32 I = 0; I < Wo; ++I, Q += Stride)
					{
						R[I] = (float)((double)R[I] + (K0 * Q[0] + K1 * Q[1] + K2 * Q[2]));
					}
				}
			}
		}
	});
	if (bAct)
	{
		for (float& V : Out) V = (float)(V / (1.0 + FMath::Exp(-(double)V)));
	}
	return Out;
}

TArray<float> FSliceCrackNet::Chance(const TArray<float>& X) const
{
	if (Onnx.IsValid())
	{
		TArray<float> Out;
		Out.SetNumZeroed(Rings * Angles);
		bool bRan = false;
		{
			FScopeLock Guard(&Onnx->Lock);
			const UE::NNE::FTensorBindingCPU In{ const_cast<float*>(X.GetData()), (uint64)X.Num() * sizeof(float) };
			const UE::NNE::FTensorBindingCPU Logits{ Out.GetData(), (uint64)Out.Num() * sizeof(float) };
			bRan = Onnx->Instance->RunSync(MakeArrayView(&In, 1), MakeArrayView(&Logits, 1)) == UE::NNE::EResultStatus::Ok;
		}
		if (bRan)
		{
			for (float& V : Out) V = (float)(1.0 / (1.0 + FMath::Exp(-(double)V)));
			return Out;
		}
	}
	auto Join = [](const TArray<float>& A, const TArray<float>& B) { TArray<float> O = A; O.Append(B); return O; };
	auto Sum = [](const TArray<float>& A, const TArray<float>& B) { TArray<float> O = A; for (int32 I = 0; I < O.Num(); ++I) O[I] += B[I]; return O; };
	auto Up = [](const TArray<float>& A, int32 C, int32 H, int32 W)
	{
		TArray<float> O;
		O.SetNumUninitialized(A.Num() * 4);
		for (int32 K = 0; K < C; ++K)
			for (int32 J = 0; J < 2 * H; ++J)
				for (int32 I = 0; I < 2 * W; ++I)
					O[(K * 2 * H + J) * 2 * W + I] = A[(K * H + (J >> 1)) * W + (I >> 1)];
		return O;
	};
	const int32 A = Widths[0], B = Widths[1], C = Widths[2], H = Rings, W = Angles;
	const TArray<float> Fine = Conv(TEXT("inp"), X, H, W, 2, true);
	TArray<float> Half = Conv(TEXT("down1"), Fine, H / 2, W / 2, 2, true);
	Half = Sum(Half, Conv(TEXT("mid1"), Half, H / 4, W / 4, 1, true));
	TArray<float> Y = Conv(TEXT("down2"), Half, H / 4, W / 4, 2, true);
	for (const TCHAR* Name : { TEXT("body1"), TEXT("body2"), TEXT("body3") }) Y = Sum(Y, Conv(Name, Y, H / 8, W / 8, 1, true));
	Y = Conv(TEXT("up1"), Join(Up(Y, C, H / 8, W / 8), Half), H / 4, W / 4, 1, true);
	Y = Conv(TEXT("up2"), Join(Up(Y, B, H / 4, W / 4), Fine), H / 2, W / 2, 1, true);
	Y = Conv(TEXT("up3"), Join(Up(Y, A, H / 2, W / 2), X), H, W, 1, true);
	TArray<float> Out = Conv(TEXT("out"), Y, H, W, 1, false);
	for (float& V : Out) V = (float)(1.0 / (1.0 + FMath::Exp(-(double)V)));
	return Out;
}

// The cracks in a map of chances, the surest first: the column of each at every ring it passes.
TArray<TArray<double>> FSliceCrackNet::Trace(const TArray<float>& Chance, const float* Area) const
{
	const int32 N = Rings * Angles;
	auto Wrap = [](int32 J) { return ((J % Angles) + Angles) % Angles; };
	TArray<double> Cost;
	Cost.SetNumUninitialized(N);
	for (int32 I = 0; I < N; ++I) Cost[I] = FMath::Loge(Likely) - FMath::Loge(FMath::Min(1.0, FMath::Max(1e-4, (double)Chance[I])));
	TArray<TArray<double>> Found;
	for (int32 Tries = 0; Found.Num() < 8 && Tries < 8; ++Tries)
	{
		TArray<double> Value, Next;
		Value.SetNumZeroed(Angles);
		Next.SetNumZeroed(Angles);
		TArray<int8> Step;
		Step.SetNumZeroed(N);
		for (int32 K = Rings - 1; K >= 0; --K)
		{
			for (int32 J = 0; J < Angles; ++J)
			{
				double Best = 1e18;
				for (int32 D = -2; D <= 2; ++D)
				{
					const double V = Value[Wrap(J + D)] + 0.05 * FMath::Abs(D);
					if (V < Best) { Best = V; Step[K * Angles + J] = (int8)D; }
				}
				Next[J] = Area[K * Angles + J] < 0.5f ? 0.0 : Cost[K * Angles + J] + Best;
			}
			Swap(Value, Next);
		}
		int32 A = 0;
		for (int32 J = 1; J < Angles; ++J) if (Value[J] < Value[A]) A = J;
		if (Value[A] >= 0.0) break;
		TArray<double> Path;
		for (int32 K = 0; K < Rings && Area[K * Angles + A] >= 0.5f; ++K)
		{
			double Total = 0.0, Lean = 0.0;   // the middle of the ridge, between columns
			for (int32 D = -2; D <= 2; ++D)
			{
				const double V = Chance[K * Angles + Wrap(A + D)] + 1e-6;
				Total += V;
				Lean += V * D;
			}
			double At = A + Lean / Total;
			if (Path.Num()) At += Angles * (double)SliceHash::JsRound((Path.Last() - At) / Angles);
			Path.Add(At);
			for (int32 D = -Apart; D <= Apart; ++D) Cost[K * Angles + Wrap(A + D)] = 1e3;
			A = Wrap(A + Step[K * Angles + A]);
		}
		if (Path.Num() == 0) continue;
		if (Path.Num() > 4)
		{
			TArray<double> Smooth = Path;
			for (int32 K = 1; K < Path.Num() - 1; ++K) Smooth[K] = 0.25 * Path[K - 1] + 0.5 * Path[K] + 0.25 * Path[K + 1];
			Path = MoveTemp(Smooth);
		}
		Found.Add(MoveTemp(Path));
	}
	return Found;
}

// Drops cracks until every two neighbours have a piece between them.  Two always stay.
TArray<TArray<double>> FSliceCrackNet::Thin(TArray<TArray<double>> Found, const float* Area, double InSliver) const
{
	auto TurnOf = [](double V) { return FMath::Fmod(FMath::Fmod(V, (double)Angles) + Angles, (double)Angles); };
	auto Size = [](int32 K) { const double S = First * FMath::Exp(K * Turn()) * Turn(); return S * S; };
	double All = 0.0;
	for (int32 K = 0; K < Rings; ++K)
		for (int32 J = 0; J < Angles; ++J) All += Area[K * Angles + J] * Size(K);
	auto At = [](const TArray<double>& P, int32 K) { return P[FMath::Min(K, P.Num() - 1)]; };
	while (Found.Num() > 2)
	{
		const int32 Num = Found.Num();
		TArray<int32> Order;
		for (int32 I = 0; I < Num; ++I) Order.Add(I);
		Order.StableSort([&](int32 A, int32 B) { return TurnOf(Found[A][0]) < TurnOf(Found[B][0]); });
		TArray<double> Between;
		for (int32 I = 0; I < Num; ++I)
		{
			const TArray<double>& PA = Found[Order[I]];
			const TArray<double>& PB = Found[Order[(I + 1) % Num]];
			double S = 0.0;
			for (int32 K = 0; K < Rings; ++K)
			{
				const double Wide = TurnOf(At(PB, K) - At(PA, K));
				for (int32 J = 0; J < Angles; ++J)
				{
					if (TurnOf(J - At(PA, K)) < Wide) S += Area[K * Angles + J] * Size(K);
				}
			}
			Between.Add(S);
		}
		int32 I = 0;
		for (int32 J = 1; J < Num; ++J) if (Between[J] < Between[I]) I = J;
		if (Between[I] >= InSliver * All) break;
		const int32 A = Order[I], B = Order[(I + 1) % Num];
		const double Before = Between[(I + Num - 1) % Num], After = Between[(I + 1) % Num];
		const int32 Drop = FMath::Min(Before, After) >= InSliver * All ? FMath::Max(A, B) : (Before < After ? A : B);
		Found.RemoveAt(Drop);
	}
	return Found;
}

FSliceCrackNet::FPrediction FSliceCrackNet::Predict(const TArray<float>& X, double InSliver) const
{
	const double Start = FPlatformTime::Seconds();
	const int32 N = Rings * Angles;
	const TArray<float> Map = Chance(X);
	const float* Area = X.GetData() + N;
	const TArray<TArray<double>> Columns = Thin(Trace(Map, Area), Area, InSliver);
	FPrediction Out;
	for (const TArray<double>& Column : Columns)
	{
		TArray<FVector2d>& Path = Out.Paths.AddDefaulted_GetRef();
		for (int32 K = 0; K < Column.Num(); ++K)
		{
			const double Radius = First * FMath::Exp(K * Turn());
			Path.Add(FVector2d(Radius * FMath::Cos(Column[K] * Turn()), Radius * FMath::Sin(Column[K] * Turn())));
		}
	}
	Out.Ms = (FPlatformTime::Seconds() - Start) * 1000.0;
	return Out;
}
