#include "VillageTextures.h"

#include "Async/ParallelFor.h"
#include "Dom/JsonObject.h"
#include "Engine/Texture2D.h"
#include "Engine/Texture2DArray.h"
#include "HAL/IConsoleManager.h"
#include "HAL/PlatformMemory.h"
#include "Misc/FileHelper.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNERuntimeGPU.h"
#include "RenderingThread.h"
#include "RHI.h"
#include "RHICommandList.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "TextureResource.h"
#include "UObject/Package.h"
#include "VillageBreak.h"

DEFINE_LOG_CATEGORY(LogVillage);

// ---- The hashed numbers of texsynth.noise ----------------------------------------------------------------------------

/** A network, ready to run on the processor or on the graphics card. */
struct FVillageNetwork
{
	TSharedPtr<UE::NNE::IModelCPU> Cpu;
	TSharedPtr<UE::NNE::IModelGPU> Card;
	/** Started to see whether the card can do it, and kept: starting takes long there. */
	TSharedPtr<UE::NNE::IModelInstanceRunSync> First;
	/** Something to run it with, for one thread at a time. */
	TSharedPtr<UE::NNE::IModelInstanceRunSync> Start()
	{
		TSharedPtr<UE::NNE::IModelInstanceRunSync> I;
		if (First.IsValid()) { Swap(I, First); return I; }
		if (Card.IsValid()) I = Card->CreateModelInstanceGPU();
		else if (Cpu.IsValid()) I = Cpu->CreateModelInstanceCPU();
		if (!I.IsValid()) return nullptr;
		TArray<UE::NNE::FTensorShape> Shapes;
		for (const UE::NNE::FTensorDesc& D : I->GetInputTensorDescs()) Shapes.Add(UE::NNE::FTensorShape::MakeFromSymbolic(D.GetShape()));
		return I->SetInputTensorShapes(Shapes) == UE::NNE::EResultStatus::Ok ? I : nullptr;
	}
};

namespace
{
	bool bNetworksOnCard = false;
	constexpr uint64 Golden = 0x9E3779B97F4A7C15ull, Cx = 0xD6E8FEB86659FD93ull, Cy = 0xA0761D6478BD642Full;
	FORCEINLINE uint64 Mix(uint64 Z)
	{
		Z = (Z ^ (Z >> 30)) * 0xBF58476D1CE4E5B9ull;
		Z = (Z ^ (Z >> 27)) * 0x94D049BB133111EBull;
		return Z ^ (Z >> 31);
	}
	uint64 Base(uint64 Seed, int32 Level) { return Mix(Seed + Golden * (uint64)(Level + 1)); }
	FORCEINLINE float ToUnit(uint64 H) { return ((float)(uint32)(H >> 40) / 16777216.0f * 2.0f - 1.0f) * 1.7320508075688772f; }
	FORCEINLINE uint64 Key(uint64 H, int64 K) { return Mix(H ^ Mix((uint64)K * Golden + Cx)); }
	FORCEINLINE int32 Wrap(int32 A, int32 N) { const int32 R = A % N; return R < 0 ? R + N : R; }
	FORCEINLINE int32 FloorDiv(int32 A, int32 N) { return A >= 0 ? A / N : -((-A + N - 1) / N); }

	TSharedPtr<FVillageNetwork> LoadOnnx(const FString& Path, FString& OutError, uint32* Stamp = nullptr)
	{
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *Path, FILEREAD_Silent))
		{
			OutError = FString::Printf(TEXT("cannot read %s: write it with scripts/export_unreal_village.py"), *Path);
			return nullptr;
		}
		if (Stamp) *Stamp = FCrc::MemCrc32(Bytes.GetData(), Bytes.Num(), *Stamp);
		TStrongObjectPtr<UNNEModelData> Data(NewObject<UNNEModelData>());
		Data->Init(TEXT("onnx"), TConstArrayView64<uint8>(Bytes.GetData(), Bytes.Num()));
		TSharedPtr<FVillageNetwork> N = MakeShared<FVillageNetwork>();
		if (bNetworksOnCard)
		{
			TWeakInterfacePtr<INNERuntimeGPU> Card = UE::NNE::GetRuntime<INNERuntimeGPU>(TEXT("NNERuntimeORTDml"));
			if (Card.IsValid() && Card->CanCreateModelGPU(Data.Get()) == UE::NNE::EResultStatus::Ok) N->Card = Card->CreateModelGPU(Data.Get());
			if (N->Card.IsValid() && (N->First = N->Start()).IsValid()) return N;
			N->Card.Reset();
			UE_LOG(LogVillage, Warning, TEXT("The graphics card cannot run %s, so the processor does."), *FPaths::GetCleanFilename(Path));
		}
		TWeakInterfacePtr<INNERuntimeCPU> Cpu = UE::NNE::GetRuntime<INNERuntimeCPU>(TEXT("NNERuntimeORTCpu"));
		if (!Cpu.IsValid() || Cpu->CanCreateModelCPU(Data.Get()) != UE::NNE::EResultStatus::Ok)
		{
			OutError = TEXT("the runtime NNERuntimeORTCpu cannot run it: is the plugin NNERuntimeORT on?");
			return nullptr;
		}
		N->Cpu = Cpu->CreateModelCPU(Data.Get());
		return N->Cpu.IsValid() ? N : nullptr;
	}
}

void FVillageTextures::SetOnCard(bool bOnCard) { bNetworksOnCard = bOnCard; }
bool FVillageTextures::IsOnCard() const { return Model.IsValid() && Model->Card.IsValid(); }
bool FVillageTextures::IsCardBetter()
{
	FTextureMemoryStats S;
	RHIGetTextureMemoryStats(S);
	return !GRHIDeviceIsIntegrated && S.DedicatedVideoMemory > (3ll << 30);
}

int32 FVillageTextures::BytesOfSlice()
{
	int32 Bytes = 0;
	for (int32 M = 0; M < NumMips; ++M) Bytes += FMath::Square((Size >> M) / 4) * 16;
	return Bytes;
}

FString FVillageTextures::DataFolder()
{
	// In the project, or in the plugin that brought this code along (SliceKit).
	static const FString Found = []
	{
		const FString Own = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / TEXT("VillageData"));
		const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("SliceKit"));
		const FString Brought = Plugin.IsValid() ? FPaths::ConvertRelativePathToFull(Plugin->GetBaseDir() / TEXT("Data/VillageData")) : Own;
		return !FPaths::FileExists(Own / TEXT("textures.json")) && FPaths::FileExists(Brought / TEXT("textures.json")) ? Brought : Own;
	}();
	return Found;
}

TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> FVillageTextures::Load(FString& OutError)
{
	check(IsInGameThread());
	FString Text;
	TSharedPtr<FJsonObject> Root;
	if (!FFileHelper::LoadFileToString(Text, *(DataFolder() / TEXT("textures.json"))) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid()
		|| Root->GetStringField(TEXT("format")) != TEXT("Village/1"))
	{
		OutError = FString::Printf(TEXT("no textures.json in %s: write it with scripts/export_unreal_village.py"), *DataFolder());
		return nullptr;
	}
	TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> T = MakeShared<FVillageTextures, ESPMode::ThreadSafe>();
	T->Part = Root->GetIntegerField(TEXT("part")); T->Period = Root->GetIntegerField(TEXT("period")); T->Stride = Root->GetIntegerField(TEXT("stride"));
	T->NoiseCh = Root->GetIntegerField(TEXT("noiseCh")); T->NoiseStages = Root->GetIntegerField(TEXT("noiseStages"));
	T->Start = Root->GetIntegerField(TEXT("start")); T->Count = Root->GetIntegerField(TEXT("size"));
	T->ShiftU = Root->GetArrayField(TEXT("shift"))[0]->AsNumber(); T->ShiftV = Root->GetArrayField(TEXT("shift"))[1]->AsNumber();
	const auto Pairs = [&Root](const TCHAR* Name, TArray<FIntPoint>& Out)
	{
		for (const TSharedPtr<FJsonValue>& V : Root->GetArrayField(Name)) Out.Add(FIntPoint((int32)V->AsArray()[0]->AsNumber(), (int32)V->AsArray()[1]->AsNumber()));
	};
	Pairs(TEXT("coarse"), T->Coarse);
	Pairs(TEXT("stages"), T->Stages);
	for (const TSharedPtr<FJsonValue>& V : Root->GetArrayField(TEXT("materials")))
	{
		const TSharedPtr<FJsonObject>& O = V->AsObject();
		FMaterialDef M;
		M.Name = O->GetStringField(TEXT("name"));
		for (const TSharedPtr<FJsonValue>& C : O->GetArrayField(TEXT("code"))) M.Code.Add((float)C->AsNumber());
		const TArray<TSharedPtr<FJsonValue>>&U = O->GetArrayField(TEXT("units")), &S = O->GetArrayField(TEXT("strength")), &C = O->GetArrayField(TEXT("mean"));
		M.Across = (int32)U[0]->AsNumber(); M.Down = (int32)U[1]->AsNumber(); M.Bond = U[2]->AsNumber(); M.bUp = U[3]->AsNumber() > 0.5;
		M.Sx = S[0]->AsNumber(); M.Sy = S[1]->AsNumber();
		M.Relief = O->GetNumberField(TEXT("relief"));
		M.Mean = FLinearColor(FColor((uint8)(255 * C[0]->AsNumber()), (uint8)(255 * C[1]->AsNumber()), (uint8)(255 * C[2]->AsNumber())));
		T->EmbedDim = M.Code.Num();
		T->Materials.Add(MoveTemp(M));
	}
	T->Stamp = FCrc::StrCrc32(*Text);
	T->ReadPhotos();
	T->Model = LoadOnnx(DataFolder() / TEXT("textures.onnx"), OutError, &T->Stamp);
	// With one pool for all, each run of a network takes the pool's cores, however few threads the village asks for.
	const UObject* Settings = FindObject<UObject>(nullptr, TEXT("/Script/NNERuntimeORT.Default__NNERuntimeORTSettings"));
	if (const FProperty* P = Settings ? Settings->GetClass()->FindPropertyByName(GIsEditor || !FPlatformProperties::RequiresCookedData() ? TEXT("EditorThreadingOptions") : TEXT("GameThreadingOptions")) : nullptr)
	{
		FString Threads;
		P->ExportText_InContainer(0, Threads, Settings, nullptr, nullptr, PPF_None);
		UE_LOG(LogVillage, Log, TEXT("The networks' threads: %s."), *Threads);
		if (Threads.Contains(TEXT("bUseGlobalThreadPool=True"))) UE_LOG(LogVillage, Warning, TEXT("All networks share one pool of threads, so making textures will slow the game. The README says which setting to change."));
	}
	if (!T->Model.IsValid()) return nullptr;
	return T;
}

void FVillageTextures::Rest()
{
	FScopeLock Hold(&Lock);
	Idle.Empty();
}

TSharedPtr<UE::NNE::IModelInstanceRunSync> FVillageTextures::Take()
{
	{
		FScopeLock Hold(&Lock);
		if (Idle.Num()) return Idle.Pop();
	}
	return Model->Start();
}
void FVillageTextures::GiveBack(TSharedPtr<UE::NNE::IModelInstanceRunSync> Runner)
{
	FScopeLock Hold(&Lock);
	Idle.Add(MoveTemp(Runner));
}

// ---- The network's inputs, as src/texsynth/tile.py makes them -----------------------------------------------------------

void FVillageTextures::White(uint64 Seed, int32 X0, int32 Y0, int32 N, int32 Channels, int32 Level, int32 Cells, float* Out) const
{
	const uint64 B = Base(Seed, Level);
	TArray<uint64> Hx, Hy;
	Hx.SetNumUninitialized(N); Hy.SetNumUninitialized(N);
	for (int32 I = 0; I < N; ++I)
	{
		Hx[I] = Mix(B ^ Mix((uint64)Wrap(X0 + I, Cells) * Golden + Cx)) * Cx;
		Hy[I] = Mix(B + Mix((uint64)Wrap(Y0 + I, Cells) * Golden + Cy));
	}
	for (int32 Y = 0; Y < N; ++Y)
		for (int32 X = 0; X < N; ++X)
		{
			const uint64 Cell = Mix(Hy[Y] ^ Hx[X]);
			for (int32 C = 0; C < Channels; ++C) Out[(C * N + Y) * N + X] = ToUnit(Mix(Cell + (uint64)(C + 1) * Golden));
		}
}

void FVillageTextures::CoarseField(uint64 Seed, int32 X0, int32 Y0, int32 N, int32 F, int32 Channels, int32 Level, int32 Cells, float* Out) const
{
	TArray<float> G;
	G.SetNumUninitialized(Channels * Cells * Cells);
	White(Seed, 0, 0, Cells, Channels, Level, Cells, G.GetData());
	TArray<float> S0, S1;
	TArray<int32> C0, C1;
	S0.SetNumUninitialized(N); S1.SetNumUninitialized(N); C0.SetNumUninitialized(N); C1.SetNumUninitialized(N);
	for (int32 I = 0; I < N; ++I)
	{
		const auto Fill = [&](int32 At, float& S, int32& C)
		{
			const int32 K = FloorDiv(At, F);
			const double T = (double)(At - K * F) / F;
			S = (float)(T * T * (3.0 - 2.0 * T));
			C = K;
		};
		Fill(X0 + I, S0[I], C0[I]);
		Fill(Y0 + I, S1[I], C1[I]);
	}
	for (int32 C = 0; C < Channels; ++C)
	{
		const float* P = G.GetData() + C * Cells * Cells;
		for (int32 Y = 0; Y < N; ++Y)
		{
			const float Sy = S1[Y], *R0 = P + Wrap(C1[Y], Cells) * Cells, *R1 = P + Wrap(C1[Y] + 1, Cells) * Cells;
			const float Ny = (1 - Sy) * (1 - Sy) + Sy * Sy;
			for (int32 X = 0; X < N; ++X)
			{
				const float Sx = S0[X];
				const int32 A = Wrap(C0[X], Cells), D = Wrap(C0[X] + 1, Cells);
				const float V = (1 - Sy) * ((1 - Sx) * R0[A] + Sx * R0[D]) + Sy * ((1 - Sx) * R1[A] + Sx * R1[D]);
				Out[(C * N + Y) * N + X] = V / FMath::Sqrt(((1 - Sx) * (1 - Sx) + Sx * Sx) * Ny);
			}
		}
	}
}

void FVillageTextures::Lattice(uint64 Seed, const FMaterialDef& M, int32 X0, int32 Y0, int32 N, int32 Step, float* Out) const
{
	constexpr int32 Channels = 10;
	FMemory::Memzero(Out, sizeof(float) * Channels * N * N);
	if (!M.Across && !M.Down) return;
	const uint64 B3 = Base(Seed, 903), B4 = Base(Seed, 904);
	const float Sa = (float)FMath::Max(M.Sx, M.Sy), Share = 1.0f / (Step * Step);
	const auto Features = [this](double R, int32 Units, float* F)
	{
		const double T = R - FMath::FloorToDouble(R), Near = FMath::Min(T, 1.0 - T);
		F[0] = (float)(2.0 * Near); F[1] = (float)(FMath::Min(Near * Period / Units, 12.0) / 12.0);
		F[2] = (float)FMath::Sin(2.0 * UE_DOUBLE_PI * T); F[3] = (float)FMath::Cos(2.0 * UE_DOUBLE_PI * T);
	};
	static const int32 OnX[4] = { 2, 4, 6, 7 }, OnY[4] = { 3, 5, 8, 9 };
	const int32 *ChU = M.bUp ? OnY : OnX, *ChV = M.bUp ? OnX : OnY;
	const float Su = (float)(M.bUp ? M.Sy : M.Sx), Sv = (float)(M.bUp ? M.Sx : M.Sy);
	// Rows run along x or y; the features across them are the same all along, so they are worked out once a line.
	const int32 Fine = N * Step;
	TArray<double> Along, Over;
	Along.SetNumUninitialized(Fine); Over.SetNumUninitialized(Fine);
	for (int32 I = 0; I < Fine; ++I)
	{
		Along[I] = (double)((M.bUp ? Y0 : X0) * Step + I) / Period;
		Over[I] = (double)((M.bUp ? X0 : Y0) * Step + I) / Period;
	}
	for (int32 J = 0; J < Fine; ++J)
	{
		const double Rv = Over[J] * M.Down + ShiftV, Row = M.Down ? FMath::FloorToDouble(Rv) : 0.0;
		const double Lag = Row * M.Bond - FMath::FloorToDouble(Row * M.Bond);
		const int64 Kr = M.Down ? Wrap((int32)Row, M.Down) : 0;
		const float RowValue = M.Down ? ToUnit(Key(B4, Kr)) * Sa : 0.0f;
		const uint64 HRow = Key(B3, Kr);
		float Fv[4] = { 0, 0, 0, 0 };
		if (M.Down) Features(Rv, M.Down, Fv);
		int32 Last = MIN_int32;
		float Value = 0.0f;
		for (int32 I = 0; I < Fine; ++I)
		{
			const double Ru = Along[I] * M.Across + ShiftU + Lag;
			const int32 Unit = M.Across ? (int32)FMath::FloorToDouble(Ru) : 0;
			if (Unit != Last) { Last = Unit; Value = ToUnit(Key(HRow, M.Across ? Wrap(Unit, M.Across) : 0)) * Sa; }
			const int32 At = M.bUp ? (I / Step) * N + J / Step : (J / Step) * N + I / Step;
			Out[At] += Value * Share;
			if (M.Down)
			{
				Out[N * N + At] += RowValue * Share;
				for (int32 K = 0; K < 4; ++K) Out[ChV[K] * N * N + At] += Fv[K] * Sv * Share;
			}
			if (M.Across)
			{
				float Fu[4];
				Features(Ru, M.Across, Fu);
				for (int32 K = 0; K < 4; ++K) Out[ChU[K] * N * N + At] += Fu[K] * Su * Share;
			}
		}
	}
}

bool FVillageTextures::MakePart(int32 Material, uint64 Seed, int32 X, int32 Y, TArray<float>& Out)
{
	const FMaterialDef& M = Materials[Material];
	const int32 N = Count, Cells = Period / Stride, X0 = X / Stride + Start, Y0 = Y / Stride + Start;
	TArray<TArray<float>> In;
	In.SetNum(2 + Stages.Num());
	int32 Channels = NoiseCh + 10;
	for (const FIntPoint& C : Coarse) Channels += C.Y;
	In[0].SetNumUninitialized(Channels * N * N);
	float* At = In[0].GetData();
	White(Seed, X0, Y0, N, NoiseCh, 0, Cells, At);
	At += NoiseCh * N * N;
	for (int32 L = 0; L < Coarse.Num(); ++L)
	{
		CoarseField(Seed, X0, Y0, N, Coarse[L].X, Coarse[L].Y, L + 1, Cells / Coarse[L].X, At);
		At += Coarse[L].Y * N * N;
	}
	Lattice(Seed, M, X0, Y0, N, Stride, At);
	In[1] = M.Code;
	for (int32 S = 1; S <= Stages.Num(); ++S)
	{
		// A later stage's window moves with the part: `Stages` holds it for the part at 0.
		const int32 Step = Stride >> S, K = Stages[S - 1].Y, A = Stages[S - 1].X + X / Step, B = Stages[S - 1].X + Y / Step;
		TArray<float>& T = In[1 + S];
		T.SetNumUninitialized((10 + NoiseStages) * K * K);
		Lattice(Seed, M, A, B, K, Step, T.GetData());
		White(Seed, A, B, K, NoiseStages, 600 + S, Period / Step, T.GetData() + 10 * K * K);
	}
	TSharedPtr<UE::NNE::IModelInstanceRunSync> Runner = Take();
	if (!Runner.IsValid()) return false;
	const TConstArrayView<UE::NNE::FTensorDesc> Descs = Runner->GetInputTensorDescs();
	TArray<UE::NNE::FTensorBindingCPU> InB, OutB;
	for (int32 I = 0; I < Descs.Num(); ++I)
	{
		const FString Name = Descs[I].GetName();
		TArray<float>& T = Name == TEXT("z") ? In[0] : Name == TEXT("code") ? In[1] : In[1 + FCString::Atoi(*Name.Mid(1))];
		InB.Add({ T.GetData(), (uint64)T.Num() * sizeof(float) });
	}
	Out.SetNumUninitialized(4 * Part * Part);
	OutB.Add({ Out.GetData(), (uint64)Out.Num() * sizeof(float) });
	const bool bOk = Runner->RunSync(InB, OutB) == UE::NNE::EResultStatus::Ok;
	GiveBack(Runner);
	return bOk;
}

bool FVillageTextures::Make(int32 Material, uint64 Seed, FVillageSlice& Out, const TAtomic<bool>* Stop, TAtomic<int32>* Parts)
{
	TArray<float> Maps, PartMaps;
	Maps.SetNumUninitialized(4 * Size * Size);
	if (const FPhoto* P = Photos.Find(Material))
	{
		Lay(*P, Seed * Golden + (uint64)P->Key, Maps);
		if (Parts) *Parts += PartsOfSlice();
		Pack(Maps, Materials[Material].Relief, Out);
		return true;
	}
	for (int32 Y = 0; Y < Size; Y += Part)
		for (int32 X = 0; X < Size; X += Part)
		{
			if ((Stop && Stop->Load()) || !MakePart(Material, Seed, X, Y, PartMaps)) return false;
			for (int32 C = 0; C < 4; ++C)
				for (int32 R = 0; R < Part; ++R)
					FMemory::Memcpy(&Maps[(C * Size + Y + R) * Size + X], &PartMaps[(C * Part + R) * Part], sizeof(float) * Part);
			if (Parts) ++*Parts;
		}
	Pack(Maps, Materials[Material].Relief, Out);
	return true;
}

// ---- Real stones, laid anew -------------------------------------------------------------------------------------------

void FVillageTextures::ReadPhotos()
{
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *(DataFolder() / TEXT("photos.bin")), FILEREAD_Silent)) return;      // then the network makes those too
	Stamp = FCrc::MemCrc32(Bytes.GetData(), Bytes.Num(), Stamp);
	int64 At = 0;
	const auto Read = [&](void* To, int64 N) { if (At + N > Bytes.Num()) return false; FMemory::Memcpy(To, Bytes.GetData() + At, N); At += N; return true; };
	uint32 Head[2];
	if (!Read(Head, 8) || Head[0] != 0x32485056) return;
	for (uint32 K = 0; K < Head[1]; ++K)
	{
		int32 Slice = 0, Units = 0;
		FPhoto P;
		if (!Read(&Slice, 4) || !Read(&P.Across, 4) || !Read(&P.Down, 4) || !Read(&P.Bond, 4) || !Read(&P.Side, 4) || !Read(&Units, 4) || !Read(&P.Key, 4) || !Read(&P.Vary, 4)) return;
		if (P.Across < 1 || P.Down < 1 || P.Side < 8 || P.Side > 4096 || Units < 1 || Units > 4096 || !Materials.IsValidIndex(Slice)) return;
		P.Units.SetNumUninitialized(Units); P.Tones.SetNumUninitialized(Units); P.Pixels.SetNumUninitialized(4 * P.Side * P.Side);
		if (!Read(P.Units.GetData(), 16ll * Units) || !Read(P.Tones.GetData(), 12ll * Units) || !Read(P.Pixels.GetData(), P.Pixels.Num())) return;
		Photos.Add(Slice, MoveTemp(P));
	}
}

/** Every place between the joints (the ones Joints::unitAt in VillageBreak.cpp breaks along) gets a stone of the photograph, picked
 *  by the seed: one that fits, or the left end of one and the right end of another of its colour, blended in the middle. */
void FVillageTextures::Lay(const FPhoto& P, uint64 Seed, TArray<float>& Maps) const
{
	const int32 Units = P.Units.Num(), N = P.Side;
	const float Cw0 = (float)Size / P.Across, Ch0 = (float)Size / P.Down, Soft = FMath::Max(3.0f, 0.07f * Ch0), Fade = 0.13f * Cw0;
	const auto Joint = [&](int32 One, int32 Row) { return (float)(One + P.Vary * village::jointShift(Wrap(One, P.Across), Row)); };
	const auto Level = [&](int32 Row) { return (float)(Row + village::LevelVary * P.Vary * village::jointShift(village::LevelJoint, Wrap(Row, P.Down))); };
	TArray<float> Sum;
	Sum.SetNumZeroed(Size * Size);
	FMemory::Memzero(Maps.GetData(), sizeof(float) * Maps.Num());
	TArray<int32> Laid, Free, Fit;
	Laid.Init(INDEX_NONE, P.Across * P.Down);
	const auto Wide = [&](int32 I) { return P.Units[I].Z - P.Units[I].X; };
	const auto High = [&](int32 I) { return P.Units[I].W - P.Units[I].Y; };
	const auto Sample = [&](float X, float Y, float* Out)
	{
		const int32 X0 = FMath::FloorToInt(X), Y0 = FMath::FloorToInt(Y);
		const float Fx = X - X0, Fy = Y - Y0;
		const int32 Xa = Wrap(X0, N), Xb = Wrap(X0 + 1, N), Ya = Wrap(Y0, N) * N, Yb = Wrap(Y0 + 1, N) * N;
		const uint8 *A = &P.Pixels[4 * (Ya + Xa)], *B = &P.Pixels[4 * (Ya + Xb)], *C = &P.Pixels[4 * (Yb + Xa)], *D = &P.Pixels[4 * (Yb + Xb)];
		for (int32 K = 0; K < 4; ++K) Out[K] = ((A[K] * (1 - Fx) + B[K] * Fx) * (1 - Fy) + (C[K] * (1 - Fx) + D[K] * Fx) * Fy) / 255.0f;
	};
	for (int32 Row = 0; Row < P.Down; ++Row)
		for (int32 One = 0; One < P.Across; ++One)
		{
			uint64 State = Mix(Seed ^ Mix((uint64)(Row * 4096 + One) * Golden + Cx));
			const auto Next = [&State] { State = Mix(State + Golden); return (float)(State >> 40) / 16777216.0f; };
			const auto Pick = [&](const TArray<int32>& From) { return From[FMath::Min((int32)(Next() * From.Num()), From.Num() - 1)]; };
			const float Begin = Joint(One, Row), Foot = Level(Row), Cw = (Joint(One + 1, Row) - Begin) * Cw0, Ch = (Level(Row + 1) - Foot) * Ch0;
			const float X0 = (float)(Begin - ShiftU - FMath::Frac((double)Row * P.Bond)) * Cw0, Y0 = (float)(Foot - ShiftV) * Ch0;
			// None that lies close by already.
			const auto Near = [&](int32 I)
			{
				for (int32 D = 1; D <= 4; ++D) if (One >= D && Laid[Row * P.Across + One - D] == I) return true;
				for (int32 D = -1; D <= 1; ++D) if (Row && Laid[(Row - 1) * P.Across + Wrap(One + D, P.Across)] == I) return true;
				return false;
			};
			Free.Reset(); Fit.Reset();
			for (int32 I = 0; I < Units; ++I) if (!Near(I)) Free.Add(I);
			if (!Free.Num()) for (int32 I = 0; I < Units; ++I) Free.Add(I);
			for (const int32 I : Free) if (const float A = Wide(I) / High(I) * Ch / Cw; A > 0.74f && A < 1.36f) Fit.Add(I);
			const float Mid = (0.38f + 0.24f * Next()) * Cw;
			int32 A = 0, B = 0;
			if (Fit.Num() && (Fit.Num() >= 6 || Next() < 0.5f)) A = B = Pick(Fit);
			else
			{
				Fit.Reset();
				for (const int32 I : Free) if (Wide(I) / High(I) * Ch >= Mid + Fade) Fit.Add(I);
				A = Pick(Fit.Num() ? Fit : Free);
				Fit.Reset();
				for (const int32 I : Free) if (I != A && Wide(I) / High(I) * Ch >= Cw - Mid + Fade) Fit.Add(I);
				Fit.Sort([&](int32 S, int32 T) { return (P.Tones[S] - P.Tones[A]).SizeSquared() < (P.Tones[T] - P.Tones[A]).SizeSquared(); });
				if (Fit.Num() > 4) Fit.SetNum(4);
				B = Fit.Num() ? Pick(Fit) : A;
			}
			Laid[Row * P.Across + One] = A;
			const bool bFlip = A == B && Next() < 0.5f;
			const FVector4f &U = P.Units[A], &V = P.Units[B];
			const float Sy = High(A) / Ch, Ty = High(B) / Ch, Sx = A == B ? Wide(A) / Cw : FMath::Min(Sy, Wide(A) / (Mid + Fade)), Tx = FMath::Min(Ty, Wide(B) / (Cw - Mid + Fade));
			const auto Ramp = [Soft](float T, float L) { return FMath::Clamp((T + Soft) / (2 * Soft), 0.0f, 1.0f) * FMath::Clamp((L + Soft - T) / (2 * Soft), 0.0f, 1.0f); };
			for (int32 Y = FMath::FloorToInt(Y0 - Soft); Y < FMath::CeilToInt(Y0 + Ch + Soft); ++Y)
			{
				const float Gy = Y + 0.5f - Y0, Wy = Ramp(Gy, Ch);
				if (Wy <= 0.0f) continue;
				for (int32 X = FMath::FloorToInt(X0 - Soft); X < FMath::CeilToInt(X0 + Cw + Soft); ++X)
				{
					const float Gx = X + 0.5f - X0, W = Wy * Ramp(Gx, Cw);
					if (W <= 0.0f) continue;
					float S[4], T[4];
					float Turn = A == B ? 0.0f : FMath::SmoothStep(Mid - Fade, Mid + Fade, Gx);
					if (Turn < 1.0f) Sample(U.X + (bFlip ? Cw - Gx : Gx) * Sx, U.Y + Gy * Sy, S);
					if (Turn > 0.0f) Sample(V.Z - (Cw - Gx) * Tx, V.Y + Gy * Ty, T);
					const int32 At = Wrap(Y, Size) * Size + Wrap(X, Size);
					for (int32 C = 0; C < 4; ++C) Maps[C * Size * Size + At] += W * (Turn <= 0.0f ? S[C] : Turn >= 1.0f ? T[C] : FMath::Lerp(S[C], T[C], Turn));
					Sum[At] += W;
				}
			}
		}
	for (int32 C = 0; C < 4; ++C) for (int32 I = 0; I < Size * Size; ++I) Maps[C * Size * Size + I] /= FMath::Max(Sum[I], 1e-6f);
}

// ---- Packing for the graphics card ------------------------------------------------------------------------------------

namespace
{
	/** Sixteen numbers in 8 bytes: two ends and 3 bits each (BC4). */
	void PackOne(const uint8* V, uint8* Out)
	{
		uint8 Lo = 255, Hi = 0;
		for (int32 I = 0; I < 16; ++I) { Lo = FMath::Min(Lo, V[I]); Hi = FMath::Max(Hi, V[I]); }
		Out[0] = Hi; Out[1] = Lo;
		uint64 Bits = 0;
		if (Hi > Lo)
		{
			static const uint8 Order[8] = { 1, 7, 6, 5, 4, 3, 2, 0 };           // from low to high: which entry of the table
			const float K = 7.0f / (Hi - Lo);
			for (int32 I = 0; I < 16; ++I) Bits |= (uint64)Order[FMath::Clamp((int32)((V[I] - Lo) * K + 0.5f), 0, 7)] << (3 * I);
		}
		for (int32 I = 0; I < 6; ++I) Out[2 + I] = (uint8)(Bits >> (8 * I));
	}
	/** Sixteen colours in 8 bytes: two ends of a line through them and 2 bits each (BC1). */
	void PackColor(const uint8* Rgb, uint8* Out)
	{
		float Mean[3] = { 0, 0, 0 };
		for (int32 I = 0; I < 16; ++I) for (int32 C = 0; C < 3; ++C) Mean[C] += Rgb[3 * I + C] / 16.0f;
		float M[6] = { 0, 0, 0, 0, 0, 0 };
		for (int32 I = 0; I < 16; ++I)
		{
			const float R = Rgb[3 * I] - Mean[0], G = Rgb[3 * I + 1] - Mean[1], B = Rgb[3 * I + 2] - Mean[2];
			M[0] += R * R; M[1] += R * G; M[2] += R * B; M[3] += G * G; M[4] += G * B; M[5] += B * B;
		}
		float A[3] = { 0.6f, 0.7f, 0.4f };
		for (int32 K = 0; K < 4; ++K)
		{
			const float X = M[0] * A[0] + M[1] * A[1] + M[2] * A[2], Y = M[1] * A[0] + M[3] * A[1] + M[4] * A[2], Z = M[2] * A[0] + M[4] * A[1] + M[5] * A[2];
			const float L = FMath::Max3(FMath::Abs(X), FMath::Abs(Y), FMath::Abs(Z));
			if (L < 1e-3f) break;
			A[0] = X / L; A[1] = Y / L; A[2] = Z / L;
		}
		const float Len = FMath::Sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2]);
		for (float& C : A) C /= FMath::Max(Len, 1e-6f);
		float T[16], Lo = 1e9f, Hi = -1e9f;
		for (int32 I = 0; I < 16; ++I)
		{
			T[I] = (Rgb[3 * I] - Mean[0]) * A[0] + (Rgb[3 * I + 1] - Mean[1]) * A[1] + (Rgb[3 * I + 2] - Mean[2]) * A[2];
			Lo = FMath::Min(Lo, T[I]); Hi = FMath::Max(Hi, T[I]);
		}
		const float In = (Hi - Lo) / 16.0f;                                    // the ends a little inside, which errs less
		Lo += In; Hi -= In;
		const auto To565 = [&](float K)
		{
			const auto Q = [&](int32 C, float Steps) { return (uint32)FMath::Clamp((Mean[C] + A[C] * K) / 255.0f * Steps + 0.5f, 0.0f, Steps); };
			return (uint16)((Q(0, 31.0f) << 11) | (Q(1, 63.0f) << 5) | Q(2, 31.0f));
		};
		uint16 C0 = To565(Hi), C1 = To565(Lo);
		uint32 Bits = 0;
		if (C0 != C1)
		{
			const bool bSwap = C0 < C1;                                         // the first must be the larger
			if (bSwap) Swap(C0, C1);
			static const uint8 Order[4] = { 1, 3, 2, 0 };
			const float K = Hi > Lo ? 3.0f / (Hi - Lo) : 0.0f;
			for (int32 I = 0; I < 16; ++I)
			{
				int32 S = FMath::Clamp((int32)((T[I] - Lo) * K + 0.5f), 0, 3);
				if (bSwap) S = 3 - S;
				Bits |= (uint32)Order[S] << (2 * I);
			}
		}
		Out[0] = (uint8)C0; Out[1] = (uint8)(C0 >> 8); Out[2] = (uint8)C1; Out[3] = (uint8)(C1 >> 8);
		for (int32 I = 0; I < 4; ++I) Out[4 + I] = (uint8)(Bits >> (8 * I));
	}
}

void FVillageTextures::Pack(const TArray<float>& Maps, double Relief, FVillageSlice& Out)
{
	int32 S = Size;
	TArray<float> Rgbh, Next;                                                  // four numbers a pixel
	Rgbh.SetNumUninitialized(4 * S * S);
	for (int32 I = 0; I < S * S; ++I) for (int32 C = 0; C < 4; ++C) Rgbh[4 * I + C] = FMath::Clamp(Maps[C * S * S + I], 0.0f, 1.0f);
	Out.Color.SetNumUninitialized(BytesOfSlice());
	Out.Normal.SetNumUninitialized(BytesOfSlice());
	uint8 *Color = Out.Color.GetData(), *Normal = Out.Normal.GetData();
	float Slope = (float)Relief;
	for (int32 M = 0; M < NumMips; ++M)
	{
		const auto Height = [&](int32 X, int32 Y) { return Rgbh[4 * ((Y & (S - 1)) * S + (X & (S - 1))) + 3]; };
		for (int32 By = 0; By < S; By += 4)
			for (int32 Bx = 0; Bx < S; Bx += 4)
			{
				uint8 Rgb[48], H[16], Nx[16], Ny[16];
				for (int32 I = 0; I < 16; ++I)
				{
					const int32 X = Bx + (I & 3), Y = By + (I >> 2);
					const float* P = &Rgbh[4 * (Y * S + X)];
					for (int32 C = 0; C < 3; ++C) Rgb[3 * I + C] = (uint8)(P[C] * 255.0f + 0.5f);
					H[I] = (uint8)(P[3] * 255.0f + 0.5f);
					// The slope over three pixels each way, as a Sobel filter takes it.
					const float A = Height(X - 1, Y - 1), B = Height(X + 1, Y - 1), D = Height(X - 1, Y + 1), E = Height(X + 1, Y + 1);
					const float Gx = 0.125f * (B - A + E - D) + 0.25f * (Height(X + 1, Y) - Height(X - 1, Y));
					const float Gy = 0.125f * (D - A + E - B) + 0.25f * (Height(X, Y + 1) - Height(X, Y - 1));
					const float U = -Gx * Slope, V = -Gy * Slope, L = 1.0f / FMath::Sqrt(U * U + V * V + 1.0f);
					Nx[I] = (uint8)FMath::Clamp(U * L * 127.5f + 128.0f, 0.0f, 255.0f);
					Ny[I] = (uint8)FMath::Clamp(V * L * 127.5f + 128.0f, 0.0f, 255.0f);
				}
				PackOne(H, Color); PackColor(Rgb, Color + 8); Color += 16;
				PackOne(Nx, Normal); PackOne(Ny, Normal + 8); Normal += 16;
			}
		if (M + 1 == NumMips) break;
		Next.SetNumUninitialized(S * S);
		for (int32 Y = 0; Y < S / 2; ++Y)
			for (int32 X = 0; X < S / 2; ++X)
				for (int32 C = 0; C < 4; ++C)
				{
					const float* P = &Rgbh[4 * (2 * Y * S + 2 * X) + C];
					Next[4 * (Y * S / 2 + X) + C] = 0.25f * (P[0] + P[4] + P[4 * S] + P[4 * S + 4]);
				}
		Swap(Rgbh, Next);
		S /= 2;
		Slope *= 0.62f;                                                        // a slope over pixels twice as wide, a little kept for the distance
	}
}

// ---- Kept on disk -----------------------------------------------------------------------------------------------------

namespace
{
	constexpr uint32 KeptMark = 0x31544C56;                                    // "VLT1"
	FString KeptName(uint64 Seed) { return FString::Printf(TEXT("textures_%llu.bin"), Seed); }
}

bool FVillageTextures::ReadKept(uint64 Seed, TArray<FVillageSlice>& Out) const
{
	for (const FString& Folder : { FPaths::ProjectSavedDir() / TEXT("Village"), DataFolder() })
	{
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *(Folder / KeptName(Seed)), FILEREAD_Silent)) continue;
		const int32 One = BytesOfSlice();
		if (Bytes.Num() != 8 + 2 * NumSlices * One || *(const uint32*)Bytes.GetData() != KeptMark || ((const uint32*)Bytes.GetData())[1] != Stamp) continue;
		Out.SetNum(NumSlices);
		const uint8* P = Bytes.GetData() + 8;
		for (FVillageSlice& S : Out)
		{
			S.Color = TArray<uint8>(P, One); P += One;
			S.Normal = TArray<uint8>(P, One); P += One;
		}
		return true;
	}
	return false;
}

void FVillageTextures::Keep(uint64 Seed, const TArray<FVillageSlice>& Slices) const
{
	if (Slices.Num() != NumSlices) return;
	TArray<uint8> Bytes;
	Bytes.Reserve(8 + 2 * NumSlices * BytesOfSlice());
	const uint32 Head[2] = { KeptMark, Stamp };
	Bytes.Append((const uint8*)Head, 8);
	for (const FVillageSlice& S : Slices)
	{
		if (!S.IsValid()) return;
		Bytes.Append(S.Color);
		Bytes.Append(S.Normal);
	}
	FFileHelper::SaveArrayToFile(Bytes, *(FPaths::ProjectSavedDir() / TEXT("Village") / KeptName(Seed)));
}

UTexture2DArray* FVillageTextures::MakeArray(UObject* Outer, const TArray<FVillageSlice>& Slices, bool bNormals)
{
	UTexture2DArray* T = NewObject<UTexture2DArray>(Outer, NAME_None, RF_Transient);
	FTexturePlatformData* P = new FTexturePlatformData();
	P->SizeX = P->SizeY = Size;
	P->PixelFormat = bNormals ? PF_BC5 : PF_DXT5;
	P->SetNumSlices(NumSlices);
	int32 From = 0;
	for (int32 M = 0; M < NumMips; ++M)
	{
		const int32 S = Size >> M, One = FMath::Square(S / 4) * 16;
		FTexture2DMipMap* Mip = new FTexture2DMipMap(S, S, NumSlices);
		Mip->BulkData.Lock(LOCK_READ_WRITE);
		uint8* Data = (uint8*)Mip->BulkData.Realloc((int64)One * NumSlices);
		for (int32 K = 0; K < NumSlices; ++K)
		{
			const bool bHave = Slices.IsValidIndex(K) && Slices[K].IsValid();
			if (bHave) FMemory::Memcpy(Data + (int64)K * One, (bNormals ? Slices[K].Normal : Slices[K].Color).GetData() + From, One);
			else FMemory::Memset(Data + (int64)K * One, bNormals ? 128 : 110, One);
		}
		Mip->BulkData.Unlock();
		P->Mips.Add(Mip);
		From += One;
	}
	T->SetPlatformData(P);
	T->SRGB = !bNormals;
	T->NeverStream = true;
	T->Filter = TF_Default;
	T->AddressX = T->AddressY = TA_Wrap;
	T->UpdateResource();
	return T;
}

UTexture2D* FVillageTextures::MakeSingle(UObject* Outer, const FVillageSlice& Slice, bool bNormals)
{
	UTexture2D* T = NewObject<UTexture2D>(Outer, NAME_None, RF_Transient);
	FTexturePlatformData* P = new FTexturePlatformData();
	P->SizeX = P->SizeY = Size;
	P->PixelFormat = bNormals ? PF_BC5 : PF_DXT5;
	P->SetNumSlices(1);
	const uint8* From = (bNormals ? Slice.Normal : Slice.Color).GetData();
	for (int32 M = 0; M < NumMips; ++M)
	{
		const int32 S = Size >> M, One = FMath::Square(S / 4) * 16;
		FTexture2DMipMap* Mip = new FTexture2DMipMap(S, S, 1);
		Mip->BulkData.Lock(LOCK_READ_WRITE);
		FMemory::Memcpy(Mip->BulkData.Realloc(One), From, One);
		Mip->BulkData.Unlock();
		P->Mips.Add(Mip);
		From += One;
	}
	T->SetPlatformData(P);
	T->SRGB = !bNormals;
	if (bNormals) T->CompressionSettings = TC_Normalmap;
	T->NeverStream = true;
	T->AddressX = T->AddressY = TA_Wrap;
	T->UpdateResource();
	return T;
}

void FVillageTextures::Replace(UTexture2DArray* Array, int32 Slice, const FVillageSlice& New, bool bNormals)
{
	if (!Array || !Array->GetResource()) return;
	// A small texture with the new slice, then a copy on the graphics card: the rest of the array is left alone.
	UTexture2D* T = MakeSingle(GetTransientPackage(), New, bNormals);
	FTextureResource *Source = T->GetResource(), *Target = Array->GetResource();
	ENQUEUE_RENDER_COMMAND(ReplaceVillageSlice)([Source, Target, Slice](FRHICommandListImmediate& RHICmdList)
	{
		FRHITexture *A = Source ? Source->GetTextureRHI() : nullptr, *B = Target ? Target->GetTextureRHI() : nullptr;
		if (!A || !B) return;
		RHICmdList.Transition({ FRHITransitionInfo(A, ERHIAccess::SRVMask, ERHIAccess::CopySrc), FRHITransitionInfo(B, ERHIAccess::SRVMask, ERHIAccess::CopyDest) });
		FRHICopyTextureInfo Info;
		Info.DestSliceIndex = Slice;
		Info.NumMips = NumMips;
		RHICmdList.CopyTexture(A, B, Info);
		RHICmdList.Transition({ FRHITransitionInfo(A, ERHIAccess::CopySrc, ERHIAccess::SRVMask), FRHITransitionInfo(B, ERHIAccess::CopyDest, ERHIAccess::SRVMask) });
	});
	// Nothing waits for the copy: when the small texture is collected, its release is queued behind this command.
}

// ---- The network that breaks walls ------------------------------------------------------------------------------------

TSharedPtr<FVillagePanelNet, ESPMode::ThreadSafe> FVillagePanelNet::Load(FString& OutError)
{
	TSharedPtr<FVillagePanelNet, ESPMode::ThreadSafe> N = MakeShared<FVillagePanelNet, ESPMode::ThreadSafe>();
	N->Model = LoadOnnx(FVillageTextures::DataFolder() / TEXT("panel.onnx"), OutError);
	if (!N->Model.IsValid()) return nullptr;
	N->Runner = N->Model->Start();
	if (!N->Runner.IsValid()) { OutError = TEXT("panel.onnx could not be started"); return nullptr; }
	return N;
}

bool FVillagePanelNet::Run(const float* In, float* Out)
{
	using namespace village;
	FScopeLock Hold(&Lock);
	const UE::NNE::FTensorBindingCPU A{ const_cast<float*>(In), sizeof(float) * Channels * Patch * Patch }, B{ Out, sizeof(float) * 3 * Patch * Patch };
	return Runner->RunSync(MakeArrayView(&A, 1), MakeArrayView(&B, 1)) == UE::NNE::EResultStatus::Ok;
}

static FAutoConsoleCommand MakeTextures(TEXT("Village.MakeTextures"), TEXT("Make the textures of a seed now and keep them in Saved/Village: Village.MakeTextures 5"),
	FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args)
	{
		FString Error;
		const uint64 Seed = Args.Num() ? (uint64)FCString::Atoi64(*Args[0]) : 1;
		TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> T = FVillageTextures::Load(Error);
		if (!T.IsValid()) { UE_LOG(LogVillage, Error, TEXT("Village.MakeTextures: %s"), *Error); return; }
		const double Began = FPlatformTime::Seconds();
		TArray<FVillageSlice> Slices;
		Slices.SetNum(FVillageTextures::NumSlices);
		TAtomic<int32> Next{ 0 }, Made{ 0 };
		const int32 Threads = FMath::Clamp((int32)(FPlatformMemory::GetStats().AvailablePhysical / (700ull << 20)), 1, FMath::Min(6, FPlatformMisc::NumberOfCores()));
		ParallelFor(Threads, [&](int32) { for (int32 I; (I = Next++) < Slices.Num();) if (T->Make(I, Seed, Slices[I])) ++Made; }, EParallelForFlags::Unbalanced);
		if (Made.Load() == Slices.Num()) T->Keep(Seed, Slices);
		UE_LOG(LogVillage, Display, TEXT("Village.MakeTextures: %d of %d textures of seed %llu in %.0f s"), Made.Load(), Slices.Num(), Seed, FPlatformTime::Seconds() - Began);
	}));

// ---- Village.SelfTest ---------------------------------------------------------------------------------------------------

static FAutoConsoleCommand SelfTest(TEXT("Village.SelfTest"), TEXT("Compare a part of a texture made here with the one PyTorch made (VillageData/selftest.bin)."),
	FConsoleCommandDelegate::CreateLambda([]
	{
		FString Error;
		TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> T = FVillageTextures::Load(Error);
		TArray<uint8> Want;
		if (!T.IsValid() || !FFileHelper::LoadFileToArray(Want, *(FVillageTextures::DataFolder() / TEXT("selftest.bin"))))
		{
			UE_LOG(LogVillage, Error, TEXT("Village.SelfTest: FAILED, %s"), T.IsValid() ? TEXT("no selftest.bin") : *Error);
			return;
		}
		const int64* Head = (const int64*)Want.GetData();
		TArray<float> Got;
		const double Began = FPlatformTime::Seconds();
		const bool bRan = T->MakePart((int32)Head[1], (uint64)Head[0], (int32)Head[2], (int32)Head[3], Got);
		const double Took = FPlatformTime::Seconds() - Began;
		const int32 Pixels = Got.Num() / 4;
		int32 Worst = 0, Off = 0;
		for (int32 I = 0; bRan && I < Pixels; ++I)
			for (int32 C = 0; C < 4; ++C)
			{
				const int32 D = FMath::Abs((int32)(FMath::Clamp(Got[C * Pixels + I], 0.0f, 1.0f) * 255.0f + 0.5f) - (int32)Want[32 + 4 * I + C]);
				Worst = FMath::Max(Worst, D);
				Off += D > 1;
			}
		UE_LOG(LogVillage, Log, TEXT("Village.SelfTest on the %s: %s, largest difference %d of 255, %d numbers off by more than 1, %d x %d pixels in %.2f s"),
			T->IsOnCard() ? TEXT("graphics card") : TEXT("processor"), bRan && Worst <= 1 ? TEXT("PASSED") : TEXT("FAILED"), Worst, Off, (int32)FMath::Sqrt((float)Pixels), (int32)FMath::Sqrt((float)Pixels), Took);
	}));
