#include "InfiniteTextureGenerator.h"

#include "Dom/JsonObject.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "NNE.h"
#include "NNEModelData.h"
#include "NNERuntimeCPU.h"
#include "NNERuntimeGPU.h"
#include "NNEStatus.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "UObject/StrongObjectPtr.h"

DEFINE_LOG_CATEGORY_STATIC(LogInfiniteTexture, Log, All);

namespace InfiniteTexture
{
	FGenerator::~FGenerator() = default;

	TSharedPtr<FGenerator, ESPMode::ThreadSafe> FGenerator::Load(const FString& InFolder, const FString& RuntimeName, FString& OutError)
	{
		check(IsInGameThread());
		TSharedPtr<FGenerator, ESPMode::ThreadSafe> G(new FGenerator());
		G->Folder = InFolder;
		FString Json;
		if (!FFileHelper::LoadFileToString(Json, *(InFolder / TEXT("model.json"))))
		{
			OutError = FString::Printf(TEXT("no model.json in %s: export one with scripts/unreal/export_unreal_texture.py"), *InFolder);
			return nullptr;
		}
		if (!G->ParseManifest(Json, OutError)) return nullptr;
		if (!G->LoadModel(InFolder / TEXT("model.onnx"), RuntimeName, OutError)) return nullptr;
		UE_LOG(LogInfiniteTexture, Log, TEXT("Loaded %s: %d textures, %d input channels, %d output channels, runtime %s"),
		       *InFolder, G->Textures.Num(), G->Noise.InChannels(), G->OutCh, *RuntimeName);
		return G;
	}

	bool FGenerator::ParseManifest(const FString& Json, FString& OutError)
	{
		TSharedPtr<FJsonObject> Root;
		if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Root) || !Root.IsValid())
		{
			OutError = TEXT("model.json is not valid JSON");
			return false;
		}
		FString Format;
		if (!Root->TryGetStringField(TEXT("format"), Format) || !Format.StartsWith(TEXT("InfiniteTexture/")))
		{
			OutError = TEXT("model.json was not written by scripts/unreal/export_unreal_texture.py");
			return false;
		}
		int64 Seed = 0;
		Root->TryGetNumberField(TEXT("seed"), Seed);
		Noise.Seed = (uint64)Seed;
		Noise.NoiseCh = Root->GetIntegerField(TEXT("noiseCh"));
		Noise.Stride = Root->GetIntegerField(TEXT("stride"));
		Noise.bPLattice = Root->GetBoolField(TEXT("plattice"));
		Noise.bPLatticeStages = Root->GetBoolField(TEXT("platticeStages"));
		Noise.NoiseStages = Root->GetIntegerField(TEXT("noiseStages"));
		for (const TSharedPtr<FJsonValue>& C : Root->GetArrayField(TEXT("coarse")))
		{
			const TArray<TSharedPtr<FJsonValue>>& FC = C->AsArray();
			Noise.Coarse.Add(FIntPoint((int32)FC[0]->AsNumber(), (int32)FC[1]->AsNumber()));
		}
		for (const TSharedPtr<FJsonValue>& O : Root->GetArrayField(TEXT("ops")))
		{
			const TArray<TSharedPtr<FJsonValue>>& Op = O->AsArray();
			Ops.Add(TPair<bool, int32>(Op[0]->AsString() == TEXT("up"), (int32)Op[1]->AsNumber()));
		}
		Stages = Root->GetIntegerField(TEXT("stages"));
		OutCh = Root->GetIntegerField(TEXT("outCh"));
		EmbedDim = Root->GetIntegerField(TEXT("embedDim"));
		for (const TSharedPtr<FJsonValue>& N : Root->GetArrayField(TEXT("inputs"))) InputNames.Add(N->AsString());

		if (Noise.InChannels() != Root->GetIntegerField(TEXT("inCh")) || Noise.StageChannels() != Root->GetIntegerField(TEXT("stageCh")))
		{
			OutError = TEXT("model.json asks for inputs this plugin does not build (a newer export script?)");
			return false;
		}
		if (InputNames.Num() != 2 + Stages || InputNames[0] != TEXT("z") || InputNames[1] != TEXT("code"))
		{
			OutError = TEXT("model.json lists unexpected network inputs");
			return false;
		}

		for (const TSharedPtr<FJsonValue>& V : Root->GetArrayField(TEXT("textures")))
		{
			const TSharedPtr<FJsonObject>& T = V->AsObject();
			FTextureDef Def;
			Def.Name = T->GetStringField(TEXT("name"));
			for (const TSharedPtr<FJsonValue>& X : T->GetArrayField(TEXT("code"))) Def.Code.Add((float)X->AsNumber());
			if (Def.Code.Num() != EmbedDim)
			{
				OutError = FString::Printf(TEXT("texture %s has a code of %d numbers, the model takes %d"), *Def.Name, Def.Code.Num(), EmbedDim);
				return false;
			}
			const TArray<TSharedPtr<FJsonValue>>* L = nullptr;
			if (T->TryGetArrayField(TEXT("lattice"), L) && L->Num() == 7)
			{
				Def.Lattice.Px = (int64)(*L)[0]->AsNumber();
				Def.Lattice.Py = (int64)(*L)[1]->AsNumber();
				Def.Lattice.Num = (int64)(*L)[2]->AsNumber();
				Def.Lattice.Den = FMath::Max<int64>(1, (int64)(*L)[3]->AsNumber());
				Def.Lattice.Vert = (int32)(*L)[4]->AsNumber();
				Def.Lattice.Sx = (*L)[5]->AsNumber();
				Def.Lattice.Sy = (*L)[6]->AsNumber();
			}
			T->TryGetNumberField(TEXT("strength"), Def.Strength);
			const TArray<TSharedPtr<FJsonValue>>* A = nullptr;
			const TArray<TSharedPtr<FJsonValue>>* B = nullptr;
			if (T->TryGetArrayField(TEXT("colorA"), A) && T->TryGetArrayField(TEXT("colorB"), B) && A->Num() == 3 && B->Num() == 3)
			{
				Def.bColorMatch = true;
				for (int32 I = 0; I < 3; ++I)
				{
					const TArray<TSharedPtr<FJsonValue>>& Row = (*A)[I]->AsArray();
					for (int32 J = 0; J < 3; ++J) Def.ColorA[I * 3 + J] = (float)Row[J]->AsNumber();
					Def.ColorB[I] = (float)(*B)[I]->AsNumber();
				}
			}
			Textures.Add(MoveTemp(Def));
		}
		if (Textures.Num() == 0)
		{
			OutError = TEXT("model.json has no textures");
			return false;
		}
		return true;
	}

	bool FGenerator::LoadModel(const FString& OnnxPath, const FString& RuntimeName, FString& OutError)
	{
		TArray<uint8> Bytes;
		if (!FFileHelper::LoadFileToArray(Bytes, *OnnxPath))
		{
			OutError = FString::Printf(TEXT("cannot read %s"), *OnnxPath);
			return false;
		}
		// The runtime keeps its own reference to the data, so the UObject is only needed while the model is made.
		TStrongObjectPtr<UNNEModelData> Data(NewObject<UNNEModelData>());
		Data->Init(TEXT("onnx"), TConstArrayView64<uint8>(Bytes.GetData(), Bytes.Num()));

		if (TWeakInterfacePtr<INNERuntimeCPU> Cpu = UE::NNE::GetRuntime<INNERuntimeCPU>(RuntimeName); Cpu.IsValid())
		{
			if (Cpu->CanCreateModelCPU(Data.Get()) == UE::NNE::EResultStatus::Ok) ModelCPU = Cpu->CreateModelCPU(Data.Get());
			if (ModelCPU.IsValid()) Instance = ModelCPU->CreateModelInstanceCPU();
		}
		else if (TWeakInterfacePtr<INNERuntimeGPU> Gpu = UE::NNE::GetRuntime<INNERuntimeGPU>(RuntimeName); Gpu.IsValid())
		{
			if (Gpu->CanCreateModelGPU(Data.Get()) == UE::NNE::EResultStatus::Ok) ModelGPU = Gpu->CreateModelGPU(Data.Get());
			if (ModelGPU.IsValid()) Instance = ModelGPU->CreateModelInstanceGPU();
		}
		else
		{
			OutError = FString::Printf(TEXT("no NNE runtime called %s with a CPU or GPU interface (runtimes here: %s); is the NNERuntimeORT plugin on?"),
			                           *RuntimeName, *FString::Join(UE::NNE::GetAllRuntimeNames(), TEXT(", ")));
			return false;
		}
		if (!Instance.IsValid())
		{
			OutError = FString::Printf(TEXT("%s could not make a model from %s"), *RuntimeName, *OnnxPath);
			return false;
		}

		// Bind by name where the runtime reports names, else in the export's order.
		const TConstArrayView<UE::NNE::FTensorDesc> Descs = Instance->GetInputTensorDescs();
		if (Descs.Num() != InputNames.Num())
		{
			OutError = FString::Printf(TEXT("the network has %d inputs, model.json lists %d"), Descs.Num(), InputNames.Num());
			return false;
		}
		Binding.SetNum(Descs.Num());
		for (int32 I = 0; I < Descs.Num(); ++I)
		{
			const int32 Named = InputNames.IndexOfByKey(Descs[I].GetName());
			Binding[I] = Named != INDEX_NONE ? Named : I;
		}
		return true;
	}

	const FTextureDef* FGenerator::FindTexture(const FString& Name) const
	{
		return Textures.FindByPredicate([&Name](const FTextureDef& T) { return T.Name == Name; });
	}

	TArray<FString> FGenerator::GetTextureNames() const
	{
		TArray<FString> Names;
		for (const FTextureDef& T : Textures) Names.Add(T.Name);
		return Names;
	}

	void FGenerator::InRange(int64& A, int64& B) const
	{
		for (int32 I = Ops.Num() - 1; I >= 0; --I)
		{
			if (Ops[I].Key) { A = Noise::FloorDiv(A, 2); B = -Noise::FloorDiv(-B, 2); }
			else { A -= Ops[I].Value; B += Ops[I].Value; }
		}
	}

	void FGenerator::OutRange(int64& A, int64& B) const
	{
		for (const TPair<bool, int32>& Op : Ops)
		{
			if (Op.Key) { A *= 2; B *= 2; }
			else { A += Op.Value; B -= Op.Value; }
		}
	}

	TArray<TPair<int64, int64>> FGenerator::StageWindows(int64 A, int64 B) const
	{
		TArray<TPair<int64, int64>> Out;
		for (int32 I = 0; I < Ops.Num(); ++I)
		{
			if (Ops[I].Key) { A *= 2; B *= 2; }
			else { A += Ops[I].Value; B -= Ops[I].Value; }
			if (I > 0 && Ops[I - 1].Key) Out.Add(TPair<int64, int64>(A, B));
		}
		return Out;
	}

	void FGenerator::BuildInputs(const FLattice& Lattice, int64 X0, int64 Y0, int32 W, int32 H, TArray<TArray<float>>& OutInputs) const
	{
		int64 AX0 = X0, AX1 = X0 + W, AY0 = Y0, AY1 = Y0 + H;
		InRange(AX0, AX1);
		InRange(AY0, AY1);
		OutInputs.SetNum(1 + Stages);
		Noise::BuildInput(Noise, AX0, AY0, (int32)(AX1 - AX0), (int32)(AY1 - AY0), Lattice, OutInputs[0]);
		const TArray<TPair<int64, int64>> WX = StageWindows(AX0, AX1), WY = StageWindows(AY0, AY1);
		for (int32 S = 1; S <= Stages; ++S)
		{
			const TPair<int64, int64>& X = WX[S - 1];
			const TPair<int64, int64>& Y = WY[S - 1];
			Noise::StageInput(Noise, S, X.Key, Y.Key, (int32)(X.Value - X.Key), (int32)(Y.Value - Y.Key), Lattice, OutInputs[S]);
		}
	}

	bool FGenerator::GenerateRaw(const FTextureDef& Tex, int64 X0, int64 Y0, int32 W, int32 H, TArray<float>& Out, FString& OutError) const
	{
		int64 AX0 = X0, AX1 = X0 + W, AY0 = Y0, AY1 = Y0 + H;
		InRange(AX0, AX1);
		InRange(AY0, AY1);
		TArray<TArray<float>> Ins;
		BuildInputs(Tex.Lattice, X0, Y0, W, H, Ins);

		// Shapes and data of every input, in model.json's order (z, code, s1, s2, ...).
		TArray<UE::NNE::FTensorShape> Shapes;
		TArray<UE::NNE::FTensorBindingCPU> Data;
		auto Add = [&](const float* P, int64 Count, std::initializer_list<uint32> Dims)
		{
			Shapes.Add(UE::NNE::FTensorShape::Make(TArray<uint32>(Dims)));
			Data.Add(UE::NNE::FTensorBindingCPU{ const_cast<float*>(P), (uint64)Count * sizeof(float) });
		};
		Add(Ins[0].GetData(), Ins[0].Num(), { 1u, (uint32)Noise.InChannels(), (uint32)(AY1 - AY0), (uint32)(AX1 - AX0) });
		Add(Tex.Code.GetData(), Tex.Code.Num(), { 1u, (uint32)EmbedDim });
		const TArray<TPair<int64, int64>> WX = StageWindows(AX0, AX1), WY = StageWindows(AY0, AY1);
		for (int32 S = 1; S <= Stages; ++S)
		{
			Add(Ins[S].GetData(), Ins[S].Num(), { 1u, (uint32)Noise.StageChannels(), (uint32)(WY[S - 1].Value - WY[S - 1].Key),
			                                      (uint32)(WX[S - 1].Value - WX[S - 1].Key) });
		}
		TArray<UE::NNE::FTensorShape> BoundShapes;
		TArray<UE::NNE::FTensorBindingCPU> BoundData;
		for (int32 I = 0; I < Binding.Num(); ++I)
		{
			BoundShapes.Add(Shapes[Binding[I]]);
			BoundData.Add(Data[Binding[I]]);
		}

		int64 OX0 = AX0, OX1 = AX1, OY0 = AY0, OY1 = AY1;
		OutRange(OX0, OX1);
		OutRange(OY0, OY1);
		const int64 OW = OX1 - OX0, OH = OY1 - OY0;
		check(OX0 <= X0 && X0 + W <= OX1 && OY0 <= Y0 && Y0 + H <= OY1);
		TArray<float> Full;
		Full.SetNumUninitialized(OutCh * OW * OH);
		const UE::NNE::FTensorBindingCPU OutBinding{ Full.GetData(), (uint64)Full.Num() * sizeof(float) };
		{
			FScopeLock Lock(&RunLock);
			if (Instance->SetInputTensorShapes(BoundShapes) != UE::NNE::EResultStatus::Ok)
			{
				OutError = TEXT("the network refused the input shapes");
				return false;
			}
			if (Instance->RunSync(BoundData, MakeArrayView(&OutBinding, 1)) != UE::NNE::EResultStatus::Ok)
			{
				OutError = TEXT("the network failed to run");
				return false;
			}
		}

		Out.SetNumUninitialized(OutCh * W * H);
		const int64 DX = X0 - OX0, DY = Y0 - OY0;
		for (int32 C = 0; C < OutCh; ++C)
		{
			for (int32 Y = 0; Y < H; ++Y)
			{
				FMemory::Memcpy(&Out[((int64)C * H + Y) * W], &Full[(C * OH + DY + Y) * OW + DX], sizeof(float) * W);
			}
		}
		return true;
	}

	bool FGenerator::Generate(const FString& Texture, int64 X0, int64 Y0, int32 W, int32 H, FMaps& Out, FString& OutError,
	                          bool bOpenGLNormals, int32 TilePixels) const
	{
		const FTextureDef* Tex = FindTexture(Texture);
		if (!Tex)
		{
			OutError = FString::Printf(TEXT("no texture called %s in %s (it has: %s)"), *Texture, *Folder,
			                           *FString::Join(GetTextureNames(), TEXT(", ")));
			return false;
		}
		if (W <= 0 || H <= 0)
		{
			OutError = TEXT("the region is empty");
			return false;
		}
		Out.Width = W;
		Out.Height = H;
		Out.bHasHeight = HasHeight();
		Out.BaseColor.SetNumUninitialized(W * H);
		Out.Normal.SetNumUninitialized(W * H);
		Out.HeightMap.SetNumUninitialized(W * H);
		TilePixels = FMath::Max(16, TilePixels);
		for (int32 TY = 0; TY < H; TY += TilePixels)
		{
			for (int32 TX = 0; TX < W; TX += TilePixels)
			{
				const int32 TW = FMath::Min(TilePixels, W - TX), TH = FMath::Min(TilePixels, H - TY);
				if (!GenerateTile(*Tex, X0 + TX, Y0 + TY, TW, TH, Out, TX, TY, bOpenGLNormals, OutError)) return false;
			}
		}
		return true;
	}

	bool FGenerator::GenerateTile(const FTextureDef& Tex, int64 X0, int64 Y0, int32 W, int32 H, FMaps& Out, int32 DX, int32 DY,
	                              bool bOpenGLNormals, FString& OutError) const
	{
		// With height the region grows by a pixel on every side: a normal is the slope across its neighbours.
		const int32 G = HasHeight() ? 1 : 0;
		const int32 GW = W + 2 * G, GH = H + 2 * G;
		TArray<float> Raw;
		if (!GenerateRaw(Tex, X0 - G, Y0 - G, GW, GH, Raw, OutError)) return false;
		const int64 Plane = (int64)GW * GH;
		const float* R = Raw.GetData();
		const float* Gc = R + Plane;
		const float* Bc = R + 2 * Plane;
		const float* Hc = HasHeight() ? R + 3 * Plane : nullptr;

		auto Quantize = [](float V) { return (uint8)FMath::FloorToInt32(FMath::Clamp(V, 0.0f, 1.0f) * 255.0f + 0.5f); };
		for (int32 Y = 0; Y < H; ++Y)
		{
			for (int32 X = 0; X < W; ++X)
			{
				const int64 I = (int64)(Y + G) * GW + (X + G);
				float Rgb[3] = { R[I], Gc[I], Bc[I] };
				if (Tex.bColorMatch)
				{
					const float* A = Tex.ColorA;
					const float In[3] = { Rgb[0], Rgb[1], Rgb[2] };
					for (int32 K = 0; K < 3; ++K)
					{
						Rgb[K] = FMath::Clamp(A[K * 3] * In[0] + A[K * 3 + 1] * In[1] + A[K * 3 + 2] * In[2] + Tex.ColorB[K], 0.0f, 1.0f);
					}
				}
				const int64 O = (int64)(DY + Y) * Out.Width + (DX + X);
				Out.BaseColor[O] = FColor(Quantize(Rgb[0]), Quantize(Rgb[1]), Quantize(Rgb[2]), 255);
				if (!Hc)
				{
					Out.Normal[O] = FColor(128, 128, 255, 255);
					Out.HeightMap[O] = 0;
					continue;
				}
				// maps.generate_maps: height to 16 bits, normals from the unclamped height (normals.normals_from_height).
				const double Hv = (double)Hc[I];
				Out.HeightMap[O] = (uint16)FMath::FloorToInt64(FMath::Clamp(Hv, 0.0, 1.0) * 65535.0 + 0.5);
				const double Right = ((double)Hc[I + 1] - (double)Hc[I - 1]) * 0.5;
				const double Up = ((double)Hc[I - GW] - (double)Hc[I + GW]) * 0.5;
				double Nx = -Tex.Strength * Right, Ny = -Tex.Strength * Up, Nz = 1.0;
				const double Len = FMath::Max(FMath::Sqrt(Nx * Nx + Ny * Ny + Nz * Nz), 1e-12);
				Nx /= Len; Ny /= Len; Nz /= Len;
				if (!bOpenGLNormals) Ny = -Ny;   // Unreal reads green as down the texture
				auto Enc = [](double V) { return (uint8)FMath::Clamp(FMath::FloorToInt64((V * 0.5 + 0.5) * 255.0 + 0.5), (int64)0, (int64)255); };
				Out.Normal[O] = FColor(Enc(Nx), Enc(Ny), Enc(Nz), 255);
			}
		}
		return true;
	}
}
