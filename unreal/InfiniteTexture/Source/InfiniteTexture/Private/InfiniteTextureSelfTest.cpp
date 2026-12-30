#include "InfiniteTextureSelfTest.h"

#include "Dom/JsonObject.h"
#include "InfiniteTextureGenerator.h"
#include "InfiniteTextureLibrary.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

DEFINE_LOG_CATEGORY_STATIC(LogInfiniteTextureTest, Log, All);

namespace InfiniteTexture
{
	namespace
	{
		struct FReport
		{
			TArray<FString>& Lines;
			bool bOk = true;

			void Add(bool bPass, const FString& Line)
			{
				bOk &= bPass;
				const FString Full = (bPass ? TEXT("  ok    ") : TEXT("  FAIL  ")) + Line;
				Lines.Add(Full);
				if (bPass) { UE_LOG(LogInfiniteTextureTest, Display, TEXT("%s"), *Full); }
				else { UE_LOG(LogInfiniteTextureTest, Error, TEXT("%s"), *Full); }
			}
		};

		/** A stored array: offset and count in selftest.bin. */
		template <typename T>
		bool Read(const TArray<uint8>& Bin, const TSharedPtr<FJsonObject>& Entry, TArray<T>& Out)
		{
			const int64 Offset = (int64)Entry->GetNumberField(TEXT("offset"));
			const int64 Count = (int64)Entry->GetNumberField(TEXT("count"));
			if (Offset < 0 || Offset + Count * (int64)sizeof(T) > Bin.Num()) return false;
			Out.SetNumUninitialized(Count);
			FMemory::Memcpy(Out.GetData(), Bin.GetData() + Offset, Count * sizeof(T));   // little endian, as written
			return true;
		}

		template <typename A, typename B>
		void Compare(const TArray<A>& Got, const TArray<B>& Want, double& OutMax, int64& OutDiffering)
		{
			OutMax = 0.0;
			OutDiffering = 0;
			for (int32 I = 0; I < FMath::Min(Got.Num(), Want.Num()); ++I)
			{
				const double D = FMath::Abs((double)Got[I] - (double)Want[I]);
				OutMax = FMath::Max(OutMax, D);
				OutDiffering += D != 0.0 ? 1 : 0;
			}
			if (Got.Num() != Want.Num()) OutMax = TNumericLimits<float>::Max();
		}

		void Flatten(const TArray<FColor>& C, TArray<uint8>& Out)
		{
			Out.Reset(C.Num() * 3);
			for (const FColor& P : C) { Out.Add(P.R); Out.Add(P.G); Out.Add(P.B); }
		}
	}

	bool RunSelfTest(const FString& Model, TArray<FString>& OutReport)
	{
		FReport R{ OutReport };
		FString Error;
		UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
		const TSharedPtr<FGenerator, ESPMode::ThreadSafe> G = Sub ? Sub->GetGenerator(Model, Error) : nullptr;
		if (!G.IsValid())
		{
			R.Add(false, TEXT("load the model: ") + Error);
			return false;
		}
		R.Lines.Add(TEXT("Infinite Texture self-test: ") + G->GetFolder());

		FString Json;
		TArray<uint8> Bin;
		TSharedPtr<FJsonObject> Root;
		if (!FFileHelper::LoadFileToString(Json, *(G->GetFolder() / TEXT("selftest.json"))) ||
		    !FFileHelper::LoadFileToArray(Bin, *(G->GetFolder() / TEXT("selftest.bin"))) ||
		    !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Root) || !Root.IsValid())
		{
			R.Add(false, TEXT("read selftest.json and selftest.bin (written by scripts/unreal/export_unreal_texture.py)"));
			return false;
		}

		for (const TSharedPtr<FJsonValue>& V : Root->GetArrayField(TEXT("cases")))
		{
			const TSharedPtr<FJsonObject> C = V->AsObject();
			const FString Name = C->GetStringField(TEXT("texture"));
			const FTextureDef* Tex = G->FindTexture(Name);
			if (!Tex)
			{
				R.Add(false, FString::Printf(TEXT("texture %s of the self-test is not in model.json"), *Name));
				continue;
			}
			const int64 X = (int64)C->GetNumberField(TEXT("x")), Y = (int64)C->GetNumberField(TEXT("y"));
			const int32 W = C->GetIntegerField(TEXT("w")), H = C->GetIntegerField(TEXT("h"));
			const TArray<TSharedPtr<FJsonValue>>& Grown = C->GetArrayField(TEXT("grown"));
			const int64 GX = (int64)Grown[0]->AsNumber(), GY = (int64)Grown[1]->AsNumber();
			const int32 GW = (int32)Grown[2]->AsNumber(), GH = (int32)Grown[3]->AsNumber();
			const FString Where = FString::Printf(TEXT("%s at (%lld, %lld)"), *Name, X, Y);

			// 1. The hashed inputs.
			TArray<TArray<float>> Ins;
			G->BuildInputs(Tex->Lattice, GX, GY, GW, GH, Ins);
			const TArray<TSharedPtr<FJsonValue>>& Stored = C->GetArrayField(TEXT("inputs"));
			for (int32 I = 0; I < Stored.Num() && I < Ins.Num(); ++I)
			{
				TArray<float> Want;
				double Max = 0.0;
				int64 Off = 0;
				const bool bRead = Read(Bin, Stored[I]->AsObject(), Want);
				Compare(Ins[I], Want, Max, Off);
				R.Add(bRead && Max <= 1e-5, FString::Printf(TEXT("%s: input %d (%d values) largest difference %.3g, %lld not bit-equal"),
				                                           *Where, I, Want.Num(), Max, Off));
			}
			if (Stored.Num() != Ins.Num()) R.Add(false, FString::Printf(TEXT("%s: %d inputs built, %d stored"), *Where, Ins.Num(), Stored.Num()));

			// 2. The network through NNE against PyTorch.
			TArray<float> Raw, WantRaw;
			if (!G->GenerateRaw(*Tex, GX, GY, GW, GH, Raw, Error))
			{
				R.Add(false, Where + TEXT(": run the network: ") + Error);
				continue;
			}
			double Max = 0.0;
			int64 Off = 0;
			Read(Bin, C->GetObjectField(TEXT("raw")), WantRaw);
			Compare(Raw, WantRaw, Max, Off);
			R.Add(Max <= 1e-4, FString::Printf(TEXT("%s: network output (%d values) largest difference from PyTorch %.3g"), *Where, WantRaw.Num(), Max));

			// 3. The final maps (OpenGL normals, as Python writes them). Values on a rounding boundary may land a step apart.
			FMaps Maps;
			if (!G->Generate(Name, X, Y, W, H, Maps, Error, true))
			{
				R.Add(false, Where + TEXT(": generate the maps: ") + Error);
				continue;
			}
			TArray<uint8> Got, Want8;
			Flatten(Maps.BaseColor, Got);
			Read(Bin, C->GetObjectField(TEXT("diffuse")), Want8);
			Compare(Got, Want8, Max, Off);
			R.Add(Max <= 1 && Off * 100 <= Want8.Num(), FString::Printf(TEXT("%s: colour, %lld of %d values a step off (largest %g)"), *Where, Off, Want8.Num(), Max));
			if (Maps.bHasHeight && C->HasField(TEXT("height")))
			{
				TArray<uint16> Want16;
				Read(Bin, C->GetObjectField(TEXT("height")), Want16);
				Compare(Maps.HeightMap, Want16, Max, Off);
				R.Add(Max <= 8, FString::Printf(TEXT("%s: height, largest difference %g of 65535"), *Where, Max));
				Flatten(Maps.Normal, Got);
				Read(Bin, C->GetObjectField(TEXT("normal")), Want8);
				Compare(Got, Want8, Max, Off);
				R.Add(Max <= 2 && Off * 100 <= Want8.Num(), FString::Printf(TEXT("%s: normals, %lld of %d values off (largest %g)"), *Where, Off, Want8.Num(), Max));
			}
		}

		// 4. Seams: two overlapping regions made separately agree exactly where they overlap, on every map.
		{
			const FString Name = G->GetTextures()[0].Name;
			const int64 X = -(1ll << 34) + 123, Y = (1ll << 30) - 77;
			auto Overlap = [](const FMaps& A, const FMaps& B, int32 DX, int32 DY, int32& OutMax8, int32& OutMax16)
			{
				int64 Off = 0;
				OutMax8 = OutMax16 = 0;
				for (int32 YY = DY; YY < A.Height; ++YY)
				{
					for (int32 XX = DX; XX < A.Width; ++XX)
					{
						const int32 IA = YY * A.Width + XX, IB = (YY - DY) * B.Width + (XX - DX);
						const FColor CA = A.BaseColor[IA], CB = B.BaseColor[IB], NA = A.Normal[IA], NB = B.Normal[IB];
						const int32 D8 = FMath::Max(FMath::Max3(FMath::Abs(CA.R - CB.R), FMath::Abs(CA.G - CB.G), FMath::Abs(CA.B - CB.B)),
						                            FMath::Max3(FMath::Abs(NA.R - NB.R), FMath::Abs(NA.G - NB.G), FMath::Abs(NA.B - NB.B)));
						const int32 D16 = FMath::Abs((int32)A.HeightMap[IA] - (int32)B.HeightMap[IB]);
						OutMax8 = FMath::Max(OutMax8, D8);
						OutMax16 = FMath::Max(OutMax16, D16);
						Off += (D8 || D16) ? 1 : 0;
					}
				}
				return Off;
			};
			FMaps A, B, B2;
			int32 Max8 = 0, Max16 = 0;
			// Regions of the same size (as the ground's tiles are) agree exactly where they overlap.
			const bool bA = G->Generate(Name, X, Y, 96, 80, A, Error);
			const bool bB = bA && G->Generate(Name, X + 37, Y + 29, 96, 80, B, Error);
			const int64 Off = bB ? Overlap(A, B, 37, 29, Max8, Max16) : -1;
			R.Add(bB && Off == 0, FString::Printf(TEXT("seams: overlapping regions of %s of the same size, %lld pixels differ"), *Name, Off));
			// Made in other pieces, the runtime may add up in another order: a value on a rounding boundary can then land
			// a step apart. Allowed: one 8-bit step, a few steps of 65535, on under one pixel in a hundred.
			const bool bB2 = bA && G->Generate(Name, X + 37, Y + 29, 96, 80, B2, Error, false, 40);
			const int64 Off2 = bB2 ? Overlap(A, B2, 37, 29, Max8, Max16) : -1;
			R.Add(bB2 && Max8 <= 1 && Max16 <= 8 && Off2 * 100 <= 59 * 51, FString::Printf(
				TEXT("seams: the same region made in 40-pixel pieces, %lld of %d pixels differ (largest %d of 255, %d of 65535)"),
				Off2, 59 * 51, Max8, Max16));

			// 5. Determinism far away: the same region twice.
			FMaps C1, C2;
			const int64 FX = (1ll << 42) + 5, FY = -(1ll << 41) - 3;
			const bool bC = G->Generate(Name, FX, FY, 48, 48, C1, Error) && G->Generate(Name, FX, FY, 48, 48, C2, Error);
			R.Add(bC && C1.BaseColor == C2.BaseColor && C1.Normal == C2.Normal && C1.HeightMap == C2.HeightMap,
			      FString::Printf(TEXT("determinism: a region at (%lld, %lld) made twice is identical"), FX, FY));
		}

		const FString Summary = R.bOk ? TEXT("Infinite Texture self-test passed") : TEXT("Infinite Texture self-test FAILED");
		R.Lines.Add(Summary);
		if (R.bOk) { UE_LOG(LogInfiniteTextureTest, Display, TEXT("%s"), *Summary); }
		else { UE_LOG(LogInfiniteTextureTest, Error, TEXT("%s"), *Summary); }
		return R.bOk;
	}
}
