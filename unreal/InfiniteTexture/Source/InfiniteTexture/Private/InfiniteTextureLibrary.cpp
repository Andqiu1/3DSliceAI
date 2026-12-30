#include "InfiniteTextureLibrary.h"

#include "Async/Async.h"
#include "Engine/Engine.h"
#include "Engine/Texture2D.h"
#include "HAL/FileManager.h"
#include "InfiniteTextureJobs.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"
#include "TextureResource.h"

using namespace InfiniteTexture;

static const TCHAR* ModelsDir = TEXT("InfiniteTexture/Models");

UInfiniteTextureSettings::UInfiniteTextureSettings()
{
	SectionName = TEXT("InfiniteTexture");
}

UInfiniteTextureSubsystem* UInfiniteTextureSubsystem::Get()
{
	return GEngine ? GEngine->GetEngineSubsystem<UInfiniteTextureSubsystem>() : nullptr;
}

TArray<FString> UInfiniteTextureSubsystem::FindModels()
{
	TArray<FString> Dirs, Out;
	const FString Root = FPaths::ProjectContentDir() / ModelsDir;
	IFileManager::Get().FindFiles(Dirs, *(Root / TEXT("*")), false, true);
	Dirs.Sort();
	for (const FString& D : Dirs)
	{
		if (FPaths::FileExists(Root / D / TEXT("model.json"))) Out.Add(D);
	}
	return Out;
}

FString UInfiniteTextureSubsystem::ResolveModelFolder(const FString& InModel)
{
	FString Model = InModel.IsEmpty() ? GetDefault<UInfiniteTextureSettings>()->DefaultModel : InModel;
	if (Model.IsEmpty())
	{
		const TArray<FString> Found = FindModels();
		if (Found.Num() == 0) return FString();
		Model = Found[0];
	}
	const FString Folder = FPaths::IsRelative(Model) ? FPaths::ProjectContentDir() / ModelsDir / Model : Model;
	return FPaths::FileExists(Folder / TEXT("model.json")) ? FPaths::ConvertRelativePathToFull(Folder) : FString();
}

TSharedPtr<FGenerator, ESPMode::ThreadSafe> UInfiniteTextureSubsystem::GetGenerator(const FString& Model, FString& OutError)
{
	check(IsInGameThread());
	const FString Folder = ResolveModelFolder(Model);
	if (Folder.IsEmpty())
	{
		OutError = Model.IsEmpty()
			? FString::Printf(TEXT("no model in %s: run scripts/unreal/export_unreal_texture.py --project <this project>"), *(FPaths::ProjectContentDir() / ModelsDir))
			: FString::Printf(TEXT("no model called %s (looked for %s/model.json)"), *Model, *(FPaths::ProjectContentDir() / ModelsDir / Model));
		return nullptr;
	}
	const FString Runtime = GetDefault<UInfiniteTextureSettings>()->Runtime;
	const FString Key = Folder + TEXT("|") + Runtime;
	if (const TSharedPtr<FGenerator, ESPMode::ThreadSafe>* Found = Generators.Find(Key)) return *Found;
	TSharedPtr<FGenerator, ESPMode::ThreadSafe> G = FGenerator::Load(Folder, Runtime, OutError);
	if (G.IsValid()) Generators.Add(Key, G);
	return G;
}

namespace
{
	/** Fills the mip chain of a transient texture: mip 0 from Pixels, each next mip the mean of 2 x 2 texels. */
	template <typename T, typename FAverage>
	void FillMips(UTexture2D* Tex, TArray<T> Level, int32 W, int32 H, bool bMips, FAverage Average)
	{
		FTexturePlatformData* PD = Tex->GetPlatformData();
		{
			FTexture2DMipMap& M0 = PD->Mips[0];
			void* D = M0.BulkData.Lock(LOCK_READ_WRITE);
			FMemory::Memcpy(D, Level.GetData(), Level.Num() * sizeof(T));
			M0.BulkData.Unlock();
		}
		while (bMips && (W > 1 || H > 1))
		{
			const int32 NW = FMath::Max(1, W / 2), NH = FMath::Max(1, H / 2);
			TArray<T> Next;
			Next.SetNumUninitialized(NW * NH);
			for (int32 Y = 0; Y < NH; ++Y)
			{
				const int32 Y0 = FMath::Min(2 * Y, H - 1), Y1 = FMath::Min(2 * Y + 1, H - 1);
				for (int32 X = 0; X < NW; ++X)
				{
					const int32 X0 = FMath::Min(2 * X, W - 1), X1 = FMath::Min(2 * X + 1, W - 1);
					Next[Y * NW + X] = Average(Level[Y0 * W + X0], Level[Y0 * W + X1], Level[Y1 * W + X0], Level[Y1 * W + X1]);
				}
			}
			FTexture2DMipMap* M = new FTexture2DMipMap(NW, NH, 1);
			PD->Mips.Add(M);
			M->BulkData.Lock(LOCK_READ_WRITE);
			void* D = M->BulkData.Realloc(Next.Num() * sizeof(T));
			FMemory::Memcpy(D, Next.GetData(), Next.Num() * sizeof(T));
			M->BulkData.Unlock();
			Level = MoveTemp(Next);
			W = NW;
			H = NH;
		}
	}

	FColor AverageColor(const FColor& A, const FColor& B, const FColor& C, const FColor& D)
	{
		return FColor((uint8)((A.R + B.R + C.R + D.R + 2) / 4), (uint8)((A.G + B.G + C.G + D.G + 2) / 4),
		              (uint8)((A.B + B.B + C.B + D.B + 2) / 4), (uint8)((A.A + B.A + C.A + D.A + 2) / 4));
	}

	FColor AverageNormal(const FColor& A, const FColor& B, const FColor& C, const FColor& D)
	{
		FVector3f N(0.0f);
		for (const FColor* P : { &A, &B, &C, &D }) N += FVector3f(P->R, P->G, P->B) / 127.5f - FVector3f(1.0f);
		N = N.GetSafeNormal(UE_SMALL_NUMBER, FVector3f(0, 0, 1));
		auto Enc = [](float V) { return (uint8)FMath::Clamp(FMath::FloorToInt32((V * 0.5f + 0.5f) * 255.0f + 0.5f), 0, 255); };
		return FColor(Enc(N.X), Enc(N.Y), Enc(N.Z), 255);
	}
}

UTexture2D* UInfiniteTextureLibrary::MakeColorTexture(const TArray<FColor>& Pixels, int32 W, int32 H, bool bSRGB, bool bNormalMap,
                                                      bool bMips, TextureAddress Address, FName Name)
{
	check(IsInGameThread());
	if (W <= 0 || H <= 0 || Pixels.Num() != W * H) return nullptr;
	UTexture2D* Tex = UTexture2D::CreateTransient(W, H, PF_B8G8R8A8, Name);
	if (!Tex) return nullptr;
	Tex->SRGB = bSRGB && !bNormalMap;
	Tex->CompressionSettings = bNormalMap ? TC_Normalmap : TC_Default;
	Tex->AddressX = Address;
	Tex->AddressY = Address;
	Tex->NeverStream = true;
	FillMips(Tex, Pixels, W, H, bMips, bNormalMap ? &AverageNormal : &AverageColor);
	Tex->UpdateResource();
	return Tex;
}

UTexture2D* UInfiniteTextureLibrary::MakeHeightTexture(const TArray<uint16>& Pixels, int32 W, int32 H, bool bMips,
                                                       TextureAddress Address, FName Name)
{
	check(IsInGameThread());
	if (W <= 0 || H <= 0 || Pixels.Num() != W * H) return nullptr;
	UTexture2D* Tex = UTexture2D::CreateTransient(W, H, PF_G16, Name);
	if (!Tex) return nullptr;
	Tex->SRGB = false;
	Tex->CompressionSettings = TC_Grayscale;
	Tex->AddressX = Address;
	Tex->AddressY = Address;
	Tex->NeverStream = true;
	FillMips(Tex, Pixels, W, H, bMips, [](uint16 A, uint16 B, uint16 C, uint16 D) { return (uint16)(((uint32)A + B + C + D + 2) / 4); });
	Tex->UpdateResource();
	return Tex;
}

TArray<FString> UInfiniteTextureLibrary::GetTextureNames(const FString& Model)
{
	FString Error;
	UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
	const TSharedPtr<FGenerator, ESPMode::ThreadSafe> G = Sub ? Sub->GetGenerator(Model, Error) : nullptr;
	return G.IsValid() ? G->GetTextureNames() : TArray<FString>();
}

void UInfiniteTextureLibrary::ReloadModels()
{
	if (UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get()) Sub->Reset();
}

bool UInfiniteTextureLibrary::GenerateTextures(const FString& Texture, int64 X, int64 Y, int32 Width, int32 Height,
                                               UTexture2D*& BaseColor, UTexture2D*& Normal, UTexture2D*& HeightMap, FString& Error,
                                               const FString& Model)
{
	BaseColor = Normal = HeightMap = nullptr;
	UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
	const TSharedPtr<FGenerator, ESPMode::ThreadSafe> G = Sub ? Sub->GetGenerator(Model, Error) : nullptr;
	if (!G.IsValid()) return false;
	FMaps Maps;
	if (!G->Generate(Texture, X, Y, Width, Height, Maps, Error)) return false;
	BaseColor = MakeColorTexture(Maps.BaseColor, Width, Height, true, false, true);
	Normal = MakeColorTexture(Maps.Normal, Width, Height, false, true, true);
	HeightMap = Maps.bHasHeight ? MakeHeightTexture(Maps.HeightMap, Width, Height, true) : nullptr;
	return BaseColor != nullptr;
}

UInfiniteTextureGenerateAsync* UInfiniteTextureGenerateAsync::GenerateTexturesAsync(const FString& Texture, int64 X, int64 Y,
                                                                                   int32 Width, int32 Height, const FString& Model)
{
	UInfiniteTextureGenerateAsync* Action = NewObject<UInfiniteTextureGenerateAsync>();
	Action->Texture = Texture;
	Action->Model = Model;
	Action->X = X;
	Action->Y = Y;
	Action->Width = Width;
	Action->Height = Height;
	return Action;
}

void UInfiniteTextureGenerateAsync::Activate()
{
	FString Error;
	UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
	TSharedPtr<FGenerator, ESPMode::ThreadSafe> G = Sub ? Sub->GetGenerator(Model, Error) : nullptr;
	if (!G.IsValid())
	{
		Finish(nullptr, Error);
		return;
	}
	if (InfiniteTexture::bClosing) { SetReadyToDestroy(); return; }
	++InfiniteTexture::NumJobs;
	AddToRoot();   // kept alive until the worker is done, with or without a game instance (editor scripts)
	TWeakObjectPtr<UInfiniteTextureGenerateAsync> Self(this);
	Async(EAsyncExecution::ThreadPool, [G = G, Self, Texture = Texture, X = X, Y = Y, W = Width, H = Height]() mutable
	{
		ON_SCOPE_EXIT { G.Reset(); --InfiniteTexture::NumJobs; };          // in this order, as in InfiniteTextureGround.cpp
		if (InfiniteTexture::bClosing) return;
		TSharedPtr<FMaps> Maps = MakeShared<FMaps>();
		FString Err;
		const bool bOk = G->Generate(Texture, X, Y, W, H, *Maps, Err);
		AsyncTask(ENamedThreads::GameThread, [Self, Maps, Err, bOk]()
		{
			if (UInfiniteTextureGenerateAsync* Action = Self.Get())
			{
				Action->Finish(bOk ? Maps.Get() : nullptr, Err);
				Action->RemoveFromRoot();
			}
		});
	});
}

void UInfiniteTextureGenerateAsync::Finish(FMaps* Maps, const FString& Error)
{
	if (Maps)
	{
		UTexture2D* C = UInfiniteTextureLibrary::MakeColorTexture(Maps->BaseColor, Maps->Width, Maps->Height, true, false, true);
		UTexture2D* N = UInfiniteTextureLibrary::MakeColorTexture(Maps->Normal, Maps->Width, Maps->Height, false, true, true);
		UTexture2D* H = Maps->bHasHeight ? UInfiniteTextureLibrary::MakeHeightTexture(Maps->HeightMap, Maps->Width, Maps->Height, true) : nullptr;
		OnGenerated.Broadcast(C, N, H, FString());
	}
	else
	{
		OnFailed.Broadcast(nullptr, nullptr, nullptr, Error);
	}
	SetReadyToDestroy();
}
