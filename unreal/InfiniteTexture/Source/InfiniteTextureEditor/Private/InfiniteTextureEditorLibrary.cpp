#include "InfiniteTextureEditorLibrary.h"

#include "AssetRegistry/AssetRegistryModule.h"
#include "Engine/Texture2D.h"
#include "FileHelpers.h"
#include "InfiniteTextureGenerator.h"
#include "InfiniteTextureLibrary.h"
#include "InfiniteTextureSelfTest.h"
#include "Materials/MaterialInstanceConstant.h"
#include "Misc/PackageName.h"
#include "Misc/ScopedSlowTask.h"
#include "UObject/Package.h"

#define LOCTEXT_NAMESPACE "InfiniteTextureEditor"

using namespace InfiniteTexture;

static const TCHAR* TileMaterialPath = TEXT("/Game/InfiniteTexture/M_InfiniteTextureTile.M_InfiniteTextureTile");

UInfiniteTextureBakeSettings::UInfiniteTextureBakeSettings()
{
	Folder.Path = TEXT("/Game/InfiniteTexture/Baked");
}

TArray<FString> UInfiniteTextureBakeSettings::GetTextureOptions() const
{
	return UInfiniteTextureLibrary::GetTextureNames(Model);
}

namespace
{
	/** The package and asset of that name, loaded if it is on disk; a new package otherwise. */
	template <typename T>
	T* FindOrMake(const FString& Folder, const FString& AssetName, UPackage*& OutPackage, bool& bOutNew, FString& OutError)
	{
		const FString PackageName = Folder / AssetName;
		OutPackage = FPackageName::DoesPackageExist(PackageName) ? LoadPackage(nullptr, *PackageName, LOAD_NoWarn | LOAD_Quiet) : nullptr;
		if (!OutPackage) OutPackage = CreatePackage(*PackageName);
		OutPackage->FullyLoad();
		UObject* Existing = StaticFindObject(UObject::StaticClass(), OutPackage, *AssetName);
		if (Existing && !Existing->IsA<T>())
		{
			OutError = FString::Printf(TEXT("%s already exists and is a %s"), *PackageName, *Existing->GetClass()->GetName());
			return nullptr;
		}
		bOutNew = Existing == nullptr;
		return Existing ? Cast<T>(Existing) : NewObject<T>(OutPackage, FName(*AssetName), RF_Public | RF_Standalone | RF_Transactional);
	}

	UTexture2D* SaveTexture(const FString& Folder, const FString& AssetName, int32 W, int32 H, ETextureSourceFormat Format,
	                        const uint8* Data, bool bSRGB, TextureCompressionSettings Compression, TArray<UPackage*>& Packages, FString& OutError)
	{
		UPackage* Package = nullptr;
		bool bNew = false;
		UTexture2D* Tex = FindOrMake<UTexture2D>(Folder, AssetName, Package, bNew, OutError);
		if (!Tex) return nullptr;
		Tex->PreEditChange(nullptr);
		Tex->Source.Init(W, H, 1, 1, Format, Data);
		Tex->SRGB = bSRGB;
		Tex->CompressionSettings = Compression;
		Tex->PostEditChange();
		if (bNew) FAssetRegistryModule::AssetCreated(Tex);
		Package->MarkPackageDirty();
		Packages.Add(Package);
		return Tex;
	}
}

bool UInfiniteTextureEditorLibrary::BakeTextures(const FString& Texture, int64 X, int64 Y, int32 Width, int32 Height, const FString& ContentFolder,
                                                 const FString& InName, bool bMaterialInstance, TArray<UObject*>& Assets, FString& Error,
                                                 const FString& Model)
{
	Assets.Reset();
	FString Folder = ContentFolder.IsEmpty() ? TEXT("/Game/InfiniteTexture/Baked") : ContentFolder;
	Folder.RemoveFromEnd(TEXT("/"));
	if (!FPackageName::IsValidLongPackageName(Folder / TEXT("X")))
	{
		Error = FString::Printf(TEXT("%s is not a content folder (it should start with /Game/)"), *Folder);
		return false;
	}
	if (Width <= 0 || Height <= 0 || (int64)Width * Height > 16384ll * 16384ll)
	{
		Error = TEXT("the region must be between 1 and 16384 pixels a side");
		return false;
	}
	UInfiniteTextureSubsystem* Sub = UInfiniteTextureSubsystem::Get();
	const TSharedPtr<FGenerator, ESPMode::ThreadSafe> G = Sub ? Sub->GetGenerator(Model, Error) : nullptr;
	if (!G.IsValid()) return false;
	if (!G->FindTexture(Texture))
	{
		Error = FString::Printf(TEXT("the model has no texture called %s"), *Texture);
		return false;
	}
	const FString Name = InName.IsEmpty() ? Texture : InName;

	// Strips of rows, so the editor can show progress; each strip is exact, so the result is the same as one shot.
	FMaps Maps;
	Maps.Width = Width;
	Maps.Height = Height;
	Maps.BaseColor.SetNumUninitialized(Width * Height);
	Maps.Normal.SetNumUninitialized(Width * Height);
	Maps.HeightMap.SetNumUninitialized(Width * Height);
	const int32 Strip = 512;
	FScopedSlowTask Task((float)FMath::DivideAndRoundUp(Height, Strip), FText::Format(LOCTEXT("Baking", "Generating {0}..."), FText::FromString(Texture)));
	Task.MakeDialog(true);
	for (int32 Row = 0; Row < Height; Row += Strip)
	{
		if (Task.ShouldCancel())
		{
			Error = TEXT("cancelled");
			return false;
		}
		Task.EnterProgressFrame(1.0f);
		const int32 H = FMath::Min(Strip, Height - Row);
		FMaps Part;
		if (!G->Generate(Texture, X, Y + Row, Width, H, Part, Error)) return false;
		FMemory::Memcpy(&Maps.BaseColor[Row * Width], Part.BaseColor.GetData(), Part.BaseColor.Num() * sizeof(FColor));
		FMemory::Memcpy(&Maps.Normal[Row * Width], Part.Normal.GetData(), Part.Normal.Num() * sizeof(FColor));
		FMemory::Memcpy(&Maps.HeightMap[Row * Width], Part.HeightMap.GetData(), Part.HeightMap.Num() * sizeof(uint16));
		Maps.bHasHeight = Part.bHasHeight;
	}

	TArray<UPackage*> Packages;
	UTexture2D* Color = SaveTexture(Folder, FString::Printf(TEXT("T_%s_BaseColor"), *Name), Width, Height, TSF_BGRA8,
	                                (const uint8*)Maps.BaseColor.GetData(), true, TC_Default, Packages, Error);
	UTexture2D* Normal = Color ? SaveTexture(Folder, FString::Printf(TEXT("T_%s_Normal"), *Name), Width, Height, TSF_BGRA8,
	                                         (const uint8*)Maps.Normal.GetData(), false, TC_Normalmap, Packages, Error) : nullptr;
	UTexture2D* HeightTex = nullptr;
	if (Normal && Maps.bHasHeight)
	{
		HeightTex = SaveTexture(Folder, FString::Printf(TEXT("T_%s_Height"), *Name), Width, Height, TSF_G16,
		                        (const uint8*)Maps.HeightMap.GetData(), false, TC_Grayscale, Packages, Error);
	}
	if (!Color || !Normal || (Maps.bHasHeight && !HeightTex)) return false;
	Assets.Add(Color);
	Assets.Add(Normal);
	if (HeightTex) Assets.Add(HeightTex);

	if (bMaterialInstance)
	{
		UMaterialInterface* Parent = LoadObject<UMaterialInterface>(nullptr, TileMaterialPath, nullptr, LOAD_NoWarn | LOAD_Quiet);
		if (!Parent)
		{
			Error = TEXT("textures saved; no material instance, because /Game/InfiniteTexture/M_InfiniteTextureTile is missing "
			             "(run unreal/setup_infinite_texture.py in the editor)");
		}
		else
		{
			UPackage* Package = nullptr;
			bool bNew = false;
			if (UMaterialInstanceConstant* MI = FindOrMake<UMaterialInstanceConstant>(Folder, TEXT("MI_") + Name, Package, bNew, Error))
			{
				MI->PreEditChange(nullptr);
				MI->SetParentEditorOnly(Parent);
				MI->SetTextureParameterValueEditorOnly(FMaterialParameterInfo(TEXT("BaseColor")), Color);
				MI->SetTextureParameterValueEditorOnly(FMaterialParameterInfo(TEXT("Normal")), Normal);
				if (HeightTex) MI->SetTextureParameterValueEditorOnly(FMaterialParameterInfo(TEXT("Height")), HeightTex);
				MI->PostEditChange();
				if (bNew) FAssetRegistryModule::AssetCreated(MI);
				Package->MarkPackageDirty();
				Packages.Add(Package);
				Assets.Add(MI);
			}
		}
	}
	if (!UEditorLoadingAndSavingUtils::SavePackages(Packages, false))
	{
		Error = TEXT("the assets were made but could not all be saved");
		return false;
	}
	return true;
}

bool UInfiniteTextureEditorLibrary::RunSelfTest(const FString& Model, TArray<FString>& Report)
{
	return InfiniteTexture::RunSelfTest(Model, Report);
}

UInfiniteTextureSelfTestCommandlet::UInfiniteTextureSelfTestCommandlet()
{
	IsClient = false;
	IsServer = false;
	IsEditor = true;
	LogToConsole = true;
}

int32 UInfiniteTextureSelfTestCommandlet::Main(const FString& Params)
{
	FString Model;
	FParse::Value(*Params, TEXT("model="), Model);
	TArray<FString> Report;
	return InfiniteTexture::RunSelfTest(Model, Report) ? 0 : 1;
}

#undef LOCTEXT_NAMESPACE
