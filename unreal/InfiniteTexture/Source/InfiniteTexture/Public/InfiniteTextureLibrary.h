// Blueprint and C++ entry points: the model folders, the generated maps as textures, and the project settings.

#pragma once

#include "CoreMinimal.h"
#include "Engine/DeveloperSettings.h"
#include "Engine/TextureDefines.h"
#include "Kismet/BlueprintAsyncActionBase.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "Subsystems/EngineSubsystem.h"
#include "InfiniteTextureGenerator.h"
#include "InfiniteTextureLibrary.generated.h"

class UTexture2D;

/** Project Settings > Plugins > Infinite Texture. */
UCLASS(Config = Game, DefaultConfig, meta = (DisplayName = "Infinite Texture"))
class INFINITETEXTURE_API UInfiniteTextureSettings : public UDeveloperSettings
{
	GENERATED_BODY()

public:
	UInfiniteTextureSettings();
	virtual FName GetCategoryName() const override { return TEXT("Plugins"); }

	/** The model used when none is named: a folder under Content/InfiniteTexture/Models (or a full path).
	 *  Empty: the first folder there with a model.json. */
	UPROPERTY(Config, EditAnywhere, Category = "Infinite Texture")
	FString DefaultModel;

	/** The NNE runtime that runs the network. NNERuntimeORTCpu works everywhere; NNERuntimeORTDml uses the graphics
	 *  card on Windows. */
	UPROPERTY(Config, EditAnywhere, Category = "Infinite Texture")
	FString Runtime = TEXT("NNERuntimeORTCpu");
};

/** Loads each model folder once and shares it. */
UCLASS()
class INFINITETEXTURE_API UInfiniteTextureSubsystem : public UEngineSubsystem
{
	GENERATED_BODY()

public:
	static UInfiniteTextureSubsystem* Get();

	/** The generator for a model (see UInfiniteTextureSettings::DefaultModel for how it is found). Game thread. */
	TSharedPtr<InfiniteTexture::FGenerator, ESPMode::ThreadSafe> GetGenerator(const FString& Model, FString& OutError);

	/** The full folder a model name stands for, or empty if there is none. */
	static FString ResolveModelFolder(const FString& Model);

	/** Model folders found under Content/InfiniteTexture/Models. */
	static TArray<FString> FindModels();

	/** Forget loaded models (they are loaded again on next use, e.g. after a new export). */
	void Reset() { Generators.Reset(); }

	virtual void Deinitialize() override { Generators.Reset(); }

private:
	TMap<FString, TSharedPtr<InfiniteTexture::FGenerator, ESPMode::ThreadSafe>> Generators;
};

UCLASS()
class INFINITETEXTURE_API UInfiniteTextureLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** The textures a model can make. Model: a folder name under Content/InfiniteTexture/Models; empty = default. */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture")
	static TArray<FString> GetTextureNames(const FString& Model);

	/** Colour, normal and height textures of the region [X, X+Width) x [Y, Y+Height) of an endless texture, made
	 *  now (this waits for the network: about three seconds for 256 x 256 on a laptop without a graphics card of its own). Regions made separately join
	 *  without a seam. The textures are transient (not saved); bake assets with the editor's Infinite Texture
	 *  Baker. */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture", meta = (AdvancedDisplay = "Model"))
	static bool GenerateTextures(const FString& Texture, int64 X, int64 Y, int32 Width, int32 Height,
	                             UTexture2D*& BaseColor, UTexture2D*& Normal, UTexture2D*& HeightMap, FString& Error,
	                             const FString& Model = TEXT(""));

	/** Forget loaded models, so the next use reads the model folders again. */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture")
	static void ReloadModels();

	// C++ helpers: transient textures from generated maps. Mips are made by averaging 2 x 2 blocks.
	static UTexture2D* MakeColorTexture(const TArray<FColor>& Pixels, int32 W, int32 H, bool bSRGB, bool bNormalMap,
	                                    bool bMips, TextureAddress Address = TA_Wrap, FName Name = NAME_None);
	static UTexture2D* MakeHeightTexture(const TArray<uint16>& Pixels, int32 W, int32 H, bool bMips,
	                                     TextureAddress Address = TA_Wrap, FName Name = NAME_None);
};

DECLARE_DYNAMIC_MULTICAST_DELEGATE_FourParams(FInfiniteTextureGenerated, UTexture2D*, BaseColor, UTexture2D*, Normal,
                                               UTexture2D*, HeightMap, const FString&, Error);

/** GenerateTextures without stopping the game: the network runs on a worker thread. */
UCLASS()
class INFINITETEXTURE_API UInfiniteTextureGenerateAsync : public UBlueprintAsyncActionBase
{
	GENERATED_BODY()

public:
	UPROPERTY(BlueprintAssignable)
	FInfiniteTextureGenerated OnGenerated;

	UPROPERTY(BlueprintAssignable)
	FInfiniteTextureGenerated OnFailed;

	UFUNCTION(BlueprintCallable, Category = "Infinite Texture", meta = (BlueprintInternalUseOnly = "true", AdvancedDisplay = "Model",
	          DisplayName = "Generate Textures (Async)"))
	static UInfiniteTextureGenerateAsync* GenerateTexturesAsync(const FString& Texture, int64 X, int64 Y, int32 Width, int32 Height,
	                                                            const FString& Model = TEXT(""));

	virtual void Activate() override;

private:
	void Finish(InfiniteTexture::FMaps* Maps, const FString& Error);

	FString Texture, Model;
	int64 X = 0, Y = 0;
	int32 Width = 0, Height = 0;
};
