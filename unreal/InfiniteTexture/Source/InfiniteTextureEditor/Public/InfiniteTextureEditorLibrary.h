// Editor side: bake a region of an endless texture into saved texture assets (and a material instance), from the
// Tools > Infinite Texture Baker window, a Blueprint/Python call, or a commandlet that runs the self-test.

#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "InfiniteTextureEditorLibrary.generated.h"

class UTexture2D;
class UMaterialInstanceConstant;

/** What the baker window shows. */
UCLASS(Transient)
class INFINITETEXTUREEDITOR_API UInfiniteTextureBakeSettings : public UObject
{
	GENERATED_BODY()

public:
	/** The model: a folder under Content/InfiniteTexture/Models. Empty: the project's default model. */
	UPROPERTY(EditAnywhere, Category = "Source")
	FString Model;

	UPROPERTY(EditAnywhere, Category = "Source", meta = (GetOptions = "GetTextureOptions"))
	FString Texture = TEXT("marble");

	/** Top-left pixel of the region. Any place on the endless texture costs the same. */
	UPROPERTY(EditAnywhere, Category = "Region")
	int64 X = 1000000;

	UPROPERTY(EditAnywhere, Category = "Region")
	int64 Y = 0;

	UPROPERTY(EditAnywhere, Category = "Region", meta = (ClampMin = "16", ClampMax = "16384"))
	int32 Width = 2048;

	UPROPERTY(EditAnywhere, Category = "Region", meta = (ClampMin = "16", ClampMax = "16384"))
	int32 Height = 2048;

	/** Content folder for the assets. */
	UPROPERTY(EditAnywhere, Category = "Output", meta = (ContentDir))
	FDirectoryPath Folder;

	/** Asset names start with this (T_<name>_BaseColor, ...). Empty: the texture's name. */
	UPROPERTY(EditAnywhere, Category = "Output")
	FString Name;

	/** Also make a material instance of /Game/InfiniteTexture/M_InfiniteTextureTile with the baked textures. */
	UPROPERTY(EditAnywhere, Category = "Output")
	bool bMaterialInstance = true;

	UInfiniteTextureBakeSettings();

	UFUNCTION()
	TArray<FString> GetTextureOptions() const;
};

UCLASS()
class INFINITETEXTUREEDITOR_API UInfiniteTextureEditorLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Bakes the region [X, X+Width) x [Y, Y+Height) of a texture into saved assets in a content folder
	 *  (/Game/...): T_<Name>_BaseColor (sRGB), T_<Name>_Normal (normal map) and, for a model with height,
	 *  T_<Name>_Height (16-bit), plus MI_<Name> when asked. Existing assets of those names are replaced.
	 *  From Python: unreal.InfiniteTextureEditorLibrary.bake_textures(...). */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture|Editor", meta = (AdvancedDisplay = "Model"))
	static bool BakeTextures(const FString& Texture, int64 X, int64 Y, int32 Width, int32 Height, const FString& ContentFolder,
	                         const FString& Name, bool bMaterialInstance, TArray<UObject*>& Assets, FString& Error,
	                         const FString& Model = TEXT(""));

	/** Runs the self-test of the plugin's port against the Python reference stored with the model. */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture|Editor")
	static bool RunSelfTest(const FString& Model, TArray<FString>& Report);
};

/** UnrealEditor-Cmd <project> -run=InfiniteTextureSelfTest [-model=<folder>]: the self-test, headless. */
UCLASS()
class UInfiniteTextureSelfTestCommandlet : public UCommandlet
{
	GENERATED_BODY()

public:
	UInfiniteTextureSelfTestCommandlet();
	virtual int32 Main(const FString& Params) override;
};
