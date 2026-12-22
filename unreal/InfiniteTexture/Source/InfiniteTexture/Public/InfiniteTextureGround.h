// An endless ground: square tiles of generated texture around the camera, made on worker threads as it moves.
// Every tile is cut from the same endless texture, so neighbours join without a seam and a tile left behind and
// made again later looks exactly the same.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "InfiniteTextureGround.generated.h"

class UMaterialInstanceDynamic;
class UMaterialInterface;
class UProceduralMeshComponent;
class UTexture2D;

namespace InfiniteTexture { class FGenerator; struct FMaps; }

USTRUCT()
struct FInfiniteTextureTile
{
	GENERATED_BODY()

	UPROPERTY(Transient)
	TObjectPtr<UProceduralMeshComponent> Mesh = nullptr;

	UPROPERTY(Transient)
	TObjectPtr<UMaterialInstanceDynamic> Material = nullptr;

	UPROPERTY(Transient)
	TArray<TObjectPtr<UTexture2D>> Textures;

	bool bPending = false;
	bool bReady = false;
};

UCLASS(ClassGroup = Rendering, meta = (DisplayName = "Infinite Texture Ground"))
class INFINITETEXTURE_API AInfiniteTextureGround : public AActor
{
	GENERATED_BODY()

public:
	AInfiniteTextureGround();

	/** The model: a folder under Content/InfiniteTexture/Models. Empty: the project's default model. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture")
	FString Model;

	/** The texture to make, one of the model's (see model.json). */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture", meta = (GetOptions = "GetTextureOptions"))
	FString Texture = TEXT("marble");

	/** Side of each tile's textures in pixels; a power of two keeps the mips exact. One pixel on each edge overlaps
	 *  the neighbouring tile, so filtering crosses tile borders without a seam. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture", meta = (ClampMin = "32", ClampMax = "2048"))
	int32 TexturePixels = 256;

	/** World size of one tile (cm). Smaller tiles show the texture at a finer scale. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture", meta = (ClampMin = "1"))
	float TileSize = 400.0f;

	/** Tiles kept on each side of the one under the camera: (2 R + 1)^2 tiles in all. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture", meta = (ClampMin = "0", ClampMax = "16"))
	int32 ViewRadius = 3;

	/** The pixel of the endless texture at the actor's origin. Any value gives the same quality and cost. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture")
	int64 OriginX = 1000000;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture")
	int64 OriginY = 0;

	/** Material of the tiles, with texture parameters BaseColor, Normal and Height (unreal/setup_infinite_texture.py
	 *  makes one). */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture")
	TSoftObjectPtr<UMaterialInterface> TileMaterial;

	/** Tiles worked out at the same time. The network spreads each over several threads already. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture", meta = (ClampMin = "1", ClampMax = "8"))
	int32 MaxJobs = 2;

	/** Tiles collide (a flat floor), as soon as they appear and before their textures are in. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture")
	bool bCollision = true;

	/** Also make tiles around the editor's viewport camera when the level is not playing. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Infinite Texture")
	bool bGenerateInEditor = true;

	/** Drop every tile and make them again (after changing the model or a setting from a Blueprint). */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture")
	void Regenerate();

	/** Switch to another texture of the model. */
	UFUNCTION(BlueprintCallable, Category = "Infinite Texture")
	void SetTexture(const FString& NewTexture);

	/** Tiles whose textures are in, and tiles in all. */
	UFUNCTION(BlueprintPure, Category = "Infinite Texture")
	void GetProgress(int32& Ready, int32& Total) const;

	UFUNCTION()
	TArray<FString> GetTextureOptions() const;

	virtual void Tick(float DeltaSeconds) override;
	virtual bool ShouldTickIfViewportsOnly() const override { return bGenerateInEditor; }
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Destroyed() override;
#if WITH_EDITOR
	virtual void PostEditChangeProperty(FPropertyChangedEvent& Event) override;
#endif

private:
	struct FResult;
	struct FResultQueue;

	bool FocusPoint(FVector& Out) const;
	void ClearTiles();
	FInfiniteTextureTile& MakeTile(const FIntPoint& Key);
	void StartJob(const FIntPoint& Key, FInfiniteTextureTile& Tile);
	void TakeResults();
	int32 Stride() const { return FMath::Max(2, TexturePixels - 2); }

	UPROPERTY(Transient)
	TMap<FIntPoint, FInfiniteTextureTile> Tiles;

	UPROPERTY(Transient)
	TObjectPtr<UMaterialInterface> LoadedMaterial = nullptr;

	TSharedPtr<InfiniteTexture::FGenerator, ESPMode::ThreadSafe> Generator;
	TSharedPtr<FResultQueue, ESPMode::ThreadSafe> Results;
	uint32 Epoch = 0;
	int32 InFlight = 0;
	FString LastError;
};
