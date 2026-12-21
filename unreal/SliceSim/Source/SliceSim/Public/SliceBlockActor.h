// A block of the sim in a level: loads the block and the networks from SliceData, keeps one dynamic mesh per
// piece, and cuts, strikes, chisels and deletes on request.  The networks run on a worker thread; the record
// changes on the game thread only.
#pragma once

#include "CoreMinimal.h"
#include "Async/Future.h"
#include "GameFramework/Actor.h"
#include "SliceCrackNet.h"
#include "SliceMesher.h"
#include "SliceSimCore.h"
#include "SliceBlockActor.generated.h"

class FSliceFractureNet;
class UDynamicMeshComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UVolumeTexture;

UENUM(BlueprintType)
enum class ESliceDemoTool : uint8 { Hammer, Chisel, Saw, Delete };

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FSliceStatusEvent, const FString&, Message);

UCLASS()
class SLICESIM_API ASliceBlockActor : public AActor
{
	GENERATED_BODY()

public:
	ASliceBlockActor();
	virtual ~ASliceBlockActor() override;

	/** marble, dark_rock or pine: a block of SliceData/cut/index.json. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") FString BlockName = TEXT("marble");
	/** Where export_unreal_sim.py put the data; empty for <Project>/SliceData. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") FString DataDirectory;
	/** A material with a volume texture parameter "Volume", sampled at (UV0.x, UV0.y, UV1.x). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") TObjectPtr<UMaterialInterface> VolumeMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.05")) double UnitsPerVoxel = 1.0;
	/** Size of a marching-cubes cell in voxels: 1 follows every height of a break, 2 is four times quicker. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.5")) double MeshCellVoxels = 2.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") int32 MaxTrianglesPerPiece = 60000;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.2", ClampMax = "3")) double Power = 1.5;
	/** How far the pieces stand apart, as the browser's slider (0..100). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0", ClampMax = "100")) double Open = 60.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bUseFractureNetwork = true;
	/** Leave chips lying where they came off; by default they fall away and are gone. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bKeepChips = false;
	/** Steps of the fracture network's polish; -1 for its own number, 0 for none (quicker on a slow CPU). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") int32 PolishSteps = -1;

	UPROPERTY(BlueprintAssignable, Category = "Slice") FSliceStatusEvent OnStatus;

	/** Use a tool where a ray in the world meets the block.  False when the ray misses or the sim is busy. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool UseTool(ESliceDemoTool Tool, FVector Origin, FVector Direction);
	/** The piece a ray meets first, or -1. */
	UFUNCTION(BlueprintCallable, Category = "Slice") int32 PickPiece(FVector Origin, FVector Direction);
	UFUNCTION(BlueprintCallable, Category = "Slice") void SawBiggest();
	UFUNCTION(BlueprintCallable, Category = "Slice") void UndoLast();
	UFUNCTION(BlueprintCallable, Category = "Slice") void ResetBlock();
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetOpen(double Amount);
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetHighlight(int32 Piece);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsBusy() const;
	UFUNCTION(BlueprintPure, Category = "Slice") FString GetStatus() const { return Status; }
	UFUNCTION(BlueprintPure, Category = "Slice") FVector GetBlockExtent() const;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaSeconds) override;

private:
	FSliceSim Sim;
	FSliceCrackNet Cracks;
	TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Fracture;
	UPROPERTY() TObjectPtr<UVolumeTexture> Volume;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> Material;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> PickedMaterial;
	UPROPERTY() TArray<TObjectPtr<UDynamicMeshComponent>> Meshes;   // by piece number
	TArray<FString> MeshKeys;
	FString Status;
	bool bReady = false;
	int32 Highlight = -1;

	TFuture<FSliceStrikeResult> PendingStrike;
	TFuture<TArray<FSlicePieceMesh>> PendingMeshes;
	TArray<FString> PendingKeys;
	bool bRemesh = false;
	FSliceOpRef Growing;

	bool LoadAll(FString& OutError);
	bool LoadBlock(const FString& Dir, FString& OutError);
	void MakeVolume();
	void Say(const FString& Message);
	void Remesh();
	void PlacePieces();
	FString KeyOf(const FSlicePiece& Piece) const;
	double Scale() const;   // Unreal units per block unit
	bool PieceRay(const FSlicePiece& Piece, const FVector& Origin, const FVector& Direction, FSliceHit& Out) const;
	bool BestHit(const FVector& Origin, const FVector& Direction, FSliceHit& Out);
};
