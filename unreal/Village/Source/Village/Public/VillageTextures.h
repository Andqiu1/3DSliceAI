// The village's 22 materials, made from its seed, and the network that breaks things.  The texture network makes 18 of them;
// the four others are real photographs of old walls and roofs, whose stones are laid anew for every seed (Lay).
//
// Every material is one tile of 1024 x 1024 pixels that repeats without a seam (src/texsynth/tile.py: the hashed noise
// and the joints repeat after 1024 pixels).  All of them sit in two texture arrays, colour with height (DXT5) and
// normals (BC5), so one material and one draw call do for a whole house.
//
// The networks run on the processor or on the graphics card (SetOnCard; NNERuntimeORT, with DirectML on the card).  They
// and their numbers lie in <project>/VillageData (scripts/export_unreal_village.py).  A seed's finished
// textures are kept there or in Saved/Village, so they are made only once.
#pragma once

#include "CoreMinimal.h"
#include "HAL/ThreadSafeBool.h"
#include "UObject/StrongObjectPtr.h"

class UTexture2DArray;
struct FVillageNetwork;
namespace UE::NNE { class IModelInstanceRunSync; }

VILLAGE_API DECLARE_LOG_CATEGORY_EXTERN(LogVillage, Log, All);

/** One finished material: its mips, packed as the graphics card reads them. */
struct FVillageSlice
{
	TArray<uint8> Color, Normal;           // all mips, one after the other
	bool IsValid() const { return Color.Num() > 0; }
};

class FVillageTextures : public TSharedFromThis<FVillageTextures, ESPMode::ThreadSafe>
{
public:
	static constexpr int32 Size = 1024, NumMips = 9, NumSlices = 22;    // down to 4 x 4, one block
	VILLAGE_API static int32 BytesOfSlice();
	VILLAGE_API static FString DataFolder();

	/** Where networks that are read from now on will run.  A card that cannot do it leaves them to the processor. */
	VILLAGE_API static void SetOnCard(bool bOnCard);
	/** True if there is a graphics card with memory of its own, which runs them faster than a processor does. */
	VILLAGE_API static bool IsCardBetter();
	VILLAGE_API bool IsOnCard() const;

	/** Reads the networks.  Null, with a reason, if they are not there. */
	VILLAGE_API static TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> Load(FString& OutError);

	/** Makes one material.  Any thread; several at once each take a runner of their own.  False if stopped or failed.
	 *  Parts, if given, counts up as each of its PartsOfSlice is made. */
	VILLAGE_API bool Make(int32 Material, uint64 Seed, FVillageSlice& Out, const TAtomic<bool>* Stop = nullptr, TAtomic<int32>* Parts = nullptr);
	int32 PartsOfSlice() const { return FMath::Square(Size / FMath::Max(1, Part)); }
	/** The four numbers a pixel (colour and height) of one part, for the self-test. */
	VILLAGE_API bool MakePart(int32 Material, uint64 Seed, int32 X, int32 Y, TArray<float>& Out);

	/** Textures of this seed that this model made earlier. */
	VILLAGE_API bool ReadKept(uint64 Seed, TArray<FVillageSlice>& Out) const;
	VILLAGE_API void Keep(uint64 Seed, const TArray<FVillageSlice>& Slices) const;
	/** Lets go of the memory the networks work in (half a gigabyte a thread). */
	VILLAGE_API void Rest();

	int32 NumMaterials() const { return Materials.Num(); }
	FLinearColor MeanColor(int32 Material) const { return Materials.IsValidIndex(Material) ? Materials[Material].Mean : FLinearColor::Gray; }

	/** The two arrays, with what the slices hold.  Game thread. */
	VILLAGE_API static UTexture2DArray* MakeArray(UObject* Outer, const TArray<FVillageSlice>& Slices, bool bNormals);
	/** Puts one slice into an array that is in use.  Game thread. */
	VILLAGE_API static void Replace(UTexture2DArray* Array, int32 Slice, const FVillageSlice& New, bool bNormals);
	/** One material as an ordinary texture that repeats: colour with height in its alpha, or normals.  Game thread. */
	VILLAGE_API static class UTexture2D* MakeSingle(UObject* Outer, const FVillageSlice& Slice, bool bNormals);

private:
	struct FMaterialDef
	{
		FString Name;
		TArray<float> Code;
		int32 Across = 0, Down = 0;
		double Bond = 0.0;
		bool bUp = false;
		double Sx = 0.0, Sy = 0.0, Relief = 10.0;
		FLinearColor Mean = FLinearColor::Gray;
	};
	TArray<FMaterialDef> Materials;
	/** A photograph of a wall, as large as it will be on the tile, and where its stones are, from joint to joint. */
	struct FPhoto
	{
		int32 Across = 1, Down = 1, Side = 0, Key = 0;      // Key: walls with the same one are laid alike, bare or mossy
		float Bond = 0.0f, Vary = 0.0f;        // how far each row is shifted, how much the stones differ in length
		TArray<FVector4f> Units;               // left, top, right, bottom
		TArray<FVector3f> Tones;               // the colour of each
		TArray<uint8> Pixels;                  // colour and height
	};
	TMap<int32, FPhoto> Photos;
	void ReadPhotos();
	void Lay(const FPhoto& P, uint64 Seed, TArray<float>& Maps) const;
	int32 Part = 512, Period = 1024, Stride = 4, NoiseCh = 16, NoiseStages = 8, Start = 0, Count = 0, EmbedDim = 0;
	double ShiftU = 0.37, ShiftV = 0.61;
	uint32 Stamp = 0;                          // tells which model made kept textures
	TArray<FIntPoint> Coarse, Stages;
	TSharedPtr<FVillageNetwork> Model;
	FCriticalSection Lock;
	TArray<TSharedPtr<UE::NNE::IModelInstanceRunSync>> Idle;
	TSharedPtr<UE::NNE::IModelInstanceRunSync> Take();
	void GiveBack(TSharedPtr<UE::NNE::IModelInstanceRunSync> Runner);

	void White(uint64 Seed, int32 X0, int32 Y0, int32 N, int32 Channels, int32 Level, int32 Cells, float* Out) const;
	void CoarseField(uint64 Seed, int32 X0, int32 Y0, int32 N, int32 F, int32 Channels, int32 Level, int32 Cells, float* Out) const;
	void Lattice(uint64 Seed, const FMaterialDef& M, int32 X0, int32 Y0, int32 N, int32 Step, float* Out) const;
	static void Pack(const TArray<float>& Maps, double Relief, FVillageSlice& Out);
};

/** The network that says where a blow cracks a wall (src/texsynth/panelnet.py). */
class VILLAGE_API FVillagePanelNet
{
public:
	static TSharedPtr<FVillagePanelNet, ESPMode::ThreadSafe> Load(FString& OutError);
	bool Run(const float* In, float* Out);
private:
	TSharedPtr<FVillageNetwork> Model;
	TSharedPtr<UE::NNE::IModelInstanceRunSync> Runner;
	FCriticalSection Lock;
};
