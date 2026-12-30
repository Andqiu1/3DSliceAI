// The village's 22 materials, made from its seed, and the network that breaks things.  The texture network makes 12 of them;
// the ten others (all brick and stone walls, and the slates) are laid from five photographs, stone by stone, anew for every seed (Lay).
//
// Every material is one tile of 1024 x 1024 pixels that repeats without a seam (src/texsynth/tile.py: the hashed noise
// and the joints repeat after 1024 pixels).  All of them sit in two texture arrays, colour with height (DXT5) and
// normals (BC5), so one material and one draw call do for a whole house.
//
// The networks run on the processor or on the graphics card (SetOnCard; NNERuntimeORT, with DirectML on the card).  They
// and their numbers lie in <project>/VillageData (scripts/unreal/export_unreal_village.py).  A seed's finished
// textures are kept there or in Saved/Village, so they are made only once.
//
// The other kinds of places have stuffs of their own (concrete, carpet, sheet metal: village::Material after the village's
// 22), with a network of their own, town.onnx.  It need not be there: its stuffs then stay plain, and a village never
// asks for them.  Glass is made by code.  The arrays of such a place have a slice for each of them, after the village's, and what a seed
// needed of them is kept in a file of its own, so that a village's file is what it always was.
#pragma once

#include "CoreMinimal.h"
#include "HAL/ThreadSafeBool.h"
#include "UObject/StrongObjectPtr.h"
#include "VillagePlan.h"

class UTexture2DArray;
class FJsonObject;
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
	static constexpr int32 Size = 1024, NumMips = 9;    // down to 4 x 4, one block
	/** The arrays have a slice for every material.  The village's come first; only they are in textures_<seed>.bin. */
	static constexpr int32 NumSlices = village::NumMaterials, NumVillageSlices = village::NumVillageMaterials;
	VILLAGE_API static int32 BytesOfSlice();
	VILLAGE_API static FString DataFolder();

	/** Where networks that are read from now on will run.  A card that cannot do it leaves them to the processor. */
	VILLAGE_API static void SetOnCard(bool bOnCard);
	/** True if there is a graphics card with memory of its own, which runs them faster than a processor does. */
	VILLAGE_API static bool IsCardBetter();
	VILLAGE_API bool IsOnCard() const;

	/** Reads the networks.  Null, with a reason, if they are not there. */
	VILLAGE_API static TSharedPtr<FVillageTextures, ESPMode::ThreadSafe> Load(FString& OutError);

	/** Whether a material can be made here: the village's and glass always, the stuffs of the other kinds of places with their network. */
	VILLAGE_API bool CanMake(int32 Material) const;
	bool HasTown() const { return Town.IsValid(); }
	/** Makes one material.  Any thread; several at once each take a runner of their own.  False if stopped or failed.
	 *  Parts, if given, counts up as each of its PartsOfSlice is made. */
	VILLAGE_API bool Make(int32 Material, uint64 Seed, FVillageSlice& Out, const TAtomic<bool>* Stop = nullptr, TAtomic<int32>* Parts = nullptr);
	int32 PartsOfSlice() const { return FMath::Square(Size / FMath::Max(1, Part)); }
	/** The four numbers a pixel (colour and height) of one part, for the self-test. */
	VILLAGE_API bool MakePart(int32 Material, uint64 Seed, int32 X, int32 Y, TArray<float>& Out);

	/** Textures of this seed that this model made earlier: the village's, NumVillageSlices of them, all or none. */
	VILLAGE_API bool ReadKept(uint64 Seed, TArray<FVillageSlice>& Out) const;
	VILLAGE_API void Keep(uint64 Seed, const TArray<FVillageSlice>& Slices) const;
	/** The same for the slices after the village's, in a file of their own (town_<seed>.bin) that holds those that some place of this
	 *  seed needed.  Each is read into its place in Out, which becomes NumSlices long; how many there were.  KeepTown keeps all of
	 *  them that Slices holds, so give it what was read as well. */
	VILLAGE_API int32 ReadKeptTown(uint64 Seed, TArray<FVillageSlice>& Out) const;
	VILLAGE_API void KeepTown(uint64 Seed, const TArray<FVillageSlice>& Slices) const;
	/** Lets go of the memory the networks work in (half a gigabyte a thread). */
	VILLAGE_API void Rest();

	/** How many materials the village's network and photographs make. */
	int32 NumMaterials() const { return NumOwn; }
	FLinearColor MeanColor(int32 Material) const { return Materials.IsValidIndex(Material) ? Materials[Material].Mean : FLinearColor::Gray; }

	/** The two arrays, with what the slices hold; a slice that is not there is flat and grey.  Count slices: the village's, or
	 *  NumSlices for a place with stuffs of its own.  Game thread. */
	VILLAGE_API static UTexture2DArray* MakeArray(UObject* Outer, const TArray<FVillageSlice>& Slices, bool bNormals, int32 Count = NumVillageSlices);
	/** Puts one slice into an array that is in use; nothing happens if the array has no such slice.  Game thread. */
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
		bool bTown = false;                    // the network of the other kinds of places makes it
	};
	TArray<FMaterialDef> Materials;            // one for every slice, once all is read; those without a code have no network
	int32 NumOwn = 0;                          // how many of them textures.json names: the village's
	static FMaterialDef ReadDef(const TSharedPtr<FJsonObject>& O);
	void ReadTown();
	void Glaze(uint64 Seed, TArray<float>& Maps) const;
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
	int32 Part = 512, Period = 1024, Stride = 4, NoiseCh = 16, NoiseStages = 8, Start = 0, Count = 0;
	double ShiftU = 0.37, ShiftV = 0.61;
	uint32 Stamp = 0;                          // tells which model made kept textures
	uint32 TownStamp = 0;                      // the same for the slices after the village's
	TArray<FIntPoint> Coarse, Stages;
	TSharedPtr<FVillageNetwork> Model, Town;   // Town: for the stuffs of the other kinds of places, if it is there
	FCriticalSection Lock;
	TArray<TSharedPtr<UE::NNE::IModelInstanceRunSync>> Idle, IdleTown;
	TSharedPtr<UE::NNE::IModelInstanceRunSync> Take(bool bTown);
	void GiveBack(TSharedPtr<UE::NNE::IModelInstanceRunSync> Runner, bool bTown);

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
