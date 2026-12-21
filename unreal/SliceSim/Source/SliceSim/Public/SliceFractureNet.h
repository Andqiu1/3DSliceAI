// The fracture network, which predicts the broken face of stone.  Mirrors pages/assets/fracture.js and
// src/texsynth/toughness.py + fracnet.py: the toughness of the 32-voxel slab around the face is built here on
// the CPU, the network runs through Unreal's NNE (ONNX Runtime on the CPU), and the polish is fracnet.lower_cost.
#pragma once

#include "CoreMinimal.h"
#include "UObject/StrongObjectPtr.h"

class UNNEModelData;

/** Where the time of the fracture network went, added up over its calls. */
struct SLICESIM_API FSliceNetTimes
{
	double SlabMs = 0.0, WaitMs = 0.0, NetworkMs = 0.0, PolishMs = 0.0;
	int64 Voxels = 0;
	void Add(const FSliceNetTimes& B) { SlabMs += B.SlabMs; WaitMs += B.WaitMs; NetworkMs += B.NetworkMs; PolishMs += B.PolishMs; Voxels += B.Voxels; }
	FString ToString() const
	{
		return FString::Printf(TEXT("toughness slab %.0f ms (%.1fM voxels), waiting %.0f ms, network %.0f ms, polish %.0f ms"),
			SlabMs, Voxels / 1e6, WaitMs, NetworkMs, PolishMs);
	}
};
namespace UE::NNE { class IModelCPU; class IModelInstanceCPU; }

class SLICESIM_API FSliceFractureNet
{
public:
	FSliceFractureNet();   // defined where UNNEModelData is complete
	~FSliceFractureNet();
	FSliceFractureNet(const FSliceFractureNet&) = delete;
	FSliceFractureNet& operator=(const FSliceFractureNet&) = delete;

	/** Reads model.json from WebDirectory and the network from OnnxPath.  Call on the game thread. */
	bool Load(const FString& WebDirectory, const FString& OnnxPath, FString& OutError);
	bool IsLoaded() const { return Instance.IsValid(); }
	bool Handles(const FString& Material) const { return IsLoaded() && Luminance.Contains(Material); }
	int32 GetDepth() const { return Depth; }
	int32 NumParams() const { return Params; }

	struct FArgs
	{
		const uint8* Color = nullptr;   // RGBA bytes of the face, row by row
		int32 W = 0, H = 0;             // multiples of 4
		FString Material;
		int64 Seed = 0;
		int32 U0 = 0, V0 = 0;           // where the face starts on its plane, in voxels
		FVector3d Strike = FVector3d::ZeroVector;   // the blow on the plane (u, v, energy), or energy 0 for none
		int32 Polish = -1;              // steps of the polish, -1 for the checkpoint's number
		/** 1 works the break out at every pixel; 2 or 4 first averages the slab over 2 x 2 or 4 x 4 pixels, runs the
		 * network and the polish on that and spreads the heights out again: 4 or 16 times less work, for a first look. */
		int32 Step = 1;
		const TArray<float>* Slab = nullptr;   // a slab already built for these arguments, or none to build it
	};
	/** The break: how far it stands off the plane at every pixel, in voxels.  Safe on any thread: calls build their
	 * slabs and polish at once, and take turns at the network.  Adds where its time went to OutTimes.  With OutSlab
	 * the slab it built is handed back, to work the break out in full later without building it again. */
	bool Predict(const FArgs& A, TArray<float>& OutHeight, FSliceNetTimes& OutTimes, FString& OutError, TArray<float>* OutSlab = nullptr) const;

	/** The logarithm of the slab's toughness, D x H x W (toughness.py stone_toughness). */
	void LogToughness(const FArgs& A, TArray<float>& OutSlab) const;

private:
	TMap<FString, FVector2d> Luminance;
	double Disorder = 0.6;
	int32 Depth = 32, PolishSteps = 50, Params = 0;
	uint64 HashZ = 0;
	TStrongObjectPtr<UNNEModelData> ModelData;
	TSharedPtr<UE::NNE::IModelCPU> Model;
	TSharedPtr<UE::NNE::IModelInstanceCPU> Instance;
	mutable FCriticalSection Lock;
};
