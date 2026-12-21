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

/** The toughness of a block before a face's colour and a blow are put in (toughness.py stone_toughness without its
 * seams and strikes), worked out once at the centre of every voxel of the block and of a margin around it: the log
 * of the grains' toughness plus disorder x flaws, and the boundaries of the small cells a blow shatters.  A break
 * reads its slab from here between grid points, mirrored past the margin, instead of hashing the noise again; so
 * the stone is the same stone wherever it is cut. */
struct SLICESIM_API FSliceToughness
{
	FIntVector Size = FIntVector::ZeroValue;   // grid points along x, y, z
	FVector3d Origin = FVector3d::ZeroVector;  // where grid point (0, 0, 0) is, in block units
	double Spacing = 1.0;                      // block units from one grid point to the next: a voxel
	double Disorder = 0.6;
	uint64 HashZ = 0;
	TArray<float> Base;    // log toughness of the grains, plus disorder x flaws
	TArray<uint8> Shards;  // the shattered cells' boundaries, 0.15 to 1 as 0 to 255
	double Seconds = 0.0;  // how long it took to work out
};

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
	/** Loads a preview network (scripts/train_fracture_fast.py), which coarse breaks then go to: it reads the slab
	 * sampled at the middle pixel of every 2 x 2 or 4 x 4 block, so only that much of the slab is built.  With
	 * OnlyStep 4 it is the one for breaks at a quarter of the resolution (big faces), and the other one keeps the
	 * breaks at half. */
	bool LoadPreview(const FString& WebDirectory, const FString& OnnxPath, FString& OutError, int32 OnlyStep = 0);
	bool HasPreview() const { return Preview.IsValid() || Preview4.IsValid(); }
	bool HasQuarterPreview() const { return Preview4.IsValid(); }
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
		/** 1 works the break out at every pixel; 2 or 4 is a first look at 4 or 16 times less work.  With a preview
		 * network the slab is built at the middle pixel of each 2 x 2 or 4 x 4 block only and the preview network
		 * runs on that; without one the whole slab is averaged over the blocks for this network and its polish.
		 * Either way the heights are spread out over the face again. */
		int32 Step = 1;
		const TArray<float>* Slab = nullptr;   // a slab already built for these arguments, or none to build it
		bool bBackground = false;              // work that can wait (a refinement): it has a network of its own
		/** The block's toughness, if it has been worked out: the slab is read from it instead of hashed.  Pixel
		 * (X, Y), layer Z of the slab is at GridAt + GridU X + GridV Y + GridN (Lift[Y W + X] + Z - (D - 1) / 2)
		 * in grid units. */
		const FSliceToughness* Grid = nullptr;
		FVector3d GridAt = FVector3d::ZeroVector, GridU = FVector3d::ZeroVector, GridV = FVector3d::ZeroVector, GridN = FVector3d::ZeroVector;
		const float* Lift = nullptr;           // W x H in grid units, or none for 0
	};
	/** The break: how far it stands off the plane at every pixel, in voxels.  Safe on any thread: calls build their
	 * slabs and polish at once, and take turns at the network.  Adds where its time went to OutTimes.  With OutSlab
	 * the slab it built is handed back, to work the break out in full later without building it again. */
	bool Predict(const FArgs& A, TArray<float>& OutHeight, FSliceNetTimes& OutTimes, FString& OutError, TArray<float>* OutSlab = nullptr) const;

	/** The logarithm of the slab's toughness, D x H x W (toughness.py stone_toughness).  With Step above 1 only the
	 * middle pixel of every Step x Step block, D x H' x W' with the sides rounded up to multiples of 4. */
	void LogToughness(const FArgs& A, TArray<float>& OutSlab, int32 Step = 1) const;

	/** The toughness of a block of Size voxels, Vox block units a voxel and centred on the origin, with this
	 * network's disorder.  Takes a second or two on all cores at background priority: run it on a worker. */
	TSharedPtr<const FSliceToughness, ESPMode::ThreadSafe> MakeToughness(const FIntVector& Size, double Vox, int64 Seed, int32 Margin = 16) const;
	/** Whether a slab for this network (and its preview network) can be read from T. */
	bool CanRead(const FSliceToughness& T) const;

private:
	TMap<FString, FVector2d> Luminance;
	double Disorder = 0.6;
	int32 Depth = 32, PolishSteps = 50, Params = 0;
	uint64 HashZ = 0;
	TStrongObjectPtr<UNNEModelData> ModelData;
	TSharedPtr<UE::NNE::IModelCPU> Model;
	TSharedPtr<UE::NNE::IModelInstanceCPU> Instance, BackInstance;   // the second for background work
	mutable FCriticalSection Lock, BackLock;
	TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Preview;
	TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Preview4;   // if loaded, the preview at a quarter of the resolution
	bool bSampled = false;   // this is a preview network that reads the sampled slab (not each block's mean)
};
