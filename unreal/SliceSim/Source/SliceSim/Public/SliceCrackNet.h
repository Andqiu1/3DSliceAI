// The crack network, which decides how many cracks a hammer blow makes and where they go.
// Mirrors pages/assets/cracks.js (and src/texsynth/cracks.py) and reads the same weights:
// model.json and model.bin from scripts/web/export_cracks_web.py.  With cracks.onnx beside them
// (scripts/unreal/export_unreal_fast.py) the network runs through Unreal's NNE instead of the loops here.
#pragma once

#include "CoreMinimal.h"

struct FSliceCrackOnnx;

class SLICESIM_API FSliceCrackNet
{
public:
	static constexpr int32 Angles = 128;
	static constexpr int32 Rings = 64;
	static constexpr int32 NumChannels = 6;
	static constexpr int32 Sub = 2;
	static constexpr int32 Depths = 8;
	static constexpr int32 Apart = 8;
	static constexpr double First = 12.5;
	static constexpr double Sliver = 0.03;
	static double Turn() { return 2.0 * UE_DOUBLE_PI / Angles; }

	bool Load(const FString& Directory, FString& OutError);
	bool IsLoaded() const { return Weights.Num() > 0; }
	bool RunsOnnx() const { return Onnx.IsValid(); }
	int32 NumParams() const { return Params; }
	/** The brightness (0..1) at and below which this material's stone is its weakest, as dark as its darkest
	 * veins.  False when the network has not learned the material. */
	bool DarkEnd(const FString& Material, double& Out) const
	{
		const FVector2d* Range = Luminance.Find(Material);
		if (Range) Out = Range->X;
		return Range != nullptr;
	}

	/** What the network reads. `At` is the point in the section's own coordinates (u, v), in voxels. */
	struct FFeatureArgs
	{
		FString Material;
		double Energy = 1.0;
		FVector2d At = FVector2d::ZeroVector;
		FVector2d Grain = FVector2d::ZeroVector;   // the direction of the fibres in (u, v), zero for stone
		int64 Seed = 0;
		/** Whether the piece is under (u, v), and if so the stretch of the line along the blow that is inside it. */
		TFunction<bool(double U, double V, FVector2d& OutStretch)> Inside;
		/** Color bytes of the struck face (K = -1) or of layer K below it, given the stretch Inside returned. */
		TFunction<FIntVector(double U, double V, int32 K, const FVector2d& Stretch)> Color;
	};
	TArray<float> Features(const FFeatureArgs& A) const;

	struct FPrediction
	{
		TArray<TArray<FVector2d>> Paths;   // each crack, as [du, dv] in voxels from the point, out to the edge
	};
	/** InSliver: the smallest piece between two cracks, as a share of the section (smaller for a chisel's chips). */
	FPrediction Predict(const TArray<float>& X, double InSliver = Sliver) const;

	/** cracks.js drive: the way a hammer goes in for a blow along D on a face whose outward normal is N, and
	 * the share of its energy that does.  Past 45 degrees from straight on, the hammer slips. */
	static void Drive(const FVector3d& D, const FVector3d& N, FVector3d& OutD, double& OutShare);

private:
	struct FOp { int32 Cin = 0, Cout = 0, W = 0, B = 0; };
	TMap<FString, FOp> Ops;
	TArray<float> Weights;
	TMap<FString, FVector2d> Luminance;
	TMap<FString, double> Vein;
	TArray<int32> Widths;
	double Likely = 0.2, Disorder = 0.25;
	int32 BiasAt = 0, Params = 0;
	uint64 HashZ = 0;
	TSharedPtr<FSliceCrackOnnx, ESPMode::ThreadSafe> Onnx;

	void Flaws(int64 Seed, const TArray<double>& Us, const TArray<double>& Vs, TArray<double>& Out) const;
	TArray<float> Conv(const TCHAR* Name, const TArray<float>& X, int32 H, int32 W, int32 Stride, bool bAct) const;
	TArray<float> Chance(const TArray<float>& X) const;
	TArray<TArray<double>> Trace(const TArray<float>& Chance, const float* Area) const;
	TArray<TArray<double>> Thin(TArray<TArray<double>> Found, const float* Area, double InSliver) const;
};
