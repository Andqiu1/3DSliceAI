// Generates any region of an endless texture: loads a model folder written by scripts/unreal/export_unreal_texture.py
// (model.json + model.onnx) and runs it through NNE, as src/texsynth/region.py and maps.py do in Python.

#pragma once

#include "CoreMinimal.h"
#include "InfiniteTextureNoise.h"

namespace UE::NNE { class IModelInstanceRunSync; class IModelCPU; class IModelGPU; }

namespace InfiniteTexture
{
	/** One texture of a model: its code and the constants that go with it (model.json "textures"). */
	struct FTextureDef
	{
		FString Name;
		TArray<float> Code;
		FLattice Lattice;
		double Strength = 8.0;     // px of relief per unit of height: the steepness of the normals
		bool bColorMatch = false;  // a per-texture colour correction, rgb' = A rgb + b, clamped
		float ColorA[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
		float ColorB[3] = { 0, 0, 0 };
	};

	/** The maps of one region, row by row from its top-left pixel. */
	struct FMaps
	{
		int32 Width = 0;
		int32 Height = 0;
		bool bHasHeight = false;
		TArray<FColor> BaseColor;  // sRGB colour, alpha 255
		TArray<FColor> Normal;     // tangent-space normals as colours; Unreal's convention unless asked for OpenGL's
		TArray<uint16> HeightMap;  // height, 0 to 65535 for the model's 0 to 1
	};

	class INFINITETEXTURE_API FGenerator : public TSharedFromThis<FGenerator, ESPMode::ThreadSafe>
	{
	public:
		/** Loads a model folder. Call on the game thread. RuntimeName is an NNE runtime, CPU or GPU
		 *  (NNERuntimeORTCpu by default; NNERuntimeORTDml uses the graphics card on Windows). */
		static TSharedPtr<FGenerator, ESPMode::ThreadSafe> Load(const FString& Folder, const FString& RuntimeName, FString& OutError);

		~FGenerator();

		/** Colour, height and normal maps of pixels [X0, X0+W) x [Y0, Y0+H) of a texture. Safe on any thread; runs
		 *  are serialized (the runtime spreads one run over its own threads). Large regions are made in tiles of at
		 *  most TilePixels a side; every tile is exact, so the result does not depend on the tiling.
		 *  bOpenGLNormals keeps the normals as the Python side writes them (green up) instead of Unreal's (green
		 *  down). */
		bool Generate(const FString& Texture, int64 X0, int64 Y0, int32 W, int32 H, FMaps& Out, FString& OutError,
		              bool bOpenGLNormals = false, int32 TilePixels = 512) const;

		/** The network's raw output for pixels [X0, X0+W) x [Y0, Y0+H): OutCh x H x W floats in [0, 1], no colour
		 *  correction (region.generate_region_float). */
		bool GenerateRaw(const FTextureDef& Texture, int64 X0, int64 Y0, int32 W, int32 H, TArray<float>& Out, FString& OutError) const;

		/** The network's inputs for that region, in the order of model.json "inputs" without "code". */
		void BuildInputs(const FLattice& Lattice, int64 X0, int64 Y0, int32 W, int32 H, TArray<TArray<float>>& OutInputs) const;

		const TArray<FTextureDef>& GetTextures() const { return Textures; }
		const FTextureDef* FindTexture(const FString& Name) const;
		TArray<FString> GetTextureNames() const;
		const FString& GetFolder() const { return Folder; }
		const FNoiseConfig& GetNoiseConfig() const { return Noise; }
		int32 GetOutChannels() const { return OutCh; }
		bool HasHeight() const { return OutCh >= 4; }

		/** Halo bookkeeping along one axis, as Generator.in_range / out_range / stage_windows. */
		void InRange(int64& A, int64& B) const;
		void OutRange(int64& A, int64& B) const;
		TArray<TPair<int64, int64>> StageWindows(int64 A, int64 B) const;

	private:
		FGenerator() = default;
		bool ParseManifest(const FString& Json, FString& OutError);
		bool LoadModel(const FString& OnnxPath, const FString& RuntimeName, FString& OutError);
		bool GenerateTile(const FTextureDef& Tex, int64 X0, int64 Y0, int32 W, int32 H, FMaps& Out, int32 DX, int32 DY,
		                  bool bOpenGLNormals, FString& OutError) const;

		FString Folder;
		FNoiseConfig Noise;
		TArray<TPair<bool, int32>> Ops;   // (is upsample, dilation) in forward order
		int32 Stages = 0;
		int32 OutCh = 3;
		int32 EmbedDim = 64;
		TArray<FString> InputNames;       // model.json "inputs": z, code, s1, s2, ...
		TArray<int32> Binding;            // for each model input, which of InputNames it is
		TArray<FTextureDef> Textures;

		TSharedPtr<UE::NNE::IModelCPU> ModelCPU;   // one of the two keeps the NNE model alive
		TSharedPtr<UE::NNE::IModelGPU> ModelGPU;
		TSharedPtr<UE::NNE::IModelInstanceRunSync> Instance;
		mutable FCriticalSection RunLock;
	};
}
