using UnrealBuildTool;

public class InfiniteTexture : ModuleRules
{
	public InfiniteTexture(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core", "CoreUObject", "Engine", "ProceduralMeshComponent", "DeveloperSettings",
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"NNE", "Json", "RenderCore", "Projects",
		});

		if (Target.bBuildEditor)
		{
			// Ground tiles follow the editor's viewport camera when the level is not playing.
			PrivateDependencyModuleNames.Add("UnrealEd");
		}
	}
}
