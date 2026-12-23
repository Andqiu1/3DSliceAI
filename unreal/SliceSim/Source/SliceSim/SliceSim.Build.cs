using UnrealBuildTool;

public class SliceSim : ModuleRules
{
	public SliceSim(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core", "CoreUObject", "Engine", "InputCore",
			"GeometryCore", "GeometryFramework", "DynamicMesh", "PhysicsCore",
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"NNE", "Projects", "ImageWrapper", "ImageCore", "Json", "RenderCore", "RHI", "ApplicationCore", "Slate", "SlateCore",
		});
	}
}
