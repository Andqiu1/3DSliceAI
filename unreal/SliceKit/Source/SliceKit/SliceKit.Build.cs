using System.IO;
using UnrealBuildTool;

public class SliceKit : ModuleRules
{
	public SliceKit(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "Village", "SliceSim", "InfiniteTexture" });
		PrivateDependencyModuleNames.AddRange(new string[] { "InputCore", "Projects" });

		// The networks and photographs lie in the plugin's Data folder; a packaged game gets them as they are.
		if (Directory.Exists(Path.Combine(PluginDirectory, "Data")))
		{
			RuntimeDependencies.Add("$(PluginDir)/Data/...", StagedFileType.NonUFS);
		}
	}
}
