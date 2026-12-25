using UnrealBuildTool;

public class Village : ModuleRules
{
	public Village(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		bUseUnity = false;                       // the plain C++ files (VillagePlan, VillageBreak, VillageTree, VillageScenery, VillageGolemBody, VillageGolemMind, VillageGolemRig) have names of their own
		CppCompileWarningSettings.ShadowVariableWarningLevel = WarningLevel.Off;

		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "InputCore", "PhysicsCore" });
		PrivateDependencyModuleNames.AddRange(new string[] { "NNE", "Json", "Projects", "RenderCore", "RHI", "Slate", "SlateCore", "ApplicationCore" });
	}
}
