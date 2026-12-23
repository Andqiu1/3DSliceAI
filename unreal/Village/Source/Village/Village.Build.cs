using UnrealBuildTool;

public class Village : ModuleRules
{
	public Village(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		bUseUnity = false;                       // VillagePlan.cpp and VillageBreak.cpp are plain C++ with names of their own
		CppCompileWarningSettings.ShadowVariableWarningLevel = WarningLevel.Off;

		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "InputCore", "PhysicsCore" });
		PrivateDependencyModuleNames.AddRange(new string[] { "NNE", "Json", "Projects", "RenderCore", "RHI", "Slate", "SlateCore", "ApplicationCore" });
	}
}
