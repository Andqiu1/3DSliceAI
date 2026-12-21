using UnrealBuildTool;

public class InfiniteTextureEditor : ModuleRules
{
	public InfiniteTextureEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core", "CoreUObject", "Engine", "InfiniteTexture",
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"UnrealEd", "Slate", "SlateCore", "ToolMenus", "PropertyEditor", "AssetRegistry", "AssetTools",
			"ContentBrowser", "EditorFramework",
		});
	}
}
