#include "HAL/FileManager.h"
#include "InfiniteTextureLibrary.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/CoreDelegates.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "SliceKitLibrary.h"

class FSliceKitModule : public IModuleInterface
{
	void Close() { SliceKit::FinishTextures(); }
	virtual void ShutdownModule() override { FCoreDelegates::OnEnginePreExit.RemoveAll(this); }
	virtual void StartupModule() override
	{
		FCoreDelegates::OnEnginePreExit.AddRaw(this, &FSliceKitModule::Close);
		// The endless texture looks for its model in the project's Content.  Without one there, it gets the one that came with the plugin.
		const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("SliceKit"));
		if (!Plugin.IsValid() || !UInfiniteTextureSubsystem::ResolveModelFolder(FString()).IsEmpty()) return;
		const FString Models = FPaths::ConvertRelativePathToFull(Plugin->GetBaseDir() / TEXT("Data/InfiniteTexture"));
		TArray<FString> Found;
		IFileManager::Get().FindFiles(Found, *(Models / TEXT("*")), false, true);
		Found.Sort();
		for (const FString& Name : Found)
			if (FPaths::FileExists(Models / Name / TEXT("model.json"))) { GetMutableDefault<UInfiniteTextureSettings>()->DefaultModel = Models / Name; return; }
	}
};

IMPLEMENT_MODULE(FSliceKitModule, SliceKit)
