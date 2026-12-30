#include "HAL/IConsoleManager.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "InfiniteTextureJobs.h"
#include "InfiniteTextureSelfTest.h"
#include "Misc/CoreDelegates.h"
#include "Modules/ModuleManager.h"

TAtomic<int32> InfiniteTexture::NumJobs{ 0 };
TAtomic<bool> InfiniteTexture::bClosing{ false };

class FInfiniteTextureModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		SelfTest = MakeUnique<FAutoConsoleCommand>(
			TEXT("InfiniteTexture.SelfTest"),
			TEXT("Compare the plugin's noise and network with the Python reference stored with a model. Optional argument: the model folder name."),
			FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args)
			{
				TArray<FString> Report;
				InfiniteTexture::RunSelfTest(Args.Num() ? Args[0] : FString(), Report);
			}));
		Closing = FCoreDelegates::OnEnginePreExit.AddLambda([]
		{
			InfiniteTexture::bClosing = true;
			const double Began = FPlatformTime::Seconds();
			while (InfiniteTexture::NumJobs > 0 && FPlatformTime::Seconds() - Began < 60.0) FPlatformProcess::Sleep(0.01f);
		});
	}

	virtual void ShutdownModule() override
	{
		FCoreDelegates::OnEnginePreExit.Remove(Closing);
		SelfTest.Reset();
	}

private:
	TUniquePtr<FAutoConsoleCommand> SelfTest;
	FDelegateHandle Closing;
};

IMPLEMENT_MODULE(FInfiniteTextureModule, InfiniteTexture)
