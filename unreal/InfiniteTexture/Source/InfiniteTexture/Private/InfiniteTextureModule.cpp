#include "HAL/IConsoleManager.h"
#include "InfiniteTextureSelfTest.h"
#include "Modules/ModuleManager.h"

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
	}

	virtual void ShutdownModule() override
	{
		SelfTest.Reset();
	}

private:
	TUniquePtr<FAutoConsoleCommand> SelfTest;
};

IMPLEMENT_MODULE(FInfiniteTextureModule, InfiniteTexture)
