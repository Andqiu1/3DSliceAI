// Tools > Infinite Texture Baker: a small window to bake regions of an endless texture into assets.

#include "Editor.h"
#include "Framework/Docking/TabManager.h"
#include "IDetailsView.h"
#include "InfiniteTextureEditorLibrary.h"
#include "InfiniteTextureLibrary.h"
#include "Modules/ModuleManager.h"
#include "PropertyEditorModule.h"
#include "ToolMenus.h"
#include "UObject/StrongObjectPtr.h"
#include "Widgets/Docking/SDockTab.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

#define LOCTEXT_NAMESPACE "InfiniteTextureEditor"

static const FName BakerTab(TEXT("InfiniteTextureBaker"));

class FInfiniteTextureEditorModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		FGlobalTabmanager::Get()->RegisterNomadTabSpawner(BakerTab, FOnSpawnTab::CreateRaw(this, &FInfiniteTextureEditorModule::SpawnBaker))
			.SetDisplayName(LOCTEXT("BakerTitle", "Infinite Texture Baker"))
			.SetTooltipText(LOCTEXT("BakerTip", "Bake a region of an endless texture into texture assets"))
			.SetMenuType(ETabSpawnerMenuType::Hidden);
		UToolMenus::RegisterStartupCallback(FSimpleMulticastDelegate::FDelegate::CreateRaw(this, &FInfiniteTextureEditorModule::RegisterMenus));
	}

	virtual void ShutdownModule() override
	{
		UToolMenus::UnRegisterStartupCallback(this);
		UToolMenus::UnregisterOwner(this);
		if (FSlateApplication::IsInitialized()) FGlobalTabmanager::Get()->UnregisterNomadTabSpawner(BakerTab);
		Settings.Reset();
	}

private:
	void RegisterMenus()
	{
		FToolMenuOwnerScoped Owner(this);
		UToolMenu* Menu = UToolMenus::Get()->ExtendMenu("LevelEditor.MainMenu.Tools");
		FToolMenuSection& Section = Menu->FindOrAddSection("InfiniteTexture", LOCTEXT("Section", "Infinite Texture"));
		Section.AddMenuEntry("OpenInfiniteTextureBaker", LOCTEXT("BakerTitle", "Infinite Texture Baker"),
		                     LOCTEXT("BakerTip", "Bake a region of an endless texture into texture assets"), FSlateIcon(),
		                     FUIAction(FExecuteAction::CreateLambda([] { FGlobalTabmanager::Get()->TryInvokeTab(BakerTab); })));
	}

	TSharedRef<SDockTab> SpawnBaker(const FSpawnTabArgs&)
	{
		if (!Settings.IsValid()) Settings.Reset(NewObject<UInfiniteTextureBakeSettings>());
		FPropertyEditorModule& Props = FModuleManager::LoadModuleChecked<FPropertyEditorModule>("PropertyEditor");
		FDetailsViewArgs Args;
		Args.bAllowSearch = false;
		Args.NameAreaSettings = FDetailsViewArgs::HideNameArea;
		TSharedRef<IDetailsView> Details = Props.CreateDetailView(Args);
		Details->SetObject(Settings.Get());

		return SNew(SDockTab)
			.TabRole(ETabRole::NomadTab)
			[
				SNew(SVerticalBox)
				+ SVerticalBox::Slot().FillHeight(1.0f)[Details]
				+ SVerticalBox::Slot().AutoHeight().Padding(8.0f)
				[
					SNew(SHorizontalBox)
					+ SHorizontalBox::Slot().AutoWidth().Padding(0, 0, 8, 0)
					[
						SNew(SButton).Text(LOCTEXT("Bake", "Bake")).OnClicked_Raw(this, &FInfiniteTextureEditorModule::Bake)
					]
					+ SHorizontalBox::Slot().AutoWidth().Padding(0, 0, 8, 0)
					[
						SNew(SButton).Text(LOCTEXT("SelfTest", "Self-test"))
						.ToolTipText(LOCTEXT("SelfTestTip", "Compare the plugin's port with the Python reference stored with the model"))
						.OnClicked_Raw(this, &FInfiniteTextureEditorModule::SelfTest)
					]
					+ SHorizontalBox::Slot().AutoWidth().Padding(0, 0, 8, 0)
					[
						SNew(SButton).Text(LOCTEXT("Reload", "Reload models"))
						.ToolTipText(LOCTEXT("ReloadTip", "Read the model folders again, after a new export"))
						.OnClicked_Lambda([this] { UInfiniteTextureLibrary::ReloadModels(); SetStatus(TEXT("Models will be read again on next use.")); return FReply::Handled(); })
					]
					+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)
					[
						SAssignNew(Status, STextBlock).AutoWrapText(true)
					]
				]
			];
	}

	void SetStatus(const FString& Text)
	{
		if (Status.IsValid()) Status->SetText(FText::FromString(Text));
	}

	FReply Bake()
	{
		const UInfiniteTextureBakeSettings* S = Settings.Get();
		TArray<UObject*> Assets;
		FString Error;
		const bool bOk = UInfiniteTextureEditorLibrary::BakeTextures(S->Texture, S->X, S->Y, S->Width, S->Height, S->Folder.Path,
		                                                             S->Name, S->bMaterialInstance, Assets, Error, S->Model);
		if (Assets.Num() && GEditor) GEditor->SyncBrowserToObjects(Assets);
		SetStatus(bOk ? FString::Printf(TEXT("Baked %d assets into %s. %s"), Assets.Num(), *S->Folder.Path, *Error)
		              : TEXT("Not baked: ") + Error);
		return FReply::Handled();
	}

	FReply SelfTest()
	{
		TArray<FString> Report;
		const bool bOk = UInfiniteTextureEditorLibrary::RunSelfTest(Settings->Model, Report);
		SetStatus((bOk ? TEXT("Self-test passed") : TEXT("Self-test FAILED")) + FString(TEXT(" (details in the Output Log, LogInfiniteTextureTest).")));
		return FReply::Handled();
	}

	TStrongObjectPtr<UInfiniteTextureBakeSettings> Settings;
	TSharedPtr<STextBlock> Status;
};

IMPLEMENT_MODULE(FInfiniteTextureEditorModule, InfiniteTextureEditor)

#undef LOCTEXT_NAMESPACE
