#include "VillageMouse.h"

#include "Engine/GameViewportClient.h"
#include "Framework/Application/SlateApplication.h"
#include "GenericPlatform/ICursor.h"
#include "UnrealClient.h"
#include "VillageTextures.h"
#include "Widgets/SViewport.h"
#include "Widgets/SWindow.h"
#if PLATFORM_WINDOWS
#include "Microsoft/WindowsHWrapper.h"
#endif

bool FVillageMouse::Tick(const UGameViewportClient* View, bool bWanted, double Now)
{
	if (!FSlateApplication::IsInitialized()) return false;
	FSlateApplication& App = FSlateApplication::Get();
	const TSharedPtr<ICursor> Cursor = App.GetPlatformCursor();
	const TSharedPtr<SWindow> Window = View ? View->GetWindow() : nullptr;
	const TSharedPtr<SViewport> Widget = View ? View->GetGameViewportWidget() : nullptr;
	if (!bWanted || !Cursor.IsValid() || !Window.IsValid() || !Widget.IsValid() || !View->Viewport || !App.IsActive() || App.GetActiveTopLevelWindow() != Window || Window->IsWindowMinimized())
	{
		LetGo();
		return false;
	}
	const FSlateRect Inner = Widget->GetTickSpaceGeometry().GetLayoutBoundingRect();
	if (!View->Viewport->HasMouseCapture())
	{
		LetGo();
		if (GIsEditor) return false;                             // Shift+F1 gives the mouse back there
		// Someone who has come back with Alt+Tab plays on at once; someone at the window's title bar wants to move or close it.
		const FVector2D At = Cursor->GetPosition();
		const bool bOnFrame = Window->GetRectInScreen().ContainsPoint(At) && !Inner.ContainsPoint(At);
		if (bOnFrame || Now < AskNext) return false;
		AskNext = Now + 0.5;
		return true;
	}
#if PLATFORM_WINDOWS
	// On a Mac the hidden cursor does not move at all.  Over a remote desktop the mouse's moves come as places on the screen, so there the
	// cursor needs the whole window.
	if (FPlatformMisc::IsRemoteSession()) return false;
	const FIntPoint Mid(FMath::RoundToInt32(0.5 * (Inner.Left + Inner.Right)), FMath::RoundToInt32(0.5 * (Inner.Top + Inner.Bottom)));
	if (bHeld && Mid == Spot)
	{
		// Unreal opens the hold to the whole window at every click, so asking now and then is not enough.  Asking costs nothing to speak of.
		RECT Is;
		if (::GetClipCursor(&Is) && Is.right - Is.left <= 4 && Is.bottom - Is.top <= 4) return false;
		if (++Slips <= 20) UE_LOG(LogVillage, Log, TEXT("The mouse had slipped out of its hold (%d times so far); it is held again."), Slips);
	}
	else if (!bHeld) UE_LOG(LogVillage, Log, TEXT("The mouse is held at %d, %d."), Mid.X, Mid.Y);
	const RECT Want{ Mid.X - 1, Mid.Y - 1, Mid.X + 1, Mid.Y + 1 };
	Cursor->Lock(&Want);
	bHeld = true;
	Spot = Mid;
#endif
	return false;
}

void FVillageMouse::LetGo()
{
	if (!bHeld) return;
	bHeld = false;
	if (FSlateApplication::IsInitialized())
		if (const TSharedPtr<ICursor> Cursor = FSlateApplication::Get().GetPlatformCursor()) Cursor->Lock(nullptr);
}
