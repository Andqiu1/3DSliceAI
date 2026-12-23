// Holds the mouse while it turns the head.
#pragma once

#include "CoreMinimal.h"

class UGameViewportClient;

/** The head turns by how far the mouse is moved, not by where the cursor is.  First-person games therefore hide the cursor and hold it
 *  in a spot of two pixels in the middle of the window, where no click can land on the taskbar or on another window.  Unreal holds it
 *  only inside the window's edge, which the taskbar may cover, and stops renewing that after two seconds, though Windows may let go
 *  of a cursor at any time (as when a message pops up).  So it is held here, and looked after in every frame. */
class FVillageMouse
{
public:
	/** Every frame.  True if the window is in front, yet the mouse is not the game's: then it has to be taken again. */
	bool Tick(const UGameViewportClient* View, bool bWanted, double Now);
	void LetGo();
private:
	bool bHeld = false;
	double AskNext = 0.0;
	FIntPoint Spot = FIntPoint::ZeroValue;
	int32 Slips = 0;
};
