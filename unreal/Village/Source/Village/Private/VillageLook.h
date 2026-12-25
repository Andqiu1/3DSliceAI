#pragma once

#include "CoreMinimal.h"
#include "Engine/Engine.h"
#include "Fonts/SlateFontInfo.h"
#include "GameFramework/HUD.h"
#include "Layout/Margin.h"
#include "Styling/CoreStyle.h"

/**
 * How the game's screens look: one set of colours, type sizes and distances for the menu, the sheets, the bank and all that is
 * drawn over the world while one plays (VillageScreens.cpp, and the day's part of it in VillageRush.cpp).  What two screens
 * share comes from here, so that they cannot drift apart; a value that one widget alone has (the colour of a stuff in the bank,
 * the width of one of its columns, the size of a job's card) stands where that widget is made.
 */
namespace VillageLook
{
	// ---- Colours ----
	inline const FLinearColor Ink(0.94f, 0.92f, 0.87f);               // what is read
	inline const FLinearColor Faint(0.62f, 0.60f, 0.56f);             // what explains
	inline const FLinearColor Gold(1.0f, 0.84f, 0.45f);               // a key to press, points, what is worth something
	inline const FLinearColor Green(0.68f, 0.92f, 0.52f);             // what is done or has come in
	inline const FLinearColor Warn(1.0f, 0.75f, 0.55f);               // what cannot be done
	inline const FLinearColor Red(1.0f, 0.38f, 0.26f);                // what runs out
	inline const FLinearColor Sheet(0.035f, 0.032f, 0.028f, 0.96f);   // a sheet over the world
	inline const FLinearColor Shade(0.0f, 0.0f, 0.0f, 0.45f);         // the world behind a sheet
	inline const FLinearColor Row(0.055f, 0.051f, 0.045f, 1.0f);      // a row on a sheet
	inline const FLinearColor RowLit(0.085f, 0.075f, 0.052f, 1.0f);   // a row in which something can be done
	inline const FLinearColor Rule(1.0f, 1.0f, 1.0f, 0.10f);          // the line beside a heading
	inline const FLinearColor Well(0.012f, 0.011f, 0.010f, 1.0f);     // the ground of a bar, and the loading screen
	inline const FLinearColor Chip(0.03f, 0.03f, 0.03f, 0.58f);       // behind what is written over the world
	inline const FLinearColor Chosen(0.80f, 0.74f, 0.60f, 0.92f);     // the tool in hand
	inline const FLinearColor OnChosen(0.05f, 0.04f, 0.03f);          // and what is written on it

	inline FLinearColor Faded(const FLinearColor& C, float A) { return FLinearColor(C.R, C.G, C.B, C.A * A); }

	// ---- Sheets (Slate): type in points, distances in Slate units ----
	inline FSlateFontInfo Title() { return FCoreStyle::GetDefaultFontStyle("Bold", 20); }
	inline FSlateFontInfo Head() { return FCoreStyle::GetDefaultFontStyle("Bold", 10); }       // over a group of rows
	inline FSlateFontInfo Body() { return FCoreStyle::GetDefaultFontStyle("Regular", 12); }
	inline FSlateFontInfo Small() { return FCoreStyle::GetDefaultFontStyle("Regular", 10); }
	inline const FMargin SheetPad(28, 22);                            // from a sheet's border to what is on it
	inline const FMargin ButtonPad(12, 6);                            // around what is written on a button
	inline const FMargin RowGap(0, 4);                                // above and below a row
	constexpr float GroupGap = 14.0f;                                 // above a heading
	constexpr float RowHigh = 30.0f;                                  // a row with something to press or to move
	constexpr float Wide = 520.0f;                                    // the menu, a sheet and the loading screen: one over the other
	constexpr float Control = 220.0f;                                 // the column of what is pressed or moved, on the right of a row

	// ---- The playing screen (canvas): all of it times S, which is 1 on a screen of 1080 lines ----
	constexpr float Edge = 20.0f;                                     // from the screen's border
	constexpr float Pad = 12.0f;                                      // from a plate's border to what is written on it
	constexpr float Gap = 6.0f;                                       // between two plates in a row, 8 between cards
	constexpr float Strip = 32.0f;                                    // how high a plate of one line is
	constexpr float ToolWide = 128.0f, ToolHigh = 44.0f;              // a tool's plate, in the row along the lower border
	/** Where the row of tools begins, and the top of the Nth line of one plate over it (1 is the lowest). */
	inline float ToolTop(float H, float S) { return H - (ToolHigh + Edge) * S; }
	inline float LineOver(float H, float S, int32 N) { return ToolTop(H, S) - N * (Strip + Gap) * S; }
	// Scales of the engine's medium font: what explains, what is read, what is called out.
	constexpr float Fine = 1.1f, Text = 1.3f, Loud = 1.5f;
	// And of its large font: a clock or a title, and the name of a place.
	constexpr float Clock = 2.2f, Headline = 3.0f;

	// ---- Weights, written one way ----
	/** Less than this is nothing: an account that holds less is shown as empty, since it would be written "0.0 kg". */
	constexpr double LeastKg = 0.1;
	/** Whole kilograms from ten on and tenths below, never rounded up: 99.6 kg is not yet the 100 kg of a golem. */
	inline FString Kilos(double Kg)
	{
		if (10.0 * Kg + 1.0e-6 < 10.0 * LeastKg) return TEXT("0 kg");
		return Kg < 10.0 ? FString::Printf(TEXT("%.1f kg"), FMath::FloorToDouble(10.0 * Kg + 1.0e-6) / 10.0) : FString::Printf(TEXT("%.0f kg"), FMath::FloorToDouble(Kg + 1.0e-6));
	}
	/** What something costs, in the same steps but never rounded down: beside what one has, which is never rounded up, a price
	 *  that cannot be paid is always the larger number. */
	inline FString Price(double Kg)
	{
		return Kg < 10.0 ? FString::Printf(TEXT("%.1f kg"), FMath::CeilToDouble(10.0 * Kg - 1.0e-6) / 10.0) : FString::Printf(TEXT("%.0f kg"), FMath::CeilToDouble(Kg - 1.0e-6));
	}
}

/**
 * The pen of the playing screen.  Text on a plate is written plainly (Write); text over the world has a dark outline (WriteOver),
 * for there may be sky or a white wall behind it.  Places are in pixels, sizes are the scales of VillageLook, which the pen
 * multiplies by S.
 */
struct FVillagePen
{
	AHUD& Hud;
	float W, H, S;
	UFont *Font, *Large;
	FVillagePen(AHUD& On, float InW, float InH, float InS) : Hud(On), W(InW), H(InH), S(InS), Font(GEngine->GetMediumFont()), Large(GEngine->GetLargeFont()) {}

	FVector2D SizeOf(const FString& T, float Scale, UFont* F = nullptr) const { float Tw = 0.0f, Th = 0.0f; Hud.GetTextSize(T, Tw, Th, F ? F : Font, Scale * S); return FVector2D(Tw, Th); }
	float WidthOf(const FString& T, float Scale, UFont* F = nullptr) const { return (float)SizeOf(T, Scale, F).X; }
	void Write(const FString& T, float X, float Y, float Scale, const FLinearColor& C, UFont* F = nullptr) const { Hud.DrawText(T, C, X, Y, F ? F : Font, Scale * S); }
	void WriteOver(const FString& T, float X, float Y, float Scale, const FLinearColor& C, UFont* F = nullptr) const
	{
		const float O = FMath::Max(1.0f, 1.5f * S);
		const FLinearColor Dark(0.0f, 0.0f, 0.0f, 0.45f * C.A);
		for (int32 K = 0; K < 4; ++K) Hud.DrawText(T, Dark, X + (K & 1 ? O : -O), Y + (K & 2 ? O : -O), F ? F : Font, Scale * S);
		Hud.DrawText(T, C, X, Y, F ? F : Font, Scale * S);
	}
	/** Over the world, with its middle at X. */
	void Middle(const FString& T, float X, float Y, float Scale, const FLinearColor& C, UFont* F = nullptr) const { WriteOver(T, X - 0.5f * WidthOf(T, Scale, F), Y, Scale, C, F); }
	void Plate(float X, float Y, float Pw, float Ph, float A = 1.0f) const { Hud.DrawRect(VillageLook::Faded(VillageLook::Chip, A), X, Y, Pw, Ph); }
	void Bar(float X, float Y, float Bw, float Bh, double Share, const FLinearColor& C) const
	{
		Hud.DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.55f * C.A), X, Y, Bw, Bh);
		Hud.DrawRect(C, X, Y, Bw * (float)FMath::Clamp(Share, 0.0, 1.0), Bh);
	}
	/** One line on a plate of its own, with its middle at X: a hint, a note.  Gives how high the plate is. */
	float Boxed(const FString& T, float X, float Y, float Scale, const FLinearColor& C) const
	{
		const FVector2D Size = SizeOf(T, Scale);
		const float Ph = (float)Size.Y + 8.0f * S;
		Plate(X - 0.5f * (float)Size.X - VillageLook::Pad * S, Y, (float)Size.X + 2.0f * VillageLook::Pad * S, Ph, C.A);
		Write(T, X - 0.5f * (float)Size.X, Y + 4.0f * S, Scale, C);
		return Ph;
	}
	/** Keys and what they do, as "Key|what;Key|what": each key in gold before its words.  How wide that is, and the drawing of it from X on. */
	float KeysWide(const FString& Pairs, float Scale) const
	{
		TArray<FString> Parts;
		Pairs.ParseIntoArray(Parts, TEXT(";"));
		float Sum = 0.0f;
		for (const FString& P : Parts) { FString Key, What; if (!P.Split(TEXT("|"), &Key, &What)) Key = P; Sum += WidthOf(Key, Scale) + (What.IsEmpty() ? 0.0f : 8.0f * S + WidthOf(What, Scale)); }
		return Sum + FMath::Max(0, Parts.Num() - 1) * 26.0f * S;
	}
	void Keys(const FString& Pairs, float X, float Y, float Scale, float A = 1.0f, const FLinearColor& KeyColor = VillageLook::Gold, const FLinearColor& Words = VillageLook::Ink) const
	{
		TArray<FString> Parts;
		Pairs.ParseIntoArray(Parts, TEXT(";"));
		for (const FString& P : Parts)
		{
			FString Key, What;
			if (!P.Split(TEXT("|"), &Key, &What)) Key = P;
			Write(Key, X, Y, Scale, VillageLook::Faded(KeyColor, A));
			X += WidthOf(Key, Scale);
			if (!What.IsEmpty()) { X += 8.0f * S; Write(What, X, Y, Scale, VillageLook::Faded(Words, A)); X += WidthOf(What, Scale); }
			X += 26.0f * S;
		}
	}
	/** A strip of keys on one plate, its middle at X and its top at Y. */
	void KeyStrip(const FString& Pairs, float X, float Y, float A = 1.0f) const
	{
		const float Tw = KeysWide(Pairs, VillageLook::Text), Th = (float)SizeOf(TEXT("Ag"), VillageLook::Text).Y;
		Plate(X - 0.5f * Tw - VillageLook::Pad * S, Y, Tw + 2.0f * VillageLook::Pad * S, VillageLook::Strip * S, A);
		Keys(Pairs, X - 0.5f * Tw, Y + 0.5f * (VillageLook::Strip * S - Th), VillageLook::Text, A);
	}
};
