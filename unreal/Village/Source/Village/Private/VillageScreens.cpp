// What the game shows that is not the world: the menu, the sheets that ask something, the bank, the loading screen, and what is
// drawn over the world while one plays.  The colours, sizes and distances that they share are in VillageLook.h.  What the screens
// do when something on them is pressed is the controller's business (VillageGame.cpp); the day's own part of the playing screen is
// drawn by FVillageRush::Draw (VillageRush.cpp), with the same pen.

#include "VillageGame.h"

#include "CanvasItem.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "GlobalRenderResources.h"
#include "Kismet/KismetSystemLibrary.h"
#include "Styling/CoreStyle.h"
#include "VillageLook.h"
#include "VillageRush.h"
#include "VillageTextures.h"
#include "Widgets/Images/SImage.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SEditableTextBox.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScaleBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/SLeafWidget.h"
#include "Widgets/SOverlay.h"
#include "Widgets/Text/STextBlock.h"

namespace Look = VillageLook;

// What every sheet is put together from.  (In a namespace with a name: several files of a module may be compiled as one.)
namespace VillageScreen
{
	static const FSlateBrush* White() { return FCoreStyle::Get().GetBrush("WhiteBrush"); }

	/** One line. */
	static TSharedRef<STextBlock> Line(const FString& Text, const FLinearColor& Color, const FSlateFontInfo& Font = Look::Body())
	{
		return SNew(STextBlock).Text(FText::FromString(Text)).Font(Font).ColorAndOpacity(Color);
	}
	/** One line that says what is so now. */
	static TSharedRef<STextBlock> LineSaying(TFunction<FString()> Says, const FLinearColor& Color, const FSlateFontInfo& Font = Look::Body())
	{
		return SNew(STextBlock).Font(Font).ColorAndOpacity(Color).Text_Lambda([Says] { return FText::FromString(Says()); });
	}
	/** Text of several lines.  It is told how wide it may be: left to find that out by itself, it is one line high at first. */
	static TSharedRef<STextBlock> Para(const FString& Text, const FLinearColor& Color, float WrapAt, const FSlateFontInfo& Font = Look::Body())
	{
		return SNew(STextBlock).Text(FText::FromString(Text)).Font(Font).ColorAndOpacity(Color).WrapTextAt(WrapAt);
	}
	static TSharedRef<SWidget> Fill(const FLinearColor& Color) { return SNew(SImage).Image(White()).ColorAndOpacity(Color); }

	static TSharedRef<SWidget> ButtonSaying(TFunction<FString()> Says, TFunction<void()> Do, const FMargin& Pad = Look::ButtonPad)
	{
		return SNew(SButton).HAlign(HAlign_Center).VAlign(VAlign_Center).ContentPadding(Pad)
			.OnClicked_Lambda([Do] { Do(); return FReply::Handled(); })
			[LineSaying(MoveTemp(Says), Look::Ink)];
	}
	static TSharedRef<SWidget> Button(const FString& Text, TFunction<void()> Do) { return ButtonSaying([Text] { return Text; }, MoveTemp(Do)); }

	/** What a group of rows is, with a line to the sheet's right border. */
	static TSharedRef<SWidget> Heading(const FString& Text)
	{
		return SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[Line(Text, Look::Faint, Look::Head())]
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center).Padding(FMargin(10, 2, 0, 0))[SNew(SBox).HeightOverride(1)[Fill(Look::Rule)]];
	}

	/**
	 * A row: what it is about on the left, and what is pressed or moved in a column of one width on the right.  A button is as
	 * high as its row, and so is a box to write in; words and a slider stand in the middle of it.
	 */
	static TSharedRef<SWidget> Row(const TSharedRef<SWidget>& About, const TSharedRef<SWidget>& Control, EVerticalAlignment AboutAt = VAlign_Center, EVerticalAlignment ControlAt = VAlign_Fill)
	{
		return SNew(SBox).MinDesiredHeight(Look::RowHigh)
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(AboutAt)[About]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(ControlAt).Padding(FMargin(8, 0, 0, 0))[SNew(SBox).WidthOverride(Look::Control)[Control]]
		];
	}

	/**
	 * A sheet in the middle of the screen, over the world gone dark.  Slate measures in units of which a screen is 1080 high,
	 * whatever its pixels, so a sheet is as large a part of a small window as of a large one; in a window too narrow for it, it
	 * is made smaller.
	 */
	static TSharedRef<SWidget> SheetOf(float Width, const TSharedRef<SWidget>& Content)
	{
		return SNew(SOverlay)
			+ SOverlay::Slot()[Fill(Look::Shade)]
			+ SOverlay::Slot().Padding(FMargin(12))
			[
				SNew(SScaleBox).Stretch(EStretch::ScaleToFit).StretchDirection(EStretchDirection::DownOnly).HAlign(HAlign_Center).VAlign(VAlign_Center)
				[
					SNew(SBorder).BorderImage(White()).BorderBackgroundColor(Look::Sheet).Padding(Look::SheetPad)[SNew(SBox).WidthOverride(Width)[Content]]
				]
			];
	}

	/** A sheet that asks: a title, some lines, then what can be chosen, each with a word under it on what it is, and a last line. */
	struct FChoice { FString Label, About; TFunction<void()> Do; };
	static TSharedRef<SWidget> Asking(const FString& Title, const TArray<FString>& Lines, const TArray<FChoice>& Choices, const FString& Foot = FString())
	{
		const TSharedRef<SVerticalBox> Rows = SNew(SVerticalBox);
		Rows->AddSlot().AutoHeight().Padding(FMargin(0, 0, 0, 8))[Line(Title, Look::Ink, Look::Title())];
		for (const FString& L : Lines) Rows->AddSlot().AutoHeight().Padding(Look::RowGap)[Para(L, Look::Ink, Look::Wide)];
		for (const FChoice& C : Choices)
		{
			Rows->AddSlot().AutoHeight().Padding(FMargin(0, 10, 0, 0))[SNew(SBox).MinDesiredHeight(36)[Button(C.Label, C.Do)]];
			if (!C.About.IsEmpty()) Rows->AddSlot().AutoHeight().Padding(FMargin(0, 6, 0, 6))[Para(C.About, Look::Faint, Look::Wide)];
		}
		if (!Foot.IsEmpty()) Rows->AddSlot().AutoHeight().Padding(FMargin(0, Look::GroupGap, 0, 0))[Para(Foot, Look::Faint, Look::Wide)];
		return SheetOf(Look::Wide, Rows);
	}

	/** The colour a stuff is shown with in the bank. */
	static FLinearColor StockColor(int32 S)
	{
		static const uint32 Colors[] = { 0x9C8A72, 0xB5553C, 0xDDD8CC, 0xD0AE7C, 0x868A7A, 0x7F8488, 0x4E5664, 0xD8743F, 0xCDBBA0, 0xB98A55, 0x5E5A38 };
		const uint32 C = Colors[FMath::Clamp(S, 0, village::NumStocks - 1)];
		return FLinearColor::FromSRGBColor(FColor((uint8)(C >> 16), (uint8)(C >> 8), (uint8)C));
	}

	/** A key and what it does, for the menu's table. */
	struct FKeyLine { FString Key, Does; };
	static TSharedRef<SWidget> KeyTable(const TArray<FKeyLine>& Lines)
	{
		constexpr float KeyWide = 130.0f;
		const TSharedRef<SVerticalBox> Table = SNew(SVerticalBox);
		for (const FKeyLine& L : Lines)
			Table->AddSlot().AutoHeight().Padding(FMargin(0, 1.5f))
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().AutoWidth()[SNew(SBox).WidthOverride(KeyWide)[Line(L.Key, Look::Ink, Look::Small())]]
				+ SHorizontalBox::Slot().FillWidth(1.0f)[Para(L.Does, Look::Faint, Look::Wide - KeyWide, Look::Small())]
			];
		return Table;
	}

	/** The keys of the game as the playing screen shows them on arrival: "Key|what;Key|what", the pen's way. */
	static const TCHAR* Keys = TEXT("W A S D|walk;Space|jump;Left click|strike;Right click|strike hard;1 to 4, wheel|tools;5|build;F|salvage;B|bank;E|menu");

	/** The bar of the loading screen: how far it is, and a shine that keeps running over it, so that one sees it is at work. */
	class SShiningBar : public SLeafWidget
	{
	public:
		SLATE_BEGIN_ARGS(SShiningBar) {}
			SLATE_ATTRIBUTE(float, Share)
		SLATE_END_ARGS()
		void Construct(const FArguments& In) { Share = In._Share; }
		virtual bool ComputeVolatility() const override { return true; }
		virtual FVector2D ComputeDesiredSize(float) const override { return FVector2D(Look::Wide, 8.0); }
		virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& G, const FSlateRect& Cull, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle& Style, bool) const override
		{
			const FVector2D Size = FVector2D(G.GetLocalSize());
			const float Done = Size.X * FMath::Clamp(Share.Get(0.0f), 0.0f, 1.0f), Fade = Style.GetColorAndOpacityTint().A;
			const FSlateBrush* Brush = White();
			const auto Part = [&](float X, float Y, float W, float H) { return G.ToPaintGeometry(FVector2f(W, H), FSlateLayoutTransform(FVector2f(X, Y))); };
			FSlateDrawElement::MakeBox(Out, Layer, Part(0, 0, Size.X, Size.Y), Brush, ESlateDrawEffect::None, FLinearColor(0.07f, 0.066f, 0.06f, Fade));
			if (Done > 0.5f) FSlateDrawElement::MakeBox(Out, Layer + 1, Part(0, 0, Done, Size.Y), Brush, ESlateDrawEffect::None, FLinearColor(0.62f, 0.55f, 0.41f, Fade));
			// Bright on what is done, faint on what is still to come.
			const double Along = FMath::Frac(FPlatformTime::Seconds() / 1.7);
			const float Wide = 150.0f, Mid = (float)(Along * (Size.X + 2.0 * Wide)) - Wide;
			const auto Shine = [&](float From, float To, float Bright)
			{
				const float A = FMath::Max(From, Mid - Wide), B = FMath::Min(To, Mid + Wide);
				if (B - A < 1.0f) return;
				TArray<FSlateGradientStop> Stops;
				for (int32 I = 0; I <= 12; ++I)
				{
					const float X = FMath::Lerp(A, B, I / 12.0f), D = FMath::Clamp(FMath::Abs(X - Mid) / Wide, 0.0f, 1.0f);
					Stops.Emplace(FVector2f(X - A, 0.0f), FLinearColor(1.0f, 0.96f, 0.86f, Bright * Fade * FMath::Square(1.0f - D * D)));
				}
				FSlateDrawElement::MakeGradient(Out, Layer + 2, Part(A, 0, B - A, Size.Y), Stops, Orient_Vertical);
			};
			Shine(0.0f, Done, 0.95f);
			Shine(Done, Size.X, 0.10f);
			return Layer + 2;
		}
	private:
		TAttribute<float> Share;
	};
}

// ---- The bank ------------------------------------------------------------------------------------------------------------------

TSharedRef<SWidget> AVillageController::MakeBank()
{
	using namespace VillageScreen;
	constexpr float Whole = 820.0f, GolemWide = 150.0f, WorkerWide = 248.0f, CellGap = 8.0f, Swatch = 22.0f;
	const FMargin RowPad(10, 3);
	TWeakObjectPtr<AVillageController> Me(this);
	const auto Keeps = [Me](TFunction<FString(AVillageGolemKeeper&)> Says) { return [Me, Says] { return Me.IsValid() && Me->Keeper ? Says(*Me->Keeper) : FString(); }; };
	// A place where a golem or a worker is made: the button while that can be done, and otherwise what is in the way, in a word.
	// An account with nothing in it says nothing: its price is in the head of the column.
	const auto Cell = [&](village::Stock S, bool bWorker, float Width, const FString& Label, const FString& Tip)
	{
		const auto Can = [Me, S, bWorker] { return Me.IsValid() && Me->Keeper && Me->Keeper->CanMake(S, bWorker); };
		const TSharedRef<SButton> Make = SNew(SButton).HAlign(HAlign_Center).VAlign(VAlign_Center).ContentPadding(FMargin(8, 4))
			.Visibility_Lambda([Can] { return Can() ? EVisibility::Visible : EVisibility::Collapsed; })
			// The bank shuts also where there was no room for one: the note that says so is drawn on the playing screen.
			.OnClicked_Lambda([Me, S, bWorker] { if (Me.IsValid()) { Me->MakeGolem(S, bWorker); Me->SetBankOpen(false); } return FReply::Handled(); })
			[Line(Label, Look::Ink)];
		if (!Tip.IsEmpty()) Make->SetToolTipText(FText::FromString(Tip));
		return SNew(SBox).WidthOverride(Width).MinDesiredHeight(Look::RowHigh)
		[
			SNew(SOverlay)
			+ SOverlay::Slot()[Make]
			+ SOverlay::Slot().HAlign(HAlign_Center).VAlign(VAlign_Center)
			[
				SNew(STextBlock).Font(Look::Small()).ColorAndOpacity(Look::Faint).Visibility(EVisibility::HitTestInvisible)
					.Text_Lambda([Me, S, bWorker]
					{
						FString Why;
						if (Me.IsValid() && Me->Keeper && Me->Keeper->Kg(S) >= Look::LeastKg) Me->Keeper->CanMake(S, bWorker, &Why);
						return FText::FromString(Why);
					})
			]
		];
	};
	const TSharedRef<SVerticalBox> Rows = SNew(SVerticalBox);
	// The heads of the columns, over the rows' own widths.
	Rows->AddSlot().AutoHeight().Padding(FMargin(RowPad.Left, 0, RowPad.Right, 4))
	[
		SNew(SHorizontalBox)
		+ SHorizontalBox::Slot().FillWidth(1.0f).HAlign(HAlign_Right).Padding(FMargin(0, 0, 12, 0))[Line(TEXT("In the bank"), Look::Faint, Look::Small())]
		+ SHorizontalBox::Slot().AutoWidth()[SNew(SBox).WidthOverride(GolemWide).HAlign(HAlign_Center)[Line(FString::Printf(TEXT("Golem, %.0f kg"), village::GolemKg), Look::Faint, Look::Small())]]
		+ SHorizontalBox::Slot().AutoWidth().Padding(FMargin(CellGap, 0, 0, 0))[SNew(SBox).WidthOverride(WorkerWide).HAlign(HAlign_Center)[Line(FString::Printf(TEXT("Worker, %.0f kg"), village::WorkerKg), Look::Faint, Look::Small())]]
	];
	for (int32 I = 0; I < village::NumStocks; ++I)
	{
		const village::Stock S = (village::Stock)I;
		static const TCHAR *Tools[] = { TEXT("hammer"), TEXT("pickaxe"), TEXT("axe") }, *WithTools[] = { TEXT("a hammer"), TEXT("a pickaxe"), TEXT("an axe") };
		const int32 With = (int32)village::toolOf(S);
		const auto Has = [Me, S] { return Me.IsValid() && Me->Keeper && Me->Keeper->Kg(S) >= Look::LeastKg; };
		const auto Tint = [Has] { return FSlateColor(Has() ? Look::Ink : Look::Faint); };
		const auto Share = [Me, S] { return Me.IsValid() && Me->Keeper ? (float)FMath::Clamp(Me->Keeper->Kg(S) / village::GolemKg, 0.0, 1.0) : 0.0f; };
		Rows->AddSlot().AutoHeight().Padding(FMargin(0, 1.5f))
		[
			SNew(SBorder).BorderImage(White()).Padding(RowPad)
				.BorderBackgroundColor_Lambda([Me, S] { return Me.IsValid() && Me->Keeper && Me->Keeper->CanMake(S, false) ? Look::RowLit : Look::Row; })
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[SNew(SBox).WidthOverride(Swatch).HeightOverride(Swatch)[Fill(StockColor(I))]]
				+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center).Padding(FMargin(12, 0))
				[
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight()
					[
						SNew(SHorizontalBox)
						+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom)[SNew(STextBlock).Font(Look::Body()).Text(FText::FromString(FString(village::nameOf(S)))).ColorAndOpacity_Lambda(Tint)]
						// How many there are of it.
						+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Bottom).Padding(FMargin(10, 0, 0, 1))
						[
							LineSaying(Keeps([S](AVillageGolemKeeper& K)
							{
								const int32 N = K.NumOf(S, false), M = K.NumOf(S, true);
								FString T = N ? FString::Printf(TEXT("%d golem%s"), N, N > 1 ? TEXT("s") : TEXT("")) : FString();
								if (M) T += FString::Printf(TEXT("%s%d worker%s"), N ? TEXT(", ") : TEXT(""), M, M > 1 ? TEXT("s") : TEXT(""));
								return T;
							}), Look::Faint, Look::Small())
						]
						+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom)[SNew(STextBlock).Font(Look::Body()).ColorAndOpacity_Lambda(Tint).Text_Lambda([Me, S] { return FText::FromString(Me.IsValid() && Me->Keeper ? Look::Kilos(Me->Keeper->Kg(S)) : FString()); })]
					]
					+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 4, 0, 0))
					[
						// How far it is to the next golem: a share of the track, so that full is full.
						SNew(SBox).HeightOverride(4)
						[
							SNew(SOverlay)
							+ SOverlay::Slot()[Fill(Look::Well)]
							+ SOverlay::Slot()
							[
								SNew(SHorizontalBox)
								+ SHorizontalBox::Slot().FillWidth(TAttribute<float>::CreateLambda(Share))[Fill(StockColor(I))]
								+ SHorizontalBox::Slot().FillWidth(TAttribute<float>::CreateLambda([Share] { return 1.0f - Share(); }))
							]
						]
					]
				]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[Cell(S, false, GolemWide, TEXT("Make a golem"), FString())]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(CellGap, 0, 0, 0))
				[
					Cell(S, true, WorkerWide, FString::Printf(TEXT("Make a worker with %s"), WithTools[With]),
						FString::Printf(TEXT("Looks for %s by itself, breaks it with its %s and brings it into the bank"), *FString(village::nameOf(S)).ToLower(), Tools[With]))
				]
			]
		];
	}
	return SheetOf(Whole,
		SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 0, 0, 10))
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Bottom)[Line(TEXT("The bank"), Look::Ink, Look::Title())]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom).Padding(FMargin(0, 0, 20, 3))[LineSaying(Keeps([](AVillageGolemKeeper& K) { return Look::Kilos(K.TotalKg()) + TEXT(" in all"); }), Look::Faint)]
			// The most there can be: said in the colour of what cannot be done once it is reached.
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom).Padding(FMargin(0, 0, 0, 3))
			[
				SNew(STextBlock).Font(Look::Body())
					.ColorAndOpacity_Lambda([Me] { return FSlateColor(Me.IsValid() && Me->Keeper && Me->Keeper->NumAll() >= AVillageGolemKeeper::Most ? Look::Warn : Look::Faint); })
					.Text_Lambda([Me] { return FText::FromString(Me.IsValid() && Me->Keeper ? FString::Printf(TEXT("%d of %d golems, %d of %d workers"), Me->Keeper->NumAll(), AVillageGolemKeeper::Most, Me->Keeper->NumWorkers(), AVillageGolemKeeper::MostWorkers) : FString()); })
			]
		]
		+ SVerticalBox::Slot().AutoHeight()[Rows]
		+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 10, 0, 10))
		[
			Para(TEXT("F takes a loose piece into the bank, for four fifths of its weight. A worker looks for more of its stuff by itself. With the hands (4) a golem can be picked up, and F turns it back into what it cost."), Look::Faint, Whole)
		]
		+ SVerticalBox::Slot().AutoHeight()
		[
			SNew(SHorizontalBox)
			// What a press does; and where there is nobody to tell, the way back has the whole width.
			+ SHorizontalBox::Slot().FillWidth(TAttribute<float>::CreateLambda([Me] { return Me.IsValid() && Me->Keeper && Me->Keeper->NumGolems() ? 1.0f : 0.0f; }))
			[
				SNew(SBox).Padding(FMargin(0, 0, 8, 0)).MinDesiredHeight(Look::RowHigh).Visibility_Lambda([Me] { return Me.IsValid() && Me->Keeper && Me->Keeper->NumGolems() ? EVisibility::Visible : EVisibility::Collapsed; })
				[
					ButtonSaying(Keeps([](AVillageGolemKeeper& K) { return FString(K.IsFollowing() ? TEXT("Tell the golems to stay here") : TEXT("Tell the golems to come along")); }), [Me] { if (Me.IsValid()) Me->TellGolems(); })
				]
			]
			+ SHorizontalBox::Slot().FillWidth(1.0f)[SNew(SBox).MinDesiredHeight(Look::RowHigh)[Button(TEXT("Back (B)"), [Me] { if (Me.IsValid()) Me->SetBankOpen(false); })]]
		]);
}

// ---- The sheets that ask -------------------------------------------------------------------------------------------------------

TSharedRef<SWidget> AVillageController::MakeModes()
{
	TWeakObjectPtr<AVillageController> Me(this);
	const FVillageWords& Words = VillageWords(Village.IsValid() ? Village->PlaceKind : EVillagePlace::Village);
	const bool bPlaces = Village.IsValid() && Village->GetTextures() && Village->GetTextures()->HasTown();
	return VillageScreen::Asking(TEXT("How do you want to play?"), {},
		{ { FString::Printf(TEXT("Free %s"), Words.Noun), TEXT("Break, salvage, build and keep golems, with all the time in the world."), [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); } },
		  { TEXT("Wrecking day"), FString::Printf(TEXT("Ten minutes. You begin with light tools, and what you break lets you go bigger, up to powder and boulders from the sky. More jobs are open than you can do, each with its own clock. The day has a bank of its own: what you have in the free %s stays safe."), Words.Noun),
		    [Me] { if (Me.IsValid() && Me->Village.IsValid()) Me->AskPlace(Me->Village->Seed, true); } } },
		bPlaces ? TEXT("The menu (E) leads to other places, villages and office parks, at any time.") : TEXT("The menu (E) leads to other places at any time."));
}

/** Before a new world is made: of which kind it is to be, a button for each. */
TSharedRef<SWidget> AVillageController::MakePlaces()
{
	TWeakObjectPtr<AVillageController> Me(this);
	static const TCHAR* About[] = {
		TEXT("Houses, barns and garden walls of brick, stone and timber under roofs of tile and slate."),
		TEXT("Blocks on frames of concrete, with glass, brick and thin concrete between the columns, around a plaza.") };
	static_assert(UE_ARRAY_COUNT(About) == (int32)village::Place::Count, "a word on every kind of place");
	TArray<VillageScreen::FChoice> Choices;
	for (int32 K = 0; K < (int32)village::Place::Count; ++K)
	{
		const EVillagePlace Kind = (EVillagePlace)K;
		Choices.Add({ FString(VillageWords(Kind).A), FString(About[K]), [Me, Kind]
		{
			if (!Me.IsValid()) return;
			if (Me->Wanted.bRush) Me->PlayRushIn(Kind, Me->Wanted.Seed); else Me->NewPlace(Kind, Me->Wanted.Seed);
		} });
	}
	PlacesOffered = Choices.Num();
	Choices.Add({ TEXT("Stay here (E)"), FString(), [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); } });
	return VillageScreen::Asking(TEXT("What kind of place?"), {}, Choices);
}

TSharedRef<SWidget> AVillageController::MakeOver()
{
	TWeakObjectPtr<AVillageController> Me(this);
	static const TCHAR* Ranks[] = { TEXT("Apprentice"), TEXT("Wrecker"), TEXT("Foreman"), TEXT("Master wrecker"), TEXT("Earthquake") };
	static_assert(UE_ARRAY_COUNT(Ranks) == sizeof(FVillageRush::FNumbers::RankAt) / sizeof(double) + 1, "a name for every rank");
	const double P = Over.Points;
	const FVillageWords& Words = VillageWords(Over.Key.Place);
	return VillageScreen::Asking(FString::Printf(TEXT("%.0f %s: %s"), P, P == 1.0 ? TEXT("point") : TEXT("points"), Ranks[FVillageRush::RankOf(Over.Key.Place, P)]),
		{ P > Over.Best ? (Over.Best > 0.0 ? FString::Printf(TEXT("Your best day%s so far. The one before had %.0f points."), Words.InOne, Over.Best) : FString::Printf(TEXT("Your first day%s."), Words.InOne)) : P > Over.BestHere ? FString::Printf(TEXT("Your best day in this %s. Your best %s has %.0f points."), Words.Noun, Words.Anywhere, Over.Best) : FString::Printf(TEXT("Your best day here has %.0f points, your best %s %.0f."), Over.BestHere, Words.Anywhere, Over.Best),
		  FString::Printf(TEXT("%d %s done, %d missed"), Over.Won, Over.Won == 1 ? TEXT("job") : TEXT("jobs"), Over.Missed),
		  FString::Printf(TEXT("%s broken, %d %s, level %d of %d"), *FVillageRush::Weight(Over.Broken), Over.Blasts, Over.Blasts == 1 ? TEXT("blast") : TEXT("blasts"), Over.Level, FVillageRush::MostLevel) },
		{ { TEXT("Another day here"), FString(), [Me] { if (Me.IsValid()) Me->PlayRushIn(Me->Over.Key.Place, Me->Over.Key.Seed); } },
		  { TEXT("Another day in another place"), FString(), [Me] { if (Me.IsValid()) Me->AskPlace((int64)(FMath::Rand32() % 1000000), true); } },
		  { TEXT("Look around at what is left"), FString(), [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); } },
		  { FString::Printf(TEXT("Back to the free %s"), VillageWords(FreeKey.Place).Noun), FString(), [Me] { if (Me.IsValid()) Me->PlayFree(); } } });
}

// ---- The menu ------------------------------------------------------------------------------------------------------------------

TSharedRef<SWidget> AVillageController::MakeMenu()
{
	using namespace VillageScreen;
	TWeakObjectPtr<AVillageController> Me(this);
	const FVillageWords& Words = VillageWords(Village.IsValid() ? Village->PlaceKind : EVillagePlace::Village);
	const auto Slider = [&](const TCHAR* Name, double AVillageController::* Value)
	{
		return Row(LineSaying([Me, Value, Name] { return Me.IsValid() ? FString::Printf(TEXT("%s: %.0f%%"), Name, 100.0 * (Me.Get()->*Value)) : FString(); }, Look::Ink),
			SNew(SSlider).Value((float)(0.5 + 0.25 * FMath::Log2(this->*Value))).OnValueChanged_Lambda([Me, Value](float V) { if (Me.IsValid()) Me.Get()->*Value = FMath::Pow(2.0, 4.0 * (V - 0.5)); }),
			VAlign_Center, VAlign_Center);
	};
	const TSharedRef<SEditableTextBox> Seed = SNew(SEditableTextBox).Font(Look::Body()).Text(FText::FromString(LexToString(Village.IsValid() ? Village->Seed : 1)));
	const auto Go = [Me, Seed]
	{
		if (!Me.IsValid()) return;
		// Any words will do for a seed: a number is taken as it is, the rest by its hash.
		const FString Text = Seed->GetText().ToString().TrimStartAndEnd();
		const int64 Number = Text.IsNumeric() ? FCString::Atoi64(*Text) : (int64)(village::hashOf(FCrc::StrCrc32(*Text), 17) >> 16);
		Me->AskPlace(Number, false);
	};
	const TSharedRef<SVerticalBox> Rows = SNew(SVerticalBox);
	const auto Add = [&](const TSharedRef<SWidget>& What, const FMargin& Pad = Look::RowGap) { Rows->AddSlot().AutoHeight().Padding(Pad)[What]; };
	const auto Wide = [](const TSharedRef<SWidget>& What) { return SNew(SBox).MinDesiredHeight(Look::RowHigh)[What]; };
	const FMargin Group(0, Look::GroupGap, 0, 4);
	// The place: its name, and under it what the loading screen called it.  A place that is being made has no name yet, and the
	// menu may be opened meanwhile: it must not go on showing the name of the place before.
	Add(SNew(STextBlock).Font(Look::Title()).ColorAndOpacity(Look::Ink).Text_Lambda([V = Village]
	{
		const AVillageActor* A = V.Get();
		return FText::FromString(!A ? FString(TEXT("Village")) : A->IsReady() ? A->GetPlaceName() : FString(VillageWords(A->PlaceKind).Abandoned));
	}), FMargin(0));
	const bool bDayRuns = bRushDue && (Rush.IsValid() || !bArrived);            // or its place is still being made
	Add(LineSaying([V = Village, Day = FString(bDayRuns ? TEXT(", on a wrecking day") : bRushDue ? TEXT(", after a wrecking day") : TEXT(""))]
	{
		const AVillageActor* A = V.Get();
		return A ? FString::Printf(TEXT("%s %lld%s"), VillageWords(A->PlaceKind).Called, A->Seed, *Day) : FString();
	}, Look::Faint, Look::Small()), FMargin(0, 2, 0, 10));
	// The other way to play.
	Add(Wide(Button(bRushDue ? FString::Printf(TEXT("Back to the free %s"), VillageWords(FreeKey.Place).Noun) : FString(TEXT("Play a wrecking day")),
		[Me] { if (Me.IsValid() && Me->Village.IsValid()) { if (Me->bRushDue) Me->PlayFree(); else Me->AskPlace(Me->Village->Seed, true); } })));

	Add(Heading(TEXT("Another place")), Group);
	Add(Para(FString::Printf(TEXT("A number or any words: the same seed gives the same %s, its land, its %s and their textures."), Words.Noun, Words.Houses), Look::Faint, Look::Wide));
	Add(Row(Seed, Button(TEXT("Go to this place"), Go), VAlign_Fill));
	Add(Wide(Button(TEXT("Go to a random place"), [Me] { if (Me.IsValid()) Me->AskPlace((int64)(FMath::Rand32() % 1000000), false); })));

	Add(Heading(TEXT("Settings")), Group);
	Add(Slider(TEXT("Mouse, left and right"), &AVillageController::MouseSpeedX));
	Add(Slider(TEXT("Mouse, up and down"), &AVillageController::MouseSpeedY));
	// How fast it runs, where something is drawn: behind the loading screen nothing is, and the rate is held down on purpose.
	Add(Row(LineSaying([Me]
		{
			if (!Me.IsValid()) return FString();
			const TCHAR* Which = Me->IsFastGraphics() ? TEXT("Fast") : TEXT("Full");
			return Me->IsLoadingShown() ? FString::Printf(TEXT("%s graphics"), Which) : FString::Printf(TEXT("%s graphics, %.0f frames a second"), Which, Me->GetFramesPerSecond());
		}, Look::Ink),
		ButtonSaying([Me] { return FString(Me.IsValid() && Me->IsFastGraphics() ? TEXT("Switch to full") : TEXT("Switch to fast")); }, [Me] { if (Me.IsValid()) Me->SetFastGraphics(!Me->IsFastGraphics()); })));
	// What the networks run on, as it is and not as it was asked for: a card that cannot run them leaves them on the processor.
	// The button changes what is asked for, which the village takes only between two places: while one is made it says so.
	Add(Row(LineSaying([Me]
		{
			if (!Me.IsValid() || !Me->Village.IsValid()) return FString();
			const FVillageTextures* Textures = Me->Village->GetTextures();
			if (Textures && Textures->IsOnCard()) return FString(TEXT("Networks run on the graphics card"));
			return FString(Me->Village->AreNetworksOnCard() ? TEXT("Networks run on the processor: the graphics card cannot run them here") : TEXT("Networks run on the processor"));
		}, Look::Ink),
		ButtonSaying([Me]
			{
				if (!Me.IsValid() || !Me->Village.IsValid()) return FString();
				if (Me->Village->IsLoading()) return FString(TEXT("Once the place is made"));
				return FString(Me->Village->AreNetworksOnCard() ? TEXT("Use the processor") : TEXT("Use the graphics card"));
			},
			[Me] { if (Me.IsValid() && Me->Village.IsValid() && !Me->Village->IsLoading()) Me->Village->SetNetworksOnCard(!Me->Village->AreNetworksOnCard()); })));

	Add(Heading(TEXT("Keys")), Group);
	TArray<FKeyLine> Lines = {
		{ TEXT("W A S D, Space"), TEXT("walk, jump") },
		{ TEXT("Shift, Ctrl"), TEXT("run, crouch") },
		{ TEXT("1 2 3 4, wheel"), TEXT("hammer, pickaxe, axe, hands") },
		{ TEXT("Left click"), FString::Printf(TEXT("strike; with the hands: pick up, put down, open doors, pull %s out"), Words.Loose) },
		{ TEXT("Right click"), TEXT("strike hard; with the hands: push or throw") },
		{ TEXT("5"), TEXT("build with what is in the bank") },
		{ TEXT("F"), TEXT("salvage: what is loose goes into the bank") },
		{ TEXT("B"), TEXT("the bank") },
		{ TEXT("G"), TEXT("golems come along or stay") } };
	if (bDayRuns)
	{
		Lines.Add({ TEXT("Q, X"), TEXT("throw powder, call a boulder") });
		Lines.Add({ TEXT("H"), TEXT("hand an order over from the bank") });
		Lines.Add({ TEXT("7 8 9"), TEXT("choose a gift of a new level") });
	}
	Lines.Add({ TEXT("E"), TEXT("this menu") });
	Add(KeyTable(Lines));

	Add(SNew(SHorizontalBox)
		+ SHorizontalBox::Slot().FillWidth(1.0f).Padding(FMargin(0, 0, 8, 0))[Wide(Button(TEXT("Back (E)"), [Me] { if (Me.IsValid()) Me->SetMenuOpen(false); }))]
		+ SHorizontalBox::Slot().FillWidth(1.0f)[Wide(Button(TEXT("Quit"), [Me] { if (Me.IsValid()) UKismetSystemLibrary::QuitGame(Me.Get(), Me.Get(), EQuitPreference::Quit, false); }))],
		FMargin(0, Look::GroupGap, 0, 0));
	return SheetOf(Look::Wide, Rows);
}

// ---- The loading screen --------------------------------------------------------------------------------------------------------

TSharedRef<SWidget> AVillageController::MakeLoading()
{
	using namespace VillageScreen;
	const FSlateFontInfo Name = FCoreStyle::GetDefaultFontStyle("Bold", 34);      // the one thing larger than a title
	TWeakObjectPtr<AVillageController> Me(this);
	const auto Says = [Me](TFunction<FString(const AVillageActor&)> Say) { return [Me, Say] { const AVillageActor* V = Me.IsValid() ? Me->GetVillage() : nullptr; return V ? Say(*V) : FString(); }; };
	const auto Done = [Me] { double Left; const AVillageActor* V = Me.IsValid() ? Me->GetVillage() : nullptr; return V ? (float)V->GetTextureProgress(Left) : 0.0f; };
	const auto State = [](const AVillageActor& V)
	{
		double Left = 0.0;
		const double Share = V.GetTextureProgress(Left);
		if (!V.IsReady()) return FString::Printf(TEXT("Building the %s"), VillageWords(V.PlaceKind).Houses);
		if (V.GetTexturesDone() >= V.GetTexturesDue()) return FString(TEXT("Ready"));
		FString Text = FString::Printf(TEXT("Making its textures: %.0f%%"), 100.0 * Share);
		if (const int32 S = 5 * FMath::CeilToInt32(Left / 5.0); Left > 0.0) Text += S < 60 ? FString::Printf(TEXT(", about %d seconds left"), S) : FString::Printf(TEXT(", about %d min %d s left"), S / 60, S % 60);
		return Text;
	};
	return SNew(SBorder).BorderImage(White()).BorderBackgroundColor(Look::Well).HAlign(HAlign_Center).VAlign(VAlign_Center)
	[
		// With the menu or a sheet open over it, only the dark is left of it: its words would stand around the sheet.
		SNew(SBox).WidthOverride(Look::Wide).Visibility_Lambda([Me] { return Me.IsValid() && Me->IsMenuOpen() ? EVisibility::Hidden : EVisibility::HitTestInvisible; })
		[
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Font(Name).ColorAndOpacity(Look::Ink).WrapTextAt(Look::Wide).Text_Lambda([Says] { return FText::FromString(Says([](const AVillageActor& V) { return V.IsReady() ? V.GetPlaceName() : FString(VillageWords(V.PlaceKind).Abandoned); })()); })]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 0, 0, 22))[LineSaying(Says([](const AVillageActor& V) { return FString::Printf(TEXT("%s %lld"), VillageWords(V.PlaceKind).Called, V.Seed); }), Look::Faint)]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 7))[SNew(SBox).HeightOverride(8)[SNew(SShiningBar).Share(TAttribute<float>::CreateLambda(Done))]]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 7))[LineSaying(Says(State), Look::Ink)]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 26, 0, 7))
			[
				SNew(STextBlock).Font(Look::Body()).ColorAndOpacity(Look::Faint).WrapTextAt(Look::Wide)
					.Text_Lambda([Says] { return FText::FromString(Says([](const AVillageActor& V) { return FString::Printf(TEXT("The %s of a new seed are made here, on this computer. They are kept, so the same seed opens at once next time."), VillageWords(V.PlaceKind).Stuffs); })()); })
			]
			+ SVerticalBox::Slot().AutoHeight().Padding(FMargin(0, 7))[Para(TEXT("W A S D walk, Space jumps, left click strikes, right click strikes hard, 1 to 4 change tools, 5 builds, F salvages, B is the bank. E opens the menu, also from here."), Look::Faint, Look::Wide)]
		]
	];
}

// ---- While one plays -----------------------------------------------------------------------------------------------------------

void AVillageHUD::DrawHUD()
{
	Super::DrawHUD();
	const AVillageController* C = Cast<AVillageController>(GetOwningPlayerController());
	const AVillageActor* V = C ? C->GetVillage() : nullptr;
	if (!Canvas) return;
	const float W = Canvas->ClipX, H = Canvas->ClipY, S = FMath::Max(0.6f, H / 1080.0f);
	const FVillagePen Pen(*this, W, H, S);
	if (!V || !V->IsReady())
	{
		DrawRect(Look::Well, 0, 0, W, H);
		if (!V) Pen.Middle(TEXT("There is no village in this level"), 0.5f * W, 0.46f * H, Look::Clock, Look::Ink, Pen.Large);
		return;
	}
	// Nothing of this behind the loading screen, the menu, a sheet or the bank: not the name of the place either, which stood as a
	// ghost over a sheet.  It is counted from when the sheet that asks how to play is shut.
	if (C->IsLoadingShown() || C->IsMenuOpen()) return;
	const float Cx = 0.5f * W, Cy = 0.5f * H;
	// The name of the place, for a few seconds.
	const double Here = C->SinceArrival();
	if (Here < 6.0)
	{
		const float A = (float)FMath::Clamp(FMath::Min(Here / 0.8, (6.0 - Here) / 1.5), 0.0, 1.0);
		Pen.Middle(V->GetPlaceName(), Cx, 0.20f * H, Look::Headline, Look::Faded(Look::Ink, A), Pen.Large);
		Pen.Middle(FString::Printf(TEXT("%s %lld"), VillageWords(V->PlaceKind).Called, V->Seed), Cx, 0.20f * H + 62.0f * S, Look::Text, Look::Faded(Look::Ink, 0.8f * A));
	}
	// A star of light with four long points, and a soft round middle.
	const auto Star = [&](const AVillageController::FGlint& G, float Px, const FLinearColor& Color)
	{
		if (G.Bright <= 0.01f) return;
		const FVector P = Project(G.At);
		if (P.Z <= 0.0) return;
		const FVector2D Mid(P.X, P.Y);
		const float R = Px * S * G.Size * (0.45f + 0.55f * G.Bright);
		const FLinearColor In(Color.R, Color.G, Color.B, G.Bright), Off(Color.R, Color.G, Color.B, 0.0f);
		TArray<FCanvasUVTri> Tris;
		const auto Add = [&](const FVector2D& B, const FVector2D& D, const FLinearColor& Core)
		{
			FCanvasUVTri& Q = Tris.AddDefaulted_GetRef();
			Q.V0_Pos = Mid; Q.V1_Pos = B; Q.V2_Pos = D;
			Q.V0_Color = Core; Q.V1_Color = Off; Q.V2_Color = Off;
		};
		const auto At = [&](float Angle, float Far) { return Mid + FVector2D(FMath::Cos(Angle), FMath::Sin(Angle)) * Far; };
		for (int32 K = 0; K < 4; ++K)
		{
			const float A = G.Turn + K * UE_HALF_PI, Far = K % 2 ? 0.72f * R : R;
			Add(At(A, Far), At(A + 0.5f * UE_HALF_PI, 0.13f * R), In);
			Add(At(A, Far), At(A - 0.5f * UE_HALF_PI, 0.13f * R), In);
		}
		const FLinearColor Soft(In.R, In.G, In.B, 0.75f * In.A);
		for (int32 K = 0; K < 14; ++K) Add(At(K * UE_TWO_PI / 14, 0.30f * R), At((K + 1) * UE_TWO_PI / 14, 0.30f * R), Soft);
		FCanvasTriangleItem Item(Tris, GWhiteTexture);
		Item.BlendMode = SE_BLEND_Translucent;
		Canvas->DrawItem(Item);
	};
	Star(C->GetHeadGlint(), 78.0f, FLinearColor(1.0f, 0.97f, 0.90f));
	Star(C->GetBlowGlint(), 100.0f, FLinearColor(1.0f, 0.90f, 0.70f));
	// The edges of what would be built.
	FTransform BoxAt;
	FVector BoxSize;
	if (bool bFits = false; C->GetBuildBox(BoxAt, BoxSize, bFits))
	{
		const FLinearColor Edge = Look::Faded(bFits ? FLinearColor(0.45f, 1.0f, 0.45f) : Look::Red, 0.9f);
		FVector P[8];
		for (int32 K = 0; K < 8; ++K) P[K] = Project(BoxAt.TransformPosition(FVector((K & 1 ? 0.5 : -0.5) * BoxSize.X, (K & 2 ? 0.5 : -0.5) * BoxSize.Y, K & 4 ? BoxSize.Z : 0.0)));
		for (int32 K = 0; K < 8; ++K) for (const int32 Bit : { 1, 2, 4 }) if (!(K & Bit) && P[K].Z > 0.0 && P[K | Bit].Z > 0.0) DrawLine(P[K].X, P[K].Y, P[K | Bit].X, P[K | Bit].Y, Edge, FMath::Max(1.5f, 2.5f * S));
	}
	// The tools: a row of plates along the lower border.  Everything else at that border takes its place from them.
	const float Bw = Look::ToolWide * S, Bh = Look::ToolHigh * S, Gap = Look::Gap * S, Pad = Look::Pad * S;
	const float X0 = 0.5f * (W - 5 * Bw - 4 * Gap), Y0 = Look::ToolTop(H, S), TextHigh = (float)Pen.SizeOf(TEXT("Ag"), Look::Text).Y;
	const FVillageRush* R = C->GetRush();
	if (R)
	{
		for (const FVillageRush::FFlash& F : R->Flashes)
		{
			AVillageController::FGlint G;
			G.At = F.At; G.Bright = (float)FMath::Square(1.0 - F.Age / 0.35); G.Size = (float)(2.2 * F.Size * FMath::Clamp(900.0 / FMath::Max(200.0, FVector::Dist(F.At, C->PlayerCameraManager->GetCameraLocation())), 0.25, 3.0)); G.Turn = 0.4f;
			Star(G, 130.0f, FLinearColor(1.0f, 0.72f, 0.36f));
		}
		R->Draw(*this, W, H, S);
	}
	// The cross in the middle.
	const float L = 9.0f * S, T = FMath::Max(1.0f, 2.0f * S);
	const FLinearColor Cross(1, 1, 1, 0.8f), Dark(0, 0, 0, 0.35f);
	DrawRect(Dark, Cx - L - 1, Cy - 0.5f * T - 1, 2 * L + 2, T + 2);
	DrawRect(Dark, Cx - 0.5f * T - 1, Cy - L - 1, T + 2, 2 * L + 2);
	DrawRect(Cross, Cx - L, Cy - 0.5f * T, 2 * L, T);
	DrawRect(Cross, Cx - 0.5f * T, Cy - L, T, 2 * L);
	// Under it, what is ahead: what it is, and under that what the keys do with it.
	float Under = Cy + 30.0f * S;
	if (!C->GetHint().IsEmpty()) Under += Pen.Boxed(C->GetHint(), Cx, Under, Look::Text, C->IsHintBad() ? Look::Warn : Look::Ink) + 3.0f * S;
	if (!C->GetHintKeys().IsEmpty()) Pen.KeyStrip(C->GetHintKeys(), Cx, Under);

	static const TCHAR* Names[] = { TEXT("Hammer"), TEXT("Pickaxe"), TEXT("Axe"), TEXT("Hands"), TEXT("Build") };
	for (int32 I = 0; I < 5; ++I)
	{
		const bool bOn = C->IsBuilding() ? I == 4 : (int32)C->GetTool() == I;
		const float X = X0 + I * (Bw + Gap);
		DrawRect(bOn ? Look::Chosen : Look::Chip, X, Y0, Bw, Bh);
		const FString Pair = FString::Printf(TEXT("%d|%s"), I + 1, Names[I]);
		Pen.Keys(Pair, X + 0.5f * (Bw - Pen.KeysWide(Pair, Look::Text)), Y0 + 0.5f * (Bh - TextHigh), Look::Text, 1.0f, bOn ? Look::OnChosen : Look::Gold, bOn ? Look::OnChosen : Look::Ink);
	}
	// The bank, at the right end of that row: how much there is, and who is with you.
	if (const AVillageGolemKeeper* K = C->GetKeeper(); K && (K->TotalKg() > 0.0 || K->NumGolems() > 0))
	{
		const float Right = W - Look::Edge * S;
		const auto Plate = [&](const FString& Pairs, float RightEnd, float Y)
		{
			const float Pw = Pen.KeysWide(Pairs, Look::Text) + 2.0f * Pad;
			Pen.Plate(RightEnd - Pw, Y, Pw, Bh);
			Pen.Keys(Pairs, RightEnd - Pw + Pad, Y + 0.5f * (Bh - TextHigh), Look::Text);
			return RightEnd - Pw;
		};
		float Top = Y0;
		const float BankLeft = Plate(TEXT("B|Bank ") + Look::Kilos(K->TotalKg()), Right, Y0);
		if (const int32 N = K->NumGolems())
		{
			const FString Golems = FString::Printf(TEXT("G|%d golem%s %s"), N, N > 1 ? TEXT("s") : TEXT(""), K->IsFollowing() ? (N > 1 ? TEXT("come along") : TEXT("comes along")) : (N > 1 ? TEXT("stay here") : TEXT("stays here")));
			// Beside the bank, or over it where the tools leave no room for both.
			if (BankLeft - Gap - Pen.KeysWide(Golems, Look::Text) - 2.0f * Pad > X0 + 5 * Bw + 4 * Gap + 2.0f * Gap) Plate(Golems, BankLeft - Gap, Y0);
			else { Top = Y0 - Gap - Bh; Plate(Golems, Right, Top); }
		}
		// After something has come in or gone out: of what there is how much, as one list over them.
		if (const double Ago = C->SinceBanked(); Ago < 5.0)
		{
			struct FRow { FString Name, Kg; bool bEnough; };
			TArray<FRow> List;
			float NameWide = 0.0f, KgWide = 0.0f;
			for (int32 I = 0; I < village::NumStocks; ++I)
				if (const double Kg = K->Kg((village::Stock)I); Kg >= Look::LeastKg)
				{
					const FRow& Q = List.Add_GetRef({ FString(village::nameOf((village::Stock)I)), Look::Kilos(Kg), Kg >= village::GolemKg });
					NameWide = FMath::Max(NameWide, Pen.WidthOf(Q.Name, Look::Fine)); KgWide = FMath::Max(KgWide, Pen.WidthOf(Q.Kg, Look::Fine));
				}
			if (List.Num())
			{
				const float A = (float)FMath::Clamp(5.0 - Ago, 0.0, 1.0), Rh = 22.0f * S, Lw = NameWide + 16.0f * S + KgWide + 2.0f * Pad, Lh = List.Num() * Rh + 12.0f * S, Ly = Top - Gap - Lh;
				Pen.Plate(Right - Lw, Ly, Lw, Lh, A);
				for (int32 I = 0; I < List.Num(); ++I)
				{
					const FLinearColor Color = Look::Faded(List[I].bEnough ? Look::Gold : Look::Ink, A);
					const float Y = Ly + 6.0f * S + I * Rh + 0.5f * (Rh - (float)Pen.SizeOf(TEXT("Ag"), Look::Fine).Y);
					Pen.Write(List[I].Name, Right - Lw + Pad, Y, Look::Fine, Color);
					Pen.Write(List[I].Kg, Right - Pad - Pen.WidthOf(List[I].Kg, Look::Fine), Y, Look::Fine, Color);
				}
			}
		}
	}
	// What has just happened, over the cross: each line on a plate of its own, the newest lowest.
	float Up = Cy - 66.0f * S;
	for (int32 I = C->GetNotes().Num() - 1; I >= 0; --I)
	{
		const AVillageController::FNote& N = C->GetNotes()[I];
		double Ago = GetWorld()->GetTimeSeconds() - N.At;
		if (Ago > 0.3) Ago = FMath::Max(0.3, Ago - N.Stays);
		if (Ago > 2.6) continue;
		const float A = (float)FMath::Clamp(FMath::Min(Ago / 0.1, (2.6 - Ago) / 0.6), 0.0, 1.0);
		Pen.Boxed(N.Text, Cx, Up - (float)(22.0 * S * FMath::Min(1.0, Ago * 4.0)), Look::Text, Look::Faded(N.Color, A));
		Up -= 32.0f * S;
	}
	// Over the tools, and over the day's powder if there is any: what the keys do in the state one is in (building, carrying), and
	// on arrival the keys of the game, until one has had time to read them.
	const float StripY = Look::LineOver(H, S, R && R->HasPowder() ? 2 : 1);
	if (!C->GetStateKeys().IsEmpty()) Pen.KeyStrip(C->GetStateKeys(), Cx, StripY);
	else if (Here < 14.0) Pen.KeyStrip(VillageScreen::Keys, Cx, StripY, (float)FMath::Clamp(0.5 * (14.0 - Here), 0.0, 1.0));
}
