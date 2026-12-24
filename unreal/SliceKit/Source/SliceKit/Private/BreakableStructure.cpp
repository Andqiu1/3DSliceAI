#include "BreakableStructure.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/StaticMesh.h"
#include "EngineUtils.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "SliceKitActors.h"
#include "UObject/ConstructorHelpers.h"

using namespace village;

static_assert((int32)EBreakMaterial::WhiteBrick + 1 == (int32)NumVillageMaterials, "EBreakMaterial lists the village's materials in their order");
static_assert((int32)EBreakableHouse::Shed == (int32)BuildingType::Shed, "EBreakableHouse lists the village's houses in their order");

namespace
{
	V3 Plain(const FVector& V) { return { V.X, V.Y, V.Z }; }
	FVector Vec(const V3& V) { return FVector(V.x, V.y, V.z); }

	/** A part as the village's code has it, in the actor's axes. */
	Panel PanelOf(const FBreakablePart& Part)
	{
		const bool bFlat = Part.Shape == EBreakableShape::Roof || Part.Shape == EBreakableShape::Floor;
		const auto Way = [&Part](const FVector& V) { return Plain(Part.Turn.RotateVector(V)); };
		Panel P;
		P.kind = Part.Shape == EBreakableShape::Roof ? Kind::Roof : Part.Shape == EBreakableShape::Floor ? Kind::Floor : Part.Shape == EBreakableShape::Beam ? Kind::Beam : Part.Shape == EBreakableShape::Fence ? Kind::Fence : Kind::Wall;
		P.origin = Plain(Part.Corner);
		P.U = Way(FVector::XAxisVector);
		P.V = Way(bFlat ? FVector::YAxisVector : FVector::ZAxisVector);
		P.N = Way(bFlat ? FVector::ZAxisVector : -FVector::YAxisVector);
		P.width = FMath::Clamp(Part.Size.X, 4.0, 3000.0);
		P.height = FMath::Clamp(Part.Size.Y, 4.0, 3000.0);
		P.thick = FMath::Clamp((double)Part.Thickness, 3.0, 80.0);
		P.front = (village::Material)Part.Front;
		P.back = (village::Material)Part.Back;
		P.core = (village::Material)Part.Inside;
		for (const FBreakableOpening& O : Part.Openings) P.openings.push_back({ O.At.X, O.At.Y, O.At.X + O.Size.X, O.At.Y + O.Size.Y });
		for (const FVector2D& T : Part.UpperEdge) P.top.push_back({ T.X, T.Y });
		P.grounded = Part.bOnGround;
		P.grainAlongU = Part.bGrainAlongWidth ? 1.0 : 0.0;
		P.moss = Part.Moss;
		P.raggedTop = Part.Crumbled;
		return P;
	}

	/** The boxes a part is about: strips between its openings, as high as its upper edge. */
	void BoxesOf(const Panel& P, TArray<FTransform>& Out)
	{
		TArray<double> Cuts = { 0.0, P.width };
		for (const village::Rect& O : P.openings) { Cuts.Add(FMath::Clamp(O.u0, 0.0, P.width)); Cuts.Add(FMath::Clamp(O.u1, 0.0, P.width)); }
		if (P.top.size()) for (int32 K = 1; K < 10; ++K) Cuts.Add(0.1 * K * P.width);
		Cuts.Sort();
		const FRotator Turn = FRotationMatrix::MakeFromXZ(Vec(P.U), Vec(P.V)).Rotator();
		const auto Add = [&](double U0, double U1, double V0, double V1)
		{
			if (U1 - U0 < 1.0 || V1 - V0 < 1.0) return;
			Out.Emplace(Turn, Vec(P.at(0.5 * (U0 + U1), 0.5 * (V0 + V1), 0.5 * P.thick)), FVector(U1 - U0, P.thick, V1 - V0) * 0.01);
		};
		for (int32 K = 0; K + 1 < Cuts.Num(); ++K)
		{
			const double Mid = 0.5 * (Cuts[K] + Cuts[K + 1]), Top = P.topAt(Mid);
			TArray<village::Rect> Here;
			for (const village::Rect& O : P.openings) if (O.u0 < Mid && Mid < O.u1) Here.Add(O);
			Here.Sort([](const village::Rect& A, const village::Rect& B) { return A.v0 < B.v0; });
			double From = 0.0;
			for (const village::Rect& O : Here) { Add(Cuts[K], Cuts[K + 1], From, FMath::Min(O.v0, Top)); From = FMath::Max(From, O.v1); }
			Add(Cuts[K], Cuts[K + 1], From, Top);
		}
	}
}

ABreakableStructure::ABreakableStructure()
{
	SliceKit::GiveMaterials(this);
	Place = CreateDefaultSubobject<USceneComponent>(TEXT("Place"));
	SetRootComponent(Place);
	Root->SetupAttachment(Place);
	Root->SetUsingAbsoluteLocation(true);
	Root->SetUsingAbsoluteRotation(true);
	Root->SetUsingAbsoluteScale(true);
#if WITH_EDITORONLY_DATA
	Preview = CreateEditorOnlyDefaultSubobject<UInstancedStaticMeshComponent>(TEXT("Preview"));
	if (Preview)
	{
		static ConstructorHelpers::FObjectFinder<UStaticMesh> Cube(TEXT("/Engine/BasicShapes/Cube"));
		Preview->SetStaticMesh(Cube.Object);
		Preview->SetupAttachment(Place);
		Preview->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		Preview->SetHiddenInGame(true);
		Preview->CastShadow = false;
		Preview->bIsEditorOnly = true;
	}
#endif
}

void ABreakableStructure::OnConstruction(const FTransform& Transform)
{
	Super::OnConstruction(Transform);
	if (!Preview || (GetWorld() && GetWorld()->IsGameWorld())) return;
	TArray<FTransform> Boxes;
	for (const Panel& P : MakePanels()) BoxesOf(P, Boxes);
	Preview->ClearInstances();
	Preview->AddInstances(Boxes, false);
}

std::vector<Panel> ABreakableStructure::MakePanels() const
{
	std::vector<Panel> Out;
	if (Form == EBreakableForm::House)
	{
		Plan One;
		One.makeHouse((uint64_t)(uint32)Variation, (BuildingType)House, Decay);
		return One.partsOf(0);
	}
	if (Form == EBreakableForm::Parts)
	{
		for (const FBreakablePart& P : Parts) Out.push_back(PanelOf(P));
		return Out;
	}
	FBreakablePart Wall;
	Wall.Corner = FVector(-0.5 * WallSize.X, -0.5 * WallThickness, 0.0);
	Wall.Size = WallSize;
	Wall.Thickness = WallThickness;
	Wall.Front = Wall.Back = Wall.Inside = WallMaterial;
	const bool bPlaster = WallMaterial == EBreakMaterial::ClayPlaster || WallMaterial == EBreakMaterial::GreyPlaster;
	if (bPlaster) Wall.Inside = EBreakMaterial::OldBrick;
	if (WallMaterial == EBreakMaterial::CutStone || WallMaterial == EBreakMaterial::MossyCutStone) Wall.Inside = EBreakMaterial::Rock;
	if (WallMaterial == EBreakMaterial::PaintedPlanks) Wall.Inside = EBreakMaterial::Pine;
	Wall.bGrainAlongWidth = false;                          // the boards of a wooden wall stand upright
	Wall.Openings = WallOpenings;
	Out.push_back(PanelOf(Wall));
	return Out;
}

TFunction<void(Plan&)> ABreakableStructure::GetPlanner() const
{
	std::vector<Panel> All = MakePanels();
	const FTransform At(GetActorRotation(), GetActorLocation());
	const auto Turn = [&At](V3& V) { V = Plain(At.TransformVectorNoScale(Vec(V))); };
	for (Panel& P : All)
	{
		P.origin = Plain(At.TransformPosition(Vec(P.origin)));
		Turn(P.U); Turn(P.V); Turn(P.N); Turn(P.shut); Turn(P.swing);
	}
	const bool bRooms = Form == EBreakableForm::House || (Form == EBreakableForm::Parts && bHasRooms);
	return [All = MoveTemp(All), Salt = hashOf((uint64_t)Seed, 71, (uint64_t)(uint32)Variation), bRooms, Ground = At.GetLocation().Z](Plan& Out) { Out.makeOf(Salt, All, bRooms, Ground); };
}

void ABreakableStructure::BeginPlay()
{
	OnBlow.AddUObject(this, &ABreakableStructure::Heard);
	Super::BeginPlay();
}

void ABreakableStructure::Rebuild() { if (HasActorBegunPlay()) Build(Seed); }

void ABreakableStructure::SetParts(const TArray<FBreakablePart>& NewParts)
{
	Form = EBreakableForm::Parts;
	Parts = NewParts;
	Rebuild();
}

void ABreakableStructure::Placed()
{
	SunClock = 0.0;
	Sun = FVector::ZeroVector;
	ReadSun();
	OnReady.Broadcast(this);
}

void ABreakableStructure::PiecesCameOff(int32 Num, const FVector& At) { OnBroke.Broadcast(Num, At); }

void ABreakableStructure::Heard(const FVector& At, int32 Of, double Power)
{
	// The village tells knocks of loose pieces from blows by their sign (AVillageActor::TickKnocks).
	const EBreakMaterial What = (EBreakMaterial)FMath::Clamp(Of, 0, (int32)NumVillageMaterials - 1);
	if (Power >= 0.0) OnStruck.Broadcast(At, What, (float)Power);
	else OnLanded.Broadcast(At, What, (float)FMath::Clamp(Power + 1.05, 0.0, 1.0));
}

/** The stones throw small shadows on each other: for them the material has to know where the level's sun stands. */
void ABreakableStructure::ReadSun()
{
	if (!GetMaterial()) return;
	const UDirectionalLightComponent* Best = nullptr;
	for (TActorIterator<ADirectionalLight> It(GetWorld()); It; ++It)
		if (const UDirectionalLightComponent* L = Cast<UDirectionalLightComponent>(It->GetLightComponent()); L && L->IsVisible() && (!Best || L->Intensity > Best->Intensity)) Best = L;
	const FVector To = Best ? -Best->GetDirection() : FVector(0.3, 0.2, 0.93);
	if (FVector::DotProduct(To, Sun) > 0.9998) return;
	Sun = To;
	GetMaterial()->SetVectorParameterValue(TEXT("Sun"), FLinearColor((float)To.X, (float)To.Y, (float)To.Z, 0.0f));
}

void ABreakableStructure::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	if (IsReady() && (SunClock += DeltaTime) > 1.0) { SunClock = 0.0; ReadSun(); }
}
