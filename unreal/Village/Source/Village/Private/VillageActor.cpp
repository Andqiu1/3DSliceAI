#include "VillageActor.h"

#include "Async/ParallelFor.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/CollisionProfile.h"
#include "Engine/SkyLight.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2DArray.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/Pawn.h"
#include "HAL/PlatformTime.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "PhysicsEngine/BodyInstance.h"
#include "VillageScenery.h"



using namespace village;

namespace
{
	FVector Vec(const V3& P) { return FVector(P.x, P.y, P.z); }
	V3 Plain(const FVector& P) { return { P.X, P.Y, P.Z }; }
	double Ms(double Since) { return 1000.0 * (FPlatformTime::Seconds() - Since); }
	Family FamilyOf(const Panel& P) { return stuffOf(P.core == Rock ? P.front : P.core).family; }
}

struct FVillageNewPiece
{
	std::shared_ptr<Slab> Part;
	FVillageMeshPtr Mesh;
	TArray<FVillageBox> Boxes;
	FVector Origin = FVector::ZeroVector, Speed = FVector::ZeroVector;
	double Volume = 0.0;
	int32 Panel = INDEX_NONE;
	bool bThrough = false;                        // knocked out of its wall, which must not hold it back
};

/** What a piece of work changed, for the game thread to put in place. */
struct FVillageNews
{
	TArray<TPair<int32, FVillageMeshPtr>> Groups;
	TArray<TPair<int32, TArray<FVillageBox>>> Bodies;
	TArray<FVillageNewPiece> Pieces;
	std::vector<Crumb> Crumbs;
	std::vector<int> Touched;                     // panels whose neighbours may have lost their support
	bool bMore = false;                           // something fell: look again
	double Milliseconds = 0.0;
	// Worked out ahead of a blow: the wall as it will be, and how often the village had changed until then.
	bool bAhead = false;
	uint64 Changes = 0;
	Slab Wall;
	Mesh WallMesh;
	// A whole new village:
	bool bNew = false;
	TSharedPtr<FVillageWorld, ESPMode::ThreadSafe> World;
	TArray<FVector> GroupPlaces, GroundPlaces;
	struct FGround { FVillageMeshPtr Mesh, Wood, Leaves, Grass; TArray<FVector3f> Vertices; TArray<uint32> Indices; };
	TArray<FGround> Grounds;
	FVillageMeshPtr Far;
	TArray<FVillageBox> Edges;                    // tree trunks and the rim of the map
};

/** The village as the worker thread knows it.  Only one piece of work touches it at a time. */
struct FVillageWorld
{
	Plan ThePlan;
	Structure Parts;
	std::vector<Mesh> Meshes, Rubble;             // of every panel, and what lies about in every group since long ago
	std::vector<int> GroupOf;
	std::vector<std::vector<int>> Members;
	std::vector<V3> Origins;
	uint64 Blows = 0, Changes = 0;                // how often something was broken or fell

	void Remesh(int P)
	{
		Meshes[P].clear();
		Parts.slabs[P].mesh(Origins[GroupOf[P]], ThePlan.panels[P].building >= 0, Meshes[P]);
	}
	FVillageMeshPtr Join(int G) const
	{
		TArray<const Mesh*> All;
		for (const int P : Members[G]) All.Add(&Meshes[P]);
		All.Add(&Rubble[G]);
		return FVillageMeshData::From(All);
	}
	static TArray<FVillageBox> BoxesOf(const Slab& S, const V3& Origin, int Most, double Shrink)
	{
		std::vector<BoxShape> Shapes;
		S.boxes(Shapes, Most);
		const Panel& P = *S.panel;
		// A piece of one leaf of a wall is only half as thick.
		double T0 = 0.0, T1 = P.thick;
		if (S.loose)
			for (const uint8_t C : S.cell)
				if (C & Slab::Solid) { if (C & Slab::HalfBack) T1 = 0.5 * P.thick; if (C & Slab::HalfFront) T0 = 0.5 * P.thick; break; }
		const FQuat Turn = FRotationMatrix::MakeFromXY(Vec(P.U), Vec(P.V)).ToQuat();
		TArray<FVillageBox> Out;
		for (const BoxShape& B : Shapes)
		{
			FVillageBox N;
			N.Center = Vec(P.at(0.5 * (B.u0 + B.u1), 0.5 * (B.v0 + B.v1), 0.5 * (T0 + T1)) - Origin);
			N.Half = FVector(FMath::Max(0.8, 0.5 * (B.u1 - B.u0) - Shrink), FMath::Max(0.8, 0.5 * (B.v1 - B.v0) - Shrink), FMath::Max(0.8, 0.5 * (T1 - T0) - Shrink));
			N.Turn = Turn;
			Out.Add(N);
		}
		return Out;
	}
	/** The pieces, cracks and holes of an outcome as things to show. */
	void Report(const Outcome& O, const FVector& Way, uint64 Salt, FVillageNews& News)
	{
		std::vector<int> Changed = O.changed;
		std::sort(Changed.begin(), Changed.end());
		Changed.erase(std::unique(Changed.begin(), Changed.end()), Changed.end());
		std::vector<int> Dirty;
		for (const int P : Changed)
		{
			Remesh(P);
			Dirty.push_back(GroupOf[P]);
			News.Bodies.Emplace(P, BoxesOf(Parts.slabs[P], { 0, 0, 0 }, 24, 0.0));
		}
		std::sort(Dirty.begin(), Dirty.end());
		Dirty.erase(std::unique(Dirty.begin(), Dirty.end()), Dirty.end());
		for (const int G : Dirty) News.Groups.Emplace(G, Join(G));
		News.Touched = Changed;
		AddPieces(O, Way, Salt, News);
		News.Crumbs.insert(News.Crumbs.end(), O.crumbs.begin(), O.crumbs.end());
	}
	static void AddPieces(const Outcome& O, const FVector& Way, uint64 Salt, FVillageNews& News)
	{
		Random R(hashOf(Salt, 31));
		for (const Piece& Q : O.pieces)
		{
			const Panel& P = *Q.slab->panel;
			bool Leaf = false;
			for (const uint8_t C : Q.slab->cell) if (C & Slab::Solid) { Leaf = (C & (Slab::HalfFront | Slab::HalfBack)) != 0; break; }
			FVillageNewPiece N;
			N.Part = Q.slab;
			N.Panel = Q.panel;
			const V3 Origin = P.at(Q.middle.x, Q.middle.y, 0.5 * P.thick);
			N.Origin = Vec(Origin);
			Mesh M;
			Q.slab->mesh(Origin, false, M);
			N.Mesh = FVillageMeshData::From(M);
			N.Boxes = BoxesOf(*Q.slab, Origin, 5, 0.6);
			N.Volume = Q.slab->volume() * (Leaf ? 0.5 : 1.0);
			const FVector Loose3(R.range(-1, 1), R.range(-1, 1), R.range(-0.4, 1));
			// What goes through the wall flies on; the near leaf falls back towards whoever struck it.
			N.Speed = Q.speed > 0 ? (Leaf ? Way * -FMath::Max(110.0, 0.4 * Q.speed) : Way * FMath::Max(90.0, Q.speed)) + Loose3 * (0.22 * Q.speed) : Loose3 * 14.0;
			N.bThrough = Q.speed > 0;
			News.Pieces.Add(MoveTemp(N));
		}
	}
	/** What fell long before the player came lies flat on the ground below. */
	void LayRubble(const Outcome& O, uint64 Salt)
	{
		Random R(hashOf(Salt, 41));
		for (const Piece& Q : O.pieces)
		{
			const Panel& P = *Q.slab->panel;
			if (Q.slab->solids > 260 || R.chance(0.25)) continue;                    // some of it was carried off
			const V3 From = P.at(Q.middle.x, Q.middle.y, 0.5 * P.thick);
			V2 At{ From.x + R.range(-70, 70), From.y + R.range(-70, 70) };
			double Floor = ThePlan.groundAt(At);
			for (const Building& B : ThePlan.buildings)
			{
				const V2 D = At - B.middle;
				const double A = std::fabs(D.dot(B.right)), C = std::fabs(D.dot(B.right.side()));
				if (A < 0.5 * B.width - 30 && C < 0.5 * B.depth - 30) Floor = std::max(Floor, B.floor);
			}
			// The front looks up, or the back; turned any way, and lying a little uneven.
			const double Yaw = R.range(0, 2 * UE_DOUBLE_PI), Tilt = R.range(-0.09, 0.09), Roll = R.range(-0.09, 0.09);
			V3 Up = V3{ Tilt, Roll, 1 }.unit(), X = V3{ std::cos(Yaw), std::sin(Yaw), 0 };
			X = (X - Up * X.dot(Up)).unit();
			V3 Y = Up.cross(X);
			if (P.U.cross(P.V).dot(P.N) < 0) Y = Y * -1;
			const auto Turn = [&](double A, double B, double C) { return V3{ 0, 0, 0 } + X * (A * P.U.x + B * P.U.y + C * P.U.z) + Y * (A * P.V.x + B * P.V.y + C * P.V.z) + Up * (A * P.N.x + B * P.N.y + C * P.N.z); };
			const int G = Q.panel >= 0 ? GroupOf[Q.panel] : 0;
			const V3 Place = V3{ At.x, At.y, Floor + 0.5 * P.thick - 1.0 } - Origins[G];
			Mesh M;
			Q.slab->mesh(From, false, M);
			const uint32_t First = (uint32_t)Rubble[G].vertices.size();
			for (Vertex V : M.vertices)
			{
				const V3 At3 = Place + Turn(V.x, V.y, V.z), N = Turn(V.nx, V.ny, V.nz), A = Turn(V.ax, V.ay, V.az), B = Turn(V.bx, V.by, V.bz);
				V.x = (float)At3.x; V.y = (float)At3.y; V.z = (float)At3.z; V.nx = (float)N.x; V.ny = (float)N.y; V.nz = (float)N.z;
				V.ax = (float)A.x; V.ay = (float)A.y; V.az = (float)A.z; V.bx = (float)B.x; V.by = (float)B.y; V.bz = (float)B.z;
				Rubble[G].vertices.push_back(V);
			}
			for (const uint32_t I : M.indices) Rubble[G].indices.push_back(First + I);
		}
	}
};

// ---- On the worker thread ---------------------------------------------------------------------------------------------

namespace
{
	using FNewsPtr = TSharedPtr<FVillageNews, ESPMode::ThreadSafe>;

	FNewsPtr MakeVillage(uint64 Seed)
	{
		const double Began = FPlatformTime::Seconds();
		FNewsPtr News = MakeShared<FVillageNews, ESPMode::ThreadSafe>();
		News->bNew = true;
		TSharedPtr<FVillageWorld, ESPMode::ThreadSafe> W = MakeShared<FVillageWorld, ESPMode::ThreadSafe>();
		News->World = W;
		W->ThePlan.make(Seed);
		const double Planned = Ms(Began);
		Plan& P = W->ThePlan;
		W->Parts.make(P, [](int N, const std::function<void(int)>& Do) { ParallelFor(N, Do); });
		// A house is one group; what stands on its own goes by squares of 32 m.
		const int NumB = (int)P.buildings.size();
		W->GroupOf.assign(P.panels.size(), 0);
		TMap<int32, int32> Squares;
		for (const Building& B : P.buildings) W->Origins.push_back({ B.middle.x, B.middle.y, B.floor });
		for (size_t K = 0; K < P.panels.size(); ++K)
		{
			const Panel& Q = P.panels[K];
			if (Q.building >= 0) { W->GroupOf[K] = Q.building; continue; }
			const int X = FMath::FloorToInt32(Q.origin.x / 3200.0), Y = FMath::FloorToInt32(Q.origin.y / 3200.0), Key = (Y + 64) * 256 + X + 64;
			int32* Known = Squares.Find(Key);
			if (!Known)
			{
				Known = &Squares.Add(Key, (int32)W->Origins.size());
				const V2 C{ (X + 0.5) * 3200.0, (Y + 0.5) * 3200.0 };
				W->Origins.push_back({ C.x, C.y, P.groundAt(C) });
			}
			W->GroupOf[K] = *Known;
		}
		const int NumG = (int)W->Origins.size();
		W->Members.assign(NumG, {});
		W->Rubble.assign(NumG, {});
		for (size_t K = 0; K < P.panels.size(); ++K) W->Members[W->GroupOf[K]].push_back((int)K);
		// What the decay left without support fell long ago.
		std::vector<int> All;
		for (int K = 0; K < (int)P.panels.size(); ++K) All.push_back(K);
		for (int Round = 0; Round < 12; ++Round)
		{
			Outcome O;
			W->Parts.settle(All, O);
			if (O.pieces.empty() && !O.gone) break;
			W->LayRubble(O, Seed + Round);
		}
		W->Meshes.assign(P.panels.size(), {});
		News->Bodies.SetNum((int32)P.panels.size());
		ParallelFor((int32)P.panels.size(), [&](int32 K)
		{
			W->Remesh(K);
			News->Bodies[K] = { K, FVillageWorld::BoxesOf(W->Parts.slabs[K], { 0, 0, 0 }, 24, 0.0) };
		});
		for (int G = 0; G < NumG; ++G) News->GroupPlaces.Add(Vec(W->Origins[G]));
		News->Groups.SetNum(NumG);
		ParallelFor(NumG, [&](int32 G) { News->Groups[G] = { G, W->Join(G) }; });
		const double Raised = Ms(Began);
		// The land in squares of 32 m, with its grass, and the country around it.
		constexpr int Step = 32;
		constexpr int Across = (Plan::Nodes - 1) / Step;
		int32 Blades = 0, Leafage = 0;
		News->Grounds.SetNum(Across * Across);
		News->GroundPlaces.SetNum(Across * Across);
		ParallelFor(Across * Across, [&](int32 At)
			{
				FVillageNews::FGround& G = News->Grounds[At];
				Mesh M, Wood, Leaves, Grass;
				const V3 Origin = makeGround(P, At % Across * Step, At / Across * Step, Step, M, Wood, Leaves, Grass);
				News->GroundPlaces[At] = Vec(Origin);
				G.Mesh = FVillageMeshData::From(M);
				G.Wood = FVillageMeshData::From(Wood);
				G.Leaves = FVillageMeshData::From(Leaves);
				G.Grass = FVillageMeshData::From(Grass);
				for (const Vertex& V : M.vertices) G.Vertices.Add(FVector3f(V.x, V.y, V.z));
				for (const uint32 I : M.indices) G.Indices.Add(I);
			});
		for (const FVillageNews::FGround& G : News->Grounds) { Blades += G.Grass->NumTriangles; Leafage += G.Wood->NumTriangles + G.Leaves->NumTriangles; }
		Mesh Far;
		makeCountry(P, Far);
		News->Far = FVillageMeshData::From(Far);
		for (const Plant& Q : P.plants)
			if (Q.type != PlantType::Bush)
			{
				FVillageBox B;
				B.Center = Vec(Q.at) + FVector(0, 0, 0.25 * Q.height);
				B.Half = FVector(0.022 * Q.height, 0.022 * Q.height, 0.27 * Q.height);
				News->Edges.Add(B);
			}
		for (int K = 0; K < 4; ++K)
		{
			FVillageBox B;
			const double Rim = Plan::Half - 250.0;
			B.Center = FVector(K == 0 ? Rim : K == 1 ? -Rim : 0.0, K == 2 ? Rim : K == 3 ? -Rim : 0.0, 0.0);
			B.Half = K < 2 ? FVector(50.0, Rim, 20000.0) : FVector(Rim, 50.0, 20000.0);
			News->Edges.Add(B);
		}
		News->Milliseconds = Ms(Began);
		UE_LOG(LogVillage, Log, TEXT("Village %llu, %hs: %d buildings, %d parts, %d draw groups.  %d thousand triangles of grass, %d of trees.  Planned in %.0f ms, raised in %.0f, land in %.0f."),
			Seed, P.name.c_str(), NumB, (int)P.panels.size(), NumG, Blades / 1000, Leafage / 1000, Planned, Raised - Planned, News->Milliseconds - Raised);
		return News;
	}
}

// ---- The actor --------------------------------------------------------------------------------------------------------

struct AVillageActor::FTextureWork
{
	TAtomic<bool> bStop{ false };
	TAtomic<int32> Next{ 0 };
	TAtomic<int32> Parts{ 0 };                    // of PartsOfSlice each: for the bar on the loading screen
	int32 AllParts = 1;
	uint64 Seed = 1;
	FCriticalSection Lock;
	TArray<FVillageSlice> Slices;
	TArray<int32> Fresh;                          // finished, not yet shown
	int32 Finished = 0;
	double Began = 0.0;
	TArray<UE::Tasks::FTask> Threads;
};

AVillageActor::AVillageActor()
{
	PrimaryActorTick.bCanEverTick = true;
	Root = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	RootComponent = Root;
	Root->SetMobility(EComponentMobility::Movable);
	CrumbPart = CreateDefaultSubobject<UInstancedStaticMeshComponent>(TEXT("Crumbs"));
	CrumbPart->SetupAttachment(Root);
	CrumbPart->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	CrumbPart->SetGenerateOverlapEvents(false);
	CrumbPart->CastShadow = false;
	CrumbPart->NumCustomDataFloats = 3;
	DustPart = CreateDefaultSubobject<UInstancedStaticMeshComponent>(TEXT("Dust"));
	DustPart->SetupAttachment(Root);
	DustPart->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	DustPart->SetGenerateOverlapEvents(false);
	DustPart->CastShadow = false;
	DustPart->NumCustomDataFloats = 5;
}
AVillageActor::~AVillageActor() = default;

int32 AVillageActor::NumBuildings() const { return World3.IsValid() ? (int32)World3->ThePlan.buildings.size() : 0; }
double AVillageActor::GroundAt(const FVector& P) const { return World3.IsValid() ? World3->ThePlan.groundAt({ P.X, P.Y }) : 0.0; }
bool AVillageActor::IsBusy() const { return Running.IsValid() || Waiting.Num() > 0 || !bReady; }

void AVillageActor::BeginPlay()
{
	Super::BeginPlay();
	FString Where;
	bNetworksOnCard = FVillageTextures::IsCardBetter();
	if (FParse::Value(FCommandLine::Get(), TEXT("VillageNetworks="), Where) || (GConfig && GConfig->GetString(TEXT("Village"), TEXT("Networks"), Where, GGameUserSettingsIni)))
		bNetworksOnCard = Where == TEXT("Card");
	LoadNetworks();
	if (CrumbMesh) CrumbPart->SetStaticMesh(CrumbMesh);
	if (CrumbMaterial) CrumbPart->SetMaterial(0, CrumbMaterial);
	if (DustMesh) DustPart->SetStaticMesh(DustMesh);
	if (DustMaterial) DustPart->SetMaterial(0, DustMaterial);
	if (Material) Skin = UMaterialInstanceDynamic::Create(Material, this);
	if (GroundMaterial) GroundSkin = UMaterialInstanceDynamic::Create(GroundMaterial, this);
	SetDepthSteps(DepthSteps);
	FString Asked;
	if (FParse::Value(FCommandLine::Get(), TEXT("VillageSeed="), Asked)) Seed = FCString::Atoi64(*Asked);
	FParse::Value(FCommandLine::Get(), TEXT("VillageTextureThreads="), TextureThreads);
	Build(Seed);
}

void AVillageActor::LoadNetworks()
{
	FString Error;
	FVillageTextures::SetOnCard(bNetworksOnCard);
	const double Began = FPlatformTime::Seconds();
	Textures = FVillageTextures::Load(Error);
	if (!Textures.IsValid()) UE_LOG(LogVillage, Error, TEXT("No textures: %s."), *Error);
	Net = FVillagePanelNet::Load(Error);
	if (!Net.IsValid()) UE_LOG(LogVillage, Warning, TEXT("Breaking without its network: %s."), *Error);
	UE_LOG(LogVillage, Log, TEXT("The networks run on the %s; reading them took %.1f s."), Textures.IsValid() && Textures->IsOnCard() ? TEXT("graphics card") : TEXT("processor"), FPlatformTime::Seconds() - Began);
}

void AVillageActor::SetNetworksOnCard(bool bOnCard)
{
	if (bOnCard == bNetworksOnCard || IsLoading() || Running.IsValid()) return;
	bNetworksOnCard = bOnCard;
	if (GConfig)
	{
		GConfig->SetString(TEXT("Village"), TEXT("Networks"), bOnCard ? TEXT("Card") : TEXT("Processor"), GGameUserSettingsIni);
		GConfig->Flush(false, GGameUserSettingsIni);
	}
	DropAim();
	LoadNetworks();
}

void AVillageActor::EndPlay(const EEndPlayReason::Type Reason)
{
	if (TextureWork.IsValid())
	{
		TextureWork->bStop = true;
		UE::Tasks::Wait(TextureWork->Threads);
	}
	UE::Tasks::Wait(Stopping);
	if (Running.IsValid()) Running.Wait();
	Super::EndPlay(Reason);
}

void AVillageActor::Clear()
{
	for (UVillageMeshComponent* C : Groups) if (C) C->DestroyComponent();
	for (UVillageMeshComponent* C : Grounds) if (C) C->DestroyComponent();
	for (UVillageMeshComponent* C : Loose) if (C) C->DestroyComponent();
	for (UVillageBody* C : Bodies) if (C) C->DestroyComponent();
	Groups.Reset(); Grounds.Reset(); Loose.Reset(); Bodies.Reset();
	Pieces.Reset(); Crumbs.Reset(); Puffs.Reset(); Waiting.Reset();
	Ahead.Reset(); bAimed = false; StruckAt = 0.0;
	NumLoose = 0; Held = INDEX_NONE;
}

void AVillageActor::Build(int64 NewSeed)
{
	Seed = NewSeed;
	bReady = false;
	if (Running.IsValid()) Running.Wait();
	Running = {};
	Clear();
	StartTextures();
	Running = UE::Tasks::Launch(UE_SOURCE_LOCATION, [S = (uint64)NewSeed] { return MakeVillage(S); }, UE::Tasks::ETaskPriority::High);
}

UVillageMeshComponent* AVillageActor::NewPart(UMaterialInterface* With)
{
	UVillageMeshComponent* C = NewObject<UVillageMeshComponent>(this, NAME_None, RF_Transient);
	C->SetupAttachment(Root);
	C->SetMaterial(0, With);
	return C;
}

void AVillageActor::PlaceVillage(FVillageNews& News)
{
	const double Began = FPlatformTime::Seconds();
	World3 = News.World;
	const Plan& P = World3->ThePlan;
	PlaceName = UTF8_TO_TCHAR(P.name.c_str());
	Start = FTransform(FRotator(0.0, P.startYaw, 0.0), FVector(P.start.x, P.start.y, P.groundAt(P.start) + 100.0));
	for (int32 G = 0; G < News.GroupPlaces.Num(); ++G)
	{
		UVillageMeshComponent* C = NewPart(Skin);
		C->SetRelativeLocation(News.GroupPlaces[G]);
		C->SetMesh(News.Groups[G].Value);
		C->RegisterComponent();
		Groups.Add(C);
	}
	const double Drawn = Ms(Began);
	Bodies.SetNum(News.Bodies.Num());
	for (TPair<int32, TArray<FVillageBox>>& B : News.Bodies)
	{
		if (!B.Value.Num()) continue;
		UVillageBody* C = NewObject<UVillageBody>(this, NAME_None, RF_Transient);
		C->Panel = B.Key;
		C->SetupAttachment(Root);
		C->SetBoxes(B.Value);
		// What stands upright is of another kind than floors and the land, so that a piece can leave its wall.
		if (const Panel& Q = P.panels[B.Key]; FMath::Abs(Q.N.z) < 0.5 && Q.kind != Kind::Step) C->SetCollisionObjectType(ECC_WorldDynamic);
		C->RegisterComponent();
		Bodies[B.Key] = C;
	}
	const double Bodied = Ms(Began);
	for (int32 G = 0; G < News.Grounds.Num(); ++G)
	{
		UVillageMeshComponent* C = NewPart(GroundSkin);
		C->SetRelativeLocation(News.GroundPlaces[G]);
		C->SetMesh(News.Grounds[G].Mesh);
		C->SetFloor(MoveTemp(News.Grounds[G].Vertices), MoveTemp(News.Grounds[G].Indices));
		C->RegisterComponent();
		Grounds.Add(C);
		const FVillageNews::FGround& Land = News.Grounds[G];
		for (int32 K = 0; K < 3; ++K)
		{
			const FVillageMeshPtr& M = K == 0 ? Land.Wood : K == 1 ? Land.Leaves : Land.Grass;
			if (!M->NumTriangles) continue;
			UVillageMeshComponent* D = NewPart(K ? PlantMaterial.Get() : (UMaterialInterface*)Skin);
			D->SetRelativeLocation(News.GroundPlaces[G]);
			D->SetMesh(M);
			D->CastShadow = K == 0;
			D->bUseAsOccluder = false;
			if (K == 2) D->SetCullDistance(6200.0f);
			D->RegisterComponent();
			Grounds.Add(D);
		}
	}
	UVillageMeshComponent* Far = NewPart(GroundSkin);
	Far->SetMesh(News.Far);
	Far->CastShadow = false;
	Far->RegisterComponent();
	Grounds.Add(Far);
	UVillageBody* Edge = NewObject<UVillageBody>(this, NAME_None, RF_Transient);
	Edge->SetupAttachment(Root);
	Edge->SetBoxes(News.Edges);
	Edge->RegisterComponent();
	Bodies.Add(Edge);
	bReady = true;
	WarmUp = 4;
	bSkyDue = true;
	MakeTextures();
	UE_LOG(LogVillage, Log, TEXT("Village placed in %.0f ms: %.0f to draw, %.0f to touch, %.0f land."), Ms(Began), Drawn, Bodied - Drawn, Ms(Began) - Bodied);
}

// ---- Textures -----------------------------------------------------------------------------------------------------------

void AVillageActor::SetDepthSteps(int32 Steps)
{
	DepthSteps = Steps;
	for (UMaterialInstanceDynamic* M : { Skin.Get(), GroundSkin.Get() })
		if (M)
		{
			M->SetScalarParameterValue(TEXT("Steps"), (float)FMath::Max(1, Steps));
			M->SetScalarParameterValue(TEXT("Depth"), Steps > 0 ? 1.0f : 0.0f);
		}
}

void AVillageActor::StartTextures()
{
	if (TextureWork.IsValid())
	{
		TextureWork->bStop = true;                         // the game goes on; the next seed's work waits for them
		Stopping.Append(TextureWork->Threads);
		TextureWork.Reset();
	}
	TexturesDone = TexturesDue = 0;
	if (!Textures.IsValid()) return;
	TexturesDue = FMath::Min(Textures->NumMaterials(), FVillageTextures::NumSlices);
	TArray<FVillageSlice> Slices;
	const bool bKept = Textures->ReadKept((uint64)Seed, Slices);
	if (bKept) TexturesDone = TexturesDue;
	if (bKept || !Colors)
	{
		Colors = FVillageTextures::MakeArray(this, Slices, false);
		Normals = FVillageTextures::MakeArray(this, Slices, true);
		for (UMaterialInstanceDynamic* M : { Skin.Get(), GroundSkin.Get() })
			if (M)
			{
				M->SetTextureParameterValue(TEXT("Colors"), Colors);
				M->SetTextureParameterValue(TEXT("Normals"), Normals);
			}
	}
}

void AVillageActor::MakeTextures()
{
	if (!Textures.IsValid() || TextureWork.IsValid() || TexturesDone >= TexturesDue || TextureThreads <= 0) return;
	TextureWork = MakeShared<FTextureWork, ESPMode::ThreadSafe>();
	TextureWork->Seed = (uint64)Seed;
	TextureWork->Slices.SetNum(FVillageTextures::NumSlices);
	TextureWork->Began = FPlatformTime::Seconds();
	const int32 Total = TexturesDue;
	TextureWork->AllParts = Total * Textures->PartsOfSlice();
	// Nobody plays meanwhile, so they may have the whole processor.  Each works in about half a gigabyte.
	const int32 Room = (int32)(FPlatformMemory::GetStats().AvailablePhysical / (700ull << 20)), Threads = Textures->IsOnCard() ? 2 : FMath::Clamp(FMath::Min(TextureThreads, FPlatformMisc::NumberOfCores()), 1, FMath::Max(1, Room));      // one prepares while the card works for the other
	for (int32 T = 0; T < Threads; ++T)
		TextureWork->Threads.Add(UE::Tasks::Launch(UE_SOURCE_LOCATION, [W = TextureWork, Make = Textures, Total]
		{
			for (int32 I; !W->bStop && (I = W->Next++) < Total;)
			{
				FVillageSlice S;
				if (!Make->Make(I, W->Seed, S, &W->bStop, &W->Parts)) return;
				bool bLast = false;
				{
					FScopeLock Hold(&W->Lock);
					W->Slices[I] = MoveTemp(S);
					W->Fresh.Add(I);
					bLast = ++W->Finished == Total;
				}
				if (bLast) Make->Keep(W->Seed, W->Slices);               // outside the lock: the game must not wait for the disk
			}
		}, Stopping, UE::Tasks::ETaskPriority::BackgroundLow));
	Stopping.Reset();
}

void AVillageActor::TickTextures()
{
	if (!TextureWork.IsValid()) return;
	bool bOver = true;                                  // asked before looking for finished ones, so that none is overlooked
	for (const UE::Tasks::FTask& T : TextureWork->Threads) bOver &= T.IsCompleted();
	int32 I = INDEX_NONE;
	FVillageSlice S;
	{
		FScopeLock Hold(&TextureWork->Lock);
		if (TextureWork->Fresh.Num())
		{
			I = TextureWork->Fresh.Pop();
			S = TextureWork->Slices[I];
		}
	}
	if (I == INDEX_NONE)
	{
		if (!bOver) return;
		if (TexturesDone < TexturesDue)                  // the village opens all the same
		{
			UE_LOG(LogVillage, Error, TEXT("%d textures of village %lld could not be made; their walls stay plain."), TexturesDue - TexturesDone, Seed);
			TexturesDone = TexturesDue;
		}
		TextureWork.Reset();
		Textures->Rest();
		return;
	}
	FVillageTextures::Replace(Colors, I, S, false);
	FVillageTextures::Replace(Normals, I, S, true);
	if (++TexturesDone == TexturesDue)
	{
		UE_LOG(LogVillage, Log, TEXT("The textures of village %lld took %.0f s on %d threads."), Seed, FPlatformTime::Seconds() - TextureWork->Began, TextureWork->Threads.Num());
	}
}

bool AVillageActor::IsLoading() const { return !bReady || (TextureWork.IsValid() && TexturesDone < TexturesDue); }

double AVillageActor::GetTextureProgress(double& SecondsLeft) const
{
	SecondsLeft = -1.0;
	if (bReady && TexturesDone >= TexturesDue) return 1.0;
	if (!TextureWork.IsValid()) return 0.0;
	const double Share = (double)TextureWork->Parts.Load() / TextureWork->AllParts, Took = FPlatformTime::Seconds() - TextureWork->Began;
	if (Share > 0.1 && Took > 4.0) SecondsLeft = Took * (1.0 - Share) / Share;
	return Share;
}

// ---- Blows --------------------------------------------------------------------------------------------------------------

bool AVillageActor::Trace(const FVector& Eyes, const FVector& Way, double Reach, FHitResult& Hit) const
{
	FCollisionQueryParams Q(SCENE_QUERY_STAT(VillageBlow), false);
	if (const APlayerController* C = GetWorld()->GetFirstPlayerController()) if (C->GetPawn()) Q.AddIgnoredActor(C->GetPawn());
	return GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + Way * Reach, ECC_Visibility, Q);
}

bool AVillageActor::ReadBlow(const FVector& Eyes, const FVector& Way, const FVector& Up, EVillageTool Tool, double Power, double Reach, FHitResult& Hit, FWork& W) const
{
	if (!bReady || Tool == EVillageTool::Hands || !Trace(Eyes, Way, Reach, Hit)) return false;
	W.Way = Way;
	W.Hit = Hit.ImpactPoint;
	W.Power = Power;
	W.Tool = (village::Tool)Tool;
	const UVillageBody* B = Cast<UVillageBody>(Hit.GetComponent());
	if (!B || B->Panel == INDEX_NONE) return true;
	const Panel& P = World3->ThePlan.panels[B->Panel];
	const V3 In = Plain(Hit.ImpactPoint + Way * 1.0) - P.origin;
	W.Panel = B->Panel;
	W.U = FMath::Clamp(In.dot(P.U), 1.0, P.width - 1.0);
	W.V = FMath::Clamp(In.dot(P.V), 1.0, P.height - 1.0);
	W.bBack = Plain(Way).dot(P.N) > 0.0;
	// An axe's edge runs up and down as it is held, a little aslant from the swing.
	const FVector Edge = Up.RotateAngleAxis(32.0, Way);
	W.Angle = FMath::Atan2(Plain(Edge).dot(P.V), Plain(Edge).dot(P.U));
	return true;
}

namespace
{
	/** Near enough that nobody could tell the one blow from the other: within a cell or so, and from about the same side. */
	template <class T> bool SameBlow(const T& A, const T& B)
	{
		return A.Panel != INDEX_NONE && A.Panel == B.Panel && A.bBack == B.bBack && A.Tool == B.Tool && A.Power == B.Power
			&& FMath::Abs(A.U - B.U) < 5.0 && FMath::Abs(A.V - B.V) < 5.0 && FVector::DotProduct(A.Way, B.Way) > 0.985;
	}
}

bool AVillageActor::IsAheadFor(const FWork& W) const
{
	return Ahead.IsValid() && !Running.IsValid() && Ahead->Changes == World3->Changes && SameBlow(AheadWork, W);
}

void AVillageActor::Aim(const FVector& Eyes, const FVector& Way, const FVector& Up, EVillageTool Tool, double Power, double Reach)
{
	static const bool bNever = FParse::Param(FCommandLine::Get(), TEXT("VillageNoAhead"));       // to compare
	FHitResult Hit;
	FWork W;
	bAimed = !bNever && ReadBlow(Eyes, Way, Up, Tool, Power, Reach, Hit, W) && W.Panel != INDEX_NONE;
	if (!bAimed) return;
	Aimed = MoveTemp(W);
	StartAhead();
}

bool AVillageActor::IsAimReady() const { return !bAimed || IsAheadFor(Aimed); }

void AVillageActor::StartAhead()
{
	if (!bAimed || Running.IsValid() || Waiting.ContainsByPredicate([](const FWork& W) { return W.Panel != INDEX_NONE || W.Slab; }) || IsAheadFor(Aimed)) return;
	FWork W = Aimed;
	W.bAhead = true;
	Ahead.Reset();
	Begin(MoveTemp(W));
}

bool AVillageActor::Strike(const FVector& Eyes, const FVector& Way, const FVector& Up, EVillageTool Tool, double Power, double Reach)
{
	FHitResult Hit;
	FWork W;
	bAimed = false;
	if (!ReadBlow(Eyes, Way, Up, Tool, Power, Reach, Hit, W)) return false;
	int32 Made = Soil;
	if (W.Panel != INDEX_NONE)
	{
		const Panel& P = World3->ThePlan.panels[W.Panel];
		Made = W.bBack ? P.back : P.front;
	}
	else if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Hit.GetComponent()); C && C->Debris != INDEX_NONE && Pieces.IsValidIndex(C->Debris))
	{
		const FPiece& Q = Pieces[C->Debris];
		const Panel& P = *Q.Slab->panel;
		const V3 In = Plain(C->GetComponentTransform().InverseTransformPosition(Hit.ImpactPoint) + Q.Origin) - P.origin;
		W.Piece = C->Debris;
		W.Slab = Q.Slab;
		W.U = In.dot(P.U);
		W.V = In.dot(P.V);
		Made = P.core;
		// It flies off, and what lies loose around it is shaken too.
		for (int32 K = 0; K < Pieces.Num(); ++K)
		{
			UVillageMeshComponent* Part = Pieces[K].Part.Get();
			if (!Part) continue;
			const double D = K == C->Debris ? 0.0 : FVector::Dist(Part->GetCenterOfMass(), Hit.ImpactPoint);
			if (D > 40.0) continue;
			Freeze(K, false);
			Part->AddImpulseAtLocation(Way * ((110.0 + 170.0 * Power) * (1.0 - D / 45.0) * FMath::Min(Part->GetMass(), 40.0f)), D > 0.0 ? Part->GetCenterOfMass() : Hit.ImpactPoint);
		}
	}
	else
	{
		// The ground, or a tree: only dust.
		OnBlow.Broadcast(Hit.ImpactPoint, Hit.ImpactNormal.Z > 0.5 ? Soil : RottenWood, Power);
		FVillageNews Dust;
		Random R(hashOf(++World3->Blows, 77));
		for (int32 K = 0; K < 8; ++K)
			Dust.Crumbs.push_back({ Plain(Hit.ImpactPoint), Plain(Hit.ImpactNormal * R.range(60, 190) + FVector(R.range(-70, 70), R.range(-70, 70), 40.0)), (float)R.range(0.7, 2.0), (uint8_t)(Hit.ImpactNormal.Z > 0.5 ? Soil : RottenWood) });
		Apply(Dust);
		return true;
	}
	OnBlow.Broadcast(Hit.ImpactPoint, Made, Power);
	if (W.Panel != INDEX_NONE) { ++Tally.Blows; StruckAt = FPlatformTime::Seconds(); }
	if (IsAheadFor(W))
	{
		// It is all worked out: the wall as it will be takes the place of the wall as it is.
		FNewsPtr News = MoveTemp(Ahead);
		World3->Parts.slabs[W.Panel] = MoveTemp(News->Wall);
		World3->Meshes[W.Panel] = MoveTemp(News->WallMesh);
		++World3->Blows;
		++World3->Changes;
		RunningWork = MoveTemp(W);
		++Tally.AtOnce;
		StruckAt = 0.0;
		Finish(*News);
		return true;
	}
	if (Running.IsValid() && RunningWork.bAhead && SameBlow(RunningWork, W)) { RunningWork.bAhead = false; return true; }      // see Tick
	Begin(MoveTemp(W));
	return true;
}

void AVillageActor::Finish(FVillageNews& News)
{
	WorkMs = News.Milliseconds;
	Apply(News);
	if (StruckAt > 0.0 && RunningWork.Panel != INDEX_NONE)
	{
		const double Late = 1000.0 * (FPlatformTime::Seconds() - StruckAt);
		Tally.Sum += Late;
		Tally.Longest = FMath::Max(Tally.Longest, Late);
		StruckAt = 0.0;
	}
	// A part that lost its support holds for a moment, then comes down.
	if (News.Touched.size() && (RunningWork.Panel != INDEX_NONE || News.bMore))
	{
		FWork Next;
		Next.Touched = News.Touched;
		Next.At = GetWorld()->GetTimeSeconds() + (RunningWork.Panel != INDEX_NONE ? 0.12 : 0.3);
		Waiting.Add(MoveTemp(Next));
	}
	RunningWork = FWork();
}

void AVillageActor::Begin(FWork&& Work)
{
	if (Running.IsValid()) { Waiting.Add(MoveTemp(Work)); return; }
	RunningWork = MoveTemp(Work);
	Running = UE::Tasks::Launch(UE_SOURCE_LOCATION, [W = World3, Net = Net, J = RunningWork]() mutable
	{
		const double Began = FPlatformTime::Seconds();
		FNewsPtr News = MakeShared<FVillageNews, ESPMode::ThreadSafe>();
		const uint64 Salt = hashOf(W->ThePlan.seed, 900, W->Blows + 1);
		if (!J.bAhead) ++W->Blows;
		Outcome O;
		if (J.Panel != INDEX_NONE)
		{
			const Network Ask = [&Net](const float* In, float* Out) { return Net.IsValid() && Net->Run(In, Out); };
			Slab& Wall = W->Parts.slabs[J.Panel];
			Mesh& Shape = W->Meshes[J.Panel];
			if (J.bAhead) { News->Wall = Wall; News->WallMesh = Shape; }
			W->Parts.strike(J.Panel, J.U, J.V, J.bBack, J.Tool, J.Angle, J.Power, Salt, Ask, O);
			W->Report(O, J.Way, Salt, *News);
			if (J.bAhead)
			{
				// Not struck yet: the village keeps the wall as it was, the news carry it as it will be.
				std::swap(News->Wall, Wall);
				std::swap(News->WallMesh, Shape);
				News->bAhead = true;
				News->Changes = W->Changes;
			}
			else ++W->Changes;
		}
		else if (J.Slab)
		{
			W->Parts.split(*J.Slab, J.U, J.V, J.Tool, J.Power, Salt, O);
			FVillageWorld::AddPieces(O, J.Way, Salt, *News);
			News->Crumbs = O.crumbs;
		}
		else
		{
			W->Parts.settle(J.Touched, O);
			if (O.changed.size()) ++W->Changes;
			W->Report(O, FVector::DownVector, Salt, *News);
			News->bMore = O.gone > 0;
		}
		News->Milliseconds = Ms(Began);
		return News;
	}, UE::Tasks::ETaskPriority::High);
}

void AVillageActor::Apply(FVillageNews& News)
{
	const double Began = FPlatformTime::Seconds();
	for (TPair<int32, FVillageMeshPtr>& G : News.Groups) if (Groups.IsValidIndex(G.Key)) Groups[G.Key]->SetMesh(G.Value);
	for (TPair<int32, TArray<FVillageBox>>& B : News.Bodies)
		if (Bodies.IsValidIndex(B.Key) && Bodies[B.Key])
		{
			const FBox Was = Bodies[B.Key]->Bounds.GetBox();
			Bodies[B.Key]->SetBoxes(B.Value);
			WakeOn(Was);
		}
	const bool bSplit = RunningWork.Piece != INDEX_NONE && RunningWork.Slab && News.Pieces.Num() && Pieces.IsValidIndex(RunningWork.Piece) && Pieces[RunningWork.Piece].Slab == RunningWork.Slab;
	if (bSplit)
	{
		// Its parts take the place it lies in now.
		const FPiece Old = Pieces[RunningWork.Piece];
		if (UVillageMeshComponent* C = Old.Part.Get())
		{
			const FTransform Now = C->GetComponentTransform();
			const FVector Speed = C->GetPhysicsLinearVelocity();
			RemovePiece(RunningWork.Piece);
			for (const FVillageNewPiece& N : News.Pieces)
			{
				const FVector Off = N.Origin - Old.Origin;
				AddPiece(N, FTransform(Now.GetRotation(), Now.TransformPosition(Off)), Speed + Now.TransformVectorNoScale(Off).GetSafeNormal() * 60.0 + FVector(0, 0, 40.0));
			}
		}
	}
	else if (RunningWork.Piece == INDEX_NONE)
		for (const FVillageNewPiece& N : News.Pieces) AddPiece(N, FTransform(N.Origin), N.Speed);
	double Floor = -1.0e9;
	if (RunningWork.Panel != INDEX_NONE || RunningWork.Slab)
	{
		const village::Material Of = RunningWork.Slab ? RunningWork.Slab->panel->core : RunningWork.bBack ? World3->ThePlan.panels[RunningWork.Panel].back : World3->ThePlan.panels[RunningWork.Panel].front;
		AddDust(RunningWork.Hit - RunningWork.Way * 4.0, -RunningWork.Way, Of, RunningWork.Power * (News.Pieces.Num() ? 1.0 : 0.45));
		FHitResult Below;
		if (Trace(RunningWork.Hit - RunningWork.Way * 12.0, FVector::DownVector, 500.0, Below)) Floor = Below.ImpactPoint.Z;
	}
	for (const Crumb& C : News.Crumbs)
	{
		if (Crumbs.Num() >= 260) Crumbs.RemoveAt(0, 1, EAllowShrinking::No);
		FCrumb& N = Crumbs.AddDefaulted_GetRef();
		N.At = Vec(C.at); N.Way = Vec(C.way); N.Floor = Floor;
		N.Turn = FRotator(FMath::FRandRange(0.f, 360.f), FMath::FRandRange(0.f, 360.f), FMath::FRandRange(0.f, 360.f));
		N.Spin = FRotator(FMath::FRandRange(-500.f, 500.f), FMath::FRandRange(-500.f, 500.f), 0.0f);
		const bool bWood = stuffOf((village::Material)C.material).family == Family::Wood || stuffOf((village::Material)C.material).family == Family::Rotten;
		N.Size = FVector(C.size * (bWood ? FMath::FRandRange(1.6f, 4.0f) : FMath::FRandRange(0.7f, 1.4f)), C.size * FMath::FRandRange(0.5f, 1.0f), C.size * FMath::FRandRange(0.4f, 0.9f)) / 100.0;
		N.Color = (Textures.IsValid() ? Textures->MeanColor(C.material) : FLinearColor(0.2f, 0.17f, 0.14f)) * FMath::FRandRange(0.8f, 1.7f);
		N.Life = FMath::FRandRange(1.6f, 4.5f);
	}
	PlaceMs = Ms(Began);
}

int32 AVillageActor::AddPiece(const FVillageNewPiece& New, const FTransform& From, const FVector& Speed)
{
	if (!New.Mesh.IsValid() || !New.Mesh->NumTriangles || !New.Boxes.Num()) return INDEX_NONE;
	// Beyond the most that may lie about, the oldest small ones go.
	if (NumLoose >= MaxPieces)
	{
		int32 Out = INDEX_NONE;
		double Best = MAX_dbl;
		for (int32 I = 0; I < Pieces.Num(); ++I)
			if (Pieces[I].Part.IsValid() && I != Held)
			{
				const double Rank = Pieces[I].Born + FMath::Min(Pieces[I].Volume / 4000.0, 40.0) + (Pieces[I].bFrozen ? 0.0 : 30.0);
				if (Rank < Best) { Best = Rank; Out = I; }
			}
		if (Out != INDEX_NONE) RemovePiece(Out);
	}
	UVillageMeshComponent* C = NewPart(Skin);
	C->SetRelativeTransform(From);
	C->SetMesh(New.Mesh);
	C->SetBoxes(New.Boxes);
	C->SetCollisionProfileName(UCollisionProfile::PhysicsActor_ProfileName);
	C->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
	// Small ones never stop a walker; one that lies still is walked over.
	if (New.Volume < 9000.0) C->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
	if (New.bThrough) C->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Ignore);
	C->CastShadow = New.Volume > 2500.0;
	const Panel& P = *New.Part->panel;
	C->BodyInstance.SetMassOverride(FMath::Clamp(New.Volume * stuffOf(P.core).density / 1000.0, 0.4, 900.0));
	C->BodyInstance.LinearDamping = 0.08f;
	C->BodyInstance.AngularDamping = 0.6f;
	C->BodyInstance.SetMaxDepenetrationVelocity(120.0f);
	C->BodyInstance.bSimulatePhysics = true;
	C->RegisterComponent();
	C->SetPhysicsLinearVelocity(Speed);
	C->SetPhysicsAngularVelocityInDegrees(FMath::VRand() * FMath::Min(Speed.Size() * 0.8, 260.0));
	int32 I = Pieces.IndexOfByPredicate([](const FPiece& Q) { return !Q.Part.IsValid(); });
	if (I == INDEX_NONE) { I = Pieces.AddDefaulted(); Loose.AddDefaulted(); }
	FPiece& Q = Pieces[I];
	Q = FPiece();
	Q.Part = C;
	Q.Slab = New.Part;
	Q.Origin = New.Origin;
	Q.Volume = New.Volume;
	Q.Born = GetWorld()->GetTimeSeconds();
	Q.bThrough = New.bThrough;
	Loose[I] = C;
	C->Debris = I;
	++NumLoose;
	return I;
}

void AVillageActor::RemovePiece(int32 I)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].Part.IsValid()) return;
	const FBox Was = Pieces[I].Part->Bounds.GetBox();
	Pieces[I].Part->DestroyComponent();
	Pieces[I] = FPiece();
	WakeOn(Was);
	Loose[I] = nullptr;
	--NumLoose;
	if (Held == I) Held = INDEX_NONE;
}

void AVillageActor::WakeOn(const FBox& Was)
{
	// What lies still is held in place, so it has to be told when the thing it lies on changes.
	const FBox Near = Was.ExpandBy(FVector(4.0, 4.0, 8.0));
	for (int32 I = 0; I < Pieces.Num(); ++I)
		if (const UVillageMeshComponent* C = Pieces[I].Part.Get(); C && Pieces[I].bFrozen)
			if (const FBox B = C->Bounds.GetBox(); Near.Intersect(B) && B.Min.Z > FMath::Min(Was.Min.Z + 8.0, Was.Max.Z - 4.0)) Freeze(I, false);
}

void AVillageActor::Freeze(int32 I, bool bOn)
{
	FPiece& Q = Pieces[I];
	UVillageMeshComponent* C = Q.Part.Get();
	if (!C || Q.bFrozen == bOn) return;
	Q.bFrozen = bOn;
	Q.Still = 0.0;
	C->SetSimulatePhysics(!bOn);
}

int32 AVillageActor::NumMoving() const
{
	int32 N = 0;
	for (const FPiece& Q : Pieces) N += Q.Part.IsValid() && !Q.bFrozen;
	return N;
}

bool AVillageActor::Grab(const FVector& Eyes, const FVector& Way, double Reach)
{
	FHitResult Hit;
	if (Held != INDEX_NONE || !Trace(Eyes, Way, Reach, Hit)) return false;
	const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Hit.GetComponent());
	if (!C || C->Debris == INDEX_NONE || C->GetMass() > 120.0f) return false;
	Held = C->Debris;
	Freeze(Held, false);
	WakeOn(C->Bounds.GetBox());
	HeldTurn = Way.Rotation().Quaternion().Inverse() * C->GetComponentQuat();
	return true;
}
void AVillageActor::Carry(const FVector& To, const FRotator& Turn, float DeltaTime)
{
	UVillageMeshComponent* C = Pieces.IsValidIndex(Held) ? Pieces[Held].Part.Get() : nullptr;
	if (!C) { Held = INDEX_NONE; return; }
	// Pulled, not placed: it still knocks against walls.
	const FVector Off = To - C->GetCenterOfMass();
	C->SetPhysicsLinearVelocity((Off * 11.0).GetClampedToMaxSize(900.0));
	const FQuat Want = FRotator(0.0, Turn.Yaw, 0.0).Quaternion() * HeldTurn, Rest = Want * C->GetComponentQuat().Inverse();
	FVector Axis;
	double Angle;
	(Rest.W < 0.0 ? FQuat(-Rest.X, -Rest.Y, -Rest.Z, -Rest.W) : Rest).ToAxisAndAngle(Axis, Angle);
	C->SetPhysicsAngularVelocityInRadians(Axis * FMath::Clamp(Angle * 7.0, 0.0, 8.0));
	Pieces[Held].Still = 0.0;
}
void AVillageActor::LetGo(const FVector& Push)
{
	if (UVillageMeshComponent* C = Pieces.IsValidIndex(Held) ? Pieces[Held].Part.Get() : nullptr) C->SetPhysicsLinearVelocity(C->GetPhysicsLinearVelocity() * 0.35 + Push);
	Held = INDEX_NONE;
}

/** Crumbs and dust come and go all the time.  Were their part to have as many instances as there are just now, the engine would
 *  build it anew every frame.  So it keeps a few more than it needs, those without use shrunk to nothing. */
static void ShowInstances(UInstancedStaticMeshComponent* Part, TArray<FTransform>& Places)
{
	const int32 Shown = Places.Num(), Had = Part->GetInstanceCount();
	if (Part->IsVisible() != (Shown > 0)) Part->SetVisibility(Shown > 0);
	if (!Shown) return;
	const int32 All = FMath::Max(Had, FMath::DivideAndRoundUp(Shown, 32) * 32);
	for (int32 I = Shown; I < All; ++I) Places.Emplace(FQuat::Identity, Places[0].GetLocation(), FVector::ZeroVector);
	if (All > Had)
	{
		TArray<FTransform> More(Places.GetData() + Had, All - Had);
		Part->AddInstances(More, false, true);
	}
	Part->BatchUpdateInstancesTransforms(0, Places, true, false, true);
}

void AVillageActor::TickCrumbs(float DeltaTime)
{
	if (!Crumbs.Num() && !CrumbPart->IsVisible()) return;
	TArray<FTransform> Places;
	for (int32 I = Crumbs.Num() - 1; I >= 0; --I)
	{
		FCrumb& C = Crumbs[I];
		C.Life -= DeltaTime;
		if (C.Life <= 0.0f) { Crumbs.RemoveAtSwap(I, 1, EAllowShrinking::No); continue; }
		C.Way.Z -= 980.0 * DeltaTime;
		C.At += C.Way * DeltaTime;
		C.Turn += C.Spin * DeltaTime;
		const double Floor = FMath::Max(GroundAt(C.At), C.Floor) + 0.6;
		if (C.At.Z < Floor)
		{
			C.At.Z = Floor;
			C.Way = FVector(C.Way.X * 0.45, C.Way.Y * 0.45, FMath::Abs(C.Way.Z) > 60.0 ? -0.28 * C.Way.Z : 0.0);
			C.Spin *= 0.4f;
		}
	}
	for (const FCrumb& C : Crumbs) Places.Emplace(C.Turn, C.At, C.Size * FMath::Min(1.0f, 3.0f * C.Life));
	ShowInstances(CrumbPart, Places);
	for (int32 I = 0; I < Crumbs.Num(); ++I) CrumbPart->SetCustomData(I, { Crumbs[I].Color.R, Crumbs[I].Color.G, Crumbs[I].Color.B }, false);
}

static TAutoConsoleVariable<int32> RestPhysics(TEXT("Village.RestPhysics"), 1, TEXT("Stop working out physics while nothing moves."));

/** Two thousand walls stand still nearly all the time, yet the engine would go through them every frame. */
void AVillageActor::TickRest(double Now)
{
	if (World3->Changes != ChangesSeen || Running.IsValid() || Waiting.Num()) { ChangesSeen = World3->Changes; MovesUntil = Now + 1.5; }
	bool bMoves = Held != INDEX_NONE || Now < MovesUntil || !RestPhysics.GetValueOnGameThread();
	for (const FPiece& Q : Pieces) bMoves |= Q.Part.IsValid() && !Q.bFrozen;
	GetWorld()->bShouldSimulatePhysics = bMoves;
}

void AVillageActor::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	TickTextures();
	if (Running.IsValid() && Running.IsCompleted())
	{
		FNewsPtr News = Running.GetResult();
		Running = {};
		if (News->bNew) { PlaceVillage(*News); RunningWork = FWork(); }
		else if (News->bAhead)
		{
			if (RunningWork.bAhead) { AheadWork = MoveTemp(RunningWork); Ahead = News; RunningWork = FWork(); }
			else                                               // the blow landed while this was being worked out
			{
				World3->Parts.slabs[RunningWork.Panel] = MoveTemp(News->Wall);
				World3->Meshes[RunningWork.Panel] = MoveTemp(News->WallMesh);
				++World3->Blows;
				++World3->Changes;
				Finish(*News);
			}
		}
		else Finish(*News);
	}
	if (IsLoading()) return;
	if (bSkyDue)                                       // the light of the sky, with the finished houses in it
	{
		bSkyDue = false;
		for (TActorIterator<ASkyLight> It(GetWorld()); It; ++It) It->GetLightComponent()->RecaptureSky();
	}
	const double Now = GetWorld()->GetTimeSeconds();
	for (FPiece& Q : Pieces)
		if (Q.bThrough && Now - Q.Born > 0.35)
		{
			Q.bThrough = false;
			if (UVillageMeshComponent* C = Q.Part.Get()) C->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Block);
		}
	// The land is a sheet without thickness: what falls fast can be past it between two frames.  It is set back on top.
	for (FPiece& Q : Pieces)
	{
		UVillageMeshComponent* C = Q.Part.Get();
		if (!C || Q.bFrozen) continue;
		const FVector At = C->GetCenterOfMass();
		const double Ground = GroundAt(At);
		if (At.Z > Ground - 1.0) continue;
		C->SetWorldLocation(C->GetComponentLocation() + FVector(0, 0, Ground - At.Z + 4.0), false, nullptr, ETeleportType::TeleportPhysics);
		C->SetPhysicsLinearVelocity(C->GetPhysicsLinearVelocity() * FVector(0.3, 0.3, 0.0));
	}
	if (!Running.IsValid())
	{
		// Blows first; then whatever may fall, all of it at once.
		int32 I = Waiting.IndexOfByPredicate([](const FWork& W) { return W.Panel != INDEX_NONE || W.Slab; });
		if (I == INDEX_NONE) I = Waiting.IndexOfByPredicate([Now](const FWork& W) { return W.At <= Now; });
		if (I != INDEX_NONE)
		{
			FWork W = MoveTemp(Waiting[I]);
			Waiting.RemoveAt(I);
			if (W.Panel == INDEX_NONE && !W.Slab)
				for (int32 K = Waiting.Num() - 1; K >= 0; --K)
					if (Waiting[K].Panel == INDEX_NONE && !Waiting[K].Slab) { W.Touched.insert(W.Touched.end(), Waiting[K].Touched.begin(), Waiting[K].Touched.end()); Waiting.RemoveAt(K); }
			Begin(MoveTemp(W));
		}
		else StartAhead();
	}
	if (WarmUp > 0 && --WarmUp == 0)
		if (const APlayerController* C = GetWorld()->GetFirstPlayerController())
		{
			FVector Eyes;
			FRotator Look;
			C->GetPlayerViewPoint(Eyes, Look);
			FPuff& P = Puffs.AddDefaulted_GetRef();
			P.At = Eyes + Look.Vector() * 160.0; P.Way = FVector::ZeroVector; P.Color = FLinearColor::Black; P.Thick = 0.0f; P.Life = 0.4f;
			FCrumb& B = Crumbs.AddDefaulted_GetRef();
			B.At = P.At; B.Way = FVector::ZeroVector; B.Turn = B.Spin = FRotator::ZeroRotator; B.Size = FVector(0.0005); B.Color = FLinearColor::Black; B.Life = 0.4f;
		}
	TickRest(Now);
	TickKnocks(Now);
	TickCrumbs(DeltaTime);
	TickDust(DeltaTime);
	SleepClock += DeltaTime;
	if (SleepClock > 0.25)
	{
		for (int32 I = 0; I < Pieces.Num(); ++I)
		{
			FPiece& Q = Pieces[I];
			UVillageMeshComponent* C = Q.Part.Get();
			if (!C || Q.bFrozen || I == Held) continue;
			const double Speed = C->GetPhysicsLinearVelocity().Size(), Spin = C->GetPhysicsAngularVelocityInDegrees().Size();
			Q.Still = Speed < 6.0 && Spin < 14.0 ? Q.Still + SleepClock : 0.0;
			if (Q.Still > 1.2) Freeze(I, true);
			else if (C->GetComponentLocation().Z < GroundAt(C->GetComponentLocation()) - 300.0) { UE_LOG(LogVillage, Warning, TEXT("A piece fell out of the world.")); RemovePiece(I); }
		}
		SleepClock = 0.0;
	}
}

void AVillageActor::AddDust(const FVector& At, const FVector& Out, int32 Of, double Much)
{
	const Family Fam = stuffOf((village::Material)Of).family;
	Much *= Fam == Family::Wood ? 0.3 : Fam == Family::Tile || Fam == Family::Rotten ? 0.6 : 1.0;
	const FLinearColor Mean = Textures.IsValid() ? Textures->MeanColor(Of) : FLinearColor(0.2f, 0.17f, 0.14f);
	// Broken stuff is paler than its face.  Indoors there is less light on it.
	const float Light = World3.IsValid() && World3->ThePlan.insideBuilding({ At.X, At.Y }, -20.0) ? 0.55f : 1.7f;
	const FLinearColor Color = FMath::Lerp(Mean, FLinearColor(0.42f, 0.37f, 0.31f), 0.6f) * Light;
	const int32 N = FMath::Clamp((int32)FMath::CeilToInt(3.2 * Much), 1, 6);
	for (int32 K = 0; K < N; ++K)
	{
		if (Puffs.Num() >= 40) Puffs.RemoveAt(0, 1, EAllowShrinking::No);
		FPuff& P = Puffs.AddDefaulted_GetRef();
		const FVector Side = FMath::VRand();
		P.At = At + Side * FMath::FRandRange(2.0, 14.0);
		P.Way = Out * FMath::FRandRange(20.0, 110.0) * FMath::Min(1.2, 0.5 + Much) + Side * 34.0 + FVector(0, 0, 14.0);
		P.Color = Color * FMath::FRandRange(0.85f, 1.12f);
		P.Life = FMath::FRandRange(0.9f, 2.1f);
		P.Size = FMath::FRandRange(12.0f, 24.0f);
		P.Grow = (float)(FMath::FRandRange(38.0, 85.0) * FMath::Clamp(0.5 + 0.5 * Much, 0.5, 1.4));
		P.Turn = FMath::FRandRange(0.0f, 360.0f);
		P.Salt = FMath::FRand();
		P.Thick = (float)FMath::Clamp(0.30 + 0.28 * Much, 0.25, 0.75);
	}
}

void AVillageActor::TickDust(float DeltaTime)
{
	if (!Puffs.Num() && !DustPart->IsVisible()) return;
	FVector Eyes = FVector::ZeroVector;
	FRotator Look = FRotator::ZeroRotator;
	if (const APlayerController* C = GetWorld()->GetFirstPlayerController()) C->GetPlayerViewPoint(Eyes, Look);
	for (int32 I = Puffs.Num() - 1; I >= 0; --I)
	{
		FPuff& P = Puffs[I];
		if ((P.Age += DeltaTime) >= P.Life) { Puffs.RemoveAt(I, 1, EAllowShrinking::No); continue; }
		P.Way *= FMath::Exp(-3.2 * DeltaTime);                               // the air stops it soon
		P.At += (P.Way + FVector(9.0, 4.0, 3.0)) * DeltaTime;                 // and the wind carries it off
	}
	TArray<FTransform> Places;
	for (const FPuff& P : Puffs)
	{
		const FVector To = (Eyes - P.At).GetSafeNormal();
		const double Size = P.Size + P.Grow * (1.0 - FMath::Exp(-2.4 * P.Age));
		Places.Emplace(FQuat(To, FMath::DegreesToRadians(P.Turn + 9.0 * P.Age)) * FRotationMatrix::MakeFromZX(To, FVector::UpVector).ToQuat(), P.At, FVector(2.0 * Size / 100.0));
	}
	ShowInstances(DustPart, Places);
	for (int32 I = 0; I < Puffs.Num(); ++I)
	{
		const FPuff& P = Puffs[I];
		const float T = P.Age / P.Life;
		DustPart->SetCustomData(I, { P.Color.R, P.Color.G, P.Color.B, P.Thick * FMath::Min(1.0f, 9.0f * T) * FMath::Square(1.0f - T), P.Salt }, false);
	}
}

void AVillageActor::TickKnocks(double Now)
{
	int32 Heard = 0;
	for (FPiece& Q : Pieces)
	{
		const UVillageMeshComponent* C = Q.Part.Get();
		if (!C || Q.bFrozen) { Q.Speed = FVector::ZeroVector; continue; }
		const FVector Was = Q.Speed, Is = Q.Speed = C->GetPhysicsLinearVelocity();
		const double Hit = (Was - Is).Size();
		if (Hit < 230.0 || Is.Size() > Was.Size() || Now - Q.Born < 0.12 || Now - Q.Knock < 0.35) continue;
		Q.Knock = Now;
		const double Weight = FMath::Clamp(Q.Volume / 9000.0, 0.05, 1.0) * FMath::Min(Hit / 500.0, 1.5);
		const int32 Of = Q.Slab->panel->core == Rock ? Q.Slab->panel->front : Q.Slab->panel->core;
		if (Weight > 0.08) AddDust(FVector(C->Bounds.Origin.X, C->Bounds.Origin.Y, C->Bounds.GetBox().Min.Z + 3.0), FVector::UpVector * 0.3, Of, 0.7 * Weight);
		if (++Heard <= 2 && Now - KnockClock > 0.05) { KnockClock = Now; OnBlow.Broadcast(C->Bounds.Origin, Of, FMath::Clamp(Weight, 0.1, 1.0) - 1.05); }
	}
}

bool AVillageActor::FindPart(int32 KindOf, int32 Front, double Distance, FTransform& View) const
{
	if (!World3.IsValid()) return false;
	const Plan& P = World3->ThePlan;
	double Best = 0.0;
	for (size_t K = 0; K < P.panels.size(); ++K)
	{
		const Panel& Q = P.panels[K];
		if ((int32)Q.kind != KindOf || Q.fixed || (Front >= 0 && Q.front != Front) || Q.width < 60.0) continue;
		// A place with much of the part around it and nothing in front of it.
		const Slab& S = World3->Parts.slabs[K];
		for (const double F : { 0.5, 0.3, 0.7 })
		{
			const double U = F * Q.width, V = Q.kind == Kind::Wall ? FMath::Min(140.0, 0.5 * Q.height) : 0.5 * Q.height;
			int32 Around = 0;
			for (int32 J = -14; J <= 14; J += 4) for (int32 I = -14; I <= 14; I += 4) Around += S.solid((int32)(U / Cell) + I, (int32)(V / Cell) + J);
			const FVector Spot = Vec(Q.at(U, V)), Out = Vec(Q.N), Eye = Spot + Out * Distance;
			if (Around <= Best || Eye.Z < GroundAt(Eye) + 40.0) continue;
			FHitResult Hit;
			if (!Trace(Eye, -Out, Distance + 40.0, Hit) || !Cast<UVillageBody>(Hit.GetComponent()) || Cast<UVillageBody>(Hit.GetComponent())->Panel != (int32)K) continue;
			Best = Around;
			View = FTransform((-Out).Rotation(), Eye);
		}
	}
	return Best > 0.0;
}

FString AVillageActor::Describe(const UPrimitiveComponent* Part) const
{
	static const TCHAR* Kinds[] = { TEXT("wall"), TEXT("roof"), TEXT("floor"), TEXT("beam"), TEXT("door"), TEXT("step"), TEXT("chimney"), TEXT("garden wall"), TEXT("fence"), TEXT("furniture"), TEXT("trim") };
	if (!Part) return TEXT("nothing");
	if (const UVillageBody* B = Cast<UVillageBody>(Part); B && B->Panel != INDEX_NONE && World3.IsValid())
	{
		const Panel& P = World3->ThePlan.panels[B->Panel];
		return FString::Printf(TEXT("%s %d of house %d, %.0f by %.0f by %.0f cm, %.0f%% left"), Kinds[(int32)P.kind], B->Panel, P.building, P.width, P.height, P.thick, 100.0 * World3->Parts.slabs[B->Panel].solids / FMath::Max(1, World3->Parts.slabs[B->Panel].w * World3->Parts.slabs[B->Panel].h));
	}
	if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Part); C && C->Debris != INDEX_NONE) return FString::Printf(TEXT("a loose piece of %.0f kg"), C->GetMass());
	return Part->GetName();
}

TArray<AVillageActor::FWay> AVillageActor::GetWays() const
{
	TArray<FWay> Out;
	if (!World3.IsValid()) return Out;
	const Plan& P = World3->ThePlan;
	const auto On = [&](V2 At) { return FVector(At.x, At.y, P.groundAt(At)); };
	for (int32 I = 0; I < NumBuildings(); ++I)
	{
		const Building& B = P.buildings[I];
		const V2 In = B.right.side();
		const double Front = (B.middle - B.door).dot(In) - 0.5 * B.depth;          // from the spot before the door to the wall
		const V2 Room = B.door + In * (Front + 150.0);
		FWay& Door = Out.AddDefaulted_GetRef();
		Door.Name = FString::Printf(TEXT("door %d"), I);
		Door.Points = { On(B.door - In * 60.0), On(B.door), FVector(Room.x, Room.y, B.floor) };
		TArray<const Panel*> Treads;
		for (int32 K = 0; K < B.numPanels; ++K)
			if (const Panel& Q = P.panels[B.firstPanel + K]; Q.kind == Kind::Step && Q.origin.z > B.floor + 5.0) Treads.Add(&Q);
		if (Treads.Num() < 6) continue;
		Treads.Sort([](const Panel& X, const Panel& Y) { return X.origin.z < Y.origin.z; });
		const V3 Low = Treads[0]->at(0.5 * Treads[0]->width, 0.5 * Treads[0]->height), High = Treads.Last()->at(0.5 * Treads.Last()->width, 0.5 * Treads.Last()->height), Way = Treads[0]->V, Aside = Treads.Last()->U * -1;      // at the head of the stair one turns into the room
		FWay& Stair = Out.AddDefaulted_GetRef();
		Stair.Name = FString::Printf(TEXT("stair %d"), I);
		Stair.Points = { FVector(Low.x - 70.0 * Way.x, Low.y - 70.0 * Way.y, B.floor), Vec(Low), Vec(High), Vec(High) + Vec(Way) * 12.0, Vec(High) + Vec(Way) * 12.0 + Vec(Aside) * 110.0 };
	}
	for (size_t L = 0; L < P.lanes.size(); ++L)
	{
		FWay& Lane = Out.AddDefaulted_GetRef();
		Lane.Name = FString::Printf(TEXT("lane %d"), (int32)L);
		for (size_t K = 0; K < P.lanes[L].points.size(); K += 3)
			if (const V2 At = P.lanes[L].points[K].p; At.length() < 12300.0) Lane.Points.Add(On(At));
	}
	return Out;
}

FTransform AVillageActor::GetInside(int32 BuildingIndex, int32 Storey) const
{
	if (!World3.IsValid() || BuildingIndex < 0 || BuildingIndex >= NumBuildings()) return Start;
	const Building& B = World3->ThePlan.buildings[BuildingIndex];
	const V2 In = B.right.side(), At = B.middle - B.right * (0.32 * B.width) - In * (0.22 * B.depth), To = B.middle + B.right * (0.3 * B.width) + In * (0.4 * B.depth);
	return FTransform(FRotator(-7.0, FMath::RadiansToDegrees(FMath::Atan2(To.y - At.y, To.x - At.x)), 0.0), FVector(At.x, At.y, B.floor + 95.0 + 268.0 * FMath::Clamp(Storey, 0, B.storeys - 1)));
}

FTransform AVillageActor::GetViewOf(int32 BuildingIndex, int32 Wall, double Distance) const
{
	if (!World3.IsValid() || BuildingIndex < 0 || BuildingIndex >= NumBuildings()) return Start;
	const Plan& P = World3->ThePlan;
	const Building& B = P.buildings[BuildingIndex];
	int32 Seen = 0;
	for (int32 K = 0; K < B.numPanels; ++K)
	{
		const Panel& Q = P.panels[B.firstPanel + K];
		if (Q.kind != Kind::Wall || !Q.grounded || Seen++ != Wall) continue;
		const FVector Middle = Vec(Q.at(0.5 * Q.width, FMath::Min(150.0, 0.5 * Q.height))), Eye = Middle + Vec(Q.N) * Distance;
		return FTransform((-Vec(Q.N)).Rotation(), Eye);
	}
	return Start;
}
