#include "VillageActor.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"

#include "Async/ParallelFor.h"
#include "Components/CapsuleComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/CollisionProfile.h"
#include "Engine/SkyLight.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2DArray.h"
#include "Engine/World.h"
#include "Engine/OverlapResult.h"
#include "EngineUtils.h"
#include "GameFramework/Character.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/WorldSettings.h"
#include "HAL/PlatformTime.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/ConfigCacheIni.h"
#include "PhysicsEngine/PhysicsSettings.h"
#include "PhysicsEngine/BodyInstance.h"
#include "VillageGolem.h"
#include "VillageGolems.h"
#include "VillageScenery.h"



#include <algorithm>
#include <deque>
#include <map>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

using namespace village;

namespace
{
	FVector Vec(const V3& P) { return FVector(P.x, P.y, P.z); }
	V3 Plain(const FVector& P) { return { P.X, P.Y, P.Z }; }

	/** Which face of a part a blow is for: the one it comes at.  A blow on the side of a column or a beam of a frame comes at
	 *  neither: it is for the face nearer to where it landed.  (Only there: a wall of a village is struck as it always was.) */
	bool FromBehind(const Panel& P, const FVector& Way, const FHitResult& Hit)
	{
		if (P.frame && P.thick >= 24.0 && FMath::Abs(Plain(Hit.ImpactNormal).dot(P.N)) < 0.5) return (P.origin - Plain(Hit.ImpactPoint)).dot(P.N) > 0.5 * P.thick;
		return Plain(Way).dot(P.N) > 0.0;
	}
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
	std::shared_ptr<TreePart> Tree;               // or a part of a tree
	FVillageMeshPtr Leaves;
	FVector Spin = FVector::ZeroVector;           // radians a second
	FVector Along = FVector::ZeroVector;          // the way its trunk points
};
inline double KgOf(const FVillageNewPiece& N) { return N.Volume * (N.Tree ? 0.7 : stuffOf(N.Part->panel->core).density) / 1000.0; }

/** A piece that fell long before the player came, where it lies.  Only the game thread touches it once the village stands. */
struct FVillageRest
{
	FVillageNewPiece Piece;
	Mesh Shape;                                   // about its origin, as it was in the wall
	FTransform Place;
	int32 Group = 0;
	bool bGone = false;                           // it has become a loose piece
};
/** What still stands of a tree that has been struck. */
struct FVillageStump
{
	int32 Plant = INDEX_NONE;
	FVector At = FVector::ZeroVector;
	FVillageMeshPtr Wood, Leaves;
	TArray<FVillageBox> Boxes;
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
	TArray<TPair<int32, FVillageMeshPtr>> Stones; // the stones that stand out of a face near by (2 x panel, + 1 for the back)
	FVillageMeshPtr Door;                         // a door that leaves its house to swing
	TArray<FVillageBox> DoorBoxes;
	TArray<FVillageStump> Stumps;
	struct FGreen { int32 Square; FVillageMeshPtr Wood, Leaves; };
	TArray<FGreen> Greens;                        // squares of the land that have lost a tree
	bool bEdges = false, bFell = false, bStands = false;      // bStands: the last piece is what still stands of something built
	std::shared_ptr<TreePart> Tree;               // what is left of the struck part of a tree: it is drawn anew
	FVillageNewPiece Rest;
	// Worked out ahead of a blow: the wall as it will be, and how often the village had changed until then.
	bool bAhead = false;
	uint64 Changes = 0;
	Slab Wall;
	Mesh WallMesh;
	// A whole new village:
	bool bNew = false;
	TSharedPtr<FVillageWorld, ESPMode::ThreadSafe> World;
	TArray<FVector> GroupPlaces, GroundPlaces;
	TArray<FVillageMeshPtr> Rests;                // of every group, what lies about since long ago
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
	std::vector<Mesh> Meshes;                     // of every panel
	std::vector<FVillageRest> Rests;              // what lies about since long ago
	std::vector<int> GroupOf;
	std::vector<std::vector<int>> Members;
	std::vector<V3> Origins;
	uint64 Blows = 0, Changes = 0;                // how often something was broken or fell
	std::deque<Panel> Made;                       // what built things and smashed golems are cut from; they stay as long as the village
	std::vector<uint8_t> Shown;                   // of every panel, the faces whose stones are shown: 1 the front, 2 the back.  Set while no work is going on.
	std::map<int, TreePart> Standing;             // trees that have been struck, as far as they still stand
	std::vector<uint8_t> Felled;                  // plants that no longer belong to their square of the land
	std::vector<V3> Squares;                      // where the squares' zeros lie
	static constexpr int Step = 32, Across = (Plan::Nodes - 1) / Step;     // the land goes in squares of 32 m
	/** Boxes that follow a wall: with fewer, a gable's windows and the holes in a broken wall are not where they are seen. */
	static constexpr int MostBoxes = 160;

	void Remesh(int P)
	{
		Meshes[P].clear();
		Parts.slabs[P].mesh(Origins[GroupOf[P]], ThePlan.panels[P].building >= 0, Meshes[P]);
	}
	FVillageMeshPtr StonesOf(int Face) const
	{
		Mesh M;
		Parts.slabs[Face / 2].raise(Origins[GroupOf[Face / 2]], ThePlan.panels[Face / 2].building >= 0, (Face & 1) != 0, M);
		return FVillageMeshData::From(M);
	}
	FVillageMeshPtr Join(int G) const
	{
		TArray<const Mesh*> All;
		for (const int P : Members[G]) All.Add(&Meshes[P]);
		return FVillageMeshData::From(All);
	}
	/** All that still lies about in a group since long ago. */
	FVillageMeshPtr JoinRests(int G) const
	{
		Mesh M;
		for (const FVillageRest& R : Rests)
		{
			if (R.Group != G || R.bGone) continue;
			const uint32_t First = (uint32_t)M.vertices.size();
			const FVector To = R.Place.GetLocation() - Vec(Origins[G]);
			const auto Turn = [&](float& X, float& Y, float& Z, const FVector& Off) { const FVector P = R.Place.TransformVectorNoScale(FVector(X, Y, Z)) + Off; X = (float)P.X; Y = (float)P.Y; Z = (float)P.Z; };
			for (Vertex V : R.Shape.vertices)
			{
				Turn(V.x, V.y, V.z, To);
				Turn(V.nx, V.ny, V.nz, FVector::ZeroVector);
				Turn(V.ax, V.ay, V.az, FVector::ZeroVector);
				Turn(V.bx, V.by, V.bz, FVector::ZeroVector);
				M.vertices.push_back(V);
			}
			for (const uint32_t I : R.Shape.indices) M.indices.push_back(First + I);
		}
		return FVillageMeshData::From(M);
	}
	static TArray<FVillageBox> BoxesOf(const Slab& S, const V3& Origin, int Most, double Shrink)
	{
		const Panel& P = *S.panel;
		if (S.loose)
		{
			// Where only one leaf of a wall came off, a piece is half as thick, and it may be so only in part.
			constexpr uint8_t Both = Slab::HalfFront | Slab::HalfBack;
			int Of[4] = {};
			for (const uint8_t C : S.cell) if (C & Slab::Solid) ++Of[(C & Both) / Slab::HalfFront];
			if (Of[1] || Of[2])
			{
				TArray<FVillageBox> All;
				for (int K = 0; K < 3; ++K)
				{
					if (!Of[K]) continue;
					Slab Part = S;
					Part.loose = false;
					for (uint8_t& C : Part.cell) if ((C & Both) / Slab::HalfFront != K) C &= ~Slab::Solid;
					All.Append(BoxesOf(Part, Origin, Most, Shrink, K == 1 ? 0.5 * P.thick : 0.0, K == 2 ? 0.5 * P.thick : P.thick));
				}
				if (All.Num()) return All;
			}
		}
		return BoxesOf(S, Origin, Most, Shrink, 0.0, P.thick);
	}
	static TArray<FVillageBox> BoxesOf(const Slab& S, const V3& Origin, int Most, double Shrink, double T0, double T1)
	{
		std::vector<BoxShape> Shapes;
		S.boxes(Shapes, Most);
		const Panel& P = *S.panel;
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
	static TArray<FVillageBox> BoxesOf(const std::vector<Timber::Bone>& Bones, double Share, double Least)
	{
		TArray<FVillageBox> Out;
		for (const Timber::Bone& B : Bones)
		{
			const FVector A = Vec(B.a), D = Vec(B.b) - A;
			const double Half = FMath::Max(Least, 0.5 * Share * (B.ra + B.rb));
			FVillageBox N;
			N.Center = A + 0.5 * D;
			N.Half = FVector(FMath::Max(1.0, 0.5 * D.Size() - 0.4), Half, Half);
			N.Turn = FRotationMatrix::MakeFromX(D).ToQuat();
			Out.Add(N);
		}
		return Out;
	}
	/** All trunks up to where nobody reaches, and the rim of the map: what one runs into out of doors. */
	TArray<FVillageBox> Edges() const
	{
		TArray<FVillageBox> Out;
		TArray<TArray<FVillageBox>> Each;
		Each.SetNum((int32)ThePlan.plants.size());
		ParallelFor(Each.Num(), [&](int32 K)
		{
			const Plant& Q = ThePlan.plants[K];
			if (Q.type == PlantType::Bush || Felled[K]) return;
			Timber Shape;
			growPlant(ThePlan, K, Q.at, nullptr, nullptr, nullptr, &Shape);
			Shape.trunk.resize(2);
			Each[K] = BoxesOf(Shape.trunk, 0.88, 2.0);
		});
		for (const TArray<FVillageBox>& E : Each) Out.Append(E);
		for (int K = 0; K < 4; ++K)
		{
			FVillageBox B;
			const double Rim = Plan::Half - 250.0;
			B.Center = FVector(K == 0 ? Rim : K == 1 ? -Rim : 0.0, K == 2 ? Rim : K == 3 ? -Rim : 0.0, 0.0);
			B.Half = K < 2 ? FVector(50.0, Rim, 20000.0) : FVector(Rim, 50.0, 20000.0);
			Out.Add(B);
		}
		return Out;
	}
	/** A part of a tree as a loose piece, its zero at the tree's foot. */
	FVillageNewPiece PieceOf(const TreePart& T, FVector& Middle) const
	{
		const Plant& P = ThePlan.plants[T.plant];
		FVillageNewPiece N;
		N.Tree = std::make_shared<TreePart>(T);
		N.Origin = Vec(P.at);
		Mesh Wood, Leaves;
		Timber Shape;
		growPlant(ThePlan, T.plant, { 0, 0, 0 }, &T, &Wood, &Leaves, &Shape);
		N.Mesh = FVillageMeshData::From(Wood);
		N.Leaves = FVillageMeshData::From(Leaves);
		// The outer half of a limb bends or snaps: were it stiff, a tree would come to stand on its twigs.
		if (T.limb < 0 && !Shape.trunk.empty())
		{
			bonesOf(Shape, T, true, &N.Volume);
			for (Timber::Limb& L : Shape.limbs) if (L.bones.size() > 1) L.bones.resize(1);
			N.Along = Vec(Shape.middle(T.to) - Shape.middle(T.from)).GetSafeNormal();
		}
		double Rest;
		const std::vector<Timber::Bone> Bones = bonesOf(Shape, T, true, N.Volume > 0.0 ? &Rest : &N.Volume);
		N.Boxes = BoxesOf(Bones, 0.86, 1.6);
		double All = 0.0;
		Middle = FVector::ZeroVector;
		for (const FVillageBox& B : N.Boxes) { const double V = B.Half.X * B.Half.Y * B.Half.Z; Middle += V * B.Center; All += V; }
		Middle /= FMath::Max(All, 1.0e-9);
		return N;
	}
	/** A blow on a tree that stands: chips, a deeper notch, and in the end it falls. */
	void Fell(int P, const V3& At, const V3& Way, Tool With, double Power, uint64 Salt, FVillageNews& News)
	{
		const Plant& Q = ThePlan.plants[P];
		auto Found = Standing.find(P);
		if (Found == Standing.end())
		{                                                                    // the first blow: it leaves its square of the land
			TreePart Whole;
			Whole.plant = P;
			Found = Standing.emplace(P, Whole).first;
			Felled[P] = 1;
			const int X = FMath::Clamp((int)((Q.at.x + Plan::Half) / (Step * Plan::Spacing)), 0, Across - 1), Y = FMath::Clamp((int)((Q.at.y + Plan::Half) / (Step * Plan::Spacing)), 0, Across - 1), S = Y * Across + X;
			Mesh Wood, Leaves;
			growPlants(ThePlan, X * Step, Y * Step, Step, Squares[S], &Felled, Wood, Leaves);
			News.Greens.Add({ S, FVillageMeshData::From(Wood), FVillageMeshData::From(Leaves) });
			if (Q.type != PlantType::Bush) { News.Edges = Edges(); News.bEdges = true; }
		}
		TreePart& Left = Found->second;
		std::vector<TreePart> Off;
		std::vector<Crumb> Chips;
		chop(ThePlan, Left, At - Q.at, Way, With, Power, Salt, Off, Chips);
		for (Crumb& C : Chips) { C.at = C.at + Q.at; News.Crumbs.push_back(C); }
		FVillageStump& Stump = News.Stumps.AddDefaulted_GetRef();
		Stump.Plant = P;
		Stump.At = Vec(Q.at);
		Mesh Wood, Leaves;
		Timber Shape;
		growPlant(ThePlan, P, { 0, 0, 0 }, &Left, &Wood, &Leaves, &Shape);
		Stump.Wood = FVillageMeshData::From(Wood);
		Stump.Leaves = FVillageMeshData::From(Leaves);
		if (Q.type != PlantType::Bush) Stump.Boxes = BoxesOf(bonesOf(Shape, Left, false), 0.86, 2.0);
		for (const TreePart& T : Off)
		{
			FVector Middle;
			FVillageNewPiece N = PieceOf(T, Middle);
			if (T.limb < 0 && Q.type != PlantType::Bush)
			{
				// Away from whoever struck it, and to the side it leans to: it turns about the cut.
				const FVector Foot = Vec(Shape.middle(T.from)), Lean = Middle - Foot;
				const FVector To = (Vec(Way).GetSafeNormal2D() * 0.28 + FVector(Lean.X, Lean.Y, 0.0) / FMath::Max(1.0, Lean.Size())).GetSafeNormal2D();
				N.Spin = FVector::CrossProduct(FVector::UpVector, To) * 0.42;
				N.Speed = FVector::CrossProduct(N.Spin, Lean);
				News.bFell = true;
			}
			else { N.Spin = FVector(0.4, 0.3, 0.2); N.Speed = Vec(Way).GetSafeNormal2D() * 70.0 + FVector(0.0, 0.0, 25.0); }
			News.Pieces.Add(MoveTemp(N));
		}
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
			News.Bodies.Emplace(P, BoxesOf(Parts.slabs[P], { 0, 0, 0 }, MostBoxes, 0.0));
			for (int Side = 0; Side < 2; ++Side) if (Shown[P] & (1 << Side)) News.Stones.Emplace(2 * P + Side, StonesOf(2 * P + Side));
		}
		std::sort(Dirty.begin(), Dirty.end());
		Dirty.erase(std::unique(Dirty.begin(), Dirty.end()), Dirty.end());
		for (const int G : Dirty) News.Groups.Emplace(G, Join(G));
		News.Touched = Changed;
		AddPieces(O, Way, Salt, News);
		News.Crumbs.insert(News.Crumbs.end(), O.crumbs.begin(), O.crumbs.end());
	}
	/** Since powder went off here, what comes down in heaps has simpler bodies: with 16 boxes each, a heap takes a tenth of a second a frame. */
	bool bBlasted = false;

	static FVillageNewPiece PieceFrom(const Piece& Q, Mesh& M, bool& Leaf, int Most = 16)
	{
		const Panel& P = *Q.slab->panel;
		Leaf = false;
		for (const uint8_t C : Q.slab->cell) if (C & Slab::Solid) { Leaf = (C & (Slab::HalfFront | Slab::HalfBack)) != 0; break; }
		FVillageNewPiece N;
		N.Part = Q.slab;
		N.Panel = Q.panel;
		const V3 Origin = P.at(Q.middle.x, Q.middle.y, 0.5 * P.thick);
		N.Origin = Vec(Origin);
		Q.slab->mesh(Origin, false, M);
		N.Mesh = FVillageMeshData::From(M);
		N.Boxes = BoxesOf(*Q.slab, Origin, Most, 0.6);      // with fewer, ragged pieces reach out of their boxes and into each other
		int Halves = 0;
		for (const uint8_t C : Q.slab->cell) Halves += (C & Slab::Solid) && (C & (Slab::HalfFront | Slab::HalfBack));
		N.Volume = Q.slab->volume() * (1.0 - 0.5 * Halves / FMath::Max(1, Q.slab->solids));
		return N;
	}
	void AddPieces(const Outcome& O, const FVector& Way, uint64 Salt, FVillageNews& News)
	{
		Random R(hashOf(Salt, 31));
		for (const Piece& Q : O.pieces)
		{
			const Panel& P = *Q.slab->panel;
			Mesh M;
			bool Leaf;
			FVillageNewPiece N = PieceFrom(Q, M, Leaf, bBlasted && O.pieces.size() > 6 ? 8 : 16);
			const FVector Loose3(R.range(-1, 1), R.range(-1, 1), R.range(-0.4, 1));
			// What goes through the wall flies on; the near leaf falls back towards whoever struck it.
			N.Speed = Q.speed > 0 ? (Leaf ? Way * -FMath::Max(110.0, 0.4 * Q.speed) : Way * FMath::Max(90.0, Q.speed)) + Loose3 * (0.22 * Q.speed) : Loose3 * 14.0;
			N.bThrough = Q.speed > 0;
			// The floor of a ground floor has nowhere to go but up: its boards and stones jump out of their bed.
			if (P.kind == Kind::Floor && P.grounded && Q.speed > 0) N.Speed = FVector(R.range(-55, 55), R.range(-55, 55), R.range(110, 210)) * (Leaf ? 0.6 : 1.0);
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
			FVillageRest Rest;
			bool Leaf;
			Rest.Piece = PieceFrom(Q, Rest.Shape, Leaf);
			if (!Rest.Piece.Boxes.Num() || !Rest.Shape.indices.size()) continue;
			Rest.Group = Q.panel >= 0 ? GroupOf[Q.panel] : 0;
			Rest.Place = FTransform(FMatrix(Vec(Turn(1, 0, 0)), Vec(Turn(0, 1, 0)), Vec(Turn(0, 0, 1)), FVector::ZeroVector).ToQuat(), FVector(At.x, At.y, Floor + 0.5 * P.thick - 1.0));
			Rests.push_back(MoveTemp(Rest));
		}
	}
};

// ---- On the worker thread ---------------------------------------------------------------------------------------------

namespace
{
	using FNewsPtr = TSharedPtr<FVillageNews, ESPMode::ThreadSafe>;

	static_assert((int32)EVillagePlace::Village == (int32)village::Place::Village && (int32)EVillagePlace::Offices == (int32)village::Place::Offices && (int32)village::Place::Count == 2, "EVillagePlace names every village::Place, in its order");

	FNewsPtr MakeVillage(uint64 Seed, village::Place Which, const TFunction<void(Plan&)>& Planner)
	{
		const double Began = FPlatformTime::Seconds();
		FNewsPtr News = MakeShared<FVillageNews, ESPMode::ThreadSafe>();
		News->bNew = true;
		TSharedPtr<FVillageWorld, ESPMode::ThreadSafe> W = MakeShared<FVillageWorld, ESPMode::ThreadSafe>();
		News->World = W;
		if (Planner) Planner(W->ThePlan);
		else { village::Settings How; How.place = Which; W->ThePlan.make(Seed, How); }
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
		for (size_t K = 0; K < P.panels.size(); ++K) W->Members[W->GroupOf[K]].push_back((int)K);
		// What the decay left without support fell long ago.
		std::vector<int> All;
		for (int K = 0; K < (int)P.panels.size(); ++K) All.push_back(K);
		for (int Round = 0; Round < 12; ++Round)
		{
			Outcome O;
			W->Parts.settle(All, O, true);
			if (O.pieces.empty() && !O.gone) break;
			W->LayRubble(O, Seed + Round);
		}
		W->Meshes.assign(P.panels.size(), {});
		W->Shown.assign(P.panels.size(), 0);
		News->Bodies.SetNum((int32)P.panels.size());
		ParallelFor((int32)P.panels.size(), [&](int32 K)
		{
			W->Remesh(K);
			News->Bodies[K] = { K, FVillageWorld::BoxesOf(W->Parts.slabs[K], { 0, 0, 0 }, FVillageWorld::MostBoxes, 0.0) };
		});
		for (int G = 0; G < NumG; ++G) News->GroupPlaces.Add(Vec(W->Origins[G]));
		News->Groups.SetNum(NumG);
		News->Rests.SetNum(NumG);
		ParallelFor(NumG, [&](int32 G) { News->Groups[G] = { G, W->Join(G) }; News->Rests[G] = W->JoinRests(G); });
		const double Raised = Ms(Began);
		W->Felled.assign(P.plants.size(), 0);
		if (Planner)
		{
			News->Milliseconds = Raised;
			UE_LOG(LogVillage, Log, TEXT("A structure of %d parts.  Planned in %.0f ms, raised in %.0f."), (int)P.panels.size(), Planned, Raised - Planned);
			return News;
		}
		// The land in squares of 32 m, with its grass, and the country around it.
		constexpr int Step = FVillageWorld::Step, Across = FVillageWorld::Across;
		W->Squares.resize(Across * Across);
		int32 Blades = 0, Leafage = 0;
		News->Grounds.SetNum(Across * Across);
		News->GroundPlaces.SetNum(Across * Across);
		ParallelFor(Across * Across, [&](int32 At)
			{
				FVillageNews::FGround& G = News->Grounds[At];
				Mesh M, Wood, Leaves, Grass;
				const V3 Origin = makeGround(P, At % Across * Step, At / Across * Step, Step, M, Wood, Leaves, Grass);
				News->GroundPlaces[At] = Vec(Origin);
				W->Squares[At] = Origin;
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
		News->Edges = W->Edges();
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
	TArray<int32> Due;                            // the slices to make, in the order in which they are begun: the village's first
	TArray<FVillageSlice> Slices;
	TArray<int32> Fresh;                          // finished, not yet shown
	TArray<int32> Failed;                         // those that could not be made
	int32 Left = 0, LeftAfter = 0;                // still to be made or given up: of the village's slices, and of those after them
	bool bAfterMade = false;                      // one of those after the village's was made, so their file is to be written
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
bool AVillageActor::IsBusy() const { return (Running.IsValid() && !RunningWork.Stones.Num()) || Waiting.Num() > 0 || Swings.Num() > 0 || !bReady; }

void AVillageActor::BeginPlay()
{
	Super::BeginPlay();
	bLand = !GetPlanner();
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
	if (bLand && FParse::Value(FCommandLine::Get(), TEXT("VillageSeed="), Asked)) Seed = FCString::Atoi64(*Asked);
	FParse::Value(FCommandLine::Get(), TEXT("VillageTextureThreads="), TextureThreads);
	Build(Seed);
}

/** Another structure in this level whose networks are read, and whose textures are those of the same seed. */
AVillageActor* AVillageActor::FindLender(bool bSameSeed) const
{
	if (!bLand)
		for (TActorIterator<AVillageActor> It(GetWorld()); It; ++It)
			if (AVillageActor* A = *It; A != this && !A->bLand && !A->IsActorBeingDestroyed() && A->Textures.IsValid() && A->Lender.IsExplicitlyNull() && (!bSameSeed || (A->Seed == Seed && A->Colors && A->Normals))) return A;
	return nullptr;
}

void AVillageActor::LoadNetworks()
{
	if (const AVillageActor* Other = FindLender(false); Other && Other->bNetworksOnCard == bNetworksOnCard) { Textures = Other->Textures; Net = Other->Net; return; }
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
	if (bOnCard == bNetworksOnCard || IsLoading()) return;
	if (Running.IsValid()) Running.Wait();                     // it keeps the networks it began with, and Tick takes what it made
	bNetworksOnCard = bOnCard;
	if (GConfig)
	{
		GConfig->SetString(TEXT("Village"), TEXT("Networks"), bOnCard ? TEXT("Card") : TEXT("Processor"), GGameUserSettingsIni);
		GConfig->Flush(false, GGameUserSettingsIni);
	}
	DropAim();
	LoadNetworks();
}

/** Physics may take at most two steps a frame, or as many as the project says. */
static void SetFewSteps(bool bFew)
{
	UPhysicsSettings* Physics = GetMutableDefault<UPhysicsSettings>();
	static const int32 Usual = Physics->MaxSubsteps;
	Physics->MaxSubsteps = bFew ? FMath::Min(2, Usual) : Usual;
}

void AVillageActor::EndPlay(const EEndPlayReason::Type Reason)
{
	if (bFewSteps) SetFewSteps(bFewSteps = false);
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
	HideGhost();
	for (UVillageBody* C : Bodies) if (C) C->DestroyComponent();
	for (UVillageBody* C : RestBodies) if (C) C->DestroyComponent();
	for (UVillageMeshComponent* C : RestParts) if (C) C->DestroyComponent();
	RestBodies.Reset(); RestParts.Reset();
	for (const TPair<int32, TObjectPtr<UVillageMeshComponent>>& C : Stones) if (C.Value) C.Value->DestroyComponent();
	for (const FSwing& S : Swings) if (S.Part.IsValid()) S.Part->DestroyComponent();
	for (TMap<int32, FStanding>* All : { &Standing, &Greens })
		for (const TPair<int32, FStanding>& S : *All)
			for (const TWeakObjectPtr<UVillageMeshComponent>& C : { S.Value.Wood, S.Value.Leaves }) if (C.IsValid()) C->DestroyComponent();
	for (const FPiece& Q : Pieces) if (Q.Leaves.IsValid()) Q.Leaves->DestroyComponent();
	Standing.Reset(); Greens.Reset(); Bared.Reset();
	Groups.Reset(); Grounds.Reset(); Loose.Reset(); Bodies.Reset(); Stones.Reset(); Swings.Reset();
	Felt = FVillageGrip();
	Pieces.Reset(); Crumbs.Reset(); Puffs.Reset(); Waiting.Reset();
	Ahead.Reset(); bAimed = false; StruckAt = 0.0;
	NumLoose = 0; Held = Underfoot = INDEX_NONE;
}

void AVillageActor::Build(int64 NewSeed)
{
	Seed = NewSeed;
	bReady = false;
	WayShut.Reset();
	SlabStuff.Reset();
	if (Running.IsValid()) Running.Wait();
	Running = {};
	Clear();
	StartTextures();
	Running = UE::Tasks::Launch(UE_SOURCE_LOCATION, [S = (uint64)NewSeed, Which = (village::Place)PlaceKind, Planner = GetPlanner()] { return MakeVillage(S, Which, Planner); }, UE::Tasks::ETaskPriority::High);
}

void AVillageActor::BuildPlace(EVillagePlace NewPlace, int64 NewSeed)
{
	PlaceKind = NewPlace;
	Build(NewSeed);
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
	bPowder = false;
	if (bFewSteps) SetFewSteps(bFewSteps = false);
	const double Began = FPlatformTime::Seconds();
	World3 = News.World;
	const Plan& P = World3->ThePlan;
	PlaceName = UTF8_TO_TCHAR(P.name.c_str());
	Standing3.SetNumUninitialized((int32)World3->Parts.slabs.size());
	for (int32 I = 0; I < Standing3.Num(); ++I) Standing3[I] = (float)PanelKg(I);
	BrokenKg = 0.0;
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
	RestParts.SetNum(News.Rests.Num());
	for (int32 G = 0; G < News.Rests.Num(); ++G)
		if (News.Rests[G].IsValid() && News.Rests[G]->NumTriangles)
		{
			UVillageMeshComponent* C = NewPart(Skin);
			C->SetRelativeLocation(News.GroupPlaces[G]);
			C->SetMesh(News.Rests[G]);
			C->bUseAsOccluder = false;
			C->SetCachedMaxDrawDistance(9000.0f);
			C->RegisterComponent();
			RestParts[G] = C;
		}
	RestBodies.SetNum((int32)World3->Rests.size());
	for (int32 I = 0; I < RestBodies.Num(); ++I)
	{
		const FVillageRest& R = World3->Rests[I];
		UVillageBody* C = NewObject<UVillageBody>(this, NAME_None, RF_Transient);
		C->Rest = I;
		C->SetupAttachment(Root);
		C->SetRelativeTransform(R.Place);
		C->SetBoxes(R.Piece.Boxes);
		if (R.Piece.Volume < 9000.0) C->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);      // as with loose pieces
		C->RegisterComponent();
		RestBodies[I] = C;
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
		if (const FVillageMeshPtr& M = Land.Grass; M->NumTriangles)
		{
			UVillageMeshComponent* D = NewPart(PlantMaterial.Get());
			D->SetRelativeLocation(News.GroundPlaces[G]);
			D->SetMesh(M);
			D->CastShadow = false;
			D->bUseAsOccluder = false;
			D->SetCullDistance(6200.0f);
			D->RegisterComponent();
			Grounds.Add(D);
		}
		SetGreen(Greens.FindOrAdd(G), News.GroundPlaces[G], Land.Wood, Land.Leaves);
	}
	if (bLand)
	{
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
		EdgePart = Edge;
	}
	// The land's four covers are other stuffs in another kind of place: which slices of the textures they are drawn with, and which of
	// the ground's three rules hold for what lies there (COVER and LAND in unreal/setup_village.py).  Asphalt has no joints for dirt to fill.
	if (GroundSkin)
	{
		const bool bStreets = P.place == village::Place::Offices;
		GroundSkin->SetVectorParameterValue(TEXT("Covers"), FLinearColor(bStreets ? (float)village::Asphalt : (float)village::Cobble, bStreets ? (float)village::Paving : (float)village::Trail, (float)village::DryGrass, (float)village::Rock));
		GroundSkin->SetVectorParameterValue(TEXT("Rules"), FLinearColor(bStreets ? 0.0f : 1.0f, 1.0f, 1.0f, 0.0f));
	}
	bReady = true;
	WarmUp = 4;
	bSkyDue = bLand;
	MakeTextures();
	Placed();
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
	TexturesToMake = 0;
	bPlanTextures = false;
	Lender.Reset();
	if (!Textures.IsValid()) return;
	if (AVillageActor* Other = FindLender(true))
	{
		Colors = Other->Colors;
		Normals = Other->Normals;
		if (Skin)
		{
			Skin->SetTextureParameterValue(TEXT("Colors"), Colors);
			Skin->SetTextureParameterValue(TEXT("Normals"), Normals);
		}
		if (Other->TexturesDone < Other->TexturesDue || !Other->bReady) Lender = Other;      // it is still making them, for both
		TexturesDone = TexturesDue = Other->TexturesDue;
		return;
	}
	if (!bLand) Colors = Normals = nullptr;               // others may still show those of the seed before
	// The village's own, which every place has.  What else this one is made of is known when it is planned (MakeTextures).
	TexturesDue = FMath::Min(Textures->NumMaterials(), FVillageTextures::NumVillageSlices);
	TArray<FVillageSlice> Slices;
	const bool bKept = Textures->ReadKept((uint64)Seed, Slices);
	if (bKept) TexturesDone = TexturesDue;
	else TexturesToMake = (1ull << TexturesDue) - 1;
	// A village and a structure by itself have the village's slices, as ever; another kind of place has those of its own stuffs after them.
	const int32 Count = bLand && PlaceKind != EVillagePlace::Village ? FVillageTextures::NumSlices : FVillageTextures::NumVillageSlices;
	if (bKept || !Colors || Colors->GetArraySize() != Count)
	{
		Colors = FVillageTextures::MakeArray(this, Slices, false, Count);
		Normals = FVillageTextures::MakeArray(this, Slices, true, Count);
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
	if (!Textures.IsValid() || TextureWork.IsValid()) return;
	TArray<FVillageSlice> Slices;
	TArray<int32> Kept;
	if (bReady && !bPlanTextures && World3.IsValid())
	{
		// Now it is known what else the place is made of.  A village is made of nothing else, so it reads and makes what it always did.
		bPlanTextures = true;
		const Plan& P = World3->ThePlan;
		uint64 Wanted = 0;
		for (const Panel& Q : P.panels)
			for (const village::Material M : { Q.front, Q.back, Q.core })
				if (M >= FVillageTextures::NumVillageSlices && M < FVillageTextures::NumSlices) Wanted |= 1ull << M;
		// Among offices the ground is of asphalt and paving, and windows have panes, which are no panels.
		if (P.place == village::Place::Offices) Wanted |= (1ull << village::Asphalt) | (1ull << village::Paving) | (1ull << village::Glass);
		if (Wanted && (!Colors || Colors->GetArraySize() < FVillageTextures::NumSlices))
		{
			// A village and a structure by itself have the village's slices only (StartTextures).  One that is given a stuff of another
			// kind of place has no slice for it: none is made or kept, and it is drawn with the last slice there is.
			UE_LOG(LogVillage, Warning, TEXT("%s holds stuffs of another kind of place, for which it has no textures: they are drawn like white brick."), *GetName());
			Wanted = 0;
		}
		if (Wanted)
		{
			Textures->ReadKeptTown((uint64)Seed, Slices);
			FString Plain;
			for (int32 K = FVillageTextures::NumVillageSlices; K < FVillageTextures::NumSlices; ++K)
			{
				if (!((Wanted >> K) & 1)) continue;
				if (Slices[K].IsValid()) Kept.Add(K);
				else if (Textures->CanMake(K)) TexturesToMake |= 1ull << K;
				else
				{
					Plain += FString::Printf(TEXT("%s%hs"), Plain.IsEmpty() ? TEXT("") : TEXT(", "), village::nameOf((village::Material)K));
					continue;
				}
				++TexturesDue;
			}
			if (!Plain.IsEmpty()) UE_LOG(LogVillage, Warning, TEXT("Nothing here makes the textures of %s, which village %lld has: they stay plain.  scripts/unreal/export_unreal_village.py --town writes town.onnx and town.json into %s."), *Plain, Seed, *FVillageTextures::DataFolder());
		}
	}
	const bool bMake = TexturesToMake && TextureThreads > 0;
	if (!bMake && !Kept.Num()) return;
	TextureWork = MakeShared<FTextureWork, ESPMode::ThreadSafe>();
	FTextureWork& Work = *TextureWork;
	Work.Seed = (uint64)Seed;
	Work.Slices = MoveTemp(Slices);                     // with all that was kept of the slices after the village's: their file is written whole
	Work.Slices.SetNum(FVillageTextures::NumSlices);
	Work.Fresh = MoveTemp(Kept);                        // these only wait to be put into the arrays, one a frame like the others
	Work.Began = FPlatformTime::Seconds();
	if (bMake)
	{
		for (int32 K = 0; K < FVillageTextures::NumSlices; ++K)
			if ((TexturesToMake >> K) & 1)
			{
				Work.Due.Add(K);
				++(K < FVillageTextures::NumVillageSlices ? Work.Left : Work.LeftAfter);
			}
		TexturesToMake = 0;
	}
	Work.AllParts = FMath::Max(1, Work.Due.Num() * Textures->PartsOfSlice());
	if (!Work.Due.Num())
	{
		Work.Parts = Work.AllParts;                     // nothing is left to make
		return;
	}
	// Nobody plays meanwhile, so they may have the whole processor.  Each works in about half a gigabyte.
	const int32 Room = (int32)(FPlatformMemory::GetStats().AvailablePhysical / (700ull << 20)), Threads = Textures->IsOnCard() ? 2 : FMath::Clamp(FMath::Min(TextureThreads, FPlatformMisc::NumberOfCores()), 1, FMath::Max(1, Room));      // one prepares while the card works for the other
	for (int32 T = 0; T < Threads; ++T)
		TextureWork->Threads.Add(UE::Tasks::Launch(UE_SOURCE_LOCATION, [W = TextureWork, Make = Textures]
		{
			for (int32 At; !W->bStop && (At = W->Next++) < W->Due.Num();)
			{
				const int32 I = W->Due[At];
				const bool bAfter = I >= FVillageTextures::NumVillageSlices;
				FVillageSlice S;
				const bool bMade = Make->Make(I, W->Seed, S, &W->bStop, &W->Parts);
				if (!bMade && W->bStop) return;                          // another seed is wanted
				bool bKeep = false, bKeepAfter = false;
				{
					FScopeLock Hold(&W->Lock);
					if (bMade)
					{
						W->Slices[I] = MoveTemp(S);
						W->Fresh.Add(I);
						W->bAfterMade |= bAfter;
					}
					else W->Failed.Add(I);                               // the others are made all the same
					if (bAfter) bKeepAfter = --W->LeftAfter == 0 && W->bAfterMade;
					else bKeep = --W->Left == 0;
				}
				// Outside the lock: the game must not wait for the disk.  Each file is written when the last slice of its own is there.
				if (bKeep) Make->Keep(W->Seed, W->Slices);
				if (bKeepAfter) Make->KeepTown(W->Seed, W->Slices);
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
		if (const int32 Lost = TextureWork->Failed.Num())      // the village opens all the same
		{
			FString Which;
			for (const int32 F : TextureWork->Failed) Which += FString::Printf(TEXT("%s%hs"), Which.IsEmpty() ? TEXT("") : TEXT(", "), village::nameOf((village::Material)F));
			UE_LOG(LogVillage, Error, TEXT("%d textures of village %lld could not be made (%s); their walls stay plain."), Lost, Seed, *Which);
			TexturesDone += Lost;
		}
		TextureWork.Reset();
		Textures->Rest();
		MakeTextures();                                  // should the place have been planned meanwhile: what else it is made of
		return;
	}
	FVillageTextures::Replace(Colors, I, S, false);
	FVillageTextures::Replace(Normals, I, S, true);
	if (++TexturesDone == TexturesDue && TextureWork->Threads.Num())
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
	if (!GetWorld()->LineTraceSingleByChannel(Hit, Eyes, Eyes + Way * Reach, ECC_Visibility, Q)) return false;
	// What belongs to somebody else is none of its business; a village still raises dust from other things that are struck.
	return Hit.GetActor() == this || (bLand && !Cast<AVillageActor>(Hit.GetActor()));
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
	W.bBack = FromBehind(P, Way, Hit);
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
	if (!bAimed || Running.IsValid() || Waiting.ContainsByPredicate([](const FWork& W) { return W.IsDeed(); }) || IsAheadFor(Aimed)) return;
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
	if (!ReadBlow(Eyes, Way, Up, Tool, Power, Reach, Hit, W))
	{
		if (FVector Where; Tool == EVillageTool::Hands || !bReady || PlantAt(Eyes, Way, Reach, nullptr, Where) == INDEX_NONE) return false;
		Hit = FHitResult();
		W.Way = Way; W.Power = Power; W.Tool = (village::Tool)Tool;
	}
	WakeHit(Hit);
	int32 Made = Soil;
	if (FVector Where; (W.Plant = PlantAt(Eyes, Way, Reach, &Hit, Where)) != INDEX_NONE)
	{
		W.Panel = INDEX_NONE;
		W.Hit = Where;
		W.Local = Plain(Where);
		W.LocalWay = Plain(Way);
		Made = RottenWood;
	}
	else if (W.Panel != INDEX_NONE)
	{
		const Panel& P = World3->ThePlan.panels[W.Panel];
		Made = W.bBack ? P.back : P.front;
	}
	else if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Hit.GetComponent()); C && C->Debris != INDEX_NONE && Pieces.IsValidIndex(C->Debris))
	{
		const FPiece& Q = Pieces[C->Debris];
		W.Piece = C->Debris;
		if (Q.Tree)
		{
			W.Tree = Q.Tree;
			W.Local = Plain(C->GetComponentTransform().InverseTransformPosition(Hit.ImpactPoint));
			W.LocalWay = Plain(C->GetComponentTransform().InverseTransformVectorNoScale(Way));
			Made = RottenWood;
		}
		else
		{
			const Panel& P = *Q.Slab->panel;
			const V3 In = Plain(C->GetComponentTransform().InverseTransformPosition(Hit.ImpactPoint) + Q.Origin) - P.origin;
			W.Slab = Q.Slab;
			W.bBuilt = Q.Built != INDEX_NONE;
			W.U = In.dot(P.U);
			W.V = In.dot(P.V);
			Made = P.core == Rock ? P.front : P.core;       // cut stone lies in front of rubble
		}
		// It flies off, and what lies loose around it is shaken too.
		for (int32 K = 0; K < Pieces.Num(); ++K)
		{
			UVillageMeshComponent* Part = Pieces[K].Part.Get();
			if (!Part || Pieces[K].Built != INDEX_NONE) continue;       // what was built stands fast
			const double D = K == C->Debris ? 0.0 : FVector::Dist(Part->GetCenterOfMass(), Hit.ImpactPoint);
			if (D > 40.0) continue;
			Freeze(K, false);
			Part->AddImpulseAtLocation(Way * ((110.0 + 170.0 * Power) * (1.0 - D / 45.0) * FMath::Min(Part->GetMass(), 40.0f)), D > 0.0 ? Part->GetCenterOfMass() : Hit.ImpactPoint);
		}
	}
	else
	{
		// The ground: only dust.
		OnBlow.Broadcast(Hit.ImpactPoint, Hit.ImpactNormal.Z > 0.5 ? Soil : RottenWood, Power);
		FVillageNews Dust;
		Random R(hashOf(++World3->Blows, 77));
		for (int32 K = 0; K < 8; ++K)
			Dust.Crumbs.push_back({ Plain(Hit.ImpactPoint), Plain(Hit.ImpactNormal * R.range(60, 190) + FVector(R.range(-70, 70), R.range(-70, 70), 40.0)), (float)R.range(0.7, 2.0), (uint8_t)(Hit.ImpactNormal.Z > 0.5 ? Soil : RottenWood) });
		// Apply reads whose news it is from RunningWork, which may be a blow still being worked out somewhere else.
		FWork Other = MoveTemp(RunningWork);
		RunningWork = FWork();
		Apply(Dust);
		RunningWork = MoveTemp(Other);
		return true;
	}
	OnBlow.Broadcast(W.Plant != INDEX_NONE ? W.Hit : Hit.ImpactPoint, Made, Power);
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
	if (RunningWork.Slab)
	{
		// Chips leave a loose piece where it lies now, not where it was in its wall.
		const UVillageMeshComponent* C = Pieces.IsValidIndex(RunningWork.Piece) && Pieces[RunningWork.Piece].Slab == RunningWork.Slab ? Pieces[RunningWork.Piece].Part.Get() : nullptr;
		if (!C) News.Crumbs.clear();
		for (Crumb& Q : News.Crumbs) Q.at = Plain(C->GetComponentTransform().TransformPosition(Vec(Q.at) - Pieces[RunningWork.Piece].Origin));
	}
	Apply(News);
	if (News.Pieces.Num()) PiecesCameOff(News.Pieces.Num(), RunningWork.Panel != INDEX_NONE || RunningWork.Slab ? RunningWork.Hit : News.Pieces[0].Mesh.IsValid() ? News.Pieces[0].Origin + News.Pieces[0].Mesh->Bounds.GetCenter() : News.Pieces[0].Origin);
	if (StruckAt > 0.0 && RunningWork.Panel != INDEX_NONE)
	{
		const double Late = 1000.0 * (FPlatformTime::Seconds() - StruckAt);
		Tally.Sum += Late;
		Tally.Longest = FMath::Max(Tally.Longest, Late);
		StruckAt = 0.0;
	}
	// A part that lost its support holds for a moment, then comes down.
	if (News.Touched.size() && (RunningWork.Panel != INDEX_NONE || RunningWork.Blast > 0.0 || News.bMore))
	{
		FWork Next;
		Next.Touched = News.Touched;
		Next.At = GetWorld()->GetTimeSeconds() + (RunningWork.Panel != INDEX_NONE ? 0.12 : 0.3);
		Waiting.Add(MoveTemp(Next));
	}
	RunningWork = FWork();
}

/** Pieces of a blast.  More of them are only slower, not bigger. */
static int32 BlastMost(double Radius)
{
	return FMath::RoundToInt32(FMath::Clamp(Radius / 9.0, 16.0, 26.0));
}

void AVillageActor::Begin(FWork&& Work)
{
	if (Running.IsValid()) { Waiting.Add(MoveTemp(Work)); return; }
	RunningWork = MoveTemp(Work);
	if (RunningWork.Door != INDEX_NONE && RunningWork.bHome)
	{
		Panel& P = World3->ThePlan.panels[RunningWork.Door];
		P.openTo(RunningWork.Angle);
	}
	for (const int32 Face : RunningWork.Stones) World3->Shown[Face / 2] |= 1 << (Face & 1);
	Running = UE::Tasks::Launch(UE_SOURCE_LOCATION, [W = World3, Net = Net, J = RunningWork]() mutable
	{
		const double Began = FPlatformTime::Seconds();
		FNewsPtr News = MakeShared<FVillageNews, ESPMode::ThreadSafe>();
		const uint64 Salt = hashOf(W->ThePlan.seed, 900, W->Blows + 1);
		if (!J.bAhead && !J.Stones.Num()) ++W->Blows;
		Outcome O;
		if (J.Stones.Num())
			for (const int32 Face : J.Stones) News->Stones.Emplace(Face, W->StonesOf(Face));
		else if (J.Door != INDEX_NONE)
		{
			const int G = W->GroupOf[J.Door];
			const Slab& Leaf = W->Parts.slabs[J.Door];
			if (J.bHome) W->Remesh(J.Door);
			else
			{
				Mesh M;
				Leaf.mesh(Leaf.panel->origin, Leaf.panel->building >= 0, M);
				News->Door = FVillageMeshData::From(M);
				News->DoorBoxes = FVillageWorld::BoxesOf(Leaf, Leaf.panel->origin, 24, 0.5);
				W->Meshes[J.Door].clear();
			}
			News->Bodies.Emplace(J.Door, J.bHome ? FVillageWorld::BoxesOf(Leaf, { 0, 0, 0 }, FVillageWorld::MostBoxes, 0.0) : TArray<FVillageBox>());
			News->Groups.Emplace(G, W->Join(G));
			++W->Changes;
		}
		else if (J.bPull)
		{
			W->Parts.pull(J.Panel, J.U, J.V, J.bBack, AVillageActor::MostPull, Salt, &O);
			++W->Changes;
			W->Report(O, J.Way, Salt, *News);
			for (FVillageNewPiece& N : News->Pieces) { N.Speed = FVector::ZeroVector; N.bThrough = true; }
		}
		else if (J.Blast > 0.0)
		{
			W->bBlasted = true;
			W->Parts.blast(Plain(J.Hit), J.Blast, Salt, BlastMost(J.Blast), O);
			++W->Changes;
			Random R(hashOf(Salt, 73));
			for (Crumb& C : O.crumbs) { const FVector Out = (Vec(C.at) - J.Hit).GetSafeNormal(); C.way = Plain(Out * R.range(150, 700) + FVector(R.range(-80, 80), R.range(-80, 80), R.range(60, 380))); }
			if (O.crumbs.size() > 220) O.crumbs.resize(220);
			W->Report(O, FVector::UpVector, Salt, *News);
			for (FVillageNewPiece& N : News->Pieces)
			{
				const FVector Out = N.Origin - J.Hit;
				N.Speed = Out.GetSafeNormal() * FMath::Clamp(900.0 * (1.0 - 0.55 * Out.Size() / J.Blast), 260.0, 900.0) * R.range(0.6, 1.1) + FVector(0, 0, R.range(60, 300));
				// Out of its wall, also when the powder went off inside it: else it would stay in the wall's thickness, and be stuck there.
				const FVector Across = N.Panel >= 0 ? Vec(W->ThePlan.panels[N.Panel].N).GetSafeNormal() : FVector::UpVector;
				const double Side = FVector::DotProduct(Out, Across) >= 0.0 ? 1.0 : -1.0;
				N.Speed += Across * Side * FMath::Max(0.0, 240.0 - Side * FVector::DotProduct(N.Speed, Across));
				N.bThrough = true;
			}
		}
		else if (J.Panel != INDEX_NONE)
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
		else if (J.Plant != INDEX_NONE)
		{
			W->Fell(J.Plant, J.Local, J.LocalWay, J.Tool, J.Power, Salt, *News);
			++W->Changes;
		}
		else if (J.Tree)
		{
			TreePart Left = *J.Tree;
			std::vector<TreePart> Off;
			chop(W->ThePlan, Left, J.Local, J.LocalWay, J.Tool, J.Power, Salt, Off, News->Crumbs);
			News->Tree = std::make_shared<TreePart>(Left);
			FVector Middle;
			News->Rest = W->PieceOf(Left, Middle);
			for (const TreePart& T : Off) News->Pieces.Add(W->PieceOf(T, Middle));
		}
		else if (J.Slab)
		{
			if (J.bBuilt) W->Parts.chip(*J.Slab, J.U, J.V, J.Tool, J.Power, Salt, O, News->bStands);
			else W->Parts.split(*J.Slab, J.U, J.V, J.Tool, J.Power, Salt, O);
			W->AddPieces(O, J.Way, Salt, *News);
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
	for (const int P : News.Touched)
		if (Standing3.IsValidIndex(P)) { const float Kg = (float)PanelKg(P); BrokenKg += FMath::Max(0.0f, Standing3[P] - Kg); Standing3[P] = Kg; }
	for (TPair<int32, FVillageMeshPtr>& G : News.Groups) if (Groups.IsValidIndex(G.Key)) Groups[G.Key]->SetMesh(G.Value);
	for (TPair<int32, FVillageMeshPtr>& S : News.Stones) SetStones(S.Key, S.Value);
	for (const TPair<int32, TArray<FVillageBox>>& B : News.Bodies) DropSwing(B.Key);       // it is home, or something broke it on its way
	if (News.Door.IsValid() && News.Door->NumTriangles)
	{
		const Panel& P = World3->ThePlan.panels[RunningWork.Door];
		UVillageMeshComponent* C = NewPart(Skin);
		C->SetRelativeLocation(Vec(P.origin));
		C->SetMesh(News.Door);
		C->SetBoxes(News.DoorBoxes);
		C->SetCollisionProfileName(UCollisionProfile::BlockAllDynamic_ProfileName);
		C->RegisterComponent();
		FSwing& S = Swings.AddDefaulted_GetRef();
		S.Panel = RunningWork.Door;
		S.Part = C;
		S.Start = S.From = S.Now = P.open;
		S.To = RunningWork.Aim;
		S.Took = RunningWork.Took;
		OnHinge.Broadcast(Vec(P.at(0.5 * P.width, 0.5 * P.height)), S.Took);
	}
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
			// What still stands of something built takes its place first, so that what it carries stays up.
			if (News.bStands)
			{
				const FVillageNewPiece& N = News.Pieces.Last();
				if (const int32 I = AddPiece(N, FTransform(Now.GetRotation(), Now.TransformPosition(N.Origin - Old.Origin)), FVector::ZeroVector); I != INDEX_NONE)
				{
					Freeze(I, true);
					Pieces[I].Built = Old.Built; Pieces[I].Stock = Old.Stock; Pieces[I].BuiltAt = Old.BuiltAt; Pieces[I].bGiven = Old.bGiven;
				}
			}
			if (Old.Built != INDEX_NONE) ++BuiltChanges;
			RemovePiece(RunningWork.Piece);
			for (int32 K = 0; K < News.Pieces.Num() - News.bStands; ++K)
			{
				const FVillageNewPiece& N = News.Pieces[K];
				const FVector Off = N.Origin - Old.Origin;
				AddPiece(N, FTransform(Now.GetRotation(), Now.TransformPosition(Off)), Speed + Now.TransformVectorNoScale(Off).GetSafeNormal() * 60.0 + FVector(0, 0, 40.0));
			}
		}
	}
	else if (News.Tree && Pieces.IsValidIndex(RunningWork.Piece) && Pieces[RunningWork.Piece].Tree == RunningWork.Tree && Pieces[RunningWork.Piece].Part.IsValid())
	{
		// A trunk or limb that lies about: its parts lie where it lay.
		const UVillageMeshComponent* C = Pieces[RunningWork.Piece].Part.Get();
		const FTransform Now = C->GetComponentTransform();
		const FVector Speed = C->GetPhysicsLinearVelocity(), Spin = C->GetPhysicsAngularVelocityInRadians();
		for (Crumb& Q : News.Crumbs) { Q.at = Plain(Now.TransformPosition(Vec(Q.at))); Q.way = Plain(Now.TransformVectorNoScale(Vec(Q.way))); }
		if (News.Pieces.Num() || News.Tree->empty())
		{
			RemovePiece(RunningWork.Piece);
			News.Pieces.Insert(News.Rest, 0);
			for (FVillageNewPiece& N : News.Pieces) { N.Spin = Spin; AddPiece(N, Now, Speed + FVector(0.0, 0.0, 12.0)); }
		}
		else
		{                                                                     // only a deeper notch
			Pieces[RunningWork.Piece].Tree = News.Tree;
			Pieces[RunningWork.Piece].Part->SetMesh(News.Rest.Mesh);
		}
	}
	else if (RunningWork.Piece == INDEX_NONE)
		for (const FVillageNewPiece& N : News.Pieces)
			if (const int32 I = AddPiece(N, FTransform(N.Origin), N.Speed); RunningWork.bPull && I != INDEX_NONE && Held == INDEX_NONE) Hold(I);
	for (const FVillageNews::FGreen& G : News.Greens) if (FStanding* S = Greens.Find(G.Square)) SetGreen(*S, FVector::ZeroVector, G.Wood, G.Leaves);
	if (News.bEdges && EdgePart.IsValid()) EdgePart->SetBoxes(News.Edges);
	for (const FVillageStump& S : News.Stumps)
	{
		FStanding& T = Standing.FindOrAdd(S.Plant);
		SetGreen(T, S.At, S.Wood, S.Leaves);
		if (UVillageMeshComponent* C = T.Wood.Get())
		{
			C->Plant = S.Plant;
			C->SetBoxes(S.Boxes);
			if (S.Boxes.Num()) C->SetCollisionProfileName(UCollisionProfile::BlockAllDynamic_ProfileName);
		}
		if (News.Pieces.Num() && World3->ThePlan.plants[S.Plant].type == PlantType::Bush) Bared.Add(S.Plant);
	}
	if (News.bFell) OnFell.Broadcast(RunningWork.Hit);
	double Floor = -1.0e9;
	if (RunningWork.Plant != INDEX_NONE || RunningWork.Tree)
	{
		AddDust(RunningWork.Hit - RunningWork.Way * 4.0, -RunningWork.Way, Pine, 0.35);
		Floor = GroundAt(RunningWork.Hit);
	}
	else if (RunningWork.bPull) AddDust(RunningWork.Hit, -RunningWork.Way, Soil, 0.25);
	else if (RunningWork.Panel != INDEX_NONE || RunningWork.Slab)
	{
		const village::Material Of = RunningWork.Slab ? (RunningWork.Slab->panel->core == Rock ? RunningWork.Slab->panel->front : RunningWork.Slab->panel->core) : RunningWork.bBack ? World3->ThePlan.panels[RunningWork.Panel].back : World3->ThePlan.panels[RunningWork.Panel].front;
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
	if (NumLoose - NumBuilt() >= MaxPieces)
	{
		int32 Out = INDEX_NONE;
		double Best = MAX_dbl;
		for (int32 I = 0; I < Pieces.Num(); ++I)
			if (Pieces[I].Part.IsValid() && I != Held && !Pieces[I].bTaken && !Pieces[I].bKeep && Pieces[I].Built == INDEX_NONE)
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
	const bool bThrough = New.bThrough && New.Panel >= 0;      // a part of a loose piece has no wall to leave
	if (bThrough) C->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Ignore);
	C->BodyInstance.bUseCCD = true;                            // thin and fast: else it is through a wall, or another piece, between two frames
	C->CastShadow = New.Volume > 2500.0;
	C->BodyInstance.SetMassOverride(FMath::Clamp(KgOf(New), 0.4, 900.0));
	C->BodyInstance.LinearDamping = New.Tree ? 0.03f : 0.08f;
	C->BodyInstance.AngularDamping = New.Tree ? 0.15f : 0.6f;
	C->BodyInstance.SetMaxDepenetrationVelocity(120.0f);
	C->BodyInstance.bSimulatePhysics = true;
	C->RegisterComponent();
	C->SetPhysicsLinearVelocity(Speed);
	if (New.Tree) C->SetPhysicsAngularVelocityInRadians(New.Spin);
	else C->SetPhysicsAngularVelocityInDegrees(FMath::VRand() * FMath::Min(Speed.Size() * 0.8, 260.0));
	int32 I = Pieces.IndexOfByPredicate([](const FPiece& Q) { return !Q.Part.IsValid(); });
	if (I == INDEX_NONE) { I = Pieces.AddDefaulted(); Loose.AddDefaulted(); }
	FPiece& Q = Pieces[I];
	Q = FPiece();
	Q.Part = C;
	Q.Slab = New.Part;
	Q.Tree = New.Tree;
	Q.Along = New.Along;
	if (New.Leaves.IsValid() && New.Leaves->NumTriangles)
	{
		UVillageMeshComponent* L = NewPart(PlantMaterial.Get());
		L->SetupAttachment(C);
		L->SetMesh(New.Leaves);
		L->CastShadow = false;
		L->bUseAsOccluder = false;
		L->RegisterComponent();
		Q.Leaves = L;
	}
	Q.Origin = New.Origin;
	Q.Volume = New.Volume;
	Q.Kg = KgOf(New);
	Q.Born = GetWorld()->GetTimeSeconds();
	Q.bThrough = bThrough;
	Loose[I] = C;
	C->Debris = I;
	++NumLoose;
	return I;
}

void AVillageActor::RemovePiece(int32 I)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].Part.IsValid()) return;
	const FBox Was = Pieces[I].Part->Bounds.GetBox();
	SlabStuff.Remove(Pieces[I].Slab.get());                    // another may come to lie at its address
	if (Pieces[I].Leaves.IsValid()) Pieces[I].Leaves->DestroyComponent();
	Pieces[I].Part->DestroyComponent();
	Pieces[I] = FPiece();
	Loose[I] = nullptr;
	--NumLoose;
	if (Held == I) Held = INDEX_NONE;
	if (Underfoot == I) Underfoot = INDEX_NONE;
	WakeOn(Was);                                               // last: what wakes may take this place
}

void AVillageActor::WakeOn(const FBox& Was)
{
	// What lies still is held in place, so it has to be told when the thing it lies on changes.
	const FBox Near = Was.ExpandBy(FVector(4.0, 4.0, 8.0));
	for (int32 I = 0; I < Pieces.Num(); ++I)
		if (const UVillageMeshComponent* C = Pieces[I].Part.Get(); C && Pieces[I].bFrozen)
			if (const FBox B = C->Bounds.GetBox(); Near.Intersect(B) && B.Min.Z > FMath::Min(Was.Min.Z + 8.0, Was.Max.Z - 4.0)) Freeze(I, false);
	// What has lain there since long ago only moves if nothing is left under its middle.
	for (int32 I = 0; I < RestBodies.Num(); ++I)
		if (const UVillageBody* C = RestBodies[I])
			if (const FBox B = C->Bounds.GetBox(); Near.Intersect(B) && B.Min.Z > FMath::Min(Was.Min.Z + 8.0, Was.Max.Z - 6.0))
			{
				FHitResult Under;
				FCollisionQueryParams Q(SCENE_QUERY_STAT(VillageRest), false);
				Q.AddIgnoredComponent(C);
				if (!GetWorld()->LineTraceSingleByChannel(Under, B.GetCenter(), FVector(B.GetCenter().X, B.GetCenter().Y, B.Min.Z - 7.0), ECC_Visibility, Q)) WakeRest(I);
			}
}

/** Something that has lain there since long ago is touched: it becomes a loose piece.  Its place among them. */
int32 AVillageActor::WakeRest(int32 I)
{
	if (!World3.IsValid() || I < 0 || I >= (int32)World3->Rests.size() || World3->Rests[I].bGone) return INDEX_NONE;
	FVillageRest& R = World3->Rests[I];
	R.bGone = true;
	if (RestBodies.IsValidIndex(I) && RestBodies[I]) { RestBodies[I]->DestroyComponent(); RestBodies[I] = nullptr; }
	if (RestParts.IsValidIndex(R.Group) && RestParts[R.Group]) RestParts[R.Group]->SetMesh(World3->JoinRests(R.Group));
	FTransform At = R.Place;
	At.AddToTranslation(FVector(0.0, 0.0, 1.2));      // it lay a little sunk in
	return AddPiece(R.Piece, At, FVector::ZeroVector);
}

void AVillageActor::WakeHit(FHitResult& Hit)
{
	if (const UVillageBody* B = Cast<UVillageBody>(Hit.GetComponent()); B && B->Rest != INDEX_NONE)
		if (const int32 I = WakeRest(B->Rest); I != INDEX_NONE) Hit.Component = Pieces[I].Part.Get();
}

int32 AVillageActor::NumRests() const
{
	int32 N = 0;
	for (const TObjectPtr<UVillageBody>& B : RestBodies) N += B != nullptr;
	return N;
}

void AVillageActor::Freeze(int32 I, bool bOn)
{
	FPiece& Q = Pieces[I];
	UVillageMeshComponent* C = Q.Part.Get();
	if (!C || Q.bFrozen == bOn || Q.bTaken) return;
	Q.bFrozen = bOn;
	Q.Still = Q.Rested = 0.0;
	C->SetSimulatePhysics(!bOn);
	// It has come to rest somewhere else, or lies on its side: it is no building any more.
	if (bOn && Q.Built != INDEX_NONE)
		if (const FVector Off = C->GetComponentTransform().TransformPosition(-Q.Origin) - Q.BuiltAt.TransformPosition(FVector::ZeroVector); Off.Size() > 30.0) { Q.Built = INDEX_NONE; ++BuiltChanges; }
}

int32 AVillageActor::NumMoving() const
{
	int32 N = 0;
	for (const FPiece& Q : Pieces) N += Q.Part.IsValid() && !Q.bFrozen;
	return N;
}

// ---- By hand ------------------------------------------------------------------------------------------------------------

FVillageGrip AVillageActor::Feel(const FVector& Eyes, const FVector& Way, double Reach) const
{
	FVillageGrip G;
	FHitResult Hit;
	if (!bReady || Held != INDEX_NONE || !Trace(Eyes, Way, Reach, Hit)) return G;
	G.At = Hit.ImpactPoint;
	if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Hit.GetComponent()); C && C->Debris != INDEX_NONE)
	{
		G.Piece = C->Debris;
		G.Kg = Pieces[C->Debris].Kg;
		G.What = G.Kg > MostKg ? EVillageGrip::TooHeavy : EVillageGrip::PickUp;
		return G;
	}
	const UVillageBody* B = Cast<UVillageBody>(Hit.GetComponent());
	if (B && B->Rest != INDEX_NONE)
	{
		G.Rest = B->Rest;
		G.Kg = KgOf(World3->Rests[B->Rest].Piece);
		G.What = G.Kg > MostKg ? EVillageGrip::TooHeavy : EVillageGrip::PickUp;
		return G;
	}
	if (!B || B->Panel == INDEX_NONE) return G;
	const Panel& P = World3->ThePlan.panels[B->Panel];
	G.Panel = B->Panel;
	if (P.kind == Kind::Door) { G.What = P.open > 0.5 ? EVillageGrip::Shut : EVillageGrip::Open; return G; }
	const V3 In = Plain(Hit.ImpactPoint + Way * 1.0) - P.origin;
	G.U = FMath::Clamp(In.dot(P.U), 1.0, P.width - 1.0);
	G.V = FMath::Clamp(In.dot(P.V), 1.0, P.height - 1.0);
	G.bBack = FromBehind(P, Way, Hit);
	// The walls belong to the work that is going on, if it changes them: what was felt last still holds for a moment.  Work
	// that only makes the faces of stones reads them, as this does, so the hint does not go out whenever one comes to a wall.
	if (AreWallsBusy()) { if (Felt.Panel == G.Panel) { G.What = Felt.What; G.Kg = Felt.Kg; } return G; }
	G.Kg = World3->Parts.pull(G.Panel, G.U, G.V, G.bBack, MostPull, 0, nullptr);
	if (G.Kg > 0.0) G.What = G.Kg > MostPull ? EVillageGrip::TooHeavy : P.kind == Kind::Wall || P.kind == Kind::Garden || P.kind == Kind::Chimney ? EVillageGrip::PullOut : EVillageGrip::Take;
	Felt = G;
	return G;
}

void AVillageActor::Hold(int32 I)
{
	FPiece& Q = Pieces[I];
	UVillageMeshComponent* C = Q.Part.Get();
	if (!C) return;
	Held = I;
	if (Q.Built != INDEX_NONE) { Q.Built = INDEX_NONE; ++BuiltChanges; }
	Freeze(I, false);
	WakeOn(C->Bounds.GetBox());
	// In the hands it neither lifts the person nor holds them up.  (Not through Q: what was woken may have moved the list.)
	Pieces[I].bPassing = true;
	C->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore);
	C->SetCollisionResponseToChannel(ECC_Vehicle, ECR_Ignore);
	const APlayerController* Who = GetWorld()->GetFirstPlayerController();
	HeldTurn = FRotator(0.0, Who ? Who->GetControlRotation().Yaw : 0.0, 0.0).Quaternion().Inverse() * C->GetComponentQuat();
}

double AVillageActor::CarriedKg() const
{
	const UVillageMeshComponent* C = Pieces.IsValidIndex(Held) ? Pieces[Held].Part.Get() : nullptr;
	return C ? Pieces[Held].Kg : 0.0;
}

bool AVillageActor::Use(const FVillageGrip& G, const FVector& Way)
{
	switch (G.What)
	{
	case EVillageGrip::PickUp:
	{
		const int32 I = G.Rest != INDEX_NONE ? WakeRest(G.Rest) : G.Piece;
		if (!Pieces.IsValidIndex(I) || !Pieces[I].Part.IsValid()) return false;
		Hold(I);
		return true;
	}
	case EVillageGrip::Open: return SwingDoor(G.Panel, World3->ThePlan.panels[G.Panel].height > 175.0 ? 1.66 : 2.9, 1.0);
	case EVillageGrip::Shut: return SwingDoor(G.Panel, 0.0, 1.0);
	case EVillageGrip::PullOut:
	case EVillageGrip::Take:
	{
		FWork W;
		W.Panel = G.Panel;
		W.U = G.U; W.V = G.V;
		W.bBack = G.bBack;
		W.Way = Way;
		W.Hit = G.At;
		W.bPull = true;
		Begin(MoveTemp(W));
		return true;
	}
	default: return false;
	}
}

bool AVillageActor::Shove(const FVector& Eyes, const FVector& Way, double Reach)
{
	FHitResult Hit;
	if (!bReady || Held != INDEX_NONE || !Trace(Eyes, Way, Reach, Hit)) return false;
	WakeHit(Hit);
	if (UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Hit.GetComponent()); C && C->Debris != INDEX_NONE)
	{
		// A hand's push moves a brick far and a block of wall by a step.
		const FBox Was = C->Bounds.GetBox();
		Freeze(C->Debris, false);
		WakeOn(Was);
		const double Mass = C->GetMass(), Speed = FMath::Clamp(430.0 * FMath::Pow(FMath::Min(1.0, 30.0 / Mass), 0.65), 45.0, 430.0);
		C->AddImpulseAtLocation((Way * FVector(1.0, 1.0, 0.4) + FVector(0.0, 0.0, 0.18)) * (Speed * Mass), FMath::Lerp(C->GetCenterOfMass(), Hit.ImpactPoint, 0.35));
		OnBlow.Broadcast(Hit.ImpactPoint, Soil, 0.1);
		return true;
	}
	const UVillageBody* B = Cast<UVillageBody>(Hit.GetComponent());
	if (!B || B->Panel == INDEX_NONE) return true;
	const Panel& P = World3->ThePlan.panels[B->Panel];
	if (P.kind == Kind::Door)
	{
		// It flies the way it is pushed.
		const double Ahead = Plain(Way).dot(P.swing * std::cos(P.open) - P.shut * std::sin(P.open));
		const double Most = P.height > 175.0 ? 1.75 : 2.95;
		if (SwingDoor(B->Panel, Ahead > 0.0 ? Most : 0.0, 0.38)) { OnBlow.Broadcast(Hit.ImpactPoint, PaintedPlanks, 0.5); return true; }
	}
	const village::Material Of = Plain(Way).dot(P.N) > 0.0 ? P.back : P.front;
	if (FamilyOf(P) == Family::Rotten)          // rotten wood gives way
	{
		FWork W;
		FHitResult Again;
		if (ReadBlow(Eyes, Way, FVector::UpVector, EVillageTool::Hammer, 0.7, Reach, Again, W) && W.Panel != INDEX_NONE) { OnBlow.Broadcast(Hit.ImpactPoint, Of, 0.4); Begin(MoveTemp(W)); return true; }
	}
	OnBlow.Broadcast(Hit.ImpactPoint, Of, -0.4);
	return true;
}

// ---- Doors and shutters ----------------------------------------------------------------------------------------------------

bool AVillageActor::SwingDoor(int32 Door, double To, double Took)
{
	const Panel& P = World3->ThePlan.panels[Door];
	if (FMath::Abs(P.open - To) < 0.08 || Swings.ContainsByPredicate([Door](const FSwing& S) { return S.Panel == Door; })
		|| RunningWork.Door == Door || Waiting.ContainsByPredicate([Door](const FWork& W) { return W.Door == Door; })) return false;
	FWork W;
	W.Door = Door;
	W.Aim = To;
	W.Took = Took * FMath::Lerp(0.6, 1.0, FMath::Min(1.0, FMath::Abs(P.open - To) / 1.6));
	Begin(MoveTemp(W));
	return true;
}

void AVillageActor::DropSwing(int32 Door)
{
	for (int32 K = Swings.Num() - 1; K >= 0; --K)
		if (Swings[K].Panel == Door) { if (Swings[K].Part.IsValid()) Swings[K].Part->DestroyComponent(); Swings.RemoveAt(K); }
}

void AVillageActor::TickSwings(float DeltaTime)
{
	FVector Body = FVector::ZeroVector;
	float Radius = 0.0f, Half = 0.0f;
	const bool bPerson = Swings.Num() && BodyOfPerson(Body, Radius, Half);
	for (FSwing& S : Swings)
	{
		if (S.bDone || !S.Part.IsValid()) continue;
		const Panel& P = World3->ThePlan.panels[S.Panel];
		const double T = FMath::Min(1.0, (S.Time + DeltaTime) / S.Took), Next = FMath::Lerp(S.From, S.To, S.Took < 0.5 ? 1.0 - FMath::Square(1.0 - T) : T * T * (3.0 - 2.0 * T));
		// Someone in its way stops it: it leans on them until they step aside, and after a while stays where it is.
		if (bPerson && Body.Z + Half > P.origin.z && Body.Z - Half < P.origin.z + P.height)
		{
			const auto Gap = [&](double A)
			{
				const V3 U = P.shut * std::cos(A) + P.swing * std::sin(A);
				const FVector2D O(P.origin.x, P.origin.y), E = O + FVector2D(U.x, U.y) * P.width, C(Body.X, Body.Y);
				return FVector2D::Distance(C, FMath::ClosestPointOnSegment2D(C, O, E));
			};
			if (const double Now = Gap(S.Now), Then = Gap(Next); Then < Radius + P.thick + 2.0 && Then < Now + 0.01)
			{
				if ((S.Waited += DeltaTime) < 1.2) continue;
				S.To = S.Now;
				S.Time = S.Took;
			}
		}
		if (S.Time < S.Took)
		{
			S.Time += DeltaTime;
			S.Now = Next;
			const double Sign = P.shut.x * P.swing.y - P.shut.y * P.swing.x > 0.0 ? 1.0 : -1.0;
			S.Part->SetWorldRotation(FQuat(FVector::UpVector, Sign * (S.Now - S.Start)));
			if (T < 1.0) continue;
			OnBlow.Broadcast(Vec(P.at(0.0, 0.5 * P.height)), PaintedPlanks, S.Took < 0.5 ? 0.2 : -0.75);
		}
		// At rest it goes back to its house.
		S.bDone = true;
		FWork W;
		W.Door = S.Panel;
		W.bHome = true;
		W.Angle = S.Now;
		Waiting.Add(MoveTemp(W));
	}
}

// ---- Room for the person ---------------------------------------------------------------------------------------------------

bool AVillageActor::BodyOfPerson(FVector& At, float& Radius, float& HalfHeight) const
{
	const APlayerController* C = GetWorld()->GetFirstPlayerController();
	const ACharacter* Me = C ? C->GetCharacter() : nullptr;
	if (!Me) return false;
	At = Me->GetCapsuleComponent()->GetComponentLocation();
	Me->GetCapsuleComponent()->GetScaledCapsuleSize(Radius, HalfHeight);
	return true;
}

bool AVillageActor::MeetsBody(const FVector& At, float Radius, float HalfHeight, const UPrimitiveComponent* Part) const
{
	const FBoxSphereBounds& B = Part->Bounds;
	if (FMath::Abs(B.Origin.X - At.X) > B.BoxExtent.X + Radius || FMath::Abs(B.Origin.Y - At.Y) > B.BoxExtent.Y + Radius || FMath::Abs(B.Origin.Z - At.Z) > B.BoxExtent.Z + HalfHeight) return false;
	return const_cast<UPrimitiveComponent*>(Part)->OverlapComponent(At, FQuat::Identity, FCollisionShape::MakeCapsule(Radius, HalfHeight));
}

/** A piece that was knocked out of a wall passes through that wall, but through no other: whether it has left it, or meets another. */
bool AVillageActor::IsClearOfWall(const FPiece& Q, float DeltaTime) const
{
	const UVillageMeshComponent* C = Q.Part.Get();
	if (!C || !Q.Slab) return true;
	const Panel& P = *Q.Slab->panel;
	const FVector At = C->Bounds.Origin, Half = C->Bounds.BoxExtent, N = Vec(P.N);
	const double Deep = -(Plain(At) - P.origin).dot(P.N), Reach = FMath::Abs(N.X) * Half.X + FMath::Abs(N.Y) * Half.Y + FMath::Abs(N.Z) * Half.Z;
	if (Deep < -Reach || Deep > P.thick + Reach) return true;
	const FVector Speed = C->GetPhysicsLinearVelocity(), Way = Speed.GetSafeNormal();
	if (Way.IsNearlyZero()) return false;
	TArray<FHitResult> On;
	FCollisionQueryParams Params(SCENE_QUERY_STAT(VillageThrough), false);
	Params.AddIgnoredComponent(C);
	const FVector Until = At + Speed * (2.0 * FMath::Max(DeltaTime, 1.0f / 60.0f)) + Way * (FMath::Abs(Way.X) * Half.X + FMath::Abs(Way.Y) * Half.Y + FMath::Abs(Way.Z) * Half.Z);
	GetWorld()->SweepMultiByObjectType(On, At, Until, FQuat::Identity, FCollisionObjectQueryParams(ECC_WorldDynamic), FCollisionShape::MakeSphere(FMath::Max(2.0, 0.7 * Half.GetMin())), Params);
	for (const FHitResult& H : On)
	{
		const UVillageBody* B = Cast<UVillageBody>(H.GetComponent());
		if (!H.bStartPenetrating && !(B && B->Panel != INDEX_NONE && &World3->ThePlan.panels[B->Panel] == &P)) return true;
	}
	return false;
}

void AVillageActor::TickFooting(float DeltaTime)
{
	const APlayerController* Who = GetWorld()->GetFirstPlayerController();
	const ACharacter* Me = Who ? Who->GetCharacter() : nullptr;
	const UVillageMeshComponent* On = Me ? Cast<UVillageMeshComponent>(Me->GetMovementBaseObject()) : nullptr;
	const int32 Now = On && On->GetOwner() == this && Pieces.IsValidIndex(On->Debris) && On->Debris != Held ? On->Debris : INDEX_NONE;
	if (Now != Underfoot) { Underfoot = Now; Steady = 0.0; }
	if (Underfoot == INDEX_NONE) return;
	FPiece& Q = Pieces[Underfoot];
	UVillageMeshComponent* C = Q.Part.Get();
	if (!C) return;
	if (!Q.bUnderfoot) { Q.bUnderfoot = true; C->SetCollisionResponseToChannel(ECC_Vehicle, ECR_Ignore); }
	if (Q.bFrozen) return;
	// It may still fall, but it neither slides, spins nor jumps.
	const double Keep = FMath::Exp(-12.0 * DeltaTime);
	FVector Speed = C->GetPhysicsLinearVelocity();
	const FVector Spin = C->GetPhysicsAngularVelocityInRadians();
	Steady = Speed.Size() < 40.0 && Spin.Size() < 0.6 ? Steady + DeltaTime : 0.0;
	if (Steady > 0.2) { Freeze(Underfoot, true); return; }
	Speed.X *= Keep; Speed.Y *= Keep;
	if (Speed.Z > 0.0) Speed.Z *= Keep;
	C->SetPhysicsLinearVelocity(Speed);
	C->SetPhysicsAngularVelocityInRadians(Spin * Keep);
}

/** A piece the person is caught in: it gives way to them, and is pushed off. */
void AVillageActor::LetThrough(int32 I, const FVector& Away)
{
	if (!Pieces.IsValidIndex(I)) return;
	FPiece& Q = Pieces[I];
	UVillageMeshComponent* C = Q.Part.Get();
	if (!C || I == Held) return;
	if (!Q.bPassing) { Q.bPassing = true; C->SetCollisionResponseToChannel(ECC_Pawn, ECR_Ignore); }
	if (Q.bFrozen) { const FBox Was = C->Bounds.GetBox(); Freeze(I, false); WakeOn(Was); }
	const FVector Is = C->GetPhysicsLinearVelocity();
	if (const double Off = Is | Away; Off < 60.0) C->SetPhysicsLinearVelocity(Is + Away * (60.0 - Off));
}

bool AVillageActor::MakeRoom(const FVector& At, float Radius, float HalfHeight, FVector* Out, FString* What)
{
	if (!bReady) return true;
	TArray<FOverlapResult> Near;
	FCollisionQueryParams Q(SCENE_QUERY_STAT(VillageRoom), false);
	if (const APlayerController* C = GetWorld()->GetFirstPlayerController()) if (C->GetPawn()) Q.AddIgnoredActor(C->GetPawn());
	const FCollisionShape Body = FCollisionShape::MakeCapsule(Radius, HalfHeight);
	GetWorld()->OverlapMultiByChannel(Near, At, FQuat::Identity, ECC_Pawn, Body, Q);
	bool bFree = true;
	FVector Sum = FVector::ZeroVector;
	for (const FOverlapResult& O : Near)
	{
		UPrimitiveComponent* C = O.GetComponent();
		if (!C || !O.bBlockingHit || C->GetOwner() != this) continue;
		if (const UVillageMeshComponent* M = Cast<UVillageMeshComponent>(C); M && M->Debris != INDEX_NONE)
		{
			if (Out && M->Debris != Underfoot) LetThrough(M->Debris, (M->Bounds.Origin - At).GetSafeNormal2D());
			continue;
		}
		if (const UVillageBody* B = Cast<UVillageBody>(C); B && B->Rest != INDEX_NONE)
		{
			if (const int32 I = Out ? WakeRest(B->Rest) : INDEX_NONE; I != INDEX_NONE) LetThrough(I, (Pieces[I].Part->Bounds.Origin - At).GetSafeNormal2D());
			continue;
		}
		if (!Cast<UVillageBody>(C) && !Swings.ContainsByPredicate([C](const FSwing& S) { return S.Part == C; })) continue;       // the land has its own way of keeping people above it
		bFree = false;
		if (What && What->IsEmpty()) *What = Describe(C);
		FMTDResult Way;
		if (Out && C->ComputePenetration(Way, Body, At, FQuat::Identity)) Sum += Way.Direction * (Way.Distance + 0.3);
	}
	if (Out) *Out = Sum;
	return bFree;
}

void AVillageActor::LetThroughNear(const FVector& At, float Radius, float HalfHeight)
{
	// Never what they stand on.
	const APlayerController* Who = GetWorld()->GetFirstPlayerController();
	const UPrimitiveComponent* On = Who && Who->GetCharacter() ? Cast<UPrimitiveComponent>(Who->GetCharacter()->GetMovementBaseObject()) : nullptr;
	for (int32 I = 0; I < RestBodies.Num(); ++I)
		if (const UVillageBody* B = RestBodies[I]; B && B != On && World3->Rests[I].Piece.Volume >= 9000.0 && MeetsBody(At, Radius, HalfHeight, B)) WakeRest(I);
	for (int32 I = 0; I < Pieces.Num(); ++I)
		if (const UVillageMeshComponent* C = Pieces[I].Part.Get(); C && C != On && !Pieces[I].bPassing && Pieces[I].Volume >= 9000.0 && MeetsBody(At, Radius, HalfHeight, C))
			LetThrough(I, (C->Bounds.Origin - At).GetSafeNormal2D());
}

bool AVillageActor::FindGrip(EVillageGrip What, int32 Skip, FTransform& View)
{
	if (!bReady || AreWallsBusy()) return false;
	const Plan& P = World3->ThePlan;
	for (size_t K = 0; K < P.panels.size(); ++K)
	{
		const Panel& Q = P.panels[K];
		const Slab& S = World3->Parts.slabs[K];
		const bool bDoor = Q.kind == Kind::Door;
		if (!S.solids || bDoor != (What == EVillageGrip::Open || What == EVillageGrip::Shut) || (What == EVillageGrip::PullOut && Q.kind != Kind::Garden && Q.kind != Kind::Wall) || FMath::Abs(Q.N.z) > 0.3) continue;
		for (int32 Try = 0; Try < (bDoor ? 2 : 24); ++Try)
		{
			const double U = Q.width * (bDoor ? 0.6 : FMath::Frac(0.31 + 0.618 * Try)), V = bDoor ? 0.6 * Q.height : FMath::Min(Q.height - 4.0, 40.0 + 9.0 * Try);
			const FVector Out = Vec(Q.N) * (Try % 2 ? -1.0 : 1.0), Eye = Vec(Q.at(U, V, 0.5 * Q.thick)) + Out * (0.5 * Q.thick + 110.0);
			if (Eye.Z < GroundAt(Eye) + 60.0 || Eye.Z > GroundAt(Eye) + 230.0) continue;
			const FVillageGrip G = Feel(Eye, -Out, 200.0);
			// A person must have room there.
			if (G.What != What || G.Panel != (int32)K || !MakeRoom(Eye - FVector(0.0, 0.0, 77.0), 28.0f, 80.0f, nullptr) || --Skip >= 0) continue;
			View = FTransform((-Out).Rotation(), Eye);
			return true;
		}
		if (Skip < -1) return false;
	}
	return false;
}

// ---- Stones that stand out of their walls ------------------------------------------------------------------------------------

static TAutoConsoleVariable<float> StonesReach(TEXT("Village.Stones"), 11.0f, TEXT("How near, in metres, the stones of a wall stand out of it as shapes of their own.  0: never."));

void AVillageActor::SetStones(int32 Face, const FVillageMeshPtr& Mesh)
{
	TObjectPtr<UVillageMeshComponent>& C = Stones.FindOrAdd(Face);
	if (C) { C->SetMesh(Mesh); return; }
	C = NewPart(Skin);
	C->SetRelativeLocation(Vec(World3->Origins[World3->GroupOf[Face / 2]]));
	C->SetMesh(Mesh);
	C->CastShadow = false;
	C->bUseAsOccluder = false;
	C->RegisterComponent();
}

/** A few faces at a time, and never while a tool is in the air: what a blow does must be ready when it lands. */
void AVillageActor::TickStones(double Now)
{
	if (bAimed || Running.IsValid() || Now < StonesClock) return;
	const APlayerController* Who = GetWorld()->GetFirstPlayerController();
	if (!Who) return;
	FVector Eyes;
	FRotator Look;
	Who->GetPlayerViewPoint(Eyes, Look);
	const Plan& P = World3->ThePlan;
	const double Reach = 100.0 * StonesReach.GetValueOnGameThread(), Leave = 1.25 * Reach + 100.0;
	const V3 E = Plain(Eyes);
	/** How far a face is from the eyes, and whether they see it at all. */
	const auto Far = [&](int32 Face, bool& bFacing)
	{
		const Panel& Q = P.panels[Face / 2];
		const V3 D = E - Q.origin;
		const double U = D.dot(Q.U), V = D.dot(Q.V), N = D.dot(Q.N);
		bFacing = Face & 1 ? N < -Q.thick + 25.0 : N > -25.0;
		const double A = U - FMath::Clamp(U, 0.0, Q.width), B = V - FMath::Clamp(V, 0.0, Q.height), C = Face & 1 ? N + Q.thick : N;
		return FMath::Sqrt(A * A + B * B + C * C);
	};
	for (auto It = Stones.CreateIterator(); It; ++It)
	{
		bool bFacing;
		if (Far(It.Key(), bFacing) < Leave && bFacing && Reach > 0.0) continue;
		if (It.Value()) It.Value()->DestroyComponent();
		World3->Shown[It.Key() / 2] &= ~(1 << (It.Key() & 1));
		It.RemoveCurrent();
	}
	TArray<TPair<double, int32>> Want;
	if (Reach > 0.0)
		for (int32 K = 0; K < (int32)P.panels.size(); ++K)
		{
			const Slab& S = World3->Parts.slabs[K];
			if (!S.solids || (P.panels[K].origin - E).length() > Reach + P.panels[K].width + P.panels[K].height) continue;
			for (int32 Side = 0; Side < 2; ++Side)
			{
				const int32 Face = 2 * K + Side;
				bool bFacing;
				if (World3->Shown[K] & (1 << Side) || !S.raises(Side != 0)) continue;
				if (const double D = Far(Face, bFacing); D < Reach && bFacing) Want.Emplace(D, Face);
			}
		}
	if (!Want.Num()) { StonesClock = Now + 0.15; return; }
	Want.Sort([](const TPair<double, int32>& A, const TPair<double, int32>& B) { return A.Key < B.Key; });
	FWork W;
	double Area = 0.0;
	for (const TPair<double, int32>& F : Want)
	{
		W.Stones.Add(F.Value);
		Area += P.panels[F.Value / 2].width * P.panels[F.Value / 2].height;
		if (Area > 2.5e5) break;                       // 25 square metres, a few milliseconds
	}
	Begin(MoveTemp(W));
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
double AVillageActor::CarriedReach(const FVector& Along) const
{
	const UVillageMeshComponent* C = Pieces.IsValidIndex(Held) ? Pieces[Held].Part.Get() : nullptr;
	if (!C) return 0.0;
	const FVector Half = C->CalcBounds(FTransform::Identity).BoxExtent, Way = C->GetComponentQuat().UnrotateVector(Along);
	return FMath::Abs(Half.X * Way.X) + FMath::Abs(Half.Y * Way.Y) + FMath::Abs(Half.Z * Way.Z);
}
void AVillageActor::LetGo(const FVector& Push)
{
	if (UVillageMeshComponent* C = Pieces.IsValidIndex(Held) ? Pieces[Held].Part.Get() : nullptr) C->SetPhysicsLinearVelocity(C->GetPhysicsLinearVelocity() * 0.35 + Push);
	if (Held != INDEX_NONE) HeldAt = GetWorld()->GetTimeSeconds();
	Held = INDEX_NONE;
}

// ---- Building -------------------------------------------------------------------------------------------------------------

namespace
{
	struct FShape { const TCHAR* Name; double Wide, Thick, High; bool bLies; };
	const FShape Shapes[AVillageActor::NumBuilds] = {
		{ TEXT("block"), 40, 20, 20, false }, { TEXT("low wall"), 120, 12, 60, false }, { TEXT("wall"), 120, 12, 240, false }, { TEXT("doorway"), 120, 12, 240, false },
		{ TEXT("window"), 120, 12, 240, false }, { TEXT("pillar"), 28, 28, 240, false }, { TEXT("floor"), 120, 120, 12, true }, { TEXT("steps"), 120, 80, 60, false } };
	/** Its zero is in the middle of its foot. */
	Panel PanelFor(uint8 Of, int32 Shape)
	{
		const FShape& S = Shapes[FMath::Clamp(Shape, 0, (int32)AVillageActor::NumBuilds - 1)];
		Panel P;
		P.front = P.back = P.core = skinOf((Stock)Of);
		P.U = { 1, 0, 0 };
		P.width = S.Wide;
		if (S.bLies) { P.kind = Kind::Floor; P.V = { 0, 1, 0 }; P.N = { 0, 0, 1 }; P.height = S.Thick; P.thick = S.High; P.origin = { -0.5 * S.Wide, -0.5 * S.Thick, S.High }; }
		else { P.kind = Kind::Wall; P.V = { 0, 0, 1 }; P.N = { 0, -1, 0 }; P.height = S.High; P.thick = S.Thick; P.origin = { -0.5 * S.Wide, -0.5 * S.Thick, 0 }; }
		if (Shape == AVillageActor::Doorway) P.openings.push_back({ 16, -1, 104, 208 });
		if (Shape == AVillageActor::Window) P.openings.push_back({ 28, 92, 92, 180 });
		if (Shape == AVillageActor::Steps) P.top = { { 0, 20 }, { 39.9, 20 }, { 40, 40 }, { 79.9, 40 }, { 80, 60 }, { 120, 60 } };
		P.salt = (uint32)(Of * 977 + Shape * 131 + 7);
		return P;
	}
}

const TCHAR* AVillageActor::BuildName(int32 Shape) { return Shapes[FMath::Clamp(Shape, 0, (int32)NumBuilds - 1)].Name; }
FVector AVillageActor::BuildSize(int32 Shape) { const FShape& S = Shapes[FMath::Clamp(Shape, 0, (int32)NumBuilds - 1)]; return FVector(S.Wide, S.Thick, S.High); }

std::shared_ptr<Slab> AVillageActor::SlabFor(uint8 Of, int32 Shape)
{
	World3->Made.push_back(PanelFor(Of, Shape));
	const std::shared_ptr<Slab> S = std::make_shared<Slab>();
	S->make(World3->Made.back(), World3->Parts.joints);
	return S;
}

double AVillageActor::BuildKg(uint8 Of, int32 Shape) const
{
	const Panel P = PanelFor(Of, Shape);
	int32 N = 0;
	for (double V = 0.5 * Cell; V < P.height; V += Cell)
		for (double U = 0.5 * Cell; U < P.width; U += Cell)
		{
			bool bOpen = V >= P.topAt(U);
			for (const village::Rect& O : P.openings) bOpen |= U > O.u0 && U < O.u1 && V > O.v0 && V < O.v1;
			N += !bOpen;
		}
	return N * Cell * Cell * P.thick * stuffOf(P.core).density / 1000.0;
}

int32 AVillageActor::NumBuilt() const { int32 N = 0; for (const FPiece& Q : Pieces) N += Q.Part.IsValid() && Q.Built != INDEX_NONE; return N; }

double AVillageActor::LooseKg() const { double Kg = 0.0; for (const FPiece& Q : Pieces) if (Q.Part.IsValid() && Q.Built == INDEX_NONE) Kg += Q.Kg; return Kg; }

int32 AVillageActor::BuiltAhead(const FVector& Eyes, const FVector& Way, double Reach) const
{
	FHitResult Hit;
	if (!bReady || !Trace(Eyes, Way, Reach, Hit)) return INDEX_NONE;
	const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Hit.GetComponent());
	return C && Pieces.IsValidIndex(C->Debris) && Pieces[C->Debris].Part.Get() == C && Pieces[C->Debris].Built != INDEX_NONE ? C->Debris : INDEX_NONE;
}

bool AVillageActor::PlaceBuild(int32 Shape, const FVector& Eyes, const FVector& Way, int32 Turn, FTransform& Out, FString& Why) const
{
	FHitResult Hit;
	if (!bReady || !Trace(Eyes, Way, 420.0, Hit)) { Why = TEXT("look at the place where it is to stand"); return false; }
	const FVector Half = 0.5 * BuildSize(Shape);
	const bool bLies = Shapes[Shape].bLies, bUp = Hit.ImpactNormal.Z > 0.6;
	const UVillageMeshComponent* On = Cast<UVillageMeshComponent>(Hit.GetComponent());
	const int32 OnBuilt = On && Pieces.IsValidIndex(On->Debris) && Pieces[On->Debris].Built != INDEX_NONE ? On->Debris : INDEX_NONE;
	// What is built close by says which way it runs.
	int32 By = OnBuilt;
	if (By == INDEX_NONE)
	{
		double Best = FMath::Square(240.0);
		for (int32 I = 0; I < Pieces.Num(); ++I)
			if (Pieces[I].Part.IsValid() && Pieces[I].Built != INDEX_NONE)
				if (const double D = FVector::DistSquared(Pieces[I].Part->Bounds.GetBox().GetClosestPointTo(Hit.ImpactPoint), Hit.ImpactPoint); D < Best) { Best = D; By = I; }
	}
	const double Looks = Way.Rotation().Yaw + 90.0;
	double Yaw = FMath::GridSnap(Looks, 15.0);
	const double Yaw0 = By != INDEX_NONE ? Pieces[By].BuiltAt.Rotator().Yaw : 0.0;
	if (By != INDEX_NONE) Yaw = Yaw0 + FMath::GridSnap(FRotator::NormalizeAxis(Looks - Yaw0), 90.0);
	Yaw += 15.0 * Turn;
	const auto Reaches = [](const FVector& H, double OfYaw, const FVector& Along) { const FVector L = FRotator(0.0, -OfYaw, 0.0).RotateVector(Along); return FMath::Abs(L.X) * H.X + FMath::Abs(L.Y) * H.Y; };
	FVector Spot = Hit.ImpactPoint;
	const FVector Aside = Hit.ImpactNormal.GetSafeNormal2D(), Back = -Way.GetSafeNormal2D();
	double Low = Hit.ImpactPoint.Z;
	const FVector HalfBy = By != INDEX_NONE ? 0.5 * BuildSize(Pieces[By].Built) : FVector::ZeroVector;
	if (bLies && OnBuilt != INDEX_NONE && !Shapes[Pieces[By].Built].bLies)
	{
		// A floor goes on top of the wall that is looked at, towards whoever looks.
		Low = Pieces[By].BuiltAt.GetLocation().Z + 2.0 * HalfBy.Z;
		Spot += Back * (Reaches(Half, Yaw, Back) - 6.0);
	}
	else if (!bUp)
	{
		Spot += Aside * (Reaches(Half, Yaw, Aside) + 0.5);
		if (OnBuilt != INDEX_NONE) Low = Pieces[By].BuiltAt.GetLocation().Z;
		else { FHitResult Under; Low = Trace(Spot + FVector(0, 0, 20), FVector::DownVector, 500.0, Under) ? Under.ImpactPoint.Z : GroundAt(Spot); }
	}
	if (By != INDEX_NONE && FMath::Abs(FRotator::NormalizeAxis(4.0 * (Yaw - Yaw0))) < 1.0)
	{
		// In line with it, edge to edge, or a few courses on.
		const FRotator Turned(0.0, Yaw0, 0.0);
		const FVector From = Pieces[By].BuiltAt.GetLocation();
		FVector L = Turned.UnrotateVector(Spot - From);
		const FVector Mine(Reaches(Half, Yaw, Turned.RotateVector(FVector::XAxisVector)), Reaches(Half, Yaw, Turned.RotateVector(FVector::YAxisVector)), 0.0);
		for (int32 A = 0; A < 2; ++A)
		{
			double Best = FMath::GridSnap(L[A], 20.0), Off = FMath::Abs(L[A] - Best) + 4.0;
			for (const double E : { 0.0, HalfBy[A] + Mine[A], HalfBy[A] - Mine[A], -HalfBy[A] - Mine[A], Mine[A] - HalfBy[A] }) if (const double D = FMath::Abs(L[A] - E); D < 16.0 && D - 8.0 < Off) { Off = D - 8.0; Best = E; }
			L[A] = Best;
		}
		Spot = From + Turned.RotateVector(FVector(L.X, L.Y, 0.0));
	}
	const FTransform Flat(FRotator(0.0, Yaw, 0.0), FVector(Spot.X, Spot.Y, 0.0));
	// On the land it goes down to its lowest corner.
	double Sunk = 0.0;
	if (FMath::Abs(Low - GroundAt(FVector(Spot.X, Spot.Y, Low))) < 12.0 && OnBuilt == INDEX_NONE)
	{
		double Least = 1.0e9, Most = -1.0e9;
		for (const double X : { -1.0, 0.0, 1.0 }) for (const double Y : { -1.0, 1.0 }) { const double Z = GroundAt(Flat.TransformPosition(FVector(X * Half.X, Y * Half.Y, 0.0))); Least = FMath::Min(Least, Z); Most = FMath::Max(Most, Z); }
		Low = Least;
		if (By != INDEX_NONE) if (const double Its = Pieces[By].BuiltAt.GetLocation().Z; Its < Most && Its > Least - 30.0) Low = Its;      // level with its neighbour
		Sunk = Most - Low;
		if (Sunk > 45.0) { Why = TEXT("the ground is too steep here"); Out = FTransform(Flat.GetRotation(), FVector(Spot.X, Spot.Y, Low)); return false; }
	}
	Out = FTransform(Flat.GetRotation(), FVector(Spot.X, Spot.Y, Low));
	if (NumBuilt() >= MostBuilt) { Why = TEXT("there is as much built here as can be"); return false; }
	// Nothing solid may be in its place.
	const double Bottom = Sunk + 3.0;
	if (Bottom < 2.0 * Half.Z - 4.0)
	{
		// (Not inside its openings: a doorway may be set round something.)
		const Panel P = PanelFor(0, Shape);
		TArray<TPair<FVector, FVector>, TInlineAllocator<4>> Boxes;
		if (P.openings.size())
		{
			const village::Rect& O = P.openings[0];
			Boxes.Emplace(FVector(-Half.X + 0.5 * O.u0, 0, Half.Z), FVector(0.5 * O.u0, Half.Y, Half.Z));
			Boxes.Emplace(FVector(Half.X - 0.5 * O.u0, 0, Half.Z), FVector(0.5 * O.u0, Half.Y, Half.Z));
			Boxes.Emplace(FVector(0, 0, 0.5 * (O.v1 + 2.0 * Half.Z)), FVector(Half.X, Half.Y, Half.Z - 0.5 * O.v1));
		}
		else Boxes.Emplace(FVector(0, 0, Half.Z), Half);
		for (const TPair<FVector, FVector>& B : Boxes)
		{
			const double Z0 = FMath::Max(Bottom, B.Key.Z - B.Value.Z + 3.0), Z1 = B.Key.Z + B.Value.Z - 3.0;
			if (Z1 <= Z0) continue;
			if (GetWorld()->OverlapBlockingTestByChannel(Out.TransformPosition(FVector(B.Key.X, B.Key.Y, 0.5 * (Z0 + Z1))), Out.GetRotation(), ECC_Pawn, FCollisionShape::MakeBox(FVector(FMath::Max(1.0, B.Value.X - 2.5), FMath::Max(1.0, B.Value.Y - 2.5), 0.5 * (Z1 - Z0))))) { Why = TEXT("something is in the way"); return false; }
			for (TActorIterator<AVillageGolem> G(GetWorld()); G; ++G)
				if (const FVector L = Out.InverseTransformPosition(G->GetActorLocation()) - FVector(B.Key.X, B.Key.Y, 0.0); FMath::Abs(L.X) < B.Value.X + AVillageGolem::Wide && FMath::Abs(L.Y) < B.Value.Y + AVillageGolem::Wide && L.Z > Z0 - 45.0 && L.Z < Z1 + 40.0) { Why = TEXT("a golem stands there"); return false; }
		}
	}
	// And something has to carry it: under its middle, or on both sides of it.
	bool bOn[3][3] = {};
	for (int32 X = 0; X < 3; ++X) for (int32 Y = 0; Y < 3; ++Y)
	{
		FHitResult Under;
		bOn[X][Y] = Trace(Out.TransformPosition(FVector((X - 1) * (Half.X - 3.0), (Y - 1) * (Half.Y - 3.0), FMath::Min(Sunk, 2.0 * Half.Z) + 5.0)), FVector::DownVector, FMath::Min(Sunk, 2.0 * Half.Z) + 13.0, Under);
	}
	if (!bOn[1][1] && !(bOn[0][0] && bOn[2][2]) && !(bOn[0][2] && bOn[2][0]) && !(bOn[0][1] && bOn[2][1]) && !(bOn[1][0] && bOn[1][2])) { Why = TEXT("nothing would carry it there"); return false; }
	return true;
}

int32 AVillageActor::Build(uint8 Of, int32 Shape, const FTransform& At, const TArray<uint8>* Cells)
{
	if (!bReady || !World3.IsValid() || Shape < 0 || Shape >= NumBuilds || Of >= NumStocks) return INDEX_NONE;
	Piece One;
	One.slab = SlabFor(Of, Shape);
	One.slab->loose = true;
	if (Cells && Cells->Num() == (int32)One.slab->cell.size())
	{
		One.slab->solids = 0;
		for (int32 K = 0; K < Cells->Num(); ++K) { if (!(*Cells)[K]) One.slab->cell[K] &= ~Slab::Solid; One.slab->solids += (One.slab->cell[K] & Slab::Solid) != 0; }
		One.slab->touched = true;
		if (One.slab->solids < 8) return INDEX_NONE;
	}
	One.middle = One.slab->middle();
	Mesh M;
	bool bLeaf;
	const FVillageNewPiece N = FVillageWorld::PieceFrom(One, M, bLeaf);
	const FTransform Place(At.GetRotation(), At.TransformPosition(N.Origin));
	const int32 I = AddPiece(N, Place, FVector::ZeroVector);
	if (I == INDEX_NONE) return INDEX_NONE;
	Freeze(I, true);
	FPiece& Q = Pieces[I];
	Q.Built = Shape; Q.Stock = Of; Q.BuiltAt = At;
	Q.Part->SetWorldTransform(Place, false, nullptr, ETeleportType::TeleportPhysics);
	++BuiltChanges;
	// Rubble that lies in its place moves out of it.
	const FBox Box = Q.Part->Bounds.GetBox();
	for (int32 K = 0; K < Pieces.Num(); ++K) if (K != I && Pieces[K].Part.IsValid() && Pieces[K].Built == INDEX_NONE && Box.Intersect(Pieces[K].Part->Bounds.GetBox())) Freeze(K, false);
	return I;
}

double AVillageActor::TakeDown(int32 I, uint8& Of)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].Part.IsValid() || Pieces[I].Built == INDEX_NONE || (Running.IsValid() && RunningWork.Piece == I)) return 0.0;
	const double Kg = Pieces[I].Kg;
	Of = Pieces[I].Stock;
	const FVector At = Pieces[I].Part->Bounds.Origin;
	RemovePiece(I);
	++BuiltChanges;
	AddDust(At, FVector::UpVector, (int32)skinOf((Stock)Of), 0.5);
	return Kg;
}

void AVillageActor::GetBuilt(TArray<FBuilt>& Out) const
{
	Out.Reset();
	for (const FPiece& Q : Pieces)
	{
		if (!Q.Part.IsValid() || Q.Built == INDEX_NONE || !Q.Slab) continue;
		FBuilt& B = Out.AddDefaulted_GetRef();
		B.Stock = Q.Stock; B.Shape = Q.Built; B.At = Q.BuiltAt;
		if (Q.Slab->touched) for (const uint8 C : Q.Slab->cell) B.Cells.Add((C & Slab::Solid) != 0);
	}
}

void AVillageActor::ShowGhost(uint8 Of, int32 Shape, const FTransform& At)
{
	if (!bReady || !World3.IsValid()) return;
	if (const int32 Key = Of * NumBuilds + Shape; !Ghost.IsValid() || GhostOf != Key)
	{
		HideGhost();
		Panel P = PanelFor(Of, Shape);
		const std::shared_ptr<Slab> S = std::make_shared<Slab>();
		S->make(P, World3->Parts.joints);
		Mesh M;
		S->mesh(V3{ 0, 0, 0 }, false, M);
		UVillageMeshComponent* C = NewPart(Skin);
		C->SetMesh(FVillageMeshData::From(M));
		C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		C->CastShadow = false;
		C->RegisterComponent();
		Ghost = C;
		GhostOf = Key;
	}
	Ghost->SetWorldTransform(At);
}

void AVillageActor::HideGhost()
{
	if (Ghost.IsValid()) Ghost->DestroyComponent();
	Ghost.Reset();
	GhostOf = INDEX_NONE;
}

double AVillageActor::PanelKg(int32 I) const
{
	const Slab& S = World3->Parts.slabs[I];
	// A cell of which one leaf has come off counts half, as it does in the weight of the piece that came off.
	double Cells = 0.0;
	for (const uint8_t C : S.cell) if (C & Slab::Solid) Cells += C & (Slab::HalfFront | Slab::HalfBack) ? 0.5 : 1.0;
	return Cells * Cell * Cell * S.panel->thick * stuffOf(S.panel->core).density / 1000.0;
}

double AVillageActor::StandingKg(const TArray<int32>& Panels) const { double Kg = 0.0; for (const int32 P : Panels) if (Standing3.IsValidIndex(P)) Kg += Standing3[P]; return Kg; }
FVector AVillageActor::GetSquare() const { return World3.IsValid() ? FVector(World3->ThePlan.square.x, World3->ThePlan.square.y, World3->ThePlan.squareHeight) : FVector::ZeroVector; }

const FVillageWords& VillageWords(EVillagePlace Of)
{
	static const FVillageWords Words[] = {
		{ TEXT("village"), TEXT("A village"), TEXT("Village"), TEXT("Abandoned village"), TEXT("houses"), TEXT("garden wall"), TEXT("loose bricks"), TEXT("stones, bricks and boards"), TEXT(""), TEXT("anywhere") },
		{ TEXT("office park"), TEXT("An office park"), TEXT("Office park"), TEXT("Abandoned office park"), TEXT("office blocks"), TEXT("yard wall"), TEXT("loose bricks"), TEXT("concrete, carpets and sheet metal"), TEXT(" in an office park"), TEXT("in any office park") } };
	static_assert((int32)UE_ARRAY_COUNT(Words) == (int32)village::Place::Count, "words for every kind of place");
	return Words[(int32)Of < (int32)UE_ARRAY_COUNT(Words) ? (int32)Of : 0];
}

FString VillageStuffName(uint8 Stuff)
{
	FString Name(nameOf((village::Material)Stuff));
	if (!Name.IsEmpty()) Name[0] = FChar::ToUpper(Name[0]);
	return Name;
}

void AVillageActor::GetSites(TArray<FSite>& Out) const
{
	Out.Reset();
	if (!World3.IsValid()) return;
	const Plan& P = World3->ThePlan;
	static const TCHAR* Names[] = { TEXT("cottage"), TEXT("house"), TEXT("long house"), TEXT("barn"), TEXT("hall"), TEXT("shed"), TEXT("office block") };
	static_assert((int32)UE_ARRAY_COUNT(Names) == (int32)BuildingType::Office + 1, "a name for every type of building");
	for (const Building& B : P.buildings)
	{
		FSite& S = Out.AddDefaulted_GetRef();
		S.bHouse = true;
		S.Name = (int32)B.type < (int32)UE_ARRAY_COUNT(Names) ? Names[(int32)B.type] : TEXT("building");      // a type newer than the table
		S.Middle = FVector(B.middle.x, B.middle.y, B.floor + 120.0);
		S.Door = FVector(B.door.x, B.door.y, P.groundAt(B.door));
		double Of[NumStocks] = {};
		for (int32 K = B.firstPanel; K < B.firstPanel + B.numPanels; ++K)
		{
			const Panel& Q = P.panels[K];
			if (Q.fixed || Q.kind == Kind::Prop) continue;
			S.Panels.Add(K);
			S.Kg += Standing3[K];
			if (Q.frame && Q.kind == Kind::Wall && Q.grounded) S.Columns.Add({ K, Vec(Q.at(0.5 * Q.width, FMath::Min(120.0, 0.5 * Q.height), 0.5 * Q.thick)), Standing3[K] });
			if (const Stock Its = stockOf(Q.core); Its < Stock::Count && Q.kind == Kind::Wall) Of[(int32)Its] += Standing3[K];
		}
		for (int32 K = 0; K < NumStocks; ++K) if (Of[K] > Of[S.Stock]) S.Stock = (uint8)K;
	}
	for (int32 K = 0; K < (int32)P.panels.size(); ++K)
	{
		const Panel& Q = P.panels[K];
		if (Q.kind != Kind::Garden || Q.fixed || Standing3[K] < 350.0) continue;
		FSite& S = Out.AddDefaulted_GetRef();
		S.Name = VillageWords((EVillagePlace)P.place).Wall;
		S.Middle = Vec(Q.at(0.5 * Q.width, FMath::Min(0.5 * Q.height, 70.0)));
		S.Door = S.Middle + Vec(Q.N) * 120.0;
		S.Door.Z = GroundAt(S.Door);
		S.Panels.Add(K);
		S.Kg = Standing3[K];
		if (const Stock Its = stockOf(Q.core); Its < Stock::Count) S.Stock = (uint8)Its;
	}
}

void AVillageActor::TakeAway(const UVillageMeshComponent* Thing)
{
	if (Thing && Pieces.IsValidIndex(Thing->Debris) && Pieces[Thing->Debris].Part.Get() == Thing) { if (Held == Thing->Debris) LetGo(FVector::ZeroVector); RemovePiece(Thing->Debris); }
}

int32 AVillageActor::NumBuiltNear(const FVector& At, double Far) const
{
	int32 N = 0;
	for (const FPiece& Q : Pieces) N += Q.Part.IsValid() && Q.Built != INDEX_NONE && FVector::Dist2D(Q.BuiltAt.GetLocation(), At) < Far;
	return N;
}

void AVillageActor::GiveAway(const FVector& At, double Far)
{
	for (FPiece& Q : Pieces) if (Q.Part.IsValid() && Q.Built != INDEX_NONE && FVector::Dist2D(Q.BuiltAt.GetLocation(), At) < Far) Q.bGiven = true;
}

void AVillageActor::Blast(const FVector& At, double Radius)
{
	if (!bReady || !World3.IsValid()) return;
	// What has lain there since long ago is rubble like the rest.
	for (int32 I = 0; I < RestBodies.Num(); ++I)
		if (const UVillageBody* C = RestBodies[I]; C && C->Bounds.GetBox().ComputeSquaredDistanceToPoint(At) < FMath::Square(1.3 * Radius)) WakeRest(I);
	// What lies or was built there is thrown aside at once.
	TArray<FBox> Left;
	for (int32 I = 0; I < Pieces.Num(); ++I)
	{
		UVillageMeshComponent* C = Pieces[I].Part.Get();
		if (!C || I == Held || Pieces[I].bTaken) continue;
		// A blow on it is being worked out: that goes first.
		if ((Running.IsValid() && RunningWork.Piece == I) || Waiting.ContainsByPredicate([I](const FWork& W) { return W.Piece == I; })) continue;
		const FVector Out = C->Bounds.GetBox().GetClosestPointTo(At) - At;
		if (Out.Size() > 1.3 * Radius) continue;
		if (Pieces[I].bFrozen) Left.Add(C->Bounds.GetBox());
		if (Pieces[I].Built != INDEX_NONE) { Pieces[I].Built = INDEX_NONE; ++BuiltChanges; }
		Freeze(I, false);
		C->SetPhysicsLinearVelocity(C->GetPhysicsLinearVelocity() + (C->Bounds.Origin - At).GetSafeNormal() * 700.0 * (1.0 - 0.6 * Out.Size() / Radius) / FMath::Max(1.0, FMath::Pow(Pieces[I].Kg / 60.0, 0.4)) + FVector(0, 0, 160));
	}
	for (const FBox& B : Left) WakeOn(B);                      // what lay on them, further out, falls
	bPowder = true;
	FWork W;
	W.Blast = Radius;
	W.Hit = At;
	Begin(MoveTemp(W));
	const FVector Low(At.X, At.Y, FMath::Max(At.Z, GroundAt(At) + 10.0));
	// Fire for a moment, dark smoke that rises, and a cloud of dust that hangs there for some seconds.
	const auto Puff = [&](const FLinearColor& Color, double Off, double Fast, double Up, double Size, double Grow, double Life, double Thick)
	{
		if (Puffs.Num() >= 80) Puffs.RemoveAt(0, 1, EAllowShrinking::No);
		FVector Out = FMath::VRand();
		Out.Z = 0.7 * FMath::Abs(Out.Z);
		FPuff& P = Puffs.AddDefaulted_GetRef();
		P.At = Low + Out * Off * Radius;
		P.Way = Out * Fast * Radius + FVector(0, 0, Up);
		P.Color = Color * FMath::FRandRange(0.85f, 1.12f);
		P.Life = (float)(Life * FMath::FRandRange(0.7, 1.3));
		P.Size = (float)(Size * Radius); P.Grow = (float)(Grow * Radius);
		P.Turn = FMath::FRandRange(0.0f, 360.0f); P.Salt = FMath::FRand(); P.Thick = (float)Thick;
	};
	for (int32 K = 0; K < 7; ++K) Puff(FLinearColor(9.0f, 3.2f, 0.7f), 0.2, 2.2, 60.0, 0.22, 0.5, 0.32, 1.0);
	for (int32 K = 0; K < 8; ++K) Puff(FLinearColor(0.10f, 0.09f, 0.08f), 0.3, 1.8, 190.0, 0.22, 0.55, 2.4, 0.75);
	for (int32 K = 0; K < 13; ++K) Puff(FLinearColor(0.62f, 0.54f, 0.44f), 0.45, 3.4, 40.0, 0.20, 0.75, 3.6, 0.6);
}

UVillageMeshComponent* AVillageActor::LetFall(uint8 Of, const FVector& Size, const FVector& At, const FVector& Speed)
{
	if (!bReady || !World3.IsValid() || Of >= NumStocks) return nullptr;
	Panel P;
	P.kind = Kind::Wall;
	P.front = P.back = P.core = skinOf((Stock)Of);
	P.U = { 1, 0, 0 }; P.V = { 0, 0, 1 }; P.N = { 0, -1, 0 };
	P.width = Size.X; P.height = Size.Z; P.thick = Size.Y;
	P.salt = FMath::Rand32();
	World3->Made.push_back(P);
	Piece One;
	One.slab = std::make_shared<Slab>();
	One.slab->make(World3->Made.back(), World3->Parts.joints);
	One.slab->loose = One.slab->touched = true;
	One.middle = One.slab->middle();
	Mesh M;
	bool bLeaf;
	const int32 I = AddPiece(FVillageWorld::PieceFrom(One, M, bLeaf), FTransform(FRotator(0.0, FMath::FRandRange(0.0, 360.0), 0.0), At), Speed);
	if (I == INDEX_NONE) return nullptr;
	Pieces[I].bKeep = true;                                    // whoever let it fall takes it away again
	return Pieces[I].Part.Get();
}

void AVillageActor::Scatter(const FVector& At, uint8 Of, double Kg, int32 Parts, const FVector& Push)
{
	if (!bReady || !World3.IsValid() || Parts < 1 || Of >= NumStocks) return;
	Random R(hashOf(++World3->Blows, 91));
	const village::Material M = skinOf((Stock)Of);
	double Left = Kg;
	for (int32 K = 0; K < Parts; ++K)
	{
		const double Mine = K + 1 == Parts ? Left : FMath::Min(Left, Kg / Parts * R.range(0.7, 1.3));
		if (Mine < 0.3) break;
		const double Edge = std::cbrt(1000.0 * Mine / stuffOf(M).density);
		Panel P;
		P.kind = Kind::Wall;
		P.front = P.back = P.core = M;
		P.U = { 1, 0, 0 }; P.V = { 0, 0, 1 }; P.N = { 0, -1, 0 };
		P.width = Cell * FMath::Max(3, FMath::RoundToInt32(Edge * R.range(1.0, 1.4) / Cell));
		P.height = Cell * FMath::Max(3, FMath::RoundToInt32(Edge * R.range(0.9, 1.2) / Cell));
		P.thick = Edge;
		P.salt = (uint32)R.pick(1 << 30);
		World3->Made.push_back(P);
		Panel& Own = World3->Made.back();
		Piece One;
		One.slab = std::make_shared<Slab>();
		One.slab->make(Own, World3->Parts.joints);
		Slab& S = *One.slab;
		// Its corners are off.
		for (int32 C = 0; C < 4; ++C) if (S.solids > 8 && R.chance(0.6)) { uint8_t& Q = S.cell[(size_t)(C & 2 ? S.h - 1 : 0) * S.w + (C & 1 ? S.w - 1 : 0)]; if (Q & Slab::Solid) { Q &= ~Slab::Solid; --S.solids; } }
		S.loose = S.touched = true;
		Own.thick = 1000.0 * Mine / (stuffOf(M).density * S.solids * Cell * Cell);      // it weighs just what it should
		One.middle = S.middle();
		Mesh Shape;
		bool bLeaf;
		const FVillageNewPiece N = FVillageWorld::PieceFrom(One, Shape, bLeaf);
		const FVector Off(R.range(-14, 14), R.range(-14, 14), R.range(-22, 26));
		AddPiece(N, FTransform(FRotator(R.range(-40, 40), R.range(0, 360), R.range(-40, 40)), At + Off), Push * R.range(0.4, 1.0) + Off * 3.0 + FVector(0, 0, R.range(20, 110)));
		Left -= Mine;
	}
	for (int32 K = 0; K < 3; ++K) AddDust(At + FVector(0, 0, 18.0 * (K - 1)), FVector::UpVector, (int32)M, 1.0);
}

// ---- For the golems and their bank ----------------------------------------------------------------------------------------

void AVillageActor::FindLight(const FVector& Near, double Far, double LeastKg, double MostKg, TArray<FLight>& Out, bool bWood) const
{
	Out.Reset();
	for (int32 I = 0; I < Pieces.Num(); ++I)
	{
		const FPiece& Q = Pieces[I];
		const UVillageMeshComponent* C = Q.Part.Get();
		if (!C || I == Held || I == Underfoot || Q.bTaken || !Q.bFrozen || Q.Built != INDEX_NONE || (Q.Tree && !bWood)) continue;
		const double Kg = Q.Kg;
		if (Kg < LeastKg || Kg > MostKg || FVector::DistSquared2D(C->Bounds.Origin, Near) > Far * Far) continue;
		Out.Add({ I, C->Bounds.Origin, Kg, (uint8)(Q.Tree ? Pine : Q.Slab ? mainStuff(*Q.Slab) : Soil) });
	}
}

bool AVillageActor::AimAt(const FQuarry& Q, const FVector& Eyes, double Reach, FVector& At) const
{
	const UPrimitiveComponent* C = nullptr;
	if (Pieces.IsValidIndex(Q.Piece)) C = Pieces[Q.Piece].Part.Get();
	else if (RestBodies.IsValidIndex(Q.Rest)) C = RestBodies[Q.Rest].Get();
	if (!C) return false;
	// The box round it is wider than it is: a place is good if the way there meets it first.
	const FVector Middle = C->Bounds.Origin, Wide = C->Bounds.BoxExtent;
	TArray<FVector, TInlineAllocator<12>> Try = { Q.At, C->Bounds.GetBox().GetClosestPointTo(Eyes), Middle };
	for (const double Z : { 0.4, -0.3 }) for (const FVector2D& E : { FVector2D(0.55, 0), FVector2D(-0.55, 0), FVector2D(0, 0.55), FVector2D(0, -0.55) }) Try.Add(Middle + FVector(E.X * Wide.X, E.Y * Wide.Y, Z * Wide.Z));
	for (const FVector& P : Try)
	{
		FHitResult Hit;
		if (FVector::DistSquared(Eyes, P) < FMath::Square(Reach) && Trace(Eyes, (P - Eyes).GetSafeNormal(), Reach, Hit) && Hit.GetComponent() == C) { At = Hit.ImpactPoint; return true; }
	}
	return false;
}

/** Whether a wall that is worth a blow for its plaster still has some there. */
static bool HasCoat(const Panel& P, const Slab& S, double U, double V, bool bBack)
{
	if (stuffOf(mainStuff(P)).family != Family::Plaster || !S.layered(bBack)) return true;
	const int32 X = (int32)(U / Cell), Y = (int32)(V / Cell);
	return S.solid(X, Y) && S.level(S.cell[(size_t)Y * S.w + X], bBack) == 0;
}

bool AVillageActor::IsQuarryThere(const FQuarry& Q) const
{
	if (!World3.IsValid()) return false;
	if (Q.Piece != INDEX_NONE) return Pieces.IsValidIndex(Q.Piece) && Pieces[Q.Piece].Part.IsValid() && !Pieces[Q.Piece].bTaken && Q.Piece != Held && FVector::DistSquared(Pieces[Q.Piece].Part->Bounds.GetBox().GetClosestPointTo(Q.At), Q.At) < FMath::Square(25.0);
	if (Q.Rest != INDEX_NONE) return Q.Rest < (int32)World3->Rests.size() && !World3->Rests[Q.Rest].bGone;
	if (Q.Panel != INDEX_NONE && !Q.bEave)
	{
		const Panel& P = World3->ThePlan.panels[Q.Panel];
		const V3 In = Plain(Q.At) - P.origin;
		if (!HasCoat(P, World3->Parts.slabs[Q.Panel], In.dot(P.U), In.dot(P.V), (Q.At - Q.Stand).Dot(Vec(P.N)) > 0.0)) return false;
	}
	// Of a wall or a tree there has to be something where it strikes.
	FHitResult Hit;
	const FVector Eyes(Q.Stand.X, Q.Stand.Y, Q.At.Z);
	if (Q.bEave && (!Trace(Q.Eave - Q.Down * 40.0, Q.Down, 70.0, Hit) || !Cast<UVillageBody>(Hit.GetComponent()) || Cast<UVillageBody>(Hit.GetComponent())->Panel != Q.Panel)) return false;
	// (A tree that is down leaves a stump, but nothing higher up.)
	return Trace(Eyes + FVector(0, 0, Q.Plant != INDEX_NONE ? 35.0 : 0.0), (Q.At - Eyes).GetSafeNormal(), FVector::Dist(Eyes, Q.At) + (Q.Plant != INDEX_NONE ? 30.0 : 18.0), Hit);
}

static FCollisionQueryParams NoOneInTheWay(const UWorld* World)
{
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemWay), false);
	for (TActorIterator<APawn> P(World); P; ++P) Q.AddIgnoredActor(*P);          // they step aside
	return Q;
}

bool AVillageActor::IsWayFree(const FVector& A, const FVector& B) const
{
	const FVector From(A.X, A.Y, GroundAt(A) + 48.0), To(B.X, B.Y, GroundAt(B) + 48.0);
	return !GetWorld()->SweepTestByChannel(From, To, FQuat::Identity, ECC_Pawn, FCollisionShape::MakeSphere(17.0), NoOneInTheWay(GetWorld()));
}

void AVillageActor::ShutWay(const FVector& At) const { WayShut.Add(FIntPoint(FMath::FloorToInt32(At.X / 40.0), FMath::FloorToInt32(At.Y / 40.0)), GetWorld()->GetTimeSeconds() + 25.0); }

bool AVillageActor::QuarryOf(const UPrimitiveComponent* C, uint8 Of, FQuarry& Out) const
{
	if (!C || !World3.IsValid()) return false;
	FQuarry Q;
	const auto IsOf = [&](const std::shared_ptr<Slab>& S, bool bTree) { return bTree ? Of == (uint8)Stock::Timber : S && (uint8)stockOf(mainStuff(*S)) == Of; };
	if (const UVillageMeshComponent* M = Cast<UVillageMeshComponent>(C); M && Pieces.IsValidIndex(M->Debris) && Pieces[M->Debris].Part.Get() == M)
	{
		const FPiece& P = Pieces[M->Debris];
		if (P.bTaken || !P.bFrozen || M->Debris == Held || P.Built != INDEX_NONE || !IsOf(P.Slab, (bool)P.Tree)) return false;
		Q.Piece = M->Debris;
	}
	else
	{
		for (int32 I = 0; I < RestBodies.Num() && Q.Rest == INDEX_NONE; ++I) if (RestBodies[I] == C && !World3->Rests[I].bGone && IsOf(World3->Rests[I].Piece.Part, (bool)World3->Rests[I].Piece.Tree)) Q.Rest = I;
		if (Q.Rest == INDEX_NONE) return false;
	}
	Out = Q;
	return true;
}

int32 AVillageActor::FindWay(const FVector& From, const TArray<TPair<FVector, double>>& To, TArray<FVector>& Out, bool& bMore) const
{
	Out.Reset();
	bMore = false;
	if (!World3.IsValid()) return INDEX_NONE;
	// It spreads out from where it is, over a grid that lies fixed in the world, until nothing further off could be better.  What stands in
	// the way is read off the plan, which costs next to nothing; only the way that comes out of it is tried against the real things, and
	// where one is shut after all, that place is remembered and another way is looked for.
	constexpr double Side = 40.0;
	constexpr int32 Half = 80, Wide = 2 * Half + 1;
	struct FCell { float Cost = 1.0e9f, Z = 0.0f; int32 By = INDEX_NONE; bool bShut = false, bLevel = false; };
	TArray<FCell> Cells;
	Cells.SetNum(Wide * Wide);
	const int32 X0 = FMath::FloorToInt32(From.X / Side) - Half, Y0 = FMath::FloorToInt32(From.Y / Side) - Half;
	const auto Flat = [&](int32 I) { return FVector2D((X0 + I % Wide + 0.5) * Side, (Y0 + I / Wide + 0.5) * Side); };
	const auto Around = [&](const FVector2D& P, double R, TFunctionRef<void(int32)> Do)
	{
		const int32 U0 = FMath::Max(0, FMath::FloorToInt32((P.X - R) / Side) - X0), U1 = FMath::Min(Wide - 1, FMath::FloorToInt32((P.X + R) / Side) - X0);
		const int32 V0 = FMath::Max(0, FMath::FloorToInt32((P.Y - R) / Side) - Y0), V1 = FMath::Min(Wide - 1, FMath::FloorToInt32((P.Y + R) / Side) - Y0);
		for (int32 V = V0; V <= V1; ++V) for (int32 U = U0; U <= U1; ++U) if (const int32 I = V * Wide + U; FVector2D::DistSquared(Flat(I), P) < R * R) Do(I);
	};
	const auto Shut = [&](int32 I) { Cells[I].bShut = true; };
	const double Reach = Half * Side;
	const FVector2D Here(From);
	const Plan& P = World3->ThePlan;
	for (size_t K = 0; K < P.panels.size(); ++K)
	{
		const Panel& Q = P.panels[K];
		if (FMath::Abs(Q.N.z) > 0.3 || FVector2D::DistSquared(FVector2D(Q.origin.x, Q.origin.y), Here) > FMath::Square(Reach + Q.width)) continue;
		const Slab& S = World3->Parts.slabs[K];
		if (!S.solids) continue;
		if (Q.V.z < 0.3)
		{
			if (FMath::Abs(Q.U.z) > 0.7) { const V3 M = Q.at(0.5 * Q.width, 0.5 * Q.height, 0.5 * Q.thick); Around(FVector2D(M.x, M.y), 20.0 + 0.5 * Q.height, Shut); }       // a post
			continue;
		}
		for (double U = 6.0; U < Q.width; U += 15.0)
		{
			const V3 Foot = Q.at(U, 0.0, 0.5 * Q.thick);
			const double Ground = GroundAt(Vec(Foot));
			bool bAny = false;
			for (const double High : { 40.0, 52.0, 66.0 }) bAny |= S.solid((int32)(U / Cell), FMath::FloorToInt32((Ground + High - Q.origin.z) / Q.V.z / Cell));
			if (bAny) Around(FVector2D(Foot.x, Foot.y), 19.0 + 0.5 * Q.thick, Shut);
		}
	}
	for (const Plant& T : P.plants) if (T.type != PlantType::Bush) Around(FVector2D(T.at.x, T.at.y), 30.0, Shut);
	const auto Lies = [&](const UPrimitiveComponent* C)
	{
		const FBoxSphereBounds& B = C->Bounds;
		if (B.SphereRadius > 130.0 || FVector2D::DistSquared(FVector2D(B.Origin), Here) > Reach * Reach) return;
		if (const double G = GroundAt(B.Origin); B.Origin.Z + B.BoxExtent.Z < G + 36.0 || B.Origin.Z - B.BoxExtent.Z > G + 75.0) return;          // it steps over it, or goes under it
		Around(FVector2D(B.Origin), 15.0 + FMath::Min(B.BoxExtent.X, B.BoxExtent.Y), Shut);
	};
	for (const FPiece& Q : Pieces) if (Q.Part.IsValid() && Q.bFrozen && !Q.bTaken && Q.Built == INDEX_NONE) Lies(Q.Part.Get());
	for (const FPiece& Q : Pieces)
		if (Q.Part.IsValid() && Q.Built != INDEX_NONE && Q.Slab && Q.Slab->panel->kind == Kind::Wall && FVector2D::DistSquared(FVector2D(Q.BuiltAt.GetLocation()), Here) < Reach * Reach)
			for (double U = 6.0; U < Q.Slab->panel->width; U += 15.0)
			{
				const Panel& B = *Q.Slab->panel;
				const FVector Foot = Q.BuiltAt.TransformPosition(Vec(B.at(U, 0.0, 0.5 * B.thick)));
				bool bAny = false;
				for (const double High : { 40.0, 52.0, 66.0 }) bAny |= Q.Slab->solid((int32)(U / Cell) - Q.Slab->oi, FMath::FloorToInt32((GroundAt(Foot) + High - Foot.Z) / Cell) - Q.Slab->oj);
				if (bAny) Around(FVector2D(Foot), 19.0 + FMath::Min(0.5 * B.thick, 40.0), Shut);
			}
	for (int32 I = 0; I < RestBodies.Num(); ++I) if (RestBodies[I] && !World3->Rests[I].bGone) Lies(RestBodies[I]);
	// Where it is itself it can go from, but not to where it has just met with something.
	Around(Here, 45.0, [&](int32 I) { Cells[I].bShut = false; });
	const double Now = GetWorld()->GetTimeSeconds();
	for (auto It = WayShut.CreateIterator(); It; ++It)
	{
		const int32 U = It->Key.X - X0, V = It->Key.Y - Y0;
		if (It->Value < Now) It.RemoveCurrent();
		else if (U >= 0 && V >= 0 && U < Wide && V < Wide) Cells[V * Wide + U].bShut = true;
	}

	TMultiMap<int32, int32> Ends;
	for (int32 K = 0; K < To.Num(); ++K) Around(FVector2D(To[K].Key), 52.0, [&](int32 I) { Ends.Add(I, K); });
	if (!Ends.Num()) return INDEX_NONE;
	const auto High = [&](int32 I) { FCell& C = Cells[I]; if (!C.bLevel) { C.bLevel = true; const FVector2D F = Flat(I); C.Z = (float)GroundAt(FVector(F.X, F.Y, 0.0)); } return C.Z; };
	const auto Place = [&](int32 I) { const FVector2D F = Flat(I); return FVector(F.X, F.Y, High(I)); };
	const FCollisionQueryParams Not = NoOneInTheWay(GetWorld());
	const auto IsFree = [&](const FVector& A, const FVector& B)
	{
		return !GetWorld()->SweepTestByChannel(FVector(A.X, A.Y, GroundAt(A) + 48.0), FVector(B.X, B.Y, GroundAt(B) + 48.0), FQuat::Identity, ECC_Pawn, FCollisionShape::MakeSphere(17.0), Not);
	};
	struct FNext { float Rank; int32 Cell; bool operator<(const FNext& O) const { return Rank < O.Rank; } };
	TArray<FNext> Open;
	const int32 Start = Half * Wide + Half;
	int32 Sweeps = 0;
	for (int32 Round = 0; Round < 12; ++Round)
	{
		for (FCell& C : Cells) { C.Cost = 1.0e9f; C.By = INDEX_NONE; }
		Open.Reset();
		Cells[Start].Cost = 0.0f;
		Open.HeapPush({ 0.0f, Start });
		int32 End = INDEX_NONE, Which = INDEX_NONE;
		double Best = 1.0e9;
		while (Open.Num())
		{
			FNext N;
			Open.HeapPop(N, EAllowShrinking::No);
			if (N.Rank > Cells[N.Cell].Cost) continue;
			if (N.Rank >= Best) break;
			for (auto E = Ends.CreateConstKeyIterator(N.Cell); E; ++E)
				if (const double All = N.Rank + FVector2D::Distance(Flat(N.Cell), FVector2D(To[E.Value()].Key)) + To[E.Value()].Value; All < Best) { Best = All; End = N.Cell; Which = E.Value(); }
			const int32 X = N.Cell % Wide, Y = N.Cell / Wide;
			for (int32 K = 0; K < 8; ++K)
			{
				static const int32 Dx[] = { 1, -1, 0, 0, 1, 1, -1, -1 }, Dy[] = { 0, 0, 1, -1, 1, -1, 1, -1 };
				const int32 U = X + Dx[K], V = Y + Dy[K], I = V * Wide + U;
				if (U < 0 || V < 0 || U >= Wide || V >= Wide || Cells[I].bShut) continue;
				const float Cost = N.Rank + (K > 3 ? 1.414f : 1.0f) * (float)Side;
				if (Cost >= Cells[I].Cost) continue;
				if (K > 3 && (Cells[Y * Wide + U].bShut || Cells[V * Wide + X].bShut)) continue;          // not across a corner
				if (FMath::Abs(High(I) - High(N.Cell)) > 0.9 * Side) continue;
				Cells[I].Cost = Cost;
				Cells[I].By = N.Cell;
				Open.HeapPush({ Cost, I });
			}
		}
		if (End == INDEX_NONE) return INDEX_NONE;
		TArray<int32> Steps;
		for (int32 I = End; I != Start && I != INDEX_NONE; I = Cells[I].By) Steps.Add(I);
		Algo::Reverse(Steps);
		// Of its cells only the corners matter; every stretch between two of them is tried.
		Out.Reset();
		FVector At = From;
		bool bShut = false;
		const auto Step = [&](int32 I) { return I < Steps.Num() ? Place(Steps[I]) : To[Which].Key; };
		for (int32 I = 0; I <= Steps.Num() && !bShut;)
		{
			int32 J = INDEX_NONE;
			for (int32 Skip = FMath::Min(Steps.Num() - I, 32); J == INDEX_NONE; Skip /= 2)
			{
				++Sweeps;
				if (IsFree(At, Step(I + Skip))) J = I + Skip;
				else if (!Skip) break;
			}
			if (J == INDEX_NONE)
			{
				// Close to where it stands, and to where it strikes, there is always something.
				if (I == Steps.Num() || FVector::DistSquared2D(Step(I), From) < FMath::Square(60.0) || FVector::DistSquared2D(Step(I), To[Which].Key) < FMath::Square(45.0)) J = I;
				else
				{
					Cells[Steps[I]].bShut = bShut = true;
					WayShut.Add(FIntPoint(X0 + Steps[I] % Wide, Y0 + Steps[I] / Wide), Now + 25.0);
					break;
				}
			}
			Out.Add(Step(J));
			At = Step(J);
			I = J + 1;
		}
		if (!bShut) return Which;
		if (Sweeps > 90) break;                                         // enough for one frame; what it has learnt is kept
	}
	Out.Reset();
	bMore = true;
	return INDEX_NONE;
}

bool AVillageActor::FindQuarry(uint8 Of, const FVector& From, const FVector& Near, double Far, const TArray<FVector>& Not, FQuarry& Out, bool& bMore) const
{
	bMore = false;
	const double Began = FPlatformTime::Seconds();
	if (!bReady || !World3.IsValid()) return false;
	if (SlabStuff.Num() > 6000) SlabStuff.Reset();
	const auto IsOf = [&](const std::shared_ptr<Slab>& S, bool bTree)
	{
		if (bTree || !S) return bTree && Of == (uint8)Stock::Timber;
		TPair<int32, uint8>& Was = SlabStuff.FindOrAdd(S.get(), TPair<int32, uint8>(-1, 0));       // it takes a look at every cell of it: once is enough
		if (Was.Key != S->solids) Was = TPair<int32, uint8>(S->solids, (uint8)stockOf(mainStuff(*S)));
		return Was.Value == Of;
	};
	TArray<TPair<double, FQuarry>> All;
	const auto Add = [&](FQuarry Q, double More)
	{
		if (FVector::DistSquared2D(Q.At, Near) > Far * Far) return;
		for (const FVector& N : Not) if (FVector::DistSquared2D(Q.At, N) < FMath::Square(90.0)) return;
		All.Emplace(FVector::Dist2D(Q.At, From) + More, Q);
	};
	const auto Lying = [&](const FBox& B, FQuarry Q, double More)
	{
		Q.At = B.GetClosestPointTo(FVector(From.X, From.Y, B.GetCenter().Z));
		const double High = Q.At.Z - GroundAt(Q.At);
		if (High > 95.0 || High < -25.0) return;
		if (FVector::Dist2D(Q.At, From) < 32.0)
		{
			// It stands on it: it takes an end that it can reach, or steps down first.
			double Off = 1.0e9;
			const FVector Middle = B.GetCenter(), Wide = B.GetExtent();
			FVector Best = Middle;
			for (const FVector2D& E : { FVector2D(1, 0), FVector2D(-1, 0), FVector2D(0, 1), FVector2D(0, -1), FVector2D(0, 0) })
			{
				const FVector P(Middle.X + 0.9 * E.X * Wide.X, Middle.Y + 0.9 * E.Y * Wide.Y, Middle.Z);
				if (const double D = FMath::Abs(FVector::Dist2D(P, From) - 50.0); D < Off) { Off = D; Best = P; }
			}
			Q.At = Best;
		}
		const FVector Away = (From - Q.At).GetSafeNormal2D();
		Q.Stand = Q.At + (Away.IsNearlyZero() ? FVector(1, 0, 0) : Away) * 46.0;
		Add(Q, More);
	};
	for (int32 I = 0; I < Pieces.Num(); ++I)
	{
		const FPiece& P = Pieces[I];
		if (!P.Part.IsValid() || I == Held || I == Underfoot || P.bTaken || !P.bFrozen || P.Built != INDEX_NONE || !IsOf(P.Slab, (bool)P.Tree) || (P.Kg <= 14.0 && P.Part->Bounds.SphereRadius <= 60.0)) continue;      // what it can carry it need not break
		FQuarry Q; Q.Piece = I;
		Lying(P.Part->Bounds.GetBox(), Q, 0.0);
	}
	for (int32 I = 0; I < RestBodies.Num(); ++I)
		if (const UVillageBody* B = RestBodies[I]; B && !World3->Rests[I].bGone && FVector::DistSquared2D(B->Bounds.Origin, Near) < Far * Far && IsOf(World3->Rests[I].Piece.Part, (bool)World3->Rests[I].Piece.Tree))
		{
			FQuarry Q; Q.Rest = I;
			Lying(B->Bounds.GetBox(), Q, 60.0);
		}
	const Plan& P = World3->ThePlan;
	for (size_t K = 0; K < P.panels.size(); ++K)
	{
		const Panel& Q = P.panels[K];
		if (Q.fixed || FMath::Abs(Q.N.z) > 0.3 || Q.width < 30.0 || (uint8)stockOf(mainStuff(Q)) != Of) continue;
		if (FVector::DistSquared2D(Vec(Q.at(0.5 * Q.width, 0.0)), Near) > FMath::Square(Far + 0.5 * Q.width)) continue;
		const Slab& S = World3->Parts.slabs[K];
		const V3 Along = Plain(From) - Q.origin;
		for (const double F : { FMath::Clamp(Along.dot(Q.U) / Q.width, 0.06, 0.94), 0.25, 0.75, 0.5, 0.1, 0.9 })
			for (const double Side : { 1.0, -1.0 })
			{
				const double U = F * Q.width;
				const FVector Foot = Vec(Q.at(U, 0.0, Side > 0.0 ? 0.0 : Q.thick)), Stand = Foot + Vec(Q.N) * (Side * 47.0);
				const double V = Q.V.z > 0.3 ? (GroundAt(Stand) + 38.0 - Q.origin.z) / Q.V.z : 0.5 * Q.height;
				if (V < 4.0 || V > Q.height - 4.0 || !S.solid((int32)(U / Cell), (int32)(V / Cell)) || !HasCoat(Q, S, U, V, Side < 0.0)) continue;
				FQuarry W; W.Panel = (int32)K;
				W.At = Vec(Q.at(U, V, Side > 0.0 ? 0.0 : Q.thick));
				if (W.At.Z - GroundAt(Stand) > 90.0) continue;
				W.Stand = FVector(Stand.X, Stand.Y, GroundAt(Stand));
				Add(W, Q.building >= 0 ? 700.0 : 250.0);             // a house is only for when there is nothing else near
			}
	}
	// Tiles and slates are up on the roofs.  Under an eave that its wall is within reach of, a blow on the wall brings some down.
	if (Of == (uint8)Stock::ClayTile || Of == (uint8)Stock::Slate)
		for (size_t K = 0; K < P.panels.size(); ++K)
		{
			const Panel& Q = P.panels[K];
			if (Q.kind != Kind::Roof || Q.fixed || Q.width < 60.0 || FMath::Abs(Q.V.z) < 0.15 || (uint8)stockOf(mainStuff(Q)) != Of) continue;
			if (FVector::DistSquared2D(Vec(Q.at(0.5 * Q.width, 0.5 * Q.height)), Near) > FMath::Square(Far + 0.5 * (Q.width + Q.height))) continue;
			const Slab& S = World3->Parts.slabs[K];
			const bool bUp = Q.V.z > 0.0;
			const FVector Outwards = Vec(Q.V * (bUp ? -1.0 : 1.0)).GetSafeNormal2D();
			for (int32 Step = 0; Step < 7; ++Step)
			{
				const double U = Q.width * (0.08 + 0.14 * Step);
				double V = -1.0;
				for (double Off = 6.0; Off < FMath::Min(130.0, Q.height - 6.0) && V < 0.0; Off += 12.0)
					if (const double At = bUp ? Off : Q.height - Off; S.solid((int32)(U / Cell), (int32)(At / Cell))) V = At;
				if (V < 0.0) continue;
				FQuarry W; W.Panel = (int32)K; W.bEave = true;
				W.Eave = Vec(Q.at(U, V, 0.0));
				W.Down = -Vec(Q.N) * (Q.N.z > 0.0 ? 1.0 : -1.0);
				if (Q.N.z < 0.0) W.Eave = Vec(Q.at(U, V, Q.thick));
				W.Stand = W.Eave + Outwards * 60.0;
				W.Stand.Z = GroundAt(W.Stand);
				W.At = FVector(W.Eave.X, W.Eave.Y, W.Stand.Z + 38.0);
				if (W.Eave.Z - W.Stand.Z < 480.0) Add(W, 400.0);
			}
		}
	if (Of == (uint8)Stock::Timber)
		for (size_t K = 0; K < P.plants.size(); ++K)
			if (P.plants[K].type != PlantType::Bush)
			{
				FQuarry Q; Q.Plant = (int32)K;
				const FVector Foot = Vec(P.plants[K].at), To = (From - Foot).GetSafeNormal2D();
				Q.At = FVector(Foot.X, Foot.Y, GroundAt(Foot) + 40.0) + To * 12.0;
				Q.Stand = Foot + To * 58.0;
				Add(Q, 500.0);
			}
	All.Sort([](const TPair<double, FQuarry>& A, const TPair<double, FQuarry>& B) { return A.Key < B.Key; });
	const double Listed = FPlatformTime::Seconds();
	// The nearest that one can stand before, on the land and not in a room, and rather one with a free way to it.
	FCollisionQueryParams Q(SCENE_QUERY_STAT(GolemQuarry), false);
	if (const APlayerController* C = GetWorld()->GetFirstPlayerController()) if (C->GetPawn()) Q.AddIgnoredActor(C->GetPawn());
	TArray<FQuarry> Good;
	TArray<TPair<FVector, double>> Ends;
	int32 Looked = 0;
	for (const TPair<double, FQuarry>& A : All)
	{
		if (++Looked > 40 || Good.Num() >= 14) break;
		FQuarry W = A.Value;
		FHitResult Hit;
		if (W.bEave)
		{
			const FVector Eyes(W.Stand.X, W.Stand.Y, W.At.Z), In = (W.At - Eyes).GetSafeNormal();
			if (!Trace(Eyes, In, 190.0, Hit) || !Cast<UVillageBody>(Hit.GetComponent()) || Cast<UVillageBody>(Hit.GetComponent())->Panel == INDEX_NONE) continue;
			W.At = Hit.ImpactPoint;
			W.Stand = FVector(W.At.X, W.At.Y, 0.0) - In * 47.0;
			W.Stand.Z = GroundAt(W.Stand);
			if (FMath::Abs(W.At.Z - 38.0 - W.Stand.Z) > 30.0 || !IsQuarryThere(W)) continue;
		}
		else if (W.Panel != INDEX_NONE)
		{
			const FVector Eyes(W.Stand.X, W.Stand.Y, W.At.Z);
			if (!Trace(Eyes, (W.At - Eyes).GetSafeNormal(), 75.0, Hit) || !Cast<UVillageBody>(Hit.GetComponent()) || Cast<UVillageBody>(Hit.GetComponent())->Panel != W.Panel) continue;
			if (GetWorld()->LineTraceSingleByChannel(Hit, Eyes + FVector(0, 0, 30), Eyes - FVector(0, 0, 90), ECC_Pawn, Q) && FMath::Abs(Hit.ImpactPoint.Z - W.Stand.Z) > 30.0) continue;
			if (GetWorld()->LineTraceTestByChannel(Eyes, Eyes + FVector(0, 0, 420), ECC_Visibility, Q)) continue;      // under a roof
		}
		else if (W.Plant != INDEX_NONE && !IsQuarryThere(W)) continue;
		Good.Add(W);
		Ends.Emplace(W.Stand, FMath::Max(0.0, A.Key - FVector::Dist2D(W.At, From)));
	}
	TArray<FVector> Way;
	const double Seen = FPlatformTime::Seconds();
	const int32 I = FindWay(From, Ends, Way, bMore);
	if (static const bool bLog = FParse::Param(FCommandLine::Get(), TEXT("VillageGolemLog")); bLog && !bMore) UE_LOG(LogVillage, Log, TEXT("[Golems] %s: %d places, %d of them to stand before, %s; %.1f ms to list them, %.1f to look at them, %.1f for the way"), *FString(nameOf((Stock)Of)), All.Num(), Good.Num(), I == INDEX_NONE ? TEXT("no way") : TEXT("a way"), 1000.0 * (Listed - Began), 1000.0 * (Seen - Listed), 1000.0 * (FPlatformTime::Seconds() - Seen));
	if (I == INDEX_NONE) return false;
	Out = Good[I];
	Out.Way = MoveTemp(Way);
	return true;
}

double AVillageActor::RemoveTaken(int32 I, uint8& Of)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].bTaken || !Pieces[I].Part.IsValid()) return 0.0;
	const double Kg = Pieces[I].Kg;
	Of = (uint8)(Pieces[I].Tree ? Pine : Pieces[I].Slab ? mainStuff(*Pieces[I].Slab) : Soil);
	const FVector At = Pieces[I].Part->Bounds.Origin;
	RemovePiece(I);
	AddDust(At, FVector::UpVector, Of, 0.2);
	return Kg;
}

bool AVillageActor::TakeUp(int32 I)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].Part.IsValid() || I == Held || Pieces[I].bTaken) return false;
	UVillageMeshComponent* C = Pieces[I].Part.Get();
	const FBox Was = C->Bounds.GetBox();
	Freeze(I, true);
	Pieces[I].bTaken = true;
	C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	WakeOn(Was);
	return true;
}

void AVillageActor::MoveTaken(int32 I, const FTransform& To)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].bTaken || !Pieces[I].Part.IsValid()) return;
	UVillageMeshComponent* C = Pieces[I].Part.Get();
	const FVector Middle = C->CalcBounds(FTransform::Identity).Origin;
	C->SetWorldLocationAndRotation(To.GetLocation() - To.GetRotation().RotateVector(Middle), To.GetRotation());
}

void AVillageActor::PutDown(int32 I, const FVector& Speed)
{
	if (!Pieces.IsValidIndex(I) || !Pieces[I].bTaken) return;
	Pieces[I].bTaken = false;
	UVillageMeshComponent* C = Pieces[I].Part.Get();
	if (!C) return;
	C->SetCollisionEnabled(ECollisionEnabled::QueryAndPhysics);
	Freeze(I, false);
	C->SetPhysicsLinearVelocity(Speed);
}

void AVillageActor::FindFalling(TArray<FVector>& Out) const
{
	Out.Reset();
	for (int32 I = 0; I < Pieces.Num(); ++I)
		if (const UVillageMeshComponent* C = Pieces[I].Part.Get(); C && I != Held && !Pieces[I].bFrozen && Pieces[I].Volume > 2500.0)
			if (const FVector V = C->GetPhysicsLinearVelocity(); V.SizeSquared() > FMath::Square(170.0)) Out.Add(C->GetCenterOfMass() + V * 0.25);
}

double AVillageActor::Remove(const FVillageGrip& G, uint8& Of, bool& bCleared)
{
	bCleared = false;
	int32 I = Held;
	if (I == INDEX_NONE) I = G.Rest != INDEX_NONE ? WakeRest(G.Rest) : G.Piece;
	if (!Pieces.IsValidIndex(I) || !Pieces[I].Part.IsValid() || Pieces[I].bTaken) return 0.0;
	const double Kg = Pieces[I].Kg;
	Of = (uint8)(Pieces[I].Tree ? Pine : Pieces[I].Slab ? mainStuff(*Pieces[I].Slab) : Soil);
	if (stockOf((village::Material)Of) == Stock::Count)
	{
		// No account takes it.  Earth and straw, the only such stuff of a village, stay where they lie, as they always did.  Glass,
		// carpet and metal would lie about in an office for ever, and count among the loose pieces: they go, for nothing.
		if (Of < NumVillageMaterials) return 0.0;
		bCleared = true;
	}
	const FVector At = Pieces[I].Part->Bounds.Origin;
	RemovePiece(I);
	AddDust(At, FVector::UpVector, Of, 0.25);
	return Kg;
}

uint8 AVillageActor::StuffToRemove(const FVillageGrip& G) const
{
	// The thing that Remove would take, which may still lie as it fell long ago.
	uint8 Of = Soil;
	if (const int32 I = Held != INDEX_NONE ? Held : G.Piece; Pieces.IsValidIndex(I)) Of = (uint8)(Pieces[I].Tree ? Pine : Pieces[I].Slab ? mainStuff(*Pieces[I].Slab) : Soil);
	else if (World3.IsValid() && G.Rest >= 0 && G.Rest < (int32)World3->Rests.size())
	{
		const FVillageNewPiece& Lies = World3->Rests[G.Rest].Piece;
		Of = (uint8)(Lies.Tree ? Pine : Lies.Part ? mainStuff(*Lies.Part) : Soil);
	}
	return Of;
}

// Remove's two rules for a stuff that no account takes: one of another kind of place is cleared away, a village's own stays.
bool AVillageActor::IsWorthNothing(const FVillageGrip& G) const
{
	const uint8 Of = StuffToRemove(G);
	return Of >= NumVillageMaterials && stockOf((village::Material)Of) == Stock::Count;
}

bool AVillageActor::IsLeftLying(const FVillageGrip& G) const
{
	const uint8 Of = StuffToRemove(G);
	return Of < NumVillageMaterials && stockOf((village::Material)Of) == Stock::Count;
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
	const int64 Changes = (int64)World3->Changes;
	if (Changes != ChangesSeen || (Running.IsValid() && !RunningWork.Stones.Num()) || Waiting.Num()) { ChangesSeen = Changes; MovesUntil = Now + 1.5; }
	bool bMoves = Held != INDEX_NONE || Swings.Num() || Now < MovesUntil || !RestPhysics.GetValueOnGameThread();
	for (const FPiece& Q : Pieces) bMoves |= Q.Part.IsValid() && !Q.bFrozen;
	GetWorld()->bShouldSimulatePhysics = bMoves;
}

void AVillageActor::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	TickTextures();
	if (!Lender.IsExplicitlyNull())
	{
		if (!Lender.IsValid() || Lender->IsActorBeingDestroyed()) { StartTextures(); MakeTextures(); }     // it went before it was done
		else if (Lender->bReady && Lender->TexturesDone >= Lender->TexturesDue)
		{
			const bool bSame = Lender->Colors == Colors;
			Lender.Reset();
			if (!bSame) { StartTextures(); MakeTextures(); }            // it began anew meanwhile, and these were never finished
		}
	}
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
	if (!bReady || (bLand && IsLoading())) return;               // a game with structures in it goes on while their textures come in
	if (bSkyDue)                                       // the light of the sky, with the finished houses in it
	{
		bSkyDue = false;
		for (TActorIterator<ASkyLight> It(GetWorld()); It; ++It) It->GetLightComponent()->RecaptureSky();
	}
	const double Now = GetWorld()->GetTimeSeconds();
	for (FPiece& Q : Pieces)
		if (Q.bThrough && (Now - Q.Born > 0.35 || IsClearOfWall(Q, DeltaTime)))
		{
			Q.bThrough = false;
			if (UVillageMeshComponent* C = Q.Part.Get()) C->SetCollisionResponseToChannel(ECC_WorldDynamic, ECR_Block);
		}
	// The land is a sheet without thickness: what falls fast can be past it between two frames.  It is set back on top.
	if (bLand) for (FPiece& Q : Pieces)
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
		int32 I = Waiting.IndexOfByPredicate([](const FWork& W) { return W.IsDeed(); });
		if (I == INDEX_NONE) I = Waiting.IndexOfByPredicate([Now](const FWork& W) { return W.At <= Now; });
		if (I != INDEX_NONE)
		{
			FWork W = MoveTemp(Waiting[I]);
			Waiting.RemoveAt(I);
			if (!W.IsDeed())
				for (int32 K = Waiting.Num() - 1; K >= 0; --K)
					if (!Waiting[K].IsDeed()) { W.Touched.insert(W.Touched.end(), Waiting[K].Touched.begin(), Waiting[K].Touched.end()); Waiting.RemoveAt(K); }
			Begin(MoveTemp(W));
		}
		else { StartAhead(); TickStones(Now); }
	}
	// Physics makes up for a slow frame with more steps, which makes the next one slower.  Under a big heap it may run a little slow instead.
	if (bLand && (bPowder || bFewSteps)) SetFewSteps(bFewSteps = bPowder && NumMoving() > 45);
	TickSwings(DeltaTime);
	TickFooting(DeltaTime);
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
	if (bLand) TickRest(Now);
	TickBumps(Now);
	TickKnocks(Now);
	TickCrumbs(DeltaTime);
	TickDust(DeltaTime);
	SleepClock += DeltaTime;
	if (SleepClock > 0.25)
	{
		FVector Body;
		float Radius, Half;
		const bool bPerson = BodyOfPerson(Body, Radius, Half);
		for (int32 I = 0; I < Pieces.Num(); ++I)
		{
			FPiece& Q = Pieces[I];
			UVillageMeshComponent* C = Q.Part.Get();
			if (!C || I == Held) continue;
			if (Q.bUnderfoot && I != Underfoot && !(bPerson && MeetsBody(Body, Radius + 4.0f, Half + 2.0f, C)))
			{
				Q.bUnderfoot = false;
				if (!Q.bPassing) C->SetCollisionResponseToChannel(ECC_Vehicle, ECR_Block);
			}
			// Clear of the person again, it is as solid to them as before.
			if (Q.bPassing && GetWorld()->GetTimeSeconds() - HeldAt > 0.5 && !(bPerson && MeetsBody(Body, Radius + 4.0f, Half + 2.0f, C)))
			{
				Q.bPassing = false;
				C->SetCollisionResponseToChannel(ECC_Vehicle, ECR_Block);
				if (Q.Volume >= 9000.0) C->SetCollisionResponseToChannel(ECC_Pawn, ECR_Block);
			}
		}
		for (int32 I = 0; I < Pieces.Num(); ++I)
		{
			FPiece& Q = Pieces[I];
			UVillageMeshComponent* C = Q.Part.Get();
			if (!C || Q.bFrozen || I == Held) continue;
			const double Speed = C->GetPhysicsLinearVelocity().Size(), Spin = C->GetPhysicsAngularVelocityInDegrees().Size();
			// A small piece on a slope or against a wall may tremble where it lies: its speeds never fall under the marks, yet it goes
			// nowhere, and it would be moved for ever.  One that has neither left its place nor turned for three seconds is still too.
			const FVector Lies = C->GetComponentLocation();
			const FQuat Turned = C->GetComponentQuat();
			if (FVector::DistSquared(Lies, Q.RestAt) > FMath::Square(1.5) || Turned.AngularDistance(Q.RestTurn) > FMath::DegreesToRadians(4.0)) { Q.RestAt = Lies; Q.RestTurn = Turned; Q.Rested = 0.0; }
			else Q.Rested += SleepClock;
			const bool bSlow = Speed < 6.0 && Spin < 14.0;
			// Not near a golem: what they stir up as they walk and work lies as it always did, which is the world they learned in.
			bool bTrembles = !bSlow && Q.Rested > 3.0;
			if (bTrembles)
				for (TActorIterator<AVillageGolem> G(GetWorld()); G && bTrembles; ++G) bTrembles = FVector::DistSquared2D(G->GetActorLocation(), Lies) > FMath::Square(300.0);
			Q.Still = bSlow || bTrembles ? Q.Still + SleepClock : 0.0;
			if (Q.Still > 0.35 && Q.Leaned < 14 && FMath::Abs(C->GetComponentTransform().TransformVectorNoScale(Q.Along).Z) > 0.5)
			{
				// A felled tree does not stay leaning on its stump or its neighbours: it slides on, foot and crown apart.
				++Q.Leaned;
				Q.Still = 0.0;
				const FVector Up = C->GetComponentTransform().TransformVectorNoScale(Q.Along), Out = (Up * FMath::Sign(Up.Z)).GetSafeNormal2D();
				const FVector To = Out.IsNearlyZero() ? FVector(1.0, 0.0, 0.0) : Out.RotateAngleAxis(FMath::FRandRange(-50.0f, 50.0f), FVector::UpVector);
				C->SetPhysicsLinearVelocity(To * 55.0 + FVector(0.0, 0.0, 25.0));
				C->SetPhysicsAngularVelocityInRadians(FVector::CrossProduct(FVector::UpVector, To) * 0.75);
			}
			if (Q.Still > 1.2)
			{
				// Not while it leans on somebody: they will walk on.
				const FBox Box = C->Bounds.GetBox().ExpandBy(3.0);
				bool bOnSomeone = false;
				for (TActorIterator<AVillageGolem> G(GetWorld()); G && !bOnSomeone; ++G) bOnSomeone = Box.Intersect(G->GetCapsuleComponent()->Bounds.GetBox());
				if (bOnSomeone || AreWallsBusy()) Q.Still = 0.6;
				else if (!PushApart(I) && !PushOut(I))
				{
					if (!bSlow) UE_LOG(LogVillage, Log, TEXT("A piece of %.1f kg trembled where it lay, at %.1f cm/s and %.0f degrees a second: it is laid to rest."), Q.Kg, Speed, Spin);
					Freeze(I, true);
				}
			}
			else if (C->GetComponentLocation().Z < (bLand ? GroundAt(C->GetComponentLocation()) - 300.0 : GetWorld()->GetWorldSettings()->KillZ)) { UE_LOG(LogVillage, Warning, TEXT("A piece fell out of the world.")); RemovePiece(I); }
		}
		SleepClock = 0.0;
	}
}

void AVillageActor::AddDust(const FVector& At, const FVector& Out, int32 Of, double Much)
{
	const Family Fam = stuffOf((village::Material)Of).family;
	Much *= Fam == Family::Wood ? 0.3 : Fam == Family::Tile || Fam == Family::Rotten ? 0.6 : 1.0;
	if (Of == SheetMetal || Of == CorrugatedIron || Of == RustyMetal || Of == Glass || Of == Leather) Much *= 0.25;      // these do not turn to dust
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
		const int32 Of = Q.Tree ? RottenWood : Q.Slab->panel->core == Rock ? Q.Slab->panel->front : Q.Slab->panel->core;
		Crash(Q, Was, Hit);
		if (Weight > 0.08) AddDust(FVector(C->Bounds.Origin.X, C->Bounds.Origin.Y, C->Bounds.GetBox().Min.Z + 3.0), FVector::UpVector * 0.3, Of, 0.7 * Weight);
		if (++Heard <= 2 && Now - KnockClock > 0.05) { KnockClock = Now; OnBlow.Broadcast(C->Bounds.Origin, Of, FMath::Clamp(Weight, 0.1, 1.0) - 1.05); }
	}
}

/** What is heavy and falls from high breaks what it lands on: a tree goes through a fence, a chimney through a floor. */
void AVillageActor::Crash(FPiece& Q, const FVector& Was, double Hit)
{
	const double Now = GetWorld()->GetTimeSeconds();
	UVillageMeshComponent* C = Q.Part.Get();
	const double Mass = C->GetMass();
	if (Mass < 55.0 || Hit < 380.0 || Q.Blows >= 4 || Now < CrashClock || Waiting.Num() > 3) return;
	TArray<FHitResult> On;
	FComponentQueryParams Q2(SCENE_QUERY_STAT(VillageCrash));
	Q2.AddIgnoredComponent(C);
	const FVector Way = Was.GetSafeNormal(), At = C->GetComponentLocation();
	GetWorld()->ComponentSweepMulti(On, C, At - Way * 4.0, At + Way * 22.0, C->GetComponentQuat(), Q2);
	const UVillageBody* Best = nullptr;
	FHitResult Where;
	for (const FHitResult& H : On)
		if (const UVillageBody* B = Cast<UVillageBody>(H.GetComponent()); B && B->GetOwner() == this && B->Panel != INDEX_NONE && (!Best || H.Time < Where.Time)) { Best = B; Where = H; }
	if (!Best) return;
	const Panel& P = World3->ThePlan.panels[Best->Panel];
	const V3 In = Plain(Where.ImpactPoint) - P.origin;
	FWork W;
	W.Panel = Best->Panel;
	W.U = FMath::Clamp(In.dot(P.U), 1.0, P.width - 1.0);
	W.V = FMath::Clamp(In.dot(P.V), 1.0, P.height - 1.0);
	W.bBack = FromBehind(P, Way, Where);
	W.Way = Way;
	W.Hit = Where.ImpactPoint;
	W.Power = FMath::Clamp(FMath::Sqrt(Mass / 150.0) * Hit / 480.0, 0.5, 2.6);
	++Q.Blows;
	CrashClock = Now + 0.12;
	UE_LOG(LogVillage, Verbose, TEXT("%.0f kg fell on %s."), Mass, *Describe(Best));
	Begin(MoveTemp(W));
}

/** Loose pieces that run into the person: they bounce off the body's own shape (AVillageWalker::Shell), and it is felt. */
void AVillageActor::TickBumps(double Now)
{
	FVector Body;
	float Radius, Half;
	if (!OnBumped.IsBound() || !BodyOfPerson(Body, Radius, Half)) return;
	const bool bWalks = GetWorld()->GetFirstPlayerController()->GetCharacter()->GetVelocity().SizeSquared2D() > 900.0;
	const FVector Feet = Body + FVector(0.0, 0.0, 7.0);
	if (bWalks)
		for (int32 I = 0; I < RestBodies.Num(); ++I)                          // and so is what has lain there since long ago
			if (const UVillageBody* B = RestBodies[I]; B && FVector::DistSquared(B->Bounds.Origin, Body) < FMath::Square(Half + 60.0) && World3->Rests[I].Piece.Volume < 9000.0
				&& B->Bounds.GetBox().Max.Z > Body.Z - Half + 13.0 && MeetsBody(Feet, Radius + 2.0f, Half - 6.0f, B)) WakeRest(I);
	for (int32 I = 0; I < Pieces.Num(); ++I)
	{
		FPiece& Q = Pieces[I];
		const UVillageMeshComponent* C = Q.Part.Get();
		if (!C || I == Held) continue;
		if (Q.bFrozen)
		{                                                                     // small ones that lie in the way are kicked aside
			if (bWalks && Q.Volume < 9000.0 && C->Bounds.GetBox().Max.Z > Body.Z - Half + 13.0 && MeetsBody(Body + FVector(0.0, 0.0, 7.0), Radius + 2.0f, Half - 6.0f, C)) { const FBox Was = C->Bounds.GetBox(); Freeze(I, false); WakeOn(Was); }
			continue;
		}
		if (Q.bPassing || Now - Q.Bump < 0.8 || Now - LastBump < 0.22 || GetWorld()->GetTimeSeconds() - Q.Born < 0.3) continue;      // what the own blow throws up is no surprise
		const FVector Speed = Q.Speed;                                        // a frame ago, before it bounced
		const FVector Off = Body - C->Bounds.Origin, Is = C->GetPhysicsLinearVelocity();
		// What has just bounced may have gone some way off again within this very frame.
		const float Near = 5.0f + ((Speed - Is).SizeSquared() > 150.0 * 150.0 ? FMath::Min(30.0, Is.Size() * FMath::Max(0.04, GetWorld()->GetDeltaSeconds())) : 0.0);
		if (Speed.SizeSquared() < 260.0 * 260.0 || (Speed | Off) <= 0.0 || C->Bounds.GetBox().Max.Z < Body.Z - Half + 35.0 || !MeetsBody(Body, Radius + Near, Half + Near, C)) continue;
		Q.Bump = LastBump = Now;
		OnBumped.Broadcast(C->Bounds.Origin, Speed, C->GetMass());
	}
}

// ---- Trees ---------------------------------------------------------------------------------------------------------------

void AVillageActor::SetGreen(FStanding& Parts, const FVector& At, const FVillageMeshPtr& Wood, const FVillageMeshPtr& Leaves)
{
	for (const bool bWood : { true, false })
	{
		TWeakObjectPtr<UVillageMeshComponent>& C = bWood ? Parts.Wood : Parts.Leaves;
		const FVillageMeshPtr& M = bWood ? Wood : Leaves;
		if (C.IsValid()) { C->SetMesh(M); continue; }
		if (!M.IsValid() || !M->NumTriangles) continue;
		C = NewPart(bWood ? (UMaterialInterface*)Skin : PlantMaterial.Get());
		C->SetRelativeLocation(At);
		C->SetMesh(M);
		C->CastShadow = bWood;
		C->bUseAsOccluder = false;
		C->RegisterComponent();
	}
}

/** The tree or bush a blow meets, if it is nearer than what else was hit. */
int32 AVillageActor::PlantAt(const FVector& Eyes, const FVector& Way, double Reach, const FHitResult* Hit, FVector& At) const
{
	const std::vector<Plant>& All = World3->ThePlan.plants;
	const UPrimitiveComponent* On = Hit ? Hit->GetComponent() : nullptr;
	if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(On); C && C->Plant != INDEX_NONE) { At = Hit->ImpactPoint; return C->Plant; }
	double Best = Hit && On ? Hit->Distance : Reach;
	int32 Is = INDEX_NONE;
	if (On && On == EdgePart.Get())
	{
		double Near = 160.0;
		for (int32 K = 0; K < (int32)All.size(); ++K)
			if (const double D = FVector::Dist2D(Vec(All[K].at), Hit->ImpactPoint); All[K].type != PlantType::Bush && D < Near) { Near = D; Is = K; At = Hit->ImpactPoint; }
	}
	// Bushes are walked through, so nothing but this finds them: a ball around their middle.
	for (int32 K = 0; K < (int32)All.size(); ++K)
	{
		const Plant& P = All[K];
		if (P.type != PlantType::Bush || Bared.Contains(K)) continue;
		const double Ball = 0.36 * P.height + 8.0;
		const FVector Off = Vec(P.at) + FVector(0.0, 0.0, 0.45 * P.height) - Eyes;
		const double Along = Off | Way;
		if (Along < 0.0 || Along - Ball > Best || (Off - Way * Along).SizeSquared() > Ball * Ball) continue;
		const double D = FMath::Max(10.0, Along - 0.5 * Ball);
		if (D < Best) { Best = D; Is = K; At = Eyes + Way * D; }
	}
	return Is;
}

bool AVillageActor::FindPlant(bool bBush, int32 Skip, const FVector& From, FTransform& View) const
{
	if (!World3.IsValid()) return false;
	TArray<TPair<double, int32>> All;
	const std::vector<Plant>& P = World3->ThePlan.plants;
	for (int32 K = 0; K < (int32)P.size(); ++K) if ((P[K].type == PlantType::Bush) == bBush && !Standing.Contains(K)) All.Emplace(FVector::Dist2D(Vec(P[K].at), From), K);
	All.Sort([](const TPair<double, int32>& A, const TPair<double, int32>& B) { return A.Key < B.Key; });
	if (!All.IsValidIndex(Skip)) return false;
	Timber Shape;
	growPlant(World3->ThePlan, All[Skip].Value, P[All[Skip].Value].at, nullptr, nullptr, nullptr, &Shape);
	FVector Foot = Vec(P[All[Skip].Value].at);
	if (!bBush && Shape.length > 0.0) { const FVector Trunk = Vec(Shape.middle(95.0 / Shape.length)); Foot = FVector(Trunk.X, Trunk.Y, Foot.Z); }
	const FVector Out = (From - Foot).GetSafeNormal2D();
	const FVector Eye = FVector(Foot.X, Foot.Y, 0.0) + Out * 125.0;
	const FVector Stand(Eye.X, Eye.Y, GroundAt(Eye) + 164.0), Aim = Foot + FVector(0.0, 0.0, bBush ? 0.45 * P[All[Skip].Value].height : 95.0);
	View = FTransform((Aim - Stand).Rotation(), Stand);
	return true;
}

bool AVillageActor::FindFallen(bool bLongAgo, int32 Skip, FTransform& View)
{
	if (!bReady) return false;
	const int32 Num = bLongAgo ? RestBodies.Num() : Pieces.Num();
	for (int32 I = 0; I < Num; ++I)
	{
		const UPrimitiveComponent* C = bLongAgo ? (const UPrimitiveComponent*)RestBodies[I] : Pieces[I].bThrough || Pieces[I].Tree || !Pieces[I].bFrozen ? nullptr : Pieces[I].Part.Get();
		if (!C) continue;
		for (int32 K = 0; K < 8; ++K)
		{
			const FVector To = C->Bounds.Origin, Eye = To + FVector(75.0 * FMath::Cos(K * UE_PI / 4), 75.0 * FMath::Sin(K * UE_PI / 4), 172.0), Way = (To - Eye).GetSafeNormal();
			const FVillageGrip G = Feel(Eye, Way, 240.0);
			if (G.What != EVillageGrip::PickUp || (bLongAgo ? G.Rest : G.Piece) != I || !MakeRoom(Eye - FVector(0.0, 0.0, 75.0), 32.0f, 88.0f, nullptr)) continue;
			if (--Skip >= 0) break;
			View = FTransform(Way.Rotation(), Eye);
			return true;
		}
	}
	return false;
}

bool AVillageActor::DropOn(const FVector& At, double Side)
{
	// A square cut out of some wall, as a blow would have knocked it out.
	if (!bReady || Running.IsValid()) return false;
	const Structure& S = World3->Parts;
	for (size_t K = 0; K < S.slabs.size(); ++K)
	{
		const Panel& P = World3->ThePlan.panels[K];
		if (P.kind != Kind::Wall || P.fixed || S.slabs[K].touched || P.width < Side + 60.0 || P.height < Side + 60.0 || !stuffOf(P.core).density) continue;
		std::shared_ptr<Slab> Q = std::make_shared<Slab>(S.slabs[K]);
		Q->loose = Q->touched = true;
		Q->solids = 0;
		const int N = (int)(Side / Cell), I0 = 5, J0 = Q->h / 2 - N / 2;
		for (int J = 0; J < Q->h; ++J) for (int I = 0; I < Q->w; ++I)
		{
			uint8_t& C = Q->cell[(size_t)J * Q->w + I];
			if (I < I0 || I >= I0 + N || J < J0 || J >= J0 + N) C &= ~Slab::Solid;
			Q->solids += (C & Slab::Solid) != 0;
		}
		if (Q->solids < N * N) continue;
		Outcome O;
		Piece One;
		One.slab = Q; One.panel = (int)K; One.speed = 0; One.middle = Q->middle();
		O.pieces.push_back(One);
		FVillageNews News;
		World3->AddPieces(O, FVector::DownVector, K, News);
		for (const FVillageNewPiece& N1 : News.Pieces) AddPiece(N1, FTransform(FRotator(12.0, 40.0, 25.0), At), FVector::ZeroVector);
		return News.Pieces.Num() > 0;
	}
	return false;
}

bool AVillageActor::FindShutter(int32 House, int32 Skip, double Distance, FTransform& View) const
{
	if (!World3.IsValid() || House < 0 || House >= NumBuildings()) return false;
	const Building& B = World3->ThePlan.buildings[House];
	for (int32 K = B.firstPanel; K < B.firstPanel + B.numPanels; ++K)
	{
		const Panel& P = World3->ThePlan.panels[K];
		if (P.kind != Kind::Door || P.open < 2.0 || P.height > 175.0 || !World3->Parts.slabs[K].solids || --Skip >= 0) continue;
		const FVector Spot = Vec(P.at(0.5 * P.width, 0.5 * P.height)), Eye = Spot + (Vec(P.swing) - 0.6 * Vec(P.shut)).GetSafeNormal() * Distance;
		View = FTransform((Spot - Eye).Rotation(), Eye);
		return true;
	}
	return false;
}

/** Whether a place in the world, given as it lay when the slab was whole, is inside it, more than just at its skin. */
static bool IsInside(const Slab& S, const V3& At)
{
	const Panel& P = *S.panel;
	const V3 D = At - P.origin;
	const int I = (int)std::floor(D.dot(P.U) / Cell) - S.oi, J = (int)std::floor(D.dot(P.V) / Cell) - S.oj;
	if (!S.solid(I, J)) return false;
	const uint8_t C = S.cell[(size_t)J * S.w + I];
	const double T0 = C & Slab::HalfFront ? 0.5 * P.thick : 0.0, T1 = C & Slab::HalfBack ? 0.5 * P.thick : P.thick, W = -D.dot(P.N), Skin = FMath::Min(2.0, 0.3 * (T1 - T0));
	return W > T0 + Skin && W < T1 - Skin;
}

/** Places in a piece as it lies now, three in every cell. */
static void SpotsOf(const Slab& S, const FTransform& Place, const FVector& Origin, TArray<FVector>& Spots)
{
	const Panel& P = *S.panel;
	for (int J = 0; J < S.h; ++J) for (int I = 0; I < S.w; ++I)
		if (S.solid(I, J))
		{
			const uint8_t F = S.cell[(size_t)J * S.w + I];
			const double T0 = F & Slab::HalfFront ? 0.5 * P.thick : 0.0, T1 = F & Slab::HalfBack ? 0.5 * P.thick : P.thick;
			for (const double W : { 0.2, 0.5, 0.8 }) Spots.Add(Place.TransformPosition(Vec(P.at((I + S.oi + 0.5) * Cell, (J + S.oj + 0.5) * Cell, FMath::Lerp(T0, T1, W))) - Origin));
		}
}

/** A piece that comes to rest inside another: both are woken and pushed apart, a few times at most.  Whether it was. */
bool AVillageActor::PushApart(int32 I)
{
	// No reference into the list: what is woken here may join it.
	UVillageMeshComponent* C = Pieces[I].Part.Get();
	const std::shared_ptr<Slab> Mine = Pieces[I].Slab;
	const FVector Zero = Pieces[I].Origin;
	const double Kg = Pieces[I].Kg;
	if (!C || !Mine || Pieces[I].Apart >= 6 || Pieces[I].bUnderfoot) return false;
	TArray<FVector> Spots;
	const FBox Box = C->Bounds.GetBox();
	bool bAny = false;
	for (int32 K = 0; K < Pieces.Num(); ++K)
	{
		UVillageMeshComponent* O = Pieces[K].Part.Get();
		if (K == I || K == Held || Pieces[K].bUnderfoot || !O || !Pieces[K].Slab || Pieces[K].bTaken || !O->Bounds.GetBox().Intersect(Box)) continue;
		if (!Spots.Num()) SpotsOf(*Mine, C->GetComponentTransform(), Zero, Spots);
		const FTransform There = O->GetComponentTransform();
		int32 In = 0;
		FVector Mid = FVector::ZeroVector;
		for (const FVector& X : Spots) if (IsInside(*Pieces[K].Slab, Plain(There.InverseTransformPosition(X) + Pieces[K].Origin))) { ++In; Mid += X; }
		if (In < 6 && In * 25 < Spots.Num()) continue;
		// Away from the place where they meet, and a little up, the lighter one faster.
		const FBox Was = O->Bounds.GetBox();
		Freeze(K, false);
		WakeOn(Was);
		if (Pieces[I].Part.Get() != C) return true;                            // what woke may have taken the place of the oldest
		if (Pieces[K].Part.Get() != O) continue;
		Mid /= In;
		FVector Way = (C->GetCenterOfMass() - Mid).GetSafeNormal() - (O->GetCenterOfMass() - Mid).GetSafeNormal();
		if (!Way.Normalize()) Way = FVector::UpVector;
		const double Share = Pieces[K].Kg / FMath::Max(0.1, Pieces[K].Kg + Kg);
		C->SetPhysicsLinearVelocity(Way * (90.0 * Share) + FVector(0, 0, 25.0));
		O->SetPhysicsLinearVelocity(Way * (-90.0 * (1.0 - Share)));
		Pieces[K].Still = 0.0;
		bAny = true;
	}
	if (bAny) { ++Pieces[I].Apart; Pieces[I].Still = 0.0; }
	return bAny;
}

/** A piece that comes to rest inside a part that stands.  One that is knocked out of its wall is let through that wall for a moment,
    and a slow one may still be in the wall's thickness when the moment is over: it lies in the wall then.  It is set before the nearer
    face that is free and falls from there, a few times at most.  Whether it was. */
bool AVillageActor::PushOut(int32 I)
{
	UVillageMeshComponent* C = Pieces[I].Part.Get();
	if (!C || !Pieces[I].Slab || !World3.IsValid() || Pieces[I].Apart >= 6 || Pieces[I].bUnderfoot) return false;
	const FBox Box = C->Bounds.GetBox();
	TArray<FVector> Spots;
	for (int32 K = 0; K < (int32)World3->Parts.slabs.size(); ++K)
	{
		if (!Bodies[K] || !Bodies[K]->Bounds.GetBox().Intersect(Box)) continue;
		if (!Spots.Num()) SpotsOf(*Pieces[I].Slab, C->GetComponentTransform(), Pieces[I].Origin, Spots);
		int32 In = 0;
		for (const FVector& X : Spots) In += IsInside(World3->Parts.slabs[K], Plain(X));
		if (2 * In < Spots.Num()) continue;                   // a corner that reaches in is the physics' business
		const Panel& P = World3->ThePlan.panels[K];
		const FVector N = Vec(P.N).GetSafeNormal(), Mid = Box.GetCenter(), Half = Box.GetExtent();
		const double Deep = -(Plain(Mid) - P.origin).dot(P.N), Reach = FMath::Abs(N.X) * Half.X + FMath::Abs(N.Y) * Half.Y + FMath::Abs(N.Z) * Half.Z + 3.0;
		// By the nearer face; out of a floor or a roof upwards.
		FVector Ways[2] = { N * (Deep + Reach), N * -(P.thick - Deep + Reach) };
		if (FMath::Abs(N.Z) > 0.7 ? Ways[0].Z < 0.0 : Deep > 0.5 * P.thick) Swap(Ways[0], Ways[1]);
		FCollisionQueryParams Params(SCENE_QUERY_STAT(VillagePushOut), false);
		Params.AddIgnoredComponent(C);
		FCollisionObjectQueryParams Kinds;
		Kinds.AddObjectTypesToQuery(ECC_WorldStatic);
		Kinds.AddObjectTypesToQuery(ECC_WorldDynamic);
		for (const FVector& Way : Ways)
		{
			// Free of what stands: rubble that lies there is pushed apart as rubble is.
			TArray<FOverlapResult> There;
			GetWorld()->OverlapMultiByObjectType(There, Mid + Way + FVector(0.0, 0.0, 4.0), FQuat::Identity, Kinds, FCollisionShape::MakeBox(Half * 0.8), Params);
			if (There.ContainsByPredicate([](const FOverlapResult& O) { const UVillageBody* B = Cast<UVillageBody>(O.GetComponent()); return B && B->Panel != INDEX_NONE; })) continue;
			UE_LOG(LogVillage, Log, TEXT("A piece of %.1f kg came to rest with %d of its %d places inside %s: it is set before it."), Pieces[I].Kg, In, Spots.Num(), *Describe(Bodies[K].Get()));
			C->SetWorldLocation(C->GetComponentLocation() + Way + FVector(0.0, 0.0, 2.0), false, nullptr, ETeleportType::TeleportPhysics);
			C->SetPhysicsLinearVelocity(Way.GetSafeNormal() * 30.0);
			C->SetPhysicsAngularVelocityInDegrees(FVector::ZeroVector);
			++Pieces[I].Apart;
			Pieces[I].Still = Pieces[I].Rested = 0.0;
			return true;
		}
		return false;                                         // walled in on both sides: it stays
	}
	return false;
}

void AVillageActor::CountClipping(int32& Each, int32& Built) const
{
	Each = Built = -1;
	if (!World3.IsValid() || Running.IsValid()) return;
	Each = Built = 0;
	for (int32 A = 0; A < Pieces.Num(); ++A)
	{
		const UVillageMeshComponent* C = Pieces[A].Part.Get();
		if (!C || !Pieces[A].Slab || A == Held) continue;
		const Slab& S = *Pieces[A].Slab;
		const Panel& P = *S.panel;
		const FTransform Place = C->GetComponentTransform();
		const FBox Box = C->Bounds.GetBox();
		TArray<FVector> Spots;
		SpotsOf(S, Place, Pieces[A].Origin, Spots);
		bool bEach = false, bBuilt = false;
		for (int32 K = 0; K < Pieces.Num() && !bEach; ++K)
		{
			const UVillageMeshComponent* O = Pieces[K].Part.Get();
			if (K == A || !O || !Pieces[K].Slab || !O->Bounds.GetBox().Intersect(Box)) continue;
			const FTransform There = O->GetComponentTransform();
			int32 In = 0;
			for (const FVector& X : Spots) In += IsInside(*Pieces[K].Slab, Plain(There.InverseTransformPosition(X) + Pieces[K].Origin));
			if (!In) continue;
			bEach = true;
			const FPiece &P1 = Pieces[A], &P2 = Pieces[K];
			UE_LOG(LogVillage, Log, TEXT("A piece of %.1f kg (panel kind %d, born %.2f, %s%s) is with %d of its %d places in one of %.1f kg (kind %d, born %.2f, %s%s), at %s."), P1.Kg, (int32)P.kind, P1.Born, P1.bFrozen ? TEXT("still") : TEXT("loose"), P1.bThrough ? TEXT(", leaving its wall") : TEXT(""), In, Spots.Num(),
				P2.Kg, (int32)Pieces[K].Slab->panel->kind, P2.Born, P2.bFrozen ? TEXT("still") : TEXT("loose"), P2.bThrough ? TEXT(", leaving its wall") : TEXT(""), *C->Bounds.Origin.ToCompactString());
		}
		for (int32 K = 0; K < (int32)World3->Parts.slabs.size() && !bBuilt; ++K)      // the last body is the rim of the map
		{
			if (!Bodies[K] || !Bodies[K]->Bounds.GetBox().Intersect(Box)) continue;
			int32 In = 0;
			for (const FVector& X : Spots) In += IsInside(World3->Parts.slabs[K], Plain(X));
			if (!In) continue;
			bBuilt = true;
			UE_LOG(LogVillage, Log, TEXT("A piece of %.1f kg (kind %d, born %.2f, %s) is with %d of its %d places in panel %d (kind %d%s), at %s."), Pieces[A].Kg, (int32)P.kind, Pieces[A].Born,
				Pieces[A].bFrozen ? TEXT("still") : TEXT("loose"), In, Spots.Num(), K, (int32)World3->ThePlan.panels[K].kind, Pieces[A].Slab->panel == &World3->ThePlan.panels[K] ? TEXT(", its own") : TEXT(""), *C->Bounds.Origin.ToCompactString());
		}
		Each += bEach; Built += bBuilt;
	}
}

bool AVillageActor::FindPart(int32 KindOf, int32 Front, double Distance, FTransform& View, double MostAbove) const
{
	if (!World3.IsValid()) return false;
	const Plan& P = World3->ThePlan;
	double Best = 0.0;
	for (size_t K = 0; K < P.panels.size(); ++K)
	{
		const Panel& Q = P.panels[K];
		if ((int32)Q.kind != KindOf || Q.fixed || (Front >= 0 && Q.front != Front) || Q.width < (P.place == village::Place::Offices ? 40.0 : 60.0)) continue;      // a column is 48 cm wide
		// A place with much of the part around it and nothing in front of it.
		const Slab& S = World3->Parts.slabs[K];
		for (const double F : { 0.5, 0.3, 0.7 })
		{
			const double U = F * Q.width, V = Q.kind == Kind::Wall ? FMath::Min(140.0, 0.5 * Q.height) : 0.5 * Q.height;
			int32 Around = S.solid((int32)(U / Cell), (int32)(V / Cell));          // a rail is three cells high
			for (int32 J = -14; J <= 14; J += 4) for (int32 I = -14; I <= 14; I += 4) Around += S.solid((int32)(U / Cell) + I, (int32)(V / Cell) + J);
			const FVector Spot = Vec(Q.at(U, V)), Out = Vec(Q.N), Eye = Spot + Out * Distance;
			if (Around <= Best || Eye.Z < GroundAt(Eye) + 40.0 || (MostAbove > 0.0 && Eye.Z > GroundAt(Eye) + MostAbove)) continue;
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
	if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Part); C && C->Plant != INDEX_NONE) return TEXT("a tree");
	if (const UVillageMeshComponent* C = Cast<UVillageMeshComponent>(Part); C && C->Debris != INDEX_NONE) return FString::Printf(TEXT("a loose piece of %.0f kg"), Pieces.IsValidIndex(C->Debris) ? Pieces[C->Debris].Kg : 0.0);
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
		if (B.type == BuildingType::Office)
		{
			// One flight over the other, each from its own floor straight up to the next: a way for each.
			for (int32 From = 0; From < Treads.Num();)
			{
				const int32 Storey = (int32)((Treads[From]->origin.z - B.floor - 5.0) / B.storey);
				int32 To = From;
				while (To + 1 < Treads.Num() && (int32)((Treads[To + 1]->origin.z - B.floor - 5.0) / B.storey) == Storey) ++To;
				if (To - From >= 5)
				{
					const V3 Low = Treads[From]->at(0.5 * Treads[From]->width, 0.5 * Treads[From]->height), High = Treads[To]->at(0.5 * Treads[To]->width, 0.5 * Treads[To]->height), Way = Treads[From]->V;
					FWay& Flight = Out.AddDefaulted_GetRef();
					Flight.Name = FString::Printf(TEXT("stair %d, storey %d"), I, Storey);
					Flight.Points = { FVector(Low.x - 70.0 * Way.x, Low.y - 70.0 * Way.y, B.floor + Storey * B.storey), Vec(Low), Vec(High), Vec(High) + Vec(Way) * 90.0 };
				}
				From = To + 1;
			}
			continue;
		}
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
	const V2 In = B.right.side(), To = B.middle + B.right * (0.3 * B.width) + In * (0.4 * B.depth);
	V2 At = B.middle - B.right * (0.32 * B.width) - In * (0.22 * B.depth);
	if (B.type == BuildingType::Office)
	{
		// Between the columns of a frame, which stand every 4.8 m from the corner: the middle of the bay that the spot falls into.
		const auto Bay = [](double Along) { return 24.0 + 480.0 * (FMath::FloorToDouble(FMath::Max(0.0, Along - 24.0) / 480.0) + 0.5); };
		At = B.middle - B.right * (0.5 * B.width) - In * (0.5 * B.depth) + B.right * Bay(0.18 * B.width) + In * Bay(0.28 * B.depth);
	}
	return FTransform(FRotator(-7.0, FMath::RadiansToDegrees(FMath::Atan2(To.y - At.y, To.x - At.x)), 0.0), FVector(At.x, At.y, B.floor + 95.0 + B.storey * FMath::Clamp(Storey, 0, B.storeys - 1)));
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
