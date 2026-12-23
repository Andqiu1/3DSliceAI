// Something built that breaks where it is struck: a wall, one of the village's houses, or whatever you put together from
// parts.  Put one in a level or spawn one, and strike it with the Breaker component or with Strike Along.
//
// It is built when play starts, on a worker thread, and stays where the actor stood then.  In the editor it shows plain
// boxes in its place.  Lengths are in centimetres; the actor's scale does not count.
#pragma once

#include "CoreMinimal.h"
#include "VillageActor.h"
#include "BreakableStructure.generated.h"

/** What a wall, roof or floor is made of.  Each looks its own way and breaks its own way: bricks along their joints, boards along
 *  their grain, roof tiles tile by tile. */
UENUM(BlueprintType)
enum class EBreakMaterial : uint8
{
	OldBrick, RedBrick, CutStone, ClayPlaster, GreyPlaster, ClayRoofTile, SlateRoofTile, Cobble,
	FloorPlanks, PaintedPlanks, Pine, RottenWood, Trail, Soil, DryGrass, Rock,
	MossyStone, MossyCutStone, FieldStone, GreyStone, MossyBrick, WhiteBrick
};

UENUM(BlueprintType)
enum class EBreakableShape : uint8
{
	/** Stands upright: width along X, height along Z, its front looks along -Y, its thickness goes back along +Y. */
	Wall,
	/** Lies flat: width along X, height along Y, its top looks up, its thickness goes down.  Turn it to make a slope. */
	Roof,
	/** Lies flat, as a roof does. */
	Floor,
	/** Stands upright as a wall does; a post, a rail, a lintel. */
	Beam,
	/** A wall of a fence: rails and boards that hold on to each other. */
	Fence,
};

/** A window or a doorway. */
USTRUCT(BlueprintType)
struct FBreakableOpening
{
	GENERATED_BODY()
	/** Its lower corner: how far along the width, and how high up. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") FVector2D At = FVector2D(120.0, 90.0);
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") FVector2D Size = FVector2D(100.0, 120.0);
};

/** One flat slab.  Parts that touch hold each other up; what is left without support falls. */
USTRUCT(BlueprintType)
struct FBreakablePart
{
	GENERATED_BODY()
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") EBreakableShape Shape = EBreakableShape::Wall;
	/** The corner that width and height are measured from, and how the part is turned, both as seen from the actor. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") FVector Corner = FVector::ZeroVector;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") FRotator Turn = FRotator::ZeroRotator;
	/** Width and height.  They are rounded to 4 cm, the size of the cells that everything breaks into. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") FVector2D Size = FVector2D(400.0, 280.0);
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ClampMin = "3", ClampMax = "80")) float Thickness = 36.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") EBreakMaterial Front = EBreakMaterial::OldBrick;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") EBreakMaterial Back = EBreakMaterial::OldBrick;
	/** What is behind the two faces, seen where it breaks: brick behind plaster, for example. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") EBreakMaterial Inside = EBreakMaterial::OldBrick;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") TArray<FBreakableOpening> Openings;
	/** For a gable: its upper edge as points (along the width, height) from one side to the other.  Empty: straight. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") TArray<FVector2D> UpperEdge;
	/** It stands on the ground along its lower edge (a wall) or lies on it (a floor), and so holds up the rest. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") bool bOnGround = true;
	/** Wood: its boards run along the width, not along the height. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable") bool bGrainAlongWidth = true;
	/** How damp it is at its foot, 0 to 1: moss grows there. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ClampMin = "0", ClampMax = "1")) float Moss = 0.0f;
	/** How far its upper edge has crumbled down in places, at most. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ClampMin = "0")) float Crumbled = 0.0f;
};

UENUM(BlueprintType)
enum class EBreakableForm : uint8 { Wall, House, Parts };

UENUM(BlueprintType)
enum class EBreakableHouse : uint8 { Cottage, House, LongHouse, Barn, Hall, Shed };

class UInstancedStaticMeshComponent;
class ABreakableStructure;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FBreakableReady, ABreakableStructure*, Structure);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(FBreakableStruck, FVector, At, EBreakMaterial, Material, float, Power);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(FBreakableLanded, FVector, At, EBreakMaterial, Material, float, Loudness);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FBreakableBroke, int32, NewPieces, FVector, At);

UCLASS(meta = (DisplayName = "Breakable Structure"))
class SLICEKIT_API ABreakableStructure : public AVillageActor
{
	GENERATED_BODY()
public:
	ABreakableStructure();

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true")) EBreakableForm Form = EBreakableForm::Wall;

	/** A single wall.  Its width runs along the actor's X, and the actor stands in the middle of its foot. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", EditCondition = "Form == EBreakableForm::Wall", EditConditionHides)) FVector2D WallSize = FVector2D(400.0, 280.0);
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", ClampMin = "3", ClampMax = "80", EditCondition = "Form == EBreakableForm::Wall", EditConditionHides)) float WallThickness = 36.0f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", EditCondition = "Form == EBreakableForm::Wall", EditConditionHides)) EBreakMaterial WallMaterial = EBreakMaterial::OldBrick;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (EditCondition = "Form == EBreakableForm::Wall", EditConditionHides)) TArray<FBreakableOpening> WallOpenings;

	/** One of the houses the village game builds, with rooms, floors, stairs, doors and a roof.  Its front looks along -Y and the
	 *  actor stands before the middle of it.  Another Variation gives another house of the kind. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", EditCondition = "Form == EBreakableForm::House", EditConditionHides)) EBreakableHouse House = EBreakableHouse::Cottage;
	/** 0 is well kept, 1 a ruin without a roof. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", ClampMin = "0", ClampMax = "1", EditCondition = "Form == EBreakableForm::House", EditConditionHides)) float Decay = 0.3f;

	/** Your own building, part by part. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", EditCondition = "Form == EBreakableForm::Parts", EditConditionHides, TitleProperty = "{Shape} {Front}")) TArray<FBreakablePart> Parts;
	/** The parts' backs look into a room: it is darker and dry there. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true", EditCondition = "Form == EBreakableForm::Parts", EditConditionHides)) bool bHasRooms = false;

	/** Tells two otherwise equal structures apart: their flaws, and how they crack.  The textures come from Seed; structures with the same Seed share them. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Breakable", meta = (ExposeOnSpawn = "true")) int32 Variation = 1;

	/** It stands and can be struck. */
	UPROPERTY(BlueprintAssignable, Category = "Breakable") FBreakableReady OnReady;
	/** A blow met something of it: for a sound.  Power 1 is a firm blow. */
	UPROPERTY(BlueprintAssignable, Category = "Breakable") FBreakableStruck OnStruck;
	/** Pieces came off, by a blow or because nothing held them up any more. */
	UPROPERTY(BlueprintAssignable, Category = "Breakable") FBreakableBroke OnBroke;
	/** A loose piece knocked against something: for a sound, 0 to 1. */
	UPROPERTY(BlueprintAssignable, Category = "Breakable") FBreakableLanded OnLanded;

	/** Builds it anew, whole, from the settings as they are now. */
	UFUNCTION(BlueprintCallable, Category = "Breakable") void Rebuild();
	UFUNCTION(BlueprintCallable, Category = "Breakable") void SetParts(const TArray<FBreakablePart>& NewParts);

	virtual void Tick(float DeltaTime) override;
	virtual void OnConstruction(const FTransform& Transform) override;

protected:
	virtual void BeginPlay() override;
	virtual TFunction<void(village::Plan&)> GetPlanner() const override;
	virtual void PiecesCameOff(int32 Num, const FVector& At) override;
	virtual void Placed() override;

private:
	/** The parts it is made of, where they lie in the world. */
	std::vector<village::Panel> MakePanels() const;
	void ReadSun();
	void Heard(const FVector& At, int32 Of, double Power);
	UPROPERTY() TObjectPtr<USceneComponent> Place;                                // the actor's own place; what is built stays in the axes of the world
	UPROPERTY(Transient) TObjectPtr<UInstancedStaticMeshComponent> Preview;      // plain boxes in the editor
	double SunClock = 0.0;
	FVector Sun = FVector::ZeroVector;
};
