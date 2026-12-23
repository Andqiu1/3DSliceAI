#include "SliceKitActors.h"

#include "Engine/StaticMesh.h"
#include "Materials/MaterialInterface.h"
#include "UObject/ConstructorHelpers.h"

void SliceKit::GiveMaterials(AVillageActor* To)
{
	static ConstructorHelpers::FObjectFinder<UMaterialInterface> Skin(TEXT("/SliceKit/Village/M_Village")), Ground(TEXT("/SliceKit/Village/M_VillageGround")), Plant(TEXT("/SliceKit/Village/M_VillagePlant")),
		Tool(TEXT("/SliceKit/Village/M_VillageTool")), Crumb(TEXT("/SliceKit/Village/M_VillageCrumb")), Dust(TEXT("/SliceKit/Village/M_VillageDust"));
	static ConstructorHelpers::FObjectFinder<UStaticMesh> Cube(TEXT("/Engine/BasicShapes/Cube")), Plane(TEXT("/Engine/BasicShapes/Plane"));
	To->Material = Skin.Object;
	To->GroundMaterial = Ground.Object;
	To->PlantMaterial = Plant.Object;
	To->ToolMaterial = Tool.Object;
	To->CrumbMaterial = Crumb.Object;
	To->DustMaterial = Dust.Object;
	To->CrumbMesh = Cube.Object;
	To->DustMesh = Plane.Object;
}

ABreakableBlock::ABreakableBlock()
{
	static ConstructorHelpers::FObjectFinder<UMaterialInterface> Stone(TEXT("/SliceKit/SliceSim/M_SliceVolume"));
	VolumeMaterial = Stone.Object;
	bPrintStatus = false;
}

AEndlessGround::AEndlessGround()
{
	static ConstructorHelpers::FObjectFinder<UMaterialInterface> Tile(TEXT("/SliceKit/InfiniteTexture/M_InfiniteTextureTile"));
	TileMaterial = Tile.Object;
	Texture = TEXT("trail");
}

ABreakableVillage::ABreakableVillage()
{
	SliceKit::GiveMaterials(this);
	static ConstructorHelpers::FObjectFinder<UMaterialInterface> Paint(TEXT("/SliceKit/Village/M_GolemPaint")), Eyes(TEXT("/SliceKit/Village/M_GolemEyes"));
	GolemMaterial = Paint.Object;
	GolemEyeMaterial = Eyes.Object;
}
