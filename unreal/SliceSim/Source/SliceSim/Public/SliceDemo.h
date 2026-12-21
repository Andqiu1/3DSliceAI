// A small way to try the sim in Play: a camera that orbits the block and the browser demo's tools.
//   left click  use the tool          left drag  turn around the block     wheel  closer or further
//   H hammer   C chisel   S saw   X delete   Z undo   R new block   O open or close   1 2 3 how hard
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/PlayerController.h"
#include "SliceBlockActor.h"
#include "SliceDemo.generated.h"

class UCameraComponent;
class USpringArmComponent;

UCLASS()
class SLICESIM_API ASliceDemoPawn : public APawn
{
	GENERATED_BODY()
public:
	ASliceDemoPawn();
	UPROPERTY(VisibleAnywhere, Category = "Slice") TObjectPtr<USpringArmComponent> Arm;
	UPROPERTY(VisibleAnywhere, Category = "Slice") TObjectPtr<UCameraComponent> Camera;
};

UCLASS()
class SLICESIM_API ASliceDemoController : public APlayerController
{
	GENERATED_BODY()
public:
	ASliceDemoController();
	virtual void PlayerTick(float DeltaTime) override;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") ESliceDemoTool Tool = ESliceDemoTool::Hammer;

protected:
	virtual void BeginPlay() override;

private:
	TWeakObjectPtr<ASliceBlockActor> Block;
	FVector2D Down = FVector2D::ZeroVector, Last = FVector2D::ZeroVector;
	bool bDragging = false, bOpen = true;
	double Yaw = -35.0, Pitch = -25.0, Distance = 600.0;
	void Frame();
	ASliceBlockActor* FindBlock();
};

UCLASS()
class SLICESIM_API ASliceDemoGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	ASliceDemoGameMode();
};
