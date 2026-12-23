// The example level's player: how little it takes to walk about and break things.  Copy what is of use.
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Character.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/HUD.h"
#include "SliceKitExample.generated.h"

class UBreakerComponent;
class UCameraComponent;

UCLASS()
class SLICEKIT_API ASliceKitExampleCharacter : public ACharacter
{
	GENERATED_BODY()
public:
	ASliceKitExampleCharacter();
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Example") TObjectPtr<UCameraComponent> Eyes;
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Example") TObjectPtr<UBreakerComponent> Breaker;
	virtual void Tick(float DeltaTime) override;
private:
	void Burst();
};

UCLASS()
class SLICEKIT_API ASliceKitExampleHud : public AHUD
{
	GENERATED_BODY()
public:
	virtual void DrawHUD() override;
};

UCLASS()
class SLICEKIT_API ASliceKitExampleGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	ASliceKitExampleGameMode();
	virtual void BeginPlay() override;
};
