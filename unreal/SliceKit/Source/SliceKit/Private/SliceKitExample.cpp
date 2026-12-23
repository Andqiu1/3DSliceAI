#include "SliceKitExample.h"

#include "BreakerComponent.h"
#include "Camera/CameraComponent.h"
#include "Components/CapsuleComponent.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/PlayerController.h"
#include "InputCoreTypes.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "SliceKitCheck.h"
#include "SliceKitLibrary.h"

ASliceKitExampleCharacter::ASliceKitExampleCharacter()
{
	PrimaryActorTick.bCanEverTick = true;
	GetCapsuleComponent()->InitCapsuleSize(28.0f, 88.0f);
	Eyes = CreateDefaultSubobject<UCameraComponent>(TEXT("Eyes"));
	Eyes->SetupAttachment(GetCapsuleComponent());
	Eyes->SetRelativeLocation(FVector(0.0, 0.0, 76.0));
	Eyes->bUsePawnControlRotation = true;
	BaseEyeHeight = 76.0f;
	Breaker = CreateDefaultSubobject<UBreakerComponent>(TEXT("Breaker"));
	GetCharacterMovement()->MaxWalkSpeed = 330.0f;
	GetCharacterMovement()->MaxStepHeight = 42.0f;
}

void ASliceKitExampleCharacter::Tick(float DeltaTime)
{
	Super::Tick(DeltaTime);
	APlayerController* C = Cast<APlayerController>(GetController());
	if (!C) return;
	const auto Down = [C](const FKey& K) { return C->IsInputKeyDown(K) ? 1.0f : 0.0f; };
	const auto Now = [C](const FKey& K) { return C->WasInputKeyJustPressed(K); };

	const FRotator Way(0.0, C->GetControlRotation().Yaw, 0.0);
	AddMovementInput(Way.Vector(), Down(EKeys::W) - Down(EKeys::S));
	AddMovementInput(FRotationMatrix(Way).GetUnitAxis(EAxis::Y), Down(EKeys::D) - Down(EKeys::A));
	double X = 0.0, Y = 0.0;
	C->GetInputMouseDelta(X, Y);
	FRotator Turn = C->GetControlRotation();
	Turn.Yaw += 2.2 * X;
	Turn.Pitch = FMath::Clamp(FRotator::NormalizeAxis(Turn.Pitch) + 2.2 * Y, -88.0, 88.0);
	C->SetControlRotation(Turn);
	if (Now(EKeys::SpaceBar)) Jump();
	if (Now(EKeys::Escape)) C->ConsoleCommand(TEXT("quit"));

	const FKey Numbers[] = { EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four };
	for (int32 K = 0; K < 4; ++K)
		if (Now(Numbers[K]) && !Breaker->IsCarrying()) Breaker->Tool = (EVillageTool)K;
	if (Breaker->Tool == EVillageTool::Hands)
	{
		if (Now(EKeys::LeftMouseButton)) Breaker->UseHands();
		if (Now(EKeys::RightMouseButton)) Breaker->ThrowOrPush();
	}
	else if (C->IsInputKeyDown(EKeys::LeftMouseButton)) Breaker->Swing(1.0f);
	else if (C->IsInputKeyDown(EKeys::RightMouseButton)) Breaker->Swing(2.0f);
	if (Now(EKeys::F)) Burst();
}

/** An explosion half a metre before whatever one looks at. */
void ASliceKitExampleCharacter::Burst()
{
	const FVector From = Eyes->GetComponentLocation(), Way = GetControlRotation().Vector();
	FHitResult Hit;
	if (GetWorld()->LineTraceSingleByChannel(Hit, From, From + Way * 3000.0, ECC_Visibility, FCollisionQueryParams(SCENE_QUERY_STAT(ExampleBurst), false, this)))
		USliceKitLibrary::BreakAround(this, Hit.ImpactPoint - Way * 50.0, 220.0f, 2.5f, 10);
}

void ASliceKitExampleHud::DrawHUD()
{
	Super::DrawHUD();
	const ASliceKitExampleCharacter* Me = Cast<ASliceKitExampleCharacter>(GetOwningPawn());
	if (!Me || !Canvas) return;
	const float X = 0.5f * Canvas->ClipX, Y = 0.5f * Canvas->ClipY;
	DrawRect(FLinearColor(1, 1, 1, 0.8f), X - 8, Y - 1, 16, 2);
	DrawRect(FLinearColor(1, 1, 1, 0.8f), X - 1, Y - 8, 2, 16);
	const TCHAR* Names[] = { TEXT("Hammer"), TEXT("Pickaxe"), TEXT("Axe"), TEXT("Hands") };
	const TCHAR* Grips[] = { TEXT(""), TEXT("pick up"), TEXT("too heavy"), TEXT("open"), TEXT("shut"), TEXT("pull out"), TEXT("take off") };
	DrawText(FString::Printf(TEXT("%s    1 hammer, 2 pickaxe, 3 axe, 4 hands    left click: strike or take    right click: strike hard or throw    F: burst"), Names[(int32)Me->Breaker->Tool]), FLinearColor::White, 24, Canvas->ClipY - 40, GEngine->GetSmallFont());
	if (Me->Breaker->Tool == EVillageTool::Hands) DrawText(Grips[(int32)Me->Breaker->LookAt()], FLinearColor::White, X + 16, Y + 10, GEngine->GetSmallFont());
}

ASliceKitExampleGameMode::ASliceKitExampleGameMode()
{
	DefaultPawnClass = ASliceKitExampleCharacter::StaticClass();
	HUDClass = ASliceKitExampleHud::StaticClass();
}

void ASliceKitExampleGameMode::BeginPlay()
{
	Super::BeginPlay();
	if (FParse::Param(FCommandLine::Get(), TEXT("SliceKitCheck"))) GetWorld()->SpawnActor<ASliceKitCheck>();
}
