#include "SliceBlockActor.h"
#include "SliceFractureNet.h"
#include "SliceHash.h"
#include "Async/Async.h"
#include "Components/DynamicMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Engine/Engine.h"
#include "Engine/VolumeTexture.h"
#include "IImageWrapperModule.h"
#include "ImageCore.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "PhysicsEngine/AggregateGeom.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "TextureResource.h"

ASliceBlockActor::ASliceBlockActor()
{
	PrimaryActorTick.bCanEverTick = true;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
}

ASliceBlockActor::~ASliceBlockActor() = default;

double ASliceBlockActor::Scale() const { return UnitsPerVoxel / Sim.Vox(); }

FVector ASliceBlockActor::GetBlockExtent() const
{
	return FVector(SliceMesher::ToUnreal(Sim.Half(), Scale()));
}

void ASliceBlockActor::Say(const FString& Message)
{
	Status = Message;
	UE_LOG(LogSliceSim, Log, TEXT("%s"), *Message);
	if (GEngine) GEngine->AddOnScreenDebugMessage(7301, 6.0f, FColor::White, Message);
	OnStatus.Broadcast(Message);
}

// ---- loading ---------------------------------------------------------------------------------------------

static bool ReadImage(const FString& Path, FImage& Out, FString& OutError)
{
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *Path)) { OutError = TEXT("cannot read ") + Path; return false; }
	IImageWrapperModule& Wrapper = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
	FImage Image;
	if (!Wrapper.DecompressImage(Bytes.GetData(), Bytes.Num(), Image)) { OutError = TEXT("cannot decode ") + Path; return false; }
	Image.CopyTo(Out, ERawImageFormat::BGRA8, Image.GammaSpace);   // the same gamma: the bytes stay as stored
	return true;
}

bool ASliceBlockActor::LoadBlock(const FString& Dir, FString& OutError)
{
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *(Dir / TEXT("index.json")))) { OutError = TEXT("no index.json in ") + Dir; return false; }
	TSharedPtr<FJsonObject> Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid()) { OutError = TEXT("index.json does not parse"); return false; }
	const TArray<TSharedPtr<FJsonValue>>* Blocks = nullptr;
	if (!Root->TryGetArrayField(TEXT("blocks"), Blocks)) { OutError = TEXT("index.json lists no blocks"); return false; }
	TSharedPtr<FJsonObject> B;
	for (const TSharedPtr<FJsonValue>& V : *Blocks)
	{
		const TSharedPtr<FJsonObject> O = V->AsObject();
		if (O.IsValid() && O->GetStringField(TEXT("name")) == BlockName) B = O;
	}
	if (!B.IsValid()) { OutError = TEXT("index.json has no block ") + BlockName; return false; }
	const TArray<TSharedPtr<FJsonValue>>& Size = B->GetArrayField(TEXT("size"));
	FSliceBlock Block;
	Block.Name = BlockName;
	Block.Label = B->GetStringField(TEXT("label"));
	Block.Size = FIntVector((int32)Size[0]->AsNumber(), (int32)Size[1]->AsNumber(), (int32)Size[2]->AsNumber());
	double Relief = 16.0;
	Block.Relief = B->TryGetNumberField(TEXT("relief"), Relief) ? Relief : 16.0;
	Block.bGrain = BlockName == TEXT("pine");
	const int32 Cols = (int32)B->GetNumberField(TEXT("cols"));
	const int32 W = Block.Size.X, H = Block.Size.Y, D = Block.Size.Z;
	FImage Color, Height;
	if (!ReadImage(Dir / B->GetStringField(TEXT("color")), Color, OutError) || !ReadImage(Dir / B->GetStringField(TEXT("height")), Height, OutError)) return false;
	if (Color.SizeX < Cols * W || Height.SizeX != Color.SizeX || Height.SizeY != Color.SizeY) { OutError = TEXT("an atlas does not match the size in index.json"); return false; }
	const uint8* C = Color.RawData.GetData();
	const uint8* Hb = Height.RawData.GetData();
	Block.Voxels.SetNumUninitialized((int64)W * H * D * 4);
	ParallelFor(D, [&](int32 K)
	{
		const int32 Sx = (K % Cols) * W, Sy = (K / Cols) * H;
		for (int32 Y = 0; Y < H; ++Y)
			for (int32 X = 0; X < W; ++X)
			{
				const int64 From = 4 * ((int64)(Sy + Y) * Color.SizeX + Sx + X), To = 4 * (((int64)K * H + Y) * W + X);
				Block.Voxels[To] = C[From + 2];        // BGRA to RGBA
				Block.Voxels[To + 1] = C[From + 1];
				Block.Voxels[To + 2] = C[From];
				Block.Voxels[To + 3] = Hb[From + 2];   // the height's red byte
			}
	});
	Sim.SetBlock(MoveTemp(Block));
	return true;
}

bool ASliceBlockActor::LoadAll(FString& OutError)
{
	const FString Dir = DataDirectory.IsEmpty() ? FPaths::ProjectDir() / TEXT("SliceData") : DataDirectory;
	if (!LoadBlock(Dir / TEXT("cut"), OutError)) return false;
	if (!Cracks.Load(Dir / TEXT("cracks"), OutError)) { OutError = TEXT("crack network: ") + OutError; return false; }
	Fracture.Reset();
	if (bUseFractureNetwork)
	{
		const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Net = MakeShared<FSliceFractureNet, ESPMode::ThreadSafe>();
		FString Error;
		if (Net->Load(Dir / TEXT("fracture"), Dir / TEXT("fracture") / TEXT("fracture.onnx"), Error)) Fracture = Net;
		else UE_LOG(LogSliceSim, Warning, TEXT("Fracture network not loaded (%s); breaks keep the stored relief."), *Error);
	}
	return true;
}

void ASliceBlockActor::MakeVolume()
{
	const FSliceBlock& B = Sim.GetBlock();
	Volume = UVolumeTexture::CreateTransient(B.Size.X, B.Size.Y, B.Size.Z, PF_B8G8R8A8, TEXT("SliceVolume"));
	Volume->SRGB = true;
	Volume->AddressMode = TA_Clamp;
	Volume->Filter = TF_Bilinear;
	FTexture2DMipMap& Mip = Volume->GetPlatformData()->Mips[0];
	uint8* Out = static_cast<uint8*>(Mip.BulkData.Lock(LOCK_READ_WRITE));
	const int64 N = (int64)B.Size.X * B.Size.Y * B.Size.Z;
	for (int64 I = 0; I < N; ++I)
	{
		Out[4 * I] = B.Voxels[4 * I + 2];
		Out[4 * I + 1] = B.Voxels[4 * I + 1];
		Out[4 * I + 2] = B.Voxels[4 * I];
		Out[4 * I + 3] = 255;
	}
	Mip.BulkData.Unlock();
	Volume->UpdateResource();
	if (VolumeMaterial)
	{
		Material = UMaterialInstanceDynamic::Create(VolumeMaterial, this);
		Material->SetTextureParameterValue(TEXT("Volume"), Volume);
		PickedMaterial = UMaterialInstanceDynamic::Create(VolumeMaterial, this);
		PickedMaterial->SetTextureParameterValue(TEXT("Volume"), Volume);
		PickedMaterial->SetScalarParameterValue(TEXT("Picked"), 1.0f);
	}
}

void ASliceBlockActor::BeginPlay()
{
	Super::BeginPlay();
	FString Error;
	if (!LoadAll(Error))
	{
		Say(TEXT("The sim did not load: ") + Error + TEXT(". Run scripts/export_unreal_sim.py for this project."));
		return;
	}
	MakeVolume();
	bReady = true;
	Remesh();
	Say(FString::Printf(TEXT("%s, %d x %d x %d voxels. Crack network %d parameters%s."), *Sim.GetBlock().Label, Sim.GetBlock().Size.X,
		Sim.GetBlock().Size.Y, Sim.GetBlock().Size.Z, Cracks.NumParams(),
		Fracture.IsValid() ? *FString::Printf(TEXT(", fracture network %d"), Fracture->NumParams()) : TEXT(", no fracture network")));
}

void ASliceBlockActor::EndPlay(const EEndPlayReason::Type Reason)
{
	if (PendingStrike.IsValid()) PendingStrike.Wait();   // the workers read the sim
	if (PendingMeshes.IsValid()) PendingMeshes.Wait();
	Super::EndPlay(Reason);
}

// ---- meshes ----------------------------------------------------------------------------------------------

FString ASliceBlockActor::KeyOf(const FSlicePiece& Piece) const
{
	FString Key;
	for (const TPair<int32, int32>& S : Piece.Sides) Key += FString::Printf(TEXT("%p%c"), Sim.CachedLayout().Geo[S.Key].Get(), S.Value > 0 ? '+' : '-');
	return Key;
}

void ASliceBlockActor::Remesh()
{
	if (PendingMeshes.IsValid()) { bRemesh = true; return; }   // again once these are in
	bRemesh = false;
	const FSliceLayout& L = Sim.Layout();
	TArray<int32> Build;
	PendingKeys.Reset();
	for (const FSlicePiece& P : L.Pieces)
	{
		if (P.bGone) continue;
		const FString Key = KeyOf(P);
		if (MeshKeys.IsValidIndex(P.Id) && MeshKeys[P.Id] == Key && Meshes.IsValidIndex(P.Id) && Meshes[P.Id]) continue;
		Sim.PointsIn(P.Id);
		Build.Add(P.Id);
		PendingKeys.Add(Key);
	}
	PlacePieces();
	if (!Build.Num()) return;
	const FSliceSim* S = &Sim;
	const double Units = Scale(), Cell = MeshCellVoxels;
	const int32 Most = MaxTrianglesPerPiece;
	PendingMeshes = Async(EAsyncExecution::ThreadPool, [S, Build, Units, Cell, Most]()
	{
		TArray<FSlicePieceMesh> Out;
		Out.SetNum(Build.Num());
		for (int32 I = 0; I < Build.Num(); ++I) SliceMesher::BuildPiece(*S, S->CachedLayout().Pieces[Build[I]], Units, Cell, Most, Out[I]);
		return Out;
	});
}

void ASliceBlockActor::PlacePieces()
{
	if (!bReady) return;
	const FSliceLayout& L = Sim.CachedLayout();
	const double S = Scale();
	for (int32 I = 0; I < Meshes.Num(); ++I)
	{
		UDynamicMeshComponent* M = Meshes[I];
		if (!M) continue;
		const bool bShow = L.Pieces.IsValidIndex(I) && !L.Pieces[I].bGone;
		M->SetVisibility(bShow);
		M->SetCollisionEnabled(bShow ? ECollisionEnabled::QueryOnly : ECollisionEnabled::NoCollision);
		if (!bShow) continue;
		FSliceRot R;
		FVector3d Move;
		Sim.PieceMotion(L.Pieces[I], Open, R, Move);
		// In Unreal's axes the rotation is P R P, P swapping y and z; FMatrix takes row vectors, so M[i][j] = Rue[j][i].
		const int32 Axis[3] = { 0, 2, 1 };
		FMatrix Mx = FMatrix::Identity;
		for (int32 A = 0; A < 3; ++A)
			for (int32 B = 0; B < 3; ++B) Mx.M[B][A] = R.R[Axis[A]][Axis[B]];
		Mx.SetOrigin(FVector(SliceMesher::ToUnreal(Move, S)));
		M->SetRelativeTransform(FTransform(Mx));
		M->SetMaterial(0, I == Highlight && PickedMaterial ? PickedMaterial.Get() : Material.Get());
	}
}

void ASliceBlockActor::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (!bReady) return;
	if (PendingStrike.IsValid() && PendingStrike.IsReady())
	{
		FSliceStrikeResult Result = PendingStrike.Consume();
		PendingStrike.Reset();
		if (Result.bBroke && Result.Op.IsValid())
		{
			Result.Op->Grow = 0.0;
			Sim.Commit(Result.Op);
			Growing = Result.Op;
			Remesh();
		}
		Say(Result.Message);
	}
	if (PendingMeshes.IsValid() && PendingMeshes.IsReady())
	{
		TArray<FSlicePieceMesh> Built = PendingMeshes.Consume();
		PendingMeshes.Reset();
		for (int32 I = 0; I < Built.Num(); ++I)
		{
			FSlicePieceMesh& Piece = Built[I];
			if (Piece.PieceId < 0) continue;
			if (Meshes.Num() <= Piece.PieceId) { Meshes.SetNum(Piece.PieceId + 1); MeshKeys.SetNum(Piece.PieceId + 1); }
			UDynamicMeshComponent* M = Meshes[Piece.PieceId];
			if (!M)
			{
				M = NewObject<UDynamicMeshComponent>(this, *FString::Printf(TEXT("Piece%d"), Piece.PieceId));
				M->SetupAttachment(RootComponent);
				M->SetTangentsType(EDynamicMeshComponentTangentsMode::NoTangents);
				M->RegisterComponent();
				Meshes[Piece.PieceId] = M;
			}
			M->SetMesh(MoveTemp(Piece.Mesh));
			if (Piece.Hull.Num() >= 4)
			{
				FKAggregateGeom Shapes;
				FKConvexElem Hull;
				Hull.VertexData = Piece.Hull;
				Hull.UpdateElemBox();
				Shapes.ConvexElems.Add(Hull);
				M->SetSimpleCollisionShapes(Shapes, true);
			}
			MeshKeys[Piece.PieceId] = PendingKeys.IsValidIndex(I) ? PendingKeys[I] : FString();
		}
		if (bRemesh) Remesh();
	}
	if (Growing.IsValid())
	{
		Growing->Grow = FMath::Min(1.0, Growing->Grow + DeltaSeconds / 0.6);
		if (Growing->Grow >= 1.0 && !PendingMeshes.IsValid())   // the layout is remade below: not while a build reads it
		{
			if (Growing->Tool == ESliceTool::Chip && !bKeepChips)   // the chip falls away
			{
				Growing->bOff = true;
				Sim.Refresh();
				Remesh();
			}
			Growing.Reset();
		}
	}
	PlacePieces();
}

// ---- tools -----------------------------------------------------------------------------------------------

// A piece still opening counts too: when a chip has fallen the layout is made again, which must not happen while a
// strike or a mesh build reads it on another thread.
bool ASliceBlockActor::IsBusy() const { return PendingStrike.IsValid() || PendingMeshes.IsValid() || Growing.IsValid(); }

bool ASliceBlockActor::PieceRay(const FSlicePiece& Piece, const FVector& Origin, const FVector& Direction, FSliceHit& Out) const
{
	const double S = Scale();
	const FTransform& T = GetActorTransform();
	const FVector3d Ro = SliceMesher::ToBlock(FVector3d(T.InverseTransformPosition(Origin)), S);
	const FVector3d Rd = SliceMesher::ToBlock(FVector3d(T.InverseTransformVector(Direction)), S);
	FSliceRot R;
	FVector3d Move;
	Sim.PieceMotion(Piece, Open, R, Move);
	const FSliceRot Back = R.Transposed();   // into the piece's own frame, where the sim works
	return Sim.Trace(Piece, Back.Apply(Ro - Move), Back.Apply(Rd.GetSafeNormal()), Out);
}

bool ASliceBlockActor::BestHit(const FVector& Origin, const FVector& Direction, FSliceHit& Out)
{
	const FSliceLayout& L = Sim.Layout();
	bool bAny = false;
	for (const FSlicePiece& P : L.Pieces)
	{
		FSliceHit H;
		if (P.bGone || !PieceRay(P, Origin, Direction, H)) continue;
		if (!bAny || H.T < Out.T) { Out = H; bAny = true; }
	}
	return bAny;
}

int32 ASliceBlockActor::PickPiece(FVector Origin, FVector Direction)
{
	if (!bReady) return -1;
	FSliceHit Hit;
	return BestHit(Origin, Direction, Hit) ? Hit.Piece : -1;
}

void ASliceBlockActor::SetHighlight(int32 Piece) { Highlight = Piece; }

bool ASliceBlockActor::UseTool(ESliceDemoTool Tool, FVector Origin, FVector Direction)
{
	if (!bReady) return false;
	if (IsBusy()) { Say(TEXT("Still working on the last one.")); return false; }
	FSliceHit Hit;
	if (!BestHit(Origin, Direction, Hit)) { Say(TEXT("That missed the block.")); return false; }
	switch (Tool)
	{
	case ESliceDemoTool::Delete:
		Sim.Delete(Hit.Piece);
		if (Highlight == Hit.Piece) Highlight = -1;
		Remesh();
		Say(FString::Printf(TEXT("Piece %d is gone. Z brings it back."), Hit.Piece));
		return true;
	case ESliceDemoTool::Saw:
		if (Sim.Room() < 1) { Say(TEXT("That is as many pieces as the sim keeps.")); return false; }
		Sim.SawNext(Hit.Piece);
		Remesh();
		Say(TEXT("Sawn."));
		return true;
	default:
		break;
	}
	if (!Cracks.IsLoaded()) { Say(TEXT("The crack network is not loaded.")); return false; }
	Sim.PointsIn(Hit.Piece);
	const FSliceSim* S = &Sim;
	const FSliceCrackNet* Net = &Cracks;
	const TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Break = Fracture;
	const double Strength = Power, Polish = PolishSteps;
	const bool bChisel = Tool == ESliceDemoTool::Chisel;
	PendingStrike = Async(EAsyncExecution::Thread, [S, Net, Break, Hit, Strength, Polish, bChisel]()
	{
		return bChisel ? S->Chisel(Hit.Piece, Hit.Point, Hit.Inward, Hit.Ray, Strength * 0.6, Net, Break.Get(), Polish)
			: S->Strike(Hit.Piece, Hit.Point, Hit.Inward, Hit.Ray, Strength, *Net, Break.Get(), Polish);
	});
	Say(bChisel ? TEXT("Chiselling...") : TEXT("Working out the cracks..."));
	return true;
}

void ASliceBlockActor::SawBiggest()
{
	if (!bReady || IsBusy()) return;
	Sim.SawNext(-1);
	Remesh();
}

void ASliceBlockActor::UndoLast()
{
	if (!bReady || IsBusy()) return;
	if (Sim.Undo()) { Growing.Reset(); Remesh(); Say(TEXT("Undone.")); }
}

void ASliceBlockActor::ResetBlock()
{
	if (!bReady || IsBusy()) return;
	Sim.Reset();
	Growing.Reset();
	Highlight = -1;
	Remesh();
	Say(TEXT("A new block."));
}

void ASliceBlockActor::SetOpen(double Amount) { Open = FMath::Clamp(Amount, 0.0, 100.0); }
