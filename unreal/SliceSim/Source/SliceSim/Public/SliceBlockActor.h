// A block of the sim in a level: loads the block and the networks from SliceData, keeps one dynamic mesh per
// piece, and cuts, strikes, chisels and deletes on request.  The networks run on a worker thread; the record
// changes on the game thread only.  With physics on, the pieces fall and knock into each other, each with a few
// convex parts for collision; with it off they hold still, and the open amount slides them apart.  A big break is
// first worked out at half or quarter resolution and shown at once; the full break follows in the background.
// A line traced over the block is scored into its voxels as a dark groove, and a blow on it tends to split along it.
#pragma once

#include "CoreMinimal.h"
#include "Async/Future.h"
#include "GameFramework/Actor.h"
#include "SliceCrackNet.h"
#include "SliceFractureNet.h"
#include "SliceMesher.h"
#include "SliceSimCore.h"
#include "SliceBlockActor.generated.h"

class FSliceFractureNet;
class UBoxComponent;
class UDynamicMeshComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UVolumeTexture;

UENUM(BlueprintType)
enum class ESliceDemoTool : uint8 { Hammer, Chisel, Saw, Delete, Pick, Trace };

/** The full breaks of one blow, worked out on a worker thread after its coarse ones were shown. */
struct FSliceRefined
{
	FSliceOpRef Op;
	TArray<FSliceSurfaceRef> Surfaces;
	TArray<TArray<float>> Data;
	TArray<double> Range;
	TArray<bool> bDone;
	FSliceNetTimes Times;
	double Seconds = 0.0;
	FString Note;
};

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FSliceStatusEvent, const FString&, Message);

UCLASS()
class SLICESIM_API ASliceBlockActor : public AActor
{
	GENERATED_BODY()

public:
	ASliceBlockActor();
	virtual ~ASliceBlockActor() override;

	/** marble, dark_rock or pine: a block of SliceData/cut/index.json. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") FString BlockName = TEXT("marble");
	/** Where export_unreal_sim.py put the data; empty for <Project>/SliceData, or else the plugin's own Data/SliceData. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") FString DataDirectory;
	/** A material with a volume texture parameter "Volume", sampled at (UV0.x, UV0.y, UV1.x). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") TObjectPtr<UMaterialInterface> VolumeMaterial;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.05")) double UnitsPerVoxel = 1.0;
	/** How tall the block stands, in Unreal units (centimetres): when play starts UnitsPerVoxel is set to give it.
	 * A person on foot is 175 tall.  0 keeps UnitsPerVoxel as it is. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0")) double BlockHeight = 180.0;
	/** Size of a cell of the grid a piece is meshed on, in voxels: 1 follows every height of a break, 2 is four times quicker. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.5")) double MeshCellVoxels = 2.0;
	/** The same for a statue.  It fills about a tenth of the block and its shape is what is looked at, so its
	 * cells are finer; the whole statue then takes about as long to mesh as the whole block. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.5")) double StatueMeshCellVoxels = 1.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") int32 MaxTrianglesPerPiece = 150000;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0.2", ClampMax = "3")) double Power = 1.5;
	/** How far the pieces stand apart without physics, as the browser's slider (0..100). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0", ClampMax = "100")) double Open = 100.0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bUseFractureNetwork = true;
	/** A chip the chisel knocks off deletes itself: with physics once it has fallen for ChipSeconds, without physics
	 * once it has come out of the face.  Off, chips stay where they land.  Undo brings a chip back with its cut. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bChipsDeleteThemselves = true;
	/** With physics, how many seconds a chip falls before it deletes itself. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0")) float ChipSeconds = 1.5f;
	/** Steps of the fracture network's polish; -1 for its own number, 0 for none (quicker on a slow CPU). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") int32 PolishSteps = -1;
	/** Gravity and collisions: the pieces fall and knock into each other.  Off, they hold still. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bPhysics = true;
	/** Convex parts per piece for its collision (each of at most 40 points): more follow a broken face more
	 * closely, so pieces lie on each other with smaller gaps; 1 is quickest. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "1", ClampMax = "16")) int32 CollisionParts = 10;
	/** With physics: the speed every split adds to its new pieces, away from the crack, in units a second.  Floor
	 * friction (0.7 by default) stops a piece pushed at 100 after about 7 units. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0")) float PushApart = 100.0f;
	/** A break with a face of more pixels than this is first worked out at half or quarter resolution (fewer than
	 * this many pixels) and meshed in cells twice as big, so its pieces show at once; the full break and fine meshes
	 * follow in the background.  0 works every break out in full before showing it. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0")) int32 PreviewPixels = 16384;
	/** Work the stone's toughness out once for the whole block when play starts (a second or two in the background),
	 * so a break reads its slab from it instead of hashing noise for it: much quicker, and the stone is the same
	 * stone wherever it is cut.  Breaks made before it is ready hash their own. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bToughnessGrid = true;
	/** Half the width of a scored line, in voxels. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "1", ClampMax = "8")) double ScoreHalfWidth = 3.0;
	/** How deep a scored line goes, in voxels, with a round bottom.  Tracing over a line again takes it this much deeper. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "1", ClampMax = "64")) double ScoreDepth = 12.0;
	/** A hammer blow that lands within this many voxels of a scored line is set on the line, as a point seats in a
	 * groove.  0 leaves every blow where it lands. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice", meta = (ClampMin = "0")) double ScoreSeatVoxels = 7.0;
	/** With physics, set the block down on whatever is under it when play starts. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bRestOnFloor = true;
	/** Start as the statue in place of the whole block, when the data folder holds one (see SetStatue).  A level
	 * can then have a block and a statue standing side by side. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bStartAsStatue = false;
	/** Print the status on screen.  The demo's menu shows it instead. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Slice") bool bPrintStatus = true;

	UPROPERTY(BlueprintAssignable, Category = "Slice") FSliceStatusEvent OnStatus;

	/** Use a tool where a ray in the world meets the block.  False when the ray misses.  While the last blow is still being worked
	 *  out it returns true and keeps the tool until that is in; only the latest is kept. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool UseTool(ESliceDemoTool Tool, FVector Origin, FVector Direction);
	/**
	 * Start from a statue in place of the whole block: the same stone, cut to the shape in the data folder's
	 * statue/statue.shape (scripts/art/make_statue_shape.py makes it from a mesh).  It is cut, struck and scored as
	 * the block is.  Starts again from the whole stone.  False when there is no such shape, or while a tool is
	 * still being worked out.
	 */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool SetStatue(bool bOn);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsStatue() const { return Sim.HasForm(); }
	/** Whether the data folder holds a statue to start from. */
	UFUNCTION(BlueprintPure, Category = "Slice") bool HasStatue() const { return bStatueFound; }
	/**
	 * Trace a line over the block by hand: BeginTrace, then TraceTo for each place the hand passes (a ray in the
	 * world, as for UseTool), then EndTrace, which scores the line into the stone.  The score is a groove in the
	 * block's voxels, dark and a little lower.  The networks are not told of it: they read dark stone as weak, so
	 * a hammer blow on the line tends to split along it.
	 */
	UFUNCTION(BlueprintCallable, Category = "Slice") void BeginTrace();
	/** False where the ray misses the block: the line breaks off there. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool TraceTo(FVector Origin, FVector Direction);
	/** False when the line was too short to score. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool EndTrace();
	UFUNCTION(BlueprintCallable, Category = "Slice") void CancelTrace();
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsTracing() const { return bTracing; }
	/** How many scored lines the block has. */
	UFUNCTION(BlueprintCallable, Category = "Slice") int32 NumScores() const;
	/** After a hammer blow near scored lines: the share of them (0..1) its cracks ran along, or -1 when there were
	 * none near the blow. */
	UFUNCTION(BlueprintPure, Category = "Slice") float GetLastFollowed() const { return LastFollowed; }
	/** The piece a ray meets first, or -1. */
	UFUNCTION(BlueprintCallable, Category = "Slice") int32 PickPiece(FVector Origin, FVector Direction);
	/** Where a ray meets the stone first: the place in the world, how far along the ray that is, and the piece.
	 * False when it misses. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool HitAt(FVector Origin, FVector Direction, FVector& OutPoint, double& OutDistance, int32& OutPiece);
	/** The end of the line being traced, in the world, and whether it runs on from the point before. */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool GetTraceEnd(FVector& OutPoint, bool& bOutJoined) const;
	UFUNCTION(BlueprintCallable, Category = "Slice") void SawBiggest();
	UFUNCTION(BlueprintCallable, Category = "Slice") void UndoLast();
	UFUNCTION(BlueprintCallable, Category = "Slice") void ResetBlock();
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetOpen(double Amount);
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetPhysics(bool bOn);
	/**
	 * Carry a piece about.  BeginDrag takes hold of the piece a ray meets (false when it meets none, or the
	 * pieces hold still); DragTo, called every frame, carries it towards where the ray points, as far along the
	 * ray as it was when taken hold of; EndDrag lets it go.  The piece is driven by its speed, so it pushes other
	 * pieces out of its way.  While it is held gravity does not pull on it, it is kept just clear of the ground,
	 * and the person passes through it.  Along is the speed of the one who carries it: the piece goes along.
	 */
	UFUNCTION(BlueprintCallable, Category = "Slice") bool BeginDrag(FVector Origin, FVector Direction);
	UFUNCTION(BlueprintCallable, Category = "Slice") void DragTo(FVector Origin, FVector Direction, FVector Along = FVector::ZeroVector);
	UFUNCTION(BlueprintCallable, Category = "Slice") void EndDrag();
	/** The piece being carried, or -1. */
	UFUNCTION(BlueprintPure, Category = "Slice") int32 GetDragged() const { return Dragged; }
	/** The piece under the mouse, drawn lighter. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetHighlight(int32 Piece);
	UFUNCTION(BlueprintPure, Category = "Slice") int32 GetHighlight() const { return Highlight; }
	/** The picked piece, drawn blue, which DeletePicked and SetFocus act on; -1 for none. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetPicked(int32 Piece);
	UFUNCTION(BlueprintPure, Category = "Slice") int32 GetPicked() const { return Picked; }
	UFUNCTION(BlueprintCallable, Category = "Slice") bool DeletePiece(int32 Piece);
	UFUNCTION(BlueprintCallable, Category = "Slice") bool DeletePicked() { return DeletePiece(Picked); }
	/** Show only this piece (and the pieces it breaks into), or every piece for -1. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void SetFocus(int32 Piece);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsFocused() const { return Focus.Num() > 0; }
	/** Where to look: the middle of the shown pieces when focused, else the block's place, and how big that is. */
	UFUNCTION(BlueprintCallable, Category = "Slice") FVector GetViewCenter(float& OutRadius) const;
	UFUNCTION(BlueprintCallable, Category = "Slice") int32 NumPieces();
	/** About how much of the block a piece is, 0..1. */
	UFUNCTION(BlueprintCallable, Category = "Slice") float PieceShare(int32 Piece);
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsBusy() const;
	/** Whether anything of this stone is being worked out in the background: a tool, meshes, a full break, or its
	 * toughness.  The demo holds other background work back for as long. */
	UFUNCTION(BlueprintPure, Category = "Slice") bool IsWorking() const;
	/** Whether the block's toughness has been worked out (bToughnessGrid), so breaks read their slabs from it. */
	UFUNCTION(BlueprintPure, Category = "Slice") bool HasToughness() const { return Sim.HasToughness(); }
	UFUNCTION(BlueprintPure, Category = "Slice") FString GetStatus() const { return Status; }
	/** Say something in the status, as the tools do: news of the game's own, such as a tool out of reach. */
	UFUNCTION(BlueprintCallable, Category = "Slice") void Tell(const FString& Message) { Say(Message); }
	UFUNCTION(BlueprintPure, Category = "Slice") FString GetBlockLabel() const { return Sim.GetBlock().Label; }
	UFUNCTION(BlueprintPure, Category = "Slice") FVector GetBlockExtent() const;
	/** Half the size of the stone as it starts: the block's, or the box around the statue (as tall as the block). */
	UFUNCTION(BlueprintPure, Category = "Slice") FVector GetStoneExtent() const;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaSeconds) override;

private:
	FSliceSim Sim;
	FSliceCrackNet Cracks;
	TSharedPtr<FSliceFractureNet, ESPMode::ThreadSafe> Fracture;
	UPROPERTY() TObjectPtr<UVolumeTexture> Volume;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> Material;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> HoverMaterial;
	UPROPERTY() TObjectPtr<UMaterialInstanceDynamic> PickedMaterial;
	UPROPERTY() TArray<TObjectPtr<UDynamicMeshComponent>> Meshes;   // by piece number
	UPROPERTY() TObjectPtr<UBoxComponent> Ground;
	TArray<FString> MeshKeys;
	FString Status;
	bool bReady = false;
	int32 Highlight = -1, Picked = -1;
	TSet<int32> Focus;

	TFuture<FSliceStrikeResult> PendingStrike;
	TFuture<TArray<FSlicePieceMesh>> PendingMeshes;
	TArray<FString> PendingKeys;
	bool bRemesh = false;
	FSliceOpRef Growing;
	// With physics: chips falling, and when each deletes itself (-1 until its piece is made).
	TArray<TPair<FSliceOpRef, double>> FallingChips;
	// With physics: the piece a new piece comes out of, where it starts, and the speed it starts with in the
	// block's own axes.  Both are read when its mesh arrives, from where that piece is by then.
	TMap<int32, int32> StartFrom;
	TMap<int32, FVector> Push;
	// What the last tool did, said once its pieces are made, with how long that took.
	FString PendingMessage;
	double ToolStart = 0.0, NetworkSeconds = 0.0, MeshStart = 0.0;
	// Blows whose breaks are still coarse, oldest first, and the one being worked out in full.
	TArray<FSliceOpRef> ToRefine;
	TFuture<FSliceRefined> PendingRefine;
	TFuture<TSharedPtr<const FSliceToughness, ESPMode::ThreadSafe>> PendingToughness;
	// What each frame costs on the game thread, logged now and then (log LogSliceSim Verbose).
	double PickMs = 0.0, PlaceMs = 0.0, TickMs = 0.0;
	int32 Frames = 0, Picks = 0;
	bool bRefining = false;   // the meshes being made are those of a refined break
	double ShownAt = 0.0;                                    // when the quick break was shown; the full one follows
	FString LastResult;       // what the last tool did, said again when its full break is in
	struct FQueuedTool { ESliceDemoTool Tool = ESliceDemoTool::Hammer; FVector Origin, Direction; double Power = 1.5; };
	TOptional<FQueuedTool> Queued;   // a click that came while the last one was still being worked out
	FSliceOpRef RefinedOp;    // the blow whose full break is being meshed
	// A line being traced, and one that is finished and waits for the last tool to be worked out.
	TArray<FSliceScorePoint> Tracing;
	TOptional<TArray<FSliceScorePoint>> ScoreWaiting;
	bool bTracing = false, bTraceBroken = false;
	int32 TracePiece = -1;
	// The piece being carried: how far along the ray it is held, and from the held point to the middle of its body.
	int32 Dragged = -1;
	double DragFar = 0.0;
	FVector DragHold = FVector::ZeroVector;
	bool bDragHeld = false;   // gravity is off it and the person passes through it: from the first DragTo
	// A piece that was let go with a person standing in it: it blocks them again once they are out of it.
	TWeakObjectPtr<UDynamicMeshComponent> Passing;
	void BlockPeopleAgain();
	float LastFollowed = -1.0f;
	bool ScoreNow(const TArray<FSliceScorePoint>& Line);
	bool bStatueFound = false;
	FString StatuePath() const;
	FString DataFolder() const;
	void StartAgain(int32 Statue, const FString& News);   // Statue: 1 to start as the statue, 0 as the block, -1 as it is
	void UpdateVolume(const FIntVector& Min, const FIntVector& Max);   // the voxels of a box, sent to the volume texture again

	bool LoadAll(FString& OutError);
	bool LoadBlock(const FString& Dir, FString& OutError);
	void MakeVolume();
	void Say(const FString& Message);
	void Remesh();
	void ApplyMeshes(TArray<FSlicePieceMesh>&& Built);
	void PlacePieces();
	void NoteNewPieces();
	void ForgetGonePieces();   // the picked, hovered and zoomed-in pieces that are no longer there
	void DropFallenChips();
	void ChipsWentOff();          // after chips were marked off: the layout, meshes and bodies without them
	void DropPiece(int32 Id);      // give up a piece's mesh and body
	void StartRefine();
	void ApplyRefine(FSliceRefined&& Done);
	void SetBody(UDynamicMeshComponent* M, bool bSimulate);
	void RestOnFloor();
	UDynamicMeshComponent* MeshOf(int32 Piece) const;
	FString KeyOf(const FSlicePiece& Piece) const;
	double Scale() const;   // Unreal units per block unit
	bool PieceRay(const FSlicePiece& Piece, const FVector& Origin, const FVector& Direction, FSliceHit& Out) const;
	FVector ToWorld(int32 Piece, const FVector3d& InBlock) const;   // a point of a piece, where that piece is now
	bool BestHit(const FVector& Origin, const FVector& Direction, FSliceHit& Out);
};
