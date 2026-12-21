#include "SliceSimCore.h"
#include "SliceCrackNet.h"
#include "SliceFractureNet.h"
#include "SliceHash.h"
#include "Async/ParallelFor.h"
#include "HAL/PlatformTime.h"

namespace
{
	const double SawPlanes[6][2] = { { 0, 0 }, { 8, 82 }, { 68, 18 }, { -12, -42 }, { 30, 60 }, { -50, 10 } };   // tilt and turn

	FVector3d Norm(const FVector3d& A) { const double L = A.Length(); return L > 0.0 ? A / L : A; }
	double Rad(double Degrees) { return Degrees * UE_DOUBLE_PI / 180.0; }
	double Gap(double A, double B) { return FMath::Fmod(FMath::Fmod(B - A, 360.0) + 360.0, 360.0); }

	// A crack as a height over a plane: h(u) at whole voxels u along the plane, from the points [u, h] of the
	// crack on one side of the blow.  A crack that doubles back is cut short, and slopes stay under Steepest.
	TArray<float> Profile(const TArray<FVector2d>& Points, int32 Reach)
	{
		TArray<float> H;
		H.SetNumZeroed(Reach + 1);
		double U0 = 0.0, H0 = 0.0;
		int32 U = 0;
		for (const FVector2d& P : Points)
		{
			const double U1 = FMath::Max(P.X, U0 + FMath::Abs(P.Y - H0) / FSliceSim::Steepest);
			if (U1 <= U0) continue;
			for (; U <= FMath::Min((double)Reach, U1); ++U) H[U] = (float)(H0 + (P.Y - H0) * (U - U0) / (U1 - U0));
			U0 = U1;
			H0 = P.Y;
		}
		for (; U <= Reach; ++U) H[U] = (float)H0;
		return H;
	}

	// The two sides joined, with the corner at the point rounded off.
	TArray<float> ShapeOf(const TArray<FVector2d>& Ahead, const TArray<FVector2d>& Behind)
	{
		const int32 Reach = FSliceSim::Window;
		TArray<float> H;
		H.SetNumZeroed(2 * Reach + 1);
		const TArray<float> A = Profile(Ahead, Reach), B = Profile(Behind, Reach);
		for (int32 U = 0; U <= Reach; ++U) { H[Reach + U] = A[U]; H[Reach - U] = B[U]; }
		for (int32 K = 0; K < 4; ++K)
		{
			TArray<float> S = H;
			for (int32 I = 1; I < 2 * Reach; ++I) S[I] = (float)(0.25 * H[I - 1] + 0.5 * H[I] + 0.25 * H[I + 1]);
			H = MoveTemp(S);
		}
		return H;
	}
}

// ---- small things ----------------------------------------------------------------------------------------

FSliceRot FSliceRot::operator*(const FSliceRot& B) const
{
	FSliceRot P;
	for (int32 I = 0; I < 3; ++I)
		for (int32 J = 0; J < 3; ++J) P.R[I][J] = R[I][0] * B.R[0][J] + R[I][1] * B.R[1][J] + R[I][2] * B.R[2][J];
	return P;
}

FSliceRot FSliceRot::Rotation(const FVector3d& Axis, double Angle)
{
	const double X = Axis.X, Y = Axis.Y, Z = Axis.Z, C = FMath::Cos(Angle), S = FMath::Sin(Angle), T = 1.0 - C;
	FSliceRot M;
	M.R[0] = FVector3d(C + T * X * X, T * X * Y - S * Z, T * X * Z + S * Y);
	M.R[1] = FVector3d(T * X * Y + S * Z, C + T * Y * Y, T * Y * Z - S * X);
	M.R[2] = FVector3d(T * X * Z - S * Y, T * Y * Z + S * X, C + T * Z * Z);
	return M;
}

FSliceSurface FSliceSurface::Frame(const FVector3d& InN, const FVector3d& InT1, const FVector3d& Through)
{
	FSliceSurface G;
	G.N = InN;
	G.T1 = InT1;
	G.T2 = InT1.Cross(InN);
	G.D = InN.Dot(Through);
	return G;
}

double FSliceSurface::OffsetNearest(const FVector3d& P, double Vox) const
{
	const double U = N.Dot(P) - D;
	if (!HasData()) return U;
	const int32 X = FMath::Clamp((int32)FMath::FloorToDouble(T1.Dot(P) / Vox - U0), 0, W - 1);
	const int32 Y = FMath::Clamp((int32)FMath::FloorToDouble(T2.Dot(P) / Vox - V0), 0, H - 1);
	return U - Data[Y * W + X];
}

double FSliceSurface::HeightLinear(const FVector3d& P, double Vox) const
{
	const double A = FMath::Clamp(T1.Dot(P) / Vox - U0, 0.5, W - 0.5) - 0.5;
	const double B = FMath::Clamp(T2.Dot(P) / Vox - V0, 0.5, H - 0.5) - 0.5;
	const int32 X0 = (int32)A, Y0 = (int32)B, X1 = FMath::Min(X0 + 1, W - 1), Y1 = FMath::Min(Y0 + 1, H - 1);
	const double Fx = A - X0, Fy = B - Y0;
	return (Data[Y0 * W + X0] * (1 - Fx) + Data[Y0 * W + X1] * Fx) * (1 - Fy) + (Data[Y1 * W + X0] * (1 - Fx) + Data[Y1 * W + X1] * Fx) * Fy;
}

double FSliceSurface::ShapeAt(double U) const
{
	const int32 Reach = FSliceSim::Window;
	const double X = FMath::Clamp(U + Reach, 0.0, 2.0 * Reach - 1e-3);
	const int32 I = (int32)FMath::FloorToDouble(X);
	return Shape[I] * (1.0 - X + I) + Shape[I + 1] * (X - I);
}

// ---- the record ------------------------------------------------------------------------------------------

double FSliceSim::StoredDeep() const
{
	const double Relief = FMath::IsFinite(Block.Relief) ? FMath::Abs(Block.Relief) : 16.0;
	return (Block.bGrain ? 1.0 : StoneStored) * FMath::Min(Relief, ReliefCap * FMath::Max3(Block.Size.X, Block.Size.Y, Block.Size.Z));
}

void FSliceSim::OnGrid(const FSliceSurface& G, int32 U0, int32 V0, FSliceFractureNet::FArgs& A) const
{
	if (!Toughness.IsValid()) return;
	const FSliceToughness& T = *Toughness;
	const double Scale = VoxSize / T.Spacing;
	A.Grid = &T;
	A.GridAt = (G.N * G.D + G.T1 * ((U0 + 0.5) * VoxSize) + G.T2 * ((V0 + 0.5) * VoxSize) - T.Origin) / T.Spacing;
	A.GridU = G.T1 * Scale;
	A.GridV = G.T2 * Scale;
	A.GridN = G.N * Scale;
}

void FSliceSim::SetBlock(FSliceBlock&& InBlock)
{
	Block = MoveTemp(InBlock);
	Toughness.Reset();
	const double Big = FMath::Max3(Block.Size.X, Block.Size.Y, Block.Size.Z);
	HalfSize = FVector3d(Block.Size.X / Big, Block.Size.Y / Big, Block.Size.Z / Big);   // the longest side spans -1..1
	VoxSize = 2.0 / Big;
	GridPoints.Reset();
	for (int32 X = 0; X <= Grid; ++X)
		for (int32 Y = 0; Y <= Grid; ++Y)
			for (int32 Z = 0; Z <= Grid; ++Z)
				GridPoints.Add(FVector3d((2.0 * X / Grid - 1) * HalfSize.X, (2.0 * Y / Grid - 1) * HalfSize.Y, (2.0 * Z / Grid - 1) * HalfSize.Z));
	Reset();
}

bool FSliceSim::InPieceGeo(const TArray<TPair<int32, int32>>& Sides, const TArray<FSliceSurfaceRef>& Geo, const FVector3d& P) const
{
	// The newest surface first: a chip is cut out of its piece by its last one, which most points fail at once.
	for (int32 I = Sides.Num() - 1; I >= 0; --I)
	{
		const TPair<int32, int32>& S = Sides[I];
		const double Off = Geo[S.Key]->OffsetNearest(P, VoxSize);
		if (S.Value > 0 ? Off < 0.0 : Off >= 0.0) return false;
	}
	return true;
}

bool FSliceSim::InPiece(const TArray<TPair<int32, int32>>& Sides, const FVector3d& P) const
{
	return InPieceGeo(Sides, Laid.Geo, P);
}

// The pieces after every operation.  A surface splits one piece: the part on its first side keeps that piece's
// number and the other part gets the next free one.
const FSliceLayout& FSliceSim::Layout()
{
	if (bLaidOut) return Laid;
	FSliceLayout L;
	L.Pieces.AddDefaulted();
	auto Split = [&L](int32 Target, int32 K)
	{
		const FSlicePiece Base = L.Pieces[Target];
		FSlicePiece A, B;
		A.Id = Target;
		A.Sides = Base.Sides;
		A.Sides.Add(TPair<int32, int32>(K, -1));
		A.Path = Base.Path;
		B.Id = L.Pieces.Num();
		B.Sides = Base.Sides;
		B.Sides.Add(TPair<int32, int32>(K, 1));
		B.Path = Base.Path;
		L.Pieces[Target] = MoveTemp(A);
		L.Pieces.Add(MoveTemp(B));
		return L.Pieces.Num() - 1;
	};
	auto Part = [&L](int32 I, int32 O, int32 B) { L.Pieces[I].Path.Add(TPair<int32, int32>(O, B)); };
	for (int32 O = 0; O < Record.Num(); ++O)
	{
		FSliceOp& Op = *Record[O];
		const int32 At = Op.Target = FMath::Clamp(Op.Target, 0, L.Pieces.Num() - 1);
		if (Op.Tool == ESliceTool::Delete)
		{
			L.Pieces[At].bGone = true;   // its number stays taken, so the others keep theirs
			continue;
		}
		if (Op.Tool == ESliceTool::Saw)
		{
			if (!Op.Cut.IsValid())   // the plane moves between the piece's ends
			{
				const double Tilt = Rad(Op.Tilt), Turn = Rad(Op.Turn);
				const FVector3d N(FMath::Cos(Tilt) * FMath::Cos(Turn), FMath::Sin(Tilt), FMath::Cos(Tilt) * FMath::Sin(Turn));
				double Lo = 1e9, Hi = -1e9;
				for (const FVector3d& P : GridPoints)
				{
					if (!InPieceGeo(L.Pieces[At].Sides, L.Geo, P)) continue;
					const double V = N.Dot(P);
					Lo = FMath::Min(Lo, V);
					Hi = FMath::Max(Hi, V);
				}
				if (Lo > Hi) Lo = Hi = 0.0;
				Op.Cut = MakeShared<FSliceSurface, ESPMode::ThreadSafe>(FSliceSurface::Frame(N, Norm(N.Cross(FVector3d(0, 1, 0))), FVector3d::ZeroVector));
				Op.Cut->D = (Lo + Hi) / 2 + Op.Pos / 100.0 * 0.9 * (Hi - Lo) / 2;
			}
			L.Geo.Add(Op.Cut);
			const int32 Other = Split(At, L.Geo.Num() - 1);
			Part(At, O, 0);
			Part(Other, O, 1);
			continue;
		}
		if (Op.Tool == ESliceTool::Chip)   // a chip: the piece keeps its number and the chip gets the next one
		{
			L.Geo.Add(Op.Cracks[0]);
			const int32 Other = Split(At, L.Geo.Num() - 1);
			Part(At, O, 0);
			Part(Other, O, 1);
			if (Op.bOff) L.Pieces[Other].bGone = true;
			continue;
		}
		// A blow: its first crack runs through the point from one arm to another, and each further crack is one
		// more arm that splits the part it runs into.
		const int32 K = L.Geo.Num();
		TArray<int32> Ids = { At };
		for (const FSliceSurfaceRef& G : Op.Cracks) L.Geo.Add(G);
		Ids.Add(Split(At, K));
		for (int32 I = 1; I < Op.Cracks.Num(); ++I) Ids.Add(Split(Ids[FMath::Clamp(Op.Cracks[I]->Part, 0, Ids.Num() - 1)], K + I));
		for (int32 B = 0; B < Ids.Num(); ++B) Part(Ids[B], O, B);
	}
	for (int32 G = 0; G < GridPoints.Num(); ++G)
	{
		for (FSlicePiece& Piece : L.Pieces)
		{
			if (!InPieceGeo(Piece.Sides, L.Geo, GridPoints[G])) continue;
			++Piece.Count;
			break;
		}
	}
	Laid = MoveTemp(L);
	bLaidOut = true;
	return Laid;
}

TArray<int32> FSliceSim::Alive()
{
	TArray<int32> Out;
	for (const FSlicePiece& P : Layout().Pieces) if (!P.bGone) Out.Add(P.Id);
	return Out;
}

int32 FSliceSim::Room() { return RoomIn(Layout()); }

int32 FSliceSim::RoomIn(const FSliceLayout& L)
{
	int32 Left = 0;
	TSet<int32> Bounds;
	for (const FSlicePiece& P : L.Pieces)
	{
		if (P.bGone) continue;
		++Left;
		for (const TPair<int32, int32>& S : P.Sides) Bounds.Add(S.Key);
	}
	return FMath::Min(MaxSurfaces - Bounds.Num(), MaxPieces - Left);
}

int32 FSliceSim::BiggestPiece()
{
	int32 Best = -1;
	for (const FSlicePiece& P : Layout().Pieces)
	{
		if (!P.bGone && (Best < 0 || P.Count > Laid.Pieces[Best].Count)) Best = P.Id;
	}
	return FMath::Max(Best, 0);
}

void FSliceSim::Saw(int32 Target, double Tilt, double Turn, double Pos)
{
	const FSliceOpRef Op = MakeShared<FSliceOp, ESPMode::ThreadSafe>();
	Op->Tool = ESliceTool::Saw;
	Op->Target = Target >= 0 ? Target : BiggestPiece();
	Op->Tilt = Tilt;
	Op->Turn = Turn;
	Op->Pos = Pos;
	Commit(Op);
}

void FSliceSim::SawNext(int32 Target, double Pos)
{
	const double* Plane = SawPlanes[Record.Num() % 6];
	Saw(Target, Plane[0], Plane[1], Pos);
}

void FSliceSim::Delete(int32 Target)
{
	const FSliceOpRef Op = MakeShared<FSliceOp, ESPMode::ThreadSafe>();
	Op->Tool = ESliceTool::Delete;
	Op->Target = Target;
	Commit(Op);
}

bool FSliceSim::Undo()
{
	if (!Record.Num()) return false;
	Record.Pop();
	Changed();
	return true;
}

void FSliceSim::Reset()
{
	Record.Reset();
	Changed();
}

void FSliceSim::Commit(const FSliceOpRef& Op)
{
	Record.Add(Op);
	Changed();
}

// ---- geometry --------------------------------------------------------------------------------------------

const TArray<FVector3d>& FSliceSim::PointsIn(int32 PieceId)
{
	FSlicePiece& Piece = const_cast<FSlicePiece&>(Layout().Pieces[PieceId]);
	if (Piece.bHasPoints) return Piece.Points;
	TArray<FVector3d> Points;
	for (const FVector3d& P : GridPoints) if (InPiece(Piece.Sides, P)) Points.Add(P);
	if (Points.Num() < 200)
	{
		Piece.bFine = true;
		Points.Reset();
		for (int32 X = 0; X <= FineGrid; ++X)
			for (int32 Y = 0; Y <= FineGrid; ++Y)
				for (int32 Z = 0; Z <= FineGrid; ++Z)
				{
					const FVector3d P((2.0 * X / FineGrid - 1) * HalfSize.X, (2.0 * Y / FineGrid - 1) * HalfSize.Y, (2.0 * Z / FineGrid - 1) * HalfSize.Z);
					if (InPiece(Piece.Sides, P)) Points.Add(P);
				}
	}
	Piece.Points = MoveTemp(Points);
	Piece.bHasPoints = true;
	return Piece.Points;
}

int32 FSliceSim::VoxelIndex(const FVector3d& P) const
{
	auto At = [](double T, int32 N) { return FMath::Clamp((int32)FMath::FloorToDouble((T * 0.5 + 0.5) * N), 0, N - 1); };
	const int32 W = Block.Size.X, H = Block.Size.Y, D = Block.Size.Z;
	return 4 * ((At(P.Z / HalfSize.Z, D) * H + At(-P.Y / HalfSize.Y, H)) * W + At(P.X / HalfSize.X, W));
}

// Where the line from P along D runs through a piece: how far along it enters and leaves, and the axis of the
// block's face it enters through, or -1 for a broken or sawn face.  False when it misses the piece.
bool FSliceSim::Through(const FVector3d& P, const FVector3d& D, const TArray<TPair<int32, int32>>& Sides, FVector3d& Out) const
{
	double Enter = -1e9, Leave = 1e9;
	int32 Axis = -1;
	for (int32 A = 0; A < 3; ++A)
	{
		if (FMath::Abs(D[A]) < 1e-9)
		{
			if (FMath::Abs(P[A]) > HalfSize[A]) return false;
			continue;
		}
		const double One = (-HalfSize[A] - P[A]) / D[A], Two = (HalfSize[A] - P[A]) / D[A];
		if (FMath::Min(One, Two) > Enter) { Enter = FMath::Min(One, Two); Axis = A; }
		Leave = FMath::Min(Leave, FMath::Max(One, Two));
	}
	if (Leave <= Enter) return false;
	if (!Sides.Num()) { Out = FVector3d(Enter, Leave, Axis); return true; }
	const double Step = 3 * VoxSize, Skim = 0.25 * VoxSize;
	auto There = [&](double Z) { return InPiece(Sides, P + D * Z); };
	// Walk in from one end until the piece starts, then close in on the spot.
	auto Edge = [&](double From, double Way, double End, double& Result)
	{
		if (There(From + Way * Skim)) { Result = From; return true; }
		double Z = From + Way * Step;
		while ((End - Z) * Way > 0 && !There(Z)) Z += Way * Step;
		if ((End - Z) * Way <= 0) return false;
		double Outside = Z - Way * Step;
		for (int32 K = 0; K < 4; ++K)
		{
			const double M = (Outside + Z) / 2;
			if (There(M)) Z = M; else Outside = M;
		}
		Result = Z;
		return true;
	};
	double First, Final;
	if (!Edge(Enter, 1, Leave, First)) return false;
	if (!Edge(Leave, -1, First, Final)) return false;
	Out = FVector3d(First, Final, First == Enter ? Axis : -1);
	return true;
}

double FSliceSim::Within(const FSlicePiece& Piece, const FVector3d& P) const
{
	double Least = 1e9;
	for (const TPair<int32, int32>& S : Piece.Sides)
	{
		const FSliceSurface& G = *Laid.Geo[S.Key];
		const double W = S.Value * (G.N.Dot(P) - G.D), Hr = 0.5 * G.Range;
		Least = FMath::Min(Least, W >= Hr ? W : S.Value * G.Offset(P, VoxSize));   // past the heights no lookup is needed
	}
	return Least;
}

bool FSliceSim::Trace(const FSlicePiece& Piece, const FVector3d& Ro, const FVector3d& RdIn, FSliceHit& Out) const
{
	FVector3d Rd = RdIn;
	for (int32 A = 0; A < 3; ++A) if (Rd[A] == 0.0) Rd[A] = 1e-6;
	const FVector3d Inv(1.0 / Rd.X, 1.0 / Rd.Y, 1.0 / Rd.Z);
	FVector3d Lo, Hi;
	for (int32 A = 0; A < 3; ++A)
	{
		const double T0 = (-HalfSize[A] - Ro[A]) * Inv[A], T1 = (HalfSize[A] - Ro[A]) * Inv[A];
		Lo[A] = FMath::Min(T0, T1);
		Hi[A] = FMath::Max(T0, T1);
	}
	const double Enter = FMath::Max3(Lo.X, Lo.Y, Lo.Z), T1 = FMath::Min3(Hi.X, Hi.Y, Hi.Z);
	if (Enter >= T1 || T1 <= 0.0) return false;
	// Every piece's box is the whole block's, so close to a small piece the eye is inside it: the ray then
	// starts at the eye.  (cut.js keeps its camera outside the block and has no such case.)
	const bool bFromInside = Enter <= 0.0;
	const double T0 = FMath::Max(Enter, 0.0);
	FVector3d Fn = FVector3d::ZeroVector;   // the box face the ray enters through
	for (int32 A = 0; A < 3; ++A) if (Lo[A] >= T0) Fn[A] = -FMath::Sign(Rd[A]);

	// Along the ray the piece can only begin between Ts, where the ray has left every "surely outside" region,
	// and Te, where it is surely inside (or where it leaves the block, if that never happens).
	double Ts = T0, Tx = T1, Sa = T0, Sb = T1;
	for (const TPair<int32, int32>& S : Piece.Sides)
	{
		const FSliceSurface& G = *Laid.Geo[S.Key];
		const double Hr = 0.5 * G.Range, W0 = S.Value * (G.N.Dot(Ro) - G.D), Dw = S.Value * G.N.Dot(Rd);
		if (Dw > 0.0) { Ts = FMath::Max(Ts, (-Hr - W0) / Dw); Sa = FMath::Max(Sa, (Hr - W0) / Dw); }
		else if (Dw < 0.0) { Tx = FMath::Min(Tx, (-Hr - W0) / Dw); Sb = FMath::Min(Sb, (Hr - W0) / Dw); }
		else { if (W0 < -Hr) return false; if (W0 < Hr) Sb = -1.0; }
	}
	if (Ts >= Tx) return false;
	auto CutAt = [&](const FVector3d& P)
	{
		int32 Best = -1;
		double Least = 1e9;
		for (const TPair<int32, int32>& S : Piece.Sides)
		{
			const double A = FMath::Abs(Laid.Geo[S.Key]->Offset(P, VoxSize));
			if (A < Least) { Least = A; Best = S.Key; }
		}
		return Best;
	};
	auto Finish = [&](double T, int32 Cut)
	{
		Out.Piece = Piece.Id;
		Out.T = T;
		Out.Point = Ro + Rd * T;
		Out.Ray = RdIn.GetSafeNormal();
		if (Cut >= 0)
		{
			const TPair<int32, int32>* Side = Piece.Sides.FindByPredicate([Cut](const TPair<int32, int32>& S) { return S.Key == Cut; });
			Out.Inward = Laid.Geo[Cut]->N * (Side ? Side->Value : 1);
		}
		else
		{
			Out.Inward = -Fn;
		}
		return true;
	};
	const bool bCloses = Sa < Sb;
	const double Te = bCloses ? Sa : Tx;
	double T = Ts, Tp = Ts;
	for (int32 N = 0; N < 120; ++N)
	{
		const double M = Within(Piece, Ro + Rd * T);
		if (M > 0.0)
		{
			if (N == 0)
			{
				if (bFromInside && Ts <= T0) return false;   // the eye is inside the stone
				return Finish(Ts, Ts > T0 ? CutAt(Ro + Rd * Ts) : -1);
			}
			for (int32 K = 0; K < 7; ++K)
			{
				const double Tm = 0.5 * (Tp + T);
				if (Within(Piece, Ro + Rd * Tm) > 0.0) T = Tm; else Tp = Tm;
			}
			return Finish(T, CutAt(Ro + Rd * T));
		}
		if (T >= Te) break;
		Tp = T;
		T = FMath::Min(Te, T + FMath::Max(0.8 * VoxSize, -0.35 * M));
	}
	if (bCloses && !(bFromInside && Te <= T0)) return Finish(Te, Te > T0 ? CutAt(Ro + Rd * Te) : -1);
	return false;
}

// How one part of an operation moves when the block is opened: a rotation about a point, then a shift.  Without
// bTurn the parts only slide apart, further, so rough faces that would swing through each other stay clear.
void FSliceSim::Motion(const FSliceOp& Op, int32 O, int32 B, double Open, bool bTurn, FSliceRot& Rot, FVector3d& About, FVector3d& Shift) const
{
	const double Amount = Open / 60.0 * (Op.Tool == ESliceTool::Saw ? 1.0 : Op.Grow);
	const bool bFirst = O == 0;
	if (!bTurn)
	{
		Rot = FSliceRot();
		About = FVector3d::ZeroVector;
		if (Op.Tool == ESliceTool::Saw) Shift = Op.Cut->N * ((B ? 1.0 : -1.0) * 0.12 * Amount);
		else if (Op.Tool == ESliceTool::Chip) Shift = B ? -Op.Inward * (0.12 * Amount) : FVector3d::ZeroVector;
		else Shift = (Op.Away.IsValidIndex(B) ? Op.Away[B] : FVector3d::ZeroVector) * (0.2 * Amount);
		return;
	}
	if (Op.Tool == ESliceTool::Saw)   // the two sides of the first cut open like a book
	{
		const double S = B ? 1.0 : -1.0;
		const FSliceSurface& G = *Op.Cut;
		double Far = 1e9;
		for (const FVector3d& P : GridPoints) Far = FMath::Min(Far, P.Dot(G.T1));
		Rot = FSliceRot::Rotation(G.T2, bFirst ? Rad(S * Amount * 52.0) : 0.0);
		About = G.N * G.D + G.T1 * Far;
		Shift = G.N * (S * 0.05 * Amount);
		return;
	}
	if (Op.Tool == ESliceTool::Chip)   // the chip lifts off the face and turns a little; the rest stays
	{
		Rot = FSliceRot();
		About = Op.Point;
		Shift = FVector3d::ZeroVector;
		if (B)
		{
			const FSliceSurface& G = *Op.Cracks[0];
			Rot = FSliceRot::Rotation(G.T1, Rad(25.0 * Amount));
			Shift = -Op.Inward * (0.12 * Amount);
		}
		return;
	}
	// Pieces of a blow fall away from its axis, turning about the far end of it.
	const FVector3d R = Op.Away.IsValidIndex(B) ? Op.Away[B] : FVector3d::ZeroVector;
	Rot = FSliceRot::Rotation(Norm((-Op.Inward).Cross(R)), Rad((bFirst ? 21.0 : 13.0) * Amount));
	About = Op.Far;
	Shift = R * (0.07 * Amount);
}

void FSliceSim::PieceMotion(const FSlicePiece& Piece, double Open, FSliceRot& OutRot, FVector3d& OutMove, bool bTurn) const
{
	OutRot = FSliceRot();
	OutMove = FVector3d::ZeroVector;
	for (int32 I = Piece.Path.Num() - 1; I >= 0; --I)   // latest operation first
	{
		const TPair<int32, int32>& Step = Piece.Path[I];
		if (!Record.IsValidIndex(Step.Key)) continue;
		FSliceRot Rot;
		FVector3d About, Shift;
		Motion(*Record[Step.Key], Step.Key, Step.Value, Open, bTurn, Rot, About, Shift);
		OutMove = Rot.Apply(OutMove - About) + About + Shift;
		OutRot = Rot * OutRot;
	}
}

bool FSliceSim::MadeBy(const FSlicePiece& Piece, int32& OutOp, int32& OutPart) const
{
	if (!Piece.Path.Num() || !Record.IsValidIndex(Piece.Path.Last().Key)) return false;
	OutOp = Piece.Path.Last().Key;
	OutPart = Piece.Path.Last().Value;
	return true;
}

// ---- the hammer ------------------------------------------------------------------------------------------

// Turn the network's cracks into surfaces.  The two that run most nearly opposite each other share the first
// one.  Every further crack is one more surface that splits the part it runs into.
void FSliceSim::BuildCracks(FSliceOp& Op, const TArray<TArray<FVector2d>>& Paths, const FVector3d& E1, const FVector3d& E2) const
{
	struct FArm { const TArray<FVector2d>* Path; double Angle; };
	TArray<FArm> List;
	for (const TArray<FVector2d>& Path : Paths)   // the angle of a crack: towards its far half
	{
		double X = 0.0, Y = 0.0;
		for (int32 I = Path.Num() >> 1; I < Path.Num(); ++I) { X += Path[I].X; Y += Path[I].Y; }
		List.Add({ &Path, FMath::Fmod(FMath::Atan2(Y, X) * 180.0 / UE_DOUBLE_PI + 360.0, 360.0) });
	}
	auto Arm = [&](double Degrees) { return E1 * FMath::Cos(Rad(Degrees)) + E2 * FMath::Sin(Rad(Degrees)); };
	// The points of a crack over the plane with directions t (along) and n (across), given as angles.
	auto Over = [](const TArray<FVector2d>& Path, double T)
	{
		const double C = FMath::Cos(Rad(T)), S = FMath::Sin(Rad(T));
		TArray<FVector2d> Out;
		for (const FVector2d& P : Path) Out.Add(FVector2d(P.X * C + P.Y * S, P.Y * C - P.X * S));
		return Out;
	};
	auto Right = [](TArray<FVector2d> Points) { for (FVector2d& P : Points) P.Y = -P.Y; return Points; };   // heights count towards the side of mid

	int32 P0 = 0, P1 = 1;
	for (int32 I = 0; I < List.Num(); ++I)
		for (int32 J = I + 1; J < List.Num(); ++J)
			if (FMath::Abs(Gap(List[I].Angle, List[J].Angle) - 180) < FMath::Abs(Gap(List[P0].Angle, List[P1].Angle) - 180)) { P0 = I; P1 = J; }
	FArm I = List[P0], J = List[P1];
	if (Gap(I.Angle, J.Angle) > 180) Swap(I, J);
	const double Wide = Gap(I.Angle, J.Angle), Mid = I.Angle + Wide / 2, Along = Mid + 90;   // the plane runs from I to J
	FSliceSurface First = FSliceSurface::Frame(Arm(Mid), Arm(Along), Op.Point);
	TArray<FVector2d> Behind = Right(Over(*I.Path, Along));
	for (FVector2d& P : Behind) P.X = -P.X;
	First.Shape = ShapeOf(Right(Over(*J.Path, Along)), Behind);
	Op.Cracks.Reset();
	Op.Cracks.Add(MakeShared<FSliceSurface, ESPMode::ThreadSafe>(MoveTemp(First)));

	struct FPart { double From, Size; };
	TArray<FPart> Parts = { { J.Angle, 360 - Wide }, { I.Angle, Wide } };
	for (int32 K = 0; K < List.Num(); ++K)
	{
		if (K == P0 || K == P1) continue;
		const FArm& A = List[K];
		int32 Id = Parts.IndexOfByPredicate([&](const FPart& S) { return Gap(S.From, A.Angle) < S.Size; });
		if (Id < 0) Id = 0;
		const FPart S = Parts[Id];
		const double Before = Gap(S.From, A.Angle);
		// Behind the point this surface must stay out of the part it splits, so it bends into the rest there.
		const double Rest = 360 - S.Size, Centre = S.From + S.Size + Rest / 2, Back = A.Angle + 180;
		const double Off = Gap(Centre, Back + 180) - 180, Free = FMath::Max(0.0, Rest / 2 - 15);
		const double Lean = FMath::Clamp(Off, -Free, Free) - Off;
		const double Slope = FMath::Tan(Rad(FMath::Clamp(Lean, -60.0, 60.0)));
		FSliceSurface G = FSliceSurface::Frame(Arm(A.Angle + 90), Arm(A.Angle), Op.Point);
		G.Shape = ShapeOf(Over(*A.Path, A.Angle), { FVector2d(Window, -Slope * Window) });
		G.Part = Id;
		Op.Cracks.Add(MakeShared<FSliceSurface, ESPMode::ThreadSafe>(MoveTemp(G)));
		Parts[Id] = { S.From, Before };
		Parts.Add({ A.Angle, S.Size - Before });
	}
	Op.Away.Reset();
	for (const FPart& S : Parts) Op.Away.Add(Arm(S.From + S.Size / 2));
}

// The heights of one crack over its plane, in block units: the path the crack network drew and the break.
// Adds the fracture network's time to OutTimes.  Changes only G, so the cracks of a blow can run at once.  A face
// of more than PreviewPixels pixels (0 for no limit) is first worked out at half or quarter resolution, and G
// keeps what Refined needs to work it out in full.
void FSliceSim::BreakAlong(const FSliceOp& Op, FSliceSurface& G, const TArray<FVector3d>& Points, int64 Seed,
	const FSliceFractureNet* Net, double PolishSteps, int32 PreviewPixels, FSliceNetTimes& OutTimes, FString& OutNote) const
{
	double UMin = 1e18, UMax = -1e18, VMin = 1e18, VMax = -1e18;
	for (const FVector3d& P : Points)
	{
		const double U = P.Dot(G.T1) / VoxSize, V = P.Dot(G.T2) / VoxSize;
		UMin = FMath::Min(UMin, U); UMax = FMath::Max(UMax, U);
		VMin = FMath::Min(VMin, V); VMax = FMath::Max(VMax, V);
	}
	const int32 U0 = (int32)FMath::FloorToDouble(UMin) - Margin, V0 = (int32)FMath::FloorToDouble(VMin) - Margin;
	auto Size = [](double Most, int32 From) { return FMath::Min(Window, (int32)FMath::CeilToDouble((Most + Margin - From) / 4.0) * 4); };
	const int32 W = Size(UMax, U0), H = Size(VMax, V0);
	TArray<float> Data, Stored, Path;
	TArray<uint8> Color;
	Data.SetNumZeroed(W * H);
	Stored.SetNumZeroed(W * H);
	Color.SetNumZeroed(W * H * 4);
	Path.SetNumZeroed(W);
	const double Pu = Op.Point.Dot(G.T1), Pv = Op.Point.Dot(G.T2);
	for (int32 X = 0; X < W; ++X) Path[X] = (float)(G.ShapeAt(U0 + X + 0.5 - Pu / VoxSize) * VoxSize);
	const TArray<uint8>& Vox = Block.Voxels;
	for (int32 Y = 0; Y < H; ++Y)
	{
		for (int32 X = 0; X < W; ++X)
		{
			const double U = (U0 + X + 0.5) * VoxSize, V = (V0 + Y + 0.5) * VoxSize;
			const int32 K = Y * W + X;
			Data[K] = Path[X];
			const int32 I = VoxelIndex(G.N * (G.D + Data[K]) + G.T1 * U + G.T2 * V);
			Color[4 * K] = Vox[I]; Color[4 * K + 1] = Vox[I + 1]; Color[4 * K + 2] = Vox[I + 2]; Color[4 * K + 3] = 255;
			Stored[K] = (float)(Vox[I + 3] / 255.0 - 0.5);
		}
	}
	TArray<float> Predicted;
	TSharedPtr<FSliceSurface::FRefine, ESPMode::ThreadSafe> Later;
	if (Net && Net->Handles(Block.Name))
	{
		FSliceFractureNet::FArgs A;
		A.Color = Color.GetData();
		A.W = W;
		A.H = H;
		A.Material = Block.Name;
		A.Seed = Seed;
		A.U0 = U0;
		A.V0 = V0;
		A.Strike = FVector3d(Pu / VoxSize, Pv / VoxSize, Op.Power);
		A.Polish = (int32)PolishSteps;
		TArray<float> Lift;   // the slab follows the crack's path
		if (Toughness.IsValid())
		{
			OnGrid(G, U0, V0, A);
			Lift.SetNumUninitialized(W * H);
			for (int32 K = 0; K < W * H; ++K) Lift[K] = (float)(Data[K] / VoxSize);
			A.Lift = Lift.GetData();
		}
		while (PreviewPixels > 0 && A.Step < 4 && (int64)W * H / ((int64)A.Step * A.Step) > PreviewPixels) A.Step *= 2;
		FString Error;
		TArray<float> Slab;
		if (!Net->Predict(A, Predicted, OutTimes, Error, A.Step > 1 ? &Slab : nullptr)) { Predicted.Reset(); OutNote = Error; }
		else if (A.Step > 1)
		{
			Later = MakeShared<FSliceSurface::FRefine, ESPMode::ThreadSafe>();
			Later->Color = MoveTemp(Color);
			Later->Path = Path;
			Later->Slab = MoveTemp(Slab);
			Later->Material = A.Material;
			Later->Seed = Seed;
			Later->Strike = A.Strike;
			Later->Polish = A.Polish;
		}
	}
	const double Deep = StoredDeep();
	double Most = 0.0;
	for (int32 K = 0; K < Data.Num(); ++K)
	{
		Data[K] = (float)(Data[K] + (Predicted.Num() ? Predicted[K] * StonePredicted : Stored[K] * Deep) * VoxSize);
		Most = FMath::Max(Most, (double)FMath::Abs(Data[K]));
	}
	G.U0 = U0;
	G.V0 = V0;
	G.W = W;
	G.H = H;
	G.Data = MoveTemp(Data);
	G.Range = 2.02 * Most + 1e-6;
	G.Shape.Empty();
	G.Refine = Later;
}

bool FSliceSim::Refined(const FSliceSurface& G, const FSliceFractureNet& Net, TArray<float>& OutData, double& OutRange,
	FSliceNetTimes& OutTimes, FString& OutNote) const
{
	if (!G.Refine.IsValid()) { OutNote = TEXT("nothing to refine"); return false; }
	const FSliceSurface::FRefine& R = *G.Refine;
	FSliceFractureNet::FArgs A;
	A.Color = R.Color.GetData();
	A.W = G.W;
	A.H = G.H;
	A.Material = R.Material;
	A.Seed = R.Seed;
	A.U0 = G.U0;
	A.V0 = G.V0;
	A.Strike = R.Strike;
	A.Polish = R.Polish;
	A.Slab = R.Slab.Num() ? &R.Slab : nullptr;
	A.bBackground = true;
	TArray<float> Lift;
	if (!A.Slab && Toughness.IsValid())
	{
		OnGrid(G, G.U0, G.V0, A);
		Lift.SetNumUninitialized(G.W * G.H);
		for (int32 Y = 0; Y < G.H; ++Y)
			for (int32 X = 0; X < G.W; ++X) Lift[Y * G.W + X] = (float)(R.Path[X] / VoxSize);
		A.Lift = Lift.GetData();
	}
	TArray<float> Predicted;
	if (!Net.Predict(A, Predicted, OutTimes, OutNote)) return false;
	double Most = 0.0;
	OutData.SetNumUninitialized(G.W * G.H);
	for (int32 Y = 0; Y < G.H; ++Y)
	{
		for (int32 X = 0; X < G.W; ++X)   // as BreakAlong: the path, and the break on it
		{
			const int32 K = Y * G.W + X;
			OutData[K] = (float)(R.Path[X] + Predicted[K] * StonePredicted * VoxSize);
			Most = FMath::Max(Most, (double)FMath::Abs(OutData[K]));
		}
	}
	OutRange = 2.02 * Most + 1e-6;
	return true;
}

FSliceStrikeResult FSliceSim::Strike(int32 Target, const FVector3d& PointIn, const FVector3d& Into, const FVector3d& Ray, double Power,
	const FSliceCrackNet& Cracks, const FSliceFractureNet* Net, double PolishSteps, int32 PreviewPixels) const
{
	const double Start = FPlatformTime::Seconds();
	FSliceStrikeResult Result;
	const FSliceLayout& L = CachedLayout();
	const int32 Left = RoomIn(L);
	if (Left < 1)
	{
		Result.Message = TEXT("That is as many pieces as the sim keeps. Delete some, undo, or start over.");
		return Result;
	}
	if (!L.Pieces.IsValidIndex(Target) || L.Pieces[Target].bGone || !L.Pieces[Target].bHasPoints)
	{
		Result.Message = TEXT("That piece is not there.");
		return Result;
	}
	const FSlicePiece& Piece = L.Pieces[Target];
	const TArray<TPair<int32, int32>>& Sides = Piece.Sides;
	const TArray<FVector3d>& Points = Piece.Points;

	// A bump on a broken face can look at you while the face as a whole does not.  The hammer then bites as it comes.
	FVector3d Inward;
	double Share;
	if (Ray.Dot(Into) > 0.02) FSliceCrackNet::Drive(Ray, -Into, Inward, Share);
	else { Inward = Ray; Share = 1.0; }
	const FSliceOpRef OpRef = MakeShared<FSliceOp, ESPMode::ThreadSafe>();
	FSliceOp& Op = *OpRef;
	Op.Tool = ESliceTool::Hammer;
	Op.Target = Target;
	Op.Point = PointIn;
	Op.Inward = Inward;
	Op.Power = Power * Share;
	Op.Grow = 0.0;
	Op.Seed = (int64)FMath::FloorToDouble(SliceHash::Hash3(SliceHash::JsRound(PointIn.X * 500), SliceHash::JsRound(PointIn.Y * 500), SliceHash::JsRound(PointIn.Z * 500)) * 2147483647.0);
	Op.Depth = (PointIn - PointIn).Dot(Inward);
	for (const FVector3d& P : Points) Op.Depth = FMath::Max(Op.Depth, (P - PointIn).Dot(Inward));
	const FVector3d Lead = FMath::Abs(Inward.Y) < 0.9 ? FVector3d(0, 1, 0) : FVector3d(1, 0, 0);
	const FVector3d E1 = Norm(Lead - Inward * Lead.Dot(Inward)), E2 = Inward.Cross(E1);

	// Ask the network where the cracks go.  (E1, E2) are directions across the blow.  Each place of the network's
	// map is a line through the piece along the blow.  A hammer head is wide, so a blow close to an edge is first
	// moved Inset voxels in.
	auto Across = [&](const FVector3d& P, double U, double V) { return P + E1 * (U * VoxSize) + E2 * (V * VoxSize); };
	const double Thin = FMath::Min(3 * VoxSize, 0.1 * Op.Depth);
	auto Line = [&](double U, double V, FVector3d& Z) { return Through(Across(Op.Point, U, V), Op.Inward, Sides, Z) && Z.Y - Z.X > Thin; };
	auto Spin = [](int32 K, int32 N) { const double A = 2 * UE_DOUBLE_PI * K / N; return FVector2d(FMath::Cos(A), FMath::Sin(A)); };
	auto RoomAt = [&](double U, double V, double R)
	{
		for (int32 K = 0; K < 16; ++K)
		{
			const FVector2d C = Spin(K, 16);
			FVector3d Z;
			if (!Line(U + R * C.X, V + R * C.Y, Z)) return false;
		}
		return true;
	};
	bool bPlaced = false;
	for (const double R : { (double)Inset, Inset / 2.0, Inset / 4.0 })
	{
		for (double D = 0; D <= 2.5 * R && !bPlaced; D += 1)
		{
			for (int32 K = 0; K < (D > 0 ? 24 : 1); ++K)
			{
				const FVector2d C = Spin(K, 24);
				FVector3d Z;
				if (RoomAt(D * C.X, D * C.Y, R) && Line(D * C.X, D * C.Y, Z))
				{
					Op.Point = Across(Op.Point, D * C.X, D * C.Y) + Op.Inward * Z.X;
					bPlaced = true;
					break;
				}
			}
		}
		if (bPlaced) break;
	}
	const double Aimed = FPlatformTime::Seconds();
	const FVector2d At(Op.Point.Dot(E1) / VoxSize, Op.Point.Dot(E2) / VoxSize);
	FVector3d Middle;
	const bool bMiddle = Line(0, 0, Middle);
	Op.Far = Op.Point + Op.Inward * (bMiddle ? Middle.Y : Op.Depth);   // where the blow would come out

	FSliceCrackNet::FFeatureArgs Args;
	Args.Material = Block.Name;
	Args.Energy = Op.Power;
	Args.At = At;
	if (Block.bGrain) Args.Grain = FVector2d(FVector3d(1, 0, 0).Dot(E1), FVector3d(1, 0, 0).Dot(E2));
	Args.Seed = (int64)FMath::FloorToDouble(SliceHash::Hash3(SliceHash::JsRound(Inward.X * 50), SliceHash::JsRound(Inward.Y * 50), SliceHash::JsRound(Inward.Z * 50)) * 2147483647.0);
	Args.Inside = [&](double U, double V, FVector2d& Stretch)
	{
		FVector3d Z;
		if (!Line(U - At.X, V - At.Y, Z)) return false;
		Stretch = FVector2d(Z.X, Z.Y);
		return true;
	};
	Args.Color = [&](double U, double V, int32 K, const FVector2d& Stretch)
	{
		const FVector3d P = Across(Op.Point, U - At.X, V - At.Y) + Op.Inward * (Stretch.X + (K < 0 ? 0.0 : (K + 0.5) / FSliceCrackNet::Depths * (Stretch.Y - Stretch.X)));
		const int32 I = VoxelIndex(P);
		return FIntVector(Block.Voxels[I], Block.Voxels[I + 1], Block.Voxels[I + 2]);
	};
	const TArray<float> Features = Cracks.Features(Args);
	const double Featured = FPlatformTime::Seconds();
	const FSliceCrackNet::FPrediction Found = Cracks.Predict(Features);
	const double Drawn = FPlatformTime::Seconds();
	Result.Times = FString::Printf(TEXT("aim %.0f ms, crack features %.0f ms, crack network %.0f ms"),
		(Aimed - Start) * 1000.0, (Featured - Aimed) * 1000.0, (Drawn - Featured) * 1000.0);
	if (Found.Paths.Num() < 2)   // one crack alone does not take a piece apart, but the blow can still chip it
	{
		Result.Seconds = FPlatformTime::Seconds() - Start;
		if (Op.Power < 0.6)
		{
			Result.Message = Share < 0.8 ? TEXT("The hammer slipped and it held. Look at that spot more directly.") : TEXT("It held. Try hitting it harder.");
			return Result;
		}
		// The chip runs along the crack the network did find, if any, else the way the hammer slid.
		const FVector3d Face = Into.GetSafeNormal();
		FVector3d Lean = Ray - Face * Ray.Dot(Face);
		if (Found.Paths.Num() == 1 && Found.Paths[0].Num())
		{
			const TArray<FVector2d>& Path = Found.Paths[0];
			FVector2d Sum = FVector2d::ZeroVector;
			for (int32 I = Path.Num() >> 1; I < Path.Num(); ++I) Sum += Path[I];
			Sum = Sum.GetSafeNormal();
			Lean = (E1 * Sum.X + E2 * Sum.Y) * 0.8;
		}
		FString Note;
		FSliceNetTimes Spent;
		Result.Op = AnyChip(Target, PointIn, Face, Op.Power, ChipRadius * FMath::Sqrt(Op.Power), Lean, &Cracks, Net, PolishSteps, Spent, Note);
		Result.bBroke = Result.Op.IsValid();
		Result.Seconds = FPlatformTime::Seconds() - Start;
		Result.Times += FString::Printf(TEXT("; the chip: %s"), *Spent.ToString());
		Result.Message = Result.bBroke ? TEXT("It did not split, but a chip came off.") : TEXT("It held.");
		if (!Note.IsEmpty()) Result.Message += TEXT(" The fracture network did not run (") + Note + TEXT(").");
		return Result;
	}
	TArray<TArray<FVector2d>> Use = Found.Paths;
	Use.SetNum(FMath::Min(Use.Num(), FMath::Min(Left + 1, (int32)Arms)));
	BuildCracks(Op, Use, E1, E2);

	// The points each crack's window has to cover.  A further crack splits one side of the first, which is taken
	// along the path the network drew: its heights are being made at the same time.
	const int32 NumCracks = Op.Cracks.Num();
	TArray<TArray<FVector3d>> Ons;
	Ons.SetNum(NumCracks);
	{
		const FSliceSurface& G0 = *Op.Cracks[0];
		const double Pu0 = Op.Point.Dot(G0.T1) / VoxSize;
		for (int32 K = 0; K < NumCracks; ++K)
		{
			const FSliceSurface& G = *Op.Cracks[K];
			TArray<FVector3d>& On = Ons[K];
			if (K == 0) On = Points;
			else
			{
				for (const FVector3d& P : Points)
				{
					const double Off = G0.N.Dot(P) - G0.D - G0.ShapeAt(P.Dot(G0.T1) / VoxSize - Pu0) * VoxSize;
					if ((G.Part == 0 ? Off < 0.0 : Off >= 0.0) || G.Part > 1) On.Add(P);
				}
			}
			On.Add(Op.Point);
			On.Add(Op.Far);
		}
	}
	TArray<FString> Notes;
	TArray<FSliceNetTimes> Spent;
	Notes.SetNum(NumCracks);
	Spent.SetNum(NumCracks);
	const double Broke = FPlatformTime::Seconds();
	ParallelFor(NumCracks, [&](int32 K)
	{
		BreakAlong(Op, *Op.Cracks[K], Ons[K], (int64)(uint32)(Op.Seed + 977 * K), Net, PolishSteps, PreviewPixels, Spent[K], Notes[K]);
	});
	FString Note;
	FSliceNetTimes Total;
	for (int32 K = 0; K < NumCracks; ++K)
	{
		if (!Notes[K].IsEmpty()) Note = Notes[K];
		Total.Add(Spent[K]);
	}
	const int32 Parts = NumCracks + 1;
	Result.bBroke = true;
	Result.Op = OpRef;
	Result.Seconds = FPlatformTime::Seconds() - Start;
	Result.Times += FString::Printf(TEXT("; %d breaks at once in %.0f ms, together %s"), NumCracks, (FPlatformTime::Seconds() - Broke) * 1000.0, *Total.ToString());
	Result.Message = Parts == 2 ? FString(TEXT("It split in two.")) : FString::Printf(TEXT("%d cracks, %d pieces."), Parts, Parts);
	if (!Note.IsEmpty()) Result.Message += TEXT(" The fracture network did not run (") + Note + TEXT("), so the break keeps the stored relief.");
	return Result;
}

// ---- chips -------------------------------------------------------------------------------------------------

namespace
{
	FVector3d AlongFace(const FVector3d& Into, const FVector3d& Lean)
	{
		FVector3d L = Lean - Into * Lean.Dot(Into);
		if (L.Length() < 1e-6)
		{
			const FVector3d Lead = FMath::Abs(Into.Y) < 0.9 ? FVector3d(0, 1, 0) : FVector3d(1, 0, 0);
			L = Lead - Into * Lead.Dot(Into);
		}
		return Norm(L);
	}

	double Look(const TArray<float>& H, double A)
	{
		const int32 I = FMath::Clamp((int32)FMath::FloorToDouble(A), 0, H.Num() - 1);
		const double F = FMath::Clamp(A - I, 0.0, 1.0);
		return H[I] * (1.0 - F) + H[FMath::Min(H.Num() - 1, I + 1)] * F;
	}
}

double FSliceChipShape::Depth(double A, double Ext, int32 Side) const
{
	if (!bLearned) return BowlDepth * (1.0 - FMath::Square(A / Ext));
	const double Taper = FMath::Min(1.0, 4.0 * (1.0 - A / Ext));
	return Taper * (Side > 0 ? Look(CurveRight, A * ScaleRight) : Look(CurveLeft, A * ScaleLeft));
}

// A bowl under the point, stretched along the lean.  Used where the crack network finds no chip.
FSliceChipShape FSliceSim::Bowl(const FVector3d& Into, double Radius, const FVector3d& Lean) const
{
	const double Stretch = FMath::Min(1.0, (Lean - Into * Lean.Dot(Into)).Length());
	FSliceChipShape S;
	S.L = AlongFace(Into, Lean);
	S.Left = S.Right = Radius * (1.0 + 0.6 * Stretch);
	S.Wide = Radius * (1.0 - 0.2 * Stretch);
	S.BowlDepth = S.Most = ChipDepth * Radius;
	return S;
}

// A chip as the crack network sees it: the section along the chisel, u the way it slides and v into the piece,
// as in the chisel blows it learned from (scripts/train_cracks.py --edge).  Cracks that end near the face, or
// at least well short of the far side, bound the chip; their depth along u is its depth.
bool FSliceSim::LearnedChip(int32 Target, const FVector3d& Point, const FVector3d& Into, const FVector3d& Lean, double Power, double Radius,
	const FSliceCrackNet& Cracks, FSliceChipShape& Out) const
{
	if (!Cracks.IsLoaded()) return false;
	const TArray<TPair<int32, int32>>& Sides = Laid.Pieces[Target].Sides;
	const FVector3d L = AlongFace(Into, Lean), Edge = Into.Cross(L), Start = Point + Into * (2 * VoxSize);
	const FVector2d At(Start.Dot(L) / VoxSize, Start.Dot(Into) / VoxSize);
	auto Place = [&](double U, double V) { return Start + L * ((U - At.X) * VoxSize) + Into * ((V - At.Y) * VoxSize); };
	FSliceCrackNet::FFeatureArgs Args;
	Args.Material = Block.Name;
	Args.Energy = Power;
	Args.At = At;
	if (Block.bGrain) Args.Grain = FVector2d(L.X, Into.X);
	Args.Seed = (int64)FMath::FloorToDouble(SliceHash::Hash3(SliceHash::JsRound(Point.X * 70), SliceHash::JsRound(Point.Y * 70), SliceHash::JsRound(Point.Z * 70)) * 2147483647.0);
	Args.Inside = [&](double U, double V, FVector2d& Stretch) { Stretch = FVector2d(-ChiselEdge, ChiselEdge); return InPiece(Sides, Place(U, V)); };
	Args.Color = [&](double U, double V, int32 K, const FVector2d&)
	{
		const double Across = K < 0 ? 0.0 : -ChiselEdge + (K + 0.5) / FSliceCrackNet::Depths * 2 * ChiselEdge;
		const int32 I = VoxelIndex(Place(U, V) + Edge * (Across * VoxSize));
		return FIntVector(Block.Voxels[I], Block.Voxels[I + 1], Block.Voxels[I + 2]);
	};
	FVector3d Chord;
	const double Thick = Through(Point - Into * VoxSize, Into, Sides, Chord) ? (Chord.Y - Chord.X) / VoxSize : 0.0;
	const double Back = FMath::Max(ChipBack, FMath::Min(2.5 * Radius, 0.4 * Thick));   // a chip stays near the tool's size
	const FSliceCrackNet::FPrediction Found = Cracks.Predict(Cracks.Features(Args), ChipSliver);
	const TArray<FVector2d>* Right = nullptr;
	const TArray<FVector2d>* LeftPath = nullptr;
	for (const TArray<FVector2d>& P : Found.Paths)
	{
		if (P.Num() <= 2 || P.Last().Y >= Back) continue;   // it runs on towards the far side
		const TArray<FVector2d>*& Slot = P.Last().X > 0 ? Right : LeftPath;
		if (!Slot || FMath::Abs(P.Last().X) < FMath::Abs(Slot->Last().X)) Slot = &P;
	}
	if (!Right && !LeftPath) return false;
	auto Reach = [Radius](const TArray<FVector2d>& P) { return FMath::Min(3.0 * Radius, FMath::Max(4.0, FMath::Abs(P.Last().X))); };
	auto Curve = [&](const TArray<FVector2d>& P)
	{
		TArray<FVector2d> Points;
		for (const FVector2d& Q : P) Points.Add(FVector2d(FMath::Abs(Q.X), FMath::Max(0.0, Q.Y + 2.0)));
		return Profile(Points, (int32)FMath::CeilToDouble(Reach(P)) + 1);
	};
	const TArray<FVector2d>& One = Right ? *Right : *LeftPath;
	Out = FSliceChipShape();
	Out.bLearned = true;
	Out.L = L;
	Out.Right = Right ? Reach(*Right) : 0.35 * Reach(*LeftPath);
	Out.Left = LeftPath ? Reach(*LeftPath) : 0.35 * Reach(*Right);
	Out.CurveRight = Curve(Right ? *Right : One);
	Out.CurveLeft = Curve(LeftPath ? *LeftPath : One);
	Out.ScaleRight = Right ? 1.0 : Reach(One) / Out.Right;
	Out.ScaleLeft = LeftPath ? 1.0 : Reach(One) / Out.Left;
	Out.Wide = ChipWide * (Out.Left + Out.Right);
	Out.Most = 1.0;
	for (float V : Out.CurveRight) Out.Most = FMath::Max(Out.Most, (double)V);
	for (float V : Out.CurveLeft) Out.Most = FMath::Max(Out.Most, (double)V);
	return true;
}

// A flake under the point: the part of the piece above a surface whose plane is the struck face, with the normal
// out of the piece, so the chip is on its second side and the rest keeps the piece's number.  Its heights are the
// shape, roughened like any break.
FSliceOpRef FSliceSim::MakeChip(int32 Target, const FVector3d& Point, const FVector3d& Into, double Power, const FSliceChipShape& Shape,
	const FSliceFractureNet* Net, double PolishSteps, FSliceNetTimes& OutTimes, FString& OutNote) const
{
	FSliceSurface G = FSliceSurface::Frame(-Into, Shape.L, Point);
	const double Pu = Point.Dot(G.T1) / VoxSize, Pv = Point.Dot(G.T2) / VoxSize, Wc = FMath::Max(2.0, Shape.Wide);
	const int32 U0 = (int32)FMath::FloorToDouble(Pu - 1.5 * Shape.Left) - 4, V0 = (int32)FMath::FloorToDouble(Pv - 1.5 * Wc) - 4;
	const int32 W = FMath::Min(Window, (int32)FMath::CeilToDouble((1.5 * (Shape.Left + Shape.Right) + 8) / 4.0) * 4);
	const int32 H = FMath::Min(Window, (int32)FMath::CeilToDouble((3 * Wc + 8) / 4.0) * 4);
	TArray<float> Data, Stored;
	TArray<uint8> Color;
	Data.SetNumZeroed(W * H);
	Stored.SetNumZeroed(W * H);
	Color.SetNumZeroed(W * H * 4);
	const TArray<uint8>& Vox = Block.Voxels;
	for (int32 Y = 0; Y < H; ++Y)
	{
		for (int32 X = 0; X < W; ++X)
		{
			const double A = U0 + X + 0.5 - Pu, C = V0 + Y + 0.5 - Pv;
			const int32 Side = A >= 0 ? 1 : -1, K = Y * W + X;
			const double Ext = FMath::Max(1.0, Side > 0 ? Shape.Right : Shape.Left);
			const double R2 = FMath::Square(A / Ext) + FMath::Square(C / Wc), Across = Wc * FMath::Sqrt(FMath::Max(1e-6, 1.0 - FMath::Square(A / Ext)));
			// Inside the outline the depth of the crack, rounded off across; past it the surface climbs clear of the piece.
			Data[K] = (float)((R2 < 1.0 ? -Shape.Depth(FMath::Abs(A), Ext, Side) * (1.0 - FMath::Square(C / Across)) : 6.0 * Shape.Most * (R2 - 1.0)) * VoxSize);
			const int32 I = VoxelIndex(G.N * (G.D + Data[K]) + G.T1 * ((U0 + X + 0.5) * VoxSize) + G.T2 * ((V0 + Y + 0.5) * VoxSize));
			Color[4 * K] = Vox[I]; Color[4 * K + 1] = Vox[I + 1]; Color[4 * K + 2] = Vox[I + 2]; Color[4 * K + 3] = 255;
			Stored[K] = (float)(Vox[I + 3] / 255.0 - 0.5);
		}
	}
	TArray<float> Predicted;
	if (Net && Net->Handles(Block.Name))
	{
		FSliceFractureNet::FArgs Args;
		Args.Color = Color.GetData();
		Args.W = W;
		Args.H = H;
		Args.Material = Block.Name;
		Args.Seed = (int64)FMath::FloorToDouble(SliceHash::Hash3(SliceHash::JsRound(Point.X * 500), SliceHash::JsRound(Point.Y * 500), SliceHash::JsRound(Point.Z * 500)) * 2147483647.0);
		Args.U0 = U0;
		Args.V0 = V0;
		Args.Strike = FVector3d(Pu, Pv, Power);
		Args.Polish = (int32)PolishSteps;
		TArray<float> Lift;   // the slab follows the chip's shape
		if (Toughness.IsValid())
		{
			OnGrid(G, U0, V0, Args);
			Lift.SetNumUninitialized(W * H);
			for (int32 K = 0; K < W * H; ++K) Lift[K] = (float)(Data[K] / VoxSize);
			Args.Lift = Lift.GetData();
		}
		if (!Net->Predict(Args, Predicted, OutTimes, OutNote)) Predicted.Reset();
	}
	const double Deep = StoredDeep();
	double Most = 0.0;
	for (int32 K = 0; K < Data.Num(); ++K)
	{
		Data[K] = (float)(Data[K] + ChipRelief * (Predicted.Num() ? Predicted[K] * StonePredicted : Stored[K] * Deep) * VoxSize);
		Most = FMath::Max(Most, (double)FMath::Abs(Data[K]));
	}
	G.U0 = U0;
	G.V0 = V0;
	G.W = W;
	G.H = H;
	G.Data = MoveTemp(Data);
	G.Range = 2.02 * Most + 1e-6;

	// Only a chip that holds some of the piece is a chip.
	const TArray<TPair<int32, int32>>& Sides = Laid.Pieces[Target].Sides;
	const FSliceSurfaceRef Ref = MakeShared<FSliceSurface, ESPMode::ThreadSafe>(MoveTemp(G));
	const double Ext = FMath::Max(Shape.Left, Shape.Right);
	int32 Inside = 0;
	for (int32 I = -6; I <= 6; ++I)
		for (int32 J = -6; J <= 6; ++J)
			for (int32 K = 1; K <= 3; ++K)
			{
				const FVector3d P = Point + Ref->T1 * (I * Ext / 6 * VoxSize) + Ref->T2 * (J * Wc / 6 * VoxSize) + Into * (K * Shape.Most / 4 * VoxSize);
				if (InPiece(Sides, P) && Ref->OffsetNearest(P, VoxSize) >= 0.0) ++Inside;
			}
	if (Inside < 3) return nullptr;

	const FSliceOpRef Op = MakeShared<FSliceOp, ESPMode::ThreadSafe>();
	Op->Tool = ESliceTool::Chip;
	Op->Target = Target;
	Op->Point = Point;
	Op->Inward = Into;
	Op->Far = Point;
	Op->Power = Power;
	Op->Grow = 0.0;
	Op->Cracks.Add(Ref);
	Op->Away = { FVector3d::ZeroVector, -Into };
	return Op;
}

FSliceOpRef FSliceSim::AnyChip(int32 Target, const FVector3d& Point, const FVector3d& Into, double Power, double Radius, const FVector3d& Lean,
	const FSliceCrackNet* Cracks, const FSliceFractureNet* Net, double PolishSteps, FSliceNetTimes& OutTimes, FString& OutNote) const
{
	FSliceChipShape Learned;
	if (Cracks && LearnedChip(Target, Point, Into, Lean, Power, Radius, *Cracks, Learned))
	{
		if (FSliceOpRef Op = MakeChip(Target, Point, Into, Power, Learned, Net, PolishSteps, OutTimes, OutNote)) return Op;
	}
	return MakeChip(Target, Point, Into, Power, Bowl(Into, Radius, Lean), Net, PolishSteps, OutTimes, OutNote);
}

FSliceStrikeResult FSliceSim::Chisel(int32 Target, const FVector3d& Point, const FVector3d& Into, const FVector3d& Ray, double Power,
	const FSliceCrackNet* Cracks, const FSliceFractureNet* Net, double PolishSteps) const
{
	const double Start = FPlatformTime::Seconds();
	FSliceStrikeResult Result;
	const FSliceLayout& L = CachedLayout();
	if (!L.Pieces.IsValidIndex(Target) || L.Pieces[Target].bGone)
	{
		Result.Message = TEXT("That piece is not there.");
		return Result;
	}
	int32 LeftPieces = 0;
	for (const FSlicePiece& P : L.Pieces) LeftPieces += P.bGone ? 0 : 1;
	if (LeftPieces >= MaxPieces)
	{
		Result.Message = TEXT("That is as many pieces as the sim keeps. Delete some, undo, or start over.");
		return Result;
	}
	const FVector3d Inward = Into.GetSafeNormal();
	// The chisel pushes the flake the way it slides along the face.
	const FVector3d Push = (Ray - Inward * Ray.Dot(Inward)) * 2.0;
	FString Note;
	FSliceNetTimes Spent;
	Result.Op = AnyChip(Target, Point, Inward, Power, ChiselRadius * FMath::Sqrt(FMath::Max(0.25, Power)), Push, Cracks, Net, PolishSteps, Spent, Note);
	Result.bBroke = Result.Op.IsValid();
	Result.Seconds = FPlatformTime::Seconds() - Start;
	Result.Times = FString::Printf(TEXT("the chip in %.0f ms: %s"), Result.Seconds * 1000.0, *Spent.ToString());
	Result.Message = Result.bBroke ? TEXT("A chip came off.") : TEXT("Nothing came off there.");
	if (!Note.IsEmpty()) Result.Message += TEXT(" The fracture network did not run (") + Note + TEXT(").");
	return Result;
}
