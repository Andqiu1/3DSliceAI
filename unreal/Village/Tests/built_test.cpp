// What the person builds, struck until nothing of it stands: every stuff, a few shapes, every tool.
// Then powder at the front of every house of three villages: what is gone must have come off, and what is left must come to rest.
#include "VillageBreak.h"
#include "VillageGolem.h"
#include <cstdio>
#include <deque>
using namespace village;

int main()
{
	int bad = 0, walls = 0, blows = 0, never = 0;
	Joints joints;
	for (int s = 0; s < (int)Stock::Count; ++s)
		for (int shape = 0; shape < 5; ++shape)
			for (int tool = 0; tool < 3; ++tool)
			{
				Panel p;
				p.front = p.back = p.core = skinOf((Stock)s);
				p.U = { 1, 0, 0 };
				if (shape == 4) { p.kind = Kind::Floor; p.V = { 0, 1, 0 }; p.N = { 0, 0, 1 }; p.width = 120; p.height = 120; p.thick = 12; }
				else { p.kind = Kind::Wall; p.V = { 0, 0, 1 }; p.N = { 0, -1, 0 }; p.width = shape == 2 ? 28 : 120; p.height = 240; p.thick = shape == 2 ? 28 : 12; }
				if (shape == 1) p.openings.push_back({ 16, -1, 104, 208 });
				if (shape == 3) p.openings.push_back({ 28, 92, 92, 180 });
				p.salt = s * 31 + shape;
				auto now = std::make_shared<Slab>();
				now->make(p, joints);
				now->loose = true;
				Random r(hashOf(s * 100 + shape, tool));
				bool stands = true;
				int n = 0;
				++walls;
				for (; n < 80 && stands; ++n)
				{
					// At a part that is there.
					int c = 0;
					do c = r.pick(now->w * now->h); while (!(now->cell[c] & Slab::Solid));
					Outcome out;
					Structure all;
					const int before = now->solids;
					all.chip(*now, (c % now->w + now->oi + 0.5) * Cell, (c / now->w + now->oj + 0.5) * Cell, (Tool)tool, n % 2 ? 1.9 : 0.85, hashOf(s, shape, n), out, stands);
					++blows;
					if (!stands && out.pieces.empty()) { stands = true; continue; }       // too soft a blow
					int after = 0;
					for (const Piece& q : out.pieces) { int count = 0; for (const uint8_t k : q.slab->cell) count += (k & Slab::Solid) != 0; if (count != q.slab->solids) { ++bad; printf("BAD: a piece counts %d cells and has %d\n", q.slab->solids, count); } after += count; }
					if (after > before || after + 60 < before) { ++bad; printf("BAD: stuff %d shape %d: %d cells, then %d\n", s, shape, before, after); }
					if (!stands) break;
					now = out.pieces.back().slab;
					if (p.kind == Kind::Wall) { int foot = 0; for (int i = 0; i < now->w; ++i) foot += now->solid(i, -now->oj); if (foot < 3) { ++bad; printf("BAD: it stands on %d cells\n", foot); } }
				}
				never += stands;
			}
	int blasts = 0, none = 0, most = 0;
	for (int seed = 1; seed <= 3; ++seed)
	{
		Plan plan; plan.make(seed);
		Structure s; s.make(plan);
		int number = 0;
		for (const Building& b : plan.buildings)
		{
			static const double Radii[] = { 145, 190, 230, 330 };
			const double radius = Radii[number++ % 4];
			const V2 in = b.right.side();
			const V3 at{ b.door.x + in.x * 100 + b.right.x * 120, b.door.y + in.y * 100 + b.right.y * 120, b.floor + 70 };
			std::vector<int> before;
			for (const Slab& q : s.slabs) before.push_back(q.solids);
			Outcome out;
			s.blast(at, radius, hashOf(seed, number), 40, out);
			++blasts;
			none += !out.gone;
			most = std::max(most, (int)out.pieces.size());
			int lost = 0;
			for (size_t k = 0; k < s.slabs.size(); ++k)
			{
				int count = 0;
				for (const uint8_t c : s.slabs[k].cell) count += (c & Slab::Solid) != 0;
				if (count != s.slabs[k].solids) { ++bad; printf("BAD: panel %d counts %d cells and has %d\n", (int)k, s.slabs[k].solids, count); }
				lost += before[k] - count;
			}
			if (lost != out.gone) { ++bad; printf("BAD: %d cells are lost, %d came off\n", lost, out.gone); }
			if (out.pieces.size() > 40) { ++bad; printf("BAD: %d pieces\n", (int)out.pieces.size()); }
			std::vector<int> ask = s.neighbours(out.changed);
			int round = 0;
			for (; round < 40; ++round) { Outcome fall; s.settle(ask, fall); if (fall.pieces.empty() && !fall.gone) break; ask = s.neighbours(fall.changed); }
			if (round == 40) { ++bad; printf("BAD: village %d, house %d does not come to rest\n", seed, number - 1); }
		}
	}
	if (none) { ++bad; printf("BAD: %d blasts broke nothing\n", none); }
	printf("%d blasts, at most %d pieces\n", blasts, most);
	printf("%d built parts, %d blows, %d never fell\n%s\n", walls, blows, never, bad ? "BAD" : "good");
	return bad != 0;
}
