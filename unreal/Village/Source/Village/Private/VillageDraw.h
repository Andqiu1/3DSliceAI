// Small things that put triangles into a mesh, for what grows and for the tools.
#pragma once

#include "VillageBreak.h"

#include <algorithm>
#include <cmath>

namespace village::draw
{
	constexpr double Pi = 3.14159265358979323846;
	inline uint8_t byteOf(double v) { return (uint8_t)std::lround(std::min(1.0, std::max(0.0, v)) * 255); }
	inline double smoothstep(double a, double b, double x) { const double t = std::min(1.0, std::max(0.0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
	struct Color { double r, g, b; };

	/** Adds a triangle so that it is seen from the side its normal points to. */
	inline void face(Mesh& m, uint32_t a, uint32_t b, uint32_t c, V3 n)
	{
		const auto at = [&](uint32_t i) { const Vertex& v = m.vertices[i]; return V3{ v.x, v.y, v.z }; };
		const bool turn = (at(b) - at(a)).cross(at(c) - at(a)).dot(n) > 0;
		m.indices.push_back(a);
		m.indices.push_back(turn ? c : b);
		m.indices.push_back(turn ? b : c);
	}
	inline uint32_t put(Mesh& m, V3 p, V3 n, V3 a, V3 b, double s, double t, uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3)
	{
		Vertex v;
		v.x = (float)p.x; v.y = (float)p.y; v.z = (float)p.z;
		v.nx = (float)n.x; v.ny = (float)n.y; v.nz = (float)n.z;
		v.ax = (float)a.x; v.ay = (float)a.y; v.az = (float)a.z;
		v.bx = (float)b.x; v.by = (float)b.y; v.bz = (float)b.z;
		v.s = (float)s; v.t = (float)t;
		v.material = c0; v.light = c1; v.broken = c2; v.spare = c3;
		m.vertices.push_back(v);
		return (uint32_t)m.vertices.size() - 1;
	}

	/** Two triangles on which the plant material draws a tuft of grass (kind 0) or a twig with leaves (kind 2).  p: the middle of its foot. */
	inline void card(Mesh& m, V3 p, V3 wide, V3 tall, V3 n, V3 seen, Color c, double low, double top, int kind, int which)
	{
		const auto one = [&](double x, double y, double sway) { return put(m, p + wide * (x - 0.5) + tall * y, n, wide.unit(), tall.unit(), which + 0.001 + 0.998 * x, kind + y, byteOf(c.r), byteOf(c.g), byteOf(c.b), byteOf(sway)); };
		const uint32_t a = one(0, 0, low), b = one(1, 0, low), d = one(1, 1, top), e = one(0, 1, top);
		face(m, a, b, d, seen);
		face(m, a, d, e, seen);
	}
}
