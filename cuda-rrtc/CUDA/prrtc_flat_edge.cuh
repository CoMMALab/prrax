// FLASK local paths for a fully actuated arm (Duong et al., "Ultrafast Sampling-based Kinodynamic
// Planning via Differential Flatness", T-RO 2026; checked against OMPL's MinimumEffortSteering at
// order 2). The flat output is the configuration, so a flat state is z = [q, qd] and the path of
// least int |qdd|^2 dt + rho T between two of them is a cubic per joint (the paper's eq. 25):
//     q(t) = q0 + v0 t + a2 t^2 + a3 t^3.
// An edge has a direction in time: the path from b to a is not the path from a to b reversed.
// Plain C++ as well as CUDA (no GPU types), so it can be tested on the host.
#pragma once
#include <math.h>
#ifndef __CUDACC__
#define __host__
#define __device__
#define __forceinline__ inline
#endif
#define FLAT_FN __host__ __device__ __forceinline__

namespace prrax_flat {

// Everything the cost of an edge depends on: |dq|^2, (v0 + v1) . dq, |v0|^2 + v0 . v1 + |v1|^2.
struct Terms { float d2, b, c; };

template <int D>
FLAT_FN Terms terms(const float* z0, const float* z1) {
    Terms e{0.f, 0.f, 0.f};
    for (int j = 0; j < D; ++j) {
        const float d = z1[j] - z0[j], u = z0[D + j], v = z1[D + j];
        e.d2 += d * d; e.b += (u + v) * d; e.c += u * u + u * v + v * v;
    }
    return e;
}

// Control effort + rho T of the best path lasting T (the paper's Example 4).
FLAT_FN float cost(const Terms& e, float T, float rho) {
    const float i = 1.f / T;
    return i * (4.f * e.c + i * (-12.f * e.b + i * 12.f * e.d2)) + rho * T;
}

// The duration T* of least cost: of the positive roots of the paper's eq. 28,
//     f(T) = rho T^4 - 4 c T^2 + 24 b T - 36 d2,
// those where f crosses upwards are the minima of the cost (there can be two: OMPL prices every
// crossing too). f is concave up to Ti = sqrt(2 c / (3 rho)) and convex after it, so Newton from 0
// climbs to the first one and Newton from an upper bound descends to the last one, both
// monotonically; a slope <= 0 on the way means that one does not exist.
FLAT_FN float best_time(const Terms& e, float rho) {
    const float Ti = sqrtf(2.f * e.c / (3.f * rho));
    float best = 0.f, best_cost = INFINITY;
    for (int side = 0; side < 2; ++side) {
        float T = 0.f;
        if (side) T = fmaxf(fmaxf(sqrtf(sqrtf(108.f * e.d2 / rho)), sqrtf(12.f * e.c / rho)),
                            cbrtf(72.f * fabsf(e.b) / rho));
        bool ok = false;
        for (int k = 0; k < 40; ++k) {
            const float f = ((rho * T * T - 4.f * e.c) * T + 24.f * e.b) * T - 36.f * e.d2;
            const float g = (4.f * rho * T * T - 8.f * e.c) * T + 24.f * e.b;
            if (!(g > 0.f)) break;
            const float s = f / g, U = T - s;
            if (side ? U < 0.f : U > Ti * 1.0001f) break;
            T = U;
            if (fabsf(s) <= 3e-7f * T) { ok = true; break; }
            ok = k == 39;
        }
        if (!ok || !(T > 0.f)) continue;
        const float c = cost(e, T, rho);
        if (c < best_cost) { best_cost = c; best = T; }
    }
    return best;   // 0: the states coincide at rest
}

struct Cubic { float q0, v0, a2, a3; };
FLAT_FN Cubic cubic(float q0, float v0, float q1, float v1, float T) {
    const float i = 1.f / T, m = (q1 - q0) * i;
    return {q0, v0, (3.f * m - 2.f * v0 - v1) * i, (v0 + v1 - 2.f * m) * i * i};
}
FLAT_FN float pos(const Cubic& c, float t) { return c.q0 + t * (c.v0 + t * (c.a2 + t * c.a3)); }
FLAT_FN float vel(const Cubic& c, float t) { return c.v0 + t * (2.f * c.a2 + t * 3.f * c.a3); }

template <int D>
FLAT_FN void state(const float* z0, const float* z1, float T, float t, float* z) {
    for (int j = 0; j < D; ++j) {
        const Cubic c = cubic(z0[j], z0[D + j], z1[j], z1[D + j], T);
        z[j] = pos(c, t);
        z[D + j] = vel(c, t);
    }
}

// Whether the path stays within the position, velocity and acceleration limits at every t: exact,
// from the extrema of the cubic, where OMPL and the paper test the samples.
template <int D>
FLAT_FN bool within_limits(const float* z0, const float* z1, float T, const float* lo, const float* hi,
                           const float* vmax, const float* amax) {
    if (!(T > 0.f)) return false;
    for (int j = 0; j < D; ++j) {
        const Cubic c = cubic(z0[j], z0[D + j], z1[j], z1[D + j], T);
        const float tol = 1e-4f, V = vmax[j] * (1.f + tol), A = amax[j] * (1.f + tol);
        const float L = lo[j] - tol, H = hi[j] + tol;
        if (!(fabsf(2.f * c.a2) <= A && fabsf(2.f * c.a2 + 6.f * c.a3 * T) <= A)) return false;   // linear in t
        if (!(fabsf(z0[D + j]) <= V && fabsf(z1[D + j]) <= V)) return false;
        if (!(z0[j] >= L && z0[j] <= H && z1[j] >= L && z1[j] <= H)) return false;
        const float a = 3.f * c.a3, h = c.a2;                        // qd = a t^2 + 2 h t + v0
        if (a != 0.f) {
            const float t = -h / a;
            if (t > 0.f && t < T && fabsf(vel(c, t)) > V) return false;
        }
        const float disc = h * h - a * c.v0;
        if (disc >= 0.f) {                                           // where qd = 0
            const float w = -(h + copysignf(sqrtf(disc), h));
            const float t[2] = {a != 0.f ? w / a : -1.f, w != 0.f ? c.v0 / w : -1.f};
            for (int k = 0; k < 2; ++k)
                if (t[k] > 0.f && t[k] < T) {
                    const float q = pos(c, t[k]);
                    if (q < L || q > H) return false;
                }
        }
    }
    return true;
}

// Upper bound of |qd(t)|: the largest control point of its Bezier form, split once (exact for a
// path from rest to rest).
template <int D>
FLAT_FN float peak_speed(const float* z0, const float* z1, float T) {
    float s[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < D; ++j) {
        const Cubic c = cubic(z0[j], z0[D + j], z1[j], z1[D + j], T);
        const float u = c.v0, m = c.v0 + T * c.a2, w = z1[D + j];
        const float l = 0.5f * (u + m), r = 0.5f * (m + w), k = 0.5f * (l + r);
        s[0] += u * u; s[1] += l * l; s[2] += k * k; s[3] += r * r; s[4] += w * w;
    }
    float p = 0.f;
    for (int k = 0; k < 5; ++k) p = fmaxf(p, s[k]);
    return sqrtf(p);
}

}  // namespace prrax_flat
