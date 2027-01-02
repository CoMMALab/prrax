/**
 * pRRTC Main Planner Kernel with CUDA Graph Support.
 *
 * This kernel integrates all pRRTC components and supports repeated execution
 * via CUDA Graphs for minimal kernel launch overhead.
 *
 * Features:
 *   - Two-tree bidirectional planning (start and goal trees)
 *   - Parallel tree expansion
 *   - Dynamic tree balancing
 *   - CUDA Graph compatible for repeated calls
 *   - Batched planning support via JAX vmap
 */

#include "xla/ffi/api/ffi.h"
#include "prrtc_helpers.cuh"
#include "robot.cuh"      // GRiM: grim::robot::frame_poses (cricket2-traced FK)
#include "collision.cuh"  // GRiM: sphere/capsule/box/halfspace distances
#include <memory>
#include <unordered_map>
#include <vector>
#include "prrax_gen.cuh"  // prrax: baked sphere model (see jax/_grim_build.py)
#if !defined(PRRAX_GEN_VERSION) || PRRAX_GEN_VERSION < 2
#error "prrax_gen.cuh comes from an older prrax_header(): regenerate it from the collision context"
#endif
#include "prrtc_constraint.cuh"  // TSR constraints, projection, constrained extend
#include <float.h>
#include <algorithm>
#include <climits>
#include <math.h>

namespace ffi = xla::ffi;

// ============================================================================================
// Build-time configuration. Every #ifndef below can be overridden with -D at compile time.
// Shared-memory arrays and per-thread scratch are sized from these maxima, so raising them
// costs shared memory / registers for every launch.
// ============================================================================================
// Constants
#ifndef CONFIG_DIM_MAX
#define CONFIG_DIM_MAX 16
#endif

#ifndef TREE_MAX_NODES
#define TREE_MAX_NODES 1000000
#endif

// Threads per block: 32 * warps_per_problem (1, 2 or 4), chosen at launch; shared memory
// arrays are sized to this maximum.
#define PRRTC_BLOCK_THREADS_MAX 128
// Max constrained waypoints per edge (granularity); every one needs a thread (W <= blockDim.x).
#define PRRAX_W_MAX PRRTC_BLOCK_THREADS_MAX
static_assert(PRRAX_W_MAX <= PRRAX_CONS_W_MAX,
              "constrained_extend's per-waypoint buffer is smaller than PRRAX_W_MAX");
// Constrained gaps are also subdivided by the motion of the TSR's constrained point (m per check):
// a joint step under 1 / PRRAX_RESOLUTION rad can move the tip by centimetres past a thin wall.
#ifndef PRRAX_EE_STEP_M
#define PRRAX_EE_STEP_M 0.002f
#endif

// Block-wide argmin of (v, i), result in every thread: __shfl_down_sync within each warp, then
// the per-warp minima through shared memory. Strict <, so ties keep the lower thread's entry.
// Collective (every thread of the block, full warps).
__device__ __forceinline__ void prrax_block_argmin(float& v, int& i) {
    if (blockDim.x == 32) {  // one warp: shuffles only
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, off);
            const int oi = __shfl_xor_sync(0xffffffffu, i, off);
            if (ov < v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        return;
    }
    __shared__ float wv[PRRTC_BLOCK_THREADS_MAX / 32];
    __shared__ int wi[PRRTC_BLOCK_THREADS_MAX / 32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, v, off);
        const int oi = __shfl_down_sync(0xffffffffu, i, off);
        if (ov < v) {
            v = ov;
            i = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        wv[threadIdx.x >> 5] = v;
        wi[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    v = wv[0];
    i = wi[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w)
        if (wv[w] < v) {
            v = wv[w];
            i = wi[w];
        }
    __syncthreads();  // wv/wi are reused by the next call
}

// Dynamic-domain radius updates of tree node idx (lock-free: atomicCAS loop on the float's bits,
// since there is no atomic float multiply). FLT_MAX means "unbounded" (no failure seen yet).
// Shrink, after a failed extension: an unbounded radius becomes dd_radius, otherwise it shrinks by
// (1 - dd_alpha), never below dd_min_radius. Safe to call from any number of threads at once.
__device__ __forceinline__ void prrtc_radius_shrink_atomic(float* radii, int idx, float dd_alpha,
                                                           float dd_radius, float dd_min_radius) {
    int* radius_i = reinterpret_cast<int*>(&radii[idx]);
    int old_i = atomicAdd(radius_i, 0);
    while (true) {
        const float old_r = __int_as_float(old_i);
        const float new_r =
            (old_r == FLT_MAX) ? dd_radius : fmaxf(old_r * (1.0f - dd_alpha), dd_min_radius);
        const int desired_i = __float_as_int(new_r);
        const int prev_i = atomicCAS(radius_i, old_i, desired_i);
        if (prev_i == old_i) break;
        old_i = prev_i;
    }
}

// Grow, after a successful extension: a bounded radius grows by (1 + dd_alpha); an unbounded
// one stays unbounded.
__device__ __forceinline__ void prrtc_radius_grow_atomic(float* radii, int idx, float dd_alpha) {
    int* radius_i = reinterpret_cast<int*>(&radii[idx]);
    int old_i = atomicAdd(radius_i, 0);
    while (true) {
        const float old_r = __int_as_float(old_i);
        if (old_r == FLT_MAX) break;
        const float new_r = old_r * (1.0f + dd_alpha);
        const int desired_i = __float_as_int(new_r);
        const int prev_i = atomicCAS(radius_i, old_i, desired_i);
        if (prev_i == old_i) break;
        old_i = prev_i;
    }
}

// ---- CUDA-event timer of the planning launch (cross-implementation benchmark) ----
// Per host thread and device: concurrent callers and multi-GPU processes each time their own launch.
struct PrraxEvTimer {
    int dev = -1;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    bool recorded = false;
};
inline thread_local PrraxEvTimer prrax_ev_timer;
static inline void prrax_ev_begin(cudaStream_t st) {
    int dev = 0;
    cudaGetDevice(&dev);
    PrraxEvTimer& t = prrax_ev_timer;
    if (t.dev != dev) {
        if (t.ev0) {
            cudaEventDestroy(t.ev0);
            cudaEventDestroy(t.ev1);
        }  // created on the old device
        cudaEventCreate(&t.ev0);
        cudaEventCreate(&t.ev1);
        t.dev = dev;
    }
    cudaEventRecord(t.ev0, st);
}
static inline void prrax_ev_end(cudaStream_t st) {
    cudaEventRecord(prrax_ev_timer.ev1, st);
    prrax_ev_timer.recorded = true;
}
// Milliseconds of the calling thread's last planning launch (-1: none yet).
extern "C" __attribute__((visibility("default"))) float prrax_last_kernel_event_ms() {
    PrraxEvTimer& t = prrax_ev_timer;
    if (!t.recorded) return -1.f;
    cudaEventSynchronize(t.ev1);
    float ms = -1.f;
    cudaEventElapsedTime(&ms, t.ev0, t.ev1);
    return ms;
}
// Per-phase planner counters are not collected (kept so benchmark loaders resolve the symbol).
extern "C" __attribute__((visibility("default"))) int prrax_get_last_stats(
    unsigned long long* out) {
    (void)out;
    return 0;
}
// Device-wide nanosecond clock (PTX %globaltimer), comparable across blocks; used for the solve's
// start time and time limits.
__device__ __forceinline__ unsigned long long globaltimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// One problem's setup: roots of both trees (start in tree A, goals in tree B), their
// dynamic-domain radii, the counters, and the start time of the solve. Replaces the host's
// per-problem copies (pageable memcpys are synchronous).
__device__ void init_problem(const float* __restrict__ start_config,  // [dim]
                             const float* __restrict__ goal_configs,  // [num_goals, dim]
                             float* __restrict__ tree_a_configs,      // [dim, max_nodes]
                             float* __restrict__ tree_b_configs,      // [dim, max_nodes]
                             int* __restrict__ tree_a_parents,        // [max_nodes]
                             int* __restrict__ tree_b_parents,        // [max_nodes]
                             float* __restrict__ tree_a_radii, float* __restrict__ tree_b_radii,
                             int* __restrict__ tree_sizes,              // [2]
                             int* __restrict__ completed,               // [2]
                             int* __restrict__ iter_count,              // [1]
                             int* __restrict__ connection_info,         // [3]
                             int* __restrict__ solved,                  // [1]
                             unsigned long long* __restrict__ t_start,  // [1]
                             int num_goals, int dim, int max_nodes) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        *t_start = globaltimer_ns();
        for (int d = 0; d < dim; d++) tree_a_configs[d * max_nodes] = start_config[d];
        tree_a_parents[0] = 0;
        tree_a_radii[0] = FLT_MAX;
        tree_sizes[0] = completed[0] = 1;
        tree_sizes[1] = completed[1] = num_goals;
        *iter_count = 0;
        connection_info[0] = connection_info[1] = connection_info[2] = -1;
        *solved = 0;
    }
    for (int g = tid; g < num_goals; g += blockDim.x) {
        for (int d = 0; d < dim; d++) tree_b_configs[d * max_nodes + g] = goal_configs[g * dim + d];
        tree_b_parents[g] = g;
        tree_b_radii[g] = FLT_MAX;
    }
}

// ============================================================================================
// Sampling: Halton low-discrepancy sequences. halton_next*() return the radical inverse of
// `state` in the given base (a value in [0, 1)) and advance state by one. One thread calls it.
// ============================================================================================
// Halton sequence for low-discrepancy sampling
template <int BASE>
__device__ __forceinline__ float halton_next(int& state) {
    float fraction = 1.0f;
    float result = 0.0f;
    int n = state;

    while (n > 0) {
        fraction /= BASE;
        result += fraction * (n % BASE);
        n /= BASE;
    }

    state = state + 1;
    return result;
}

// Halton bases: the odd primes from 3, one per configuration dimension (pRRTC's 16 for
// CONFIG_DIM_MAX = 16; never reused across dimensions, which would correlate them).
static_assert(CONFIG_DIM_MAX <= 64, "kHaltonPrimes has 64 bases");
__device__ __constant__ int kHaltonPrimes[64] = {
    3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,  59,
    61,  67,  71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227,
    229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313};

__device__ __forceinline__ float halton_next_runtime(int base, int& state) {
    float fraction = 1.0f;
    float result = 0.0f;
    int n = state;

    while (n > 0) {
        fraction /= static_cast<float>(base);
        result += fraction * static_cast<float>(n % base);
        n /= base;
    }

    state = state + 1;
    return result;
}

// World pose of joint frame j in T (n_frames x 7); links with no parent joint (j = -1, the
// robot base) sit at the identity.
__device__ __forceinline__ const float* frame_tf(const float* T, int j) {
    return j >= 0 ? T + j * 7 : kIdentityTf;
}

// Reads a flag another block may write (e.g. `solved`) without the compiler caching it.
__device__ __forceinline__ int volatile_load(const int* p) {
    return *(const volatile int*)p;
}

// out = base + t * delta (n_q joints), the waypoint at fraction t of an edge.
__device__ __forceinline__ void edge_point(const float* base, const float* delta, float t,
                                           float* out) {
    constexpr uint32_t N = grim::robot::n_q;
    glass::thread::copy<float, N>(const_cast<float*>(base), out);  // GLASS takes non-const sources
    glass::thread::axpy<float, N>(t, const_cast<float*>(delta), out);
}

// ============================================================================================
// Collision checking.
//
// Robot model: spheres attached to FK frames, baked into prrax_gen.cuh (prrax::). Fine spheres
// are grouped under "coarse" bounding spheres (one per link or group); each coarse sphere
// encloses its group's fine spheres, so a coarse miss proves the whole group clear. Self
// collision uses coarse self pairs, each owning a range of fine sphere pairs (kSelfPairRanges).
//
// Checkers, from oldest to fastest:
//   prrtc_config_in_collision*   one thread (or lanes split by first/stride) per config,
//                                obstacles read straight from global memory (CollisionContext).
//   prrtc_fkcc_warp*             one thread per config, whole warp votes for early exit,
//                                obstacles cached in shared memory (FastWorld / fw_build).
//   prrtc_edge_cc_cooperative    groups of PRRTC_CC_LANES lanes share one config.
// All are binary and conservative in the same way: "in collision" if any sphere touches (<= 0).
// ============================================================================================
struct CollisionContext {
    // World obstacles are per call; the robot model (FK tables or cricket2's trace, spheres,
    // self pairs, coarse groups) is baked into the build (grim::robot::, prrax::).
    const float* world_spheres;   // [n_world_spheres, 4]   (x,y,z,r)
    const float* world_capsules;  // [n_world_capsules, 7]  (x1,y1,z1,x2,y2,z2,r)
    const float*
        world_boxes;  // [n_world_boxes, 15]    (cx,cy,cz, a1x,a1y,a1z, a2x,a2y,a2z, a3x,a3y,a3z, hl1,hl2,hl3)
    const float* world_halfspaces;  // [n_world_halfspaces, 6] (nx,ny,nz, px,py,pz)
    int n_world_spheres;
    int n_world_capsules;
    int n_world_boxes;
    int n_world_halfspaces;
    // Heightmap block (nullptr: none): [has, rows, cols, cx, cy, cz, dx, dy, height_scale] then the
    // heights [rows, cols] (row r along +y, column c along +x, grid centred on (cx, cy), base at cz).
    const float* heightmap = nullptr;
    int enabled;
    // Collision-checker selection:
    //   0 = binary       — pRRTC-style early-exit boolean check on mantis's traced FK
    //                       (prrtc_fused_in_collision). Returns at the first penetrating
    //                       obstacle; minimal work per config. Modes 2/3 fall back to it
    //                       when the robot has no coarse model.
    //   1 = differentiable — sweeps every (robot sphere, obstacle) pair with no early exit
    //                       and accumulates colldist_from_sdf(d, margin); in collision when
    //                       the aggregate cost is negative (any sphere within the margin).
    //   2 = binary_coarse — coarse→fine hierarchical early-exit binary check: a coarse
    //                       bounding-sphere pre-pass gates the fine sweep per link.
    //   3 = binary_coarse_coop — mode 2 split over lane-groups of a block.
    int collision_mode;
    float collision_margin;
    const int* solved;  // the problem's solved flag: long checks stop once it is set
};

// Vertical clearance of a sphere above a heightmap, as pyroffi's heightmap_sphere: the surface height
// under the sphere centre by bilinear interpolation (grid coordinates clamped to the grid, map_coordinates'
// "nearest" mode), minus the radius. Only meaningful for heightmaps of vertical walls (2D worlds).
__device__ __forceinline__ float sphere_heightmap_dist(const float* __restrict__ hm, float sx,
                                                       float sy, float sz, float rr) {
    const int rows = static_cast<int>(hm[1]), cols = static_cast<int>(hm[2]);
    float c = (sx - hm[3]) / hm[6] + 0.5f * (cols - 1);
    float r = (sy - hm[4]) / hm[7] + 0.5f * (rows - 1);
    c = fminf(fmaxf(c, 0.0f), (float)(cols - 1));
    r = fminf(fmaxf(r, 0.0f), (float)(rows - 1));
    const int c0 = min(static_cast<int>(floorf(c)), max(cols - 2, 0));
    const int r0 = min(static_cast<int>(floorf(r)), max(rows - 2, 0));
    const int c1 = min(c0 + 1, cols - 1), r1 = min(r0 + 1, rows - 1);
    const float fc = c - c0, fr = r - r0;
    const float* h = hm + 9;
    const float z = (1.0f - fr) * ((1.0f - fc) * h[r0 * cols + c0] + fc * h[r0 * cols + c1]) +
                    fr * ((1.0f - fc) * h[r1 * cols + c0] + fc * h[r1 * cols + c1]);
    return (sz - hm[5]) - z * hm[8] - rr;
}

__device__ __forceinline__ bool has_heightmap(const float* hm) {
    return hm != nullptr && hm[0] > 0.5f;
}

// True once the problem is solved: a collision check in flight gives up (reporting "in
// collision", which only fails an edge nobody needs any more).
__device__ __forceinline__ bool check_aborted(const CollisionContext& ctx, int i) {
    return (i & 15) == 0 && ctx.solved && *(const volatile int*)ctx.solved != 0;
}

// Maximum robot links/groups the coarse per-link "dirty" mask supports.
#ifndef PRRTC_MAX_LINKS
#define PRRTC_MAX_LINKS 64
#endif

// Phase B cooperative collision check: lanes that cooperate on one waypoint config.
// Must divide the warp size (32) so groups never straddle a warp (for __syncwarp/__shfl).
#ifndef PRRTC_CC_LANES
#define PRRTC_CC_LANES 4
#endif
// Per-group shared FK buffer of the cooperative path: the fused frames ([t, R] per
// sphere-carrying frame plus the base slot, prrax_gen.cuh). Robots with more fused frames than
// PRRAX_CC_MAX_FRAMES (baxter: 33) fall back to the per-thread coarse check: 32 groups of 34
// frames would overflow the 48 KB of static shared memory.
#ifndef PRRAX_CC_MAX_FRAMES
#define PRRAX_CC_MAX_FRAMES 15
#endif
#define PRRAX_CC_X                                                               \
    (12 * ((prrax::n_fused_frames < PRRAX_CC_MAX_FRAMES ? prrax::n_fused_frames  \
                                                        : PRRAX_CC_MAX_FRAMES) + \
           1))

// Differentiable (signed-distance-field) collision check. No early exit: every
// (robot sphere, obstacle) and self pair contributes a smooth margin penalty via
// colldist_from_sdf, exactly as pyroffi's differentiable collision kernel does.
// The configuration is reported in collision when the accumulated cost is
// negative — i.e. any geometry lies within `margin` of an obstacle.
__device__ __noinline__ bool prrtc_config_in_collision_differentiable(
    const CollisionContext& ctx, const float* __restrict__ T_world) {
    const float margin = ctx.collision_margin;
    float cost = 0.0f;

    for (int rs = 0; rs < prrax::n_spheres; ++rs) {
        if (!prrax::kSphereWorld[rs]) continue;
        const int link_idx = prrax::kSphereJoint[rs];
        if (link_idx >= grim::robot::n_frames) continue;

        const float* T = frame_tf(T_world, link_idx);
        const float* local = &prrax::kSphereLocal[rs * 3];
        float world_pt[3];
        apply_se3_point(T, local, world_pt);
        const float rr = prrax::kSphereRadius[rs];
        const float sx = world_pt[0], sy = world_pt[1], sz = world_pt[2];

        for (int ws = 0; ws < ctx.n_world_spheres; ++ws) {
            const float* obs = &ctx.world_spheres[ws * 4];
            const float d = sphere_sphere_dist(sx, sy, sz, rr, obs[0], obs[1], obs[2], obs[3]);
            cost += colldist_from_sdf(d, margin);
        }

        for (int wc = 0; wc < ctx.n_world_capsules; ++wc) {
            const float* cap = &ctx.world_capsules[wc * 7];
            const float d = sphere_capsule_dist(sx, sy, sz, rr, cap[0], cap[1], cap[2], cap[3],
                                                cap[4], cap[5], cap[6]);
            cost += colldist_from_sdf(d, margin);
        }

        for (int wb = 0; wb < ctx.n_world_boxes; ++wb) {
            const float* box = &ctx.world_boxes[wb * 15];
            const float d = sphere_box_dist(sx, sy, sz, rr, box[0], box[1], box[2], box[3], box[4],
                                            box[5], box[6], box[7], box[8], box[9], box[10],
                                            box[11], box[12], box[13], box[14]);
            cost += colldist_from_sdf(d, margin);
        }

        for (int wh = 0; wh < ctx.n_world_halfspaces; ++wh) {
            const float* hs = &ctx.world_halfspaces[wh * 6];
            const float d =
                sphere_halfspace_dist(sx, sy, sz, rr, hs[0], hs[1], hs[2], hs[3], hs[4], hs[5]);
            cost += colldist_from_sdf(d, margin);
        }
        if (has_heightmap(ctx.heightmap))
            cost += colldist_from_sdf(sphere_heightmap_dist(ctx.heightmap, sx, sy, sz, rr), margin);
    }

    for (int p = 0; p < prrax::n_self_pairs; ++p) {
        const int i = prrax::kSelfPairs[p * 2 + 0];
        const int j = prrax::kSelfPairs[p * 2 + 1];
        if (i < 0 || j < 0 || i >= prrax::n_spheres || j >= prrax::n_spheres) continue;

        const int link_i = prrax::kSphereJoint[i];
        const int link_j = prrax::kSphereJoint[j];
        if (link_i >= grim::robot::n_frames || link_j >= grim::robot::n_frames) continue;

        float pi[3];
        float pj[3];
        apply_se3_point(frame_tf(T_world, link_i), &prrax::kSphereLocal[i * 3], pi);
        apply_se3_point(frame_tf(T_world, link_j), &prrax::kSphereLocal[j * 3], pj);
        const float d = sphere_sphere_dist(pi[0], pi[1], pi[2], prrax::kSphereRadius[i], pj[0],
                                           pj[1], pj[2], prrax::kSphereRadius[j]);
        cost += colldist_from_sdf(d, margin);
    }

    return cost < 0.0f;
}

// Squared-distance binary obstacle hit test (zero sqrtf; exact match to <= 0.0f SDF).
__device__ __forceinline__ bool prrtc_sphere_vs_world_sq(const CollisionContext& ctx, float sx,
                                                         float sy, float sz, float rr) {
    const float rr2 = rr * rr;
    for (int ws = 0; ws < ctx.n_world_spheres; ++ws) {
        const float* obs = &ctx.world_spheres[ws * 4];
        const float dx = sx - obs[0], dy = sy - obs[1], dz = sz - obs[2];
        const float rsum = rr + obs[3];
        if (dx * dx + dy * dy + dz * dz <= rsum * rsum) return true;
    }
    for (int wc = 0; wc < ctx.n_world_capsules; ++wc) {
        const float* cap = &ctx.world_capsules[wc * 7];
        const float vx = cap[3] - cap[0], vy = cap[4] - cap[1], vz = cap[5] - cap[2];
        const float len2 = vx * vx + vy * vy + vz * vz;
        float t = 0.0f;
        if (len2 > 1e-12f) {
            t = ((sx - cap[0]) * vx + (sy - cap[1]) * vy + (sz - cap[2]) * vz) / len2;
            t = fmaxf(0.0f, fminf(1.0f, t));
        }
        const float dx = sx - (cap[0] + t * vx);
        const float dy = sy - (cap[1] + t * vy);
        const float dz = sz - (cap[2] + t * vz);
        const float rsum = rr + cap[6];
        if (dx * dx + dy * dy + dz * dz <= rsum * rsum) return true;
    }
    for (int wb = 0; wb < ctx.n_world_boxes; ++wb) {
        const float* box = &ctx.world_boxes[wb * 15];
        const float dx = sx - box[0], dy = sy - box[1], dz = sz - box[2];
        const float p1 = dx * box[3] + dy * box[4] + dz * box[5];
        const float p2 = dx * box[6] + dy * box[7] + dz * box[8];
        const float p3 = dx * box[9] + dy * box[10] + dz * box[11];
        const float mq1 = fmaxf(fabsf(p1) - box[12], 0.0f);
        const float mq2 = fmaxf(fabsf(p2) - box[13], 0.0f);
        const float mq3 = fmaxf(fabsf(p3) - box[14], 0.0f);
        if (mq1 * mq1 + mq2 * mq2 + mq3 * mq3 <= rr2) return true;
    }
    for (int wh = 0; wh < ctx.n_world_halfspaces; ++wh) {
        const float* hs = &ctx.world_halfspaces[wh * 6];
        if ((sx - hs[3]) * hs[0] + (sy - hs[4]) * hs[1] + (sz - hs[5]) * hs[2] <= rr) return true;
    }
    return false;
}

// ---- Fast world: the obstacle view used by the warp checker (prrtc_fkcc_warp) ----
// Filled by fw_build; identical on every thread of the block. Arrays point into the shared
// FastWorldCache when the obstacle count fits its caps, else straight at global memory (and the
// matching dmin_* is nullptr, disabling the early stop).
//
// dmin_X[i] is a lower bound on the distance from the world origin to ANY obstacle i..n-1 of that
// kind (a suffix minimum). For a robot sphere at c with radius r, if dmin_X[i] - r > |c| then by
// the triangle inequality no remaining obstacle can touch it, so the loop may break. This holds
// in any obstacle order; sorting obstacles by distance only makes the break happen sooner.
struct FastWorld {
    const float* sph;       // [ns * 4]
    const float* cap;       // [nc * 8] if cap_precomp else [nc * 7]
    const float* box;       // [nb * 15]
    const float* hs;        // [nh * 6]
    const float* dmin_sph;  // [ns] suffix-min distance from origin, or nullptr
    const float* dmin_cap;  // [nc]
    const float* dmin_box;  // [nb]
    int ns, nc, nb, nh;
    int cap_precomp;    // 1: [p1x,p1y,p1z, vx,vy,vz, inv_len2, r]
    int use_masks;      // 1: ns,nc,nb,nh <= 32
    int enabled;        // 0: nothing to check (no robot spheres, or no obstacles and no self pairs)
    const int* solved;  // problem's solved flag: checks abort (result 3) once it is set
};

// Per-obstacle hit tests of one robot sphere (centre sx,sy,sz, radius rr), all on squared
// distances (no sqrtf). True when touching or penetrating.

__device__ __forceinline__ bool fw_sphere_hit(const float* obs, float sx, float sy, float sz,
                                              float rr) {
    const float dx = sx - obs[0], dy = sy - obs[1], dz = sz - obs[2];
    const float rsum = rr + obs[3];
    return dx * dx + dy * dy + dz * dz <= rsum * rsum;
}

__device__ __forceinline__ bool fw_cap_hit(const FastWorld& fw, int wc, float sx, float sy,
                                           float sz, float rr) {
    if (fw.cap_precomp) {  // cached layout: segment vector and 1/|v|^2 precomputed by fw_build
        const float* cap = &fw.cap[wc * 8];
        const float vx = cap[3], vy = cap[4], vz = cap[5], inv_l2 = cap[6];
        const float t = fmaxf(
            0.0f,
            fminf(1.0f, ((sx - cap[0]) * vx + (sy - cap[1]) * vy + (sz - cap[2]) * vz) * inv_l2));
        const float dx = sx - (cap[0] + t * vx);
        const float dy = sy - (cap[1] + t * vy);
        const float dz = sz - (cap[2] + t * vz);
        const float rsum = rr + cap[7];
        return dx * dx + dy * dy + dz * dz <= rsum * rsum;
    } else {
        const float* cap = &fw.cap[wc * 7];
        const float vx = cap[3] - cap[0], vy = cap[4] - cap[1], vz = cap[5] - cap[2];
        const float len2 = vx * vx + vy * vy + vz * vz;
        float t = 0.0f;
        if (len2 > 1e-12f) {
            t = fmaxf(
                0.0f,
                fminf(1.0f, ((sx - cap[0]) * vx + (sy - cap[1]) * vy + (sz - cap[2]) * vz) / len2));
        }
        const float dx = sx - (cap[0] + t * vx);
        const float dy = sy - (cap[1] + t * vy);
        const float dz = sz - (cap[2] + t * vz);
        const float rsum = rr + cap[6];
        return dx * dx + dy * dy + dz * dz <= rsum * rsum;
    }
}

// Box: project the offset onto the box's three unit axes, clamp to the half-extents, compare the
// squared excess against rr2 (= radius squared, note: not the radius).
__device__ __forceinline__ bool fw_box_hit(const float* box, float sx, float sy, float sz,
                                           float rr2) {
    const float dx = sx - box[0], dy = sy - box[1], dz = sz - box[2];
    const float p1 = dx * box[3] + dy * box[4] + dz * box[5];
    const float p2 = dx * box[6] + dy * box[7] + dz * box[8];
    const float p3 = dx * box[9] + dy * box[10] + dz * box[11];
    const float mq1 = fmaxf(fabsf(p1) - box[12], 0.0f);
    const float mq2 = fmaxf(fabsf(p2) - box[13], 0.0f);
    const float mq3 = fmaxf(fabsf(p3) - box[14], 0.0f);
    return mq1 * mq1 + mq2 * mq2 + mq3 * mq3 <= rr2;
}

__device__ __forceinline__ bool fw_hs_hit(const float* hs, float sx, float sy, float sz, float rr) {
    return (sx - hs[3]) * hs[0] + (sy - hs[4]) * hs[1] + (sz - hs[5]) * hs[2] <= rr;
}

// One robot sphere against every obstacle; true on the first hit. Halfspaces have no early stop.
__device__ __forceinline__ bool fw_sphere_vs_all(const FastWorld& fw, float sx, float sy, float sz,
                                                 float rr) {
    const float c2 = sx * sx + sy * sy + sz * sz;  // |c|^2, for the dmin suffix-min cutoff
    const float rr2 = rr * rr;
    for (int ws = 0; ws < fw.ns; ++ws) {
        if (fw.dmin_sph) {
            const float d = fw.dmin_sph[ws] - rr;
            if (d > 0.0f && d * d > c2) break;
        }
        if (fw_sphere_hit(&fw.sph[ws * 4], sx, sy, sz, rr)) return true;
    }
    for (int wc = 0; wc < fw.nc; ++wc) {
        if (fw.dmin_cap) {
            const float d = fw.dmin_cap[wc] - rr;
            if (d > 0.0f && d * d > c2) break;
        }
        if (fw_cap_hit(fw, wc, sx, sy, sz, rr)) return true;
    }
    for (int wb = 0; wb < fw.nb; ++wb) {
        if (fw.dmin_box) {
            const float d = fw.dmin_box[wb] - rr;
            if (d > 0.0f && d * d > c2) break;
        }
        if (fw_box_hit(&fw.box[wb * 15], sx, sy, sz, rr2)) return true;
    }
    for (int wh = 0; wh < fw.nh; ++wh) {
        if (fw_hs_hit(&fw.hs[wh * 6], sx, sy, sz, rr)) return true;
    }
    return false;
}

// Like fw_sphere_vs_all for a coarse sphere, but records EVERY obstacle it touches: bit i of
// ms/mc/mb/mh is obstacle i of that kind. The fine spheres of the group then only need testing
// against those obstacles. Requires fw.use_masks (at most 32 obstacles of each kind).
__device__ __forceinline__ void fw_coarse_masks(const FastWorld& fw, float sx, float sy, float sz,
                                                float rr, uint32_t& ms, uint32_t& mc, uint32_t& mb,
                                                uint32_t& mh) {
    ms = mc = mb = mh = 0u;
    const float c2 = sx * sx + sy * sy + sz * sz;
    const float rr2 = rr * rr;
    for (int ws = 0; ws < fw.ns; ++ws) {
        if (fw.dmin_sph) {
            const float d = fw.dmin_sph[ws] - rr;
            if (d > 0.0f && d * d > c2) break;
        }
        if (fw_sphere_hit(&fw.sph[ws * 4], sx, sy, sz, rr)) ms |= (1u << ws);
    }
    for (int wc = 0; wc < fw.nc; ++wc) {
        if (fw.dmin_cap) {
            const float d = fw.dmin_cap[wc] - rr;
            if (d > 0.0f && d * d > c2) break;
        }
        if (fw_cap_hit(fw, wc, sx, sy, sz, rr)) mc |= (1u << wc);
    }
    for (int wb = 0; wb < fw.nb; ++wb) {
        if (fw.dmin_box) {
            const float d = fw.dmin_box[wb] - rr;
            if (d > 0.0f && d * d > c2) break;
        }
        if (fw_box_hit(&fw.box[wb * 15], sx, sy, sz, rr2)) mb |= (1u << wb);
    }
    for (int wh = 0; wh < fw.nh; ++wh) {
        if (fw_hs_hit(&fw.hs[wh * 6], sx, sy, sz, rr)) mh |= (1u << wh);
    }
}

// The solved flag, read once by lane 0 and broadcast, so every lane in lane_mask takes the same
// branch. lane_mask must include lane 0 and every lane must call it.
__device__ __forceinline__ bool warp_solved(const int* solved, unsigned lane_mask) {
    int s = 0;
    if ((threadIdx.x & 31) == 0) s = volatile_load(solved);
    return __shfl_sync(lane_mask, s, 0) != 0;
}

// Warp-cooperative tip-to-root coarse->fine binary collision check (1 thread per waypoint).
// All lanes in `lane_mask` enter together; returns 0 (free), 1 (env hit), 2 (self hit), 3 (aborted).
// SMEM_X: the frames go to this lane's column of a shared [12 * (n_fused_frames + 1)][32] buffer
// (X_smem_lane), else to local memory. Compile-time, so the frame indexing folds.
//
// Thread model: each lane checks its own config, but every early exit is a warp vote
// (__any_sync), so all lanes leave together with the same result. That is why the result is
// "some lane's config collides", and why every lane in lane_mask must reach each vote.
// Order: world pass per coarse group from tip to root (distal links collide most often), then
// self pairs; the solved flag is polled every few groups/pairs.
template <bool SMEM_X>
__device__ __noinline__ int prrtc_fkcc_warp_t(const float* __restrict__ cfg, const FastWorld& fw,
                                              unsigned lane_mask,
                                              float* __restrict__ X_smem_lane = nullptr) {
    if (!fw.enabled) return 0;
    float X_loc[SMEM_X ? 1 : 12 * (prrax::n_fused_frames + 1)];
    float* X = SMEM_X ? X_smem_lane : X_loc;
    constexpr int X_STRIDE = SMEM_X ? 32 : 1;
    prrax::fused_frames(cfg, X, X_STRIDE);
    if (fw.solved && warp_solved(fw.solved, lane_mask)) return 3;

    if constexpr (prrax::coarse_enabled) {
        for (int k = prrax::n_coarse - 1; k >= 0; --k) {
            if (((k & 1) == 0) && k < prrax::n_coarse - 1 && fw.solved &&
                warp_solved(fw.solved, lane_mask)) {
                return 3;
            }
            if (!prrax::kCoarseWorld[k]) continue;
            float cck[3];
            prrax::fused_coarse_centre(X, k, cck, X_STRIDE);
            uint32_t ms = 0u, mc = 0u, mb = 0u, mh = 0u;
            bool near = false;
            if (fw.use_masks) {
                fw_coarse_masks(fw, cck[0], cck[1], cck[2], prrax::kCoarseRadius[k], ms, mc, mb,
                                mh);
                near = ((ms | mc | mb | mh) != 0u);
            } else {
                near = fw_sphere_vs_all(fw, cck[0], cck[1], cck[2], prrax::kCoarseRadius[k]);
            }
            // Refine only if some lane's coarse sphere is near; lanes that are not near idle
            // through the refine and join the vote below.
            if (__any_sync(lane_mask, near)) {
                bool hit = false;
                if (near) {
                    const int s = prrax::kFineOffsets[k];
                    const int e = prrax::kFineOffsets[k + 1];
                    if (fw.use_masks) {
                        // Box-local link transform via mantis-traced prrax::box_local_frame when >= 3 spheres
                        // For each touched box: express the link frame in the box's frame once,
                        // so each fine sphere costs one transform plus a clamp (no per-sphere
                        // projection onto the box axes). Sub-groups, when generated, add one more
                        // bounding-sphere level inside the group.
                        if (mb != 0u && (e - s) >= 3) {
                            const int fslot = static_cast<int>(prrax::kFusedCoarse[5 * k]);
                            float T_reg[12];
                            const float* T_src = X + 12 * fslot * X_STRIDE;
#pragma unroll
                            for (int i = 0; i < 12; ++i) T_reg[i] = T_src[i * X_STRIDE];
                            uint32_t bm = mb;
                            while (bm) {
                                const int wb = __ffs(bm) - 1;
                                bm &= bm - 1;
                                const float* box = &fw.box[wb * 15];
                                float X_bl[12];
                                prrax::box_local_frame(T_reg, box, X_bl);
                                const float hx = box[12], hy = box[13], hz = box[14];
                                if constexpr (prrax::n_sub_groups > 0) {
                                    const int sg0 = prrax::kSubGroupRanges[2 * k];
                                    const int sg1 = prrax::kSubGroupRanges[2 * k + 1];
                                    if (sg1 > sg0) {
                                        for (int g = sg1 - 1; g >= sg0; --g) {
                                            const float* gbs = &prrax::kSubGroupBs[5 * g];
                                            const float gpx = X_bl[0] + X_bl[3] * gbs[1] +
                                                              X_bl[6] * gbs[2] + X_bl[9] * gbs[3];
                                            const float gpy = X_bl[1] + X_bl[4] * gbs[1] +
                                                              X_bl[7] * gbs[2] + X_bl[10] * gbs[3];
                                            const float gpz = X_bl[2] + X_bl[5] * gbs[1] +
                                                              X_bl[8] * gbs[2] + X_bl[11] * gbs[3];
                                            const float gq1 = fmaxf(fabsf(gpx) - hx, 0.0f);
                                            const float gq2 = fmaxf(fabsf(gpy) - hy, 0.0f);
                                            const float gq3 = fmaxf(fabsf(gpz) - hz, 0.0f);
                                            if (gq1 * gq1 + gq2 * gq2 + gq3 * gq3 > gbs[4] * gbs[4])
                                                continue;
                                            const int gs = prrax::kSubGroupFineRanges[2 * g];
                                            const int ge = prrax::kSubGroupFineRanges[2 * g + 1];
                                            for (int rs = ge - 1; rs >= gs; --rs) {
                                                if (!prrax::kSphereWorld[rs]) continue;
                                                const float* fs = &prrax::kFusedSphere[5 * rs];
                                                const float lx = fs[1], ly = fs[2], lz = fs[3],
                                                            rr = fs[4];
                                                const float px = X_bl[0] + X_bl[3] * lx +
                                                                 X_bl[6] * ly + X_bl[9] * lz;
                                                const float py = X_bl[1] + X_bl[4] * lx +
                                                                 X_bl[7] * ly + X_bl[10] * lz;
                                                const float pz = X_bl[2] + X_bl[5] * lx +
                                                                 X_bl[8] * ly + X_bl[11] * lz;
                                                const float mq1 = fmaxf(fabsf(px) - hx, 0.0f);
                                                const float mq2 = fmaxf(fabsf(py) - hy, 0.0f);
                                                const float mq3 = fmaxf(fabsf(pz) - hz, 0.0f);
                                                if (mq1 * mq1 + mq2 * mq2 + mq3 * mq3 <= rr * rr) {
                                                    hit = true;
                                                    break;
                                                }
                                            }
                                            if (hit) break;
                                        }
                                        if (hit) break;
                                        continue;
                                    }
                                }
                                for (int rs = e - 1; rs >= s; --rs) {
                                    if (!prrax::kSphereWorld[rs]) continue;
                                    const float* fs = &prrax::kFusedSphere[5 * rs];
                                    const float lx = fs[1], ly = fs[2], lz = fs[3], rr = fs[4];
                                    const float px =
                                        X_bl[0] + X_bl[3] * lx + X_bl[6] * ly + X_bl[9] * lz;
                                    const float py =
                                        X_bl[1] + X_bl[4] * lx + X_bl[7] * ly + X_bl[10] * lz;
                                    const float pz =
                                        X_bl[2] + X_bl[5] * lx + X_bl[8] * ly + X_bl[11] * lz;
                                    const float mq1 = fmaxf(fabsf(px) - hx, 0.0f);
                                    const float mq2 = fmaxf(fabsf(py) - hy, 0.0f);
                                    const float mq3 = fmaxf(fabsf(pz) - hz, 0.0f);
                                    if (mq1 * mq1 + mq2 * mq2 + mq3 * mq3 <= rr * rr) {
                                        hit = true;
                                        break;
                                    }
                                }
                                if (hit) break;
                            }
                            mb = 0u;  // boxes fully handled above; the generic loop skips them
                        }
                        // Generic refine: each fine sphere vs only the obstacles in the masks.
                        if (!hit && (ms | mc | mb | mh) != 0u) {
                            for (int rs = e - 1; rs >= s; --rs) {
                                if (!prrax::kSphereWorld[rs]) continue;
                                float wp[3];
                                prrax::fused_centre(X, rs, wp, X_STRIDE);
                                const float rr = prrax::kSphereRadius[rs];
                                const float rr2 = rr * rr;
                                uint32_t m = mb;
                                while (m) {  // visit set bits: __ffs = lowest, m &= m-1 clears it
                                    const int wb = __ffs(m) - 1;
                                    m &= m - 1;
                                    if (fw_box_hit(&fw.box[wb * 15], wp[0], wp[1], wp[2], rr2)) {
                                        hit = true;
                                        break;
                                    }
                                }
                                if (hit) break;
                                m = mc;
                                while (m) {
                                    const int wc = __ffs(m) - 1;
                                    m &= m - 1;
                                    if (fw_cap_hit(fw, wc, wp[0], wp[1], wp[2], rr)) {
                                        hit = true;
                                        break;
                                    }
                                }
                                if (hit) break;
                                m = ms;
                                while (m) {
                                    const int ws = __ffs(m) - 1;
                                    m &= m - 1;
                                    if (fw_sphere_hit(&fw.sph[ws * 4], wp[0], wp[1], wp[2], rr)) {
                                        hit = true;
                                        break;
                                    }
                                }
                                if (hit) break;
                                m = mh;
                                while (m) {
                                    const int wh = __ffs(m) - 1;
                                    m &= m - 1;
                                    if (fw_hs_hit(&fw.hs[wh * 6], wp[0], wp[1], wp[2], rr)) {
                                        hit = true;
                                        break;
                                    }
                                }
                                if (hit) break;
                            }
                        }
                    } else {  // too many obstacles for masks: fine spheres vs everything
                        for (int rs = e - 1; rs >= s; --rs) {
                            if (!prrax::kSphereWorld[rs]) continue;
                            float wp[3];
                            prrax::fused_centre(X, rs, wp, X_STRIDE);
                            if (fw_sphere_vs_all(fw, wp[0], wp[1], wp[2],
                                                 prrax::kSphereRadius[rs])) {
                                hit = true;
                                break;
                            }
                        }
                    }
                }
                if (__any_sync(lane_mask, hit)) {
                    return 1;
                }
            }
        }
        // Self collision: gate each coarse pair with a tight per-pair bounding sphere when the
        // generator produced one (kSelfPairHasTight), else with the two coarse spheres.
        for (int p = prrax::n_coarse_self_pairs - 1; p >= 0; --p) {
            if (((p & 3) == 0) && fw.solved && warp_solved(fw.solved, lane_mask)) {
                return 3;
            }
            bool near;
            if (prrax::kSelfPairHasTight[p]) {
                float pa[3], pb[3];
                prrax::fused_point(X, &prrax::kSelfPairBsA[5 * p], pa, X_STRIDE);
                prrax::fused_point(X, &prrax::kSelfPairBsB[5 * p], pb, X_STRIDE);
                const float dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
                const float rb = prrax::kSelfPairBsA[5 * p + 4] + prrax::kSelfPairBsB[5 * p + 4];
                near = (dx * dx + dy * dy + dz * dz <= rb * rb);
            } else {
                const int ci = prrax::kCoarseSelfPairs[p * 2 + 0];
                const int cj = prrax::kCoarseSelfPairs[p * 2 + 1];
                float pa[3], pb[3];
                prrax::fused_coarse_centre(X, ci, pa, X_STRIDE);
                prrax::fused_coarse_centre(X, cj, pb, X_STRIDE);
                const float dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
                const float rb = prrax::kCoarseRadius[ci] + prrax::kCoarseRadius[cj];
                near = (dx * dx + dy * dy + dz * dz <= rb * rb);
            }
            if (__any_sync(lane_mask, near)) {
                bool hit = false;
                if (near) {
                    const int qs = prrax::kSelfPairRanges[p * 2 + 0];
                    const int qe = prrax::kSelfPairRanges[p * 2 + 1];
                    for (int q = qs; q < qe; ++q) {
                        const int i = prrax::kSelfPairs[q * 2 + 0];
                        const int j = prrax::kSelfPairs[q * 2 + 1];
                        float pi[3], pj[3];
                        prrax::fused_centre(X, i, pi, X_STRIDE);
                        prrax::fused_centre(X, j, pj, X_STRIDE);
                        const float ex = pi[0] - pj[0], ey = pi[1] - pj[1], ez = pi[2] - pj[2];
                        const float rs = prrax::kSphereRadius[i] + prrax::kSphereRadius[j];
                        if (ex * ex + ey * ey + ez * ez <= rs * rs) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (__any_sync(lane_mask, hit)) {
                    return 2;
                }
            }
        }
        return 0;
    } else {  // robot has no coarse model: flat sweep of all fine spheres, then all self pairs
        for (int rs = prrax::n_spheres - 1; rs >= 0; --rs) {
            bool hit = false;
            if (prrax::kSphereWorld[rs]) {
                float wp[3];
                prrax::fused_centre(X, rs, wp, X_STRIDE);
                hit = fw_sphere_vs_all(fw, wp[0], wp[1], wp[2], prrax::kSphereRadius[rs]);
            }
            if (__any_sync(lane_mask, hit)) {
                return 1;
            }
        }
        for (int k = prrax::n_self_pairs - 1; k >= 0; --k) {
            const int i = prrax::kSelfPairs[2 * k], j = prrax::kSelfPairs[2 * k + 1];
            float a[3], b[3];
            prrax::fused_centre(X, i, a, X_STRIDE);
            prrax::fused_centre(X, j, b, X_STRIDE);
            const float ex = a[0] - b[0], ey = a[1] - b[1], ez = a[2] - b[2];
            const float rs = prrax::kSphereRadius[i] + prrax::kSphereRadius[j];
            if (__any_sync(lane_mask, ex * ex + ey * ey + ez * ez <= rs * rs)) {
                return 2;
            }
        }
        return 0;
    }
}

// prrtc_fkcc_warp_t on X_smem_lane when given (and the frames fit it), else on local memory.
__device__ __forceinline__ int prrtc_fkcc_warp(const float* __restrict__ cfg, const FastWorld& fw,
                                               unsigned lane_mask,
                                               float* __restrict__ X_smem_lane = nullptr) {
    if constexpr (prrax::n_fused_frames <= 16)
        if (X_smem_lane) return prrtc_fkcc_warp_t<true>(cfg, fw, lane_mask, X_smem_lane);
    return prrtc_fkcc_warp_t<false>(cfg, fw, lane_mask, nullptr);
}

// A world in shared memory for the warp checker: obstacles up to the caps cached (capsules
// precomputed), with suffix minima of their origin distances (a sound early stop: any order).
struct FastWorldCache {
    static constexpr int kSph = 32, kCap = 32, kBox = 32, kHs = 16;
    float sph[kSph * 4], cap[kCap * 8], box[kBox * 15], hs[kHs * 6];
    float dmin_sph[kSph], dmin_cap[kCap], dmin_box[kBox];
};
// Collective (every block thread). fw: the world view; the same on every thread.
// Called once per problem. Phases, separated by __syncthreads():
//   1. copy obstacles that fit the caps into shared memory (capsules re-packed as
//      [p1, v, 1/|v|^2, r]) and compute each capsule's origin distance;
//   2. origin distance of each sphere and box (surface distance minus 1e-5 slack, >= 0);
//   3. thread 0 turns the per-obstacle distances into suffix minima (see FastWorld);
//   4. every thread fills its own copy of fw.
__device__ void fw_build(FastWorldCache& c, FastWorld& fw, const float* g_sph, int ns,
                         const float* g_cap, int nc, const float* g_box, int nb, const float* g_hs,
                         int nh, const int* solved) {
    const int tid = threadIdx.x, nt = blockDim.x;
    const bool sph_sm = ns > 0 && ns <= c.kSph, cap_sm = nc > 0 && nc <= c.kCap;
    const bool box_sm = nb > 0 && nb <= c.kBox, hs_sm = nh > 0 && nh <= c.kHs;
    __syncthreads();  // the previous problem's checks are done with the cache
    if (sph_sm)
        for (int i = tid; i < ns * 4; i += nt) c.sph[i] = g_sph[i];
    if (box_sm)
        for (int i = tid; i < nb * 15; i += nt) c.box[i] = g_box[i];
    if (hs_sm)
        for (int i = tid; i < nh * 6; i += nt) c.hs[i] = g_hs[i];
    if (cap_sm)
        for (int i = tid; i < nc; i += nt) {
            const float* q = &g_cap[i * 7];
            float* dst = &c.cap[i * 8];
            const float vx = q[3] - q[0], vy = q[4] - q[1], vz = q[5] - q[2];
            const float len2 = vx * vx + vy * vy + vz * vz;
            const float inv_l2 = (len2 > 1e-12f) ? (1.0f / len2) : 0.0f;
            dst[0] = q[0];
            dst[1] = q[1];
            dst[2] = q[2];
            dst[3] = vx;
            dst[4] = vy;
            dst[5] = vz;
            dst[6] = inv_l2;
            dst[7] = q[6];
            const float t = fmaxf(0.0f, fminf(1.0f, -(q[0] * vx + q[1] * vy + q[2] * vz) * inv_l2));
            const float cx = q[0] + t * vx, cy = q[1] + t * vy, cz = q[2] + t * vz;
            c.dmin_cap[i] = fmaxf(0.0f, sqrtf(cx * cx + cy * cy + cz * cz) - q[6] - 1e-5f);
        }
    __syncthreads();
    if (sph_sm)
        for (int i = tid; i < ns; i += nt) {
            const float* o = &c.sph[i * 4];
            c.dmin_sph[i] =
                fmaxf(0.0f, sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]) - o[3] - 1e-5f);
        }
    if (box_sm)
        for (int i = tid; i < nb; i += nt) {
            const float* b = &c.box[i * 15];
            const float mq1 = fmaxf(fabsf(b[0] * b[3] + b[1] * b[4] + b[2] * b[5]) - b[12], 0.0f);
            const float mq2 = fmaxf(fabsf(b[0] * b[6] + b[1] * b[7] + b[2] * b[8]) - b[13], 0.0f);
            const float mq3 = fmaxf(fabsf(b[0] * b[9] + b[1] * b[10] + b[2] * b[11]) - b[14], 0.0f);
            c.dmin_box[i] = fmaxf(0.0f, sqrtf(mq1 * mq1 + mq2 * mq2 + mq3 * mq3) - 1e-5f);
        }
    __syncthreads();
    if (tid == 0) {
        for (int i = ns - 2; sph_sm && i >= 0; --i)
            c.dmin_sph[i] = fminf(c.dmin_sph[i], c.dmin_sph[i + 1]);
        for (int i = nc - 2; cap_sm && i >= 0; --i)
            c.dmin_cap[i] = fminf(c.dmin_cap[i], c.dmin_cap[i + 1]);
        for (int i = nb - 2; box_sm && i >= 0; --i)
            c.dmin_box[i] = fminf(c.dmin_box[i], c.dmin_box[i + 1]);
    }
    __syncthreads();
    fw.sph = sph_sm ? c.sph : g_sph;
    fw.cap = cap_sm ? c.cap : g_cap;
    fw.box = box_sm ? c.box : g_box;
    fw.hs = hs_sm ? c.hs : g_hs;
    fw.dmin_sph = sph_sm ? c.dmin_sph : nullptr;
    fw.dmin_cap = cap_sm ? c.dmin_cap : nullptr;
    fw.dmin_box = box_sm ? c.dmin_box : nullptr;
    fw.ns = ns;
    fw.nc = nc;
    fw.nb = nb;
    fw.nh = nh;
    fw.cap_precomp = cap_sm ? 1 : 0;
    fw.use_masks = (ns <= 32 && nc <= 32 && nb <= 32 && nh <= 32) ? 1 : 0;
    fw.enabled =
        (prrax::n_spheres > 0 && (ns > 0 || nc > 0 || nb > 0 || nh > 0 || prrax::n_self_pairs > 0))
            ? 1
            : 0;
    fw.solved = solved;
}
// Shared FK scratch of the warp checker (warp 0; lane-strided), when the frames are few enough.
#define PRRAX_FW_X_ROWS (prrax::n_fused_frames <= 16 ? 12 * (prrax::n_fused_frames + 1) : 1)

// Binary signed-distance test of one world-frame robot sphere against all world obstacles.
// Early-exits (returns true) on the first penetrating obstacle.
__device__ __forceinline__ bool prrtc_sphere_vs_world(const CollisionContext& ctx, float sx,
                                                      float sy, float sz, float rr) {
    for (int ws = 0; ws < ctx.n_world_spheres; ++ws) {
        const float* obs = &ctx.world_spheres[ws * 4];
        if (sphere_sphere_dist(sx, sy, sz, rr, obs[0], obs[1], obs[2], obs[3]) <= 0.0f) return true;
    }
    for (int wc = 0; wc < ctx.n_world_capsules; ++wc) {
        const float* cap = &ctx.world_capsules[wc * 7];
        if (sphere_capsule_dist(sx, sy, sz, rr, cap[0], cap[1], cap[2], cap[3], cap[4], cap[5],
                                cap[6]) <= 0.0f)
            return true;
    }
    for (int wb = 0; wb < ctx.n_world_boxes; ++wb) {
        const float* box = &ctx.world_boxes[wb * 15];
        if (sphere_box_dist(sx, sy, sz, rr, box[0], box[1], box[2], box[3], box[4], box[5], box[6],
                            box[7], box[8], box[9], box[10], box[11], box[12], box[13],
                            box[14]) <= 0.0f)
            return true;
    }
    for (int wh = 0; wh < ctx.n_world_halfspaces; ++wh) {
        const float* hs = &ctx.world_halfspaces[wh * 6];
        if (sphere_halfspace_dist(sx, sy, sz, rr, hs[0], hs[1], hs[2], hs[3], hs[4], hs[5]) <= 0.0f)
            return true;
    }
    if (has_heightmap(ctx.heightmap) &&
        sphere_heightmap_dist(ctx.heightmap, sx, sy, sz, rr) <= 0.0f)
        return true;
    return false;
}

// Coarse→fine hierarchical binary check (source pRRTC style). A coarse bounding-sphere
// pre-pass proves most free configs clear without touching the fine model; only groups
// whose coarse sphere reports a possible hit are refined. Sound because each coarse sphere
// encloses its group's fine spheres, so this returns the same in-collision verdict as the
// flat binary check — just with far less work on the common (free) path.
__device__ __noinline__ bool prrtc_config_in_collision_binary_coarse(
    const CollisionContext& ctx,
    const float* __restrict__ X,  // prrax::fused_frames
    int first, int stride) {
    const int n_coarse = prrax::n_coarse;
    bool link_dirty[PRRTC_MAX_LINKS];
    for (int k = 0; k < n_coarse; ++k) link_dirty[k] = false;

    // --- Coarse world pre-pass: flag groups that might collide. ---
    bool any_dirty = false;
    for (int k = first; k < n_coarse; k += stride) {
        if (!prrax::kCoarseWorld[k]) continue;
        float wp[3];
        prrax::fused_coarse_centre(X, k, wp);
        if (prrtc_sphere_vs_world(ctx, wp[0], wp[1], wp[2], prrax::kCoarseRadius[k])) {
            link_dirty[k] = true;
            any_dirty = true;
        }
    }

    // --- Fine world refine: only the fine spheres of dirty groups. ---
    if (any_dirty) {
        for (int k = first; k < n_coarse; k += stride) {
            if (!link_dirty[k]) continue;
            const int start = prrax::kFineOffsets[k];
            const int end = prrax::kFineOffsets[k + 1];
            for (int rs = start; rs < end; ++rs) {
                if (!prrax::kSphereWorld[rs]) continue;
                float wp[3];
                prrax::fused_centre(X, rs, wp);
                if (prrtc_sphere_vs_world(ctx, wp[0], wp[1], wp[2], prrax::kSphereRadius[rs]))
                    return true;
            }
        }
    }

    // --- Self-collision: coarse-gated per link pair, refine only when coarse pair touches. ---
    for (int p = first; p < prrax::n_coarse_self_pairs; p += stride) {
        if (check_aborted(ctx, p)) return true;
        const int ck_i = prrax::kCoarseSelfPairs[p * 2 + 0];
        const int ck_j = prrax::kCoarseSelfPairs[p * 2 + 1];
        if (ck_i < 0 || ck_j < 0 || ck_i >= n_coarse || ck_j >= n_coarse) continue;
        float ci[3], cj[3];
        prrax::fused_coarse_centre(X, ck_i, ci);
        prrax::fused_coarse_centre(X, ck_j, cj);
        if (sphere_sphere_dist(ci[0], ci[1], ci[2], prrax::kCoarseRadius[ck_i], cj[0], cj[1], cj[2],
                               prrax::kCoarseRadius[ck_j]) > 0.0f)
            continue;  // coarse pair clear ⇒ all its fine pairs clear

        const int start = prrax::kSelfPairRanges[p * 2 + 0];
        const int end = prrax::kSelfPairRanges[p * 2 + 1];
        for (int q = start; q < end; ++q) {
            const int i = prrax::kSelfPairs[q * 2 + 0];
            const int j = prrax::kSelfPairs[q * 2 + 1];
            if (i < 0 || j < 0 || i >= prrax::n_spheres || j >= prrax::n_spheres) continue;
            float pi[3], pj[3];
            prrax::fused_centre(X, i, pi);
            prrax::fused_centre(X, j, pj);
            if (sphere_sphere_dist(pi[0], pi[1], pi[2], prrax::kSphereRadius[i], pj[0], pj[1],
                                   pj[2], prrax::kSphereRadius[j]) <= 0.0f)
                return true;
        }
    }

    return false;
}

// part p of PRRAX_WP_LANES (or -1: all of it): the lanes of one waypoint split its check,
// each taking every PRRAX_WP_LANES-th coarse group (with its fine spheres) and coarse self
// pair. The differentiable checker runs whole on part 0.

// Binary (early-exit) check, pRRTC's semantics: mantis's traced FK of the sphere-carrying
// frames as [t, R] (prrax_gen.cuh: no quaternion round trip, no sphere-free frames), each
// centre from a table and tested at once against the per-call obstacles. Loops, not unrolled:
// the planner kernel is i-cache bound (unrolled, it ran 2.5x slower).
__device__ __noinline__ bool prrtc_fused_in_collision(const float* cfg, const CollisionContext& ctx,
                                                      int first, int stride) {
    float X[12 * (prrax::n_fused_frames + 1)];
    prrax::fused_frames(cfg, X);
    for (int rs = first; rs < prrax::n_spheres; rs += stride) {
        if (check_aborted(ctx, rs)) return true;
        if (!prrax::kSphereWorld[rs]) continue;  // self-collision only (e.g. static base spheres)
        float p[3];
        prrax::fused_centre(X, rs, p);
        if (prrtc_sphere_vs_world(ctx, p[0], p[1], p[2], prrax::kSphereRadius[rs])) return true;
    }
    for (int k = first; k < prrax::n_self_pairs; k += stride) {
        if (check_aborted(ctx, k)) return true;
        const int i = prrax::kSelfPairs[2 * k], j = prrax::kSelfPairs[2 * k + 1];
        if (i < 0 || j < 0 || i >= prrax::n_spheres || j >= prrax::n_spheres) continue;
        float a[3], b[3];
        prrax::fused_centre(X, i, a);
        prrax::fused_centre(X, j, b);
        if (sphere_sphere_dist(a[0], a[1], a[2], prrax::kSphereRadius[i], b[0], b[1], b[2],
                               prrax::kSphereRadius[j]) <= 0.0f)
            return true;
    }
    return false;
}

// Dispatch on ctx.collision_mode for one config: 2 -> coarse->fine (if the robot has a coarse
// model that fits PRRTC_MAX_LINKS), 1 -> differentiable (run on part 0 only), else flat binary.
// part/lanes: this caller's share of the pairs (part < 0: the whole check on one thread).
// With a split, the config collides if ANY part returns true; the caller must OR the results.
__device__ __noinline__ bool prrtc_config_in_collision(const float* cfg,
                                                       const CollisionContext& ctx, int part = -1,
                                                       int lanes = PRRAX_WP_LANES) {
    const int first = part < 0 ? 0 : part, stride = part < 0 ? 1 : lanes;
    if (!ctx.enabled) return false;
    const bool coarse =
        ctx.collision_mode == 2 && prrax::coarse_enabled && prrax::n_coarse <= PRRTC_MAX_LINKS;
    if (ctx.collision_mode != 1 && !coarse)
        return prrtc_fused_in_collision(cfg, ctx, first, stride);
    if (coarse) {
        float X[12 * (prrax::n_fused_frames + 1)];
        prrax::fused_frames(cfg, X);
        return prrtc_config_in_collision_binary_coarse(ctx, X, first, stride);
    }

    float T_world[grim::robot::n_frames * 7];
    grim::robot::frame_poses(cfg, nullptr, T_world);
    return part <= 0 && prrtc_config_in_collision_differentiable(ctx, T_world);
}

// VAMP's gap sweep (vamp planning/constraints/local_planner.hh, trace): the gap from the
// previous waypoint to waypoint `slot` is swept in prrtc_gap_substeps substeps; for a
// constrained edge each substep is projected onto the manifold, must stay within twice the
// substep length of the linear interpolant, and is collision-checked; the waypoint itself is
// checked as is. resolution = the robot's VAMP resolution (PandaMarker: 32 per rad). True if
// the gap is invalid.
#ifndef PRRAX_RESOLUTION
#ifndef PRRAX_RESOLUTION  // waypoints per unit of configuration distance; a build flag may override it
#define PRRAX_RESOLUTION 32.0f
#endif
#endif
#ifndef PRRAX_GAP_MAX_SUB
#define PRRAX_GAP_MAX_SUB 64
#endif
// Lanes per sweep substep in the block-parallel edge check (they split its collision pairs).
#ifndef PRRAX_SWEEP_LANES
#define PRRAX_SWEEP_LANES 2
#endif
// Substeps of the gap prev -> wp (length `gap`), the one rule of every edge check (tree edges,
// shortcuts; crispee's unified_scorer mirrors it): one per 1 / PRRAX_RESOLUTION rad of joint motion
// and, under a TSR, one per PRRAX_EE_STEP_M of constrained-point motion, whichever is finer.
// 0: a constrained gap needing more than PRRAX_GAP_MAX_SUB (the caller rejects it).
__device__ __forceinline__ int prrtc_gap_substeps(const float* prev, const float* wp, float gap,
                                                  const float* cons) {
    int n = max(1, static_cast<int>(ceilf(gap * PRRAX_RESOLUTION)));
    if (!cons) return min(PRRAX_GAP_MAX_SUB, n);
    n = max(n, static_cast<int>(ceilf(prrax_cons::tip_motion(cons, prev, wp) / PRRAX_EE_STEP_M)));
    return n > PRRAX_GAP_MAX_SUB ? 0 : n;
}

// One thread (or one part of a split check): sweeps the gap prev -> wp as described above.
// Inner substeps are interpolated (and, under a TSR, projected and drift-checked); the last
// substep is wp itself, unprojected. cons == nullptr: unconstrained. lo/hi: joint limits.
__device__ __noinline__ bool prrtc_gap_invalid(const float* prev, const float* wp, int dim,
                                               const CollisionContext& ctx, int part, int lanes,
                                               const float* cons, const float* lo,
                                               const float* hi) {
    float d2 = 0.f;
    for (int k = 0; k < dim; ++k) {
        const float e = wp[k] - prev[k];
        d2 += e * e;
    }
    const float gap = sqrtf(d2);
    const int n = prrtc_gap_substeps(prev, wp, gap, cons);
    if (n == 0) return true;
    const float max_drift2 = 4.f * (gap / n) * (gap / n);
    float x[CONFIG_DIM_MAX], lin[CONFIG_DIM_MAX];
    for (int s = 1; s < n; ++s) {
        const float t = static_cast<float>(s) / n;
        for (int k = 0; k < dim; ++k) x[k] = lin[k] = prev[k] + t * (wp[k] - prev[k]);
        if (cons) {  // the state on the manifold is checked, not the straight chord's
            if (!prrax_cons::tsr_project(cons, x, lo, hi)) return true;
            if (prrax_cons::sq_dist(x, lin) >= max_drift2) return true;
        }
        if (prrtc_config_in_collision(x, ctx, part, lanes)) return true;
    }
    for (int k = 0; k < dim; ++k) x[k] = wp[k];
    return prrtc_config_in_collision(x, ctx, part, lanes);
}

// Parts a curve's sample interval a -> b is cut into for its collision check: one per
// PRRAX_EE_STEP_M of constrained-point motion under a TSR (the samples are already at
// PRRAX_RESOLUTION). prrtc_spline.cuh / prrtc_blend.cuh evaluate the curve itself at the cuts.
__device__ __forceinline__ int prrax_curve_parts(const float* a, const float* b,
                                                 const float* cons) {
    if (!(cons[CONS_N] > 0.f)) return 1;
    return max(1, static_cast<int>(ceilf(prrax_cons::tip_motion(cons, a, b) / PRRAX_EE_STEP_M)));
}

// Cooperative SIMT coarse→fine edge check (Phase B, source-pRRTC style). The block's
// threads form groups of PRRTC_CC_LANES lanes; each group validates one interpolated
// waypoint at a time (looping to cover all W waypoints of the edge). Lane 0 computes the
// shared FK transforms once per waypoint; the lanes then split the coarse spheres, fine
// spheres of "dirty" links, and self pairs among themselves and bail the whole group on
// the first hit via a warp-collective vote. Sets *any_collision_sh on any collision.
// Collective: every block thread must call this (it distributes waypoints across groups).
__device__ __noinline__ void prrtc_edge_cc_cooperative(
    const float* __restrict__ base, const float* __restrict__ delta, int dim, int W,
    const CollisionContext& ctx,
    float* __restrict__ cc_group_T,  // shared scratch [n_groups * PRRAX_CC_X] (fused frames)
    int* __restrict__ any_collision_sh,
    const float* __restrict__ waypoints = nullptr,  // [W * CONFIG_DIM_MAX]; else base + t * delta
    const float* __restrict__ cons = nullptr,       // constrained: gap substeps are projected
    const float* __restrict__ lo = nullptr, const float* __restrict__ hi = nullptr) {
    const int tid = threadIdx.x;
    const int lane = tid & (PRRTC_CC_LANES - 1);
    const int group = tid / PRRTC_CC_LANES;
    const int n_groups = blockDim.x / PRRTC_CC_LANES;
    if (n_groups == 0 || group >= n_groups) return;

    const int lane_in_warp = tid & (WARP_SIZE - 1);
    // This group's lanes within the warp: PRRTC_CC_LANES consecutive bits.
    const unsigned group_mask = ((1u << PRRTC_CC_LANES) - 1u)
                                << ((lane_in_warp / PRRTC_CC_LANES) * PRRTC_CC_LANES);
    const int group_lane0 = (lane_in_warp / PRRTC_CC_LANES) * PRRTC_CC_LANES;

    float* myT = &cc_group_T[group * PRRAX_CC_X];
    // Straight unconstrained edges come with W at the resolution: each waypoint is one item.
    const bool sweep = waypoints != nullptr || cons != nullptr;
    const int n_sub = sweep ? PRRAX_GAP_MAX_SUB : 1;

    // Group g sweeps the gap from waypoint w-1 (base for w = 0) to waypoint w as
    // prrtc_gap_invalid does (VAMP's resolution): substeps s = 1..n, s = n the waypoint itself.
    int last_w = -1, n = 1;
    for (int item = group;; item += n_groups) {
        // Uniform early-out: lane 0 reads the shared flag, broadcasts to the group so all
        // lanes branch identically (keeps __syncwarp/__shfl well-formed).
        int stop = 0;
        if (lane == 0) stop = (atomicAdd(any_collision_sh, 0) != 0) ? 1 : 0;
        stop = __shfl_sync(group_mask, stop, group_lane0);
        if (stop) break;
        // Work item -> (waypoint w, substep s): n_sub slots per gap, the unused ones skipped.
        const int w = item / n_sub, s = item % n_sub + 1;
        if (w >= W) break;

        float interp[CONFIG_DIM_MAX], prev[CONFIG_DIM_MAX];
        if (waypoints) {
            for (int d = 0; d < dim; ++d) interp[d] = waypoints[w * CONFIG_DIM_MAX + d];
            for (int d = 0; d < dim; ++d)
                prev[d] = w == 0 ? base[d] : waypoints[(w - 1) * CONFIG_DIM_MAX + d];
        } else {
            edge_point(base, delta, static_cast<float>(w + 1) / static_cast<float>(W), interp);
            edge_point(base, delta, static_cast<float>(w) / static_cast<float>(W), prev);
        }
        float d2 = 0.f;
        for (int d = 0; d < dim; ++d) {
            const float e = interp[d] - prev[d];
            d2 += e * e;
        }
        const float gap = sqrtf(d2);
        if (sweep && w != last_w) {  // once per gap, on lane 0
            if (lane == 0) n = prrtc_gap_substeps(prev, interp, gap, cons);
            n = __shfl_sync(group_mask, n, group_lane0);
            last_w = w;
        }
        if (n == 0) {
            if (lane == 0) atomicOr(any_collision_sh, 1);
            break;
        }
        if (s > n) continue;  // group-uniform: past this gap's substeps
        int bad = 0;
        if (lane == 0) {
            if (s < n) {
                float lin[CONFIG_DIM_MAX];
                const float t = static_cast<float>(s) / n;
                for (int d = 0; d < dim; ++d)
                    interp[d] = lin[d] = prev[d] + t * (interp[d] - prev[d]);
                if (cons)
                    bad = !prrax_cons::tsr_project(cons, interp, lo, hi) ||
                          prrax_cons::sq_dist(interp, lin) >= 4.f * (gap / n) * (gap / n);
            }
            if (!bad) prrax::fused_frames(interp, myT);
        }
        bad = __shfl_sync(group_mask, bad, group_lane0);
        if (bad) {
            if (lane == 0) atomicOr(any_collision_sh, 1);
            continue;
        }
        __syncwarp(group_mask);

        // Coarse pre-pass: lanes split coarse spheres, build a per-group dirty bitmask.
        unsigned long long dirty = 0ull;
        for (int k = lane; k < prrax::n_coarse; k += PRRTC_CC_LANES) {
            if (!prrax::kCoarseWorld[k]) continue;
            float wp[3];
            prrax::fused_coarse_centre(myT, k, wp);
            if (prrtc_sphere_vs_world(ctx, wp[0], wp[1], wp[2], prrax::kCoarseRadius[k]))
                dirty |= (1ull << k);
        }
        for (int off = PRRTC_CC_LANES / 2; off > 0; off >>= 1)
            dirty |= __shfl_xor_sync(group_mask, dirty, off);

        // Fine world refine: lanes split the fine spheres of dirty groups, warp early-out.
        bool hit = false;
        for (int k = 0; k < prrax::n_coarse; ++k) {
            if (!((dirty >> k) & 1ull)) continue;
            const int s = prrax::kFineOffsets[k];
            const int e = prrax::kFineOffsets[k + 1];
            for (int rs = s + lane; rs < e; rs += PRRTC_CC_LANES) {
                if (!prrax::kSphereWorld[rs]) continue;
                float wp[3];
                prrax::fused_centre(myT, rs, wp);
                if (prrtc_sphere_vs_world(ctx, wp[0], wp[1], wp[2], prrax::kSphereRadius[rs])) {
                    hit = true;
                    break;
                }
            }
            if (__any_sync(group_mask, hit)) {
                hit = true;
                break;
            }
        }

        // Self-collision: lanes split coarse self pairs; refine fine pairs when coarse touches.
        if (!hit) {
            bool self_hit = false;
            for (int p = lane; p < prrax::n_coarse_self_pairs; p += PRRTC_CC_LANES) {
                const int ci = prrax::kCoarseSelfPairs[p * 2 + 0];
                const int cj = prrax::kCoarseSelfPairs[p * 2 + 1];
                if (ci < 0 || cj < 0 || ci >= prrax::n_coarse || cj >= prrax::n_coarse) continue;
                float a[3], b[3];
                prrax::fused_coarse_centre(myT, ci, a);
                prrax::fused_coarse_centre(myT, cj, b);
                if (sphere_sphere_dist(a[0], a[1], a[2], prrax::kCoarseRadius[ci], b[0], b[1], b[2],
                                       prrax::kCoarseRadius[cj]) > 0.0f)
                    continue;
                const int qs = prrax::kSelfPairRanges[p * 2 + 0];
                const int qe = prrax::kSelfPairRanges[p * 2 + 1];
                for (int q = qs; q < qe; ++q) {
                    const int i = prrax::kSelfPairs[q * 2 + 0];
                    const int j = prrax::kSelfPairs[q * 2 + 1];
                    if (i < 0 || j < 0 || i >= prrax::n_spheres || j >= prrax::n_spheres) continue;
                    float pi[3], pj[3];
                    prrax::fused_centre(myT, i, pi);
                    prrax::fused_centre(myT, j, pj);
                    if (sphere_sphere_dist(pi[0], pi[1], pi[2], prrax::kSphereRadius[i], pj[0],
                                           pj[1], pj[2], prrax::kSphereRadius[j]) <= 0.0f) {
                        self_hit = true;
                        break;
                    }
                }
                if (self_hit) break;
            }
            hit = __any_sync(group_mask, self_hit);
        }

        if (hit && lane == 0) atomicOr(any_collision_sh, 1);
        __syncwarp(group_mask);
    }
}

#ifdef PRRAX_EDGE_TRACED
// Mode 4's cooperative scratch (warp / block tier): per block, the tier's tables, then its scratch
// (one per warp for the warp tier). Global memory: the layouts overflow shared memory at these
// sizes. Set by prrax_plan_raw; unused by the thread tier.
__device__ float* prrax_edge_scratch_g;
__device__ __forceinline__ int prrax_edge_units() {
    return PRRAX_EDGE_TIER == 1 ? (blockDim.x >> 5) : 1;
}
__device__ __forceinline__ size_t prrax_edge_stride() {
    return (size_t)prrax::edge_tables + (size_t)prrax_edge_units() * prrax::edge_smem;
}
__device__ __forceinline__ float* prrax_edge_block_scratch() {
    return PRRAX_EDGE_TIER == 0 ? nullptr : prrax_edge_scratch_g + blockIdx.x * prrax_edge_stride();
}
#endif

// Main pRRTC planning kernel — aligned with pRRTC parallel semantics.
//
// Each CUDA block is an independent explorer (like pRRTC's num_new_configs blocks).
// The kernel is launched with gridDim.x == num_new_samples blocks, each running a
// persistent while-loop that processes ONE sample per iteration.
//
// Alignment with pRRTC:
//   - Per-block Halton state with LCG-shuffled prime bases (pRRTC uses curand shuffle)
//   - SIMT parallel nearest-neighbor search via shared-memory tree reduction
//   - Parallel edge collision check: each thread independently checks one interpolated
//     waypoint along the extend/connect edge, then atomicOr reduces to a pass/fail
//   - Atomic tree_sizes and completed counters (pRRTC uses device-global atomics)
//   - Per-block local iteration counter (pRRTC: per-block stack variable)
//   - Balance mode uses blockIdx.x ratio (pRRTC: blockIdx.x / num_new_configs ratio)
//
// Remaining gap vs pRRTC: collision model (sphere-only FK vs robot-specific approx+exact
// pipeline). The per-thread FK is fully independent (stack-allocated T_world), so all
// PRRTC_BLOCK_THREADS threads genuinely run collision checks in parallel.
__device__ void plan_problem(
    int bid,                                 // this block's index (seeds sampling and balance)
    int* __restrict__ work,                  // [1] the problem's iterations so far (all blocks)
    unsigned long long* __restrict__ t_end,  // [1] solve time (globaltimer)
    float* __restrict__ tree_a_configs,      // [dim, max_nodes] SoA - start tree
    float* __restrict__ tree_b_configs,      // [dim, max_nodes] SoA - goal tree
    int* __restrict__ tree_a_parents,        // [max_nodes]
    int* __restrict__ tree_b_parents,        // [max_nodes]
    float* __restrict__ tree_a_radii,        // [max_nodes]
    float* __restrict__ tree_b_radii,        // [max_nodes]
    float* __restrict__ edge_wps_a,  // [max_nodes, W-1, dim] constrained edges' interior waypoints
    float* __restrict__ edge_wps_b,
    const float* __restrict__ min_vals,      // [dim]
    const float* __restrict__ max_vals,      // [dim]
    int* __restrict__ tree_sizes,            // [2] atomic allocation counters
    int* __restrict__ completed,             // [2] write-completion counters
    int* __restrict__ iter_count,            // [1] output: max iterations reached
    int* __restrict__ connection_info,       // [3] [a_idx, b_idx, expand_tree_id]
    int* __restrict__ solved_out,            // [1] planner solved flag
    CollisionContext ctx_in,                 // world pointers; counts from world_counts
    const float* __restrict__ world_counts,  // [4] spheres, capsules, boxes, halfspaces (exact floats)
    int max_iterations, float step_size,
    int num_new_samples,  // nominal blocks per problem (budget, balance)
    int balance_mode, float tree_ratio, int dynamic_domain, float dd_alpha, float dd_radius,
    float dd_min_radius,
    int dim_arg,  // = grim::robot::n_q (checked by prrax_plan_raw)
    int max_nodes, int granularity,
    const float* __restrict__ constraints,  // [PRRAX_CONS_SIZE]; n = 0 => unconstrained
    float* __restrict__ tree_a_cost,        // [max_nodes] cost-to-come (edge chord lengths)
    float* __restrict__ tree_b_cost,
    float best_cost,  // AO-x: find a path cheaper than this; FLT_MAX = any path
    int num_goals,
    float* wp_sh,                   // shared [granularity * CONFIG_DIM_MAX]: an edge's waypoints
    float* cc_group_T,              // shared edge-check scratch (prrax_plan_smem_floats)
    const FastWorld* fw = nullptr,  // set: unconstrained edges use the warp checker on it
    float* fw_X = nullptr,      // warp 0's FK scratch for it ([12 * (frames + 1)][32]; may alias
                                // cc_group_T: one edge check at a time), or nullptr
    bool block_budget = false,  // the launch plans only this problem: each block counts its
                                // own max_iterations (no shared work counter to contend on)
    int sampler = 1             // 0: pRRTC's Halton (per-block shuffled prime bases);
                                // 1: Cranley-Patterson-shifted Halton (shared bases)
) {
    // Thread model: the whole block calls this and every thread must reach each
    // __syncthreads() below, so all early returns are block-uniform (decided from shared
    // state). Scalar bookkeeping (sampling, tree allocation, counters) runs on tid 0; nearest-
    // neighbour search, edge checks and node writes are spread over the block's threads.
    const int tid = threadIdx.x;
    // Configurations have the robot's actuated joints: compile-time, so the per-dimension
    // loops (nearest neighbour, interpolation) unroll.
    constexpr int dim = grim::robot::n_q;
    (void)dim_arg;
    __shared__ CollisionContext ctx_sh;
    if (tid == 0) {
        ctx_sh = ctx_in;
        ctx_sh.n_world_spheres = static_cast<int>(world_counts[0]);
        ctx_sh.n_world_capsules = static_cast<int>(world_counts[1]);
        ctx_sh.n_world_boxes = static_cast<int>(world_counts[2]);
        ctx_sh.n_world_halfspaces = static_cast<int>(world_counts[3]);
        ctx_sh.enabled =
            (prrax::n_spheres > 0 &&
             (world_counts[0] > 0.f || world_counts[1] > 0.f || world_counts[2] > 0.f ||
              world_counts[3] > 0.f || has_heightmap(ctx_in.heightmap) || prrax::n_self_pairs > 0))
                ? 1
                : 0;
    }
    __syncthreads();
    const CollisionContext& collision_ctx = ctx_sh;

    // --- Shared memory ---
    // Per-block Halton state (like pRRTC's per-block HaltonState)
    __shared__ int halton_st[CONFIG_DIM_MAX];
    __shared__ int prime_order[CONFIG_DIM_MAX];
    __shared__ unsigned rng_sh;  // xorshift: AO-x cost budget, PHS radius, goal pick
    __shared__ int vamp_tree_id;

    // Sample and candidate configs
    __shared__ float sample_sh[CONFIG_DIM_MAX];
    __shared__ float cfg_candidate_sh[CONFIG_DIM_MAX];

    // Connect phase state
    __shared__ float curr_cfg_sh[CONFIG_DIM_MAX];  // current position stepping toward NN
    __shared__ float vec_sh[CONFIG_DIM_MAX];       // per-step vector toward connect NN

    // Scalar communication between tid==0 and all threads
    __shared__ int t_tree_id_sh, o_tree_id_sh;
    __shared__ int nearest_idx_sh;
    __shared__ bool should_skip_sh;
    __shared__ int new_idx_sh;
    __shared__ int connect_nearest_idx_sh;
    __shared__ int n_extensions_sh;
    __shared__ int extension_parent_sh;
    __shared__ int ext_idx_sh;
    __shared__ int any_collision_sh;  // atomicOr target for per-thread CC results

    // Manifold constraints (prrtc_constraint.cuh): parameters, the projected waypoints of the
    // current edge, its start, and the connect target.
    __shared__ float cons_sh[PRRAX_CONS_SIZE];
    __shared__ float near_sh[CONFIG_DIM_MAX];
    __shared__ float target_sh[CONFIG_DIM_MAX];
    __shared__ int cflag_sh;
    __shared__ int new_base_sh;
    // AO-x (Hauser & Zhou; MR. POP / pAORRTC): the sample's cost budget, the candidate's
    // cost-to-come, and the connect's cost so far.
    __shared__ float c_rand_sh, g_new_sh, conn_g_sh;
    for (int i = tid; i < PRRAX_CONS_SIZE; i += blockDim.x) cons_sh[i] = constraints[i];

    // Phase B cooperative-CC scratch: per-group shared FK transforms + shared edge endpoints.
    __shared__ float cc_delta_sh[CONFIG_DIM_MAX];
    // Cooperative path is selected once: coarse model present, FK fits the shared buffer,
    // and the block is wide enough to form lane-groups. Uniform across the block.
    const bool cc_coop = (collision_ctx.collision_mode == 3 && prrax::coarse_enabled &&
                          prrax::n_fused_frames <= PRRAX_CC_MAX_FRAMES &&
                          static_cast<int>(blockDim.x) >= PRRTC_CC_LANES);

    // Initialize per-block Halton with shuffled primes.
    // Block 0 uses canonical ordering; other blocks are shuffled.
    if (tid == 0) {
        for (int d = 0; d < CONFIG_DIM_MAX; ++d) prime_order[d] = kHaltonPrimes[d];
        if (bid != 0) {
            // Fisher-Yates shuffle with a simple LCG seeded by block index
            unsigned int rng = bid * 1664525u + 1013904223u;
            for (int i = CONFIG_DIM_MAX - 1; i > 0; --i) {
                rng = rng * 1664525u + 1013904223u;
                const int j = static_cast<int>(rng % static_cast<unsigned int>(i + 1));
                const int tmp = prime_order[i];
                prime_order[i] = prime_order[j];
                prime_order[j] = tmp;
            }
        }
        for (int d = 0; d < CONFIG_DIM_MAX; ++d) {
            // pRRTC starts each dimension stream at its first Halton sample.
            halton_st[d] = 1 + (best_cost < FLT_MAX ? (__float_as_int(best_cost) & 0xffff) : 0);
        }
        vamp_tree_id = 0;
        rng_sh = (bid + 1) * 2654435761u ^ __float_as_uint(best_cost);
    }
    __syncthreads();
    const bool constrained = cons_sh[CONS_N] > 0.0f;
    // W = granularity waypoints per constrained edge (unconstrained: from the edge's length).
    const int W = granularity;
    unsigned proj_calls = 0;  // per-block counter seeding the McVAMP steer perturbations
    const bool ao = best_cost < FLT_MAX;

    // tid 0 helpers. Uniform in (0, 1).
    auto rand01 = [&]() -> float {
        rng_sh ^= rng_sh << 13;
        rng_sh ^= rng_sh >> 17;
        rng_sh ^= rng_sh << 5;
        return (static_cast<float>(rng_sh >> 8) + 0.5f) * (1.0f / 16777216.0f);
    };
    // Admissible cost-to-go heuristic: distance from q to tree t's nearest root.
    auto root_dist = [&](int t, const float* q) -> float {
        const float* cfgs = (t == 0) ? tree_a_configs : tree_b_configs;
        float best = FLT_MAX;
        for (int r = 0; r < (t == 0 ? 1 : num_goals); ++r) {
            float dsq = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float e = cfgs[d * max_nodes + r] - q[d];
                dsq += e * e;
            }
            best = fminf(best, dsq);
        }
        return sqrtf(best);
    };

    // Collision check of an edge: unconstrained, n = ceil(|delta| * PRRAX_RESOLUTION) waypoints
    // base + (w+1)/n * delta (VAMP/CRAB's resolution; the threads loop over them); constrained,
    // the W projected waypoints in wp_sh with their gap sweeps. Collective; true if any collides.
    __shared__ int sweep_n_sh[PRRAX_W_MAX], sweep_off_sh[PRRAX_W_MAX + 1];
#ifdef PRRAX_EDGE_TRACED
    __shared__ float edge_m_sh[PRRTC_BLOCK_THREADS_MAX];  // mode 4: one margin per waypoint slot
#endif
    auto edge_in_collision = [&](const float* base, const float* delta) -> bool {
        // A solved problem needs no more checks: report the edge as blocked, so the block
        // falls through to its next stop check.
        if (tid == 0) any_collision_sh = volatile_load(solved_out) != 0;
        __syncthreads();
        if (any_collision_sh) return true;
        int n_wp = W;
        if (!constrained) {
            float l2 = 0.f;
            for (int d = 0; d < dim; ++d) l2 += delta[d] * delta[d];
            n_wp = max(1, static_cast<int>(ceilf(sqrtf(l2) * PRRAX_RESOLUTION)));
        }
#ifdef PRRAX_EDGE_TRACED
        if (!constrained && collision_ctx.collision_mode == 4) {
            // Mode 4: the whole waypoint check traced by mantis (prrax::edge_margin, no early exit
            // inside a waypoint). A round covers `per_round` waypoints; every thread joins every
            // call (the cooperative tiers need the whole warp / block), past-the-end slots repeat
            // the last waypoint and do not vote.
#if PRRAX_EDGE_TIER == 0
            const int per_round = blockDim.x, slot = tid;
#elif PRRAX_EDGE_TIER == 1
            const int per_round = (blockDim.x >> 5) * PRRAX_EDGE_P,
                      slot = (tid >> 5) * PRRAX_EDGE_P + (tid & 31) / (32 / PRRAX_EDGE_P);
#else
            const int per_round = PRRAX_EDGE_P, slot = (tid & 31) / (32 / PRRAX_EDGE_P);
#endif
            float* eb = prrax_edge_block_scratch();
            float* s = eb + prrax::edge_tables +
                       (PRRAX_EDGE_TIER == 1 ? (tid >> 5) : 0) * prrax::edge_smem;
            for (int k0 = 0; k0 < n_wp; k0 += per_round) {
                const int k = min(k0 + slot, n_wp - 1);
                prrax::edge_margin(base, delta,
                                   static_cast<float>(k + 1) / static_cast<float>(n_wp),
                                   collision_ctx.world_spheres, collision_ctx.world_capsules,
                                   collision_ctx.world_boxes, collision_ctx.world_halfspaces,
                                   &edge_m_sh[slot], s, eb);
                __syncthreads();  // the cooperative tiers end without a barrier
                const bool bad = k0 + slot < n_wp && edge_m_sh[slot] <= 0.f;
                if (__syncthreads_or(bad)) {
                    if (tid == 0) any_collision_sh = 1;
                    break;
                }
            }
        } else
#endif
            if (!constrained && fw != nullptr) {
            // Warp checker: each warp takes 32 consecutive waypoints a round (a lane each), its
            // lanes walking the coarse groups tip to root together and voting at each.
            const int warp = tid >> 5, lane = tid & 31;
            for (int k0 = 0; k0 < n_wp; k0 += blockDim.x) {
                const int w0 = k0 + warp * 32, active = min(32, n_wp - w0);
                int rc = 0;
                if (active > 0 && lane < active) {
                    const unsigned mask = active == 32 ? 0xffffffffu : ((1u << active) - 1u);
                    float x[CONFIG_DIM_MAX];
                    edge_point(base, delta,
                               static_cast<float>(w0 + lane + 1) / static_cast<float>(n_wp), x);
                    rc = prrtc_fkcc_warp(x, *fw, mask, (warp == 0 && fw_X) ? fw_X + lane : nullptr);
                }
                if (__syncthreads_or(rc != 0)) {
                    if (tid == 0) any_collision_sh = 1;
                    break;
                }
            }
        } else if (cc_coop) {
            prrtc_edge_cc_cooperative(base, delta, dim, n_wp, collision_ctx, cc_group_T,
                                      &any_collision_sh, constrained ? wp_sh : nullptr,
                                      constrained ? cons_sh : nullptr, min_vals, max_vals);
        } else if (!constrained) {
            // PRRAX_WP_LANES threads per waypoint split its check; blockDim / lanes waypoints
            // per round, stopping at the first round with a hit.
            const int L = PRRAX_WP_LANES, total = n_wp * L;
            float x[CONFIG_DIM_MAX];
            for (int k0 = 0; k0 < total; k0 += blockDim.x) {
                const int k = k0 + tid;
                bool bad = false;
                if (k < total) {
                    edge_point(base, delta,
                               static_cast<float>(k / L + 1) / static_cast<float>(n_wp), x);
                    bad = prrtc_config_in_collision(x, collision_ctx, k % L, L);
                }
                if (__syncthreads_or(bad)) {
                    if (tid == 0) any_collision_sh = 1;
                    break;
                }
            }
        } else {
            // VAMP's order, block-parallel. Round 0: the W waypoints (waypoint tid % W, lane
            // tid / W of blockDim / W checks its share of the pairs); any hit rejects the edge. Then the gap
            // sweep as a flat list of substeps over all gaps, PRRAX_SWEEP_LANES threads per
            // substep, one substep per thread group per round, stopping at the first failure.
            auto point = [&](int w, float* out) {  // waypoint w (-1: base)
                if (w < 0) {
                    for (int d = 0; d < dim; ++d) out[d] = base[d];
                    return;
                }
                if (constrained) {
                    for (int d = 0; d < dim; ++d) out[d] = wp_sh[w * CONFIG_DIM_MAX + d];
                    return;
                }
                edge_point(base, delta, static_cast<float>(w + 1) / static_cast<float>(W), out);
            };
            const int slot = tid % W, lanes = blockDim.x / W;
            float x[CONFIG_DIM_MAX], prev[CONFIG_DIM_MAX];
            point(slot, x);
            bool bad =
                tid < W * lanes && prrtc_config_in_collision(x, collision_ctx, tid / W, lanes);
            if (tid < W) {
                point(tid - 1, prev);
                const float gap = sqrtf(prrax_cons::sq_dist(prev, x));
                sweep_n_sh[tid] = prrtc_gap_substeps(prev, x, gap, constrained ? cons_sh : nullptr);
                bad |= sweep_n_sh[tid] == 0;
            }
            if (__syncthreads_or(bad)) {
                if (tid == 0) any_collision_sh = 1;
            } else {
                if (tid == 0) {  // substeps s = 1..n-1 of gap w are items off[w] .. off[w+1]-1
                    int acc = 0;
                    for (int w = 0; w < W; ++w) {
                        sweep_off_sh[w] = acc;
                        acc += sweep_n_sh[w] - 1;
                    }
                    sweep_off_sh[W] = acc;
                }
                __syncthreads();
                const int total = sweep_off_sh[W];
                const int L = PRRAX_SWEEP_LANES, units = blockDim.x / L, unit = tid / L,
                          part = tid % L;
                for (int k0 = 0; k0 < total; k0 += units) {
                    const int k = k0 + unit;
                    bad = false;
                    if (k < total) {
                        int w = 0;
                        while (sweep_off_sh[w + 1] <= k) ++w;
                        const int n = sweep_n_sh[w], s = k - sweep_off_sh[w] + 1;
                        float lin[CONFIG_DIM_MAX];
                        point(w - 1, prev);
                        point(w, x);
                        const float t = static_cast<float>(s) / n;
                        for (int d = 0; d < dim; ++d)
                            x[d] = lin[d] = prev[d] + t * (x[d] - prev[d]);
                        if (constrained) {
                            const float sub = sqrtf(prrax_cons::sq_dist(prev, x)) / s;  // |gap| / n
                            bad = !prrax_cons::tsr_project(cons_sh, x, min_vals, max_vals) ||
                                  prrax_cons::sq_dist(x, lin) >= 4.f * sub * sub;
                        }
                        if (!bad)
                            bad = prrtc_config_in_collision(x, collision_ctx, L > 1 ? part : -1, L);
                    }
                    if (__syncthreads_or(bad)) {
                        if (tid == 0) any_collision_sh = 1;
                        break;
                    }
                }
            }
        }
        __syncthreads();
        return any_collision_sh != 0;
    };

    // Append an edge to t_tree from `parent`: one node at its end (cfg, or for a constrained
    // edge the last projected waypoint). A constrained edge's W-1 interior waypoints go to
    // edge_wps[node] (expanded into the path on the host), keeping the searched tree small.
    // Collective; returns the new node's index, or -1 when the tree is full.
    auto append_edge = [&](int t_tree, int parent, const float* cfg, float g) -> int {
        float* cfgs = (t_tree == 0) ? tree_a_configs : tree_b_configs;
        float* costs = (t_tree == 0) ? tree_a_cost : tree_b_cost;
        int* parents = (t_tree == 0) ? tree_a_parents : tree_b_parents;
        float* radii = (t_tree == 0) ? tree_a_radii : tree_b_radii;
        float* wps = (t_tree == 0) ? edge_wps_a : edge_wps_b;
        if (tid == 0) {
            const int idx = atomicAdd(&tree_sizes[t_tree], 1);
            if (idx >= max_nodes) {
                atomicCAS(solved_out, 0, -1);
                new_base_sh = -1;
            } else {
                new_base_sh = idx;
                radii[idx] = FLT_MAX;
                costs[idx] = g;
            }
        }
        __syncthreads();
        const int node = new_base_sh;
        if (node < 0) return -1;
        if (tid < dim)
            cfgs[tid * max_nodes + node] =
                constrained ? wp_sh[(W - 1) * CONFIG_DIM_MAX + tid] : cfg[tid];
        if (constrained)
            for (int i = tid; i < (W - 1) * dim; i += blockDim.x)
                wps[((size_t)node * (W - 1) + i / dim) * dim + i % dim] =
                    wp_sh[(i / dim) * CONFIG_DIM_MAX + i % dim];
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            // Publish last: other blocks' searches skip a node until its parent is set.
            atomicExch(&parents[node], parent);
            atomicAdd(&completed[t_tree], 1);
        }
        return node;
    };

    // Greedy connect from node from_idx (config from_cfg, shared) of t_tree to its nearest
    // node in the other tree: steps of step_size, each collision-checked and appended. A
    // constrained step is projected onto the manifold (McVAMP's connect: up to
    // 2 * ceil(d / step) + 2 steps, reached within connect_eps). Collective; true if it
    // connected (connection_info written).
    __shared__ int conn_stop_sh;
    // AO-x: only nodes through which the path stays under best_cost (from_g = from_idx's cost).
    auto connect_from = [&](int t_tree, int from_idx, const float* from_cfg, float from_g) -> bool {
        const int o_tree = 1 - t_tree;
        const float* o_cfgs = (o_tree == 0) ? tree_a_configs : tree_b_configs;
        const float* o_cost = (o_tree == 0) ? tree_a_cost : tree_b_cost;
        // Fresh completed count for o_tree — more nodes may have been added by other blocks.
        const int comp_o_conn = volatile_load(&completed[o_tree]);

        float local_min_sq2 = FLT_MAX;
        int local_near2 = 0;
        const int* o_parents = (o_tree == 0) ? tree_a_parents : tree_b_parents;
        for (int i = tid; i < comp_o_conn; i += blockDim.x) {
            if (volatile_load(&o_parents[i]) < 0) continue;  // claimed, not yet written
            float dsq = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float diff = __ldcg(&o_cfgs[d * max_nodes + i]) - from_cfg[d];
                dsq += diff * diff;
            }
            if (dsq < local_min_sq2 &&
                (!ao || __ldcg(&o_cost[i]) + sqrtf(dsq) < best_cost - from_g)) {
                local_min_sq2 = dsq;
                local_near2 = i;
            }
        }
        prrax_block_argmin(local_min_sq2, local_near2);

        if (local_min_sq2 == FLT_MAX) return false;  // AO-x: no node within the budget
        if (tid == 0) {
            const float cd = sqrtf(local_min_sq2);
            connect_nearest_idx_sh = local_near2;
            conn_g_sh = from_g;
            // n_extensions = ceil(dist / step_size); 0 means already touching (immediate connect)
            int n_ext = 0;
            if (step_size > 1e-8f && cd > 1e-8f) {
                n_ext = static_cast<int>(ceilf(cd / step_size));
            }
            // Constrained steps follow the manifold, so allow detours up to twice the count.
            n_extensions_sh = constrained ? 2 * n_ext + 2 : n_ext;
            extension_parent_sh = from_idx;
            // Direction vector for one extension step (matches pRRTC's vec computation)
            for (int d = 0; d < dim; ++d) {
                curr_cfg_sh[d] = from_cfg[d];
                target_sh[d] = __ldcg(&o_cfgs[d * max_nodes + connect_nearest_idx_sh]);
                vec_sh[d] =
                    (n_ext > 0) ? (target_sh[d] - from_cfg[d]) / static_cast<float>(n_ext) : 0.0f;
            }
        }
        __syncthreads();

        // Unconstrained: n_extensions fixed steps of vec. Constrained: project each step onto
        // the manifold; stop when it reaches the target or a step fails.
        bool extension_failed = false;
        for (int ext = 0; ext < n_extensions_sh; ++ext) {
            // Leave as soon as another block has solved the problem (block-uniform).
            if (tid == 0) conn_stop_sh = volatile_load(solved_out) != 0;
            __syncthreads();
            if (conn_stop_sh) {
                extension_failed = true;
                break;
            }
            if (constrained) {
                const float eps = cons_sh[CONS_CONNECT_EPS];
                const float d_curr = prrax_cons::sq_dist(curr_cfg_sh, target_sh);
                if (d_curr < eps * eps) break;  // reached
                // A step that does not get closer abandons the connect: on the GPU a wandering
                // connect is slower than a fresh sample (measured).
                if (!prrax_cons::constrained_extend(cons_sh, curr_cfg_sh, target_sh, step_size,
                                                    min_vals, max_vals, wp_sh, &cflag_sh, bid,
                                                    proj_calls++, solved_out, W) ||
                    prrax_cons::sq_dist(wp_sh + (W - 1) * CONFIG_DIM_MAX, target_sh) >= d_curr) {
                    extension_failed = true;
                    break;
                }
            }
            if (edge_in_collision(curr_cfg_sh, vec_sh)) {
                extension_failed = true;
                break;
            }

            // Advance (vec for unconstrained, the projected end for constrained) and append.
            __syncthreads();
            if (tid == 0) {
                float len = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    const float next = constrained ? wp_sh[(W - 1) * CONFIG_DIM_MAX + d]
                                                   : curr_cfg_sh[d] + vec_sh[d];
                    len += (next - curr_cfg_sh[d]) * (next - curr_cfg_sh[d]);
                    curr_cfg_sh[d] = next;
                }
                conn_g_sh += sqrtf(len);
                // AO-x: a (constrained) detour that can no longer beat best_cost ends the connect.
                cflag_sh = ao && conn_g_sh + sqrtf(prrax_cons::sq_dist(curr_cfg_sh, target_sh)) +
                                         __ldcg(&o_cost[connect_nearest_idx_sh]) >=
                                     best_cost;
            }
            __syncthreads();
            if (cflag_sh) {
                extension_failed = true;
                break;
            }
            const int eidx = append_edge(t_tree, extension_parent_sh, curr_cfg_sh, conn_g_sh);
            if (eidx < 0) {
                extension_failed = true;
                break;
            }
            if (tid == 0) extension_parent_sh = eidx;
            __syncthreads();
        }
        if (constrained && !extension_failed) {
            const float eps = cons_sh[CONS_CONNECT_EPS];
            extension_failed = prrax_cons::sq_dist(curr_cfg_sh, target_sh) >= eps * eps;
        }
        if (extension_failed) return false;

        if (atomicCAS(solved_out, 0, 1) == 0) {
            *t_end = globaltimer_ns();
            // extension_parent_sh = last node added in t_tree (at the connect point)
            // connect_nearest_idx_sh = NN in o_tree
            connection_info[t_tree] = extension_parent_sh;
            connection_info[o_tree] = connect_nearest_idx_sh;
            connection_info[2] = t_tree;
        }
        return true;
    };

    // Block-uniform "is this problem done?" (solved, failed, or out of budget): every thread
    // must leave together, since the caller synchronizes the block after plan_problem.
    __shared__ int stop_sh;
    auto stopped = [&]() -> bool {
        __syncthreads();
        if (tid == 0) stop_sh = volatile_load(solved_out) != 0;
        __syncthreads();
        return stop_sh != 0;
    };

    // Per-block iteration counter on this problem (first-iteration balance), and the problem's
    // iteration count (all blocks) for reporting.
    int local_iter = 0;
    __shared__ int iters_sh;
    __shared__ int direct_sh;
    __shared__ int leave_sh;
    __shared__ float root_sh[CONFIG_DIM_MAX];
    // The block that ran the direct attempt (attempt 0) is the only one that may fail the problem
    // on budget: an out-of-budget block that did not run it just leaves, so a small budget (1 =
    // the direct connect only) can never cut the direct attempt short while it is in flight.
    bool did_direct = false;

    while (true) {
        if (stopped()) return;

        // --- Iteration accounting: the problem's budget is max_iterations per nominal block,
        // shared by however many blocks work on it (blocks move between problems). ---
        ++local_iter;
        if (tid == 0 && block_budget) {
            direct_sh = bid == 0 && local_iter == 1;
            iters_sh = local_iter;
            leave_sh = 0;
            if (local_iter > max_iterations) {
                if (atomicCAS(solved_out, 0, -1) == 0) *t_end = globaltimer_ns();
                atomicMax(iter_count, max_iterations);
            }
        } else if (tid == 0) {
            const int w = atomicAdd(work, 1);
            direct_sh = (w == 0);
            iters_sh = w / num_new_samples + 1;
            leave_sh = 0;
            if (w >= max_iterations * num_new_samples) {
                if (did_direct) {
                    if (atomicCAS(solved_out, 0, -1) == 0) *t_end = globaltimer_ns();
                    atomicMax(iter_count, max_iterations);
                } else {
                    leave_sh = 1;
                }
            }
        }
        __syncthreads();
        if (leave_sh) return;
        if (stopped()) return;

        // --- Attempt 0: the direct connection start root -> goal tree (VAMP RRTC's
        // connect_within(start, goal) before any sampling): the planner's own connect, projected
        // steps + edge checks, so an easy problem gets a straight (projected) path. ---
        if (direct_sh) {
            if (tid < dim) root_sh[tid] = tree_a_configs[tid * max_nodes];
            __syncthreads();
            connect_from(0, 0, root_sh, 0.0f);
            did_direct = true;
            continue;
        }

        // --- Sample one configuration (a thread per dimension: each has its own Halton
        // stream), then select the tree side (tid == 0) ---
        for (int d = tid; d < dim; d += blockDim.x) {
            float val;
            if (sampler == 1) {
                // Cranley-Patterson: every block runs the bases 2, 3, 5, ... (base 2 by bit
                // reversal), shifted mod 1 by a per-(block, dimension) hash.
                unsigned h = static_cast<unsigned>(bid) * 0x9e3779b9u ^
                             static_cast<unsigned>(d) * 0x85ebca6bu;
                h ^= h >> 16;
                h *= 0x85ebca6bu;
                h ^= h >> 13;
                h *= 0xc2b2ae35u;
                h ^= h >> 16;
                val = (d == 0 ? static_cast<float>(__brev(static_cast<unsigned>(halton_st[d]++))) *
                                    2.3283064365386963e-10f
                              : halton_next_runtime(kHaltonPrimes[d - 1], halton_st[d])) +
                      static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
                if (val >= 1.0f) val -= 1.0f;
            } else {
                val = halton_next_runtime(prime_order[d], halton_st[d]);  // pRRTC
            }
            sample_sh[d] = min_vals[d] + val * (max_vals[d] - min_vals[d]);
            // AO-x: Halton -> Gaussian for the direction of the informed sample below.
            if (ao) cfg_candidate_sh[d] = normcdfinvf(fminf(fmaxf(val, 1e-6f), 1.0f - 1e-6f));
        }
        __syncthreads();
        if (tid == 0) {
            // Informed sampling: uniform in the prolate hyperspheroid of paths cheaper than
            // best_cost between the start and a random goal (several goals: their union).
            const float* f1 = tree_a_configs;
            const float* f2 = tree_b_configs + (num_goals > 1 ? (rng_sh % num_goals) : 0);
            float dmin = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float e = f2[d * max_nodes] - f1[d * max_nodes];
                dmin += e * e;
            }
            dmin = sqrtf(dmin);
            if (ao && best_cost > dmin) {
                float* y = cfg_candidate_sh;
                float nrm = 0.0f;
                for (int d = 0; d < dim; ++d) nrm += y[d] * y[d];
                const float r = powf(rand01(), 1.0f / dim) * rsqrtf(fmaxf(nrm, 1e-12f));
                const float conj = sqrtf(best_cost * best_cost - dmin * dmin);
                for (int d = 0; d < dim; ++d) y[d] *= r * 0.5f * (d == 0 ? best_cost : conj);
                // Householder reflection taking e1 to the focal axis a: x = y - 2 v (v.y) / (v.v), v = e1 - a.
                float vy = 0.0f, vv = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    const float a =
                        (dmin > 1e-6f) ? (f2[d * max_nodes] - f1[d * max_nodes]) / dmin : (d == 0);
                    const float v = (d == 0) - a;
                    vy += v * y[d];
                    vv += v * v;
                }
                const float k = (vv > 1e-12f) ? 2.0f * vy / vv : 0.0f;
                for (int d = 0; d < dim; ++d) {
                    const float a =
                        (dmin > 1e-6f) ? (f2[d * max_nodes] - f1[d * max_nodes]) / dmin : (d == 0);
                    const float c = 0.5f * (f1[d * max_nodes] + f2[d * max_nodes]);
                    sample_sh[d] =
                        fminf(fmaxf(y[d] - k * ((d == 0) - a) + c, min_vals[d]), max_vals[d]);
                }
            }

            // Tree-side balance: uses bid / gridDim.x ratio, matching pRRTC's
            // per-block bid / num_new_configs assignment.
            const int size_a = volatile_load(&tree_sizes[0]);
            const int size_b = volatile_load(&tree_sizes[1]);
            const int total = size_a + size_b;
            const int nblocks = num_new_samples;
            int t_tree_id = 0;

            const int vbid = bid % nblocks;  // the block's slot among the problem's nominal blocks
            if (balance_mode == 0 || local_iter == 1) {
                t_tree_id = (vbid < (nblocks / 2)) ? 0 : 1;
            } else if (balance_mode == 1) {
                const int diff = (size_a >= size_b) ? (size_a - size_b) : (size_b - size_a);
                if (diff < static_cast<int>(1.5f * nblocks)) {
                    const float ratio = (total > 0) ? (static_cast<float>(size_a) / total) : 0.5f;
                    t_tree_id = (vbid < static_cast<int>(nblocks * (1.0f - ratio))) ? 0 : 1;
                } else {
                    const float ratio = (total > 0) ? (static_cast<float>(size_a) / total) : 0.5f;
                    t_tree_id = (ratio < tree_ratio) ? 0 : 1;
                }
            } else if (balance_mode == 2) {
                const int o_id = 1 - vamp_tree_id;
                const int t_sz = (vamp_tree_id == 0) ? size_a : size_b;
                const int o_sz = (o_id == 0) ? size_a : size_b;
                const float ratio =
                    (t_sz > 0) ? fabsf(static_cast<float>(t_sz - o_sz) / static_cast<float>(t_sz))
                               : 0.0f;
                if (ratio < tree_ratio) vamp_tree_id = 1 - vamp_tree_id;
                t_tree_id = vamp_tree_id;
            } else {
                t_tree_id = (size_a <= size_b) ? 0 : 1;
            }

            t_tree_id_sh = t_tree_id;
            o_tree_id_sh = 1 - t_tree_id;

            // AO-x cost budget c_rand ~ U[g_hat, best - h_hat]; -1 rejects a sample outside
            // the informed set.
            c_rand_sh = FLT_MAX;
            if (ao) {
                const float g_hat = root_dist(t_tree_id, sample_sh),
                            h_hat = root_dist(1 - t_tree_id, sample_sh);
                c_rand_sh = (g_hat + h_hat >= best_cost)
                                ? -1.0f
                                : g_hat + rand01() * (best_cost - g_hat - h_hat);
            }
        }
        __syncthreads();
        if (c_rand_sh < 0.0f) continue;

        const int t_tree_id = t_tree_id_sh;
        const int o_tree_id = o_tree_id_sh;
        const float* t_cfgs = (t_tree_id == 0) ? tree_a_configs : tree_b_configs;
        const float* o_cfgs = (o_tree_id == 0) ? tree_a_configs : tree_b_configs;
        float* t_cfgs_w = (t_tree_id == 0) ? tree_a_configs : tree_b_configs;
        int* t_parents = (t_tree_id == 0) ? tree_a_parents : tree_b_parents;
        float* t_radii = (t_tree_id == 0) ? tree_a_radii : tree_b_radii;
        const float* t_cost = (t_tree_id == 0) ? tree_a_cost : tree_b_cost;

        // Read completed counts (nodes fully written) — safe search range.
        // Uses min(allocated, completed) pattern from pRRTC.
        const int comp_t = volatile_load(&completed[t_tree_id]);
        const int comp_o = volatile_load(&completed[o_tree_id]);
        if (comp_t <= 0 || comp_o <= 0) {
            __syncthreads();
            continue;
        }

        // --- Parallel nearest-neighbor search in t_tree (pRRTC-style reduction) ---
        float local_min_sq = FLT_MAX;
        int local_near = 0;
        for (int i = tid; i < comp_t; i += blockDim.x) {
            if (volatile_load(&t_parents[i]) < 0) continue;  // claimed, not yet written
            float dsq = 0.0f;
            for (int d = 0; d < dim; ++d) {
                const float diff = __ldcg(&t_cfgs[d * max_nodes + i]) - sample_sh[d];
                dsq += diff * diff;
            }
            // AO-x: nearest among the nodes that reach the sample within its budget.
            if (dsq < local_min_sq && (!ao || __ldcg(&t_cost[i]) + sqrtf(dsq) < c_rand_sh)) {
                local_min_sq = dsq;
                local_near = i;
            }
        }
        prrax_block_argmin(local_min_sq, local_near);

        if (tid == 0) {
            const float nd = sqrtf(local_min_sq);
            nearest_idx_sh = local_near;
            // Avoid over-pruning while trees are still tiny; otherwise one side can
            // stall at its root and appear as one-tree-only growth.
            should_skip_sh = local_min_sq == FLT_MAX ||
                             (dynamic_domain && __ldcg(&t_radii[nearest_idx_sh]) < nd);
            if (!should_skip_sh) {
                const float sc =
                    (nd > 1e-8f) ? fminf(1.0f, (step_size * (1.0f - 1e-5f)) / nd) : 1.0f;
                for (int d = 0; d < dim; ++d) {
                    const float base = __ldcg(&t_cfgs[d * max_nodes + nearest_idx_sh]);
                    cfg_candidate_sh[d] = base + (sample_sh[d] - base) * sc;
                }
            }
            any_collision_sh = 0;
        }
        __syncthreads();

        if (should_skip_sh) continue;

        // --- Extend toward the sample (edge collision check: one waypoint per thread) ---
        if (tid < dim) {
            near_sh[tid] = __ldcg(&t_cfgs[tid * max_nodes + nearest_idx_sh]);
            cc_delta_sh[tid] = cfg_candidate_sh[tid] - near_sh[tid];
        }
        __syncthreads();
        bool edge_ok = true;
        if (constrained) {
            edge_ok = prrax_cons::constrained_extend(cons_sh, near_sh, sample_sh, step_size,
                                                     min_vals, max_vals, wp_sh, &cflag_sh, bid,
                                                     proj_calls++, solved_out, W);
            if (edge_ok && tid < dim) cfg_candidate_sh[tid] = wp_sh[(W - 1) * CONFIG_DIM_MAX + tid];
            __syncthreads();
        }
        // Candidate's cost-to-come; AO-x prunes it if even a straight line from it to the
        // other tree's roots cannot beat best_cost.
        if (edge_ok && tid == 0) {
            g_new_sh = __ldcg(&t_cost[nearest_idx_sh]) +
                       sqrtf(prrax_cons::sq_dist(near_sh, cfg_candidate_sh));
            cflag_sh = ao && g_new_sh + root_dist(o_tree_id, cfg_candidate_sh) >= best_cost;
        }
        __syncthreads();
        if (edge_ok && cflag_sh) continue;
        if (edge_ok) edge_ok = !edge_in_collision(near_sh, cc_delta_sh);

        if (!edge_ok) {
            if (tid == 0 && dynamic_domain) {
                prrtc_radius_shrink_atomic(t_radii, nearest_idx_sh, dd_alpha, dd_radius,
                                           dd_min_radius);
            }
            __syncthreads();
            continue;
        }

        if (tid == 0 && dynamic_domain) prrtc_radius_grow_atomic(t_radii, nearest_idx_sh, dd_alpha);
        const int new_idx = append_edge(t_tree_id, nearest_idx_sh, cfg_candidate_sh, g_new_sh);
        if (new_idx < 0) {
            if (stopped()) return;
            continue;
        }

        if (connect_from(t_tree_id, new_idx, cfg_candidate_sh, g_new_sh)) {
            atomicMax(iter_count, iters_sh);
            return;
        }

        if (stopped()) return;
    }
}

// Starts/goals off the constraint manifold are projected onto it (strong damping, many steps:
// seeds may sit near singularities); a root that does not project fails the problem.
__device__ void project_roots(const float* __restrict__ cons, float* __restrict__ ta_cfg,
                              float* __restrict__ tb_cfg, const float* __restrict__ lo,
                              const float* __restrict__ hi, int* __restrict__ solved, int num_goals,
                              int dim, int max_nodes) {
    if (cons[CONS_N] <= 0.0f) return;
    float cp[PRRAX_CONS_SIZE];
    for (int i = 0; i < PRRAX_CONS_SIZE; ++i) cp[i] = cons[i];
    cp[CONS_LAMBDA] = fmaxf(cp[CONS_LAMBDA], 1e-2f);
    cp[CONS_ITERS] = 200.0f;
    cp[CONS_MAX_STEP] = 0.5f;
    for (int r = threadIdx.x; r < 1 + num_goals; r += blockDim.x) {
        float* cfg = (r == 0) ? ta_cfg : tb_cfg + (r - 1);
        float q[CONFIG_DIM_MAX];
        for (int d = 0; d < dim; ++d) q[d] = cfg[d * max_nodes];
        if (prrax_cons::tsr_error_all(cons, q) < cons[CONS_TOL] * cons[CONS_TOL]) continue;
        if (!prrax_cons::tsr_project(cp, q, lo, hi)) {
            atomicExch(solved, -1);
            continue;
        }
        for (int d = 0; d < dim; ++d) cfg[d * max_nodes] = q[d];
    }
}

// The solved path, start root -> goal root, with each constrained edge's interior waypoints
// (w1 per edge, 0 unconstrained) expanded: path [max_path, dim], path_len (-length if it
// does not fit, 0 unsolved).
__device__ void trace_path(const int* __restrict__ solved, const int* __restrict__ conn,
                           const float* __restrict__ ta_cfg, const float* __restrict__ tb_cfg,
                           const int* __restrict__ ta_par, const int* __restrict__ tb_par,
                           const float* __restrict__ wps_a, const float* __restrict__ wps_b,
                           float* __restrict__ path, int* __restrict__ path_len,
                           const unsigned long long* __restrict__ t_start,
                           const unsigned long long* __restrict__ t_end,
                           float* __restrict__ time_ms, int w1, int dim, int max_nodes,
                           int max_path) {
    if (threadIdx.x != 0) return;
    // setup + root projection + planning, until this problem was solved (or gave up)
    const unsigned long long end = *t_end ? *t_end : globaltimer_ns();
    *time_ms = static_cast<float>(end - *t_start) * 1e-6f;
    if (*solved != 1) {
        *path_len = 0;
        return;
    }
    auto depth = [&](const int* par, int n) {
        int k = 1;
        while (par[n] != n && par[n] >= 0) {
            n = par[n];
            ++k;
        }
        return k;
    };
    const int la = depth(ta_par, conn[0]), lb = depth(tb_par, conn[1]);
    const int total = 1 + (la - 1) * (w1 + 1) + lb + (lb - 1) * w1;
    if (total > max_path) {
        *path_len = -total;
        return;
    }
    auto put = [&](int pos, const float* cfgs, int n) {
        for (int d = 0; d < dim; ++d) path[pos * dim + d] = cfgs[d * max_nodes + n];
    };
    auto put_wp = [&](int pos, const float* wps, int n, int w) {
        for (int d = 0; d < dim; ++d) path[pos * dim + d] = wps[((size_t)n * w1 + w) * dim + d];
    };
    // Tree A, written back to front: node, preceded by the waypoints of its incoming edge.
    int pos = 1 + (la - 1) * (w1 + 1), n = conn[0];
    while (ta_par[n] != n && ta_par[n] >= 0) {
        put(--pos, ta_cfg, n);
        for (int w = w1 - 1; w >= 0; --w) put_wp(--pos, wps_a, n, w);
        n = ta_par[n];
    }
    put(0, ta_cfg, n);
    // Tree B, front to back: node, then its incoming edge's waypoints reversed, toward the root.
    pos = 1 + (la - 1) * (w1 + 1);
    n = conn[1];
    while (true) {
        put(pos++, tb_cfg, n);
        if (tb_par[n] == n || tb_par[n] < 0) break;
        for (int w = w1 - 1; w >= 0; --w) put_wp(pos++, wps_b, n, w);
        n = tb_par[n];
    }
    *path_len = total;
}

// Per-problem pointers of the batch buffers (problem p of a [batch, ...] layout).
struct BatchLayout {
    float *ta_cfg, *tb_cfg, *wps_a, *wps_b, *radii, *cost;  // radii, cost: [2, batch, max_nodes]
    int *ta_par, *tb_par, *sizes, *completed, *iters, *conn, *solved, *work, *active;
    unsigned long long *t_start, *t_end;
    const float *starts, *goals, *cons, *w_sph, *w_cap, *w_box, *w_hs, *best;
    const float* counts;
    const float* heightmap =
        nullptr;  // shared by every problem of the call (prrax heightmap block)
    int batch, dim, num_goals, max_nodes, max_w[4];
    size_t wps_size;
};

// Setup of problem blockIdx.x: parents reset (a node is visible once its parent is published),
// roots, counters, start time; then roots off the constraint manifold are projected onto it.
__global__ void prrax_init_batch_kernel(BatchLayout L, int skip_par_clear = 0) {
    const int p = blockIdx.x;
    const size_t n = L.max_nodes;
    int* ta_par = L.ta_par + p * n;
    int* tb_par = L.tb_par + p * n;
    if (!skip_par_clear) {
        for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
            ta_par[i] = -1;
            tb_par[i] = -1;
        }
    }
    if (threadIdx.x == 0) {
        L.work[p] = 0;
        L.active[p] = 0;
        L.t_end[p] = 0;
    }
    __syncthreads();
    float* ta = L.ta_cfg + (size_t)p * L.dim * n;
    float* tb = L.tb_cfg + (size_t)p * L.dim * n;
    init_problem(L.starts + p * L.dim, L.goals + (size_t)p * L.num_goals * L.dim, ta, tb, ta_par,
                 tb_par, L.radii + p * n, L.radii + (L.batch + p) * n, L.sizes + p * 2,
                 L.completed + p * 2, L.iters + p, L.conn + p * 3, L.solved + p, L.t_start + p,
                 L.num_goals, L.dim, L.max_nodes);
    if (L.cost) {
        for (int g = threadIdx.x; g < L.num_goals; g += blockDim.x)
            L.cost[(L.batch + p) * n + g] = 0.0f;
        if (threadIdx.x == 0) L.cost[p * n] = 0.0f;
    }
    if (threadIdx.x == 0 && L.best[p] < 0.0f) {
        L.solved[p] = -1;
        L.t_end[p] = L.t_start[p];
    }  // AO-x pass: skip
    __syncthreads();
}

// Fails every problem (solved = -1) when the sampling bounds leave the joint bounds the baked
// pair proofs hold for (prrax::kProofLo / kProofHi; none without proofs).
__global__ void prrax_proof_bounds_kernel(const float* __restrict__ lo,
                                          const float* __restrict__ hi, int dim,
                                          int* __restrict__ solved, int batch) {
    if constexpr (prrax::proofs_pruned) {
        int bad = 0;
        for (int d = threadIdx.x; d < dim; d += blockDim.x)
            bad |= d >= prrax::n_proof_dims || lo[d] < prrax::kProofLo[d] - 1e-5f ||
                   hi[d] > prrax::kProofHi[d] + 1e-5f;
        if (__syncthreads_or(bad))
            for (int p = threadIdx.x; p < batch; p += blockDim.x) solved[p] = -1;
    }
}

// One block per problem: project_roots for problem blockIdx.x (see project_roots).
__global__ void prrax_roots_batch_kernel(BatchLayout L, const float* __restrict__ lo,
                                         const float* __restrict__ hi) {
    const int p = blockIdx.x;
    const size_t n = L.max_nodes;
    project_roots(L.cons + p * PRRAX_CONS_SIZE, L.ta_cfg + (size_t)p * L.dim * n,
                  L.tb_cfg + (size_t)p * L.dim * n, lo, hi, L.solved + p, L.num_goals, L.dim,
                  L.max_nodes);
}

// Dynamic shared memory of prrax_plan_batch_kernel (floats): an edge's waypoints, then the
// edge-check scratch -- the cooperative checker's per-group frames or the warp checker's FK
// buffer, whichever the launch can use (never both in one edge check).
static inline size_t prrax_plan_smem_floats(int threads, int granularity, int collision_mode,
                                            int heightmap) {
    const size_t wp = (size_t)granularity * CONFIG_DIM_MAX;
    const size_t cc = (collision_mode == 3 && prrax::coarse_enabled &&
                       prrax::n_fused_frames <= PRRAX_CC_MAX_FRAMES)
                          ? (size_t)(threads / PRRTC_CC_LANES) * PRRAX_CC_X
                          : 0;
    const size_t fx = ((collision_mode == 0 || collision_mode == 2 || collision_mode == 3) &&
                       !heightmap && prrax::n_fused_frames <= 16)
                          ? (size_t)PRRAX_FW_X_ROWS * 32
                          : 0;
    return ((wp + 3) & ~size_t(3)) + std::max(cc, fx);
}

// One persistent launch for the whole batch: every block works on one problem at a time and,
// when it is solved (or out of budget), moves to the unsolved problem with the fewest blocks,
// so a batch's last, hardest problems get the whole GPU instead of waiting on their own blocks.
__global__ void prrax_plan_batch_kernel(BatchLayout L, const float* __restrict__ min_vals,
                                        const float* __restrict__ max_vals, int collision_mode,
                                        float collision_margin, int max_iterations, float step_size,
                                        int num_new_samples, int balance_mode, float tree_ratio,
                                        int dynamic_domain, float dd_alpha, float dd_radius,
                                        float dd_min_radius, int granularity, int sampler = 1) {
    __shared__ int p_sh;
#ifdef PRRAX_EDGE_TRACED
    if (collision_mode == 4 &&
        PRRAX_EDGE_TIER != 0) {  // mode 4 cooperative tier: tables once per block
        prrax::edge_load_tables(prrax_edge_block_scratch(), threadIdx.x, blockDim.x);
        __syncthreads();
    }
#endif
    int p = blockIdx.x % L.batch;  // first assignment: spread evenly
    if (threadIdx.x == 0) atomicAdd(&L.active[p], 1);
    // Unconstrained edges of the binary checkers (modes 0, 2, 3) go to the warp checker on a
    // per-problem shared-memory copy of the world; the heightmap has no warp-checker test.
    __shared__ FastWorldCache fw_cache;
    extern __shared__ float prrax_dyn_smem[];  // prrax_plan_smem_floats
    float* wp_buf = prrax_dyn_smem;
    float* scratch = prrax_dyn_smem + ((granularity * CONFIG_DIM_MAX + 3) & ~3);
    const bool use_fw = (collision_mode == 0 || collision_mode == 2 || collision_mode == 3) &&
                        !L.heightmap && L.dim == grim::robot::n_q;
    while (true) {
        const size_t n = L.max_nodes;
        FastWorld fw;
        if (use_fw) {
            const float* c = L.counts + p * 4;
            fw_build(fw_cache, fw, L.w_sph + (size_t)p * L.max_w[0] * 4, static_cast<int>(c[0]),
                     L.w_cap + (size_t)p * L.max_w[1] * 7, static_cast<int>(c[1]),
                     L.w_box + (size_t)p * L.max_w[2] * 15, static_cast<int>(c[2]),
                     L.w_hs + (size_t)p * L.max_w[3] * 6, static_cast<int>(c[3]), L.solved + p);
        }
        CollisionContext ctx;
        ctx.world_spheres = L.w_sph + (size_t)p * L.max_w[0] * 4;
        ctx.world_capsules = L.w_cap + (size_t)p * L.max_w[1] * 7;
        ctx.world_boxes = L.w_box + (size_t)p * L.max_w[2] * 15;
        ctx.world_halfspaces = L.w_hs + (size_t)p * L.max_w[3] * 6;
        ctx.heightmap = L.heightmap;
        ctx.collision_mode = collision_mode;
        ctx.collision_margin = collision_margin;
        ctx.solved = L.solved + p;
        plan_problem(blockIdx.x, L.work + p, L.t_end + p, L.ta_cfg + (size_t)p * L.dim * n,
                     L.tb_cfg + (size_t)p * L.dim * n, L.ta_par + p * n, L.tb_par + p * n,
                     L.radii + p * n, L.radii + (L.batch + p) * n, L.wps_a + p * L.wps_size,
                     L.wps_b + p * L.wps_size, min_vals, max_vals, L.sizes + p * 2,
                     L.completed + p * 2, L.iters + p, L.conn + p * 3, L.solved + p, ctx,
                     L.counts + p * 4, max_iterations, step_size, num_new_samples, balance_mode,
                     tree_ratio, dynamic_domain, dd_alpha, dd_radius, dd_min_radius, L.dim,
                     L.max_nodes, granularity, L.cons + p * PRRAX_CONS_SIZE, L.cost + p * n,
                     L.cost + (L.batch + p) * n, L.best[p], L.num_goals, wp_buf, scratch,
                     use_fw ? &fw : nullptr, prrax::n_fused_frames <= 16 ? scratch : nullptr,
                     L.batch == 1, sampler);
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicSub(&L.active[p], 1);
            // least-active unsolved problem, scanning on from this one and stopping at the first
            // idle one (none can be less active): a full scan per pick made a launch superlinear
            // in its batch (2048 edges: 410 us/edge vs 9 us at 256)
            int best = -1, best_n = INT_MAX;
            for (int t = 1; t <= L.batch && best_n > 0; ++t) {
                const int q = (p + t) % L.batch;
                if (volatile_load(&L.solved[q]) != 0) continue;
                // out of budget: only its direct-attempt block may still be on it (it fails the
                // problem when done); re-entering would just leave again (a spin on work[q])
                if (volatile_load(&L.work[q]) >= max_iterations * num_new_samples) continue;
                const int a = volatile_load(&L.active[q]);
                if (a < best_n) {
                    best_n = a;
                    best = q;
                }
            }
            if (best >= 0) atomicAdd(&L.active[best], 1);
            p_sh = best;
        }
        __syncthreads();
        p = p_sh;
        if (p < 0) return;
    }
}

// One block per problem: traces its solved path into path [batch, max_path, dim] and writes
// path_len and the planning time (t_start .. t_end) in ms. w1: interior waypoints per edge.
__global__ void prrax_path_batch_kernel(BatchLayout L, float* __restrict__ path,
                                        int* __restrict__ path_len, float* __restrict__ time_ms,
                                        int w1, int max_path) {
    const int p = blockIdx.x;
    const size_t n = L.max_nodes;
    // only constrained edges store waypoints: an unconstrained problem in a batch that
    // allocated the waypoint buffer must not expand (unwritten) slots
    if (L.cons[p * PRRAX_CONS_SIZE + CONS_N] <= 0.0f) w1 = 0;
    trace_path(L.solved + p, L.conn + p * 3, L.ta_cfg + (size_t)p * L.dim * n,
               L.tb_cfg + (size_t)p * L.dim * n, L.ta_par + p * n, L.tb_par + p * n,
               L.wps_a + p * L.wps_size, L.wps_b + p * L.wps_size,
               path + (size_t)p * max_path * L.dim, path_len + p, L.t_start + p, L.t_end + p,
               time_ms + p, w1, L.dim, L.max_nodes, max_path);
}

// Path simplification of each solved problem's traced path (MR. POP's simplifier, on the
// manifold). One round is PRRAX_BSPLINE_STEPS sweeps of B-spline smoothing, then the shortest
// path through a shortcut graph (run first, see PrrtcPlannerImpl), as launches of this kernel
// with `phase`:
//   0 / 1  smoothing of the odd / even interior waypoints (independent given their neighbours):
//          one moves to 1/4 prev + 1/2 self + 1/4 next (projected when constrained) if that is
//          shorter and both new chords are collision-free;
//   4      (one block per problem) resets the shortcut graph's bookkeeping;
//   2      shortcut graph: every pair of up to PRRAX_SC_ANCHORS evenly spaced anchor waypoints
//          whose chord is shorter than the path between them is an edge if the planner's own
//          connect (straight steps, or projected steps when constrained; each step's W
//          waypoints checked like a tree edge) reaches one from the other, no longer than that
//          path: lens [K, K]. One edge per work item, longest spans first, pulled by any block;
//          an edge inside an already connected longer one is skipped;
//   3      (one block per problem) shortest path over those edges and the original sub-paths
//          between consecutive anchors, with each piece's offset in the rebuilt path;
//   5      the pieces are written into the rebuilt path in parallel (a constrained shortcut is
//          re-connected with the same seed, reproducing its segment);
//   6      (one block per problem) the rebuilt path replaces the old one.
// gridDim.x = batch * blocks per problem for phases 0, 1, 2, 5. scratch: seg [grid, seg_max, dim]
// (one connect per block), rebuilt paths [batch, max_path, dim], lens [batch, K, K], then
// PRRAX_SC_INTS ints per problem.
#ifndef PRRAX_SC_ANCHORS
#define PRRAX_SC_ANCHORS 64
#endif
// per problem: segment lengths [K, K], reach [K], chain [K], offsets [K], n_chain, q_len, fail
#define PRRAX_SC_INTS (PRRAX_SC_ANCHORS * PRRAX_SC_ANCHORS + 3 * PRRAX_SC_ANCHORS + 3)
#define PRRAX_BSPLINE_STEPS 3           // MR. POP's bspline_step
#define PRRAX_BSPLINE_MIN_CHANGE 0.01f  // MR. POP's bspline_min_change
__global__ void prrax_shortcut_batch_kernel(
    BatchLayout L, float* __restrict__ path, int* __restrict__ path_len,
    const float* __restrict__ lo, const float* __restrict__ hi, int collision_mode,
    float collision_margin, float step_size, int phase, int max_path, float* __restrict__ seg_buf,
    int seg_max, int seg_blocks,        // seg_blocks: the largest grid
    int granularity,                    // W waypoints per connect step
    int* __restrict__ queue = nullptr)  // phase 2: (problem, edge) items pulled by any block
{
    int p = blockIdx.x % L.batch;
    const int sub = blockIdx.x / L.batch, nb = gridDim.x / L.batch;
    const int tid = threadIdx.x, dim = L.dim, W = granularity;
    constexpr int KM = PRRAX_SC_ANCHORS;
    __shared__ CollisionContext ctx_sh;
    __shared__ int zero_sh, cflag_sh, any_sh, nseg_sh, len_sh, go_sh;
    __shared__ float seglen_sh;
    __shared__ float mid_sh[CONFIG_DIM_MAX];
    __shared__ float cons_sh[PRRAX_CONS_SIZE];
    __shared__ float wp_sh[PRRAX_W_MAX * CONFIG_DIM_MAX];
    __shared__ float cur_sh[CONFIG_DIM_MAX], tgt_sh[CONFIG_DIM_MAX];
    __shared__ float cc_group_T[(PRRTC_BLOCK_THREADS_MAX / PRRTC_CC_LANES) * PRRAX_CC_X];
    float* S = seg_buf + (size_t)blockIdx.x * seg_max * dim;
    float *P, *Q, *lens;
    int *nsegs, *reach, *chain, *offs, *tail;  // tail: n_chain, q_len, fail
    bool constrained = false;
    float eps = 0.f;
    const bool queued = phase == 2 && queue != nullptr;
    // binds problem p_ (collective): its path, scratch, constraints and collision context
    auto bind = [&](int p_) {
        __syncthreads();
        p = p_;
        P = path + (size_t)p * max_path * dim;
        Q = seg_buf + (size_t)seg_blocks * seg_max * dim + (size_t)p * max_path * dim;
        lens = seg_buf + (size_t)seg_blocks * seg_max * dim + (size_t)L.batch * max_path * dim +
               (size_t)p * KM * KM;
        nsegs = reinterpret_cast<int*>(lens - (size_t)p * KM * KM + (size_t)L.batch * KM * KM) +
                (size_t)p * PRRAX_SC_INTS;
        reach = nsegs + KM * KM;
        chain = reach + KM;
        offs = chain + KM;
        tail = offs + KM;
        for (int k = tid; k < PRRAX_CONS_SIZE; k += blockDim.x)
            cons_sh[k] = L.cons[p * PRRAX_CONS_SIZE + k];
        if (tid == 0) {
            zero_sh = 0;
            len_sh = path_len[p];
            go_sh = L.solved[p] == 1 && len_sh > 2 && (phase <= 2 || phase == 5 || sub == 0);
            const float* c = L.counts + p * 4;
            ctx_sh.world_spheres = L.w_sph + (size_t)p * L.max_w[0] * 4;
            ctx_sh.world_capsules = L.w_cap + (size_t)p * L.max_w[1] * 7;
            ctx_sh.world_boxes = L.w_box + (size_t)p * L.max_w[2] * 15;
            ctx_sh.world_halfspaces = L.w_hs + (size_t)p * L.max_w[3] * 6;
            ctx_sh.heightmap = L.heightmap;
            ctx_sh.n_world_spheres = static_cast<int>(c[0]);
            ctx_sh.n_world_capsules = static_cast<int>(c[1]);
            ctx_sh.n_world_boxes = static_cast<int>(c[2]);
            ctx_sh.n_world_halfspaces = static_cast<int>(c[3]);
            ctx_sh.enabled =
                (prrax::n_spheres > 0 && (c[0] > 0.f || c[1] > 0.f || c[2] > 0.f || c[3] > 0.f ||
                                          has_heightmap(L.heightmap) || prrax::n_self_pairs > 0))
                    ? 1
                    : 0;
            ctx_sh.collision_mode = collision_mode;
            ctx_sh.collision_margin = collision_margin;
            ctx_sh.solved = &zero_sh;  // never aborts: the problem is already solved
        }
        __syncthreads();
        constrained = cons_sh[CONS_N] > 0.0f;
        eps = cons_sh[CONS_CONNECT_EPS];
    };
    bind(p);
    if (!go_sh && !queued) return;  // block-uniform
    const CollisionContext& ctx = ctx_sh;
    const bool cc_coop = (collision_mode == 3 && prrax::coarse_enabled &&
                          prrax::n_fused_frames <= PRRAX_CC_MAX_FRAMES &&
                          static_cast<int>(blockDim.x) >= PRRTC_CC_LANES);

    auto dist = [&](const float* a, const float* b) {
        float s2 = 0.f;
        for (int d = 0; d < dim; ++d) {
            const float x = a[d] - b[d];
            s2 += x * x;
        }
        return sqrtf(s2);
    };

    // The planner's connect from a to b, steps of <= step_size: projected (constrained_extend) if
    // `project`, else straight; every step's W waypoints collision-checked (chords from the
    // previous waypoint). Collective. True if it reached b; the segment (b exact at its end) is
    // S[0, nseg_sh). seed: the projection's perturbation stream (a repeat reproduces the segment).
    // Gives up once the segment so far plus its chord to b reaches max_len (it cannot be shorter).
    auto connect_seg = [&](const float* a, const float* b, bool project, unsigned seed,
                           float max_len = FLT_MAX) -> bool {
        if (tid == 0) {
            nseg_sh = 0;
            seglen_sh = 0.f;
            for (int d = 0; d < dim; ++d) {
                cur_sh[d] = a[d];
                tgt_sh[d] = b[d];
            }
        }
        __syncthreads();
        bool reached = false;
        for (int e = 0; e * W + W <= seg_max; ++e) {
            const float d_curr = prrax_cons::sq_dist(cur_sh, tgt_sh);
            if (project) {
                if (d_curr < eps * eps) {
                    reached = true;
                    break;
                }
                if (!prrax_cons::constrained_extend(cons_sh, cur_sh, tgt_sh, step_size, lo, hi,
                                                    wp_sh, &cflag_sh, p, seed * 64u + e, &zero_sh,
                                                    W) ||
                    prrax_cons::sq_dist(wp_sh + (W - 1) * CONFIG_DIM_MAX, tgt_sh) >= d_curr)
                    break;
            } else {
                if (d_curr < 1e-12f) {
                    reached = true;
                    break;
                }
                const float f = fminf(1.0f, step_size / sqrtf(d_curr));
                // The last step ends exactly on the target (rounding would miss the 1e-12 test).
                if (tid < W)
                    for (int d = 0; d < dim; ++d)
                        wp_sh[tid * CONFIG_DIM_MAX + d] =
                            (f == 1.0f && tid == W - 1)
                                ? tgt_sh[d]
                                : cur_sh[d] + f * (static_cast<float>(tid + 1) / W) *
                                                  (tgt_sh[d] - cur_sh[d]);
                __syncthreads();
            }
            if (tid == 0) {  // length bound first: cheaper than the collision check
                float l = seglen_sh + dist(cur_sh, wp_sh);
                for (int w = 1; w < W; ++w)
                    l += dist(wp_sh + (w - 1) * CONFIG_DIM_MAX, wp_sh + w * CONFIG_DIM_MAX);
                seglen_sh = l;
                any_sh = l + dist(wp_sh + (W - 1) * CONFIG_DIM_MAX, tgt_sh) >= max_len;
            }
            __syncthreads();
            if (any_sh) break;
            if (cc_coop) {
                prrtc_edge_cc_cooperative(cur_sh, cur_sh, dim, W, ctx, cc_group_T, &any_sh, wp_sh,
                                          constrained ? cons_sh : nullptr, lo, hi);
            } else {
                const int slot = tid % W, lanes = blockDim.x / W;
                const float* prev = slot == 0 ? cur_sh : wp_sh + (slot - 1) * CONFIG_DIM_MAX;
                if (tid < W * lanes &&
                    prrtc_gap_invalid(prev, wp_sh + slot * CONFIG_DIM_MAX, dim, ctx, tid / W, lanes,
                                      constrained ? cons_sh : nullptr, lo, hi))
                    atomicOr(&any_sh, 1);
            }
            __syncthreads();
            if (any_sh) break;
            if (tid < W)
                for (int d = 0; d < dim; ++d)
                    S[(nseg_sh + tid) * dim + d] = wp_sh[tid * CONFIG_DIM_MAX + d];
            __syncthreads();
            if (tid == 0) {
                nseg_sh += W;
                for (int d = 0; d < dim; ++d) cur_sh[d] = wp_sh[(W - 1) * CONFIG_DIM_MAX + d];
            }
            __syncthreads();
        }
        if (!project && !reached) reached = prrax_cons::sq_dist(cur_sh, tgt_sh) < 1e-12f;
        // a already within eps of b: the segment is b alone (checked below), never empty -- an
        // empty piece would drop b (the goal, for a final shortcut) from the rebuilt path
        if (reached && project && nseg_sh == 0) {
            __syncthreads();
            if (tid == 0) nseg_sh = 1;
            __syncthreads();
        }
        if (reached && project && nseg_sh > 0) {
            if (tid == 0) any_sh = 0;
            __syncthreads();
            const float* prev_last = nseg_sh > 1 ? S + (nseg_sh - 2) * dim : a;
            if (prrtc_gap_invalid(prev_last, b, dim, ctx, tid, blockDim.x,
                                  constrained ? cons_sh : nullptr, lo, hi))
                atomicOr(&any_sh, 1);
            __syncthreads();
            if (any_sh) reached = false;
        }
        if (reached && tid == 0 && nseg_sh > 0)
            for (int d = 0; d < dim; ++d) S[(nseg_sh - 1) * dim + d] = b[d];
        __syncthreads();
        return reached;
    };

    int n = len_sh;
    int K = min(n, KM);
    auto anchor = [&](int k) {
        return static_cast<int>((static_cast<long long>(k) * (n - 1)) / (K - 1));
    };
    auto sub_len = [&](int a, int b) {
        float l = 0.f;
        for (int m = a; m < b; ++m) l += dist(P + m * dim, P + (m + 1) * dim);
        return l;
    };

    if (phase <= 1) {  // --- B-spline smoothing of the waypoints of one parity ---
        for (int i = 1 + phase + 2 * sub; i + 1 < n; i += 2 * nb) {
            const float *a = P + (i - 1) * dim, *b = P + i * dim, *c = P + (i + 1) * dim;
            if (tid == 0) {
                for (int d = 0; d < dim; ++d) mid_sh[d] = 0.25f * a[d] + 0.5f * b[d] + 0.25f * c[d];
                cflag_sh = dist(mid_sh, b) >= PRRAX_BSPLINE_MIN_CHANGE &&
                           (!constrained || prrax_cons::tsr_project(cons_sh, mid_sh, lo, hi)) &&
                           dist(a, mid_sh) + dist(mid_sh, c) < dist(a, b) + dist(b, c);
            }
            __syncthreads();
            if (!cflag_sh) continue;
            // The chords a -> mid -> c are what the path interpolates (constrained: between
            // dense projected waypoints, as in a tree edge).
            if (!connect_seg(a, mid_sh, false, 0) || !connect_seg(mid_sh, c, false, 0)) continue;
            if (tid < dim) P[i * dim + tid] = mid_sh[tid];
            __syncthreads();
        }
        return;
    }

    if (phase == 4) {  // --- reset: nothing reached yet ---
        for (int k = tid; k < KM; k += blockDim.x) reach[k] = -1;
        return;
    }

    if (phase == 2) {  // --- shortcut graph: any block takes the next (problem, edge (k, l)) ---
        // One edge per item, longest spans first: a projected connect costs milliseconds, so
        // handing out whole rows serialised a row's ~K connects in one block.
        __shared__ int item_sh, skip_sh;
        for (int bound = -1;;) {
            __syncthreads();
            if (tid == 0) item_sh = atomicAdd(queue, 1);
            __syncthreads();
            const int item = item_sh;
            if (item >= L.batch * KM * KM) return;
            const int pp = item / (KM * KM), j = item % (KM * KM);
            const int span = KM - 1 - j / KM, k = j % KM, l = k + span;
            if (span < 2 || l >= KM) continue;  // block-uniform, before binding
            if (pp != bound) {
                bind(pp);
                bound = pp;
                n = len_sh;
                K = min(n, KM);
            }
            if (!go_sh || l >= K) continue;
            const int ia = anchor(k), ib = anchor(l);
            const float *a = P + ia * dim, *b = P + ib * dim;
            const float orig = sub_len(ia, ib);
            // ponytail: skipping edges inside a connected longer edge can miss a shorter
            // combination (rare: the longer edge already beats the path); evaluate all if it matters.
            if (tid == 0) {
                const volatile int* rv = reach;
                int covered = 0;
                for (int k2 = 0; k2 <= k && !covered; ++k2) covered = rv[k2] >= l;
                skip_sh = covered || dist(a, b) >= orig;
            }
            __syncthreads();
            float len = FLT_MAX;
            // A shortcut is at least its chord long: skip it if that cannot beat the path.
            if (!skip_sh && connect_seg(a, b, constrained, k * KM + l, orig)) {
                // (no steps: a already within eps of b -- S holds an earlier connect's segment)
                len = nseg_sh > 0 ? dist(a, S) : dist(a, b);
                for (int m = 0; m + 1 < nseg_sh; ++m) len += dist(S + m * dim, S + (m + 1) * dim);
                if (tid == 0) atomicMax(reach + k, l);
            }
            if (tid == 0) {
                lens[k * KM + l] = len;
                nsegs[k * KM + l] = nseg_sh;
            }
        }
    }

    // a chain piece (k, l): its waypoint count in the rebuilt path (a shortcut: its end; a
    // constrained one: its segment; else the original sub-path)
    auto piece = [&](int k, int l) {
        return l > k + 1 ? (constrained ? nsegs[k * KM + l] : 1) : anchor(l) - anchor(k);
    };

    if (phase ==
        3) {  // --- shortest path over the anchors; pieces' offsets in the rebuilt path ---
        __shared__ int parent_sh[KM];
        __shared__ float dp_sh[KM];
        if (tid == 0) {
            for (int l = 0; l < K; ++l) {
                dp_sh[l] = l == 0 ? 0.f : FLT_MAX;
                parent_sh[l] = -1;
            }
            for (int k = 0; k + 1 < K; ++k) {
                const float orig = dp_sh[k] + sub_len(anchor(k), anchor(k + 1));
                if (orig < dp_sh[k + 1]) {
                    dp_sh[k + 1] = orig;
                    parent_sh[k + 1] = k;
                }
                for (int l = k + 2; l < K; ++l) {
                    const float c = lens[k * KM + l];
                    if (c < FLT_MAX && dp_sh[k] + c < dp_sh[l]) {
                        dp_sh[l] = dp_sh[k] + c;
                        parent_sh[l] = k;
                    }
                }
            }
            int c = 0;
            for (int k = K - 1; k >= 0; k = parent_sh[k]) chain[c++] = k;  // goal first
            int q = 1;  // waypoint 0 is the start
            for (int i = c - 1; i > 0; --i) {
                offs[i] = q;
                q += piece(chain[i], chain[i - 1]);
            }
            tail[0] = q <= max_path ? c : 0;  // does not fit: keep the old path
            tail[1] = q;
            tail[2] = 0;
            for (int d = 0; d < dim; ++d) Q[d] = P[d];
        }
        return;
    }

    if (phase == 5) {  // --- the pieces, in parallel over the problem's blocks ---
        const int nc = tail[0];
        for (int i = nc - 1 - sub; i > 0; i -= nb) {
            const int k = chain[i], l = chain[i - 1], ia = anchor(k), ib = anchor(l),
                      m = piece(k, l);
            const float* src = P + (ia + 1) * dim;  // the original sub-path
            if (l > k + 1) {
                src = P + ib * dim;
                if (constrained) {  // the projected segment again (same seed and bound)
                    const bool ok =
                        connect_seg(P + ia * dim, src, true, k * KM + l, sub_len(ia, ib));
                    if (tid == 0 && (!ok || nseg_sh != m)) tail[2] = 1;  // not reproduced
                    src = S;
                }
            }
            for (int x = tid; x < m * dim; x += blockDim.x) Q[offs[i] * dim + x] = src[x];
            __syncthreads();
        }
        return;
    }

    // --- phase 6: the rebuilt path replaces the old one ---
    if (tail[0] > 0 && !tail[2]) {
        for (int x = tid; x < tail[1] * dim; x += blockDim.x) P[x] = Q[x];
        if (tid == 0) path_len[p] = tail[1];
    }
}

// Call-scoped device scratch from XLA's own allocator (the caller-owns-scratch contract): a handler
// opens a PrraxScratchScope on its ffi::ScratchAllocator and every device temporary below it --
// here and in callers that launch the planner from their own handler (crispee) -- comes from
// prrax_scratch(), stream-ordered in XLA's BFC pool and reclaimed when the handler returns. No
// private cudaMalloc pool competes with XLA's preallocation. A failed allocation returns nullptr
// and latches prrax_scratch_failed() for the handler to report.
inline thread_local ffi::ScratchAllocator* prrax_scratch_cur = nullptr;
inline thread_local bool prrax_scratch_bad = false;
// Without XLA (the direct C entry point): a per-thread, per-device arena of cudaMalloc'd chunks
// whose bump offsets reset per call; chunks are kept, so steady-state calls allocate nothing.
struct PrraxArena {
    struct Chunk {
        char* p;
        size_t cap, used;
    };
    std::vector<Chunk> chunks;
    void reset() {
        for (auto& c : chunks) c.used = 0;
    }
    // Bump-allocates from the first chunk with room (256-byte aligned); otherwise adds a chunk
    // of at least 64 MiB, falling back to exactly `bytes`. nullptr if cudaMalloc fails.
    void* alloc(size_t bytes) {
        bytes = (std::max<size_t>(bytes, 16) + 255) & ~size_t(255);
        for (auto& c : chunks)
            if (c.cap - c.used >= bytes) {
                void* r = c.p + c.used;
                c.used += bytes;
                return r;
            }
        Chunk c{nullptr, std::max<size_t>(bytes, size_t(64) << 20), 0};
        if (cudaMalloc(&c.p, c.cap) != cudaSuccess) {
            c.cap = bytes;
            if (cudaMalloc(&c.p, c.cap) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
        }
        c.used = bytes;
        chunks.push_back(c);
        return c.p;
    }
    ~PrraxArena() {
        for (auto& c : chunks) cudaFree(c.p);
    }
};
inline thread_local PrraxArena* prrax_arena_cur = nullptr;
inline void* prrax_scratch(size_t bytes) {
    if (!prrax_scratch_cur && prrax_arena_cur) {
        void* r = prrax_arena_cur->alloc(bytes);
        if (!r) prrax_scratch_bad = true;
        return r;
    }
    if (!prrax_scratch_cur) {
        prrax_scratch_bad = true;
        return nullptr;
    }
    auto p = prrax_scratch_cur->Allocate(bytes ? bytes : 16, 16);  // 16 B: always accepted by XLA
    if (!p.has_value()) {
        prrax_scratch_bad = true;
        return nullptr;
    }
    return *p;
}
inline bool prrax_scratch_failed() {
    return prrax_scratch_bad;
}

// Planner scratch: dynamic-domain radii, per-problem counters, shortcut segments. Grow-only within
// one scope: a handler that plans many times reuses it (stream order makes reuse safe) instead of
// taking fresh XLA scratch per call, which XLA only reclaims when the handler returns.
struct PlannerPool {
    float* radii = nullptr;
    size_t radii_cap = 0;
    int* ints = nullptr;                  // work, active [2, batch]
    unsigned long long* times = nullptr;  // t_start, t_end [2, batch]
    int batch_cap = 0;
    int* queue = nullptr;  // shortcut-graph (phase 2) work counter
    float* seg = nullptr;
    size_t seg_cap = 0;  // shortcut segments [batch, seg_max, dim]
    int grid_cap = 0;    // resident blocks of the planner kernel (whole GPU)
    int sc_cap = 0;      // ... and of the shortcut kernel
    cudaError_t reserve(int batch, size_t n_radii, int threads, size_t plan_smem = 0) {
        if (n_radii > radii_cap) {
            radii = static_cast<float*>(prrax_scratch(sizeof(float) * n_radii));
            if (!radii) {
                radii_cap = 0;
                return cudaErrorMemoryAllocation;
            }
            radii_cap = n_radii;
        }
        if (batch > batch_cap) {
            ints = static_cast<int*>(prrax_scratch(sizeof(int) * 2 * batch));
            times = static_cast<unsigned long long*>(
                prrax_scratch(sizeof(unsigned long long) * 2 * batch));
            if (!ints || !times) {
                batch_cap = 0;
                return cudaErrorMemoryAllocation;
            }
            batch_cap = batch;
        }
        // occupancy depends only on the device and block size: cached per thread
        static thread_local int cap_dev = -1, cap_threads = -1, cap = 0, cap_sc = 0;
        static thread_local size_t cap_smem = ~size_t(0);
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev != cap_dev || threads != cap_threads || plan_smem != cap_smem) {
            int sms = 0, per_sm = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, prrax_plan_batch_kernel, threads,
                                                          plan_smem);
            cap = std::max(1, sms * per_sm);
            cap_dev = dev;
            cap_threads = threads;
            cap_smem = plan_smem;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, prrax_shortcut_batch_kernel,
                                                          threads, 0);
            cap_sc = std::max(1, sms * per_sm);
        }
        grid_cap = cap;
        sc_cap = cap_sc;
        return cudaSuccess;
    }
    cudaError_t reserve_seg(size_t n) {
        if (!queue) queue = static_cast<int*>(prrax_scratch(sizeof(int)));
        if (n > seg_cap) {
            seg = static_cast<float*>(prrax_scratch(sizeof(float) * n));
            seg_cap = seg ? n : 0;
        }
        return queue && seg ? cudaSuccess : cudaErrorMemoryAllocation;
    }
};
inline thread_local PlannerPool* prrax_pool_cur = nullptr;

// Opens a scratch scope; nests (an inner scope's failure also latches the outer one's flag).
struct PrraxScratchScope {
    ffi::ScratchAllocator* prev;
    PlannerPool* prev_pool;
    bool prev_bad;
    PlannerPool pool;
    explicit PrraxScratchScope(ffi::ScratchAllocator& s)
        : prev(prrax_scratch_cur), prev_pool(prrax_pool_cur), prev_bad(prrax_scratch_bad) {
        prrax_scratch_cur = &s;
        prrax_pool_cur = &pool;
        prrax_scratch_bad = false;
    }
    // Arena scope (no XLA): allocations come from prrax_arena_cur.
    PrraxScratchScope()
        : prev(prrax_scratch_cur), prev_pool(prrax_pool_cur), prev_bad(prrax_scratch_bad) {
        prrax_scratch_cur = nullptr;
        prrax_pool_cur = &pool;
        prrax_scratch_bad = false;
    }
    ~PrraxScratchScope() {
        prrax_scratch_cur = prev;
        prrax_pool_cur = prev_pool;
        prrax_scratch_bad = prev_bad || prrax_scratch_bad;
    }
};

// Device buffers and settings of one planner launch (see PrrtcPlannerImpl for the layout).
struct PrraxPlanBuffers {
    float *ta_cfg, *tb_cfg;  // [batch, dim, max_nodes]
    int *ta_par, *tb_par;    // [batch, max_nodes]
    int *sizes, *completed, *iters, *conn, *solved;
    float *ktime, *wps_a, *wps_b;  // ktime [batch]; wps [batch, wps_size]
    float* path;
    int* path_len;  // [batch, max_path, dim], [batch]
    size_t wps_size;
    int max_path;
};
struct PrraxPlanSettings {
    int max_iterations;
    float step_size;
    int num_new_samples;
    int balance_mode;
    float tree_ratio;
    int dynamic_domain;
    float dd_alpha, dd_radius, dd_min_radius;
    int max_nodes, granularity, collision_mode;
    float collision_margin;
    int shortcut_rounds;
    int batch, dim, num_goals;
    int mw[4];
    int warps_per_problem;  // block = 32 * this threads (1, 2, 4); 0 (unset) = 1
    int heightmap =
        0;  // 1: the packed inputs end with a heightmap block (CollisionContext::heightmap)
    int fast_path =
        0;  // ignored: one planner kernel serves every problem (kept for positional initialisers)
    int sampler =
        1;  // 1 (default): Cranley-Patterson-shifted Halton; 0: pRRTC's shuffled-prime Halton
};

// The planner on raw device pointers: setup, persistent planning, path tracing and (optionally)
// MR. POP simplification, all on `stream`; nothing blocks the host. `inputs` is the packed
// buffer described at PrrtcPlannerImpl. Used by the FFI handler below and by callers that
// launch the planner from their own handler (crispee's TSR anytime GTMP).
static cudaError_t prrax_plan_raw(cudaStream_t stream, const float* inputs,
                                  const PrraxPlanBuffers& B, const PrraxPlanSettings& S) {
    const float* in = inputs;
    const int batch = S.batch, dim = S.dim, num_goals = S.num_goals, max_nodes = S.max_nodes;
    const int granularity = S.granularity, collision_mode = S.collision_mode;
    const float collision_margin = S.collision_margin, step_size = S.step_size;
    const int mw0 = S.mw[0], mw1 = S.mw[1], mw2 = S.mw[2], mw3 = S.mw[3];
    const float* starts_in = in;
    in += (size_t)batch * dim;
    const float* goals_in = in;
    in += (size_t)batch * num_goals * dim;
    const float* min_in = in;
    in += dim;
    const float* max_in = in;
    in += dim;
    const float* w_sph = in;
    in += (size_t)batch * mw0 * 4;
    const float* w_cap = in;
    in += (size_t)batch * mw1 * 7;
    const float* w_box = in;
    in += (size_t)batch * mw2 * 15;
    const float* w_hs = in;
    in += (size_t)batch * mw3 * 6;
    const float* counts_in = in;
    in += (size_t)batch * 4;
    const float* cons_in = in;
    in += (size_t)batch * PRRAX_CONS_SIZE;
    const float* best_in = in;  // [batch] AO-x cost bound (FLT_MAX: any path, < 0: skip)
    const float* hm_in =
        S.heightmap ? best_in + batch : nullptr;  // heightmap block, shared by the batch
    const size_t wps_size = B.wps_size;
    const int max_path = B.max_path;
    if (!prrax_pool_cur) return cudaErrorInvalidValue;  // no PrraxScratchScope open
    if (granularity < 1 || granularity > PRRAX_W_MAX) return cudaErrorInvalidValue;
    if (dim != grim::robot::n_q)
        return cudaErrorInvalidValue;  // configurations: the robot's actuated joints
    PlannerPool& g_pool = *prrax_pool_cur;
    const int min_warps = (granularity + 31) / 32;
    const int threads = std::min(PRRTC_BLOCK_THREADS_MAX,
                                 32 * std::max(min_warps, std::max(1, S.warps_per_problem)));
    const size_t plan_smem =
        sizeof(float) * prrax_plan_smem_floats(threads, granularity, collision_mode, S.heightmap);
    cudaError_t e = g_pool.reserve(batch, (size_t)4 * batch * max_nodes, threads, plan_smem);
    if (e != cudaSuccess) return e;

    BatchLayout L;
    L.ta_cfg = B.ta_cfg;
    L.tb_cfg = B.tb_cfg;
    L.wps_a = B.wps_a;
    L.wps_b = B.wps_b;
    L.radii = g_pool.radii;
    L.cost = g_pool.radii + (size_t)2 * batch * max_nodes;
    L.ta_par = B.ta_par;
    L.tb_par = B.tb_par;
    L.sizes = B.sizes;
    L.completed = B.completed;
    L.iters = B.iters;
    L.conn = B.conn;
    L.solved = B.solved;
    L.work = g_pool.ints;
    L.active = g_pool.ints + batch;
    L.t_start = g_pool.times;
    L.t_end = g_pool.times + batch;
    L.starts = starts_in;
    L.goals = goals_in;
    L.cons = cons_in;
    L.best = best_in;
    L.w_sph = w_sph;
    L.w_cap = w_cap;
    L.w_box = w_box;
    L.w_hs = w_hs;
    L.counts = counts_in;
    L.heightmap = hm_in;
    L.batch = batch;
    L.dim = dim;
    L.num_goals = num_goals;
    L.max_nodes = max_nodes;
    L.wps_size = wps_size;
    L.max_w[0] = mw0;
    L.max_w[1] = mw1;
    L.max_w[2] = mw2;
    L.max_w[3] = mw3;

    const int skip_par_clear = (max_nodes > 16384) ? 1 : 0;
    if (skip_par_clear) {
        cudaMemsetAsync(B.ta_par, 0xff, (size_t)batch * max_nodes * sizeof(int), stream);
        cudaMemsetAsync(B.tb_par, 0xff, (size_t)batch * max_nodes * sizeof(int), stream);
    }
    prrax_init_batch_kernel<<<batch, 256, 0, stream>>>(L, skip_par_clear);

    // Joint-limit proofs (auto coarse SRDF) hold only inside the bounds they were made for: a
    // call sampling outside them fails every problem instead of planning on pruned pairs.
    prrax_proof_bounds_kernel<<<1, 32, 0, stream>>>(min_in, max_in, dim, B.solved, batch);
    {
        prrax_roots_batch_kernel<<<batch, 32, 0, stream>>>(L, min_in, max_in);
        // A problem gets num_new_samples blocks while the batch is large; the grid never exceeds
        // what is resident at once (a persistent kernel must not wait on unscheduled blocks).
        const int grid = static_cast<int>(
            std::min<long long>((long long)batch * S.num_new_samples, g_pool.grid_cap));
#ifdef PRRAX_EDGE_TRACED
        if (collision_mode == 4) {
            if (PRRAX_EDGE_TIER == 2 && threads != 32 * PRRAX_EDGE_K)
                return cudaErrorInvalidConfiguration;
            if (PRRAX_EDGE_TIER !=
                0) {  // ponytail: fresh XLA scratch per call; pool it if this mode stays
                const size_t units = PRRAX_EDGE_TIER == 1 ? threads / 32 : 1;
                float* es = static_cast<float*>(
                    prrax_scratch(sizeof(float) * grid *
                                  ((size_t)prrax::edge_tables + units * prrax::edge_smem)));
                if (!es) return cudaErrorMemoryAllocation;
                e = cudaMemcpyToSymbolAsync(prrax_edge_scratch_g, &es, sizeof(es), 0,
                                            cudaMemcpyHostToDevice, stream);
                if (e != cudaSuccess) return e;
            }
        }
#endif
        prrax_ev_begin(stream);
        prrax_plan_batch_kernel<<<grid, threads, plan_smem, stream>>>(
            L, min_in, max_in, collision_mode, collision_margin, S.max_iterations, step_size,
            S.num_new_samples, S.balance_mode, S.tree_ratio, S.dynamic_domain, S.dd_alpha,
            S.dd_radius, S.dd_min_radius, granularity, S.sampler);
        prrax_ev_end(stream);
        prrax_path_batch_kernel<<<batch, 32, 0, stream>>>(
            L, B.path, B.path_len, B.ktime, (wps_size > 1) ? granularity - 1 : 0, max_path);
    }
    if (S.shortcut_rounds > 0) {
        const int seg_max = 16 * granularity;  // up to 16 steps of granularity waypoints
        // Blocks per problem: enough to fill the GPU (the shortcut graph has up to K^2/2 pairs).
        const int nb = std::max(1, g_pool.sc_cap / batch);
        const int grid = batch * nb;
        e = g_pool.reserve_seg((size_t)grid * seg_max * dim + (size_t)batch * max_path * dim +
                               (size_t)batch *
                                   (PRRAX_SC_ANCHORS * PRRAX_SC_ANCHORS + PRRAX_SC_INTS));
        if (e != cudaSuccess) return e;
        auto launch = [&](int phase, int g) {
            if (phase == 2) cudaMemsetAsync(g_pool.queue, 0, sizeof(int), stream);
            prrax_shortcut_batch_kernel<<<g, threads, 0, stream>>>(
                L, B.path, B.path_len, min_in, max_in, collision_mode, collision_margin, step_size,
                phase, max_path, g_pool.seg, seg_max, grid, granularity,
                phase == 2 ? g_pool.queue : nullptr);
        };
        // Shortcuts first (MR. POP smooths first): smoothing then only checks the few
        // waypoints left, at the same final cost per round.
        for (int r = 0; r < S.shortcut_rounds; ++r) {
            launch(4, batch);
            launch(2, grid);
            launch(3, batch);
            launch(5, grid);
            launch(6, batch);
            for (int step = 0; step < PRRAX_BSPLINE_STEPS; ++step) {
                launch(0, grid);
                launch(1, grid);
            }
        }
    }
    return cudaGetLastError();
}

// XLA FFI handler: a batch of independent problems, each with its own world. Three launches on
// XLA's stream (setup, persistent planning, path tracing); nothing blocks the host.
static ffi::Error PrrtcPlannerImpl(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    // All inputs in one buffer (one host->device copy), in this order: starts [batch, dim],
    // goals [batch, num_goals, dim], min_vals [dim], max_vals [dim], world spheres
    // [batch, mw0, 4], capsules [batch, mw1, 7], boxes [batch, mw2, 15], halfspaces
    // [batch, mw3, 6], world counts [batch, 4], constraints [batch, PRRAX_CONS_SIZE],
    // (with the heightmap attribute: then the heightmap block, see CollisionContext::heightmap),
    // AO-x cost bounds [batch].
    ffi::Buffer<ffi::DataType::F32> inputs,
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> tree_a_configs,   // [batch, dim, max_nodes]
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> tree_b_configs,   // [batch, dim, max_nodes]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> tree_a_parents,   // [batch, max_nodes]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> tree_b_parents,   // [batch, max_nodes]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> tree_sizes,       // [batch, 2]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> completed,        // [batch, 2]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> iter_count,       // [batch, 1]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> connection_info,  // [batch, 3]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> solved_flag,      // [batch, 1]
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> kernel_time_ms,   // [batch]
    ffi::Result<ffi::Buffer<ffi::DataType::F32>>
        edge_wps_a,  // [batch, max_nodes*(W-1)*dim], or [batch, 1] unconstrained
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> edge_wps_b,
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> path,      // [batch, max_path, dim]
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> path_len,  // [batch]
    int max_iterations, float step_size, int num_new_samples, int balance_mode, float tree_ratio,
    int dynamic_domain, float dd_alpha, float dd_radius, float dd_min_radius, int max_nodes,
    int granularity, int collision_mode, float collision_margin, int shortcut_rounds, int batch,
    int dim, int num_goals, int mw0, int mw1, int mw2, int mw3, int warps_per_problem,
    int heightmap, int sampler) {
    PrraxPlanBuffers B{tree_a_configs->typed_data(),
                       tree_b_configs->typed_data(),
                       tree_a_parents->typed_data(),
                       tree_b_parents->typed_data(),
                       tree_sizes->typed_data(),
                       completed->typed_data(),
                       iter_count->typed_data(),
                       connection_info->typed_data(),
                       solved_flag->typed_data(),
                       kernel_time_ms->typed_data(),
                       edge_wps_a->typed_data(),
                       edge_wps_b->typed_data(),
                       path->typed_data(),
                       path_len->typed_data(),
                       static_cast<size_t>(edge_wps_a->dimensions()[1]),
                       static_cast<int>(path->dimensions()[1])};
    PrraxPlanSettings S{max_iterations,
                        step_size,
                        num_new_samples,
                        balance_mode,
                        tree_ratio,
                        dynamic_domain,
                        dd_alpha,
                        dd_radius,
                        dd_min_radius,
                        max_nodes,
                        granularity,
                        collision_mode,
                        collision_margin,
                        shortcut_rounds,
                        batch,
                        dim,
                        num_goals,
                        {mw0, mw1, mw2, mw3},
                        warps_per_problem,
                        heightmap,
                        0,
                        sampler};
    PrraxScratchScope scope(scratch);
    const cudaError_t e = prrax_plan_raw(stream, inputs.typed_data(), B, S);
    if (e != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrrtcPlannerFfi, PrrtcPlannerImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // packed inputs (see PrrtcPlannerImpl)
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // tree_a_configs
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // tree_b_configs
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // tree_a_parents
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // tree_b_parents
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // tree_sizes
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // completed
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // iter_count
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // connection_info
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // solved_flag
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // kernel_time_ms
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // edge_wps_a
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // edge_wps_b
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // path
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // path_len
        .Attr<int>("max_iterations")
        .Attr<float>("step_size")
        .Attr<int>("num_new_samples")
        .Attr<int>("balance_mode")
        .Attr<float>("tree_ratio")
        .Attr<int>("dynamic_domain")
        .Attr<float>("dd_alpha")
        .Attr<float>("dd_radius")
        .Attr<float>("dd_min_radius")
        .Attr<int>("max_nodes")
        .Attr<int>("granularity")
        .Attr<int>("collision_mode")
        .Attr<float>("collision_margin")
        .Attr<int>("shortcut_rounds")
        .Attr<int>("batch")
        .Attr<int>("dim")
        .Attr<int>("num_goals")
        .Attr<int>("mw0")
        .Attr<int>("mw1")
        .Attr<int>("mw2")
        .Attr<int>("mw3")
        .Attr<int>("warps_per_problem")
        .Attr<int>("heightmap")  // 1: the packed inputs end with a heightmap block
        .Attr<int>("sampler")    // 0: pRRTC's shuffled-prime Halton, 1: Cranley-Patterson Halton
);

// ---- Compact entry points: the same launcher (prrax_plan_raw), trees in scratch, one output ----
// out [batch, 16 + max_path * dim]: per problem [size_a, size_b, iterations, solved, kernel ms,
// path_len, 0 x 10] then its path (path_len waypoints; -length if it did not fit, 0 unsolved).
__global__ void prrax_pack_compact_kernel(
    const int* __restrict__ sizes, const int* __restrict__ iters, const int* __restrict__ solved,
    const float* __restrict__ ktime, const int* __restrict__ path_len,
    const float* __restrict__ path, float* __restrict__ out, int max_nodes, int max_path, int dim) {
    const int p = blockIdx.x;
    float* m = out + (size_t)p * (16 + (size_t)max_path * dim);
    const int len = path_len[p];
    if (threadIdx.x < 16) {
        const int k = threadIdx.x;
        m[k] = k == 0   ? (float)min(sizes[2 * p], max_nodes)
               : k == 1 ? (float)min(sizes[2 * p + 1], max_nodes)
               : k == 2 ? (float)iters[p]
               : k == 3 ? (float)solved[p]
               : k == 4 ? ktime[p]
               : k == 5 ? (float)len
                        : 0.f;
    }
    for (int i = threadIdx.x; i < max(len, 0) * dim; i += blockDim.x)
        m[16 + i] = path[(size_t)p * max_path * dim + i];
}

// Trees and counters in scratch (prrax_scratch: XLA's or the arena), then prrax_plan_raw and the
// pack. wps: constrained problems' edge waypoints are stored (S.granularity - 1 per node).
static cudaError_t prrax_plan_compact(cudaStream_t stream, const float* inputs, float* out,
                                      const PrraxPlanSettings& S, int max_path, int constrained) {
    const size_t n = S.max_nodes, b = S.batch;
    const size_t wps_size = constrained && S.granularity > 1 ? n * (S.granularity - 1) * S.dim : 1;
    auto f = [](size_t k) {
        return static_cast<float*>(prrax_scratch(sizeof(float) * std::max<size_t>(k, 1)));
    };
    auto i = [](size_t k) {
        return static_cast<int*>(prrax_scratch(sizeof(int) * std::max<size_t>(k, 1)));
    };
    PrraxPlanBuffers B{f(b * S.dim * n),
                       f(b * S.dim * n),
                       i(b * n),
                       i(b * n),
                       i(2 * b),
                       i(2 * b),
                       i(b),
                       i(3 * b),
                       i(b),
                       f(b),
                       f(b * wps_size),
                       f(b * wps_size),
                       f(b * max_path * S.dim),
                       i(b),
                       wps_size,
                       max_path};
    if (prrax_scratch_failed()) return cudaErrorMemoryAllocation;
    cudaError_t e = prrax_plan_raw(stream, inputs, B, S);
    if (e != cudaSuccess) return e;
    prrax_pack_compact_kernel<<<S.batch, 128, 0, stream>>>(
        B.sizes, B.iters, B.solved, B.ktime, B.path_len, B.path, out, S.max_nodes, max_path, S.dim);
    return cudaGetLastError();
}

// JAX entry (one small output, for calls that do not want the trees): the packed inputs and
// settings of PrrtcPlannerFfi.
static ffi::Error PrrtcCompactImpl(
    cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::Buffer<ffi::DataType::F32> inputs,
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> out, int max_iterations, float step_size,
    int num_new_samples, int balance_mode, float tree_ratio, int dynamic_domain, float dd_alpha,
    float dd_radius, float dd_min_radius, int max_nodes, int granularity, int collision_mode,
    float collision_margin, int shortcut_rounds, int batch, int dim, int num_goals, int mw0,
    int mw1, int mw2, int mw3, int warps_per_problem, int heightmap, int sampler, int max_path,
    int constrained) {
    PrraxPlanSettings S{max_iterations,
                        step_size,
                        num_new_samples,
                        balance_mode,
                        tree_ratio,
                        dynamic_domain,
                        dd_alpha,
                        dd_radius,
                        dd_min_radius,
                        max_nodes,
                        granularity,
                        collision_mode,
                        collision_margin,
                        shortcut_rounds,
                        batch,
                        dim,
                        num_goals,
                        {mw0, mw1, mw2, mw3},
                        warps_per_problem,
                        heightmap,
                        0,
                        sampler};
    PrraxScratchScope scope(scratch);
    const cudaError_t e = prrax_plan_compact(stream, inputs.typed_data(), out->typed_data(), S,
                                             max_path, constrained);
    return e == cudaSuccess ? ffi::Error::Success()
                            : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrrtcCompactFfi, PrrtcCompactImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // packed inputs (see PrrtcPlannerImpl)
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // out [batch, 16 + max_path * dim]
        .Attr<int>("max_iterations")
        .Attr<float>("step_size")
        .Attr<int>("num_new_samples")
        .Attr<int>("balance_mode")
        .Attr<float>("tree_ratio")
        .Attr<int>("dynamic_domain")
        .Attr<float>("dd_alpha")
        .Attr<float>("dd_radius")
        .Attr<float>("dd_min_radius")
        .Attr<int>("max_nodes")
        .Attr<int>("granularity")
        .Attr<int>("collision_mode")
        .Attr<float>("collision_margin")
        .Attr<int>("shortcut_rounds")
        .Attr<int>("batch")
        .Attr<int>("dim")
        .Attr<int>("num_goals")
        .Attr<int>("mw0")
        .Attr<int>("mw1")
        .Attr<int>("mw2")
        .Attr<int>("mw3")
        .Attr<int>("warps_per_problem")
        .Attr<int>("heightmap")
        .Attr<int>("sampler")
        .Attr<int>("max_path")
        .Attr<int>("constrained"));

// C entry (benchmarks, C/C++ callers; no JAX): host inputs in, host output out, synchronous.
// Thread-safe: each host thread and device has its own stream, arena and pinned staging.
// Returns 0, or a negative code: -1 allocation failed, -2 a launch or the run failed.
struct PrraxDirectState {
    cudaStream_t stream = nullptr;
    PrraxArena arena;
    float* h_out = nullptr;
    size_t h_out_cap = 0;
    ~PrraxDirectState() {
        if (h_out) cudaFreeHost(h_out);
        if (stream) cudaStreamDestroy(stream);
    }
};
extern "C" __attribute__((visibility("default"))) int prrax_plan_direct(
    const float* h_in, long long in_floats, float* h_out, long long out_floats,
    const PrraxPlanSettings* settings, int max_path, int constrained) {
    // Sequence: per-(thread, device) state (created on first use) -> reset the arena -> copy
    // inputs up -> prrax_plan_compact -> copy the packed output to pinned staging -> sync ->
    // memcpy into the caller's h_out. The arena and staging are reused across calls.
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -2;
    thread_local std::unordered_map<int, std::unique_ptr<PrraxDirectState>> states;
    auto& st = states[dev];
    if (!st) {
        st.reset(new PrraxDirectState());
        if (cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking) != cudaSuccess) {
            st.reset();
            return -2;
        }
    }
    const size_t out_bytes = sizeof(float) * (size_t)out_floats,
                 in_bytes = sizeof(float) * (size_t)in_floats;
    if (out_bytes > st->h_out_cap) {
        if (st->h_out) cudaFreeHost(st->h_out);
        st->h_out_cap = 0;
        if (cudaHostAlloc(&st->h_out, out_bytes, cudaHostAllocDefault) != cudaSuccess) {
            st->h_out = nullptr;
            return -1;
        }
        st->h_out_cap = out_bytes;
    }
    st->arena.reset();
    PrraxArena* prev_arena = prrax_arena_cur;
    prrax_arena_cur = &st->arena;  // routes prrax_scratch() to this arena (no XLA allocator)
    cudaError_t e;
    {
        PrraxScratchScope scope;
        float* d_in = static_cast<float*>(prrax_scratch(in_bytes));
        float* d_out = static_cast<float*>(prrax_scratch(out_bytes));
        if (!d_in || !d_out) {
            prrax_arena_cur = prev_arena;
            return -1;
        }
        cudaMemcpyAsync(d_in, h_in, in_bytes, cudaMemcpyHostToDevice, st->stream);
        e = prrax_plan_compact(st->stream, d_in, d_out, *settings, max_path, constrained);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(st->h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, st->stream);
        const cudaError_t es = cudaStreamSynchronize(st->stream);
        if (e == cudaSuccess) e = es;
    }
    prrax_arena_cur = prev_arena;
    if (e == cudaErrorMemoryAllocation) return -1;
    if (e != cudaSuccess) return -2;
    memcpy(h_out, st->h_out, out_bytes);
    return 0;
}

// Batch GPU kernel exposing the planner's warp collision checker (prrtc_fkcc_warp + FastWorld)
// for million-config generality validation against mantis's full sphere_collision.
__global__ void __launch_bounds__(32)
    prrax_fast_cc_batch_kernel(const float* __restrict__ qs, int n, const float* __restrict__ g_sph,
                               int ns, const float* __restrict__ g_cap, int nc,
                               const float* __restrict__ g_box, int nb,
                               const float* __restrict__ g_hs, int nh,
                               uint8_t* __restrict__ out_hit) {
    constexpr int NQ = grim::robot::n_q;
    const int tid = threadIdx.x;
    __shared__ FastWorldCache cache;
    __shared__ float smem_X[PRRAX_FW_X_ROWS * 32];
    FastWorld fw;
    fw_build(cache, fw, g_sph, ns, g_cap, nc, g_box, nb, g_hs, nh, nullptr);
    const int idx = blockIdx.x * 32 + tid;
    if (idx < n) {
        const float* q = qs + (size_t)idx * NQ;
        const int rc =
            prrtc_fkcc_warp(q, fw, 1u << tid, prrax::n_fused_frames <= 16 ? smem_X + tid : nullptr);
        out_hit[idx] = (rc != 0) ? 1 : 0;
    }
}

// Host wrapper of prrax_fast_cc_batch_kernel: n configs [n, n_q] against one world; writes
// h_hit [n] (nonzero = collision). Synchronous and allocates/frees its own device buffers on
// the default stream (a test utility, not a hot path). Returns 0, or -1 if the run failed.
extern "C" __attribute__((visibility("default"))) int prrax_fast_cc_batch(
    const float* h_qs, int n, const float* h_sph, int ns, const float* h_cap, int nc,
    const float* h_box, int nb, const float* h_hs, int nh, uint8_t* h_hit) {
    if (n <= 0) return 0;
    constexpr int NQ = grim::robot::n_q;
    float *d_qs = nullptr, *d_sph = nullptr, *d_cap = nullptr, *d_box = nullptr, *d_hs = nullptr;
    uint8_t* d_hit = nullptr;
    cudaMalloc(&d_qs, sizeof(float) * (size_t)n * NQ);
    cudaMalloc(&d_hit, sizeof(uint8_t) * (size_t)n);
    cudaMemcpy(d_qs, h_qs, sizeof(float) * (size_t)n * NQ, cudaMemcpyHostToDevice);
    if (ns > 0) {
        cudaMalloc(&d_sph, sizeof(float) * ns * 4);
        cudaMemcpy(d_sph, h_sph, sizeof(float) * ns * 4, cudaMemcpyHostToDevice);
    }
    if (nc > 0) {
        cudaMalloc(&d_cap, sizeof(float) * nc * 7);
        cudaMemcpy(d_cap, h_cap, sizeof(float) * nc * 7, cudaMemcpyHostToDevice);
    }
    if (nb > 0) {
        cudaMalloc(&d_box, sizeof(float) * nb * 15);
        cudaMemcpy(d_box, h_box, sizeof(float) * nb * 15, cudaMemcpyHostToDevice);
    }
    if (nh > 0) {
        cudaMalloc(&d_hs, sizeof(float) * nh * 6);
        cudaMemcpy(d_hs, h_hs, sizeof(float) * nh * 6, cudaMemcpyHostToDevice);
    }
    const int blocks = (n + 31) / 32;
    prrax_fast_cc_batch_kernel<<<blocks, 32>>>(d_qs, n, d_sph, ns, d_cap, nc, d_box, nb, d_hs, nh,
                                               d_hit);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess)
        cudaMemcpy(h_hit, d_hit, sizeof(uint8_t) * (size_t)n, cudaMemcpyDeviceToHost);
    cudaFree(d_qs);
    cudaFree(d_hit);
    if (d_sph) cudaFree(d_sph);
    if (d_cap) cudaFree(d_cap);
    if (d_box) cudaFree(d_box);
    if (d_hs) cudaFree(d_hs);
    return (err == cudaSuccess) ? 0 : -1;
}

// Frame poses of this build's FK at configurations q [B, dim] -> T [B, n_frames, 7]. Checks a
// traced build against the baked-table FK: ptxas has miscompiled large cricket2 traces before.
__global__ void prrax_fk_kernel(const float* __restrict__ q, float* __restrict__ T, int batch,
                                int dim) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    grim::robot::frame_poses(q + b * dim, nullptr, T + (size_t)b * grim::robot::n_frames * 7);
}

static ffi::Error PrraxFkImpl(cudaStream_t stream, ffi::Buffer<ffi::DataType::F32> q,
                              ffi::Result<ffi::Buffer<ffi::DataType::F32>> T) {
    const int batch = static_cast<int>(q.dimensions()[0]);
    const int dim = static_cast<int>(q.dimensions()[1]);
    prrax_fk_kernel<<<(batch + 63) / 64, 64, 0, stream>>>(q.typed_data(), T->typed_data(), batch,
                                                          dim);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? ffi::Error::Success()
                            : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(PrraxFkFfi, PrraxFkImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::DataType::F32>>()
                                  .Ret<ffi::Buffer<ffi::DataType::F32>>());

// Constraint error and projection of this build at configurations q [B, dim]:
// err2 [B] = sum over constraints of |d|^2 at q, q_proj [B, dim] and ok [B] from tsr_project.
__global__ void prrax_tsr_kernel(const float* __restrict__ q, const float* __restrict__ cons,
                                 const float* __restrict__ lo, const float* __restrict__ hi,
                                 float* __restrict__ err2, float* __restrict__ q_proj,
                                 int* __restrict__ ok, int batch, int dim) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    float x[CONFIG_DIM_MAX];
    for (int k = 0; k < dim; ++k) x[k] = q[b * dim + k];
    err2[b] = prrax_cons::tsr_error_all(cons, x);
    ok[b] = prrax_cons::tsr_project(cons, x, lo, hi) ? 1 : 0;
    for (int k = 0; k < dim; ++k) q_proj[b * dim + k] = x[k];
}

static ffi::Error PrraxTsrImpl(cudaStream_t stream, ffi::Buffer<ffi::DataType::F32> q,
                               ffi::Buffer<ffi::DataType::F32> cons,
                               ffi::Buffer<ffi::DataType::F32> lo,
                               ffi::Buffer<ffi::DataType::F32> hi,
                               ffi::Result<ffi::Buffer<ffi::DataType::F32>> err2,
                               ffi::Result<ffi::Buffer<ffi::DataType::F32>> q_proj,
                               ffi::Result<ffi::Buffer<ffi::DataType::S32>> ok) {
    const int batch = static_cast<int>(q.dimensions()[0]);
    const int dim = static_cast<int>(q.dimensions()[1]);
    prrax_tsr_kernel<<<(batch + 63) / 64, 64, 0, stream>>>(
        q.typed_data(), cons.typed_data(), lo.typed_data(), hi.typed_data(), err2->typed_data(),
        q_proj->typed_data(), ok->typed_data(), batch, dim);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? ffi::Error::Success()
                            : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrraxTsrFfi, PrraxTsrImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // q [B, dim]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // constraints [PRRAX_CONS_SIZE]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // lo [dim]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // hi [dim]
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // err2 [B]
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // q_proj [B, dim]
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // ok [B]
);

// Per-configuration collision verdicts of this build's checker (the planner's exact model:
// baked spheres + self pairs, per-call world), so callers can compare it against other
// checkers. One thread per configuration; binary (mode 0) or coarse (mode 2).
__device__ int g_never_solved = 0;
__global__ void prrax_cc_kernel(const float* __restrict__ q, const float* __restrict__ w_sph,
                                const float* __restrict__ w_cap, const float* __restrict__ w_box,
                                const float* __restrict__ w_hs, const float* __restrict__ counts,
                                const float* __restrict__ hm, int* __restrict__ hit, int batch,
                                int dim, int mode) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    CollisionContext ctx;
    ctx.world_spheres = w_sph;
    ctx.world_capsules = w_cap;
    ctx.world_boxes = w_box;
    ctx.world_halfspaces = w_hs;
    ctx.n_world_spheres = static_cast<int>(counts[0]);
    ctx.n_world_capsules = static_cast<int>(counts[1]);
    ctx.n_world_boxes = static_cast<int>(counts[2]);
    ctx.n_world_halfspaces = static_cast<int>(counts[3]);
    ctx.heightmap = hm;
    ctx.enabled =
        (prrax::n_spheres > 0 && (counts[0] > 0.f || counts[1] > 0.f || counts[2] > 0.f ||
                                  counts[3] > 0.f || has_heightmap(hm) || prrax::n_self_pairs > 0))
            ? 1
            : 0;
    ctx.collision_mode = mode;
    ctx.collision_margin = 0.f;
    ctx.solved = &g_never_solved;
    float x[CONFIG_DIM_MAX];
    for (int k = 0; k < dim; ++k) x[k] = q[b * dim + k];
    hit[b] = prrtc_config_in_collision(x, ctx) ? 1 : 0;
}

static ffi::Error PrraxCcImpl(cudaStream_t stream, ffi::Buffer<ffi::DataType::F32> q,
                              ffi::Buffer<ffi::DataType::F32> w_sph,
                              ffi::Buffer<ffi::DataType::F32> w_cap,
                              ffi::Buffer<ffi::DataType::F32> w_box,
                              ffi::Buffer<ffi::DataType::F32> w_hs,
                              ffi::Buffer<ffi::DataType::F32> counts,
                              ffi::Buffer<ffi::DataType::F32> hm,
                              ffi::Result<ffi::Buffer<ffi::DataType::S32>> hit, int mode) {
    const int batch = static_cast<int>(q.dimensions()[0]);
    const int dim = static_cast<int>(q.dimensions()[1]);
    prrax_cc_kernel<<<(batch + 63) / 64, 64, 0, stream>>>(
        q.typed_data(), w_sph.typed_data(), w_cap.typed_data(), w_box.typed_data(),
        w_hs.typed_data(), counts.typed_data(), hm.typed_data(), hit->typed_data(), batch, dim,
        mode);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? ffi::Error::Success()
                            : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrraxCcFfi, PrraxCcImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // q [B, dim]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // world spheres [1, mw0, 4]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // capsules [1, mw1, 7]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // boxes [1, mw2, 15]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // halfspaces [1, mw3, 6]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // counts [1, 4]
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // heightmap block (9 zeros: none)
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // hit [B]
        .Attr<int>("mode"));

// MR. POP simplification of caller-supplied paths (e.g. a path stitched from many planner
// calls), with exactly the schedule PrrtcPlannerImpl runs on its own traced path: per round,
// the shortcut graph (phases 4, 2, 3, 5, 6) then PRRAX_BSPLINE_STEPS smoothing sweeps (0, 1).
__global__ void prrax_fill_int_kernel(int* x, int n, int v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

// In place on device: `path` [batch, max_path, dim] / `path_len` [batch]. `inputs` packs
// min_vals [dim], max_vals [dim], world spheres [batch, mw0, 4], capsules [batch, mw1, 7], boxes
// [batch, mw2, 15], halfspaces [batch, mw3, 6], counts [batch, 4], constraints
// [batch, PRRAX_CONS_SIZE] and, with `heightmap`, the heightmap block (CollisionContext::heightmap).
static cudaError_t prrax_simplify_raw(cudaStream_t stream, const float* inputs, float* path,
                                      int* path_len, int max_path, int rounds, float step_size,
                                      int granularity, int collision_mode, float collision_margin,
                                      int batch, int dim, const int mw[4],
                                      int parts = 3,  // parts: 1 shortcut, 2 smooth
                                      int warps_per_problem = 1, int heightmap = 0) {
    const float* in = inputs;
    const float* min_in = in;
    in += dim;
    const float* max_in = in;
    in += dim;
    const float* w_sph = in;
    in += (size_t)batch * mw[0] * 4;
    const float* w_cap = in;
    in += (size_t)batch * mw[1] * 7;
    const float* w_box = in;
    in += (size_t)batch * mw[2] * 15;
    const float* w_hs = in;
    in += (size_t)batch * mw[3] * 6;
    const float* counts_in = in;
    in += (size_t)batch * 4;
    const float* cons_in = in;
    if (!prrax_pool_cur) return cudaErrorInvalidValue;  // no PrraxScratchScope open
    if (granularity < 1 || granularity > PRRAX_W_MAX) return cudaErrorInvalidValue;
    PlannerPool& g_pool = *prrax_pool_cur;
    const int min_warps = (granularity + 31) / 32;
    const int threads =
        std::min(PRRTC_BLOCK_THREADS_MAX, 32 * std::max(min_warps, std::max(1, warps_per_problem)));
    cudaError_t e = g_pool.reserve(batch, 1, threads);
    if (e != cudaSuccess) return e;
    BatchLayout L{};
    L.solved = g_pool.ints;  // every problem "solved"
    prrax_fill_int_kernel<<<(batch + 255) / 256, 256, 0, stream>>>(L.solved, batch, 1);
    L.cons = cons_in;
    L.w_sph = w_sph;
    L.w_cap = w_cap;
    L.w_box = w_box;
    L.w_hs = w_hs;
    L.counts = counts_in;
    L.heightmap = heightmap ? cons_in + (size_t)batch * PRRAX_CONS_SIZE
                            : nullptr;  // block after the constraints
    L.batch = batch;
    L.dim = dim;
    for (int k = 0; k < 4; ++k) L.max_w[k] = mw[k];
    const int seg_max = 16 * granularity;
    const int nb = std::max(1, g_pool.sc_cap / batch);
    const int grid = batch * nb;
    e = g_pool.reserve_seg((size_t)grid * seg_max * dim + (size_t)batch * max_path * dim +
                           (size_t)batch * (PRRAX_SC_ANCHORS * PRRAX_SC_ANCHORS + PRRAX_SC_INTS));
    if (e != cudaSuccess) return e;
    auto launch = [&](int phase, int g) {
        if (phase == 2) cudaMemsetAsync(g_pool.queue, 0, sizeof(int), stream);
        prrax_shortcut_batch_kernel<<<g, threads, 0, stream>>>(
            L, path, path_len, min_in, max_in, collision_mode, collision_margin, step_size, phase,
            max_path, g_pool.seg, seg_max, grid, granularity, phase == 2 ? g_pool.queue : nullptr);
    };
    for (int r = 0; r < rounds; ++r) {
        if (parts & 1) {
            launch(4, batch);
            launch(2, grid);
            launch(3, batch);
            launch(5, grid);
            launch(6, batch);
        }
        if (parts & 2)
            for (int step = 0; step < PRRAX_BSPLINE_STEPS; ++step) {
                launch(0, grid);
                launch(1, grid);
            }
    }
    return cudaGetLastError();
}

// XLA FFI handler of prrax_simplify_raw: copies path_in to the output, then simplifies it in
// place on XLA's stream with scratch from XLA's allocator.
static ffi::Error PrraxSimplifyImpl(
    cudaStream_t stream, ffi::ScratchAllocator scratch,
    ffi::Buffer<ffi::DataType::F32> inputs,   // see prrax_simplify_raw
    ffi::Buffer<ffi::DataType::F32> path_in,  // [batch, max_path, dim]
    ffi::Buffer<ffi::DataType::S32> len_in,   // [batch]
    ffi::Result<ffi::Buffer<ffi::DataType::F32>> path,
    ffi::Result<ffi::Buffer<ffi::DataType::S32>> path_len, int rounds, float step_size,
    int granularity, int collision_mode, float collision_margin, int batch, int dim, int mw0,
    int mw1, int mw2, int mw3, int parts, int warps_per_problem, int heightmap) {
    const int max_path = static_cast<int>(path->dimensions()[1]);
    cudaMemcpyAsync(path->typed_data(), path_in.typed_data(),
                    sizeof(float) * (size_t)batch * max_path * dim, cudaMemcpyDeviceToDevice,
                    stream);
    cudaMemcpyAsync(path_len->typed_data(), len_in.typed_data(), sizeof(int) * batch,
                    cudaMemcpyDeviceToDevice, stream);
    const int mw[4] = {mw0, mw1, mw2, mw3};
    PrraxScratchScope scope(scratch);
    const cudaError_t e =
        prrax_simplify_raw(stream, inputs.typed_data(), path->typed_data(), path_len->typed_data(),
                           max_path, rounds, step_size, granularity, collision_mode,
                           collision_margin, batch, dim, mw, parts, warps_per_problem, heightmap);
    return e == cudaSuccess ? ffi::Error::Success()
                            : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrraxSimplifyFfi, PrraxSimplifyImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // packed inputs
        .Arg<ffi::Buffer<ffi::DataType::F32>>()  // path_in [batch, max_path, dim]
        .Arg<ffi::Buffer<ffi::DataType::S32>>()  // len_in [batch]
        .Ret<ffi::Buffer<ffi::DataType::F32>>()  // path
        .Ret<ffi::Buffer<ffi::DataType::S32>>()  // path_len
        .Attr<int>("rounds")
        .Attr<float>("step_size")
        .Attr<int>("granularity")
        .Attr<int>("collision_mode")
        .Attr<float>("collision_margin")
        .Attr<int>("batch")
        .Attr<int>("dim")
        .Attr<int>("mw0")
        .Attr<int>("mw1")
        .Attr<int>("mw2")
        .Attr<int>("mw3")
        .Attr<int>("parts")              // 1 shortcut graph, 2 B-spline smoothing, 3 both
        .Attr<int>("warps_per_problem")  // block = 32 * this threads
        .Attr<int>("heightmap")          // 1: the packed inputs end with a heightmap block
);
