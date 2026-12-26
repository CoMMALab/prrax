// FLASK-RRTConnect: pRRTC's parallel RRT-Connect in flat state space (Duong et al., "Ultrafast
// Sampling-based Kinodynamic Planning via Differential Flatness", T-RO 2026; OMPL's FlatStateSpace
// + RRTConnect + FlatVampMotionValidator are the reference). A node is z = [q, qd], an edge the
// closed-form cubic of prrtc_flat_edge.cuh, and the result a timed trajectory that meets the joint
// position, velocity and acceleration limits. A build of its own (jax/flask.py): the geometric
// planner's kernels and build time are untouched. Collision checks are the planner's warp checker, one
// lane per time sample, held objects included.
//
// Per iteration a block samples a state, takes the nearest node of its tree in OMPL's flat state
// metric, extends by at most `range` seconds of the path between them, and connects the new node to
// the nearest node of the other tree along one path, `range` seconds at a time (a piece of an optimal
// path is optimal, so its nodes lie on the same cubic). Start-tree edges run node -> child in time,
// goal-tree edges child -> node.
#include "prrtc_planner.cu"
#include "prrtc_flat_edge.cuh"

namespace prrax_flat {

constexpr int D = grim::robot::n_q, Z = 2 * D;
constexpr int KNOTS = 128;               // knots of a returned trajectory; the shortcut graph's size
constexpr int SPLIT = 48;                // knots a shortcut round subdivides a trajectory into
constexpr int ROW = Z + 1;               // knot: q, qd, duration of the segment that ends at it
constexpr int HEAD = 8;                  // result header: solved, knots, iterations, tree sizes, duration, cost,
                                         // roots in collision
constexpr float ROOT_SLACK = 1.f / 32.f; // rad: see roots_kernel

struct Job {
    const float *starts, *goals, *lo, *hi, *vmax, *amax;            // [B, Z], [B, G, Z], [D] each
    const float *w_sph, *w_cap, *w_box, *w_hs, *counts, *att;       // prrax's packing; att [B, held objects]
    int mw[4], batch, goals_n, max_nodes, max_iterations, seed;
    float rho, range;
    float *z[2], *dur[2];                // trees: [B, Z, max_nodes], [B, max_nodes] edge to the parent
    int *par[2], *size, *iters, *solved, *conn;                     // size [B, 2], conn [B, 2]
    float *conn_T;                       // [B] the connecting edge
    float *traj, *traj2;                 // [B, KNOTS, ROW]
    int *len, *queue;                    // [B]
    int *stuck;                          // [B, 1 + G] roots_kernel: the start / goal collides itself
    float *C, *DT;                       // [B, KNOTS, KNOTS] shortcut costs and durations
};

__device__ __forceinline__ float urand(unsigned a, unsigned b, unsigned c, unsigned d) {   // [0, 1), hashed
    unsigned v[4] = {a * 1664525u + 1013904223u, b * 1664525u + 1013904223u, c * 1664525u + 1013904223u,
                     d * 1664525u + 1013904223u};                                         // pcg4d
    for (int r = 0; r < 2; ++r) {
        v[0] += v[1] * v[3]; v[1] += v[2] * v[0]; v[2] += v[0] * v[1]; v[3] += v[1] * v[2];
        if (!r) for (int k = 0; k < 4; ++k) v[k] ^= v[k] >> 16;
    }
    return (v[0] >> 8) * (1.f / 16777216.f);
}

// The collision world and checker of one problem at a time, and the edge between two shared states.
struct Block {
    FastWorldCache cache;
    float z0[Z], z1[Z];                  // the edge, forward in time
    float T;
    int nstuck;                          // roots of this problem in collision, and where they are
    const int* stuck;
    const float *start, *goals;
    int goals_n;
};

__device__ void load_world(const Job& J, int p, Block& B, FastWorld& fw, const int* solved) {
    const float* c = J.counts + p * 4;
    fw_build(B.cache, fw, J.w_sph + (size_t)p * J.mw[0] * 4, (int)c[0], J.w_cap + (size_t)p * J.mw[1] * 7, (int)c[1],
             J.w_box + (size_t)p * J.mw[2] * 15, (int)c[2], J.w_hs + (size_t)p * J.mw[3] * 6, (int)c[3], solved);
    const float* att = J.att + p * PRRAX_ATT_MAX * PRRAX_ATT_STRIDE;
    if (att[0] > 0.f) { fw.attached = att; fw.enabled = 1; }
    if (threadIdx.x == 0) {
        B.nstuck = 0;
        if (J.stuck) {
            B.stuck = J.stuck + p * (1 + J.goals_n); B.goals_n = J.goals_n;
            B.start = J.starts + p * Z; B.goals = J.goals + (size_t)p * J.goals_n * Z;
            for (int g = 0; g <= J.goals_n; ++g) B.nstuck += B.stuck[g];
        }
    }
    __syncthreads();
}

// Whether q is within ROOT_SLACK of a start or goal that is itself in collision.
__device__ __noinline__ bool leaving_root(const Block& B, const float* q) {
    for (int g = 0; g <= B.goals_n; ++g) {
        if (!B.stuck[g]) continue;
        const float* r = g ? B.goals + (size_t)(g - 1) * Z : B.start;
        float d2 = 0.f;
        for (int j = 0; j < D; ++j) d2 += (q[j] - r[j]) * (q[j] - r[j]);
        if (d2 <= ROOT_SLACK * ROOT_SLACK) return true;
    }
    return false;
}

// Sets B.T to the best duration within the limits (0: none). T* if it qualifies; else the shortest
// longer one, every thread trying one of T* 1.04^tid (up to 12x): a path too fast for the limits
// usually only needs more time, which OMPL and the paper leave to other samples. Collective.
__device__ __noinline__ void steer(const Job& J, Block& B) {
    const float T = best_time(terms<D>(B.z0, B.z1), J.rho) * powf(1.04f, threadIdx.x);
    int k = threadIdx.x;
    float v = T > 0.f && within_limits<D>(B.z0, B.z1, T, J.lo, J.hi, J.vmax, J.amax) ? T : FLT_MAX;
    prrax_block_argmin(v, k);
    if (threadIdx.x == 0) B.T = v < FLT_MAX ? v : 0.f;
    __syncthreads();
}

// Whether the edge collides on [t0, t1], ends included: samples 1 / PRRAX_RESOLUTION rad of joint
// motion apart at most (64 per rad unless the context says otherwise), 32 lanes per warp call. Collective.
__device__ __noinline__ bool collides(const Block& B, const FastWorld& fw, float t0, float t1, float* X) {
    const int n = max(1, (int)ceilf((t1 - t0) * peak_speed<D>(B.z0, B.z1, B.T) * PRRAX_RESOLUTION)) + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int k0 = 0; k0 < n; k0 += blockDim.x) {
        const int w0 = k0 + warp * 32, active = min(32, n - w0);
        int rc = 0;
        bool go = lane < active;
        unsigned mask = active >= 32 ? 0xffffffffu : active > 0 ? (1u << active) - 1u : 0u;
        float z[Z];
        if (go) state<D>(B.z0, B.z1, B.T, t0 + (t1 - t0) * (float)(w0 + lane) / (float)(n - 1), z);
        FastWorld w = fw;
        if (B.nstuck) {
            go = go && !leaving_root(B, z);
            mask = __ballot_sync(0xffffffffu, go);
            w.solved = nullptr;                                      // its poll needs lane 0
        }
        if (go) rc = prrtc_fkcc_warp(z, w, mask, warp == 0 ? X + lane : nullptr);
        if (__syncthreads_or(rc != 0)) return true;
    }
    return false;
}

__global__ void init_kernel(Job J) {
    const int p = blockIdx.x, n = J.max_nodes;
    for (int i = threadIdx.x; i < n; i += blockDim.x) J.par[0][p * n + i] = J.par[1][p * n + i] = -1;
    __syncthreads();
    if (threadIdx.x) return;
    for (int t = 0; t < 2; ++t)
        for (int g = 0; g < (t ? J.goals_n : 1); ++g) {             // a root is its own parent
            for (int d = 0; d < Z; ++d)
                J.z[t][((size_t)p * Z + d) * n + g] = t ? J.goals[((size_t)p * J.goals_n + g) * Z + d] : J.starts[p * Z + d];
            J.par[t][p * n + g] = g; J.dur[t][p * n + g] = 0.f;
        }
    J.size[2 * p] = 1; J.size[2 * p + 1] = J.goals_n;
    J.iters[p] = J.solved[p] = J.len[p] = 0;
}

// A start or goal can be in collision itself (a folded pose in a padded sphere model, a grasp pose
// within the obstacles' margin). The geometric planner leaves such a root, never looking at the first
// 1 / 32 rad of an edge; here a path starts from rest, so its first samples are all at the root. Samples
// within ROOT_SLACK of such a root, and only of such a root, are exempt, and the result says so.
__global__ void roots_kernel(Job J) {
    __shared__ Block B;
    const int p = blockIdx.x, lane = threadIdx.x;                    // one warp
    int* out = J.stuck;
    J.stuck = nullptr;
    FastWorld fw;
    load_world(J, p, B, fw, nullptr);
    for (int g0 = 0; g0 <= J.goals_n; g0 += 32) {
        const int g = g0 + lane, active = min(32, 1 + J.goals_n - g0);
        if (lane >= active) continue;
        const float* z = g ? J.goals + ((size_t)p * J.goals_n + g - 1) * Z : J.starts + p * Z;
        // each lane alone: a warp call reports the hit of any lane
        for (int l = 0; l < active; ++l)
            if (l == lane) out[p * (1 + J.goals_n) + g] = prrtc_fkcc_warp(z, fw, 1u << lane, nullptr) != 0;
    }
}

__global__ void plan_kernel(Job J) {
    const int tid = threadIdx.x, bid = blockIdx.x, n = J.max_nodes;
    __shared__ Block B;
    __shared__ float cur[Z];
    __shared__ int it_sh, idx_sh, stop_sh;
    extern __shared__ float smem[];                                 // warp 0's FK frames
    float wq = 0.f, wv = 0.f;                                       // OMPL's weights: 1 / extent
    for (int j = 0; j < D; ++j) { wq += (J.hi[j] - J.lo[j]) * (J.hi[j] - J.lo[j]); wv += 4.f * J.vmax[j] * J.vmax[j]; }
    wq = 1.f / sqrtf(wq); wv = 1.f / sqrtf(wv);

    for (int q = 0; q < J.batch; ++q) {                             // its own problem, then any unsolved one
        const int p = (bid + q) % J.batch;
        int* solved = J.solved + p;
        auto done = [&]() -> bool {
            __syncthreads();
            if (tid == 0) stop_sh = volatile_load(solved) != 0;
            __syncthreads();
            return stop_sh != 0;
        };
        if (done()) continue;
        FastWorld fw;
        load_world(J, p, B, fw, solved);

        // The published node of tree t nearest to z (shared). Collective.
        auto nearest = [&](int t, const float* z) -> int {
            const float* N = J.z[t] + (size_t)p * Z * n;
            const int* par = J.par[t] + (size_t)p * n;
            if (tid == 0) idx_sh = min(volatile_load(J.size + 2 * p + t), n);
            __syncthreads();
            float best = FLT_MAX; int at = 0;
            for (int i = tid, m = idx_sh; i < m; i += blockDim.x) {
                if (volatile_load(par + i) < 0) continue;           // claimed, not written yet
                float a = 0.f, b = 0.f;
                for (int d = 0; d < D; ++d) {
                    const float x = __ldcg(N + (size_t)d * n + i) - z[d], y = __ldcg(N + (size_t)(D + d) * n + i) - z[D + d];
                    a += x * x; b += y * y;
                }
                const float dist = wq * sqrtf(a) + wv * sqrtf(b);
                if (dist < best) { best = dist; at = i; }
            }
            prrax_block_argmin(best, at);
            return at;
        };
        auto load = [&](int t, int i, float* z) {                   // collective, then sync
            for (int d = tid; d < Z; d += blockDim.x) z[d] = J.z[t][((size_t)p * Z + d) * n + i];
        };
        // Appends `cur`, `T` seconds from its parent; -1 (and the problem fails) when the tree is full.
        auto append = [&](int t, int parent, float T) -> int {
            if (tid == 0) idx_sh = atomicAdd(J.size + 2 * p + t, 1);
            __syncthreads();
            const int i = idx_sh;
            if (i >= n) { if (tid == 0) atomicCAS(solved, 0, -1); return -1; }
            for (int d = tid; d < Z; d += blockDim.x) J.z[t][((size_t)p * Z + d) * n + i] = cur[d];
            if (tid == 0) J.dur[t][(size_t)p * n + i] = T;
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch(J.par[t] + (size_t)p * n + i, parent);
            return i;
        };
        // Follows the edge (B.z0, B.z1) from node `from` of tree t, `range` seconds at a time (backwards
        // for the goal tree), appending the state each piece reaches. !join: one piece, returns its node
        // (or -1). join: up to the far end, a node of the other tree; returns the last node before it,
        // `piece` seconds away, or -1 if a piece collides (the nodes added until then stay). Collective.
        auto walk = [&](int t, int from, bool join, float& piece) -> int {
            const float T = B.T;
            for (float s = 0.f;;) {
                const bool last = T - s <= J.range * 1.001f;
                const float e = last ? T : s + J.range;
                if (done() || collides(B, fw, t ? T - e : s, t ? T - s : e, smem)) return -1;
                piece = e - s;
                if (join && last) return from;
                __syncthreads();
                if (tid == 0) state<D>(B.z0, B.z1, T, t ? T - e : e, cur);
                __syncthreads();
                from = append(t, from, piece);
                if (from < 0 || !join) return from;
                s = e;
            }
        };
        auto connect = [&](int t, int from) {                       // node `from` (state `cur`) to the other tree
            const int o = nearest(1 - t, cur);
            load(1 - t, o, t ? B.z0 : B.z1);
            for (int d = tid; d < Z; d += blockDim.x) (t ? B.z1 : B.z0)[d] = cur[d];
            __syncthreads();
            steer(J, B);
            float piece;
            if (B.T <= 0.f || (from = walk(t, from, true, piece)) < 0) return;
            if (tid == 0 && atomicCAS(solved, 0, 1) == 0) {
                J.conn[2 * p + t] = from; J.conn[2 * p + 1 - t] = o;
                J.conn_T[p] = piece;
            }
        };

        while (!done()) {
            if (tid == 0) it_sh = atomicAdd(J.iters + p, 1);
            __syncthreads();
            const int it = it_sh;
            if (it >= J.max_iterations) {
                if (tid == 0) atomicCAS(solved, 0, -1);
                continue;
            }
            if (it == 0) {                                          // the direct path first (VAMP)
                load(0, 0, cur);
                __syncthreads();
                connect(0, 0);
                continue;
            }
            const int t = it & 1;                                   // the trees take turns (OMPL)
            float* zs = t ? B.z0 : B.z1;
            for (int d = tid; d < Z; d += blockDim.x) {
                const float u = urand(it, d, p, J.seed);
                zs[d] = d < D ? J.lo[d] + u * (J.hi[d] - J.lo[d]) : (2.f * u - 1.f) * J.vmax[d - D];
            }
            __syncthreads();
            const int near = nearest(t, zs);
            load(t, near, t ? B.z1 : B.z0);
            __syncthreads();
            steer(J, B);
            if (B.T <= 0.f) continue;
            float piece;
            const int added = walk(t, near, false, piece);
            if (added >= 0) connect(t, added);
        }
    }
}

// The solved problem's trajectory, start to goal, from the two trees.
__global__ void trace_kernel(Job J) {
    const int p = blockIdx.x, n = J.max_nodes;
    if (threadIdx.x || J.solved[p] != 1) return;
    float* R = J.traj + (size_t)p * KNOTS * ROW;
    const int *pa = J.par[0] + (size_t)p * n, *pb = J.par[1] + (size_t)p * n;
    int a = J.conn[2 * p], b = J.conn[2 * p + 1], na = 1, nb = 1;
    for (int i = a; pa[i] != i; i = pa[i]) ++na;
    for (int i = b; pb[i] != i; i = pb[i]) ++nb;
    if (na + nb > KNOTS) { J.solved[p] = -2; J.len[p] = na + nb; return; }
    J.len[p] = na + nb;
    auto put = [&](int row, int t, int i, float T) {
        for (int d = 0; d < Z; ++d) R[row * ROW + d] = J.z[t][((size_t)p * Z + d) * n + i];
        R[row * ROW + Z] = T;
    };
    for (int k = na - 1; k >= 0; --k, a = pa[a]) put(k, 0, a, J.dur[0][(size_t)p * n + a]);
    float T = J.conn_T[p];
    for (int k = na; k < na + nb; ++k) { put(k, 1, b, T); T = J.dur[1][(size_t)p * n + b]; b = pb[b]; }
}

// Shortcutting (the paper's Alg. 4, as a graph like the geometric planner's): each round cuts the
// segments into up to SPLIT pieces of similar duration, steers between every pair of knots and keeps
// the cheapest chain. A piece of a segment costs its share, so a round never costs more. Three phases:
// split_kernel (one block per problem), pairs_kernel (all blocks), chain_kernel (one per problem).
__global__ void split_kernel(Job J) {
    const int p = blockIdx.x;
    float *R = J.traj + (size_t)p * KNOTS * ROW, *Q = J.traj2 + (size_t)p * KNOTS * ROW;
    float *C = J.C + (size_t)p * KNOTS * KNOTS, *DT = J.DT + (size_t)p * KNOTS * KNOTS;
    for (int i = threadIdx.x; i < KNOTS * KNOTS; i += blockDim.x) C[i] = FLT_MAX;
    __syncthreads();
    if (threadIdx.x) return;
    J.queue[p] = 0;
    if (J.solved[p] != 1) return;
    const int m = J.len[p];
    float total = 0.f;
    for (int k = 1; k < m; ++k) total += R[k * ROW + Z];
    int c = 1;
    for (int d = 0; d < ROW; ++d) Q[d] = R[d];
    for (int k = 1; k < m; ++k) {
        const float *z0 = R + (k - 1) * ROW, *z1 = R + k * ROW, T = z1[Z];
        const int s = max(1, min((int)roundf(SPLIT * T / total), KNOTS - c - (m - 1 - k)));
        for (int i = 1; i <= s; ++i, ++c) {
            float* q = Q + c * ROW;
            if (i == s) for (int d = 0; d < Z; ++d) q[d] = z1[d];
            else state<D>(z0, z1, T, T * i / s, q);
            q[Z] = T / s;
            C[(c - 1) * KNOTS + c] = cost(terms<D>(q - ROW, q), q[Z], J.rho);
            DT[(c - 1) * KNOTS + c] = q[Z];
        }
    }
    J.len[p] = c;
}

__global__ void pairs_kernel(Job J) {
    __shared__ Block B;
    __shared__ int k_sh;
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    for (int s = 0; s < J.batch; ++s) {
        const int p = (blockIdx.x + s) % J.batch, m = J.len[p], total = m * (m - 1) / 2;
        if (J.solved[p] != 1) continue;
        FastWorld fw;
        load_world(J, p, B, fw, nullptr);
        const float* Q = J.traj2 + (size_t)p * KNOTS * ROW;
        float *C = J.C + (size_t)p * KNOTS * KNOTS, *DT = J.DT + (size_t)p * KNOTS * KNOTS;
        while (true) {
            if (tid == 0) k_sh = atomicAdd(J.queue + p, 1);
            __syncthreads();
            int k = k_sh, span = m - 1;
            if (k >= total) break;
            while (k >= m - span) { k -= m - span; --span; }        // longest spans first
            const int i = k, j = k + span;
            for (int d = tid; d < Z; d += blockDim.x) { B.z0[d] = Q[i * ROW + d]; B.z1[d] = Q[j * ROW + d]; }
            __syncthreads();
            steer(J, B);
            if (B.T <= 0.f) continue;
            const float c = cost(terms<D>(B.z0, B.z1), B.T, J.rho);
            float along = 0.f;                                      // what it would replace
            for (int l = i + 1; l <= j; ++l)
                along += cost(terms<D>(Q + (l - 1) * ROW, Q + l * ROW), Q[l * ROW + Z], J.rho);
            if (c >= along * (1.f - 1e-4f) || collides(B, fw, 0.f, B.T, smem)) continue;
            __syncthreads();
            if (tid == 0) { C[i * KNOTS + j] = c; DT[i * KNOTS + j] = B.T; }
        }
        __syncthreads();
    }
}

__global__ void chain_kernel(Job J) {
    const int p = blockIdx.x;
    if (threadIdx.x || J.solved[p] != 1) return;
    float *R = J.traj + (size_t)p * KNOTS * ROW, *Q = J.traj2 + (size_t)p * KNOTS * ROW;
    const float *C = J.C + (size_t)p * KNOTS * KNOTS, *DT = J.DT + (size_t)p * KNOTS * KNOTS;
    const int m = J.len[p];
    float best[KNOTS]; int from[KNOTS], order[KNOTS];
    best[0] = 0.f; from[0] = 0;
    for (int j = 1; j < m; ++j) {
        best[j] = FLT_MAX; from[j] = j - 1;
        for (int i = 0; i < j; ++i)
            if (C[i * KNOTS + j] < FLT_MAX && best[i] + C[i * KNOTS + j] < best[j]) {
                best[j] = best[i] + C[i * KNOTS + j]; from[j] = i;
            }
    }
    int c = 0;
    for (int j = m - 1; j > 0; j = from[j]) order[c++] = j;
    for (int d = 0; d < Z; ++d) R[d] = Q[d];
    R[Z] = 0.f;
    int prev = 0;
    for (int k = 1; k <= c; ++k) {
        const int j = order[c - k];
        for (int d = 0; d < Z; ++d) R[k * ROW + d] = Q[j * ROW + d];
        R[k * ROW + Z] = DT[prev * KNOTS + j];
        prev = j;
    }
    J.len[p] = c + 1;
}

__global__ void out_kernel(Job J, float* out) {
    const int p = blockIdx.x;
    float* o = out + (size_t)p * (HEAD + KNOTS * ROW);
    const float* R = J.traj + (size_t)p * KNOTS * ROW;
    const int m = J.solved[p] == 1 ? J.len[p] : 0;
    for (int i = threadIdx.x; i < KNOTS * ROW; i += blockDim.x) o[HEAD + i] = i < m * ROW ? R[i] : 0.f;
    if (threadIdx.x) return;
    float T = 0.f, c = 0.f;
    for (int k = 1; k < m; ++k) {
        T += R[k * ROW + Z];
        c += cost(terms<D>(R + (k - 1) * ROW, R + k * ROW), R[k * ROW + Z], J.rho);
    }
    o[0] = J.solved[p]; o[1] = J.len[p]; o[2] = min(J.iters[p], J.max_iterations);
    o[3] = J.size[2 * p]; o[4] = J.size[2 * p + 1]; o[5] = T; o[6] = c; o[7] = 0.f;
    for (int g = 0; g <= J.goals_n; ++g) o[7] += J.stuck[p * (1 + J.goals_n) + g];
}

// Collision and limit verdicts of given edges [E, 2 Z + 1] (z0, z1, T; T <= 0: steered) against one
// world: the planner's own checks, for tests. out [E, 3]: T, within limits, free of collisions.
__global__ void check_kernel(Job J, const float* edges, float* out) {
    __shared__ Block B;
    extern __shared__ float smem[];
    const float* e = edges + (size_t)blockIdx.x * (2 * Z + 1);
    FastWorld fw;
    load_world(J, 0, B, fw, nullptr);
    for (int d = threadIdx.x; d < Z; d += blockDim.x) { B.z0[d] = e[d]; B.z1[d] = e[Z + d]; }
    __syncthreads();
    if (e[2 * Z] > 0.f) { if (threadIdx.x == 0) B.T = e[2 * Z]; __syncthreads(); }
    else steer(J, B);
    const bool hit = B.T <= 0.f || collides(B, fw, 0.f, B.T, smem);
    if (threadIdx.x) return;
    float* o = out + blockIdx.x * 3;
    o[0] = B.T;
    o[1] = B.T > 0.f && within_limits<D>(B.z0, B.z1, B.T, J.lo, J.hi, J.vmax, J.amax);
    o[2] = !hit;
}

static ffi::Error status(cudaError_t e) {
    return e == cudaSuccess ? ffi::Error::Success() : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
}

// inputs: lo, hi, vmax, amax [D each], worlds and counts (prrax's packing), held objects, then
// `rest` (the planner's starts [B, Z] and goals [B, G, Z]; the check's edges).
static Job unpack(const float* in, int batch, int mw0, int mw1, int mw2, int mw3, const float*& rest) {
    Job J{};
    J.batch = batch; J.mw[0] = mw0; J.mw[1] = mw1; J.mw[2] = mw2; J.mw[3] = mw3;
    J.lo = in; J.hi = in + D; J.vmax = in + 2 * D; J.amax = in + 3 * D; in += 4 * D;
    J.w_sph = in; in += (size_t)batch * mw0 * 4;
    J.w_cap = in; in += (size_t)batch * mw1 * 7;
    J.w_box = in; in += (size_t)batch * mw2 * 15;
    J.w_hs = in; in += (size_t)batch * mw3 * 6;
    J.counts = in; in += (size_t)batch * 4;
    J.att = in; in += (size_t)batch * PRRAX_ATT_MAX * PRRAX_ATT_STRIDE;
    rest = in;
    return J;
}

constexpr int THREADS = 64;
constexpr size_t SMEM = sizeof(float) * PRRAX_FW_X_ROWS * 32;

static ffi::Error plan_impl(cudaStream_t stream, ffi::ScratchAllocator scratch, ffi::Buffer<ffi::DataType::F32> inputs,
                            ffi::Result<ffi::Buffer<ffi::DataType::F32>> out, int batch, int goals, int mw0, int mw1,
                            int mw2, int mw3, int max_nodes, int max_iterations, int blocks, int shortcut_rounds,
                            int seed, float rho, float range) {
    const float* rest;
    Job J = unpack(inputs.typed_data(), batch, mw0, mw1, mw2, mw3, rest);
    J.starts = rest; J.goals = rest + (size_t)batch * Z;
    J.goals_n = goals; J.max_nodes = max_nodes; J.max_iterations = max_iterations; J.seed = seed;
    J.rho = rho; J.range = range;
    PrraxScratchScope scope(scratch);
    const size_t B = batch, N = B * max_nodes;
    float* f = static_cast<float*>(prrax_scratch(sizeof(float) * (2 * N * (Z + 1) + B * (1 + 2 * KNOTS * ROW + 2 * KNOTS * KNOTS))));
    int* i = static_cast<int*>(prrax_scratch(sizeof(int) * (2 * N + B * (9 + goals))));
    if (!f || !i) return ffi::Error(ffi::ErrorCode::kResourceExhausted, "prrax flask: out of device memory");
    for (int t = 0; t < 2; ++t) { J.z[t] = f; f += N * Z; J.dur[t] = f; f += N; J.par[t] = i; i += N; }
    J.conn_T = f; f += B; J.traj = f; f += B * KNOTS * ROW; J.traj2 = f; f += B * KNOTS * ROW;
    J.C = f; f += B * KNOTS * KNOTS; J.DT = f;
    J.size = i; i += 2 * B; J.conn = i; i += 2 * B; J.iters = i; i += B; J.solved = i; i += B; J.len = i; i += B; J.queue = i; i += B; J.stuck = i;
    const int grid = std::max(batch, blocks);
    init_kernel<<<batch, 128, 0, stream>>>(J);
    roots_kernel<<<batch, 32, 0, stream>>>(J);
    plan_kernel<<<grid, THREADS, SMEM, stream>>>(J);
    trace_kernel<<<batch, 1, 0, stream>>>(J);
    for (int r = 0; r < shortcut_rounds; ++r) {
        split_kernel<<<batch, 128, 0, stream>>>(J);
        pairs_kernel<<<grid, THREADS, SMEM, stream>>>(J);
        chain_kernel<<<batch, 1, 0, stream>>>(J);
    }
    out_kernel<<<batch, 128, 0, stream>>>(J, out->typed_data());
    return status(cudaGetLastError());
}

static ffi::Error check_impl(cudaStream_t stream, ffi::Buffer<ffi::DataType::F32> inputs,
                             ffi::Result<ffi::Buffer<ffi::DataType::F32>> out, int mw0, int mw1, int mw2, int mw3, float rho) {
    const float* edges;
    Job J = unpack(inputs.typed_data(), 1, mw0, mw1, mw2, mw3, edges);
    J.rho = rho;
    check_kernel<<<static_cast<int>(out->dimensions()[0]), THREADS, SMEM, stream>>>(J, edges, out->typed_data());
    return status(cudaGetLastError());
}

}  // namespace prrax_flat

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrraxFlatPlanFfi, prrax_flat::plan_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ctx<ffi::ScratchAllocator>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()   // packed inputs (unpack)
        .Ret<ffi::Buffer<ffi::DataType::F32>>()   // [batch, HEAD + KNOTS * ROW] (out_kernel)
        .Attr<int>("batch").Attr<int>("goals").Attr<int>("mw0").Attr<int>("mw1").Attr<int>("mw2").Attr<int>("mw3")
        .Attr<int>("max_nodes").Attr<int>("max_iterations").Attr<int>("blocks").Attr<int>("shortcut_rounds")
        .Attr<int>("seed").Attr<float>("rho").Attr<float>("range"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PrraxFlatCheckFfi, prrax_flat::check_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::DataType::F32>>()
        .Ret<ffi::Buffer<ffi::DataType::F32>>()   // [E, 3]
        .Attr<int>("mw0").Attr<int>("mw1").Attr<int>("mw2").Attr<int>("mw3").Attr<float>("rho"));
