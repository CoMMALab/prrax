/**
 * Helper header for pRRTC CUDA kernels.
 * Defines constants and utilities used across multiple kernel files.
 * Included by prrtc_planner.cu. All functions are device-only and inlined.
 */

#pragma once

// Maximum configuration space dimension supported
#ifndef CONFIG_DIM_MAX
#define CONFIG_DIM_MAX 16
#endif

// Maximum tree size
#ifndef TREE_MAX_NODES
#define TREE_MAX_NODES 1000000
#endif

// Warp size constant
#define WARP_SIZE 32

// Thread block size for parallel operations
#define BLOCK_SIZE 128

// Collision check result constants
#define COLLISION_FREE 0
#define COLLISION_OCCURS 1

/**
 * Compute squared L2 distance between two configurations.
 * tree_configs is joint-major (structure of arrays): joint d of node i is at
 * tree_configs[d * max_nodes + i], so consecutive threads reading consecutive nodes coalesce.
 * One thread.
 */
__device__ __forceinline__ float dist_sq_to_config(const float* __restrict__ tree_configs,
                                                   int node_idx, int dim, int max_nodes,
                                                   const float* __restrict__ query_ptr) {
    float dist = 0.0f;
    for (int d = 0; d < dim; d++) {
        float diff = tree_configs[d * max_nodes + node_idx] - query_ptr[d];
        dist += diff * diff;
    }
    return dist;
}

/**
 * Warp-level reduction for finding minimum.
 * All 32 lanes must call it (full mask). Only lane 0 is guaranteed to hold the result.
 */
__device__ __forceinline__ float warp_reduce_min_float(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        val = fminf(val, other);
    }
    return val;
}

/**
 * Warp-level reduction for finding minimum with index.
 * All 32 lanes must call it; the result (min value and its index) is valid in lane 0 only.
 * Ties keep the current lane's index, i.e. not necessarily the lowest index.
 */
__device__ __forceinline__ void warp_reduce_min_with_index(float& val, int& index) {
    for (int offset = 16; offset > 0; offset /= 2) {
        float other_val = __shfl_down_sync(0xffffffff, val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, index, offset);
        if (other_val < val) {
            val = other_val;
            index = other_idx;
        }
    }
}

/**
 * Block-level reduction for minimum.
 * Every thread of the block must call it (contains __syncthreads()). Needs dynamic shared
 * memory of at least blockDim.x floats, and blockDim.x a power of two. Every thread gets the
 * result. Reuses the dynamic shared buffer, so callers must not keep data there across it,
 * and must sync before calling it again (sdata[0] is read after the last barrier).
 */
__device__ __forceinline__ void block_reduce_min_float(float& val) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    val = sdata[0];
}

/**
 * Clamp value to [min, max] range.
 */
__device__ __forceinline__ float clamp_val(float x, float min_val, float max_val) {
    return fmaxf(min_val, fminf(x, max_val));
}

/**
 * Warp-level voting for boolean predicates.
 * True on every lane if pred is true on any lane; all 32 lanes must call it.
 */
__device__ __forceinline__ bool warp_any(bool pred) {
    return __any_sync(0xffffffff, pred);
}

/**
 * Thread-safe atomic add for float: a wrapper over the native float atomicAdd.
 * Returns the old value.
 */
__device__ __forceinline__ float atomicAddFloat(float* addr, float val) {
    return atomicAdd((float*)addr, val);
}
