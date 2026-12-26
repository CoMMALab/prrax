# prrax constrained planning: results and findings

State as of commit `9ae098f` (branch `rtp_demo`), with a 2026-10-17 update below for the gap
sweep and the edge-check reordering. Raw benchmark records were kept locally (`bench_results/`,
not committed).

## Update 2026-10-17: gap sweep cost and block-parallel edge check

McVAMP = 1 core of a Threadripper PRO 5955WX, prrax = 1 RTX A5000; cpRRTC mode, single solves,
median wall ms (kernel ms), every path checked with `--validate` (0 invalid).

| set (problems) | McVAMP solved / median | prrax at `839746c` | prrax with this change |
|---|---|---|---|
| plane (1000) | 1000 / 0.50 | 1000 / 19.25 (12.98) | 1000 / 12.60 (8.82) |
| plane + orientation (1000) | 1000 / 0.58 | 1000 / 20.41 (14.13) | not rerun |
| line (766) | 758 / 0.15 | 766 / 11.76 (7.01) | not rerun |
| line + orientation (766) | 751 / 0.22 | 766 / 12.99 (8.21) | not rerun |
| maze, pen attached (100) | 79 / 6.03 | 79 / 15.05 (11.81) | 79 / 12.65 (9.79) |

- The slowdown against the table below came in with `3fe011c`: the VAMP gap sweep
  (`prrtc_gap_invalid`, projected substeps at 32 per rad) made each iteration ~2.9x more
  expensive at equal iteration counts. It is the cost of checking edges as VAMP does; kept.
- In the sweep, collision checks are ~82% and projection ~18% (substeps start on the manifold:
  one LM iteration).
- Edge check reordered to VAMP's order on the block: one round checks all W waypoints (any hit
  rejects the edge), then the substeps of all gaps form one list, `PRRAX_SWEEP_LANES` (2)
  threads per substep, one substep per group per round, block exit on the first failure
  (`__syncthreads_or`). Verdicts unchanged; plane kernel -32%, maze -17%, plane p95 109 -> 53 ms.
  Unlike the rejected endpoint-first check below, no thread does serial work alone.
- Why the gap stays large: one collision check is ~64k cycles (~38 µs at 1.68 GHz) on one GPU
  thread against 0.65 µs for McVAMP. One dependent instruction stream issues at ~5.4 cycles per
  instruction, ~40x slower than a CPU core, not ~5x.
- Benchmark host time includes jit recompiles for shapes that vary per problem (obstacle count,
  path length): ~6 ms per problem over the plane set against ~1.6 ms steady state.
- Tried and rejected: caching fine-sphere world positions in the self-collision loop (1.46x on
  random configs in isolation, no planner gain); `binary_coarse_coop` (2x slower, lane-0
  projection).

## What prrax is now
- pRRTC (GPU RRT-Connect) built per robot through GRiM (`pyroffi-grim`): cricket2-traced FK, the
  sphere model baked as compile-time tables, GLASS for the projection math.
- Manifold constraints: TSR constraints (up to 4, cyclic LM projection), McVAMP two-stage
  (`mcvamp`) or cpRRTC smoothed (`cprrtc`) projection. Projection tolerance, waypoint gap and
  connect tolerance match McVAMP's (|d| < 1e-3); they were deliberately not loosened.
- One persistent kernel per call for the whole batch; 4 threads per edge waypoint (as pRRTC).
- Checks: `test_constrained.py` (TSR error vs JAX reference, projection, valid paths),
  `test_prrtc.py`, `benchmarks/benchmark_constrained.py --validate` (every path independently checked on the
  manifold and collision-free: no invalid path in any final run), `compare_mcvamp.py`.

## Benchmarks (McVAMP's Panda sets; McVAMP = 1 core i7-13700K, prrax = 1 RTX A5000)

Single solves, median wall ms (prrax kernel ms in brackets), cpRRTC mode:

| set (problems) | McVAMP solved / median | prrax solved / median | prrax faster on |
|---|---|---|---|
| plane (1000) | 1000 / 0.51 | 1000 / 7.4 (4.3) | 3% |
| line (766) | 758 / 0.15 | 766 / 5.4 (2.4) | 0% |
| plane + orientation | 1000 / 0.58 | 1000 / 8.6 (5.0) | 3% |
| line + orientation | 751 / 0.22 | 766 / 5.5 (2.7) | 1% |
| maze, pen attached (100) | 79 / 5.9 | 92 / 9.7 (6.9) | 31% (hardest: ~70%) |

Whole set in one batched dispatch vs McVAMP's summed planning time (solved problems only, so
McVAMP's failures are excluded and the comparison favours McVAMP):

| set | McVAMP | prrax batch | ratio (>1 = prrax faster) |
|---|---|---|---|
| plane | 3.48 s | 4.22 s | 0.82 |
| line | 0.70 s | 1.21 s | 0.58 |
| plane + orientation | 4.97 s | 4.62 s | 1.08 |
| line + orientation | 1.58 s | 1.63 s | 0.97 |
| maze | 4.75 s | 19.6 s (79 solved) | 0.24 |

Unconstrained MotionBenchMaker Panda (140 problems): 140/140, 1.8 ms mean kernel time.

Takeaways: prrax solves as many or more problems than McVAMP everywhere and wins on hard problems
(maze); McVAMP wins latency on easy problems by 10-40x. Batched, prrax is at rough parity on two
sets. Maze batches are held back by unsolved problems running the full budget and a 50k-node cap.

## Why McVAMP is faster on easy problems (measured)
- One LM projection step: 3.7 µs on one GPU thread (cycle-counted in-kernel). Split: cricket2 FK +
  Jacobian 0.85, TSR error + Jacobian transform 1.42, `Jx Jx^T` 0.6, 6x6 solve 0.85. McVAMP's step
  is ~0.3-0.5 µs (SIMD, 5.4 GHz out-of-order core). A GPU thread runs serial math 10-20x slower.
- Planner time split (in-kernel profile): collision checking 60-86% on plane/line, nearest-neighbour
  search 84% on the maze, projection 3-38%.
- Remaining host overhead ~2 ms per solve, ~1 ms of it a post-solve tail (in-flight collision check).

## What helped (kept)
| change | effect |
|---|---|
| persistent batch kernel, blocks move to unsolved problems | batch 1.5-2.8x faster |
| 4 threads per waypoint (split collision pairs) | MBM 6.7 -> 1.8 ms; constrained 1.2-1.4x |
| compile-time dim + one traced FK/J pass per LM step | projection 1.4-3.3x |
| early exit in projection; abort work once solved | post-solve tail 3 -> 1 ms |
| GPU path tracing, packed inputs, async 3-launch handler | host overhead ~5.5 -> ~2 ms |
| 256 blocks per single solve (64 per batched problem) | ~12% single, better p95 |

## Tried and rejected (measured slower or no gain; don't retry)
- McVAMP's endpoint-first collision check (+50% kernel: serializes one thread).
- Tangent-space steering (22% slower). Direct start->goal connect, dropping the connect progress
  rule (no gain). cricket2 warp/block tiers for FK (6-9x slower on a serial 7-DoF chain).
- GLASS for the projection math is 2-6% slower than hand-rolled; kept anyway (user prefers
  modular library code).

## Bugs fixed along the way (pre-existing)
- Base-link spheres (joint -1) were never collision-checked.
- Nearest-neighbour could read claimed-but-unwritten nodes (parent -1) -> paths not reaching the root.
  The fix costs ~15% on unconstrained runs; the old speed partly came from that race.
- Batch streams did not wait for their inputs; radii init covered only 32 goals.

## Open items / next steps
- Spatial index for nearest-neighbour search (dominates hard problems).
- Fused cricket2 trace of the whole TSR + LM step: needs upstream cricket2 support for per-call
  parameter inputs, min/max/select and atan2 (est. 2-3x on the step, ~1.6-2x kernel).
- Recursive waypoint subdivision (McVAMP) instead of failing wide-gap edges.

## Caveats for reading numbers
- Host times vary up to ~25% with CPU load (benchmarks were often run 4 at a time). Compare runs
  made side by side; kernel times are more stable.
- `kernel_time_ms` = GPU time from setup to solve (setup, root projection, planning).
- `nvidia-smi` reports "HW Power Brake Slowdown: Active" on all GPUs, but the braking counter is 0
  µs and clocks reach 1695 MHz under load; it did not affect results.

## FLASK against OMPL's FLASK (Panda MotionBenchMaker)

`benchmarks/benchmark_flask_ompl.py`, 2026-12-26, Jetson Thor: OMPL ac1e5f3 = 1 ARM core (4-wide NEON),
prrax = the integrated GPU. 635 problems with free ends, one run each, 10 s limit for OMPL, position,
velocity and acceleration limits. ms = whole call; duration = mean over problems both solved; touching =
trajectories that touch an obstacle at 1 ms samples (none by over 1 mm). No trajectory broke a limit.

| Setup | Planner | solved | median ms | mean | p95 | duration s | touching |
|---|---|---|---|---|---|---|---|
| same rho (56), checks 1/64 rad | OMPL | 633 | 6.3 | 235 | 956 | 5.64 | 1 |
| | prrax | 635 | 3.9 | 6.2 | 16 | 2.34 | 38 |
| own defaults (OMPL rho 5, 1/32 rad; prrax rho 900, 1/64) | OMPL | 635 | 4.2 | 70 | 400 | 10.79 | 5 |
| | prrax | 635 | 3.8 | 6.5 | 20 | 1.76 | 15 |

Medians are close; the mean gap comes from the hard problems (`cage`, same rho: median 290 against 9.5 ms).
OMPL's range is its default: 1 s, prrax's step, solved 82 of a 96-problem subset in 2 s, the default 93.
