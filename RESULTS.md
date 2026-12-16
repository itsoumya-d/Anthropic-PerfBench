# Anthropic-PerfBench Results

## Environment

| Item | Value |
|---|---|
| Date | 2026-10-31 |
| CPU | Apple Silicon (ARMv8.2-A NEON) |
| Compiler | Apple clang, `-O3 -fno-vectorize -fno-slp-vectorize` (auto-vectorization OFF) |
| Timer | `clock_gettime(CLOCK_MONOTONIC)` |
| Copy bandwidth | 73.67 GB/s |
| RMSNorm/RoPE size | 4,194,304 elements |
| INT4 GEMV shape | 4096 × 4096, group 32 |
| WGSL execution | Not run (no WebGPU runtime) |
| WASM execution | Node v26.3.0, wasm32 SIMD128, 2026-11-04 |

## Correctness

`make test` passes for all variants:
- RMSNorm residual, scalar vs unrolled vs NEON,
- RoPE scalar vs unrolled vs NEON,
- INT4 GEMV scalar vs unrolled vs NEON, including nibble sign extension and
  group-scale application.

## Raw measurements (Apple silicon, reported by the author, not re-measured)

These rows are the committed `results/bench.json`. They were not re-measured
for this revision. Speedups are against scalar code built with
auto-vectorization OFF. The run used the old benchmark input in which every
packed INT4 weight byte was identical (fixed since); on x86-64 that fix made
scalar INT4 GEMV about 3× slower (26.8 ms to about 80 ms), so the INT4 GEMV rows
must be re-measured before they are quoted.

| Kernel | Variant | ms | GFLOP/s | GB/s | Speedup |
|---|---|---:|---:|---:|---:|
| RMSNorm+residual | scalar | 6.275 | 3.342 | 13.368 | 1.00× |
| RMSNorm+residual | unrolled | 2.357 | 8.898 | 35.590 | 2.66× |
| RMSNorm+residual | NEON | 1.931 | 10.860 | 43.442 | 3.25× |
| RoPE | scalar | 1.761 | 9.527 | 28.581 | 1.00× |
| RoPE | unrolled | 1.551 | 10.817 | 32.451 | 1.14× |
| RoPE | NEON | 0.747 | 22.459 | 67.378 | 2.36× |
| INT4 GEMV | scalar | 19.805 | 1.694 | 0.531 | 1.00× |
| INT4 GEMV | unrolled | 8.826 | 3.802 | 1.192 | 2.24× |
| INT4 GEMV | NEON | 1.681 | 19.961 | 6.257 | 11.78× |

Best time over 80 iterations for RMSNorm/RoPE and 20 for GEMV. Results vary a
few percent between runs (an earlier run by the author gave, for example,
3.09× / 2.35× / 11.83× for the three NEON rows).

## x86-64 cloud container (measured 2026-12-16)

Intel Xeon @ 2.30 GHz, 4 vCPUs, shared cloud VM, GCC 13.3, with the varied
INT4 weights. The "neon" entry points fall back to the unrolled scalar code on
x86, so they are omitted: **no NEON performance can be measured on this
machine**. Each cell is the median of 5 runs; each run is itself best-of-N.
Raw JSON: `results/x86-container/bench-run*.json` (`make bench`, auto-vec OFF)
and `bench-autovec-run*.json` (`make bench-autovec`, plain `-O3`, auto-vec ON).
Copy bandwidth ranged 11.2 to 20.8 GB/s across runs; this VM is noisy.

| Kernel | Variant | ms, auto-vec OFF | ms, auto-vec ON | min–max OFF | min–max ON |
|---|---|---:|---:|---:|---:|
| RMSNorm+residual | scalar | 4.655 | 4.616 | 4.277–8.070 | 4.034–5.098 |
| RMSNorm+residual | unrolled | 3.435 | 3.689 | 3.149–5.770 | 2.856–4.542 |
| RoPE | scalar | 1.845 | 1.464 | 1.762–2.131 | 1.151–1.802 |
| RoPE | unrolled | 1.954 | 1.943 | 1.736–2.093 | 1.464–1.950 |
| INT4 GEMV | scalar | 79.882 | 78.981 | 78.969–80.046 | 78.503–79.557 |
| INT4 GEMV | unrolled | 68.334 | 68.855 | 66.267–68.725 | 67.433–70.275 |

Observations: with auto-vectorization on, GCC vectorizes scalar RoPE and it
beats the hand-unrolled version. Scalar INT4 GEMV went from 26.8 ms with the
old constant weights to about 80 ms with varied weights on this machine,
probably branch mispredictions in the nibble sign extension (not profiled).
Against this VM's `memcpy` estimate, RMSNorm and RoPE report more than 100%
"roofline utilization", so the single-copy roof is not a reliable ceiling.

## WebAssembly SIMD INT4 GEMV

Date 2026-11-04, reported by the author, not re-measured here. Apple M2 (arm64), Node v26.3.0, Rust 1.99.1, wasm32 with
SIMD128. Same 4096 × 4096 shape and the same packing contract as the C harness.
Best of 5 repetitions, 3 timed iterations per repetition:

| Variant | ms | GFLOP/s | GB/s | Speedup |
|---|---:|---:|---:|---:|
| f32 scalar | 16.040 | 2.09 | 4.18 | — |
| INT4 scalar | 16.766 | 2.00 | 0.63 | 1.00× |
| INT4 SIMD | 2.283 | **14.70** | 4.59 | **7.34×** |

Repeated runs on the fanless MacBook Air produced 11.0–14.7 GFLOP/s for SIMD
(6.7×–9.5× over scalar); the table records the best run, and
`wasm/results/bench.json` retains the samples and medians. This is not a
sustained-throughput claim.

Correctness: `wasm/gen_fixtures.py` computes a 16 × 256 × 32 fixture in Python
float64; `wasm/parity.mjs` checks Rust scalar and Rust SIMD against it, checks
scalar/SIMD agreement, and checks that the activation buffer is unchanged. Max
absolute error: 1.5e-7. CI runs `cargo test` natively, builds the wasm module,
runs parity, and runs a 1024 × 1024 quick benchmark.

Roofline: 0.625 bytes per weight (0.5 packed + 0.125 scale amortized) and 2 FLOP
per weight gives AI ≈ 3.2 FLOP/byte. Against the committed 73.67 GB/s copy roof
the memory roof is ≈ 236 GFLOP/s, so the 14.70 GFLOP/s result is ≈ 6% of the
memory roof and instruction-bound, like the NEON kernel. The WASM result is
≈ 74% of the separate NEON harness (19.96 GFLOP/s); the harnesses differ (and
the NEON run used constant weights), so this is context, not a controlled
cross-runtime benchmark.

Reproduce:

```bash
make wasm-test
make wasm-bench
```

## Roofline

| Kernel | AI | Memory roof | NEON attained | Utilization |
|---|---:|---:|---:|---:|
| RMSNorm+residual | 0.25 | 18.42 GFLOP/s | 10.86 | 59.0% |
| RoPE | 0.33 | 24.56 GFLOP/s | 22.46 | 91.5%* |
| INT4 GEMV | 3.19 | 234.99 GFLOP/s | 19.96 | 8.5%** |

The roofline SVG is `results/roofline.svg`.

- \* RoPE's working set is partly cache-resident, and the roof is a single
  `memcpy` estimate; an earlier run put RoPE at 102.8% of it. This is a
  measurement-model limitation, not a violation of physics.
- \** INT4 GEMV performs nibble extraction, sign extension, int→float conversion,
  and group scaling per weight. Those instructions, not DRAM bandwidth, bound the
  kernel; a memory roofline alone does not describe it. The 11.78× progression
  (against a scalar baseline with auto-vectorization off, and constant
  weights) needs re-measuring with the varied weights.

## Iteration notes

**RMSNorm + residual**
1. Scalar two-pass: add residual, sum squares; second pass scales and writes.
2. Four independent scalar accumulators and unrolled stores; removes the serial
   dependency in the reduction.
3. NEON `float32x4_t` accumulation with `vfmaq_f32`, `vaddvq_f32` horizontal
   reduction, and vector stores. 3.25× over scalar (auto-vec OFF baseline).

**RoPE**
1. Scalar in-place rotation over pair `i` and `i + n/2`.
2. Four-pair unroll; reduces loop and table-load overhead.
3. NEON loads both halves and cos/sin as `float32x4_t`, uses multiply/add/sub,
   and stores both halves. 2.36× over scalar (auto-vec OFF baseline).

**INT4 GEMV**
1. Scalar nibble extraction with per-group scale.
2. Group-blocked, 4-way unrolled accumulation; still scalar dequantization.
3. NEON loads 16 bytes (32 nibbles), extracts low/high nibbles, sign-extends with
   XOR/subtract, interleaves with `vzip1q_s8`/`vzip2q_s8`, widens int8→int32→
   float32, and FMA-accumulates 32 weights per group. 11.78× over scalar
   (auto-vec OFF baseline, constant-weight run; see above).

## Not executed

- **OCI Ampere Altra A1** benchmarks and `perf stat` hardware counters: the
  script is `scripts/run-perf-stat.sh`; no OCI instance/credentials available.
- **WebGPU WGSL** timing via Chrome timestamp queries: shaders and an HTML
  harness are provided; no WebGPU-capable browser automation was configured.
  The WASM SIMD path *was* executed and measured; it is not a WebGPU result.
- **Roofline compute ceiling**: only the measured memory roof is plotted. A
  compute roof would require a peak-FLOPs microbenchmark or hardware counter
  calibration.

## Reproduce

```bash
cd repos/Anthropic-PerfBench
make check          # build + all correctness tests, PASS/FAIL summary
make bench          # auto-vectorization OFF
make bench-autovec  # plain -O3, auto-vectorization ON
python3 scripts/roofline.py
# Linux ARM with perf:
./scripts/run-perf-stat.sh
```
