# Anthropic-PerfBench

AI-resistant low-level performance engineering: three transformer kernels,
three optimization iterations, three hardware targets.

Inspired by Anthropic's 3-iteration performance-engineering evaluation and
FlashAttention-2 (arXiv:2307.08691).

## Kernels

| Kernel | Iteration 1 | Iteration 2 | Iteration 3 |
|---|---|---|---|
| Fused RMSNorm + residual | two-pass scalar | 4-way unrolled scalar | NEON `float32x4_t` FMA reduction |
| Fused RoPE in-place | scalar pairs | four-pair unroll | NEON vector rotation |
| Group-wise INT4 dequant + GEMV | scalar nibble loop | group-blocked 4-way unroll | NEON nibble unpack + FMA |

Group size is 32 for INT4 GEMV; one row is one output. Weights use low-nibble
first packing, and each group has one FP32 scale.

## Targets

- **ARMv8.2-A NEON** — C intrinsics, compiled on Apple Silicon. The same source
  builds on an OCI Ampere Altra A1 with `-DUSE_NEON`.
- **WebGPU WGSL** — `wgsl/rmsnorm.wgsl`, `wgsl/rope.wgsl`,
  `wgsl/int4_gemv.wgsl`, each with three entry points (`scalar`, `workgroup`/
  `unrolled`, `vec4`). `wgsl/harness.html` initializes WebGPU and compiles the
  shaders. The WGSL path is provided but was **not executed** in this
  environment; no WebGPU numbers are claimed.
- **WebAssembly SIMD128** — a dependency-free Rust `wasm32-unknown-unknown`
  module in `wasm/` with scalar and SIMD INT4 GEMV entry points, a Python
  parity fixture, and a Node benchmark. This target **was executed** by the
  author on an Apple M2 (not re-measured for this revision). See [WebAssembly SIMD](#webassembly-simd).

## Build and test

```bash
make check      # one command: builds, runs every correctness test, prints PASS/FAIL
make test       # correctness: scalar vs unrolled vs NEON, within tolerance
make bench      # writes results/bench.json (auto-vectorization OFF, see below)
make bench-autovec  # same benchmark at plain -O3, auto-vectorization ON
python3 scripts/roofline.py  # writes results/roofline.csv and roofline.svg
make wasm-test  # Rust tests + Python/Rust/JS parity
make wasm-bench # writes wasm/results/bench.json
```

On macOS/Linux ARM the Makefile defines `USE_NEON`; on x86 the NEON entry
points fall back to the unrolled scalar path so correctness tests still run.

## NEON results (reported on Apple silicon by the author, not re-measured)

These numbers are the committed `results/bench.json` and
`results/roofline.csv`, reported on Apple silicon by the author. They were
**not re-measured** for this revision (the last re-check ran on an x86-64
machine, where the NEON path cannot run; see below).

Build: Apple clang `-O3 -fno-vectorize -fno-slp-vectorize`, i.e. **compiler
auto-vectorization OFF**. Every speedup in this table is relative to a scalar
baseline that the compiler was not allowed to vectorize; it is not a speedup
over what plain `-O3` would produce. `make bench-autovec` builds the fair
baseline; it has not been run on Apple silicon yet.

4M elements for RMSNorm/RoPE, 4096×4096 INT4 GEMV (group 32). Measured
`memcpy` bandwidth: **73.67 GB/s**. Best-of-80 (RMSNorm/RoPE) or best-of-20
(GEMV) timings from a single run.

Known issue with this run: it was taken with the old benchmark input, where
every packed INT4 weight byte had the same value (fixed now). Constant
weights make the branchy scalar nibble decode predictable. On the x86-64
container the same fix moved scalar INT4 GEMV from 26.8 ms to about 80 ms, so
the INT4 GEMV rows below need re-measuring before they are quoted.

| Kernel | Variant | ms | GFLOP/s | Speedup vs scalar (auto-vec OFF) |
|---|---|---:|---:|---:|
| RMSNorm+residual | scalar | 6.275 | 3.34 | 1.00× |
| RMSNorm+residual | unrolled | 2.357 | 8.90 | 2.66× |
| RMSNorm+residual | NEON | 1.931 | 10.86 | 3.25× |
| RoPE | scalar | 1.761 | 9.53 | 1.00× |
| RoPE | unrolled | 1.551 | 10.82 | 1.14× |
| RoPE | NEON | 0.747 | 22.46 | 2.36× |
| INT4 GEMV | scalar | 19.805 | 1.69 | 1.00× |
| INT4 GEMV | unrolled | 8.826 | 3.80 | 2.24× |
| INT4 GEMV | NEON | 1.681 | 19.96 | 11.78× |

Roofline (memory roof = the single 73.67 GB/s `memcpy` estimate):

| Kernel | AI (FLOP/byte) | Roof GFLOP/s | NEON utilization |
|---|---:|---:|---:|
| RMSNorm+residual | 0.25 | 18.42 | 59.0% |
| RoPE | 0.33 | 24.56 | 91.5%* |
| INT4 GEMV | 3.19 | 234.99 | 8.5%** |

\* The roof is one `memcpy` measurement, not a STREAM-style ceiling. RoPE's
working set is partly cache-resident; in an earlier Apple run, and on the
x86-64 container, kernels exceed this "roof", so treat utilization as rough.
\** INT4 GEMV is instruction-bound by nibble unpack/conversion, not memory-bound;
the memory roof is not its limiting ceiling.

## x86-64 results (measured in a cloud container, 2026-12-16)

Intel Xeon @ 2.30 GHz, 4 vCPUs, shared cloud VM, GCC 13.3. On x86 the "neon"
entry points run the unrolled scalar code, so there is **no NEON data here**.
Median of 5 runs of `make bench` / `make bench-autovec` (each run itself
best-of-N); raw files are in `results/x86-container/`. The VM is noisy: copy
bandwidth ranged 11.2 to 20.8 GB/s across runs.

| Kernel | Variant | ms, auto-vec OFF | ms, auto-vec ON (plain `-O3`) |
|---|---|---:|---:|
| RMSNorm+residual | scalar | 4.655 | 4.616 |
| RMSNorm+residual | unrolled | 3.435 | 3.689 |
| RoPE | scalar | 1.845 | 1.464 |
| RoPE | unrolled | 1.954 | 1.943 |
| INT4 GEMV | scalar | 79.882 | 78.981 |
| INT4 GEMV | unrolled | 68.334 | 68.855 |

With auto-vectorization on, GCC vectorizes scalar RoPE, which then beats the
hand-unrolled version; this is why speedups must name the baseline build.

Full data: `results/bench.json`, `results/roofline.csv`, `results/roofline.svg`.
See [RESULTS.md](RESULTS.md) for methodology and caveats.

## WebAssembly SIMD

`wasm/` builds the same group-wise INT4 GEMV contract into a self-contained
`wasm32-unknown-unknown` module. It has no wasm-bindgen or npm dependencies:
the module exports `pb_alloc`, `pb_dealloc`, `pb_gemv_f32`,
`pb_int4_gemv_scalar` and `pb_int4_gemv_simd`.

The SIMD kernel loads 16 packed bytes (32 nibbles), extracts low/high nibbles,
sign-extends them with the same XOR/subtract transform as the NEON path,
interleaves with `i8x16_shuffle`, widens int8 → int16 → int32 → float32, and
FMA-accumulates one 32-element group before applying the group scale.

Reported by the author on an Apple M2, not re-measured here (the `wasm32`
target was not available offline in the x86-64 container). Node v26.3.0, best
of 5 repetitions, 3 timed iterations per repetition, varied random weights.
The INT4 scalar baseline is the Rust scalar loop compiled to wasm32:

| Variant | Best ms | GFLOP/s | GB/s | Speedup |
|---|---:|---:|---:|---:|
| f32 scalar | 16.040 | 2.09 | 4.18 | — |
| INT4 scalar | 16.766 | 2.00 | 0.63 | 1.00× |
| INT4 SIMD | 2.283 | **14.70** | 4.59 | **7.34×** |

The 4096×4096 working set is 8 MiB of packed weights plus 512 KiB of group
scales; the f32 baseline is 64 MiB. Repeated runs on a fanless MacBook Air
ranged from 11.0 to 14.7 GFLOP/s for the SIMD path (6.7× to 9.5× over scalar),
so treat the best-of figure as a peak, not a sustained throughput guarantee.
The separate NEON harness reported 19.96 GFLOP/s for the same shape; the WASM
path reaches about 74% of that, but the two harnesses are not a controlled
cross-runtime comparison (the NEON run also used the old constant weights).

Cross-language parity is enforced in CI: `wasm/gen_fixtures.py` computes the
expected outputs in Python float64, and `wasm/parity.mjs` checks both the Rust
scalar and SIMD paths against it. The committed 16×256 fixture has a maximum
absolute error of **1.5e-7**.

Boundaries: the SIMD path requires `group_size == 32` and `cols % 32 == 0`;
other shapes fall back to the Rust scalar loop. There is no threading, no
multi-row blocking, and no SIMD f32 path. Roofline context: at 0.625 bytes per
weight and 2 FLOP per weight the arithmetic intensity is about 3.2 FLOP/byte;
against the committed 73.67 GB/s copy roof that is a 236 GFLOP/s memory roof, so
the 14.70 GFLOP/s result is instruction-bound at roughly 6% of the memory roof,
consistent with the NEON analysis.

```bash
make wasm-test
make wasm-bench
```

Full data: `wasm/results/bench.json`. Implementation notes:
[`wasm/README.md`](wasm/README.md).

## OCI Ampere A1

`scripts/run-perf-stat.sh` builds the benchmark and runs it under Linux `perf
stat` with cache, branch, cycle, and instruction counters. The OCI ARM run and
`perf` counters were not executed in this environment.

## Tests

`tests/test_kernels.c` checks every iteration against the scalar reference for
RMSNorm, RoPE, and INT4 GEMV (relative tolerances 1e-4 / 1e-4 / 2e-3). The INT4
test data covers all 16 nibble values, includes a group-size-64 case, and the
test checks itself: a deliberately broken kernel that reads each group's bytes
in reverse order must be rejected. `make check` runs the C tests on builds with
auto-vectorization off and on, plus the native Rust tests. CI runs
the scalar path on Ubuntu x86 and the NEON path on macOS arm64. The WASM job
runs the Rust tests, the Python/Rust/JavaScript parity fixture, and a quick
benchmark on Ubuntu with Node 20.

## License

MIT. Copyright (c) 2024-2026 Soumya Debnath.
