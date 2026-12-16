CC ?= cc
ARCH := $(shell uname -m)
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -fno-math-errno
# Second, fair baseline: the same sources built with normal -O3, compiler
# auto-vectorization left ON. The default CFLAGS below turn it OFF so that
# the scalar/unrolled iterations stay scalar; report both builds.
AUTOVEC_CFLAGS := $(CFLAGS)
CC_IS_CLANG := $(shell $(CC) --version 2>/dev/null | grep -qi clang && echo 1)
ifeq ($(CC_IS_CLANG),1)
CFLAGS += -fno-vectorize -fno-slp-vectorize
else
CFLAGS += -fno-tree-vectorize -fno-tree-slp-vectorize
endif
LDFLAGS ?= -lm
ifeq ($(ARCH),arm64)
CFLAGS += -DUSE_NEON
AUTOVEC_CFLAGS += -DUSE_NEON
endif
ifeq ($(ARCH),aarch64)
CFLAGS += -DUSE_NEON
AUTOVEC_CFLAGS += -DUSE_NEON
endif

BENCH_OUT ?= results/bench.json
BENCH_AUTOVEC_OUT ?= results/bench-autovec.json

all: build/bench build/test_kernels

build:
	mkdir -p build results

build/bench: benchmarks/bench.c benchmarks/kernels.c benchmarks/kernels.h | build
	$(CC) $(CFLAGS) benchmarks/bench.c benchmarks/kernels.c -o $@ $(LDFLAGS)

build/test_kernels: tests/test_kernels.c benchmarks/kernels.c benchmarks/kernels.h | build
	$(CC) $(CFLAGS) tests/test_kernels.c benchmarks/kernels.c -o $@ $(LDFLAGS)

build/bench-autovec: benchmarks/bench.c benchmarks/kernels.c benchmarks/kernels.h | build
	$(CC) $(AUTOVEC_CFLAGS) benchmarks/bench.c benchmarks/kernels.c -o $@ $(LDFLAGS)

build/test_kernels_autovec: tests/test_kernels.c benchmarks/kernels.c benchmarks/kernels.h | build
	$(CC) $(AUTOVEC_CFLAGS) tests/test_kernels.c benchmarks/kernels.c -o $@ $(LDFLAGS)

test: build/test_kernels
	./build/test_kernels

bench: build/bench
	./build/bench $(BENCH_OUT)

# Same benchmark with auto-vectorization on (the fair compiler baseline).
bench-autovec: build/bench-autovec
	./build/bench-autovec $(BENCH_AUTOVEC_OUT)

# One command, no installs: build, run every correctness test, print a summary.
# The Rust tests run natively and offline (the crate has no dependencies);
# they are skipped if cargo is not on PATH.
check: build/test_kernels build/test_kernels_autovec
	@fail=0; \
	if ./build/test_kernels; then echo "check: PASS C kernels (auto-vectorization off)"; else echo "check: FAIL C kernels (auto-vectorization off)"; fail=1; fi; \
	if ./build/test_kernels_autovec; then echo "check: PASS C kernels (auto-vectorization on)"; else echo "check: FAIL C kernels (auto-vectorization on)"; fail=1; fi; \
	if command -v cargo >/dev/null 2>&1; then \
	  if cargo test --offline --quiet --manifest-path wasm/Cargo.toml; then echo "check: PASS Rust INT4 GEMV (native)"; else echo "check: FAIL Rust INT4 GEMV (native)"; fail=1; fi; \
	else echo "check: SKIP Rust INT4 GEMV (cargo not found)"; fi; \
	if [ $$fail -eq 0 ]; then echo "check: ALL PASSED"; else echo "check: FAILED"; fi; \
	exit $$fail

wasm-build:
	cargo build --release --manifest-path wasm/Cargo.toml --target wasm32-unknown-unknown

wasm-test: wasm-build
	cargo test --manifest-path wasm/Cargo.toml
	node wasm/parity.mjs

wasm-bench: wasm-build
	node wasm/bench.mjs

clean:
	rm -rf build results/*.json wasm/target

.PHONY: all test check bench bench-autovec wasm-build wasm-test wasm-bench clean
