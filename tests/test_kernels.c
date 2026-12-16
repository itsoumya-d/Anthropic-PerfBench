#include "../benchmarks/kernels.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned state = 12345;
static float rnd(void) {
    state = state * 1664525u + 1013904223u;
    return ((state >> 8) & 0xFFFFFF) / (float)0xFFFFFF * 2.0f - 1.0f;
}

static uint8_t rnd_byte(void) {
    state = state * 1664525u + 1013904223u;
    return (uint8_t)(state >> 24);
}

static int close_enough(float a, float b, float tol) {
    return fabsf(a - b) <= tol * (1.0f + fabsf(b));
}

/* Deliberately broken INT4 GEMV used only to check that the test data can
 * catch a lane-ordering bug: it reads the 16 packed bytes of every group in
 * reverse order, the kind of mistake a wrong vzip/shuffle would make. With a
 * constant weight matrix this kernel is indistinguishable from the reference. */
static void int4_gemv_reversed_bytes(const uint8_t *weights, const float *scales, const float *x,
                                     float *y, int rows, int cols, int group_size) {
    int row_bytes = cols / 2;
    int groups = cols / group_size;
    int group_bytes = group_size / 2;
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        const uint8_t *row = weights + (size_t)r * row_bytes;
        for (int k = 0; k < cols; k++) {
            int g = k / group_size;
            int b = (k % group_size) >> 1;
            uint8_t byte = row[g * group_bytes + (group_bytes - 1 - b)];
            int q = (k & 1) ? (byte >> 4) : (byte & 0x0F);
            sum += (float)(q >= 8 ? q - 16 : q) * scales[(size_t)r * groups + g] * x[k];
        }
        y[r] = sum;
    }
}

static int gemv_matches(const float *y, const float *y_ref, int rows, float tol) {
    for (int i = 0; i < rows; i++) if (!close_enough(y[i], y_ref[i], tol)) return 0;
    return 1;
}

int main(void) {
    const int n = 4096;
    float *x = malloc(sizeof(float) * n);
    float *r = malloc(sizeof(float) * n);
    float *ref = malloc(sizeof(float) * n);
    float *out = malloc(sizeof(float) * n);
    float *rope = malloc(sizeof(float) * n);
    float *cos_t = malloc(sizeof(float) * (n / 2));
    float *sin_t = malloc(sizeof(float) * (n / 2));
    for (int i = 0; i < n; i++) { x[i] = rnd(); r[i] = rnd(); }
    for (int i = 0; i < n / 2; i++) { cos_t[i] = cosf(i * 0.01f); sin_t[i] = sinf(i * 0.01f); }

    rmsnorm_scalar(x, r, ref, n, 1e-5f);
    rmsnorm_unrolled(x, r, out, n, 1e-5f);
    for (int i = 0; i < n; i++) if (!close_enough(out[i], ref[i], 1e-4f)) { printf("rmsnorm unrolled mismatch at %d\n", i); return 1; }
    rmsnorm_neon(x, r, out, n, 1e-5f);
    for (int i = 0; i < n; i++) if (!close_enough(out[i], ref[i], 1e-4f)) { printf("rmsnorm neon mismatch at %d\n", i); return 1; }

    memcpy(ref, x, sizeof(float) * n); memcpy(out, x, sizeof(float) * n); memcpy(rope, x, sizeof(float) * n);
    rope_scalar(ref, cos_t, sin_t, n);
    rope_unrolled(out, cos_t, sin_t, n);
    for (int i = 0; i < n; i++) if (!close_enough(out[i], ref[i], 1e-4f)) { printf("rope unrolled mismatch at %d\n", i); return 1; }
    rope_neon(rope, cos_t, sin_t, n);
    for (int i = 0; i < n; i++) if (!close_enough(rope[i], ref[i], 1e-4f)) { printf("rope neon mismatch at %d\n", i); return 1; }

    const int rows = 32, cols = 256, group = 32;
    uint8_t *weights = malloc((size_t)rows * cols / 2);
    float *scales = malloc(sizeof(float) * rows * (cols / group));
    float *vec = malloc(sizeof(float) * cols);
    float *y_ref = malloc(sizeof(float) * rows);
    float *y = malloc(sizeof(float) * rows);
    for (size_t i = 0; i < (size_t)rows * cols / 2; i++) weights[i] = rnd_byte();
    for (int i = 0; i < rows * (cols / group); i++) scales[i] = 0.001f + fabsf(rnd()) * 0.01f;
    for (int i = 0; i < cols; i++) vec[i] = rnd();

    /* The weights must cover every nibble value, otherwise sign-extension and
     * lane-ordering bugs can hide behind repeated data. */
    int seen_lo[16] = {0}, seen_hi[16] = {0};
    for (size_t i = 0; i < (size_t)rows * cols / 2; i++) { seen_lo[weights[i] & 0x0F] = 1; seen_hi[weights[i] >> 4] = 1; }
    for (int v = 0; v < 16; v++) if (!seen_lo[v] || !seen_hi[v]) { printf("gemv test data misses nibble value %d\n", v); return 1; }

    int4_gemv_scalar(weights, scales, vec, y_ref, rows, cols, group);

    /* Self-check of the test itself: a kernel with a lane-ordering bug must fail. */
    int4_gemv_reversed_bytes(weights, scales, vec, y, rows, cols, group);
    if (gemv_matches(y, y_ref, rows, 2e-3f)) { printf("gemv test data cannot detect a lane-ordering bug\n"); return 1; }

    int4_gemv_unrolled(weights, scales, vec, y, rows, cols, group);
    for (int i = 0; i < rows; i++) if (!close_enough(y[i], y_ref[i], 1e-3f)) { printf("gemv unrolled mismatch at %d: %f vs %f\n", i, y[i], y_ref[i]); return 1; }
    memset(y, 0, sizeof(float) * rows);
    int4_gemv_neon(weights, scales, vec, y, rows, cols, group);
    for (int i = 0; i < rows; i++) if (!close_enough(y[i], y_ref[i], 2e-3f)) { printf("gemv neon mismatch at %d: %f vs %f\n", i, y[i], y_ref[i]); return 1; }

    /* group_size 64: the NEON path only vectorizes group 32 and must fall back
     * instead of reading the wrong scales. */
    const int group64 = 64;
    float *scales64 = malloc(sizeof(float) * rows * (cols / group64));
    for (int i = 0; i < rows * (cols / group64); i++) scales64[i] = 0.001f + fabsf(rnd()) * 0.01f;
    int4_gemv_scalar(weights, scales64, vec, y_ref, rows, cols, group64);
    int4_gemv_unrolled(weights, scales64, vec, y, rows, cols, group64);
    for (int i = 0; i < rows; i++) if (!close_enough(y[i], y_ref[i], 1e-3f)) { printf("gemv unrolled group64 mismatch at %d\n", i); return 1; }
    int4_gemv_neon(weights, scales64, vec, y, rows, cols, group64);
    for (int i = 0; i < rows; i++) if (!close_enough(y[i], y_ref[i], 2e-3f)) { printf("gemv neon group64 mismatch at %d\n", i); return 1; }
    free(scales64);

    free(x); free(r); free(ref); free(out); free(rope); free(cos_t); free(sin_t);
    free(weights); free(scales); free(vec); free(y_ref); free(y);
    printf("PASS kernels\n");
    return 0;
}
