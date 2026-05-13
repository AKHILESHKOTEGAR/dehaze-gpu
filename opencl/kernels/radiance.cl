// ── Transmission estimate + Radiance recovery — OpenCL kernels ───────────────

#define BLOCK_W 16
#define BLOCK_H 16
#define MAX_PH  8
#define TILE_W  (BLOCK_W + 2 * MAX_PH)
#define TILE_H  (BLOCK_H + 2 * MAX_PH)

// ── Transmission estimate ─────────────────────────────────────────────────────
// t(x) = 1 - omega * dark_channel(I/A)
// This kernel computes the dark channel of the A-normalised image and the
// transmission in one pass (avoids storing the full normalised image).

__kernel __attribute__((reqd_work_group_size(BLOCK_W, BLOCK_H, 1)))
void estimateTransmission(
    __global const float* src,    // H*W*3 BGR float [0,1]
    __global       float* t_out,  // H*W transmission
    int H, int W, int patch_half,
    float A0, float A1, float A2,
    float omega
) {
    __local float smem[TILE_H][TILE_W];  // min( B/A0, G/A1, R/A2 ) per tile pixel

    int tx = get_local_id(0);
    int ty = get_local_id(1);
    int bx = get_group_id(0);
    int by = get_group_id(1);

    int gx_base = bx * BLOCK_W - patch_half;
    int gy_base = by * BLOCK_H - patch_half;

    int block_size = BLOCK_W * BLOCK_H;
    int total_px   = TILE_W * TILE_H;
    int tid        = ty * BLOCK_W + tx;

    for (int i = tid; i < total_px; i += block_size) {
        int sy = i / TILE_W;
        int sx = i % TILE_W;
        int gy = clamp(gy_base + sy, 0, H - 1);
        int gx = clamp(gx_base + sx, 0, W - 1);
        int idx = (gy * W + gx) * 3;
        float mc = fmin(fmin(src[idx] / A0, src[idx+1] / A1), src[idx+2] / A2);
        smem[sy][sx] = mc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int out_x = bx * BLOCK_W + tx;
    int out_y = by * BLOCK_H + ty;
    if (out_x >= W || out_y >= H) return;

    float min_val = 1.0f;
    int ph = min(patch_half, MAX_PH);
    for (int dy = 0; dy <= 2 * ph; ++dy)
        for (int dx = 0; dx <= 2 * ph; ++dx)
            min_val = fmin(min_val, smem[ty + dy][tx + dx]);

    t_out[out_y * W + out_x] = 1.0f - omega * min_val;
}

// ── Radiance recovery ─────────────────────────────────────────────────────────
// J(x) = (I(x) - A) / max(t(x), t_min) + A

__kernel __attribute__((reqd_work_group_size(BLOCK_W, BLOCK_H, 1)))
void recoverRadiance(
    __global const float* src,     // H*W*3 BGR float hazy
    __global const float* t,       // H*W transmission (refined)
    __global       float* out,     // H*W*3 BGR float dehazed
    int H, int W,
    float A0, float A1, float A2,
    float t_min
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    int px   = y * W + x;
    float tv = fmax(t[px], t_min);

    float r0 = (src[px*3+0] - A0) / tv + A0;
    float r1 = (src[px*3+1] - A1) / tv + A1;
    float r2 = (src[px*3+2] - A2) / tv + A2;

    out[px*3+0] = clamp(r0, 0.0f, 1.0f);
    out[px*3+1] = clamp(r1, 0.0f, 1.0f);
    out[px*3+2] = clamp(r2, 0.0f, 1.0f);
}

// ── CLAHE-style contrast stretch (simple per-patch normalisation) ─────────────
// Not a full CLAHE — just a local contrast enhancement for post-processing.
// Full CLAHE is better handled by cv::createCLAHE on the host.

__kernel
void localContrastStretch(
    __global const float* src,
    __global       float* dst,
    int H, int W, int tile
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= W || y >= H) return;

    // Find local min/max in tile
    int x0 = (x / tile) * tile;
    int y0 = (y / tile) * tile;
    int x1 = min(x0 + tile, W);
    int y1 = min(y0 + tile, H);

    float lo = 1.0f, hi = 0.0f;
    for (int ky = y0; ky < y1; ++ky) {
        for (int kx = x0; kx < x1; ++kx) {
            int ki = (ky * W + kx) * 3;
            float v = 0.2126f*src[ki+2] + 0.7152f*src[ki+1] + 0.0722f*src[ki+0];
            lo = fmin(lo, v);
            hi = fmax(hi, v);
        }
    }

    float range = hi - lo + 1e-6f;
    int   pi    = (y * W + x) * 3;
    dst[pi+0] = clamp((src[pi+0] - lo) / range, 0.f, 1.f);
    dst[pi+1] = clamp((src[pi+1] - lo) / range, 0.f, 1.f);
    dst[pi+2] = clamp((src[pi+2] - lo) / range, 0.f, 1.f);
}
