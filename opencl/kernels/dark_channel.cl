// ── Dark Channel Prior — OpenCL kernel ────────────────────────────────────────
// Computes dark channel: per-patch minimum across BGR channels.
// Uses local memory tiling matching the CUDA kernel structure.

#define BLOCK_W  16
#define BLOCK_H  16
#define MAX_PH   8
#define TILE_W   (BLOCK_W + 2 * MAX_PH)   // 32
#define TILE_H   (BLOCK_H + 2 * MAX_PH)   // 32

__kernel __attribute__((reqd_work_group_size(BLOCK_W, BLOCK_H, 1)))
void darkChannel(
    __global const float* src,    // H * W * 3 BGR interleaved float
    __global       float* dark,   // H * W float
    int H, int W, int patch_half
) {
    __local float smem[TILE_H][TILE_W];  // local tile: min-channel value

    int tx = get_local_id(0);
    int ty = get_local_id(1);
    int bx = get_group_id(0);
    int by = get_group_id(1);

    int gx_base = bx * BLOCK_W - patch_half;
    int gy_base = by * BLOCK_H - patch_half;

    int block_size = BLOCK_W * BLOCK_H;
    int total_px   = TILE_W * TILE_H;
    int tid        = ty * BLOCK_W + tx;

    // Cooperatively fill local tile
    for (int i = tid; i < total_px; i += block_size) {
        int sy = i / TILE_W;
        int sx = i % TILE_W;
        int gy = gy_base + sy;
        int gx = gx_base + sx;
        gy = clamp(gy, 0, H - 1);
        gx = clamp(gx, 0, W - 1);
        int idx = (gy * W + gx) * 3;
        smem[sy][sx] = fmin(fmin(src[idx], src[idx + 1]), src[idx + 2]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int out_x = bx * BLOCK_W + tx;
    int out_y = by * BLOCK_H + ty;
    if (out_x >= W || out_y >= H) return;

    float min_val = 1.0f;
    int ph = min(patch_half, MAX_PH);
    for (int dy = 0; dy <= 2 * ph; ++dy) {
        for (int dx = 0; dx <= 2 * ph; ++dx) {
            min_val = fmin(min_val, smem[ty + dy][tx + dx]);
        }
    }
    dark[out_y * W + out_x] = min_val;
}

// ── Normalised dark channel (for transmission) ────────────────────────────────
// Divides each pixel by atmospheric light A, then computes dark channel.
// We do the division per-pixel here; spatial min is handled by a second
// pass (or call darkChannel with the normalised buffer).

__kernel
void normByAtmLight(
    __global const float* src,   // H*W*3 BGR float
    __global       float* dst,   // H*W*3 BGR float (I/A)
    int N,
    float A0, float A1, float A2
) {
    int i = get_global_id(0);
    if (i >= N) return;
    dst[i * 3 + 0] = src[i * 3 + 0] / A0;
    dst[i * 3 + 1] = src[i * 3 + 1] / A1;
    dst[i * 3 + 2] = src[i * 3 + 2] / A2;
}
