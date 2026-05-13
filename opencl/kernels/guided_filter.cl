// ── Guided Filter — element-wise steps (OpenCL) ───────────────────────────────
// Box filtering is handled by the host using cv::boxFilter on cv::UMat.
// These kernels perform the arithmetic steps that require element-wise ops.

// Step 1: Compute a = cov_Ip / (var_I + eps),  b = mean_p - a * mean_I
__kernel
void guidedFilterAB(
    __global const float* mean_I,
    __global const float* mean_p,
    __global const float* corr_I,
    __global const float* corr_Ip,
    __global       float* a_out,
    __global       float* b_out,
    int N, float eps
) {
    int i = get_global_id(0);
    if (i >= N) return;

    float var_I  = corr_I[i]  - mean_I[i] * mean_I[i];
    float cov_Ip = corr_Ip[i] - mean_I[i] * mean_p[i];
    float ai     = cov_Ip / (var_I + eps);
    a_out[i] = ai;
    b_out[i] = mean_p[i] - ai * mean_I[i];
}

// Step 2: q = mean_a * guide + mean_b
__kernel
void guidedFilterQ(
    __global const float* mean_a,
    __global const float* mean_b,
    __global const float* guide,
    __global       float* q,
    int N
) {
    int i = get_global_id(0);
    if (i >= N) return;
    q[i] = mean_a[i] * guide[i] + mean_b[i];
}

// ── Separable box filter (horizontal pass) ────────────────────────────────────
// Each work item handles one row. Uses sliding window O(W) per row.
// Boundary: clamp-to-edge.

__kernel
void boxFilterH(
    __global const float* in,
    __global       float* out,
    int H, int W, int r
) {
    int y = get_global_id(0);
    if (y >= H) return;

    // Initialise window sum over [0 - r, 0 + r] clamped
    float sum = 0.f;
    for (int k = -r; k <= r; ++k) {
        int cx = clamp(k, 0, W - 1);
        sum += in[y * W + cx];
    }
    out[y * W + 0] = sum;

    for (int x = 1; x < W; ++x) {
        int add_x = min(x + r,     W - 1);
        int rem_x = max(x - r - 1, 0);
        sum += in[y * W + add_x];
        sum -= in[y * W + rem_x];
        // When x - r - 1 < 0, we over-subtract the clamped edge pixel.
        // Correction: add it back as many times as it was duplicated.
        if (x - r - 1 < 0)
            sum += in[y * W + 0] - in[y * W + rem_x];
        out[y * W + x] = sum;
    }
}

// ── Separable box filter (vertical pass) ─────────────────────────────────────
__kernel
void boxFilterV(
    __global const float* in,
    __global       float* out,
    int H, int W, int r
) {
    int x = get_global_id(0);
    if (x >= W) return;

    float sum = 0.f;
    for (int k = -r; k <= r; ++k) {
        int cy = clamp(k, 0, H - 1);
        sum += in[cy * W + x];
    }
    out[0 * W + x] = sum;

    for (int y = 1; y < H; ++y) {
        int add_y = min(y + r,     H - 1);
        int rem_y = max(y - r - 1, 0);
        sum += in[add_y * W + x];
        sum -= in[rem_y * W + x];
        if (y - r - 1 < 0)
            sum += in[0 * W + x] - in[rem_y * W + x];
        out[y * W + x] = sum;
    }
}
