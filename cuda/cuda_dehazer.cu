#ifdef HAVE_CUDA
#include "cuda_dehazer.hpp"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <cstdio>
#include <algorithm>

// ── Macro helpers ─────────────────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t e = (call);                                         \
        if (e != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                  \
                    __FILE__, __LINE__, cudaGetErrorString(e));         \
            throw std::runtime_error(cudaGetErrorString(e));           \
        }                                                               \
    } while (0)

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr int BLOCK_W   = 16;
static constexpr int BLOCK_H   = 16;
static constexpr int MAX_PH    = 8;   // max patch_half supported by shared mem kernel
static constexpr int TILE_W    = BLOCK_W + 2 * MAX_PH;   // 32
static constexpr int TILE_H    = BLOCK_H + 2 * MAX_PH;   // 32

// ── Kernel 1: Dark Channel ────────────────────────────────────────────────────
// Input : src  — interleaved BGR float32 [H * W * 3]
// Output: dark — float32 [H * W]
// Uses shared memory tiling to minimise global memory traffic.

__global__ void darkChannelKernel(
    const float* __restrict__ src,
    float*       __restrict__ dark,
    int H, int W, int patch_half
) {
    __shared__ float smem[TILE_H][TILE_W];   // per-pixel min-channel in tile

    int tx = threadIdx.x, ty = threadIdx.y;

    // Global top-left of the shared tile (with halo)
    int gx_base = blockIdx.x * BLOCK_W - patch_half;
    int gy_base = blockIdx.y * BLOCK_H - patch_half;

    // Cooperatively load the tile (including halo) into shared memory.
    // Each warp row covers a full tile row; multiple rounds for tall tiles.
    int block_size = BLOCK_W * BLOCK_H;
    int total_px   = TILE_W * TILE_H;
    int tid        = ty * BLOCK_W + tx;

    for (int i = tid; i < total_px; i += block_size) {
        int sy = i / TILE_W;
        int sx = i % TILE_W;
        int gy = gy_base + sy;
        int gx = gx_base + sx;
        // Clamp-to-edge border handling
        gy = max(0, min(gy, H - 1));
        gx = max(0, min(gx, W - 1));
        int idx = (gy * W + gx) * 3;
        smem[sy][sx] = fminf(fminf(src[idx], src[idx + 1]), src[idx + 2]);
    }
    __syncthreads();

    // Each thread computes dark-channel value for its output pixel
    int out_x = blockIdx.x * BLOCK_W + tx;
    int out_y = blockIdx.y * BLOCK_H + ty;
    if (out_x >= W || out_y >= H) return;

    float min_val = 1.0f;
    // smem coords: output pixel sits at (tx + patch_half, ty + patch_half)
    int sx0 = tx, sy0 = ty;
    for (int dy = 0; dy <= 2 * patch_half; ++dy) {
        for (int dx = 0; dx <= 2 * patch_half; ++dx) {
            min_val = fminf(min_val, smem[sy0 + dy][sx0 + dx]);
        }
    }
    dark[out_y * W + out_x] = min_val;
}

// ── Kernel 2: Transmission estimate ──────────────────────────────────────────
// t(x) = 1 - omega * dark_norm(x)
// dark_norm is the dark channel of I/A (per-channel division done on CPU)

__global__ void transmissionKernel(
    const float* __restrict__ dark_norm,  // H*W
    float*       __restrict__ t_est,      // H*W
    int N, float omega
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    t_est[i] = 1.0f - omega * dark_norm[i];
}

// ── Kernel 3: Guided filter — element-wise steps ──────────────────────────────
// Box filtering is handled via cv::cuda; we only need the arithmetic steps.

__global__ void guidedFilterABKernel(
    const float* __restrict__ mean_I,
    const float* __restrict__ mean_p,
    const float* __restrict__ corr_I,
    const float* __restrict__ corr_Ip,
    float*       __restrict__ a,
    float*       __restrict__ b,
    int N, float eps
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float var_I  = corr_I[i]  - mean_I[i] * mean_I[i];
    float cov_Ip = corr_Ip[i] - mean_I[i] * mean_p[i];
    float ai     = cov_Ip / (var_I + eps);
    a[i] = ai;
    b[i] = mean_p[i] - ai * mean_I[i];
}

__global__ void guidedFilterQKernel(
    const float* __restrict__ mean_a,
    const float* __restrict__ mean_b,
    const float* __restrict__ guide,
    float*       __restrict__ q,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    q[i] = mean_a[i] * guide[i] + mean_b[i];
}

// ── Kernel 4: Radiance recovery ───────────────────────────────────────────────
// J(x) = (I(x) - A) / max(t(x), t_min) + A   [per channel]

__global__ void radianceKernel(
    const float* __restrict__ src,      // H*W*3 BGR interleaved
    const float* __restrict__ t,        // H*W transmission
    float*       __restrict__ out,      // H*W*3 BGR interleaved
    int H, int W,
    float A0, float A1, float A2,       // atmospheric light BGR
    float t_min
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int px  = y * W + x;
    float tv = fmaxf(t[px], t_min);
    out[px*3+0] = __saturatef((src[px*3+0] - A0) / tv + A0);
    out[px*3+1] = __saturatef((src[px*3+1] - A1) / tv + A1);
    out[px*3+2] = __saturatef((src[px*3+2] - A2) / tv + A2);
}

// ── Guided filter on GPU ──────────────────────────────────────────────────────
// guide and src are single-channel CV_32F GpuMats.

static cv::cuda::GpuMat guidedFilterGPU(
    const cv::cuda::GpuMat& guide,
    const cv::cuda::GpuMat& src,
    int r, float eps
) {
    int H = guide.rows, W = guide.cols;

    auto boxF = cv::cuda::createBoxFilter(CV_32F, CV_32F,
                                          cv::Size(2*r+1, 2*r+1),
                                          cv::Point(-1,-1),
                                          cv::BORDER_REFLECT_101);

    cv::cuda::GpuMat mean_I, mean_p, corr_I, corr_Ip;
    boxF->apply(guide,                    mean_I);
    boxF->apply(src,                      mean_p);

    cv::cuda::GpuMat I2, Ip;
    cv::cuda::multiply(guide, guide, I2);
    cv::cuda::multiply(guide, src,   Ip);
    boxF->apply(I2, corr_I);
    boxF->apply(Ip, corr_Ip);

    int N = H * W;
    cv::cuda::GpuMat a_mat(H, W, CV_32F), b_mat(H, W, CV_32F);
    int threads = 256;
    int blocks  = (N + threads - 1) / threads;
    guidedFilterABKernel<<<blocks, threads>>>(
        mean_I.ptr<float>(), mean_p.ptr<float>(),
        corr_I.ptr<float>(), corr_Ip.ptr<float>(),
        a_mat.ptr<float>(), b_mat.ptr<float>(), N, eps);
    CUDA_CHECK(cudaGetLastError());

    cv::cuda::GpuMat mean_a, mean_b;
    boxF->apply(a_mat, mean_a);
    boxF->apply(b_mat, mean_b);

    cv::cuda::GpuMat q(H, W, CV_32F);
    guidedFilterQKernel<<<blocks, threads>>>(
        mean_a.ptr<float>(), mean_b.ptr<float>(),
        guide.ptr<float>(), q.ptr<float>(), N);
    CUDA_CHECK(cudaGetLastError());

    return q;
}

// ── Host entry point ──────────────────────────────────────────────────────────

cv::Mat runCUDA(const cv::Mat& img32f, const DehazingConfig& cfg, float* mem_mb) {
    int H = img32f.rows, W = img32f.cols;
    int N = H * W;

    // ── Upload image to device ────────────────────────────────────────────────
    cv::cuda::GpuMat d_img;
    d_img.upload(img32f);   // CV_32FC3

    // ── Dark channel ──────────────────────────────────────────────────────────
    // Reinterpret as float* by accessing the underlying CV_32F data.
    // Because OpenCV stores CV_32FC3 as interleaved floats, we can pass
    // d_img.ptr<float>() directly to our kernel.

    cv::cuda::GpuMat d_dark(H, W, CV_32F);
    int ph = cfg.patch_size / 2;

    {
        dim3 block(BLOCK_W, BLOCK_H);
        dim3 grid((W + BLOCK_W - 1) / BLOCK_W, (H + BLOCK_H - 1) / BLOCK_H);
        darkChannelKernel<<<grid, block>>>(
            d_img.ptr<float>(), d_dark.ptr<float>(), H, W, min(ph, MAX_PH));
        CUDA_CHECK(cudaGetLastError());
    }

    // ── Atmospheric light (CPU — small, non-bottleneck) ───────────────────────
    cv::Mat h_img, h_dark;
    d_img.download(h_img);
    d_dark.download(h_dark);

    // Top 0.1% of dark channel → brightest pixel in original
    int n_top = std::max(1, N / 1000);
    std::vector<float> dark_vals(h_dark.begin<float>(), h_dark.end<float>());
    std::nth_element(dark_vals.begin(), dark_vals.begin() + (N - n_top), dark_vals.end());
    float thresh = dark_vals[N - n_top];

    cv::Vec3f A(0.f, 0.f, 0.f);
    float best = -1.f;
    for (int y = 0; y < H; ++y) {
        const float* pi = h_img.ptr<float>(y);
        const float* pd = h_dark.ptr<float>(y);
        for (int x = 0; x < W; ++x) {
            if (pd[x] >= thresh) {
                float s = pi[x*3] + pi[x*3+1] + pi[x*3+2];
                if (s > best) {
                    best = s;
                    A = {pi[x*3], pi[x*3+1], pi[x*3+2]};
                }
            }
        }
    }
    A[0] = std::max(A[0], 1e-4f);
    A[1] = std::max(A[1], 1e-4f);
    A[2] = std::max(A[2], 1e-4f);

    // ── Transmission estimate ─────────────────────────────────────────────────
    // Normalise img by A on device (element-wise), then run dark channel kernel
    cv::cuda::GpuMat d_norm(H, W, CV_32FC3);
    {
        // Build scalar Mat matching A; divide channel-wise
        std::vector<cv::cuda::GpuMat> ch(3);
        cv::cuda::split(d_img, ch);
        ch[0] /= A[0];
        ch[1] /= A[1];
        ch[2] /= A[2];
        cv::cuda::merge(ch, d_norm);
    }

    cv::cuda::GpuMat d_dark_norm(H, W, CV_32F);
    {
        dim3 block(BLOCK_W, BLOCK_H);
        dim3 grid((W + BLOCK_W - 1) / BLOCK_W, (H + BLOCK_H - 1) / BLOCK_H);
        darkChannelKernel<<<grid, block>>>(
            d_norm.ptr<float>(), d_dark_norm.ptr<float>(), H, W, min(ph, MAX_PH));
        CUDA_CHECK(cudaGetLastError());
    }

    cv::cuda::GpuMat d_t_raw(H, W, CV_32F);
    {
        int threads = 256;
        int blocks  = (N + threads - 1) / threads;
        transmissionKernel<<<blocks, threads>>>(
            d_dark_norm.ptr<float>(), d_t_raw.ptr<float>(), N, cfg.omega);
        CUDA_CHECK(cudaGetLastError());
    }

    // ── Guided filter — refine transmission ───────────────────────────────────
    cv::cuda::GpuMat d_gray;
    cv::cuda::cvtColor(d_img, d_gray, cv::COLOR_BGR2GRAY);

    cv::cuda::GpuMat d_t_refined = guidedFilterGPU(d_gray, d_t_raw,
                                                    cfg.gf_radius, cfg.gf_eps);

    // ── Radiance recovery ─────────────────────────────────────────────────────
    cv::cuda::GpuMat d_result(H, W, CV_32FC3);
    {
        dim3 block(BLOCK_W, BLOCK_H);
        dim3 grid((W + BLOCK_W - 1) / BLOCK_W, (H + BLOCK_H - 1) / BLOCK_H);
        radianceKernel<<<grid, block>>>(
            d_img.ptr<float>(), d_t_refined.ptr<float>(),
            d_result.ptr<float>(), H, W,
            A[0], A[1], A[2], cfg.t_min);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── Report peak memory ────────────────────────────────────────────────────
    if (mem_mb) {
        size_t free_b, total_b;
        cudaMemGetInfo(&free_b, &total_b);
        *mem_mb = static_cast<float>(total_b - free_b) / (1024.f * 1024.f);
    }

    // ── Download result ───────────────────────────────────────────────────────
    cv::Mat result;
    d_result.download(result);
    return result;
}

#endif // HAVE_CUDA
