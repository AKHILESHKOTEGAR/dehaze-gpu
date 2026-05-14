#include "dehazer.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <iostream>

#ifdef HAVE_CUDA
#include "cuda_dehazer.hpp"
#endif
#ifdef HAVE_OPENCL
#include "ocl_dehazer.hpp"
#include <opencv2/core/ocl.hpp>
#endif

// ── Backend helpers ──────────────────────────────────────────────────────────

std::string backendName(Backend b) {
    switch (b) {
        case Backend::CPU:    return "CPU";
        case Backend::CUDA:   return "CUDA";
        case Backend::OPENCL: return "OpenCL";
        case Backend::AUTO:   return "AUTO";
    }
    return "?";
}

bool backendAvailable(Backend b) {
    switch (b) {
        case Backend::CPU:    return true;
#ifdef HAVE_CUDA
        case Backend::CUDA:   return cv::cuda::getCudaEnabledDeviceCount() > 0;
#else
        case Backend::CUDA:   return false;
#endif
#ifdef HAVE_OPENCL
        case Backend::OPENCL: return cv::ocl::haveOpenCL();
#else
        case Backend::OPENCL: return false;
#endif
        case Backend::AUTO:   return true;
    }
    return false;
}

Backend bestBackend() {
    if (backendAvailable(Backend::CUDA))   return Backend::CUDA;
    if (backendAvailable(Backend::OPENCL)) return Backend::OPENCL;
    return Backend::CPU;
}

// ── Constructor ──────────────────────────────────────────────────────────────

Dehazer::Dehazer(const DehazingConfig& cfg) : cfg_(cfg) {}

// ── Entry point ──────────────────────────────────────────────────────────────

cv::Mat Dehazer::dehaze(const cv::Mat& hazy, Backend backend) {
    if (hazy.empty()) throw std::invalid_argument("dehaze: empty input");

    // Normalise to float32 BGR [0,1]
    cv::Mat img32f;
    if (hazy.depth() == CV_8U)
        hazy.convertTo(img32f, CV_32F, 1.0 / 255.0);
    else
        img32f = hazy.clone();

    if (img32f.channels() != 3)
        throw std::invalid_argument("dehaze: need 3-channel BGR image");

    Backend chosen = (backend == Backend::AUTO) ? bestBackend() : backend;
    if (!backendAvailable(chosen)) {
        std::cerr << "[dehaze] " << backendName(chosen)
                  << " unavailable, falling back to CPU\n";
        chosen = Backend::CPU;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    cv::Mat result;

    switch (chosen) {
#ifdef HAVE_CUDA
        case Backend::CUDA:
            result = runCUDA(img32f, cfg_, &peak_mem_mb_);
            break;
#endif
#ifdef HAVE_OPENCL
        case Backend::OPENCL:
            result = runOCL(img32f, cfg_);
            break;
#endif
        default:
            result = runCPU(img32f);
            break;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    last_ms_ = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return result;
}

// ── CPU pipeline ─────────────────────────────────────────────────────────────

cv::Mat Dehazer::runCPU(const cv::Mat& img) {
    int ph = cfg_.patch_size / 2;

    cv::Mat dark  = darkChannel(img, ph);
    cv::Vec3f A   = atmosphericLight(img, dark);
    cv::Mat t_raw = transmission(img, A, ph);

    // Grayscale guide for the guided filter
    cv::Mat guide;
    cv::cvtColor(img, guide, cv::COLOR_BGR2GRAY);

    cv::Mat t_ref = guidedFilter1c(guide, t_raw, cfg_.gf_radius, cfg_.gf_eps);
    cv::Mat result = recoverRadiance(img, t_ref, A);
    return postProcess(result);
}

// ── Step: dark channel ────────────────────────────────────────────────────────

cv::Mat Dehazer::darkChannel(const cv::Mat& img, int patch_half) {
    // Per-pixel minimum across BGR channels
    std::vector<cv::Mat> ch(3);
    cv::split(img, ch);
    cv::Mat min_ch;
    cv::min(ch[0], ch[1], min_ch);
    cv::min(min_ch, ch[2], min_ch);

    // Spatial minimum over patch (erosion = morphological min filter)
    int ks = 2 * patch_half + 1;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(ks, ks));
    cv::Mat dark;
    cv::erode(min_ch, dark, kernel);
    return dark;
}

// ── Step: atmospheric light ───────────────────────────────────────────────────
// Top 0.1% brightest pixels in dark channel → pick pixel with max sum-RGB

cv::Vec3f Dehazer::atmosphericLight(const cv::Mat& img, const cv::Mat& dark) {
    int total = img.rows * img.cols;
    int n_top = std::max(1, total / 1000);

    // Flatten dark channel, find n_top-th largest value as threshold
    cv::Mat flat = dark.reshape(1, total);
    std::vector<float> vals(flat.begin<float>(), flat.end<float>());
    std::nth_element(vals.begin(), vals.begin() + (total - n_top), vals.end());
    float thresh = vals[total - n_top];

    // Among bright-dark-channel pixels, pick one with highest sum of BGR
    cv::Vec3f A(0, 0, 0);
    float best = -1.f;
    for (int y = 0; y < img.rows; ++y) {
        const float* pix = img.ptr<float>(y);
        const float* dk  = dark.ptr<float>(y);
        for (int x = 0; x < img.cols; ++x) {
            if (dk[x] >= thresh) {
                float s = pix[x*3] + pix[x*3+1] + pix[x*3+2];
                if (s > best) {
                    best = s;
                    A    = {pix[x*3], pix[x*3+1], pix[x*3+2]};
                }
            }
        }
    }
    // Clamp: never let A be zero in any channel to avoid division issues
    A[0] = std::max(A[0], 1e-4f);
    A[1] = std::max(A[1], 1e-4f);
    A[2] = std::max(A[2], 1e-4f);
    return A;
}

// ── Step: transmission estimate ───────────────────────────────────────────────
// t(x) = 1 - omega * min_y_in_patch( min_c( I^c(y) / A^c ) )

cv::Mat Dehazer::transmission(const cv::Mat& img, const cv::Vec3f& A, int patch_half) {
    // Normalise by atmospheric light
    cv::Mat norm;
    img.copyTo(norm);
    for (int y = 0; y < norm.rows; ++y) {
        float* p = norm.ptr<float>(y);
        for (int x = 0; x < norm.cols; ++x) {
            p[x*3+0] /= A[0];
            p[x*3+1] /= A[1];
            p[x*3+2] /= A[2];
        }
    }
    cv::Mat dc = darkChannel(norm, patch_half);
    cv::Mat t;
    cv::subtract(1.f, cfg_.omega * dc, t);
    return t;
}

// ── Step: guided filter (single-channel guide + input) ───────────────────────
// He et al. "Guided Image Filtering", ECCV 2010

cv::Mat Dehazer::boxFilter(const cv::Mat& src, int r) {
    cv::Mat out;
    cv::boxFilter(src, out, -1, cv::Size(2*r+1, 2*r+1),
                  cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);
    return out;
}

cv::Mat Dehazer::guidedFilter1c(const cv::Mat& I, const cv::Mat& p, int r, float eps) {
    CV_Assert(I.type() == CV_32F && p.type() == CV_32F);
    CV_Assert(I.size() == p.size());

    cv::Mat mean_I  = boxFilter(I,   r);
    cv::Mat mean_p  = boxFilter(p,   r);
    cv::Mat mean_Ip = boxFilter(I.mul(p), r);
    cv::Mat mean_II = boxFilter(I.mul(I), r);

    cv::Mat cov_Ip = mean_Ip - mean_I.mul(mean_p);
    cv::Mat var_I  = mean_II - mean_I.mul(mean_I);

    cv::Mat a = cov_Ip / (var_I + eps);
    cv::Mat b = mean_p - a.mul(mean_I);

    cv::Mat mean_a = boxFilter(a, r);
    cv::Mat mean_b = boxFilter(b, r);

    return mean_a.mul(I) + mean_b;
}

// ── Step: radiance recovery ───────────────────────────────────────────────────
// J(x) = (I(x) - A) / max(t(x), t_min) + A

cv::Mat Dehazer::recoverRadiance(const cv::Mat& img, const cv::Mat& t, const cv::Vec3f& A) {
    cv::Mat result(img.size(), CV_32FC3);
    for (int y = 0; y < img.rows; ++y) {
        const float* pi = img.ptr<float>(y);
        const float* pt = t.ptr<float>(y);
        float*       pr = result.ptr<float>(y);
        for (int x = 0; x < img.cols; ++x) {
            float tv = std::max(pt[x], cfg_.t_min);
            pr[x*3+0] = (pi[x*3+0] - A[0]) / tv + A[0];
            pr[x*3+1] = (pi[x*3+1] - A[1]) / tv + A[1];
            pr[x*3+2] = (pi[x*3+2] - A[2]) / tv + A[2];
        }
    }
    cv::threshold(result, result, 1.f, 1.f, cv::THRESH_TRUNC);
    cv::threshold(result, result, 0.f, 0.f, cv::THRESH_TOZERO);
    return result;
}

// ── Step: post-process ────────────────────────────────────────────────────────

cv::Mat Dehazer::postProcess(const cv::Mat& img) {
    cv::Mat out = img.clone();

    // CLAHE on L channel of Lab
    if (cfg_.use_clahe) {
        cv::Mat lab, u8;
        out.convertTo(u8, CV_8U, 255.0);
        cv::cvtColor(u8, lab, cv::COLOR_BGR2Lab);
        std::vector<cv::Mat> ch;
        cv::split(lab, ch);
        auto clahe = cv::createCLAHE(cfg_.clahe_clip,
                                     cv::Size(cfg_.clahe_tile, cfg_.clahe_tile));
        clahe->apply(ch[0], ch[0]);
        cv::merge(ch, lab);
        cv::cvtColor(lab, u8, cv::COLOR_Lab2BGR);
        u8.convertTo(out, CV_32F, 1.0/255.0);
    }

    // Saturation boost in HSV
    if (cfg_.sat_boost > 0.f) {
        cv::Mat hsv, u8;
        out.convertTo(u8, CV_8U, 255.0);
        cv::cvtColor(u8, hsv, cv::COLOR_BGR2HSV);
        std::vector<cv::Mat> ch;
        cv::split(hsv, ch);
        ch[1].convertTo(ch[1], CV_32F);
        ch[1] *= (1.f + cfg_.sat_boost);
        cv::threshold(ch[1], ch[1], 255.f, 255.f, cv::THRESH_TRUNC);
        ch[1].convertTo(ch[1], CV_8U);
        cv::merge(ch, hsv);
        cv::cvtColor(hsv, u8, cv::COLOR_HSV2BGR);
        u8.convertTo(out, CV_32F, 1.0/255.0);
    }

    cv::threshold(out, out, 1.f, 1.f, cv::THRESH_TRUNC);
    cv::threshold(out, out, 0.f, 0.f, cv::THRESH_TOZERO);
    return out;
}
