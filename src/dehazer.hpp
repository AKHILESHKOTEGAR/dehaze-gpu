#pragma once
#include <opencv2/opencv.hpp>
#include <string>

// ── Config ────────────────────────────────────────────────────────────────────
struct DehazingConfig {
    // Dark Channel Prior params
    float omega      = 0.95f;   // haze removal strength [0,1]; 1 = full removal
    int   patch_size = 15;      // local patch side (odd number)
    float t_min      = 0.10f;   // transmission floor — prevents over-brightening

    // Guided filter (transmission refinement)
    int   gf_radius  = 40;
    float gf_eps     = 1e-3f;

    // Post-processing
    bool  use_clahe  = true;
    float clahe_clip = 2.0f;
    int   clahe_tile = 8;       // grid size NxN

    // Saturation boost (0 = none)
    float sat_boost  = 0.15f;
};

// ── Backend selection ─────────────────────────────────────────────────────────
enum class Backend { CPU, CUDA, OPENCL, AUTO };

std::string backendName(Backend b);
bool        backendAvailable(Backend b);
Backend     bestBackend();         // returns best available

// ── Main dehazer ─────────────────────────────────────────────────────────────
class Dehazer {
public:
    explicit Dehazer(const DehazingConfig& cfg = {});

    // Returns dehazed image (BGR float32, [0,1]).
    // Input must be BGR uint8 or float32.
    cv::Mat dehaze(const cv::Mat& hazy, Backend backend = Backend::AUTO);

    float lastMs()   const { return last_ms_; }
    float lastPeakMem() const { return peak_mem_mb_; }

private:
    DehazingConfig cfg_;
    float last_ms_      = 0.f;
    float peak_mem_mb_  = 0.f;

    // CPU pipeline (also baseline for OPENCL UMat path)
    cv::Mat runCPU(const cv::Mat& img32f);

    // Step implementations (CPU / UMat polymorphic via template)
    cv::Mat darkChannel        (const cv::Mat& img, int patch_half);
    cv::Vec3f atmosphericLight (const cv::Mat& img, const cv::Mat& dark);
    cv::Mat transmission       (const cv::Mat& img, const cv::Vec3f& A, int patch_half);
    cv::Mat guidedFilter1c     (const cv::Mat& guide, const cv::Mat& src, int r, float eps);
    cv::Mat recoverRadiance    (const cv::Mat& img,  const cv::Mat& t, const cv::Vec3f& A);
    cv::Mat postProcess        (const cv::Mat& img);

    cv::Mat boxFilter(const cv::Mat& src, int r);
};
