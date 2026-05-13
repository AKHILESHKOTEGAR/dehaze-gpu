#pragma once
#include <opencv2/opencv.hpp>

struct Metrics {
    double psnr       = 0;  // full-reference (needs ground truth)
    double ssim       = 0;  // full-reference
    double fog_density = 0; // no-reference (lower = less fog)
    double contrast   = 0;  // Michelson contrast (higher = better)
};

// Full-reference: both images must be same size, float32 or uint8 BGR
double computePSNR(const cv::Mat& ref, const cv::Mat& test);
double computeSSIM(const cv::Mat& ref, const cv::Mat& test);

// No-reference fog density: mean dark-channel value (lower = less fog)
double fogDensity(const cv::Mat& img);

// Michelson contrast in grayscale
double michelsonContrast(const cv::Mat& img);

// Convenience: compute all available metrics
// Pass empty Mat for ref if no ground truth
Metrics evaluate(const cv::Mat& dehazed,
                 const cv::Mat& ref = cv::Mat());
