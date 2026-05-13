#pragma once
#include <opencv2/opencv.hpp>

// Ancuti et al. "Single Image Dehazing by Multi-Scale Fusion" (TIP 2013).
// Completely different approach from DCP: generates two enhanced inputs via
// white-balance and contrast enhancement, computes weight maps, and fuses
// them with a Laplacian pyramid.

struct FusionConfig {
    int   pyramid_levels = 5;
    float sigma_weight   = 0.5f;  // weight smoothing
};

class FusionDehazer {
public:
    explicit FusionDehazer(const FusionConfig& cfg = {});
    cv::Mat dehaze(const cv::Mat& hazy_bgr);  // input uint8 or float32

private:
    FusionConfig cfg_;

    cv::Mat whiteBalance(const cv::Mat& img);
    cv::Mat contrastEnhance(const cv::Mat& img);

    // Weight maps
    cv::Mat weightLuminance (const cv::Mat& img);
    cv::Mat weightChromatic (const cv::Mat& img);
    cv::Mat weightSaliency  (const cv::Mat& img);
    cv::Mat combinedWeight  (const cv::Mat& img);

    // Pyramid fusion
    std::vector<cv::Mat> laplacianPyramid(const cv::Mat& img, int levels);
    std::vector<cv::Mat> gaussianPyramid (const cv::Mat& img, int levels);
    cv::Mat              pyramidReconstruct(const std::vector<cv::Mat>& pyr);
};
