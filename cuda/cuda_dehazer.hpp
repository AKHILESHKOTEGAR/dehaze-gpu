#pragma once
#ifdef HAVE_CUDA
#include <opencv2/opencv.hpp>
#include "../src/dehazer.hpp"

// Run full DCP pipeline on CUDA.
// img32f  — BGR float32 [0,1], host memory
// cfg     — dehazing parameters
// mem_mb  — optional output: peak device memory used (MB)
// Returns dehazed BGR float32 [0,1], host memory
cv::Mat runCUDA(const cv::Mat& img32f,
                const DehazingConfig& cfg,
                float* mem_mb = nullptr);

#endif // HAVE_CUDA
