#pragma once
#ifdef HAVE_OPENCL
#include <opencv2/opencv.hpp>
#include "../src/dehazer.hpp"

// Run full DCP pipeline using OpenCL.
// Uses cv::UMat for transparent OpenCL dispatch on the standard steps
// and explicit cl::Kernel calls for the custom dark-channel / radiance kernels.
cv::Mat runOCL(const cv::Mat& img32f, const DehazingConfig& cfg);

#endif // HAVE_OPENCL
