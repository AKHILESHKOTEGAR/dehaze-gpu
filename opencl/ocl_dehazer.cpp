#ifdef HAVE_OPENCL
#include "ocl_dehazer.hpp"
#include <opencv2/core/ocl.hpp>
#include <opencv2/imgproc.hpp>

#ifdef __APPLE__
  #include <OpenCL/cl.h>
#else
  #include <CL/cl.h>
#endif

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <numeric>

// ── OpenCL kernel loader ───────────────────────────────────────────────────────

static cl_program buildProgram(cl_context ctx, cl_device_id dev,
                                const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open kernel: " + path);
    std::string src((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    const char* cstr = src.c_str();
    size_t len = src.size();

    cl_int err;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &cstr, &len, &err);
    if (err != CL_SUCCESS) throw std::runtime_error("clCreateProgramWithSource failed");

    err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        clReleaseProgram(prog);
        throw std::runtime_error("OpenCL build error:\n" + log);
    }
    return prog;
}

// ── Guided filter using cv::UMat (transparent OpenCL) ────────────────────────

static cv::UMat guidedFilterOCL(const cv::UMat& guide, const cv::UMat& p,
                                 int r, float eps) {
    cv::UMat mean_I, mean_p, corr_I, corr_Ip;
    cv::Size ks(2*r+1, 2*r+1);
    cv::boxFilter(guide,          mean_I,  -1, ks, cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);
    cv::boxFilter(p,              mean_p,  -1, ks, cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);
    cv::boxFilter(guide.mul(guide), corr_I,  -1, ks, cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);
    cv::boxFilter(guide.mul(p),     corr_Ip, -1, ks, cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);

    cv::UMat var_I, cov_Ip, a, b, tmp;
    cv::subtract(corr_I,  mean_I.mul(mean_I), var_I);
    cv::subtract(corr_Ip, mean_I.mul(mean_p), cov_Ip);
    cv::add(var_I, cv::Scalar(eps), tmp);
    cv::divide(cov_Ip, tmp, a);
    cv::subtract(mean_p, a.mul(mean_I), b);

    cv::UMat mean_a, mean_b, out;
    cv::boxFilter(a, mean_a, -1, ks, cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);
    cv::boxFilter(b, mean_b, -1, ks, cv::Point(-1,-1), true, cv::BORDER_REFLECT_101);
    cv::add(mean_a.mul(guide), mean_b, out);
    return out;
}

// ── Atmospheric light (CPU — not performance-critical) ────────────────────────

static cv::Vec3f atmLight(const cv::Mat& img, const cv::Mat& dark) {
    int H = img.rows, W = img.cols;
    int N = H * W;
    int n_top = std::max(1, N / 1000);

    std::vector<float> vals(dark.begin<float>(), dark.end<float>());
    std::nth_element(vals.begin(), vals.begin() + (N - n_top), vals.end());
    float thresh = vals[N - n_top];

    cv::Vec3f A(0.f, 0.f, 0.f);
    float best = -1.f;
    for (int y = 0; y < H; ++y) {
        const float* pi = img.ptr<float>(y);
        const float* pd = dark.ptr<float>(y);
        for (int x = 0; x < W; ++x) {
            if (pd[x] >= thresh) {
                float s = pi[x*3] + pi[x*3+1] + pi[x*3+2];
                if (s > best) { best = s; A = {pi[x*3], pi[x*3+1], pi[x*3+2]}; }
            }
        }
    }
    A[0] = std::max(A[0], 1e-4f);
    A[1] = std::max(A[1], 1e-4f);
    A[2] = std::max(A[2], 1e-4f);
    return A;
}

// ── Entry point ───────────────────────────────────────────────────────────────

cv::Mat runOCL(const cv::Mat& img32f, const DehazingConfig& cfg) {
    cv::ocl::setUseOpenCL(true);
    if (!cv::ocl::haveOpenCL())
        throw std::runtime_error("OpenCL not available");

    int H = img32f.rows, W = img32f.cols;
    int ph = cfg.patch_size / 2;

    // Upload to UMat — from here all cv:: ops run on GPU via OpenCL
    cv::UMat u_img = img32f.getUMat(cv::ACCESS_READ);

    // ── Dark channel via explicit OpenCL kernel ────────────────────────────────
    // Get OpenCL context/device from OpenCV
    cv::ocl::Context oclCtx = cv::ocl::Context::getDefault();
    cl_context    ctx = (cl_context)oclCtx.ptr();
    cl_device_id  dev = (cl_device_id)oclCtx.device(0).ptr();

    cl_int err;
    cl_command_queue queue = clCreateCommandQueue(ctx, dev, 0, &err);
    if (err != CL_SUCCESS) throw std::runtime_error("clCreateCommandQueue failed");

    // Load and build dark channel kernel
    cl_program darkProg = buildProgram(ctx, dev, "kernels/dark_channel.cl");
    cl_kernel  darkK    = clCreateKernel(darkProg, "darkChannel", &err);
    if (err != CL_SUCCESS) throw std::runtime_error("clCreateKernel dark_channel failed");

    // Prepare buffers
    size_t img_bytes  = (size_t)H * W * 3 * sizeof(float);
    size_t dark_bytes = (size_t)H * W     * sizeof(float);

    // Get raw pointer from UMat's underlying buffer
    // We create host-visible buffers and copy; UMat internals are opaque
    std::vector<float> h_img(H * W * 3);
    std::memcpy(h_img.data(), img32f.ptr<float>(), img_bytes);

    cl_mem d_img_buf  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       img_bytes, h_img.data(), &err);
    cl_mem d_dark_buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, dark_bytes, nullptr, &err);

    clSetKernelArg(darkK, 0, sizeof(cl_mem), &d_img_buf);
    clSetKernelArg(darkK, 1, sizeof(cl_mem), &d_dark_buf);
    clSetKernelArg(darkK, 2, sizeof(int), &H);
    clSetKernelArg(darkK, 3, sizeof(int), &W);
    clSetKernelArg(darkK, 4, sizeof(int), &ph);

    size_t global[2] = { (size_t)((W + 15) / 16 * 16), (size_t)((H + 15) / 16 * 16) };
    size_t local[2]  = { 16, 16 };
    clEnqueueNDRangeKernel(queue, darkK, 2, nullptr, global, local, 0, nullptr, nullptr);

    // Download dark channel for atmospheric light estimation
    cv::Mat h_dark(H, W, CV_32F);
    clEnqueueReadBuffer(queue, d_dark_buf, CL_TRUE, 0, dark_bytes, h_dark.ptr(), 0, nullptr, nullptr);

    cv::Vec3f A = atmLight(img32f, h_dark);

    // ── Transmission via OpenCL kernel ────────────────────────────────────────
    cl_program transProg = buildProgram(ctx, dev, "kernels/radiance.cl");
    cl_kernel  transK    = clCreateKernel(transProg, "estimateTransmission", &err);

    float omega = cfg.omega;
    float A0 = A[0], A1 = A[1], A2 = A[2];

    cl_mem d_t_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, dark_bytes, nullptr, &err);

    clSetKernelArg(transK, 0, sizeof(cl_mem), &d_img_buf);
    clSetKernelArg(transK, 1, sizeof(cl_mem), &d_t_buf);
    clSetKernelArg(transK, 2, sizeof(int), &H);
    clSetKernelArg(transK, 3, sizeof(int), &W);
    clSetKernelArg(transK, 4, sizeof(int), &ph);
    clSetKernelArg(transK, 5, sizeof(float), &A0);
    clSetKernelArg(transK, 6, sizeof(float), &A1);
    clSetKernelArg(transK, 7, sizeof(float), &A2);
    clSetKernelArg(transK, 8, sizeof(float), &omega);
    clEnqueueNDRangeKernel(queue, transK, 2, nullptr, global, local, 0, nullptr, nullptr);

    // ── Guided filter (UMat path — transparent OpenCL) ────────────────────────
    // Download transmission, run UMat-based guided filter, re-upload
    cv::Mat h_t_raw(H, W, CV_32F);
    clEnqueueReadBuffer(queue, d_t_buf, CL_TRUE, 0, dark_bytes, h_t_raw.ptr(), 0, nullptr, nullptr);

    cv::UMat u_t_raw  = h_t_raw.getUMat(cv::ACCESS_READ);
    cv::UMat u_guide;
    cv::cvtColor(u_img, u_guide, cv::COLOR_BGR2GRAY);
    cv::UMat u_t_ref  = guidedFilterOCL(u_guide, u_t_raw, cfg.gf_radius, cfg.gf_eps);

    cv::Mat h_t_ref = u_t_ref.getMat(cv::ACCESS_READ).clone();

    // ── Radiance recovery via OpenCL kernel ───────────────────────────────────
    cl_kernel  radK   = clCreateKernel(transProg, "recoverRadiance", &err);
    cl_mem d_t_ref_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                        dark_bytes, h_t_ref.ptr(), &err);
    cl_mem d_out_buf   = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, img_bytes, nullptr, &err);
    float t_min = cfg.t_min;

    clSetKernelArg(radK, 0, sizeof(cl_mem), &d_img_buf);
    clSetKernelArg(radK, 1, sizeof(cl_mem), &d_t_ref_buf);
    clSetKernelArg(radK, 2, sizeof(cl_mem), &d_out_buf);
    clSetKernelArg(radK, 3, sizeof(int), &H);
    clSetKernelArg(radK, 4, sizeof(int), &W);
    clSetKernelArg(radK, 5, sizeof(float), &A0);
    clSetKernelArg(radK, 6, sizeof(float), &A1);
    clSetKernelArg(radK, 7, sizeof(float), &A2);
    clSetKernelArg(radK, 8, sizeof(float), &t_min);
    clEnqueueNDRangeKernel(queue, radK, 2, nullptr, global, local, 0, nullptr, nullptr);

    cv::Mat result(H, W, CV_32FC3);
    clEnqueueReadBuffer(queue, d_out_buf, CL_TRUE, 0, img_bytes, result.ptr(), 0, nullptr, nullptr);
    clFinish(queue);

    // Cleanup
    clReleaseMemObject(d_img_buf); clReleaseMemObject(d_dark_buf);
    clReleaseMemObject(d_t_buf);   clReleaseMemObject(d_t_ref_buf);
    clReleaseMemObject(d_out_buf);
    clReleaseKernel(darkK); clReleaseKernel(transK); clReleaseKernel(radK);
    clReleaseProgram(darkProg); clReleaseProgram(transProg);
    clReleaseCommandQueue(queue);

    cv::threshold(result, result, 1.f, 1.f, cv::THRESH_TRUNC);
    cv::threshold(result, result, 0.f, 0.f, cv::THRESH_TOZERO);
    return result;
}

#endif // HAVE_OPENCL
