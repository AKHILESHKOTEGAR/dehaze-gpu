#include "metrics.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/quality.hpp>
#include <cmath>
#include <algorithm>
#include <stdexcept>

// ── PSNR ──────────────────────────────────────────────────────────────────────

double computePSNR(const cv::Mat& ref, const cv::Mat& test) {
    if (ref.size() != test.size() || ref.type() != test.type())
        throw std::invalid_argument("PSNR: size/type mismatch");

    cv::Mat r32, t32;
    ref.convertTo(r32, CV_32F);
    test.convertTo(t32, CV_32F);

    cv::Mat diff;
    cv::absdiff(r32, t32, diff);
    diff = diff.mul(diff);

    double mse = cv::mean(diff)[0];
    if (mse < 1e-10) return 100.0;

    // Scale factor: if input was uint8, max = 255; if float [0,1] max = 1
    double maxVal = (ref.depth() == CV_8U) ? 255.0 : 1.0;
    return 10.0 * std::log10((maxVal * maxVal) / mse);
}

// ── SSIM ──────────────────────────────────────────────────────────────────────
// Wang et al. "Image Quality Assessment: From Error Visibility to Structural
// Similarity", TIP 2004.

double computeSSIM(const cv::Mat& ref, const cv::Mat& test) {
    cv::Mat r, t;
    ref.convertTo(r, CV_32F);
    test.convertTo(t, CV_32F);

    // Convert to grayscale if BGR
    if (r.channels() == 3) {
        cv::cvtColor(r, r, cv::COLOR_BGR2GRAY);
        cv::cvtColor(t, t, cv::COLOR_BGR2GRAY);
    }

    // Normalise to [0,1] if uint8
    if (ref.depth() == CV_8U) { r /= 255.f; t /= 255.f; }

    const float C1 = 0.01f * 0.01f;
    const float C2 = 0.03f * 0.03f;
    const cv::Size ksize(11, 11);
    const double sigma = 1.5;

    cv::Mat mu1, mu2, mu1_sq, mu2_sq, mu1_mu2;
    cv::GaussianBlur(r, mu1, ksize, sigma);
    cv::GaussianBlur(t, mu2, ksize, sigma);

    mu1_sq  = mu1.mul(mu1);
    mu2_sq  = mu2.mul(mu2);
    mu1_mu2 = mu1.mul(mu2);

    cv::Mat sigma1_sq, sigma2_sq, sigma12;
    cv::GaussianBlur(r.mul(r), sigma1_sq, ksize, sigma);
    cv::GaussianBlur(t.mul(t), sigma2_sq, ksize, sigma);
    cv::GaussianBlur(r.mul(t), sigma12,   ksize, sigma);
    sigma1_sq -= mu1_sq;
    sigma2_sq -= mu2_sq;
    sigma12   -= mu1_mu2;

    cv::Mat ssim_map =
        ((2.f * mu1_mu2 + C1) .mul(2.f * sigma12 + C2)) /
        ((mu1_sq + mu2_sq + C1).mul(sigma1_sq + sigma2_sq + C2));

    return cv::mean(ssim_map)[0];
}

// ── Fog density (no-reference) ────────────────────────────────────────────────
// Dark channel of a clear image is nearly zero; higher values → more fog.

double fogDensity(const cv::Mat& img) {
    cv::Mat f;
    if (img.depth() == CV_8U)
        img.convertTo(f, CV_32F, 1.0/255.0);
    else
        f = img.clone();

    std::vector<cv::Mat> ch(3);
    cv::split(f, ch);
    cv::Mat min_ch;
    cv::min(ch[0], ch[1], min_ch);
    cv::min(min_ch, ch[2], min_ch);

    cv::Mat dark;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(15,15));
    cv::erode(min_ch, dark, kernel);
    return cv::mean(dark)[0];
}

// ── Michelson contrast ────────────────────────────────────────────────────────

double michelsonContrast(const cv::Mat& img) {
    cv::Mat gray;
    if (img.channels() == 3)
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else
        gray = img.clone();

    double lo, hi;
    cv::minMaxLoc(gray, &lo, &hi);
    if (hi + lo < 1e-6) return 0.0;
    return (hi - lo) / (hi + lo);
}

// ── Combined evaluation ───────────────────────────────────────────────────────

Metrics evaluate(const cv::Mat& dehazed, const cv::Mat& ref) {
    Metrics m;
    m.fog_density = fogDensity(dehazed);
    m.contrast    = michelsonContrast(dehazed);
    if (!ref.empty()) {
        m.psnr = computePSNR(ref, dehazed);
        m.ssim = computeSSIM(ref, dehazed);
    }
    return m;
}
