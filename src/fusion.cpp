#include "fusion.hpp"
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cmath>

FusionDehazer::FusionDehazer(const FusionConfig& cfg) : cfg_(cfg) {}

// ── Entry ─────────────────────────────────────────────────────────────────────

cv::Mat FusionDehazer::dehaze(const cv::Mat& hazy_bgr) {
    if (hazy_bgr.empty()) throw std::invalid_argument("fusion: empty input");

    cv::Mat img;
    if (hazy_bgr.depth() == CV_8U)
        hazy_bgr.convertTo(img, CV_32F, 1.0 / 255.0);
    else
        img = hazy_bgr.clone();

    // Generate two input images
    cv::Mat wb  = whiteBalance(img);
    cv::Mat ce  = contrastEnhance(img);

    // Weight maps (normalised so they sum to 1 per pixel)
    cv::Mat w1 = combinedWeight(wb);
    cv::Mat w2 = combinedWeight(ce);
    cv::Mat ws = w1 + w2 + 1e-6f;
    w1 /= ws;
    w2 /= ws;

    // Multi-scale Laplacian pyramid fusion
    int L = cfg_.pyramid_levels;
    auto lp1 = laplacianPyramid(wb, L);
    auto lp2 = laplacianPyramid(ce, L);
    auto gw1  = gaussianPyramid(w1, L);
    auto gw2  = gaussianPyramid(w2, L);

    std::vector<cv::Mat> fused(L + 1);
    for (int l = 0; l <= L; ++l) {
        cv::Mat w1_3ch, w2_3ch;
        cv::cvtColor(gw1[l], w1_3ch, cv::COLOR_GRAY2BGR);
        cv::cvtColor(gw2[l], w2_3ch, cv::COLOR_GRAY2BGR);
        fused[l] = w1_3ch.mul(lp1[l]) + w2_3ch.mul(lp2[l]);
    }

    cv::Mat result = pyramidReconstruct(fused);
    cv::threshold(result, result, 1.f, 1.f, cv::THRESH_TRUNC);
    cv::threshold(result, result, 0.f, 0.f, cv::THRESH_TOZERO);
    return result;
}

// ── White balance (Gray World) ────────────────────────────────────────────────

cv::Mat FusionDehazer::whiteBalance(const cv::Mat& img) {
    std::vector<cv::Mat> ch(3);
    cv::split(img, ch);
    double mb = cv::mean(ch[0])[0];
    double mg = cv::mean(ch[1])[0];
    double mr = cv::mean(ch[2])[0];
    double gray = (mb + mg + mr) / 3.0;
    cv::Mat out;
    cv::merge(std::vector<cv::Mat>{ch[0]*(gray/mb), ch[1]*(gray/mg), ch[2]*(gray/mr)}, out);
    cv::threshold(out, out, 1.f, 1.f, cv::THRESH_TRUNC);
    return out;
}

// ── Contrast enhance (histogram equalisation per channel) ─────────────────────

cv::Mat FusionDehazer::contrastEnhance(const cv::Mat& img) {
    cv::Mat u8, eq;
    img.convertTo(u8, CV_8U, 255.0);
    std::vector<cv::Mat> ch(3);
    cv::split(u8, ch);
    for (auto& c : ch) cv::equalizeHist(c, c);
    cv::merge(ch, eq);
    cv::Mat out;
    eq.convertTo(out, CV_32F, 1.0/255.0);
    return out;
}

// ── Weight: luminance (reward bright, not blown-out) ─────────────────────────

cv::Mat FusionDehazer::weightLuminance(const cv::Mat& img) {
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    // Gaussian centred at 0.5 exposure, sigma=0.2
    cv::Mat w;
    cv::subtract(gray, 0.5f, w);
    cv::multiply(w, w, w);
    w *= -1.f / (2.f * 0.2f * 0.2f);
    cv::exp(w, w);
    return w;
}

// ── Weight: chromatic (reward vivid colours) ──────────────────────────────────

cv::Mat FusionDehazer::weightChromatic(const cv::Mat& img) {
    std::vector<cv::Mat> ch(3);
    cv::split(img, ch);
    cv::Mat mu = (ch[0] + ch[1] + ch[2]) / 3.f;
    cv::Mat sigma(img.size(), CV_32F, 0.f);
    for (auto& c : ch) {
        cv::Mat d;
        cv::subtract(c, mu, d);
        sigma += d.mul(d);
    }
    sigma /= 3.f;
    cv::sqrt(sigma, sigma);
    return sigma;
}

// ── Weight: saliency (LoG-based) ─────────────────────────────────────────────

cv::Mat FusionDehazer::weightSaliency(const cv::Mat& img) {
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Mat blurred, diff;
    cv::GaussianBlur(gray, blurred, cv::Size(5,5), 0);
    cv::absdiff(gray, blurred, diff);
    return diff;
}

// ── Combined weight ───────────────────────────────────────────────────────────

cv::Mat FusionDehazer::combinedWeight(const cv::Mat& img) {
    cv::Mat w = weightLuminance(img).mul(weightChromatic(img)).mul(weightSaliency(img));
    // Smooth weight maps to reduce seams
    cv::GaussianBlur(w, w, cv::Size(0,0), cfg_.sigma_weight * img.cols / 100.f + 1.f);
    w += 1e-6f;  // prevent zero weights
    return w;
}

// ── Laplacian pyramid ─────────────────────────────────────────────────────────

std::vector<cv::Mat> FusionDehazer::gaussianPyramid(const cv::Mat& img, int levels) {
    std::vector<cv::Mat> gp(levels + 1);
    gp[0] = img.clone();
    for (int l = 1; l <= levels; ++l)
        cv::pyrDown(gp[l-1], gp[l]);
    return gp;
}

std::vector<cv::Mat> FusionDehazer::laplacianPyramid(const cv::Mat& img, int levels) {
    auto gp = gaussianPyramid(img, levels);
    std::vector<cv::Mat> lp(levels + 1);
    lp[levels] = gp[levels].clone();
    for (int l = levels - 1; l >= 0; --l) {
        cv::Mat up;
        cv::pyrUp(gp[l+1], up, gp[l].size());
        lp[l] = gp[l] - up;
    }
    return lp;
}

cv::Mat FusionDehazer::pyramidReconstruct(const std::vector<cv::Mat>& pyr) {
    int L = static_cast<int>(pyr.size()) - 1;
    cv::Mat result = pyr[L].clone();
    for (int l = L - 1; l >= 0; --l) {
        cv::Mat up;
        cv::pyrUp(result, up, pyr[l].size());
        result = up + pyr[l];
    }
    return result;
}
