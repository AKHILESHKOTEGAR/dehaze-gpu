#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <string>
#include <filesystem>
#include <chrono>
#include <iomanip>

#include "dehazer.hpp"
#include "fusion.hpp"
#include "metrics.hpp"

namespace fs = std::filesystem;

// ── CLI usage ─────────────────────────────────────────────────────────────────

static void usage(const char* prog) {
    std::cout <<
        "Usage: " << prog << " [options]\n"
        "\n"
        "  -i <path>        Input image or video file (or 'cam' for webcam)\n"
        "  -o <path>        Output path (image or video)\n"
        "  -g <path>        Ground truth image (for PSNR/SSIM)\n"
        "  -b <backend>     Backend: cpu | cuda | opencl | auto  (default: auto)\n"
        "  -m <method>      Method:  dcp | fusion | both         (default: dcp)\n"
        "  --omega <f>      DCP omega [0,1]  (default: 0.95)\n"
        "  --patch <n>      Dark channel patch size (default: 15)\n"
        "  --t-min <f>      Transmission floor (default: 0.1)\n"
        "  --gf-r <n>       Guided filter radius (default: 40)\n"
        "  --no-clahe       Disable CLAHE post-processing\n"
        "  --show           Display side-by-side comparison window\n"
        "  --save-trans     Save transmission map alongside result\n"
        "  --batch <dir>    Dehaze all images in directory\n"
        "  --benchmark <n>  Repeat n times and report avg timing\n"
        "\n";
}

// ── Helpers ───────────────────────────────────────────────────────────────────

static Backend parseBackend(const std::string& s) {
    if (s == "cpu")    return Backend::CPU;
    if (s == "cuda")   return Backend::CUDA;
    if (s == "opencl") return Backend::OPENCL;
    return Backend::AUTO;
}

static void printMetrics(const Metrics& m, bool have_gt) {
    std::cout << std::fixed << std::setprecision(4);
    if (have_gt) {
        std::cout << "  PSNR : " << m.psnr << " dB\n";
        std::cout << "  SSIM : " << m.ssim << "\n";
    }
    std::cout << "  Fog  : " << m.fog_density << " (lower=better)\n";
    std::cout << "  Contr: " << m.contrast    << " (higher=better)\n";
}

static cv::Mat makeComparison(const cv::Mat& hazy, const cv::Mat& dehazed,
                               const std::string& right_label = "Dehazed") {
    cv::Mat h8, d8;
    if (hazy.depth() == CV_32F)   hazy.convertTo(h8, CV_8U, 255.0);    else h8 = hazy.clone();
    if (dehazed.depth() == CV_32F) dehazed.convertTo(d8, CV_8U, 255.0); else d8 = dehazed.clone();

    // Add label bar at top
    auto label = [](cv::Mat& img, const std::string& txt) {
        cv::copyMakeBorder(img, img, 30, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(30,30,30));
        cv::putText(img, txt, {10, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(220,220,220), 2, cv::LINE_AA);
    };
    label(h8, "Hazy Input");
    label(d8, right_label);

    cv::Mat side;
    cv::hconcat(h8, d8, side);
    return side;
}

// ── Process single image ──────────────────────────────────────────────────────

static void processImage(
    const cv::Mat& input,
    const std::string& output_path,
    const std::string& gt_path,
    Backend backend,
    const std::string& method,
    const DehazingConfig& cfg,
    bool show, bool save_trans, int benchmark_n
) {
    cv::Mat hazy_bgr = input;

    // ── DCP path ──────────────────────────────────────────────────────────────
    if (method == "dcp" || method == "both") {
        Dehazer dcp(cfg);

        // Warm up
        cv::Mat result = dcp.dehaze(hazy_bgr, backend);

        // Benchmark
        if (benchmark_n > 1) {
            double total = 0;
            for (int i = 0; i < benchmark_n; ++i) {
                result = dcp.dehaze(hazy_bgr, backend);
                total += dcp.lastMs();
            }
            std::cout << "[DCP / " << backendName(backend) << "] "
                      << "avg " << total / benchmark_n << " ms over "
                      << benchmark_n << " runs\n";
        } else {
            std::cout << "[DCP / " << backendName(backend) << "] "
                      << dcp.lastMs() << " ms";
            if (dcp.lastPeakMem() > 0)
                std::cout << "  peak GPU " << dcp.lastPeakMem() << " MB";
            std::cout << "\n";
        }

        cv::Mat gt;
        if (!gt_path.empty()) gt = cv::imread(gt_path);
        Metrics m = evaluate(result, gt);
        printMetrics(m, !gt.empty());

        if (!output_path.empty()) {
            cv::Mat out8;
            result.convertTo(out8, CV_8U, 255.0);
            cv::imwrite(output_path, out8);
            std::cout << "Saved: " << output_path << "\n";
        }

        if (show) {
            cv::Mat comp = makeComparison(hazy_bgr, result, "DCP Dehazed");
            cv::imshow("DehazGPU — DCP", comp);
        }
    }

    // ── Fusion path ───────────────────────────────────────────────────────────
    if (method == "fusion" || method == "both") {
        FusionDehazer fuse;
        auto t0 = std::chrono::high_resolution_clock::now();
        cv::Mat fused = fuse.dehaze(hazy_bgr);
        auto t1 = std::chrono::high_resolution_clock::now();
        float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        std::cout << "[Fusion / CPU] " << ms << " ms\n";

        Metrics fm = evaluate(fused);
        printMetrics(fm, false);

        if (!output_path.empty()) {
            fs::path p(output_path);
            std::string fuse_path = (p.parent_path() / (p.stem().string() + "_fusion" + p.extension().string())).string();
            cv::Mat out8;
            fused.convertTo(out8, CV_8U, 255.0);
            cv::imwrite(fuse_path, out8);
            std::cout << "Saved: " << fuse_path << "\n";
        }

        if (show) {
            cv::Mat comp = makeComparison(hazy_bgr, fused, "Fusion Dehazed");
            cv::imshow("DehazGPU — Fusion", comp);
        }
    }

    if (show) {
        std::cout << "Press any key to continue...\n";
        cv::waitKey(0);
    }
}

// ── Video / webcam loop ───────────────────────────────────────────────────────

static void processVideo(const std::string& src_path, const std::string& out_path,
                          Backend backend, const DehazingConfig& cfg, bool show) {
    cv::VideoCapture cap;
    bool is_cam = (src_path == "cam" || src_path == "0");
    if (is_cam) cap.open(0);
    else         cap.open(src_path);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open video: " << src_path << "\n";
        return;
    }

    int W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps < 1.0) fps = 30.0;

    cv::VideoWriter writer;
    if (!out_path.empty())
        writer.open(out_path, cv::VideoWriter::fourcc('M','J','P','G'), fps, {W, H});

    Dehazer dcp(cfg);
    cv::Mat frame;
    int frame_count = 0;
    double total_ms = 0;

    std::cout << "Processing video " << W << "x" << H << " @ " << fps << " fps\n";
    std::cout << "Press 'q' or ESC to stop\n";

    while (cap.read(frame)) {
        cv::Mat result = dcp.dehaze(frame, backend);
        total_ms += dcp.lastMs();
        ++frame_count;

        cv::Mat out8;
        result.convertTo(out8, CV_8U, 255.0);

        if (writer.isOpened()) writer.write(out8);

        if (show) {
            cv::Mat comp = makeComparison(frame, result, "DCP Dehazed");
            // Scale down for display
            if (comp.cols > 1600)
                cv::resize(comp, comp, {}, 1600.0/comp.cols, 1600.0/comp.cols);
            cv::putText(comp, cv::format("%.1f ms/frame", dcp.lastMs()),
                        {10, comp.rows - 10}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                        cv::Scalar(0,255,0), 2, cv::LINE_AA);
            cv::imshow("DehazGPU — Real-time", comp);
            int key = cv::waitKey(1);
            if (key == 'q' || key == 27) break;
        }
    }

    if (frame_count > 0)
        std::cout << "Avg: " << total_ms / frame_count << " ms/frame  ("
                  << 1000.0 * frame_count / total_ms << " FPS)\n";
}

// ── Batch processing ──────────────────────────────────────────────────────────

static void batchProcess(const std::string& dir_path, Backend backend,
                          const DehazingConfig& cfg) {
    std::vector<std::string> exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"};
    Dehazer dcp(cfg);
    int count = 0;
    double total_ms = 0;

    for (const auto& entry : fs::directory_iterator(dir_path)) {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (std::find(exts.begin(), exts.end(), ext) == exts.end()) continue;

        cv::Mat img = cv::imread(entry.path().string());
        if (img.empty()) continue;

        cv::Mat result = dcp.dehaze(img, backend);
        total_ms += dcp.lastMs();
        ++count;

        fs::path out = entry.path().parent_path() / "dehazed" / entry.path().filename();
        fs::create_directories(out.parent_path());
        cv::Mat out8;
        result.convertTo(out8, CV_8U, 255.0);
        cv::imwrite(out.string(), out8);
        std::cout << entry.path().filename() << " — " << dcp.lastMs() << " ms\n";
    }
    std::cout << "\nBatch done: " << count << " images, avg "
              << (count > 0 ? total_ms/count : 0) << " ms\n";
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 1; }

    std::string input_path, output_path, gt_path, batch_dir;
    std::string backend_str = "auto";
    std::string method      = "dcp";
    bool show = false, save_trans = false;
    int  benchmark_n = 1;
    DehazingConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i+1 < argc) ? argv[++i] : ""; };
        if      (a == "-i")          input_path   = next();
        else if (a == "-o")          output_path  = next();
        else if (a == "-g")          gt_path      = next();
        else if (a == "-b")          backend_str  = next();
        else if (a == "-m")          method       = next();
        else if (a == "--omega")     cfg.omega     = std::stof(next());
        else if (a == "--patch")     cfg.patch_size = std::stoi(next());
        else if (a == "--t-min")     cfg.t_min     = std::stof(next());
        else if (a == "--gf-r")      cfg.gf_radius = std::stoi(next());
        else if (a == "--no-clahe")  cfg.use_clahe = false;
        else if (a == "--show")      show = true;
        else if (a == "--save-trans") save_trans = true;
        else if (a == "--batch")     batch_dir = next();
        else if (a == "--benchmark") benchmark_n = std::stoi(next());
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    }

    // Print detected backends
    std::cout << "Backends available:";
    std::cout << " CPU";
    if (backendAvailable(Backend::CUDA))   std::cout << " CUDA";
    if (backendAvailable(Backend::OPENCL)) std::cout << " OpenCL";
    std::cout << "\n";

    Backend backend = parseBackend(backend_str);

    // ── Batch mode ────────────────────────────────────────────────────────────
    if (!batch_dir.empty()) {
        batchProcess(batch_dir, backend, cfg);
        return 0;
    }

    if (input_path.empty()) {
        std::cerr << "No input specified. Use -i <path> or --batch <dir>\n";
        return 1;
    }

    // ── Video / webcam ────────────────────────────────────────────────────────
    bool is_video = (input_path == "cam" || input_path == "0");
    if (!is_video) {
        std::string ext = fs::path(input_path).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        is_video = (ext == ".mp4" || ext == ".avi" || ext == ".mov" ||
                    ext == ".mkv" || ext == ".m4v");
    }

    if (is_video) {
        processVideo(input_path, output_path, backend, cfg, show || output_path.empty());
        return 0;
    }

    // ── Single image ──────────────────────────────────────────────────────────
    cv::Mat img = cv::imread(input_path);
    if (img.empty()) {
        std::cerr << "Cannot read image: " << input_path << "\n";
        return 1;
    }
    std::cout << "Input: " << input_path << "  " << img.cols << "x" << img.rows << "\n";

    processImage(img, output_path, gt_path, backend, method, cfg,
                 show, save_trans, benchmark_n);
    return 0;
}
