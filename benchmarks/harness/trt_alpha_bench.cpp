// Benchmark harness for TensorRT-Alpha v2.0 (yolov11 detect).
//
// Runs the official TensorRT-Alpha model API (IModel::setBatch/preprocess/
// infer/postprocess/reset) on fixed images loaded once into host memory, so
// image decoding and disk I/O are excluded from the measured latency.
//
// This file only drives the public API; it does not modify the inference
// implementation under test.
//
// Usage:
//   trt_alpha_bench --engine <yolov11.engine> --manifest <images.txt>
//                   --iters 1000 --warmup 100 --out round.json
//                   [--dump detections.json] [--conf 0.25 --iou 0.7 --topk 300]
//
// Manifest format, one line per image (raw BGR HWC uint8, no header):
//   <path.bin> <width> <height>

#include "trt_alpha/core/batch.hpp"
#include "trt_alpha/core/batch_result.hpp"
#include "trt_alpha/core/buffer.hpp"
#include "trt_alpha/core/buffer_view.hpp"
#include "trt_alpha/core/data_type.hpp"
#include "trt_alpha/core/model.hpp"
#include "trt_alpha/core/model_config.hpp"
#include "trt_alpha/core/model_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    std::string engine;
    std::string manifest;
    std::string out;
    std::string dump;
    int iters = 1000;
    int warmup = 100;
    float conf = 0.25f;
    float iou = 0.7f;
    int topk = 300;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (a == "--engine") o.engine = next("--engine");
        else if (a == "--manifest") o.manifest = next("--manifest");
        else if (a == "--out") o.out = next("--out");
        else if (a == "--dump") o.dump = next("--dump");
        else if (a == "--iters") o.iters = std::stoi(next("--iters"));
        else if (a == "--warmup") o.warmup = std::stoi(next("--warmup"));
        else if (a == "--conf") o.conf = std::stof(next("--conf"));
        else if (a == "--iou") o.iou = std::stof(next("--iou"));
        else if (a == "--topk") o.topk = std::stoi(next("--topk"));
        else throw std::runtime_error("unknown option: " + a);
    }
    if (o.engine.empty() || o.manifest.empty()) throw std::runtime_error("--engine and --manifest are required");
    if (o.iters <= 0 || o.warmup < 0) throw std::runtime_error("invalid iters/warmup");
    return o;
}

struct HostImage {
    std::string name;
    int width = 0;
    int height = 0;
    std::shared_ptr<trt_alpha::core::Buffer> buffer;
};

std::vector<HostImage> loadManifest(const std::string& manifest) {
    std::ifstream in(manifest);
    if (!in) throw std::runtime_error("cannot open manifest: " + manifest);
    std::vector<HostImage> images;
    std::string path;
    int w = 0, h = 0;
    while (in >> path >> w >> h) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open image binary: " + path);
        const std::size_t expected = static_cast<std::size_t>(w) * h * 3;
        std::vector<std::uint8_t> bytes(expected);
        f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(expected));
        if (static_cast<std::size_t>(f.gcount()) != expected) throw std::runtime_error("short read: " + path);

        auto buf = trt_alpha::core::Buffer::createHost(w, h, 3, trt_alpha::core::DataType::UInt8);
        std::memcpy(buf->mutableData(), bytes.data(), expected);

        HostImage img;
        img.name = fs::path(path).stem().string();
        img.width = w;
        img.height = h;
        img.buffer = buf;
        images.push_back(std::move(img));
    }
    if (images.empty()) throw std::runtime_error("empty manifest: " + manifest);
    return images;
}

trt_alpha::core::Batch makeBatch(const HostImage& img) {
    trt_alpha::core::Batch b;
    b.sourceId = 0;
    b.firstFrameIndex = 0;
    b.buffer = img.buffer;
    b.validCount = 1;

    trt_alpha::core::BufferView v;
    v.data = img.buffer->data();
    v.width = img.width;
    v.height = img.height;
    v.stride = img.width * 3;
    v.channels = 3;
    v.dtype = trt_alpha::core::DataType::UInt8;
    v.space = trt_alpha::core::MemorySpace::Host;
    b.views.push_back(v);
    return b;
}

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stats {
    double mean = 0, sd = 0, min = 0, max = 0, p50 = 0, p90 = 0, p99 = 0;
};

Stats computeStats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / static_cast<double>(v.size());
    double acc = 0;
    for (double x : v) acc += (x - s.mean) * (x - s.mean);
    s.sd = v.size() > 1 ? std::sqrt(acc / static_cast<double>(v.size() - 1)) : 0.0;
    auto pct = [&](double p) {
        const std::size_t i = static_cast<std::size_t>(p * static_cast<double>(v.size() - 1));
        return v[i];
    };
    s.p50 = pct(0.50);
    s.p90 = pct(0.90);
    s.p99 = pct(0.99);
    return s;
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

void writeDump(const std::string& path, trt_alpha::IModel& model,
               const std::vector<HostImage>& images) {
    std::ostringstream js;
    js << "{\n  \"images\": [\n";
    for (std::size_t i = 0; i < images.size(); ++i) {
        model.setBatch(makeBatch(images[i]));
        model.preprocess();
        model.infer();
        model.postprocess();
        trt_alpha::core::BatchResult result;
        model.commitResult(result);
        model.reset();

        js << "    {\"image\": \"" << jsonEscape(images[i].name) << "\", \"detections\": [";
        bool first = true;
        for (const auto& det : result.detections) {
            for (const auto& d : det) {
                if (!first) js << ", ";
                first = false;
                js << std::fixed << std::setprecision(4)
                   << "{\"class_id\": " << d.label << ", \"score\": " << d.confidence
                   << ", \"x1\": " << d.left << ", \"y1\": " << d.top
                   << ", \"x2\": " << d.right << ", \"y2\": " << d.bottom << "}";
            }
        }
        js << "]}";
        if (i + 1 < images.size()) js << ",";
        js << "\n";
    }
    js << "  ]\n}\n";
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write dump: " + path);
    out << js.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse(argc, argv);
        const auto images = loadManifest(opt.manifest);

        trt_alpha::core::ModelConfig cfg;
        cfg.engine = opt.engine;
        cfg.batchSize = 1;
        cfg.dstH = 640;
        cfg.dstW = 640;
        cfg.extras["num_class"] = "80";
        cfg.extras["conf_thresh"] = std::to_string(opt.conf);
        cfg.extras["iou_thresh"] = std::to_string(opt.iou);
        cfg.extras["top_k"] = std::to_string(opt.topk);

        auto model = trt_alpha::ModelRegistry::instance().create("yolov11");
        model->init(cfg);

        if (!opt.dump.empty()) {
            writeDump(opt.dump, *model, images);
        }

        for (int i = 0; i < opt.warmup; ++i) {
            model->setBatch(makeBatch(images[static_cast<std::size_t>(i) % images.size()]));
            model->preprocess();
            model->infer();
            model->postprocess();
            model->reset();
        }

        std::vector<double> total;
        std::vector<double> stageSet, stagePre, stageInfer, stagePost;
        total.reserve(static_cast<std::size_t>(opt.iters));

        for (int i = 0; i < opt.iters; ++i) {
            const auto& img = images[static_cast<std::size_t>(i) % images.size()];
            const auto batch = makeBatch(img);

            const auto t0 = Clock::now();
            model->setBatch(batch);
            const auto t1 = Clock::now();
            model->preprocess();
            // preprocess() only enqueues; sync so its GPU time lands in this stage.
            cudaDeviceSynchronize();
            const auto t2 = Clock::now();
            model->infer();
            // infer() only enqueues; sync so the engine time lands in this stage.
            cudaDeviceSynchronize();
            const auto t3 = Clock::now();
            model->postprocess();
            const auto t4 = Clock::now();

            stageSet.push_back(ms(t0, t1));
            stagePre.push_back(ms(t1, t2));
            stageInfer.push_back(ms(t2, t3));
            stagePost.push_back(ms(t3, t4));
            total.push_back(ms(t0, t4));
            model->reset();
        }

        const Stats st = computeStats(total);
        const Stats sSet = computeStats(stageSet);
        const Stats sPre = computeStats(stagePre);
        const Stats sInf = computeStats(stageInfer);
        const Stats sPost = computeStats(stagePost);

        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n";
        js << "  \"scheme\": \"tensorrt-alpha\",\n";
        js << "  \"engine\": \"" << jsonEscape(fs::path(opt.engine).filename().string()) << "\",\n";
        js << "  \"iters\": " << opt.iters << ",\n";
        js << "  \"warmup\": " << opt.warmup << ",\n";
        js << "  \"conf\": " << opt.conf << ",\n";
        js << "  \"iou\": " << opt.iou << ",\n";
        js << "  \"mean_ms\": " << st.mean << ",\n";
        js << "  \"sd_ms\": " << st.sd << ",\n";
        js << "  \"min_ms\": " << st.min << ",\n";
        js << "  \"max_ms\": " << st.max << ",\n";
        js << "  \"p50_ms\": " << st.p50 << ",\n";
        js << "  \"p90_ms\": " << st.p90 << ",\n";
        js << "  \"p99_ms\": " << st.p99 << ",\n";
        js << "  \"qps\": " << (1000.0 / st.mean) << ",\n";
        js << "  \"stage_pre_ms\": " << (sSet.mean + sPre.mean) << ",\n";
        js << "  \"stage_infer_ms\": " << sInf.mean << ",\n";
        js << "  \"stage_post_ms\": " << sPost.mean << ",\n";
        js << "  \"stage_setbatch_ms\": " << sSet.mean << ",\n";
        js << "  \"stage_preprocess_ms\": " << sPre.mean << ",\n";
        js << "  \"latencies_ms\": [";
        for (std::size_t i = 0; i < total.size(); ++i) {
            if (i) js << ", ";
            js << total[i];
        }
        js << "]\n";
        js << "}\n";

        if (!opt.out.empty()) {
            std::ofstream out(opt.out);
            if (!out) throw std::runtime_error("cannot write: " + opt.out);
            out << js.str();
        }
        std::cout << js.str();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "trt_alpha_bench: " << e.what() << "\n";
        return 1;
    }
}
