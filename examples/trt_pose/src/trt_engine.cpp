#include "trt_engine.h"

#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

namespace {

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "trt: %s\n", msg);
    }
};

TrtLogger g_logger;

size_t dims_volume(const nvinfer1::Dims& d) {
    if (d.nbDims <= 0) return 0;
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= (size_t)d.d[i];
    return v;
}

size_t dtype_size(nvinfer1::DataType t) {
    return t == nvinfer1::DataType::kHALF ? 2 : 4;
}

}  // namespace

TrtEngine::TrtEngine(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read engine file: " + path);
    std::streamsize size = f.tellg();
    f.seekg(0);
    std::vector<char> data((size_t)size);
    if (!f.read(data.data(), size)) throw std::runtime_error("cannot read engine file: " + path);

    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(g_logger);
    if (!runtime) throw std::runtime_error("createInferRuntime failed");
    engine_ = runtime->deserializeCudaEngine(data.data(), (size_t)size);
    delete runtime;  // virtual dtor in TRT >= 8.5; destroy() is deprecated
    if (!engine_)
        throw std::runtime_error("failed to deserialize engine: " + path +
                                 " (engine files are bound to the GPU / TensorRT version that "
                                 "built them — rebuild with scripts/export.py --trt on this machine)");
    ctx_ = engine_->createExecutionContext();
    if (!ctx_) throw std::runtime_error("createExecutionContext failed");
    if (cudaStreamCreate(&stream_) != cudaSuccess)
        throw std::runtime_error("cudaStreamCreate failed");

    int n = engine_->getNbIOTensors();
    int n_inputs = 0, n_outputs = 0;
    for (int i = 0; i < n; ++i) {
        Binding b;
        b.name = engine_->getIOTensorName(i);
        b.is_input = engine_->getTensorIOMode(b.name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
        b.dims = engine_->getTensorShape(b.name.c_str());
        b.dtype = engine_->getTensorDataType(b.name.c_str());
        for (int d = 0; d < b.dims.nbDims; ++d)
            if (b.dims.d[d] < 0)
                throw std::runtime_error(
                    "dynamic shapes are not supported — build the engine from a fixed-shape "
                    "onnx (export without --dynamic)");
        b.nbytes = dims_volume(b.dims) * dtype_size(b.dtype);
        if (b.is_input) {
            ++n_inputs;
            if (b.dims.nbDims != 4) throw std::runtime_error("expected a 4D input (1,3,H,W)");
            in_h = b.dims.d[2];
            in_w = b.dims.d[3];
        } else {
            ++n_outputs;
        }
        if (cudaMalloc(&b.dev, b.nbytes) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed for binding " + b.name);
        b.host.resize(b.nbytes);
        bindings_.push_back(std::move(b));
    }
    if (n_inputs != 1 || n_outputs != 1)
        throw std::runtime_error("expected exactly 1 input and 1 output, got " +
                                 std::to_string(n_inputs) + " / " + std::to_string(n_outputs));

    // pose engines carry kpt_shape in the sidecar JSON written by scripts/export.py
    std::ifstream side(path + ".json");
    if (side) {
        std::stringstream ss;
        ss << side.rdbuf();
        std::string text = ss.str();
        if (text.find("kpt_shape") != std::string::npos &&
            !parse_kpt_shape(text, kpt_k, kpt_d))
            throw std::runtime_error("failed to parse kpt_shape from " + path + ".json");
    }
}

TrtEngine::~TrtEngine() {
    for (auto& b : bindings_)
        if (b.dev) cudaFree(b.dev);
    if (stream_) cudaStreamDestroy(stream_);
    delete ctx_;  // virtual dtor in TRT >= 8.5; destroy() is deprecated
    delete engine_;
}

std::vector<cv::Mat> TrtEngine::run(const cv::Mat& x) {
    // locate the single input and output
    Binding* input = nullptr;
    Binding* out0 = nullptr;
    for (auto& b : bindings_) {
        if (b.is_input) input = &b;
        else out0 = &b;
    }
    if (!input || !out0) throw std::runtime_error("engine I/O layout not recognized");

    // H2D: pack to half on the host when the engine input tensor is fp16
    if (input->dtype == nvinfer1::DataType::kHALF) {
        size_t n = 3 * (size_t)in_h * in_w;
        half_buf_.resize(n);
        const float* p = x.ptr<float>(0);
        for (size_t i = 0; i < n; ++i) half_buf_[i] = fp32_to_fp16_bits(p[i]);
        if (cudaMemcpy(input->dev, half_buf_.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy H2D failed");
    } else {
        if (cudaMemcpy(input->dev, x.ptr<float>(0), input->nbytes, cudaMemcpyHostToDevice) !=
            cudaSuccess)
            throw std::runtime_error("cudaMemcpy H2D failed");
    }

    // Tensor API (TRT >= 8.5): bind device pointers by name, enqueue on a
    // dedicated stream (the default stream triggers per-run sync warnings),
    // then wait for completion before the D2H copies.
    for (auto& b : bindings_)
        if (!ctx_->setTensorAddress(b.name.c_str(), b.dev))
            throw std::runtime_error("setTensorAddress failed for " + b.name);
    if (!ctx_->enqueueV3(stream_)) throw std::runtime_error("enqueueV3 failed");
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        throw std::runtime_error("cudaStreamSynchronize failed");

    // D2H: non-fp32 outputs are converted to fp32 on the host
    auto fetch = [&](Binding& b) -> cv::Mat {
        if (cudaMemcpy(b.host.data(), b.dev, b.nbytes, cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy D2H failed");
        if (b.dtype == nvinfer1::DataType::kHALF) {
            size_t n = b.nbytes / 2;
            cv::Mat f(1, (int)n, CV_32F);
            const uint16_t* h = (const uint16_t*)b.host.data();
            for (size_t i = 0; i < n; ++i) f.at<float>(0, (int)i) = fp16_bits_to_fp32(h[i]);
            return f;
        }
        cv::Mat f(1, (int)(b.nbytes / 4), CV_32F, b.host.data());
        return f.clone();
    };

    cv::Mat o0 = fetch(*out0);
    // rebuild in the graph layout: (M, 6+nk)
    cv::Mat det = cv::Mat((int)out0->dims.d[1], (int)out0->dims.d[2], CV_32F);
    for (int i = 0; i < det.rows; ++i)
        std::memcpy(det.ptr<float>(i), o0.ptr<float>(0) + (size_t)i * det.cols,
                    (size_t)det.cols * sizeof(float));

    std::vector<cv::Mat> result;
    result.push_back(det);
    return result;
}


// video / stream / camera path: per-frame inference with the same pipeline as the
// image path; frames go to <stem>_out.<mp4|avi> (size and fps from the first frame).
// Mirrors scripts/infer.py --video.
static int run_video(const Args& args) {
    try {
        cv::VideoCapture cap;
        if (is_all_digits(args.image)) {
            if (!cap.open(parse_int(args.image))) {
                std::fprintf(stderr, "error: cannot open camera %s\n", args.image.c_str());
                return 1;
            }
        } else if (!cap.open(args.image)) {
            std::fprintf(stderr, "error: cannot open video source: %s\n", args.image.c_str());
            return 1;
        }

        TrtEngine eng(args.model);
        if (args.imgsz != -1 && args.imgsz != eng.in_h) {
            std::fprintf(stderr,
                         "error: TRT engine is fixed at %lldpx — --imgsz %d conflicts "
                         "(rebuild the engine for that size)\n",
                         (long long)eng.in_h, args.imgsz);
            return 1;
        }
        int kpt_k = eng.kpt_k, kpt_d = eng.kpt_d;  // pose: metadata, overridable via CLI
        if (!args.kpt_shape.empty() && !parse_kpt_shape_cli(args.kpt_shape, kpt_k, kpt_d)) {
            std::fprintf(stderr, "error: invalid --kpt-shape (expected K,D): %s\n",
                         args.kpt_shape.c_str());
            return 1;
        }
        if (kpt_k <= 0) {
            std::fprintf(stderr, "error: no kpt_shape in the graph metadata — "
                                 "pass --kpt-shape K,D\n");
            return 1;
        }
        int nk = kpt_k * kpt_d;
        // 3 dummy forwards so timed numbers are steady-state
        int sizes[3] = {3, (int)eng.in_h, (int)eng.in_w};
        cv::Mat zero = cv::Mat::zeros(3, sizes, CV_32F);
        for (int i = 0; i < 3; ++i) eng.run(zero);
        {
            auto probe = eng.run(zero);
            if (probe[0].cols != 6 + nk) {
                std::fprintf(stderr,
                             "error: output0 width %d does not match kpt_shape %dx%d (%d)\n",
                             probe[0].cols, kpt_k, kpt_d, nk);
                return 1;
            }
        }

        std::vector<std::string> names =
            args.names_file.empty()
                ? std::vector<std::string>(COCO_NAMES, COCO_NAMES + 80)
                : load_names(args.names_file);

        // read the first frame before opening the writer: capture properties may
        // still be 0 before the first read (scripts/infer.py --video contract)
        cv::Mat frame;
        if (!cap.read(frame) || frame.empty()) {
            std::fprintf(stderr, "error: no frames to read from %s\n", args.image.c_str());
            return 1;
        }
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (!(fps > 0.0 && fps < 240.0)) fps = 30.0;
        std::string out_path = args.out.empty() ? default_video_out_path(args.image) : args.out;
        std::string ext = std::filesystem::path(out_path).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        int fourcc = (ext == ".avi" || ext == ".mjpg")
                         ? cv::VideoWriter::fourcc('M', 'J', 'P', 'G')
                         : cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        cv::VideoWriter writer(out_path, fourcc, fps, {frame.cols, frame.rows});
        if (!writer.isOpened()) {
            std::fprintf(stderr,
                         "error: cannot open video writer: %s (hint: try an .avi output)\n",
                         out_path.c_str());
            return 1;
        }

        double pre_sum = 0.0, inf_sum = 0.0, post_sum = 0.0;
        int frame_idx = 0;
        while (args.max_frames <= 0 || frame_idx < args.max_frames) {
            if (frame_idx > 0 && (!cap.read(frame) || frame.empty())) break;
            Timer t_pre;
            Letterbox lb;
            cv::Mat x = preprocess(frame, (int)eng.in_h, &lb);
            double pre_ms = t_pre.ms();
            Timer t_inf;
            auto outs = eng.run(x);
            double inf_ms = t_inf.ms();
            Timer t_post;
            Detections dets = postprocess_detect(outs[0], args.conf, lb, frame.rows, frame.cols,
                                             nk, kpt_d);
            double post_ms = t_post.ms();
            pre_sum += pre_ms;
            inf_sum += inf_ms;
            post_sum += post_ms;
            cv::Mat out = draw_detections(frame, dets, names, kpt_d);
            writer.write(out);
            std::printf("frame %d: %dx%d %s, %.1fms\n", frame_idx + 1, frame.cols, frame.rows,
                        counts_line(dets, names).c_str(), pre_ms + inf_ms + post_ms);
            ++frame_idx;
        }
        cap.release();
        writer.release();
        if (frame_idx == 0) {
            std::fprintf(stderr, "warning: no frames processed\n");
            return 1;
        }
        std::printf("Speed: %.1fms preprocess, %.1fms inference, %.1fms postprocess per image "
                    "at shape (1, 3, %lld, %lld)\n",
                    pre_sum / frame_idx, inf_sum / frame_idx, post_sum / frame_idx,
                    (long long)eng.in_h, (long long)eng.in_w);
        std::printf("Video (%d frames) -> %s\n", frame_idx, out_path.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

int run_inference(const Args& args) {
    if (!is_image_path(args.image)) return run_video(args);  // video / stream / camera
    try {
        cv::Mat image = cv::imread(args.image, cv::IMREAD_COLOR);
        if (image.empty()) {
            std::fprintf(stderr, "error: cannot read image: %s\n", args.image.c_str());
            return 1;
        }
        Timer t_all;

        TrtEngine eng(args.model);
        if (args.imgsz != -1 && args.imgsz != eng.in_h) {
            std::fprintf(stderr,
                         "error: TRT engine is fixed at %lldpx — --imgsz %d conflicts "
                         "(rebuild the engine for that size)\n",
                         (long long)eng.in_h, args.imgsz);
            return 1;
        }

        // 3 dummy forwards so timed numbers are steady-state
        int sizes[3] = {3, (int)eng.in_h, (int)eng.in_w};
        cv::Mat zero = cv::Mat::zeros(3, sizes, CV_32F);
        for (int i = 0; i < 3; ++i) eng.run(zero);

        Timer t_pre;
        Letterbox lb;
        cv::Mat x = preprocess(image, (int)eng.in_h, &lb);
        double pre_ms = t_pre.ms();

        Timer t_inf;
        auto outs = eng.run(x);
        double inf_ms = t_inf.ms();

        Timer t_post;
        int kpt_k = eng.kpt_k, kpt_d = eng.kpt_d;  // pose: sidecar JSON, overridable via CLI
        if (!args.kpt_shape.empty() && !parse_kpt_shape_cli(args.kpt_shape, kpt_k, kpt_d)) {
            std::fprintf(stderr, "error: invalid --kpt-shape (expected K,D): %s\n",
                         args.kpt_shape.c_str());
            return 1;
        }
        if (kpt_k <= 0) {
            std::fprintf(stderr,
                         "error: no kpt_shape in the engine sidecar JSON — "
                         "pass --kpt-shape K,D\n");
            return 1;
        }
        int nk = kpt_k * kpt_d;
        if (outs[0].cols != 6 + nk) {
            std::fprintf(stderr,
                         "error: output0 width %d does not match kpt_shape %dx%d (%d)\n",
                         outs[0].cols, kpt_k, kpt_d, nk);
            return 1;
        }
        Detections dets = postprocess_detect(outs[0], args.conf, lb, image.rows, image.cols,
                                             nk, kpt_d);
        double post_ms = t_post.ms();

        std::vector<std::string> names =
            args.names_file.empty()
                ? std::vector<std::string>(COCO_NAMES, COCO_NAMES + 80)
                : load_names(args.names_file);
        cv::Mat out = draw_detections(image, dets, names, kpt_d);
        std::string out_path = args.out.empty() ? default_out_path(args.image) : args.out;
        if (!cv::imwrite(out_path, out)) {
            std::fprintf(stderr, "error: cannot write: %s\n", out_path.c_str());
            return 1;
        }

        for (const auto& d : dets.boxes)
            std::printf("  - %s %.2f [x1=%.1f y1=%.1f x2=%.1f y2=%.1f]\n",
                        name_for(names, d.cls).c_str(), d.score, d.x1, d.y1, d.x2, d.y2);
        std::string counts = counts_line(dets, names);
        std::printf("image 1/1 %s: %dx%d %s, %.1fms\n", args.image.c_str(), image.cols,
                    image.rows, counts.empty() ? "no detections" : counts.c_str(), t_all.ms());
        std::printf("Speed: %.1fms preprocess, %.1fms inference, %.1fms postprocess per image "
                    "at shape (1, 3, %lld, %lld)\n",
                    pre_ms, inf_ms, post_ms, (long long)eng.in_h, (long long)eng.in_w);
        std::printf("Saved: %s\n", out_path.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
