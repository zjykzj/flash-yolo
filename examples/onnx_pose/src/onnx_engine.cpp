#include "onnx_engine.h"

#include <cstdio>
#include <map>
#include <thread>

OnnxEngine::OnnxEngine(const std::string& path) {
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "onnx_example");
    Ort::SessionOptions opts;
    unsigned hw = std::thread::hardware_concurrency();
    opts.SetIntraOpNumThreads(std::min(16u, hw ? hw : 1u));
    opts.SetInterOpNumThreads(1);
    session_ = std::make_unique<Ort::Session>(*env_, path.c_str(), opts);
    mem_info_ = std::make_unique<Ort::MemoryInfo>(
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));

    Ort::AllocatorWithDefaultOptions alloc;
    auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() != 4 || in_shape[2] < 0 || in_shape[3] < 0)
        throw std::runtime_error("expected a fixed 4D input (1,3,H,W) — re-export without --dynamic");
    in_h = in_shape[2];
    in_w = in_shape[3];
    auto in_name = session_->GetInputNameAllocated(0, alloc);
    input_name_ = in_name.get();

    // pose graphs carry kpt_shape in the ONNX metadata_props (JSON [K, D])
    Ort::ModelMetadata md = session_->GetModelMetadata();
    auto keys = md.GetCustomMetadataMapKeysAllocated(alloc);
    bool has_kpt_key = false;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (std::string(keys[i].get()) != "kpt_shape") continue;
        has_kpt_key = true;
        auto val = md.LookupCustomMetadataMapAllocated("kpt_shape", alloc);
        if (!parse_kpt_shape(val.get(), kpt_k, kpt_d))
            throw std::runtime_error("failed to parse kpt_shape metadata: " +
                                     std::string(val.get()));
    }
    if (has_kpt_key && (kpt_k <= 0 || kpt_d <= 0))
        throw std::runtime_error("invalid kpt_shape metadata");

    for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
        auto name = session_->GetOutputNameAllocated(i, alloc);
        output_names_.push_back(name.get());
        auto shape = session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() == 4)
            throw std::runtime_error("expected a single (M, 6+nk) output");
    }
}

std::vector<cv::Mat> OnnxEngine::run(const cv::Mat& x) {
    std::array<int64_t, 4> shape{1, 3, in_h, in_w};
    Ort::Value in = Ort::Value::CreateTensor<float>(*mem_info_, (float*)x.ptr<float>(0),
                                                    3 * in_h * in_w, shape.data(), 4);
    const char* in_names[] = {input_name_.c_str()};
    std::vector<const char*> out_names;
    out_names.reserve(output_names_.size());
    for (const auto& n : output_names_) out_names.push_back(n.c_str());
    auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in, 1,
                              out_names.data(), out_names.size());
    std::vector<cv::Mat> result;
    result.reserve(outs.size());
    for (auto& v : outs) {
        auto dims = v.GetTensorTypeAndShapeInfo().GetShape();
        const float* p = v.GetTensorData<float>();
        if (dims.size() != 3)
            throw std::runtime_error("expected a single (M, 6+nk) output");
        result.push_back(cv::Mat((int)dims[1], (int)dims[2], CV_32F, (void*)p).clone());
    }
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

        OnnxEngine eng(args.model);
        if (args.imgsz != -1 && args.imgsz != eng.in_h) {
            std::fprintf(stderr,
                         "error: onnx graph is fixed at %lldpx — --imgsz %d conflicts "
                         "(re-export with --imgsz %d to use that size)\n",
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

        OnnxEngine eng(args.model);
        if (args.imgsz != -1 && args.imgsz != eng.in_h) {
            std::fprintf(stderr,
                         "error: onnx graph is fixed at %lldpx — --imgsz %d conflicts "
                         "(re-export with --imgsz %d to use that size)\n",
                         (long long)eng.in_h, args.imgsz, args.imgsz);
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
        int kpt_k = eng.kpt_k, kpt_d = eng.kpt_d;  // pose: metadata, overridable via CLI
        if (!args.kpt_shape.empty() && !parse_kpt_shape_cli(args.kpt_shape, kpt_k, kpt_d)) {
            std::fprintf(stderr, "error: invalid --kpt-shape (expected K,D): %s\n",
                         args.kpt_shape.c_str());
            return 1;
        }
        if (kpt_k <= 0) {
            std::fprintf(stderr,
                         "error: no kpt_shape in the graph metadata — pass --kpt-shape K,D\n");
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
        // per-class counts in first-seen order, infer.py style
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
