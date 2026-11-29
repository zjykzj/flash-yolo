// onnx_engine.h — onnxruntime session wrapper + the shared single-image pipeline.
// Mirrors the Python OnnxEngine contract (utils/engines/onnx.py): input "images",
// outputs read from the graph (never hardcoded), CPU execution provider, fixed batch 1.
#pragma once

#include "common.h"

#include <onnxruntime_cxx_api.h>

#include <memory>

struct OnnxEngine {
    int64_t in_h = 0, in_w = 0;  // static graph input (1, 3, H, W)
    bool has_proto = false;      // seg graphs: second output is the mask prototype

    explicit OnnxEngine(const std::string& path);

    // x: (1, 3, H, W) CV_32F RGB in [0, 1]. Returns outputs in graph order, batch
    // stripped: output0 as (M, 6+nm) CV_32F, proto as (nm, mh, mw) CV_32F.
    std::vector<cv::Mat> run(const cv::Mat& x);

private:
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::MemoryInfo> mem_info_;
    std::string input_name_;
    std::vector<std::string> output_names_;
};

// Full single-image flow: read -> warmup -> preprocess -> forward -> postprocess
// (incl. mask decode when the graph has a proto output) -> draw -> save -> console
// summary. Returns the process exit code.
int run_inference(const Args& args);
