// trt_engine.h — TensorRT engine loader + the shared single-image pipeline.
// Mirrors the Python TRTEngine contract (utils/engines/trt.py): fixed-shape
// engines only, I/O names "images"/"output0"(/"output1"), input buffer dtype =
// engine tensor dtype (fp16 engines take half-precision input), E2E output0 is
// fp32 even in fp16 engines while the proto output is half — all non-fp32
// outputs are converted to fp32 after the D2H copy. Requires TRT >= 10 for the
// tensor API (tested with 11.4; the code also compiles against 8.6).
#pragma once

#include "common.h"
#include "fp16.h"

#include <cuda_runtime.h>
#include <NvInfer.h>

#include <memory>
#include <vector>

struct TrtEngine {
    int64_t in_h = 0, in_w = 0;  // static engine input (1, 3, H, W)
    bool has_proto = false;      // seg engines: second output is the mask prototype

    explicit TrtEngine(const std::string& path);
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    // x: (1, 3, H, W) CV_32F RGB in [0, 1] — converted to half on the host when
    // the engine input tensor is fp16. Returns outputs in engine order, batch
    // stripped: output0 as (M, 6+nm) CV_32F, proto as (nm, mh, mw) CV_32F.
    std::vector<cv::Mat> run(const cv::Mat& x);

private:
    struct Binding {
        std::string name;
        bool is_input = false;
        nvinfer1::Dims dims{};
        nvinfer1::DataType dtype = nvinfer1::DataType::kFLOAT;
        void* dev = nullptr;
        size_t nbytes = 0;
        std::vector<uint8_t> host;
    };

    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* ctx_ = nullptr;
    cudaStream_t stream_ = nullptr;  // dedicated stream (TRT recommends non-default)
    std::vector<Binding> bindings_;
    std::vector<uint16_t> half_buf_;  // reused across runs for fp16 inputs
};

// Full single-image flow (same 8 steps as the onnx examples, with the TRT
// engine): read -> warmup -> preprocess -> forward -> postprocess (incl. mask
// decode when the engine has a proto output) -> draw -> save -> console
// summary. Returns the process exit code.
int run_inference(const Args& args);
