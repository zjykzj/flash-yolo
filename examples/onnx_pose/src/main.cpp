// onnx_det — C++ onnxruntime inference for Flash-YOLO / YOLO26 detection models.
// Consumes the E2E export of scripts/export.py: <model>.onnx with a single "images"
// input (1,3,H,W) and a single "output0" (1,M,6) = [x1,y1,x2,y2,conf,cls].
#include "onnx_engine.h"

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    if (!args.ok) {
        std::fprintf(stderr, "%s\n", args.err.c_str());
        return 2;
    }
    return run_inference(args);
}
