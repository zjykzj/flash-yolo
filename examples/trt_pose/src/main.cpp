// trt_det — C++ TensorRT inference for Flash-YOLO / YOLO26 detection models.
// Loads the engine produced by `scripts/export.py --trt` (E2E export): a single
// "images" input (1,3,H,W) and a single "output0" (1,M,6) = [x1,y1,x2,y2,conf,cls].
#include "trt_engine.h"

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    if (!args.ok) {
        std::fprintf(stderr, "%s\n", args.err.c_str());
        return 2;
    }
    return run_inference(args);
}
