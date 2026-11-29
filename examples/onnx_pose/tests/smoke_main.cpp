// smoke_main — env-gated integration smoke (CTest SKIP_RETURN_CODE 77).
// Set ONNX_POSE_TEST_MODEL + FLASH_YOLO_TEST_IMAGE to run the real binary path
// end-to-end; unset env vars skip the test. Self-contained mirror of the repo's
// FLASH_YOLO_TEST_IMAGE gating (no pytest involved).
#include "onnx_engine.h"

#include <cstdlib>
#include <fstream>

int main() {
    const char* model = std::getenv("ONNX_POSE_TEST_MODEL");
    const char* image = std::getenv("FLASH_YOLO_TEST_IMAGE");
    const char* outdir = std::getenv("SMOKE_OUT_DIR");
    if (!model || !*model || !image || !*image) {
        std::printf("smoke skipped: set ONNX_POSE_TEST_MODEL and FLASH_YOLO_TEST_IMAGE\n");
        return 77;
    }
    Args a;
    a.model = model;
    a.image = image;
    a.out = std::string(outdir && *outdir ? outdir : ".") + "/smoke_out.jpg";
    a.conf = 0.25f;
    int rc = run_inference(a);
    if (rc != 0) return rc;
    std::ifstream f(a.out, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) {
        std::fprintf(stderr, "smoke: output image missing/empty: %s\n", a.out.c_str());
        return 1;
    }
    std::printf("smoke ok: %s -> %s\n", a.image, a.out.c_str());
    return 0;
}
