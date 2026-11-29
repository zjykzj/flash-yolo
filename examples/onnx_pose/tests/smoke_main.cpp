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
    // video-mode smoke: synthesize a tiny AVI and run the video path
    std::string vdir = std::string(outdir && *outdir ? outdir : ".");
    std::string vpath = vdir + "/smoke_in.avi";
    std::string vout = vdir + "/smoke_video_out.avi";
    {
        cv::VideoWriter w(vpath, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 10.0,
                          cv::Size(64, 64));
        if (!w.isOpened()) {
            std::printf("smoke video skipped: no MJPG writer in this OpenCV build\n");
            return 77;
        }
        for (int i = 0; i < 3; ++i) {
            cv::Mat f = cv::Mat::zeros(64, 64, CV_8UC3);
            cv::rectangle(f, {i * 10, 10}, {i * 10 + 20, 40}, cv::Scalar(255, 255, 255), -1);
            w.write(f);
        }
        w.release();
    }
    Args va;
    va.model = model;
    va.image = vpath;
    va.out = vout;
    va.conf = 0.25f;
    int rc2 = run_inference(va);
    if (rc2 != 0) return rc2;
    std::ifstream fv(vout, std::ios::binary | std::ios::ate);
    if (!fv || fv.tellg() <= 0) {
        std::fprintf(stderr, "smoke: output video missing/empty: %s\n", vout.c_str());
        return 1;
    }
    std::printf("smoke video ok: %s -> %s\n", vpath.c_str(), vout.c_str());
    std::printf("smoke ok: %s -> %s\n", a.image, a.out.c_str());
    return 0;
}
