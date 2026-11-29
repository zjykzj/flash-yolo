// test_common — unit tests for the vendored pre/post-processing (common.h).
// No model, no onnxruntime, no GPU: links OpenCV only. Run via CTest (unit_common).
#include "common.h"
#include "fp16.h"

#include <cmath>

static int g_fail = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

static void check_near(float a, float b, float eps, const char* what) {
    if (std::fabs(a - b) > eps) {
        std::printf("FAIL %s: %.6f vs %.6f\n", what, a, b);
        ++g_fail;
    }
}

static void test_round_half_even() {
    CHECK(round_half_even(2.5) == 2);
    CHECK(round_half_even(3.5) == 4);
    CHECK(round_half_even(0.5) == 0);
    CHECK(round_half_even(1.5) == 2);
    CHECK(round_half_even(4.5) == 4);
    CHECK(round_half_even(5.5) == 6);
    CHECK(round_half_even(-0.5) == 0);
    CHECK(round_half_even(-1.5) == -2);
    CHECK(round_half_even(-2.5) == -2);
    CHECK(round_half_even(12.9) == 13);
    CHECK(round_half_even(139.9) == 140);
    CHECK(round_half_even(13.0) == 13);
    CHECK(round_half_even(-0.1) == 0);
}

static void test_letterbox_geometry() {
    // 810x1080 @640: r = 640/1080, new = 480x640, pad_h = 160, top = 80, left = 0
    {
        cv::Mat img = cv::Mat::zeros(810, 1080, CV_8UC3);
        Letterbox lb = letterbox(img, 640);
        CHECK(lb.new_h == 480 && lb.new_w == 640);
        CHECK(lb.top == 80 && lb.left == 0);
        check_near(lb.ratio, 640.0f / 1080.0f, 1e-6f, "ratio 810x1080");
        CHECK(lb.img.rows == 640 && lb.img.cols == 640);
    }
    // 720x1280 @640: new = 360x640, top = 140
    {
        cv::Mat img = cv::Mat::zeros(720, 1280, CV_8UC3);
        Letterbox lb = letterbox(img, 640);
        CHECK(lb.new_h == 360 && lb.new_w == 640);
        CHECK(lb.top == 140 && lb.left == 0);
    }
    // 1280x1280 @640: identity geometry, top = round(-0.1) = 0
    {
        cv::Mat img = cv::Mat::zeros(1280, 1280, CV_8UC3);
        Letterbox lb = letterbox(img, 640);
        CHECK(lb.new_h == 640 && lb.new_w == 640);
        CHECK(lb.top == 0 && lb.left == 0);
        check_near(lb.ratio, 0.5f, 1e-6f, "ratio 1280x1280");
    }
    // 640x640 @640: identity
    {
        cv::Mat img = cv::Mat::zeros(640, 640, CV_8UC3);
        Letterbox lb = letterbox(img, 640);
        CHECK(lb.new_h == 640 && lb.new_w == 640 && lb.top == 0 && lb.left == 0);
        check_near(lb.ratio, 1.0f, 1e-6f, "ratio 640x640");
    }
    // border pixels are gray 114, resized content preserved (identity resize)
    {
        cv::Mat img = cv::Mat::zeros(640, 640, CV_8UC3);
        img.at<cv::Vec3b>(320, 320) = cv::Vec3b(10, 20, 30);
        Letterbox lb = letterbox(img, 640);
        CHECK(lb.img.at<cv::Vec3b>(320, 320) == cv::Vec3b(10, 20, 30));
    }
    // padded case (320x640 @640: top pad only, left = 0): border at (0,0), content shifted
    {
        cv::Mat img = cv::Mat::zeros(320, 640, CV_8UC3);
        img.at<cv::Vec3b>(0, 0) = cv::Vec3b(10, 20, 30);
        Letterbox lb = letterbox(img, 640);
        CHECK(lb.top == 160 && lb.left == 0);
        CHECK(lb.img.at<cv::Vec3b>(0, 0) == cv::Vec3b(114, 114, 114));
        CHECK(lb.img.at<cv::Vec3b>(160, 0) == cv::Vec3b(10, 20, 30));
    }
}

static void test_preprocess() {
    cv::Mat img = cv::Mat::zeros(320, 640, CV_8UC3);  // width already 640 -> top pad only
    img.at<cv::Vec3b>(0, 0) = cv::Vec3b(0, 0, 255);   // BGR red -> R plane 1.0
    Letterbox lb;
    cv::Mat x = preprocess(img, 640, &lb);
    CHECK(x.dims == 3 && x.size[0] == 3 && x.size[1] == 640 && x.size[2] == 640);
    CHECK(x.type() == CV_32F);
    CHECK(lb.left == 0 && lb.top == 160);
    check_near(x.ptr<float>(0)[160 * 640 + 0], 1.0f, 1e-6f, "R channel");  // BGR->RGB flip
    check_near(x.ptr<float>(2)[160 * 640 + 0], 0.0f, 1e-6f, "B channel");
    check_near(x.ptr<float>(0)[0], 114.0f / 255.0f, 1e-3f, "pad region R");  // top pad gray
    check_near(x.ptr<float>(1)[0], 114.0f / 255.0f, 1e-3f, "pad region G");
}

static void test_scale_boxes() {
    Letterbox lb;
    lb.ratio = 0.5f;
    lb.top = 0;
    lb.left = 0;
    std::vector<Detection> boxes{{400, 200, 500, 300, 0.9f, 0}};
    scale_boxes(boxes, lb, 1080, 1080);
    CHECK(boxes[0].x1 == 800.0f && boxes[0].y1 == 400.0f);
    CHECK(boxes[0].x2 == 1000.0f && boxes[0].y2 == 600.0f);
    // pad offset, no clip (large ori)
    lb.top = 20;
    lb.left = 10;
    boxes = {{400, 200, 500, 300, 0.9f, 0}};
    scale_boxes(boxes, lb, 2000, 2000);
    CHECK(boxes[0].x1 == 780.0f && boxes[0].y1 == 360.0f);
    CHECK(boxes[0].x2 == 980.0f && boxes[0].y2 == 560.0f);
    // clip to [0, ori_w] x [0, ori_h] (Python clip(0, ori_w))
    boxes = {{-5, -5, 10, 10, 0.9f, 1}, {700, 700, 900, 900, 0.9f, 2}};
    scale_boxes(boxes, lb, 640, 640);
    CHECK(boxes[0].x1 == 0.0f && boxes[0].y1 == 0.0f && boxes[0].x2 == 0.0f && boxes[0].y2 == 0.0f);
    CHECK(boxes[1].x1 == 640.0f && boxes[1].y1 == 640.0f);
    // float coords stay unrounded
    lb.top = 0;
    lb.left = 0;
    lb.ratio = 0.33333334f;
    boxes = {{100, 100, 200, 200, 0.9f, 0}};
    scale_boxes(boxes, lb, 1000, 1000);
    CHECK(std::fabs(boxes[0].x1 - 300.0f) < 0.01f);
}

static void test_e2e_filter() {
    Letterbox lb;
    lb.ratio = 1.0f;
    cv::Mat out0(3, 6, CV_32F);
    float* r0 = out0.ptr<float>(0);  // score 0.9 -> kept
    float* r1 = out0.ptr<float>(1);  // score 0.25 -> dropped (strictly greater)
    float* r2 = out0.ptr<float>(2);  // score 0.8 -> kept, order preserved
    for (int c = 0; c < 6; ++c) { r0[c] = 10.0f; r1[c] = 10.0f; r2[c] = 10.0f; }
    r0[4] = 0.9f; r0[5] = 0.0f;
    r1[4] = 0.25f; r1[5] = 1.0f;
    r2[4] = 0.8f; r2[5] = 2.0f;
    Detections dets = postprocess_detect(out0, 0.25f, lb, 1000, 1000);
    CHECK(dets.boxes.size() == 2);
    CHECK(dets.boxes[0].score == 0.9f && dets.boxes[0].cls == 0);
    CHECK(dets.boxes[1].score == 0.8f && dets.boxes[1].cls == 2);
}

static void test_palette() {
    CHECK(PALETTE[0][0] == 255 && PALETTE[0][1] == 128 && PALETTE[0][2] == 0);
    CHECK(PALETTE[1][0] == 255 && PALETTE[1][1] == 153 && PALETTE[1][2] == 51);
    CHECK(PALETTE[2][0] == 255 && PALETTE[2][1] == 178 && PALETTE[2][2] == 102);
    CHECK(PALETTE[76 % 76][0] == PALETTE[0][0]);  // cid % 76 wrap
}

static void test_draw_box_label() {
    cv::Mat img = cv::Mat::zeros(300, 300, CV_8UC3);
    Detections dets;
    dets.boxes.push_back(Detection{10.9f, 20.9f, 100.9f, 200.9f, 0.5f, 0});
    std::vector<std::string> names(COCO_NAMES, COCO_NAMES + 80);
    cv::Mat out = draw_detections(img, dets, names);
    cv::Vec3b c(PALETTE[0][0], PALETTE[0][1], PALETTE[0][2]);
    CHECK(out.at<cv::Vec3b>(20, 10) == c);  // int() truncation -> rect at (10,20)-(100,200)
    CHECK(out.at<cv::Vec3b>(20, 101) == c);  // thickness 2 border
    // label bg clipped at image top for y1 = 2: pixel (0, 10) colored, no crash
    Detections dets2;
    dets2.boxes.push_back(Detection{10.0f, 2.0f, 100.0f, 100.0f, 0.5f, 1});
    cv::Mat out2 = draw_detections(img, dets2, names);
    cv::Vec3b c1(PALETTE[1][0], PALETTE[1][1], PALETTE[1][2]);
    CHECK(out2.at<cv::Vec3b>(0, 10) == c1);
}

// --- fp16 bit conversion (fp16.h, no GPU needed) -----------------------------

static void test_fp16_bits() {
    CHECK(fp32_to_fp16_bits(1.0f) == 0x3C00);
    CHECK(fp32_to_fp16_bits(0.5f) == 0x3800);
    CHECK(fp32_to_fp16_bits(2.0f) == 0x4000);
    CHECK(fp32_to_fp16_bits(65504.0f) == 0x7BFF);  // half max
    CHECK(fp32_to_fp16_bits(-1.0f) == 0xBC00);
    CHECK((fp32_to_fp16_bits(1.0f / 0.0f) & 0x7FFF) == 0x7C00);        // inf
    CHECK((fp32_to_fp16_bits(0.0f / 0.0f) & 0x7C00) == 0x7C00);        // nan (exp bits all 1s)
    // round-to-nearest-even ties: halfway between two halves rounds to the even mantissa
    CHECK(fp32_to_fp16_bits(1.50048828125f) == 0x3E00);  // tie -> even (0x300)
    CHECK(fp32_to_fp16_bits(1.50146484375f) == 0x3E02);  // tie -> even (0x302)
    // round-trip within half precision
    const float vals[] = {0.0f, 0.5f, 1.0f, 3.14159f, 100.25f, 0.001f, 65504.0f};
    for (float v : vals) {
        float back = fp16_bits_to_fp32(fp32_to_fp16_bits(v));
        float tol = std::fabs(v) * 0.001f + 1e-6f;
        if (std::fabs(back - v) > tol) {
            std::printf("FAIL round-trip %.6f -> %.6f\n", v, back);
            ++g_fail;
        }
    }
    CHECK(fp16_bits_to_fp32(0x3C00) == 1.0f);
    CHECK(fp16_bits_to_fp32(0x0001) == 5.960464477539063e-08f);  // half min subnormal
}


// --- video dispatch helpers ------------------------------------------------

static void test_video_dispatch() {
    CHECK(is_all_digits("0"));
    CHECK(is_all_digits("12"));
    CHECK(!is_all_digits(""));
    CHECK(!is_all_digits("a.mp4"));
    CHECK(is_image_path("traffic.jpg"));
    CHECK(is_image_path("traffic.JPG"));  // case-insensitive
    CHECK(!is_image_path("traffic.mp4"));
    CHECK(!is_image_path("rtsp://cam/stream"));
    CHECK(!is_image_path("0"));
    CHECK(default_video_out_path("/a/b/traffic.mp4") == "/a/b/traffic_out.mp4");
    CHECK(default_video_out_path("/a/b/traffic.avi") == "/a/b/traffic_out.avi");
    CHECK(default_video_out_path("/a/b/traffic.mjpg") == "/a/b/traffic_out.avi");
    CHECK(default_video_out_path("rtsp://cam/stream") == "stream_out.mp4");
}

int main() {
    test_video_dispatch();
    test_round_half_even();
    test_letterbox_geometry();
    test_preprocess();
    test_scale_boxes();
    test_e2e_filter();
    test_palette();
    test_fp16_bits();
    test_draw_box_label();
    test_fp16_bits();
    if (g_fail) {
        std::printf("%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
