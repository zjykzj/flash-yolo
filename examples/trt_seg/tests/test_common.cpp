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

static void test_mask_blend() {
    cv::Mat img(1, 1, CV_8UC3);
    img.at<cv::Vec3b>(0, 0) = cv::Vec3b(100, 100, 100);
    Detections dets;
    dets.boxes.push_back(Detection{0.0f, 0.0f, 1.0f, 1.0f, 0.9f, 0});
    dets.masks.push_back(cv::Mat(1, 1, CV_8UC1, cv::Scalar(255)));
    // blend_masks directly — draw_detections paints boxes/labels over the masks
    // (Python does the same), which would overwrite this pixel.
    cv::Mat out = img.clone();
    blend_masks(out, dets);
    // 0.5*100 + 0.5*color, numpy astype(uint8) truncation (not rounding)
    CHECK(out.at<cv::Vec3b>(0, 0) == cv::Vec3b(177, 114, 50));
}

// --- segmentation mask decode (decode_masks) ---------------------------------

// cv::INTER_LINEAR on floats == torch bilinear align_corners=False:
// src = (dst + 0.5) * scale - 0.5, negative clamped to 0 (for upsampling).
static void test_bilinear_upsample_equiv() {
    cv::Mat src(2, 2, CV_32F);
    src.at<float>(0, 0) = 0.0f;
    src.at<float>(0, 1) = 10.0f;
    src.at<float>(1, 0) = 10.0f;
    src.at<float>(1, 1) = 20.0f;
    cv::Mat up;
    cv::resize(src, up, cv::Size(4, 4), 0, 0, cv::INTER_LINEAR);
    // hand-computed 2D bilinear: src = (dst+0.5)*0.5 - 0.5, clamped at the borders
    const float expect[4][4] = {{0.0f, 2.5f, 7.5f, 10.0f},
                                {2.5f, 5.0f, 10.0f, 12.5f},
                                {7.5f, 10.0f, 15.0f, 17.5f},
                                {10.0f, 12.5f, 17.5f, 20.0f}};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            check_near(up.at<float>(r, c), expect[r][c], 1e-4f, "bilinear 2x2->4x4");
}

static Letterbox lb_identity(int h, int w) {
    Letterbox lb;
    lb.ratio = 1.0f;
    lb.top = 0;
    lb.left = 0;
    lb.new_h = h;
    lb.new_w = w;
    return lb;
}

static cv::Mat proto_3d(int nm, int mh, int mw) {
    int sizes[3] = {nm, mh, mw};
    return cv::Mat::zeros(3, sizes, CV_32F);
}

// gemm correctness + the two thresholds: logits = coeff @ proto (no sigmoid);
// >0 keeps the 0.5 rows (binarized to 255) and drops negative cells; >0.5 is then
// a no-op on identity scales — it matters only after interpolated downsampling.
static void test_decode_masks_gemm() {
    cv::Mat proto = proto_3d(2, 2, 2);
    for (int i = 0; i < 4; ++i) proto.ptr<float>(0)[i] = 1.0f;
    for (int i = 0; i < 4; ++i) proto.ptr<float>(1)[i] = 0.5f;
    proto.ptr<float>(1)[3] = -1.0f;
    cv::Mat coeffs(2, 2, CV_32F);
    coeffs.at<float>(0, 0) = 1.0f; coeffs.at<float>(0, 1) = 0.0f;
    coeffs.at<float>(1, 0) = 0.0f; coeffs.at<float>(1, 1) = 1.0f;
    cv::Mat boxes(2, 4, CV_32F);
    for (int k = 0; k < 2; ++k) {  // full-frame boxes
        boxes.at<float>(k, 0) = 0; boxes.at<float>(k, 1) = 0;
        boxes.at<float>(k, 2) = 2; boxes.at<float>(k, 3) = 2;
    }
    auto masks = decode_masks(coeffs, proto, boxes, lb_identity(2, 2), 2, 2, 2, 2);
    CHECK(masks.size() == 2);
    CHECK(cv::countNonZero(masks[0]) == 4);                       // all 1.0 -> 255
    CHECK(masks[1].at<uchar>(0, 0) == 1);                         // 0.5 -> >0 -> 1
    CHECK(masks[1].at<uchar>(1, 1) == 0);                         // -1.0 -> 0
}

// bilinear upsample + >0 threshold with hand-computed values: proto 2x2
// [[-1,-1],[-1,9]] -> 4x4 binary: row0 all 0; rows 1-3: 2 / 3 / 3 ones.
static void test_decode_masks_bilinear() {
    cv::Mat proto = proto_3d(1, 2, 2);
    for (int i = 0; i < 4; ++i) proto.ptr<float>(0)[i] = -1.0f;
    proto.ptr<float>(0)[3] = 9.0f;
    cv::Mat coeffs(1, 1, CV_32F);
    coeffs.at<float>(0, 0) = 1.0f;
    cv::Mat boxes(1, 4, CV_32F);
    boxes.at<float>(0, 0) = 0; boxes.at<float>(0, 1) = 0;
    boxes.at<float>(0, 2) = 4; boxes.at<float>(0, 3) = 4;
    auto masks = decode_masks(coeffs, proto, boxes, lb_identity(4, 4), 4, 4, 4, 4);
    CHECK(masks.size() == 1);
    CHECK(cv::countNonZero(masks[0].row(0)) == 0);  // src row 0 clamped -> -1 -> 0
    CHECK(cv::countNonZero(masks[0]) == 8);
}

// half-open crop: integer cols c with x1 <= c < x2 (float box coords).
static void test_decode_masks_crop() {
    cv::Mat proto = proto_3d(1, 1, 10);
    for (int i = 0; i < 10; ++i) proto.ptr<float>(0)[i] = 1.0f;
    cv::Mat coeffs(2, 1, CV_32F);
    coeffs.at<float>(0, 0) = 1.0f;
    coeffs.at<float>(1, 0) = 1.0f;
    cv::Mat boxes(2, 4, CV_32F);
    boxes.at<float>(0, 0) = 2.5f; boxes.at<float>(0, 1) = 0;  // cols 3..6 kept
    boxes.at<float>(0, 2) = 7.0f; boxes.at<float>(0, 3) = 1;
    boxes.at<float>(1, 0) = 2.0f; boxes.at<float>(1, 1) = 0;  // cols 2..6 kept
    boxes.at<float>(1, 2) = 7.0f; boxes.at<float>(1, 3) = 1;
    auto masks = decode_masks(coeffs, proto, boxes, lb_identity(1, 10), 1, 10, 1, 10);
    CHECK(masks.size() == 2);
    for (int c = 0; c < 10; ++c) {
        CHECK(masks[0].at<uchar>(0, c) == ((c >= 3 && c <= 6) ? 1 : 0));
        CHECK(masks[1].at<uchar>(0, c) == ((c >= 2 && c <= 6) ? 1 : 0));
    }
}

// full pipeline on a tiny case: 2x2 all-ones logits -> 8x8 -> crop (1,1,6,6) ->
// de-letterbox (identity here) -> resize 8x8 -> 16x16 -> >0.5.
static void test_decode_masks_pipeline() {
    cv::Mat proto = proto_3d(1, 2, 2);
    for (int i = 0; i < 4; ++i) proto.ptr<float>(0)[i] = 1.0f;
    cv::Mat coeffs(1, 1, CV_32F);
    coeffs.at<float>(0, 0) = 1.0f;
    cv::Mat boxes(1, 4, CV_32F);
    boxes.at<float>(0, 0) = 1; boxes.at<float>(0, 1) = 1;
    boxes.at<float>(0, 2) = 6; boxes.at<float>(0, 3) = 6;
    auto masks = decode_masks(coeffs, proto, boxes, lb_identity(8, 8), 8, 8, 16, 16);
    CHECK(masks.size() == 1);
    CHECK(masks[0].rows == 16 && masks[0].cols == 16);
    CHECK(masks[0].at<uchar>(8, 8) == 1);   // inside the box, survives everything
    CHECK(masks[0].at<uchar>(0, 0) == 0);     // outside the box
    CHECK(cv::countNonZero(masks[0]) > 50);
}

static void test_decode_masks_empty() {
    cv::Mat proto = proto_3d(1, 2, 2);
    cv::Mat coeffs(0, 1, CV_32F);
    cv::Mat boxes(0, 4, CV_32F);
    auto masks = decode_masks(coeffs, proto, boxes, lb_identity(8, 8), 8, 8, 16, 16);
    CHECK(masks.empty());
}

// de-letterbox offset: 720x1280 @640 -> top=140, content rows [140, 500);
// a box covering only the top half leaves the bottom of the mask empty.
static void test_decode_masks_deletterbox() {
    cv::Mat proto = proto_3d(1, 16, 16);
    for (int i = 0; i < 256; ++i) proto.ptr<float>(0)[i] = 1.0f;
    cv::Mat coeffs(1, 1, CV_32F);
    coeffs.at<float>(0, 0) = 1.0f;
    cv::Mat boxes(1, 4, CV_32F);
    boxes.at<float>(0, 0) = 0; boxes.at<float>(0, 1) = 0;
    boxes.at<float>(0, 2) = 640; boxes.at<float>(0, 3) = 320;  // top half only
    Letterbox lb;
    lb.ratio = 0.5f;
    lb.top = 140;
    lb.left = 0;
    lb.new_h = 360;
    lb.new_w = 640;
    auto masks = decode_masks(coeffs, proto, boxes, lb, 640, 640, 720, 1280);
    CHECK(masks.size() == 1);
    CHECK(masks[0].rows == 720 && masks[0].cols == 1280);
    CHECK(masks[0].at<uchar>(280, 640) == 1);  // inside content crop
    CHECK(masks[0].at<uchar>(719, 640) == 0);    // content row 359 was zeroed by crop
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
    test_draw_box_label();
    test_mask_blend();
    test_bilinear_upsample_equiv();
    test_decode_masks_gemm();
    test_decode_masks_bilinear();
    test_decode_masks_crop();
    test_decode_masks_pipeline();
    test_decode_masks_empty();
    test_decode_masks_deletterbox();
    test_fp16_bits();
    if (g_fail) {
        std::printf("%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
