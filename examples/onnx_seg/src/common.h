// common.h — vendored segmentation pre/post-processing for this example.
//
// Replicates the Python-side runtime contract of the Flash-YOLO repo
// (data/preprocess.py, utils/postprocess.py, utils/visualize.py, utils/engines/base.py):
//   * letterbox with Python round() (banker's / half-to-even) semantics, pad 114
//   * E2E detection post: strict conf filter, no NMS, scale_boxes back to original coords
//   * E2E segmentation masks: coeff @ proto logits (no sigmoid), bilinear upsample,
//     >0 binarize, half-open box crop, de-letterbox, resize, >0.5 binarize
//   * draw_detections with the fixed 76-color palette, label style and mask blending
//
// Header-only and dependency-free beyond OpenCV + the standard library, so the unit
// tests (tests/test_common.cpp) build and run without onnxruntime / TensorRT.
// Copy this folder anywhere — it is a complete, self-contained project.
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Python round() semantics: round half to even (banker's rounding).
// std::round rounds half away from zero, which diverges from Python for x.5 values.
// ---------------------------------------------------------------------------
inline int round_half_even(double x) {
    double f = std::floor(x);
    double d = x - f;
    if (d < 0.5) return (int)f;
    if (d > 0.5) return (int)f + 1;
    return ((int)f % 2 == 0) ? (int)f : (int)f + 1;
}

// ---------------------------------------------------------------------------
// Letterbox + preprocess (data/preprocess.py)
//   r = min(imgsz/h, imgsz/w); new = round(size*r); INTER_LINEAR resize;
//   gray-114 border; top/left = round(pad/2 - 0.1); then BGR->RGB, CHW, /255 float32.
// ---------------------------------------------------------------------------
struct Letterbox {
    cv::Mat img;        // letterboxed BGR uint8 (imgsz x imgsz)
    float ratio = 1.0f; // original -> resized scale
    int top = 0, left = 0;
    int new_h = 0, new_w = 0;
};

inline Letterbox letterbox(const cv::Mat& bgr, int imgsz, int pad_color = 114) {
    Letterbox lb;
    int h = bgr.rows, w = bgr.cols;
    lb.ratio = (float)std::min((double)imgsz / h, (double)imgsz / w);
    lb.new_h = round_half_even(h * (double)lb.ratio);
    lb.new_w = round_half_even(w * (double)lb.ratio);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);
    int pad_h = imgsz - lb.new_h, pad_w = imgsz - lb.new_w;
    lb.top = round_half_even(pad_h / 2.0 - 0.1);
    lb.left = round_half_even(pad_w / 2.0 - 0.1);
    cv::copyMakeBorder(resized, lb.img, lb.top, pad_h - lb.top, lb.left, pad_w - lb.left,
                       cv::BORDER_CONSTANT, cv::Scalar(pad_color, pad_color, pad_color));
    return lb;
}

inline cv::Mat preprocess(const cv::Mat& bgr, int imgsz, Letterbox* lb_out = nullptr) {
    Letterbox lb = letterbox(bgr, imgsz);
    if (lb_out) *lb_out = lb;
    cv::Mat rgb;
    cv::cvtColor(lb.img, rgb, cv::COLOR_BGR2RGB);
    cv::Mat rgb_f;
    rgb.convertTo(rgb_f, CV_32F, 1.0 / 255.0);  // no mean/std
    std::vector<cv::Mat> planes;
    cv::split(rgb_f, planes);                   // R, G, B planes (H, W) CV_32F
    int sizes[3] = {3, imgsz, imgsz};
    cv::Mat x(3, sizes, CV_32F);               // (1, 3, imgsz, imgsz) — batch implied
    for (int c = 0; c < 3; ++c)
        std::memcpy(x.ptr<float>(c), planes[c].data, (size_t)imgsz * imgsz * sizeof(float));
    return x;
}

// ---------------------------------------------------------------------------
// Detections + E2E post-processing (utils/engines/base.py E2E branch)
// ---------------------------------------------------------------------------
struct Detection {
    float x1, y1, x2, y2;  // original-image pixels
    float score;
    int cls;
};

struct Detections {
    std::vector<Detection> boxes;
    std::vector<cv::Mat> masks;  // seg only: N x CV_8UC1 at (ori_h, ori_w)
};

inline void scale_boxes(std::vector<Detection>& boxes, const Letterbox& lb, int ori_h, int ori_w) {
    for (auto& b : boxes) {
        b.x1 = std::max(0.0f, std::min((float)ori_w, (b.x1 - lb.left) / lb.ratio));
        b.x2 = std::max(0.0f, std::min((float)ori_w, (b.x2 - lb.left) / lb.ratio));
        b.y1 = std::max(0.0f, std::min((float)ori_h, (b.y1 - lb.top) / lb.ratio));
        b.y2 = std::max(0.0f, std::min((float)ori_h, (b.y2 - lb.top) / lb.ratio));
    }
}

// E2E output0 (M, 6+nm) CV_32F = [x1,y1,x2,y2,conf,cls, coeff...] in letterbox pixels.
// Filters strictly conf > thr (no NMS — the graph already did the two-stage top-k) and
// maps boxes back to original-image coords. Also returns the kept letterbox-space rows
// and mask coefficients, which the seg branch feeds to decode_masks.
inline Detections postprocess_detect(const cv::Mat& output0, float conf, const Letterbox& lb,
                                     int ori_h, int ori_w, cv::Mat* lb_boxes_out = nullptr,
                                     cv::Mat* coeffs_out = nullptr) {
    Detections dets;
    const int M = output0.rows, W6 = output0.cols, nm = W6 - 6;
    std::vector<cv::Vec4f> kept;  // letterbox space
    std::vector<float> coeff_flat;
    for (int i = 0; i < M; ++i) {
        const float* r = output0.ptr<float>(i);
        if (!(r[4] > conf)) continue;
        kept.emplace_back(r[0], r[1], r[2], r[3]);
        dets.boxes.push_back(Detection{r[0], r[1], r[2], r[3], r[4], (int)r[5]});
        if (nm > 0) coeff_flat.insert(coeff_flat.end(), r + 6, r + W6);
    }
    scale_boxes(dets.boxes, lb, ori_h, ori_w);
    if (lb_boxes_out) {
        *lb_boxes_out = cv::Mat((int)kept.size(), 4, CV_32F);
        if (!kept.empty())
            std::memcpy(lb_boxes_out->data, kept.data(), kept.size() * sizeof(cv::Vec4f));
    }
    if (coeffs_out && nm > 0 && !kept.empty()) {
        *coeffs_out = cv::Mat((int)kept.size(), nm, CV_32F, coeff_flat.data()).clone();
    }
    return dets;
}

// ---------------------------------------------------------------------------
// E2E mask decode (utils/postprocess.py::process_mask)
//   logits = coeffs (M,nm) @ proto (nm,mh*mw)   — no sigmoid anywhere
//   bilinear upsample to (net_h,net_w)          — align_corners=False == cv::INTER_LINEAR
//   >0 binarize; half-open crop by the letterbox-space box; de-letterbox;
//   bilinear resize to (ori_h,ori_w); >0.5 binarize.
// Masks are processed one at a time (== Python's chunked loop; the full batch of
// (M,640,640) float intermediates would cost ~0.5 GiB).
// ---------------------------------------------------------------------------
inline std::vector<cv::Mat> decode_masks(const cv::Mat& coeffs, const cv::Mat& proto,
                                         const cv::Mat& lb_boxes, const Letterbox& lb,
                                         int net_h, int net_w, int ori_h, int ori_w) {
    std::vector<cv::Mat> masks;
    const int M = coeffs.rows;
    if (M == 0) return masks;
    const int nm = proto.size[0], mh = proto.size[1], mw = proto.size[2];
    cv::Mat proto2d(nm, mh * mw, CV_32F, (void*)proto.data);  // no-copy view (contiguous)
    cv::Mat logits(M, mh * mw, CV_32F);
    cv::gemm(coeffs, proto2d, 1.0, cv::noArray(), 0.0, logits);
    for (int k = 0; k < M; ++k) {
        cv::Mat l1(mh, mw, CV_32F, logits.ptr<float>(k));  // no-copy view
        cv::Mat up;
        cv::resize(l1, up, cv::Size(net_w, net_h), 0, 0, cv::INTER_LINEAR);
        cv::Mat bin;
        cv::threshold(up, bin, 0.0, 1.0, cv::THRESH_BINARY);  // strictly > 0 (0/1 scale)
        // half-open box crop: keep cols/rows c with x1 <= c < x2 (integer grid vs float box)
        const float* b = lb_boxes.ptr<float>(k);
        int cx1 = std::max(0, (int)std::ceil((double)b[0]));
        int cy1 = std::max(0, (int)std::ceil((double)b[1]));
        int cx2 = std::min(net_w, (int)std::floor((double)b[2]));
        int cy2 = std::min(net_h, (int)std::floor((double)b[3]));
        cv::Mat cropped = cv::Mat::zeros(net_h, net_w, CV_32F);
        if (cx2 > cx1 && cy2 > cy1)
            bin(cv::Range(cy1, cy2), cv::Range(cx1, cx2))
                .copyTo(cropped(cv::Range(cy1, cy2), cv::Range(cx1, cx2)));
        // de-letterbox: round(pad - 0.1) == stored top/left; bottom/right = top/left + new_h/new_w
        cv::Mat content = cropped(cv::Range(lb.top, lb.top + lb.new_h),
                                  cv::Range(lb.left, lb.left + lb.new_w));
        cv::Mat scaled;
        cv::resize(content, scaled, cv::Size(ori_w, ori_h), 0, 0, cv::INTER_LINEAR);
        cv::Mat mout;
        cv::threshold(scaled, mout, 0.5, 1.0, cv::THRESH_BINARY);  // strictly > 0.5 (0/1 scale)
        mout.convertTo(mout, CV_8U);  // values are exactly 0/1 — conversion is lossless
        masks.push_back(mout);
    }
    return masks;
}

// ---------------------------------------------------------------------------
// Visualization (utils/visualize.py::draw_detections)
// ---------------------------------------------------------------------------
// Fixed 76-color BGR palette (_COLORS), indexed cls % 76.
inline constexpr unsigned char PALETTE[76][3] = {
    {255, 128, 0}, {255, 153, 51}, {255, 178, 102}, {230, 230, 0}, {255, 153, 255},
    {153, 204, 255}, {255, 102, 255}, {255, 51, 255}, {102, 178, 255}, {51, 153, 255},
    {255, 153, 153}, {255, 102, 102}, {255, 51, 51}, {153, 255, 153}, {102, 255, 102},
    {51, 255, 51}, {0, 255, 0}, {0, 0, 255}, {255, 0, 0}, {255, 255, 255},
    {204, 102, 0}, {255, 0, 0}, {102, 204, 0}, {255, 255, 0}, {0, 0, 153},
    {0, 0, 204}, {255, 51, 153}, {0, 204, 0}, {0, 0, 0}, {255, 128, 0},
    {255, 255, 51}, {153, 153, 0}, {153, 51, 153}, {102, 51, 0}, {51, 51, 255},
    {51, 255, 51}, {255, 204, 0}, {255, 153, 0}, {255, 102, 0}, {255, 51, 0},
    {102, 255, 153}, {51, 255, 102}, {0, 255, 51}, {255, 0, 153}, {204, 51, 0},
    {255, 204, 153}, {255, 153, 102}, {255, 102, 51}, {255, 51, 0}, {153, 255, 255},
    {102, 255, 255}, {51, 255, 255}, {0, 255, 255}, {255, 255, 153}, {255, 255, 102},
    {255, 255, 51}, {255, 255, 0}, {153, 204, 255}, {102, 178, 255}, {51, 153, 255},
    {0, 128, 255}, {153, 255, 153}, {102, 255, 102}, {51, 255, 51}, {0, 255, 0},
    {255, 0, 51}, {255, 0, 0}, {204, 255, 204}, {102, 102, 0}, {51, 102, 0},
    {0, 204, 204}, {255, 255, 255}, {153, 153, 153}, {51, 51, 51}, {0, 0, 0},
};

// COCO 80 class names (config/datasets/coco.yaml).
inline constexpr const char* COCO_NAMES[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
};

inline std::vector<std::string> load_names(const std::string& path) {
    std::vector<std::string> names;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

inline std::string name_for(const std::vector<std::string>& names, int cid) {
    if (cid >= 0 && cid < (int)names.size()) return names[cid];
    return std::to_string(cid);
}
inline std::string counts_line(const Detections& dets, const std::vector<std::string>& names) {
    std::string counts;
    std::map<int, int> tally;
    for (const auto& d : dets.boxes) ++tally[d.cls];
    for (const auto& [cid, n] : tally) {
        if (!counts.empty()) counts += ", ";
        counts += std::to_string(n) + " " + name_for(names, cid) + (n > 1 ? "s" : "");
    }
    return counts.empty() ? "no detections" : counts;
}

// Masks first (alpha 0.5 per-class color, float32 accumulation + single uint8
// truncation at the end — numpy astype(uint8) truncates, cv::saturate_cast rounds),
// then boxes + labels.
inline void blend_masks(cv::Mat& out, const Detections& dets) {
    cv::Mat acc;
    out.convertTo(acc, CV_32FC3);
    for (size_t k = 0; k < dets.masks.size(); ++k) {
        const cv::Mat& m = dets.masks[k];
        if (m.empty() || cv::countNonZero(m) == 0) continue;
        const auto& col = PALETTE[dets.boxes[k].cls % 76];
        const float cb = (float)col[0], cg = (float)col[1], cr = (float)col[2];
        for (int y = 0; y < m.rows; ++y) {
            const uchar* mp = m.ptr<uchar>(y);
            cv::Vec3f* ap = acc.ptr<cv::Vec3f>(y);
            for (int x = 0; x < m.cols; ++x) {
                if (!mp[x]) continue;
                cv::Vec3f& p = ap[x];
                p[0] = p[0] * 0.5f + cb * 0.5f;
                p[1] = p[1] * 0.5f + cg * 0.5f;
                p[2] = p[2] * 0.5f + cr * 0.5f;
            }
        }
    }
    for (int y = 0; y < out.rows; ++y) {
        cv::Vec3b* op = out.ptr<cv::Vec3b>(y);
        const cv::Vec3f* ap = acc.ptr<cv::Vec3f>(y);
        for (int x = 0; x < out.cols; ++x) {
            op[x][0] = (uchar)ap[x][0];
            op[x][1] = (uchar)ap[x][1];
            op[x][2] = (uchar)ap[x][2];
        }
    }
}

inline cv::Mat draw_detections(const cv::Mat& image_bgr, const Detections& dets,
                               const std::vector<std::string>& names) {
    cv::Mat out = image_bgr.clone();
    if (!dets.masks.empty()) blend_masks(out, dets);
    char buf[64];
    for (const auto& b : dets.boxes) {
        cv::Scalar color(PALETTE[b.cls % 76][0], PALETTE[b.cls % 76][1], PALETTE[b.cls % 76][2]);
        int x1 = (int)b.x1, y1 = (int)b.y1, x2 = (int)b.x2, y2 = (int)b.y2;
        cv::rectangle(out, {x1, y1}, {x2, y2}, color, 2);
        std::snprintf(buf, sizeof buf, "%.2f", b.score);
        std::string label = name_for(names, b.cls) + " " + buf;
        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(out, {x1, std::max(y1 - ts.height - 4, 0)}, {x1 + ts.width + 2, y1}, color, -1);
        cv::putText(out, label, {x1 + 1, std::max(y1 - 3, ts.height)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1);
    }
    return out;
}

// ---------------------------------------------------------------------------

// ---- input dispatch: image path vs video (file / stream URL / camera index) ----
inline bool is_all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

inline bool is_image_path(const std::string& p) {
    static const std::vector<std::string> kImageExt = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"};
    std::string ext = std::filesystem::path(p).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return std::find(kImageExt.begin(), kImageExt.end(), ext) != kImageExt.end();
}

// video output next to the source: <stem>_out.<mp4|avi> — .avi/.mjpg sources keep the
// AVI container (MJPG codec), everything else defaults to mp4v in an .mp4 container;
// streams get stream_out.mp4 (URLs have no meaningful stem).
inline std::string default_video_out_path(const std::string& source) {
    namespace fs = std::filesystem;
    if (source.find("://") != std::string::npos) return "stream_out.mp4";
    fs::path p(source);
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    bool avi = (ext == ".avi" || ext == ".mjpg");
    return (p.parent_path() / (p.stem().string() + "_out" + (avi ? ".avi" : ".mp4"))).string();
}

// ---------------------------------------------------------------------------
// CLI + small utilities
// ---------------------------------------------------------------------------
struct Args {
    std::string model, image, out, names_file;
    float conf = 0.25f;
    int imgsz = -1;      // -1 = use the graph/engine input size
    int max_frames = 0;  // video: 0 = until EOF
    bool ok = true;
    std::string err;
};

inline bool parse_float(const std::string& s, float& v) {
#if defined(__cpp_lib_to_chars)
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    return ec == std::errc() && p == s.data() + s.size();
#else
    char* end = nullptr;
    v = std::strtof(s.c_str(), &end);
    return end == s.c_str() + s.size();
#endif
}

inline int parse_int(const std::string& s) {
    int v = 0;
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    return (ec == std::errc() && p == s.data() + s.size()) ? v : 0;
}

inline Args parse_args(int argc, char** argv) {
    Args a;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        std::string key = s;
        auto take = [&]() -> bool {
            if (i + 1 >= argc) {
                a.ok = false;
                a.err = "missing value for " + key;
                return false;
            }
            return true;
        };
        if (s == "--conf") {
            if (!take()) return a;
            float v = 0;
            if (!parse_float(argv[++i], v)) {
                a.ok = false;
                a.err = "invalid --conf value";
                return a;
            }
            a.conf = v;
        } else if (s == "--out") {
            if (!take()) return a;
            a.out = argv[++i];
        } else if (s == "--names") {
            if (!take()) return a;
            a.names_file = argv[++i];
        } else if (s == "--max-frames") {
            if (!take()) return a;
            a.max_frames = parse_int(argv[++i]);
            if (a.max_frames < 0) {
                a.ok = false;
                a.err = "invalid --max-frames value";
                return a;
            }
        } else if (s == "--imgsz") {
            if (!take()) return a;
            a.imgsz = parse_int(argv[++i]);
            if (a.imgsz <= 0) {
                a.ok = false;
                a.err = "invalid --imgsz value";
                return a;
            }
        } else if (s == "--help" || s == "-h") {
            a.ok = false;
            a.err = "usage: <model> <image|video> [--conf F] [--out FILE] [--names FILE] [--imgsz N] [--max-frames N]";
            return a;
        } else if (!s.empty() && s[0] == '-') {
            a.ok = false;
            a.err = "unknown option: " + s;
            return a;
        } else {
            pos.push_back(s);
        }
    }
    if (pos.size() < 2) {
        a.ok = false;
        a.err = "usage: <model> <image|video> [--conf F] [--out FILE] [--names FILE] [--imgsz N] [--max-frames N]";
        return a;
    }
    a.model = pos[0];
    a.image = pos[1];
    return a;
}

inline std::string default_out_path(const std::string& image) {
    namespace fs = std::filesystem;
    fs::path p(image);
    return (p.parent_path() / (p.stem().string() + "_out" + p.extension().string())).string();
}

struct Timer {
    using clock = std::chrono::steady_clock;
    clock::time_point t0 = clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }
};
