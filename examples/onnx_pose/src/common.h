// common.h — vendored pose pre/post-processing for this example.
//
// Replicates the Python-side runtime contract of the Flash-YOLO repo
// (data/preprocess.py, utils/postprocess.py, utils/visualize.py, utils/engines/base.py):
//   * letterbox with Python round() (banker's / half-to-even) semantics, pad 114
//   * E2E pose post: strict conf filter, no NMS, boxes and decoded keypoints mapped
//     back to original coords (scale_boxes / scale_keypoints)
//   * draw_detections with the fixed 76-color palette, label style and the COCO
//     17-point skeleton (visibility < 0.5 points skipped)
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
    std::vector<std::vector<float>> keypoints;  // per instance K*D (x,y[,v] interleaved)
};

inline void scale_boxes(std::vector<Detection>& boxes, const Letterbox& lb, int ori_h, int ori_w) {
    for (auto& b : boxes) {
        b.x1 = std::max(0.0f, std::min((float)ori_w, (b.x1 - lb.left) / lb.ratio));
        b.x2 = std::max(0.0f, std::min((float)ori_w, (b.x2 - lb.left) / lb.ratio));
        b.y1 = std::max(0.0f, std::min((float)ori_h, (b.y1 - lb.top) / lb.ratio));
        b.y2 = std::max(0.0f, std::min((float)ori_h, (b.y2 - lb.top) / lb.ratio));
    }
}

// keypoints: x/y mapped back like boxes and clipped; visibility channels untouched
// (utils/postprocess.py::scale_keypoints). kpts are flat K*D with x at i*D, y at i*D+1.
inline void scale_keypoints(std::vector<std::vector<float>>& kpts, const Letterbox& lb,
                            int ori_h, int ori_w, int d) {
    for (auto& kp : kpts) {
        for (size_t i = 0; i + 1 < kp.size(); i += (size_t)d) {
            kp[i] = std::max(0.0f, std::min((float)ori_w, (kp[i] - lb.left) / lb.ratio));
            kp[i + 1] = std::max(0.0f, std::min((float)ori_h, (kp[i + 1] - lb.top) / lb.ratio));
        }
    }
}

// E2E output0 (M, 6+nk) CV_32F = [x1,y1,x2,y2,conf,cls, kpts...] in letterbox pixels —
// keypoints are already decoded (x,y[,v]) and share the in-graph two-stage top-k with
// the boxes. Filters strictly conf > thr (no NMS) and maps boxes and keypoints back to
// original-image coords (kpt_d = D from the model metadata).
inline Detections postprocess_detect(const cv::Mat& output0, float conf, const Letterbox& lb,
                                     int ori_h, int ori_w, int nk, int kpt_d) {
    Detections dets;
    const int M = output0.rows;
    for (int i = 0; i < M; ++i) {
        const float* r = output0.ptr<float>(i);
        if (!(r[4] > conf)) continue;
        dets.boxes.push_back(Detection{r[0], r[1], r[2], r[3], r[4], (int)r[5]});
        dets.keypoints.emplace_back(r + 6, r + 6 + nk);
    }
    scale_boxes(dets.boxes, lb, ori_h, ori_w);
    scale_keypoints(dets.keypoints, lb, ori_h, ori_w, kpt_d);
    return dets;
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

// COCO 17-point skeleton, 0-based (utils/visualize.py::COCO_SKELETON). Drawn only
// when the model has exactly 17 keypoints; other layouts get points only.
inline constexpr int COCO_KPT_COUNT = 17;
inline constexpr std::array<std::pair<int, int>, 19> COCO_SKELETON = {{
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12}, {5, 6},
    {5, 7}, {6, 8}, {7, 9}, {8, 10}, {1, 2}, {0, 1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4, 6},
}};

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

// Pose keypoints: skeleton lines between visible pairs, then filled circles with a
// black outline (utils/visualize.py::_draw_keypoints). Visibility (v >= 0.5) applies
// only when D >= 3. Note keypoint centers use int(round(x)) — Python round() (banker's)
// — unlike box corners, which truncate with int().
inline void draw_keypoints(cv::Mat& out, const Detections& dets, int kpt_d) {
    for (size_t n = 0; n < dets.boxes.size(); ++n) {
        if (n >= dets.keypoints.size()) break;
        const auto& kp = dets.keypoints[n];
        const int k = (int)kp.size() / kpt_d;
        cv::Scalar color(PALETTE[dets.boxes[n].cls % 76][0], PALETTE[dets.boxes[n].cls % 76][1],
                         PALETTE[dets.boxes[n].cls % 76][2]);
        auto vis = [&](int i) { return kpt_d < 3 || kp[(size_t)i * kpt_d + 2] >= 0.5f; };
        auto pt = [&](int i) {
            return cv::Point(round_half_even((double)kp[(size_t)i * kpt_d]),
                             round_half_even((double)kp[(size_t)i * kpt_d + 1]));
        };
        if (k == COCO_KPT_COUNT) {
            for (const auto& [i, j] : COCO_SKELETON) {
                if (i < k && j < k && vis(i) && vis(j))
                    cv::line(out, pt(i), pt(j), color, 1, cv::LINE_AA);
            }
        }
        for (int i = 0; i < k; ++i) {
            if (!vis(i)) continue;
            cv::circle(out, pt(i), 3, color, -1, cv::LINE_AA);
            cv::circle(out, pt(i), 3, {0, 0, 0}, 1, cv::LINE_AA);
        }
    }
}

inline cv::Mat draw_detections(const cv::Mat& image_bgr, const Detections& dets,
                               const std::vector<std::string>& names, int kpt_d = 0) {
    cv::Mat out = image_bgr.clone();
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
    if (kpt_d > 0 && !dets.keypoints.empty()) draw_keypoints(out, dets, kpt_d);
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
    std::string model, image, out, names_file, kpt_shape;
    float conf = 0.25f;
    int imgsz = -1;      // -1 = use the graph/engine input size
    int max_frames = 0;  // video: 0 = until EOF
    bool ok = true;
    std::string err;
};

// Parse kpt_shape [K, D] from an ONNX metadata value (bare "[17, 3]") or a TRT
// sidecar JSON snippet ("kpt_shape": [\n 17,\n 3\n]) — if the "kpt_shape" key is
// present, scan from there; otherwise parse the first bracketed pair. Takes up
// to two ints after the '['. Returns true with K/D set on success.
inline bool parse_kpt_shape(const std::string& text, int& k, int& d) {
    size_t pos = text.find("kpt_shape");
    size_t b = (pos != std::string::npos) ? text.find('[', pos) : text.find('[');
    if (b == std::string::npos) return false;
    int vals[2] = {0, 0};
    int n = 0;
    size_t i = b + 1;
    while (i < text.size() && n < 2) {
        if (text[i] >= '0' && text[i] <= '9') {
            int v = 0;
            while (i < text.size() && text[i] >= '0' && text[i] <= '9') v = v * 10 + (text[i++] - '0');
            vals[n++] = v;
        } else {
            ++i;
        }
    }
    if (n < 2 || vals[0] <= 0 || vals[1] <= 0) return false;
    k = vals[0];
    d = vals[1];
    return true;
}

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

// Parse a "K,D" CLI value.
inline bool parse_kpt_shape_cli(const std::string& s, int& k, int& d) {
    size_t comma = s.find(',');
    if (comma == std::string::npos) return false;
    int vk = parse_int(s.substr(0, comma));
    int vd = parse_int(s.substr(comma + 1));
    if (vk <= 0 || vd <= 0) return false;
    k = vk;
    d = vd;
    return true;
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
        } else if (s == "--kpt-shape") {
            if (!take()) return a;
            a.kpt_shape = argv[++i];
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
            a.err = "usage: <model> <image|video> [--conf F] [--out FILE] [--names FILE] [--imgsz N] [--kpt-shape K,D] [--max-frames N]";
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
        a.err = "usage: <model> <image|video> [--conf F] [--out FILE] [--names FILE] [--imgsz N] [--kpt-shape K,D] [--max-frames N]";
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
