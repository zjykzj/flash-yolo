# onnx_pose — C++ ONNX Runtime pose estimation inference

C++17 inference example for Flash-YOLO-pose / YOLO26 **pose** models (E2E
export). Fully self-contained: copy this folder anywhere and build it — it has
no dependency on the parent repository. Pre/post-processing replicates the
Python pipeline (`data/preprocess.py`, `utils/postprocess.py`,
`utils/visualize.py`): letterbox with Python `round()` (half-to-even) semantics,
strict conf filter on the in-graph top-k output (no NMS), boxes and keypoints
mapped back to original coordinates, COCO 17-point skeleton drawing.

## Requirements

- CMake ≥ 3.20, a C++17 compiler
- OpenCV ≥ 4.5 (`libopencv-dev`, vcpkg, conda-forge `libopencv`, ...)
- onnxruntime ≥ 1.17 (tested with 1.30) — the **release tarball**, not the pip
  package (pip wheels do not ship the C++ headers). Header and library must
  come from the same tarball:

  ```bash
  curl -LO https://github.com/microsoft/onnxruntime/releases/download/v1.30.0/onnxruntime-linux-x64-1.30.0.tgz
  tar xzf onnxruntime-linux-x64-1.30.0.tgz   # -> onnxruntime-linux-x64-1.30.0/{include,lib}
  ```

## Build

```bash
cmake -S . -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.30.0
cmake --build build -j
```

(`ONNXRUNTIME_ROOT` may also be exported as an environment variable.)

## Get a model

Export with the parent repo's export script — **E2E (default) export only**:

```bash
python scripts/export.py --weights weights/yolo26n-pose.safetensors --out yolo26n-pose.onnx
# or the Flash-YOLO family (same head contract):
python scripts/export.py --weights weights/flash-yolo-pose-e300-640.safetensors --out flash-yolo-pose.onnx
```

The export embeds `kpt_shape` (`[K, D]`, COCO: `[17, 3]`) in the ONNX
metadata; the example reads it from the graph. The E2E output is
`output0 (1, M, 6+nk)` = `[x1,y1,x2,y2,conf,cls, kpts...]` with keypoints
already decoded to letterbox pixels and sharing the in-graph top-k selection.
The `--raw`/NMS, `--dynamic` and YOLOE exports are out of scope.

## Run

```bash
./build/onnx_pose yolo26n-pose.onnx traffic.jpg --conf 0.25 --out out.jpg
./build/onnx_pose yolo26n-pose.onnx traffic.mp4                          # -> traffic_out.mp4
./build/onnx_pose yolo26n-pose.onnx 0 --max-frames 100                   # camera index (digits = camera)
```

The input is dispatched by extension: image suffixes (.jpg/.png/...) run the single-image
path; anything else — video files, stream URLs (`rtsp://...`) or a camera index (all-digit
argument) — runs the per-frame video path, which writes `<source>_out.mp4` (`.avi`/`.mjpg`
sources keep the AVI container with MJPG) at the source fps, sized from the first frame.

| Flag | Default | Description |
|------|---------|-------------|
| `--conf F` | 0.25 | confidence threshold (strictly greater-than filter) |
| `--out FILE` | `<image>_out.<ext>` / `<video>_out.mp4` | annotated output image / video |
| `--names FILE` | COCO 80 | one class name per line (custom-dataset exports) |
| `--imgsz N` | graph size | must match the exported graph or an error is raised |
| `--kpt-shape K,D` | graph metadata | overrides the keypoint layout (17,3 fallback for graphs without metadata) |
| `--max-frames N` | 0 (until EOF) | video only: stop after N frames |

The console prints one line per detection (image mode) or per frame (video mode), the
summary line and the three-stage timings; the annotated image / video is written to
`--out`.

## Tests

```bash
ctest --test-dir build -V                 # unit tests run; smoke skips without a model
ONNX_POSE_TEST_MODEL=yolo26n-pose.onnx FLASH_YOLO_TEST_IMAGE=baseball.jpg ctest --test-dir build -R smoke
```

The unit tests cover the vendored pre/post-processing — including keypoint
mapping, E2E keypoint extraction and skeleton drawing — without any model;
the smoke test runs the full pipeline and is skipped (exit 77) unless
`ONNX_POSE_TEST_MODEL` + `FLASH_YOLO_TEST_IMAGE` are set.

## Notes

- Fixed batch 1; the input size is read from the graph at runtime.
- The exported graph already applies the two-stage top-k — the example filters
  by confidence only and never runs NMS (same as `scripts/infer.py` E2E).
- Keypoint centers use `int(round(x))` (Python `round()`, half-to-even) while
  box corners truncate with `int()` — matching the Python visualization.
- The COCO 17-point skeleton is drawn when K=17; other layouts get points only.
- On Windows, put `onnxruntime.dll` next to the executable or on `PATH`.
