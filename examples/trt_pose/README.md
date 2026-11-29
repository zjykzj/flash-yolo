# trt_pose — C++ TensorRT pose estimation inference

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
- TensorRT ≥ 10 (tested with 11.4) — headers + `libnvinfer`, e.g. the NVIDIA
  release tarball or a system package (`TRT_ROOT` / `TENSORRT_ROOT` env vars or
  `-DTRT_ROOT=...`)
- CUDA toolkit (only `cudart` is used: `cudaMalloc` / `cudaMemcpy`)

## Build

```bash
cmake -S . -B build -DTRT_ROOT=/path/to/TensorRT
cmake --build build -j
```

## Get a model

Export with the parent repo's export script — **E2E (default) export only**;
the engine itself is built by Python, the C++ side only loads it:

```bash
python scripts/export.py --weights weights/yolo26n-pose.safetensors --out yolo26n-pose.onnx --trt
# fp16 variant (input tensor is half-precision; supported transparently):
python scripts/export.py --weights weights/yolo26n-pose.safetensors --out yolo26n-pose.onnx --trt --fp16
```

This produces `yolo26n-pose.engine` / `yolo26n-pose.fp16.engine` (+ `.json`
sidecars); the example reads `kpt_shape` (`[K, D]`, COCO: `[17, 3]`) from the
sidecar JSON. Engines are bound to the GPU and TensorRT version that built
them — build on the target machine. The E2E output is
`output0 (1, M, 6+nk)` = `[x1,y1,x2,y2,conf,cls, kpts...]` with keypoints
already decoded to letterbox pixels and sharing the in-graph top-k selection.
The `--raw`/NMS, `--dynamic` and YOLOE exports are out of scope.

## Run

```bash
./build/trt_pose yolo26n-pose.engine traffic.jpg --conf 0.25 --out out.jpg
./build/trt_pose yolo26n-pose.engine traffic.mp4                          # -> traffic_out.mp4
./build/trt_pose yolo26n-pose.engine 0 --max-frames 100                   # camera index (digits = camera)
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
| `--kpt-shape K,D` | sidecar JSON | overrides the keypoint layout (17,3 fallback without a sidecar) |
| `--max-frames N` | 0 (until EOF) | video only: stop after N frames |

The console prints one line per detection (image mode) or per frame (video mode), the
summary line and the three-stage timings; the annotated image / video is written to
`--out`.

## Tests

```bash
ctest --test-dir build -V                 # unit tests run; smoke skips without a model
TRT_POSE_TEST_MODEL=yolo26n-pose.engine FLASH_YOLO_TEST_IMAGE=baseball.jpg ctest --test-dir build -R smoke
```

The unit tests cover the vendored pre/post-processing — including keypoint
mapping, E2E keypoint extraction, skeleton drawing and the fp16 bit conversion —
without any model or GPU; the smoke test runs the full pipeline and is skipped
(exit 77) unless `TRT_POSE_TEST_MODEL` + `FLASH_YOLO_TEST_IMAGE` are set.

## Notes

- Fixed batch 1, fixed input size (read from the engine at runtime); dynamic
  shapes are rejected.
- fp16 engines take a half-precision input: the example converts on the host
  before the H2D copy. The E2E output stays fp32.
- Keypoint centers use `int(round(x))` (Python `round()`, half-to-even) while
  box corners truncate with `int()` — matching the Python visualization.
- The COCO 17-point skeleton is drawn when K=17; other layouts get points only.
- On Windows, put `nvinfer.dll` / CUDA DLLs next to the executable or on `PATH`.
