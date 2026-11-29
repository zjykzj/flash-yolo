# trt_seg — C++ TensorRT segmentation inference

C++17 inference example for Flash-YOLO-seg / YOLO26 **segmentation** models (E2E
export). Fully self-contained: copy this folder anywhere and build it — it has
no dependency on the parent repository. Pre/post-processing replicates the
Python pipeline (`data/preprocess.py`, `utils/postprocess.py`,
`utils/visualize.py`): letterbox with Python `round()` (half-to-even) semantics,
strict conf filter on the in-graph top-k output (no NMS), and the full mask
decode — coeff @ proto logits (no sigmoid), bilinear upsample, `>0` binarize,
half-open box crop, de-letterbox, resize, `>0.5` binarize.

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
python scripts/export.py --weights weights/yolo26n-seg.safetensors --out yolo26n-seg.onnx --trt
# fp16 variant (input tensor is half-precision; the half proto output is
# converted to fp32 after the D2H copy):
python scripts/export.py --weights weights/yolo26n-seg.safetensors --out yolo26n-seg.onnx --trt --fp16
```

This produces `yolo26n-seg.engine` (fp32) and/or `yolo26n-seg.fp16.engine`
(+ `.json` sidecars). Engines are bound to the GPU and TensorRT version that
built them — build on the target machine. The engine has two outputs:
`output0 (1,300,38)` = detections + mask coefficients, `output1 (1,32,H/4,W/4)` =
mask prototype. The `--raw`/NMS, `--dynamic` and YOLOE exports are out of scope
for this example.

## Run

```bash
./build/trt_seg yolo26n-seg.engine traffic.jpg --conf 0.25 --out out.jpg
./build/trt_seg yolo26n-seg.engine traffic.mp4                          # -> traffic_out.mp4
./build/trt_seg yolo26n-seg.engine 0 --max-frames 100                   # camera index (digits = camera)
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
| `--max-frames N` | 0 (until EOF) | video only: stop after N frames |

The console prints one line per detection (image mode) or per frame (video mode), the
summary line and the three-stage timings; the annotated image / video is written to
`--out`.

## Tests

```bash
ctest --test-dir build -V                 # unit tests run; smoke skips without a model
TRT_SEG_TEST_MODEL=yolo26n-seg.engine FLASH_YOLO_TEST_IMAGE=traffic.jpg ctest --test-dir build -R smoke
```

`ctest --test-dir build -R unit` tests the vendored pre/post-processing — including the mask decode
and the fp16 bit conversion — without any model or GPU; `ctest --test-dir build -R smoke` runs the
full pipeline and is skipped (exit 77) unless `TRT_SEG_TEST_MODEL` +
`FLASH_YOLO_TEST_IMAGE` are set.

## Notes

- Fixed batch 1, fixed input size (read from the engine at runtime); dynamic
  shapes are rejected.
- Masks are decoded one instance at a time (the full batch of (M,640,640) float
  intermediates would cost ~0.5 GiB — same as the Python chunked loop).
- fp16 engines take a half-precision input: the example converts on the host
  before the H2D copy. The E2E output0 stays fp32; the proto output is half and
  is converted to fp32 after the D2H copy.
- On Windows, put `nvinfer.dll` / CUDA DLLs next to the executable or on `PATH`.
