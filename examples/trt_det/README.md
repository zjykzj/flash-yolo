# trt_det — C++ TensorRT detection inference

C++17 inference example for Flash-YOLO / YOLO26 **detection** models (E2E
export). Fully self-contained: copy this folder anywhere and build it — it has
no dependency on the parent repository. Pre/post-processing replicates the
Python pipeline (`data/preprocess.py`, `utils/postprocess.py`,
`utils/visualize.py`): letterbox with Python `round()` (half-to-even) semantics,
strict conf filter on the in-graph top-k output (no NMS), boxes mapped back to
original coordinates.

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
python scripts/export.py --weights weights/yolo26n.safetensors --out yolo26n.onnx --trt
# fp16 variant (input tensor is half-precision; supported transparently):
python scripts/export.py --weights weights/yolo26n.safetensors --out yolo26n.onnx --trt --fp16
```

This produces `yolo26n.engine` (fp32) and/or `yolo26n.fp16.engine` (+ `.json`
sidecars). Engines are bound to the GPU and TensorRT version that built them —
build on the target machine. The `--raw`/NMS, `--dynamic` and YOLOE exports are
out of scope for this example.

## Run

```bash
./build/trt_det yolo26n.engine traffic.jpg --conf 0.25 --out out.jpg
./build/trt_det yolo26n.fp16.engine traffic.jpg --conf 0.25 --out out.jpg
```

| Flag | Default | Description |
|------|---------|-------------|
| `--conf F` | 0.25 | confidence threshold (strictly greater-than filter) |
| `--out FILE` | `<image>_out.<ext>` | annotated output image |
| `--names FILE` | COCO 80 | one class name per line (custom-dataset exports) |
| `--imgsz N` | engine size | must match the engine or an error is raised |

The console prints one line per detection, the summary line and the three-stage
timings; the annotated image is written to `--out`.

## Tests

```bash
ctest --test-dir build -V                 # unit tests run; smoke skips without a model
TRT_DET_TEST_MODEL=yolo26n.engine FLASH_YOLO_TEST_IMAGE=traffic.jpg ctest --test-dir build -R smoke
```

`ctest --test-dir build -R unit` tests the vendored pre/post-processing — including the fp16 bit
conversion — without any model or GPU; `ctest --test-dir build -R smoke` runs the full pipeline and
is skipped (exit 77) unless `TRT_DET_TEST_MODEL` + `FLASH_YOLO_TEST_IMAGE` are
set.

## Notes

- Fixed batch 1, fixed input size (read from the engine at runtime); dynamic
  shapes are rejected.
- The exported graph already applies the two-stage top-k — the example filters
  by confidence only and never runs NMS (same as `scripts/infer.py` E2E).
- fp16 engines take a half-precision input: the example converts on the host
  before the H2D copy. The E2E output stays fp32.
- On Windows, put `nvinfer.dll` / CUDA DLLs next to the executable or on `PATH`.
