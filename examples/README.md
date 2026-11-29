# C++ Inference Examples

Standalone C++17 deployment templates for Flash-YOLO / YOLO26 models, consuming
the artifacts of `scripts/export.py` (E2E exports only — no `--raw`/NMS, no
`--dynamic`, no YOLOE). Each folder is a **complete independent CMake project**:
copy any one of them out of this repository and it builds and runs unchanged.
Pre/post-processing replicates the Python pipeline (letterbox with half-to-even
rounding, E2E conf filter without NMS, mask decode with the double threshold,
keypoint mapping and COCO skeleton drawing), and each folder carries its own
CTest unit tests plus an env-gated smoke test — decoupled from the repository's
`tests/` suite and CI.

| Folder | Backend | Task | Extra deps (beyond OpenCV) |
|--------|---------|------|----------------------------|
| [`onnx_det`](onnx_det) | ONNX Runtime (CPU) | detection | onnxruntime release tarball |
| [`onnx_seg`](onnx_seg) | ONNX Runtime (CPU) | segmentation | onnxruntime release tarball |
| [`onnx_pose`](onnx_pose) | ONNX Runtime (CPU) | pose estimation | onnxruntime release tarball |
| [`trt_det`](trt_det) | TensorRT (GPU) | detection | TensorRT + CUDA |
| [`trt_seg`](trt_seg) | TensorRT (GPU) | segmentation | TensorRT + CUDA |
| [`trt_pose`](trt_pose) | TensorRT (GPU) | pose estimation | TensorRT + CUDA |

## Quick start (onnx_det)

```bash
python scripts/export.py --weights weights/yolo26n.safetensors --out yolo26n.onnx  # from the repo root
cmake -S onnx_det -B onnx_det/build -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.30.0
cmake --build onnx_det/build -j
./onnx_det/build/onnx_det yolo26n.onnx traffic.jpg --out out.jpg
./onnx_det/build/onnx_det yolo26n.onnx traffic.mp4  # video -> traffic_out.mp4
ctest --test-dir onnx_det/build                     # unit tests; smoke skips without a model
```

The TRT pair needs `-DTRT_ROOT=/path/to/TensorRT` instead, and models produced
with `--trt [--fp16]`.

## Building everything at once

```bash
cmake -S examples -B examples/build \
  -DONNXRUNTIME_ROOT=... -DTRT_ROOT=...   # folders with missing deps are skipped
cmake --build examples/build -j
```

## Runtime contract (what each binary replicates)

- Input dispatch: image suffixes run the single-image path; anything else (video
  files, stream URLs, an all-digit camera index) runs the per-frame video path
  writing `<source>_out.mp4` (`.avi`/`.mjpg` keep AVI/MJPG) at the source fps,
  sized from the first frame — `--max-frames N` caps it.
- Letterbox: `r = min(imgsz/h, imgsz/w)`, dims rounded with **Python `round()`
  (banker's) semantics**, `INTER_LINEAR` resize, gray-114 pad, BGR→RGB, `/255`
  float32 `(1,3,H,W)` — no mean/std.
- E2E output `(M, 6[+nm])` is already decoded + top-k in the graph: the examples
  filter strictly `conf > threshold` (default 0.25), map boxes back to original
  pixels and draw. **No NMS** (same as `scripts/infer.py` E2E).
- Seg masks: `coeff @ proto` logits (no sigmoid) → bilinear upsample to the
  network size → `>0` binarize → half-open box crop → de-letterbox → bilinear
  resize to the original size → `>0.5` binarize (0/1 uint8).
- Pose: output0 is `(M, 6+nk)` with keypoints already decoded to letterbox
  pixels and sharing the top-k selection; `kpt_shape` (`[K, D]`) comes from the
  ONNX metadata / engine sidecar JSON (`--kpt-shape` overrides), keypoints are
  mapped back and clipped like boxes, and the COCO 17-point skeleton is drawn
  with visibility < 0.5 points skipped.
- TRT fp16 engines: the input tensor is half-precision (converted on the host);
  E2E output0 is fp32, the proto output is half and converted after D2H.
