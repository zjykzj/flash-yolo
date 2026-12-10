# Flash-YOLO

> ⚡ **A super-lightweight, fully independent real-time vision framework — up to 31% fewer
> GFLOPs than YOLO26n, millisecond GPU/CPU inference, and one pipeline from raw dataset to
> TensorRT engine.**
>
> Detection, segmentation, pose and open-vocabulary YOLOE-26 share one trainer, one export path
> and one inference API. No ultralytics runtime dependency; the model, loss and training loop are
> plain PyTorch + NumPy.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-1.9.0-blue.svg" alt="Version 1.9.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://github.com/zjykzj/flash-yolo/actions/workflows/tests.yml"><img src="https://github.com/zjykzj/flash-yolo/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
</p>

<p align="center">
  <img src="assets/demo_det.gif" width="49%" alt="Flash-YOLO detection demo — street traffic">
  <img src="assets/demo_seg.gif" width="49%" alt="Flash-YOLO-seg instance segmentation demo — street traffic">
  <br>
  <em>Flash-YOLO detection (left) and Flash-YOLO-seg instance segmentation (right) on a street clip — 640 input</em>
</p>

**Key features**

- **Up to 31% fewer GFLOPs**: detection 31%, segmentation 18%, pose 22% vs YOLO26n; the detection
  model is 1.97M params / 3.80 GFLOPs @640 (−23% / −31%).
- **Independent and auditable**: Apache-2.0; official YOLO26 checkpoints load with zero mapping
  and run bit-identically; every module is readable on its own.
- **Complete pipeline**: train (single-GPU / DDP) · evaluate (COCO / LVIS / pose) · export
  (ONNX / TensorRT) · infer (image / video / stream).
- **Same-budget benchmarks**: detection, segmentation and pose numbers with their exact protocols
  and reproducible commands in the repo.

COCO val2017, official pycocotools (`scripts/eval.py`), 640 input. E2E = NMS-free default path;
NMS = one-to-many head + NMS. Official rows are Objects365 pretraining + COCO finetuning;
"from scratch" rows use the built-in baseline recipe for 300 epochs — not like for like.

| Model | Training | E2E mAP50-95 | E2E mAP50 | NMS mAP50-95 | NMS mAP50 | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n · official weights | O365 + COCO | **40.27** | 55.80 | **40.89** | 56.87 | 2.57M | 5.48 |
| YOLO26n · this repo | 300 ep from scratch | **37.82** | **53.24** | **38.65** | **54.46** | 2.57M | 5.48 |
| Flash-YOLO · this repo | 300 ep from scratch | **35.14** | **50.15** | **36.09** | **51.56** | 1.97M | 3.80 |
| **Δ (Flash-YOLO vs YOLO26n, same budget)** | | **−2.68 (−7.1%)** | **−3.09 (−5.8%)** | **−2.56 (−6.6%)** | **−2.90 (−5.3%)** | **−0.60M (−23%)** | **−1.68 (−31%)** |

- These are the 300-epoch from-scratch runs (batch 32, nbs 64, fp32, single GPU).

| Model | Training | Box mAP50-95 | Box mAP50 | Mask mAP50-95 | Mask mAP50 | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-seg · official weights | O365 + COCO | **39.67** | 55.48 | **33.67** | 52.76 | 3.13M | 9.3 |
| YOLO26n-seg · this repo | 300 ep from scratch | **37.90** | **53.69** | **32.37** | **51.16** | 3.13M | 9.3 |
| Flash-YOLO-seg · this repo | 300 ep from scratch | **35.05** | **50.74** | **29.98** | **48.14** | 2.53M | 7.6 |
| **Δ (Flash-YOLO-seg vs YOLO26n-seg, same budget)** | | **−2.85 (−7.5%)** | **−2.95 (−5.5%)** | **−2.39 (−7.4%)** | **−3.02 (−5.9%)** | **−0.60M (−19%)** | **−1.7 (−18%)** |

- Official YOLO26n-seg training-time validator records 39.75 / 33.86 (Box / Mask mAP50-95);
  this pipeline reports 39.67 / 33.67 — a ~0.002 metric-implementation difference, not a model
  difference.
- The two from-scratch rows use the same recipe and budget (300 ep, batch 32, nbs 64, fp32);
  model details in [docs/models/flash-yolo-seg.md](docs/en/models/flash-yolo-seg.md).
- Deployment artifacts and provenance: [docs/models/README.md](docs/en/models/README.md).

Pose uses the COCO-pose val2017 protocol (**2,346 images with valid keypoints**, pycocotools
OKS, maxDets=20):

| Model | Training | E2E AP | E2E AP50 | NMS AP | NMS AP50 | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-pose · official weights | O365 + 400 COCO-pose | **0.5687** | **0.8250** | **0.5670** | **0.8280** | 3.68M | 7.6 |
| YOLO26n-pose · this repo | 300 ep from scratch | **0.5529** | **0.8200** | **0.5541** | **0.8249** | 3.68M | 7.6 |
| Flash-YOLO-pose · this repo | 300 ep from scratch | **0.5004** | **0.7832** | **0.5055** | **0.7884** | 3.08M | 5.9 |
| **Δ (Flash-YOLO-pose vs YOLO26n-pose, same budget)** | | **−5.25 (−9.5%)** | **−3.68 (−4.5%)** | **−4.86 (−8.8%)** | **−3.65 (−4.4%)** | **−0.60M (−16%)** | **−1.7 (−22%)** |

- COCO-pose val2017 uses **2,346 images with valid keypoints** (not the 5,000-image detection
  split); pycocotools OKS with maxDets=20. The official pose checkpoint is O365 pretraining +
  400 COCO-pose epochs, so the from-scratch rows are not like-for-like with it.

YOLOE-26 (open-vocabulary, text prompts) evaluates on COCO val2017 and LVIS minival with the
released `yoloe-26n-seg` checkpoint — 640 input, same scoring protocol on both sides (Non-E2E =
o2m + NMS; the fp32 forward is bit-identical):

| Dataset (Non-E2E) | Ours Box | Ours Mask | Ultralytics Box | Ultralytics Mask |
|---|---|---:|---:|---:|
| COCO val2017 | **0.2952** | **0.2407** | 0.2952 | 0.2407 |
| LVIS minival | **0.2218** | **0.1817** | 0.2228 | 0.1826 |

- The official LVIS paper numbers (detection configuration) are n-pf **16.6 E2E / 17.7
  Non-E2E**, text **24.7**, visual **21.9**; the released segmentation checkpoint evaluates at
  0.2228 — a configuration difference, not an implementation gap
  ([docs/en/models/yoloe.md](docs/en/models/yoloe.md) §4).

**Inference latency** — model-only, 640 input (ORT-CPU = Ultra 9 185H (22 threads) · fp32;
TRT 4060 = RTX 4060 Laptop · fp16; TRT 4090 = RTX 4090 · fp16; b8 = batch-8 per-image). Full
protocol and per-model tables: [docs/models/README.md](docs/en/models/README.md).

| Model | ORT-CPU b1 | TRT 4060 fp16 b8 | TRT 4090 fp16 b8 |
|---|---:|---:|---:|
| YOLO26n | 19.5 ms | 0.606 ms | 0.161 ms |
| Flash-YOLO | 16.2 ms | 0.535 ms | 0.142 ms |
| Δ | −17% | −12% | −12% |
| YOLO26n-seg | 26.7 ms | 0.791 ms | 0.194 ms |
| Flash-YOLO-seg | 26.6 ms | 0.702 ms | 0.179 ms |
| Δ | ≈0% | −11% | −8% |
| YOLO26n-pose | 27.1 ms | 1.26 ms | 0.177 ms |
| Flash-YOLO-pose | 22.4 ms | 1.22 ms | 0.168 ms |
| Δ | −17% | −3% | −5% |

- ORT-CPU b1 = Ultra 9 185H (22 threads) · ONNX Runtime 1.29 fp32 · fixed batch-1 graph ·
  three-round best-case min (single rounds drift under laptop thermal throttling).
- 4060 cells are laptop TRT 11.4 fp16; RTX 4090 cells: TensorRT 11.4.0.106 / driver 580.76.05 /
  24 GB. Full protocol in the model pages.

## Table of Contents

- [Supported Models](#supported-models)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Detection](#detection)
  - [Segmentation](#segmentation)
  - [Pose](#pose)
  - [Open-Vocabulary (YOLOE-26)](#open-vocabulary-yoloe-26)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

## Supported Models

| Architecture | Task | Scale | Params | GFLOPs | Notes |
|---|---|---|---:|---:|---|
| YOLO26 | detection | n / s / m / l / x | 2.57M (n) | 5.48 (n) | official n checkpoint + from-scratch n validated |
| YOLO26-seg | segmentation | n / s / m / l / x | 3.13M (n) | 9.3 (n) | Box + Mask, COCO polygons / YOLO-seg txt |
| YOLO26-pose | pose estimation (COCO 17 keypoints) | n / s / m / l / x | 3.68M (n) | 7.6 (n) | official checkpoints, bit-identical forward; 300-epoch from-scratch validated |
| Flash-YOLO | detection | flash | 1.97M | 3.80 | this repo's lightweight design |
| Flash-YOLO-seg | segmentation | flash | 2.53M | 7.6 | same backbone/neck, Segment26 head |
| Flash-YOLO-pose | pose estimation (COCO 17 keypoints) | flash | 3.08M | 5.9 | same backbone/neck, Pose26 head; 300-epoch from-scratch E2E 0.5004 |
| YOLOv3-tiny / -SiLU | detection | tiny | 8.85M | 5.56 @416 | darknet-compatible; official `.weights` for the original variant |
| YOLOE-26 | open-vocab segmentation (pf / text / visual prompts) | n / s / m / l / x | 7.84M (n) | 16.0 (n) | official checkpoints (pf + text/visual modes), bit-identical forward |

YOLOv3-tiny reference: official darknet weights evaluate at 17.16 / 35.90 (mAP50-95 / mAP50)
@640 through this pipeline. From-scratch 300-epoch runs at 416 reach **16.15 / 29.93** with the
current default recipe (SiLU + `--obj-iou-target`). See
[docs/models/yolov3-tiny.md](docs/en/models/yolov3-tiny.md).

> YOLOv3-tiny's canonical input is **416** (darknet; the GFLOPs column is measured there).
> `config/train.yaml` keeps `imgsz: 640` for every architecture, so the v3 protocol needs
> `--imgsz 416` explicitly; from-scratch at 640 would also want re-clustered anchors.

YOLO26-pose reference: official `yolo26n-pose` weights through this pipeline reach pose AP
**0.5687** / AP50 **0.8250** on COCO-pose val2017 (2,346 images; E2E; NMS 0.5670 / 0.8280),
against E2E 0.572 / 0.833 and NMS 0.570 / 0.831 for Ultralytics on the same data. The official
pose checkpoint is O365 detection pretraining + 400 COCO-pose epochs; from-scratch runs are not
like-for-like. The 300-epoch from-scratch baseline reaches E2E 0.5529 / NMS 0.5541. See
[docs/en/models/yolo26-pose.md](docs/en/models/yolo26-pose.md).

Flash-YOLO-pose (flash-yolo backbone/neck + Pose26 head, 3.08M / 5.9 GFLOPs) reaches E2E
**0.5004** / NMS **0.5055** after 300 epochs from scratch, about 5 AP below yolo26n-pose at the
same budget with 16% fewer parameters. See
[docs/en/models/flash-yolo-pose.md](docs/en/models/flash-yolo-pose.md).

## Installation

**Requirements:** Python 3.12 · PyTorch 2.x · NumPy · OpenCV. The core runtime is PyTorch + NumPy;
ONNX Runtime and TensorRT are only needed for the corresponding deployment engines.

```bash
git clone https://github.com/zjykzj/flash-yolo.git
cd flash-yolo
pip install -r requirements.txt
```

Optional development setup — runs the test suite and converts official checkpoints:

```bash
pip install -r requirements-dev.txt   # adds pytest + ultralytics (dev-time reference only)
python model/summary.py --model flash-yolo   # architecture sanity check, no data needed
pytest tests/ -q
```

A verified environment (Python 3.12, CUDA 13, TensorRT 11.4) is available as a Docker image:

```bash
docker build -t flash-yolo:dev .
docker/run.sh                          # interactive shell, repo mounted at /workspace
docker/run.sh pytest tests/            # run any command inside the container
```

See [docs/docker.md](docs/en/docker.md) for host requirements (NVIDIA driver ≥ 580, nvidia-container-toolkit).

## Quick Start

From a clean checkout to an annotated image — no dataset preparation, no training required.

```bash
# 1) download the checkpoint (--self all fetches every released weight)
python scripts/download_weights.py --self flash-yolo-e300-640

# 2) run inference on the bundled sample
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --image assets/traffic.jpg

# 3) open the result
# -> runs/predict/predictN/traffic.jpg   (annotated image)
# -> runs/predict/predictN/labels/traffic.txt
```

Segmentation works the same way — download `flash-yolo-seg-e300-640.safetensors`
(`python scripts/download_weights.py --self flash-yolo-seg-e300-640`) and the instance masks
are overlaid:

```bash
python scripts/infer.py --weights flash-yolo-seg-e300-640.safetensors \
    --image assets/traffic.jpg
```

Video, camera and RTSP streams are supported by the same script:

```bash
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --video /path/to/video.mp4
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --video 0 --max-frames 300        # camera index / live stream
```

One-command export to ONNX (add `--trt` for a TensorRT engine):

```bash
python scripts/export.py --weights flash-yolo-e300-640.safetensors
# -> runs/export/flash-yolo-e300-640.onnx
```

Other released checkpoints and their metrics: [docs/models/README.md](docs/en/models/README.md)
(or browse all assets on the [Releases](https://github.com/zjykzj/flash-yolo/releases) page).

## Usage

All tasks read datasets through the same descriptor mechanism. Point `--data coco` at your local
dataset root once:

```bash
cp config/datasets/coco.yaml config/datasets/local/coco.yaml   # then edit `path:`
```

YOLO-format descriptors, segmentation labels and conversions are covered in
[docs/datasets/README.md](docs/en/datasets/README.md).

### Detection

Supported architectures: **YOLO26** (n/s/m/l/x), **Flash-YOLO**, **YOLOv3-tiny / -SiLU**.

**Train**

```bash
# Flash-YOLO — this repo's lightweight architecture
python scripts/train.py --data coco --model flash-yolo --name flash-coco-e300 --batch 32 --workers 8

# YOLO26 (n by default; --scale s/m/l/x for other sizes)
python scripts/train.py --data coco --model yolo26 --name yolo26n-coco-e300 --batch 32 --workers 8

# multi-GPU DDP: --batch is the GLOBAL batch (16 per GPU here), --workers is per GPU
python scripts/train.py --data coco --device 0,1 --batch 32 --workers 8

# resume (works across GPU counts / devices)
python scripts/train.py --data coco --device 0,1 --resume runs/train/train-<name>/resume.pt
```

Runs land in `runs/train/train-<name>/` (`best/last.safetensors`, `results.csv`, `diag/`, `samples/`).
From-scratch / finetune / DDP details: [docs/pipeline/train.md](docs/en/pipeline/train.md).

**Evaluate**

```bash
python scripts/eval.py --weights flash-yolo-e300-640.safetensors --data coco
# after exporting: evaluate the ONNX graph
python scripts/eval.py --weights flash-yolo-e300-640.onnx --engine onnx --data coco
# E2E (NMS-free) by default; add --nms for the one-to-many + NMS path.
```

`--split`, `--limit`, `--imgsz` and metric details: [docs/pipeline/eval.md](docs/en/pipeline/eval.md).

**Export**

```bash
python scripts/export.py --weights flash-yolo-e300-640.safetensors --out flash-yolo-e300-640.onnx --trt
# --fp16 for half precision; --dynamic for a dynamic batch axis.

# run the exported graph
python scripts/infer.py --weights flash-yolo-e300-640.onnx --engine onnx --image assets/traffic.jpg
python scripts/infer.py --weights flash-yolo-e300-640.engine --engine trt --image assets/traffic.jpg
```

`scripts/infer.py` and `scripts/eval.py` consume exported ONNX / TensorRT files with
`--engine onnx|trt`; TensorRT engines are bound to the build machine's GPU + TensorRT version.
ONNX / TensorRT options and output contracts: [docs/pipeline/export.md](docs/en/pipeline/export.md).

**Infer**

```bash
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --image assets/traffic.jpg          # file or directory
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --video 0 --max-frames 300          # file / RTSP URL / camera index
```

Full engine and output notes: [docs/pipeline/infer.md](docs/en/pipeline/infer.md).

<p align="center">
  <img src="assets/traffic_det.jpg" width="49%" alt="flash-yolo detections — street traffic">
  <img src="assets/baseball_det.jpg" width="49%" alt="flash-yolo detections — baseball">
  <br>
  <em>Detections by the 300-epoch Flash-YOLO checkpoint — COCO val2017 samples, 640 input</em>
</p>

### Segmentation

Supported architectures: **YOLO26-seg** (n/s/m/l/x), **Flash-YOLO-seg**.

**Data**

COCO polygon annotations and YOLO-seg txt rows (`cls x1 y1 ...`) are both accepted; bbox-only
rows fall back to rectangles. Format details and the COCO converter:
[docs/datasets/README.md](docs/en/datasets/README.md).

**Train**

```bash
python scripts/train.py --data coco --model yolo26-seg --name seg-coco --batch 32 --workers 8
python scripts/train.py --data coco --model flash-yolo-seg --name flash-seg --batch 32 --workers 8
```

Segmentation memory/throughput notes (`--mask-ratio`, `--overlap-mask`, batch sizing):
[docs/pipeline/train.md](docs/en/pipeline/train.md).

**Evaluate** — checkpoints produce Box and Mask tables automatically:

```bash
python scripts/eval.py --weights flash-yolo-seg-e300-640.safetensors --data coco
```

**Export** — the model has two outputs (detections + mask prototypes):

```bash
python scripts/export.py --weights flash-yolo-seg-e300-640.safetensors --trt
```

**Infer** — masks are overlaid on the image; labels are written as normalized polygons:

```bash
python scripts/infer.py --weights flash-yolo-seg-e300-640.safetensors \
    --image assets/traffic.jpg
```

Full engine and output notes: [docs/pipeline/infer.md](docs/en/pipeline/infer.md).

<p align="center">
  <img src="assets/traffic_seg.jpg" width="49%" alt="flash-yolo-seg instance segmentation — street traffic">
  <img src="assets/baseball_seg.jpg" width="49%" alt="flash-yolo-seg instance segmentation — baseball">
  <br>
  <em>Instance segmentation by the 300-epoch Flash-YOLO-seg checkpoint — same COCO val2017 samples, 640 input</em>
</p>

### Pose

Supported architectures: **YOLO26-pose** (n/s/m/l/x) and **Flash-YOLO-pose** (single
`flash`).

**Data**

COCO keypoints JSON (`person_keypoints_*.json`, 17 points, `nc=1`) with the
`config/datasets/coco-pose.yaml` descriptor template; copy it to `local/` and point it at your
dataset:

```bash
cp config/datasets/coco-pose.yaml config/datasets/local/coco-pose.yaml   # then edit `path:`
```

YOLO-pose txt labels (`cls xc yc w h px py v ...`, D=2/D=3) are also supported for training,
evaluation and inference. Keypoint descriptor fields (`kpt_shape`, `flip_idx`, `skeleton`) and
the txt format: [docs/datasets/README.md](docs/en/datasets/README.md). The COCO-pose val
protocol is **2,346 images with valid keypoints**, not the 5,000-image detection split.

**Train**

```bash
# YOLO26-pose from scratch (default recipe)
python scripts/train.py --data coco-pose --model yolo26-pose \
    --name yolo26n-pose-coco --batch 32 --device 0 --no-amp

# Flash-YOLO-pose from scratch (default recipe)
python scripts/train.py --data coco-pose --model flash-yolo-pose \
    --name flash-pose --batch 32 --device 0 --no-amp
```

Official-weight finetuning, the official COCO-pose recipe, losses (keypoint / kobj / RLE) and
weight conversion: [docs/en/models/yolo26-pose.md](docs/en/models/yolo26-pose.md).

**Evaluate**

```bash
python scripts/eval.py --weights yolo26n-pose.safetensors --data coco-pose
# E2E (NMS-free) by default; add --nms for the one-to-many + NMS path.
```

**Export**

```bash
python scripts/export.py --weights yolo26n-pose.safetensors --trt --fp16
# default E2E single output (B,300,57); --raw emits the decoded (B,56,8400) graph.
```

**Infer**

```bash
python scripts/infer.py --weights yolo26n-pose.safetensors \
    --image /path/to/person.jpg --data coco-pose
# draws the skeleton and writes YOLO-pose labels
```

Flash-YOLO-pose structure and metrics: [docs/en/models/flash-yolo-pose.md](docs/en/models/flash-yolo-pose.md).

<p align="center">
  <img src="assets/traffic_pose.jpg" width="49%" alt="flash-yolo-pose keypoint estimation — street traffic">
  <img src="assets/baseball_pose.jpg" width="49%" alt="flash-yolo-pose keypoint estimation — baseball">
  <br>
  <em>Pose estimation by the 300-epoch Flash-YOLO-pose checkpoint — same COCO val2017 samples, 640 input</em>
</p>

### Open-Vocabulary (YOLOE-26)

Supported architecture: **YOLOE-26** (n/s/m/l/x) — detection and instance segmentation with
three prompt modes: **prompt-free (pf)**, **text** and **visual prompts**.

**Prerequisites**

Official checkpoint conversion and the MobileCLIP2-B text encoder are documented in
[docs/en/models/yoloe.md](docs/en/models/yoloe.md); the commands below use the converted
weight names.

**Train** — PE linear probing / full fine-tuning (text mode, from the official text weights):

```bash
python scripts/train.py --data coco --model yoloe-26 --scale n --pe \
    --weights yoloe-26n-seg.safetensors --epochs 10 --batch 32 --lr0 0.1
python scripts/train.py --data coco --model yoloe-26 --scale n --full-finetune \
    --weights yoloe-26n-seg.safetensors --epochs 10 --batch 32 --lr0 0.001
```

**Evaluate** — pf uses the vocab mapping; text mode uses the dataset names as prompts:

```bash
python scripts/eval.py --weights yoloe-26n-seg-pf.safetensors --data coco
python scripts/eval.py --weights yoloe-26n-seg.safetensors --data coco
```

**Export** — prompts fused into the cls conv — class-locked single-input ONNX / TensorRT:

```bash
python scripts/export.py --weights yoloe-26n-seg.safetensors \
    --classes "person, bicycle, car" --trt [--fp16]
```

**Infer**:

```bash
# prompt-free E2E
python scripts/infer.py --weights yoloe-26n-seg-pf.safetensors \
    --image assets/traffic.jpg

# text prompts (arbitrary class names)
python scripts/infer.py --weights yoloe-26n-seg.safetensors \
    --image assets/traffic.jpg --classes "person, bicycle, car"
```

Visual prompts, PE / full-FT details, LVIS protocol and latency:
[docs/en/models/yoloe.md](docs/en/models/yoloe.md).

<p align="center">
  <img src="assets/traffic_yoloe.jpg" width="49%" alt="yoloe-26 open-vocabulary detection and instance segmentation — street traffic">
  <img src="assets/baseball_yoloe.jpg" width="49%" alt="yoloe-26 open-vocabulary detection and instance segmentation — baseball">
  <br>
  <em>Open-vocabulary detection + instance masks by the YOLOE-26 PE output (COCO 80 classes,
  class-locked) — same COCO val2017 samples, 640 input</em>
</p>

## Documentation

The full manual starts at [docs/README.md](docs/en/README.md): train / val / export / infer / dataset /
docker / FAQ, released weights and latency ([docs/models/README.md](docs/en/models/README.md)),
per-architecture specs (YOLO26 / -seg / -pose, Flash-YOLO / -seg / -pose, YOLOv3-tiny,
YOLOE-26), and the verification evidence against the official implementation
([docs/development/alignment.md](docs/en/development/alignment.md)).

## Contributing

Issues and pull requests are welcome. For substantial changes, please open an issue first so the
approach can be discussed before implementation.

### Development setup

```bash
pip install -r requirements-dev.txt   # pytest + ultralytics (dev-time reference only)
pytest tests/ -q                      # CPU core suite — the same command CI runs
```

Some suites are gated by environment variables:

```bash
FLASH_YOLO_SMOKE=1 pytest tests/test_train_smoke.py -q   # end-to-end train/export smoke, CPU ~2-5 min
FLASH_YOLO_REPRO=1 pytest tests/test_train_repro.py -q   # bit-reproducible training (GPU recommended)
FLASH_YOLO_DDP=1   pytest tests/test_distributed.py -q   # 2-process CPU gloo DDP
FLASH_YOLO_TRT=1   pytest tests/test_yoloe_trt.py -q      # YOLOE-26 TensorRT acceptance (4 engine builds @320)
```

Please keep the independent-module structure and add tests for behavior changes. Do not copy code
from the upstream repository (AGPL-3.0) — [CONTRIBUTING.md](CONTRIBUTING.md) describes
the full workflow and review expectations.

## Citation

If you use the YOLO26 architecture or its training recipe in your work, please cite the YOLO26
paper. The YOLOE-26 variant is the open-vocabulary extension (text / visual / prompt-free
prompts) — cite the YOLOE paper when using it. The YOLOv3-tiny variant follows the original
YOLOv3 design (darknet cfg / `.weights`) — cite the YOLOv3 paper when referring to that
architecture.

```bibtex
@article{jocher2026yolo26,
  title   = {Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models},
  author  = {Jocher, Glenn and Qiu, Jing and Liu, Mengyu and Lyu, Shuai and Akyon, Fatih Cagatay and Kalfaoglu, Muhammet Esat},
  journal = {arXiv preprint arXiv:2606.03748},
  year    = {2026},
  doi     = {10.48550/arXiv.2606.03748},
  url     = {https://arxiv.org/abs/2606.03748}
}
```

```bibtex
@article{wang2025yoloe,
  title   = {YOLOE: Real-Time Seeing Anything},
  author  = {Wang, Ao and Liu, Lihao and Chen, Hui and Lin, Zijia and Han, Jungong and Ding, Guiguang},
  journal = {arXiv preprint arXiv:2503.07465},
  year    = {2025},
  doi     = {10.48550/arXiv.2503.07465},
  url     = {https://arxiv.org/abs/2503.07465}
}
```

```bibtex
@article{redmon2018yolov3,
  title   = {YOLOv3: An Incremental Improvement},
  author  = {Redmon, Joseph and Farhadi, Ali},
  journal = {arXiv preprint arXiv:1804.02767},
  year    = {2018},
  doi     = {10.48550/arXiv.1804.02767},
  url     = {https://arxiv.org/abs/1804.02767}
}
```

## License

The code is licensed under **Apache-2.0** — see [LICENSE](LICENSE) for details.
