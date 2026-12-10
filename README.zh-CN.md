# Flash-YOLO

> ⚡ **超轻量、完全独立的实时视觉框架——GFLOPs 比 YOLO26n 最多低 31%，GPU/CPU 毫秒级推理，
> 一条从原始数据集到 TensorRT 引擎的完整流水线。**
>
> 检测、分割、姿态与开放词汇 YOLOE-26 共用同一套训练器、导出路径和推理 API；
> 无 ultralytics 运行时依赖，模型 / 损失 / 训练循环为纯 PyTorch + NumPy。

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
  <em>Flash-YOLO 检测（左）与 Flash-YOLO-seg 实例分割（右），同一段街景视频——640 输入</em>
</p>

**核心特性**

- **GFLOPs 最多低 31%**：检测 / 分割 / 姿态分别比 YOLO26n 低 31% / 18% / 22%；检测模型
  1.97M 参数 / 3.80 GFLOPs @640（−23% / −31%）。
- **独立可审计**：Apache-2.0；官方 YOLO26 权重零映射加载并逐位一致；每个模块可独立阅读。
- **完整流水线**：训练（单卡 / DDP）· 评估（COCO / LVIS / pose）· 导出（ONNX / TensorRT）·
  推理（图片 / 视频 / 流）。
- **同预算基准**：检测、分割、姿态数字及其精确口径与可复现命令均在仓库内。

COCO val2017，官方 pycocotools（`scripts/eval.py`），640 输入。E2E = NMS-free 默认路径；
NMS = one-to-many 头 + NMS。官方行为 Objects365 预训练 + COCO 微调；
"from scratch" 行使用内置基线配方训练 300 轮——与官方不是 like for like。

| 模型 | 训练 | E2E mAP50-95 | E2E mAP50 | NMS mAP50-95 | NMS mAP50 | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n · 官方权重 | O365 + COCO | **40.27** | 55.80 | **40.89** | 56.87 | 2.57M | 5.48 |
| YOLO26n · 本仓库 | 从零 300 轮 | **37.82** | **53.24** | **38.65** | **54.46** | 2.57M | 5.48 |
| Flash-YOLO · 本仓库 | 从零 300 轮 | **35.14** | **50.15** | **36.09** | **51.56** | 1.97M | 3.80 |
| **Δ（Flash-YOLO vs YOLO26n，同预算）** | | **−2.68（−7.1%）** | **−3.09（−5.8%）** | **−2.56（−6.6%）** | **−2.90（−5.3%）** | **−0.60M（−23%）** | **−1.68（−31%）** |

- 以上为 300 轮从零训练（batch 32、nbs 64、fp32、单卡）。

| 模型 | 训练 | Box mAP50-95 | Box mAP50 | Mask mAP50-95 | Mask mAP50 | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-seg · 官方权重 | O365 + COCO | **39.67** | 55.48 | **33.67** | 52.76 | 3.13M | 9.3 |
| YOLO26n-seg · 本仓库 | 从零 300 轮 | **37.90** | **53.69** | **32.37** | **51.16** | 3.13M | 9.3 |
| Flash-YOLO-seg · 本仓库 | 从零 300 轮 | **35.05** | **50.74** | **29.98** | **48.14** | 2.53M | 7.6 |
| **Δ（Flash-YOLO-seg vs YOLO26n-seg，同预算）** | | **−2.85（−7.5%）** | **−2.95（−5.5%）** | **−2.39（−7.4%）** | **−3.02（−5.9%）** | **−0.60M（−19%）** | **−1.7（−18%）** |

- 官方 YOLO26n-seg 的训练期 validator 记录 39.75 / 33.86（Box / Mask mAP50-95）；
  本管线报告 39.67 / 33.67——约 0.002 的差是指标实现差异，不是模型差异。
- 两个从零行使用同一配方与预算（300 轮、batch 32、nbs 64、fp32）；
  模型细节见 [docs/zh/models/flash-yolo-seg.md](docs/zh/models/flash-yolo-seg.md)。
- 部署产物与出处：[docs/zh/models/README.md](docs/zh/models/README.md)。

Pose 使用 COCO-pose val2017 协议（**2,346 张有有效关键点的图**，pycocotools OKS，
maxDets=20）：

| 模型 | 训练 | E2E AP | E2E AP50 | NMS AP | NMS AP50 | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-pose · 官方权重 | O365 + 400 COCO-pose | **0.5687** | **0.8250** | **0.5670** | **0.8280** | 3.68M | 7.6 |
| YOLO26n-pose · 本仓库 | 从零 300 轮 | **0.5529** | **0.8200** | **0.5541** | **0.8249** | 3.68M | 7.6 |
| Flash-YOLO-pose · 本仓库 | 从零 300 轮 | **0.5004** | **0.7832** | **0.5055** | **0.7884** | 3.08M | 5.9 |
| **Δ（Flash-YOLO-pose vs YOLO26n-pose，同预算）** | | **−5.25（−9.5%）** | **−3.68（−4.5%）** | **−4.86（−8.8%）** | **−3.65（−4.4%）** | **−0.60M（−16%）** | **−1.7（−22%）** |

- COCO-pose val2017 只评估 **2,346 张有有效关键点的图**（不是检测的 5,000 张）；pycocotools
  OKS，maxDets=20。官方 pose checkpoint 是 O365 预训练 + 400 轮 COCO-pose，从零行与其
  不是 like-for-like。

YOLOE-26（开放词汇，文本 prompt）用发布的 `yoloe-26n-seg` checkpoint 评估 COCO val2017 与
LVIS minival——640 输入，两侧同一打分协议（Non-E2E = o2m + NMS；fp32 前向逐位一致）：

| 数据集（Non-E2E） | 本仓库 Box | 本仓库 Mask | Ultralytics Box | Ultralytics Mask |
|---|---|---:|---:|---:|
| COCO val2017 | **0.2952** | **0.2407** | 0.2952 | 0.2407 |
| LVIS minival | **0.2218** | **0.1817** | 0.2228 | 0.1826 |

- 官方论文 LVIS 数字（检测配置）为 n-pf **16.6 E2E / 17.7 Non-E2E**、文本 **24.7**、视觉
  **21.9**；发布的 seg checkpoint 评分为 0.2228——是配置差异而非实现差距
  （[docs/zh/models/yoloe.md](docs/zh/models/yoloe.md) §4）。

**推理延迟**——model-only，640 输入（ORT-CPU = Ultra 9 185H（22 线程） · fp32；
TRT 4060 = RTX 4060 Laptop · fp16；TRT 4090 = RTX 4090 · fp16；b8 = batch 8 每图平均）。
完整口径与逐模型表格：[docs/zh/models/README.md](docs/zh/models/README.md)。

| 模型 | ORT-CPU b1 | TRT 4060 fp16 b8 | TRT 4090 fp16 b8 |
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

- ORT-CPU b1 = Ultra 9 185H（22 线程） · ONNX Runtime 1.29 fp32 · b1 固定图 · 三轮
  best-case min（笔记本散热降频下单轮漂移明显）。
- 4060 为笔记本 TRT 11.4 fp16；RTX 4090 单元格：TensorRT 11.4.0.106 / 驱动 580.76.05 /
  24 GB。完整口径见各模型页。

## 目录

- [支持模型](#支持模型)
- [安装](#安装)
- [快速开始](#快速开始)
- [用法](#用法)
  - [检测](#检测)
  - [分割](#分割)
  - [姿态估计](#姿态估计)
  - [开放词汇（YOLOE-26）](#开放词汇yoloe-26)
- [文档](#文档)
- [贡献](#贡献)
- [引用](#引用)
- [许可](#许可)

## 支持模型

| 架构 | 任务 | 档位 | Params | GFLOPs | 备注 |
|---|---|---|---:|---:|---|
| YOLO26 | 检测 | n / s / m / l / x | 2.57M (n) | 5.48 (n) | 官方 n 档 checkpoint + 本仓库 n 档从零已验证 |
| YOLO26-seg | 分割 | n / s / m / l / x | 3.13M (n) | 9.3 (n) | Box + Mask，COCO 多边形 / YOLO-seg txt |
| YOLO26-pose | 姿态估计（COCO 17 关键点） | n / s / m / l / x | 3.68M (n) | 7.6 (n) | 官方权重前向逐位一致；300 轮从零已验证 |
| Flash-YOLO | 检测 | flash | 1.97M | 3.80 | 本仓库的轻量设计 |
| Flash-YOLO-seg | 分割 | flash | 2.53M | 7.6 | 同 backbone/neck，Segment26 头 |
| Flash-YOLO-pose | 姿态估计（COCO 17 关键点） | flash | 3.08M | 5.9 | 同 backbone/neck，Pose26 头；300 轮从零 E2E 0.5004 |
| YOLOv3-tiny / -SiLU | 检测 | tiny | 8.85M | 5.56 @416 | darknet 兼容；官方 `.weights` 只配原版 |
| YOLOE-26 | 开放词汇分割（pf / 文本 / 视觉提示词） | n / s / m / l / x | 7.84M (n) | 16.0 (n) | 官方 checkpoint（-pf 与文本/视觉模式），前向逐位一致 |

YOLOv3-tiny 参考：官方 darknet 权重经本管线在 @640 评估为 17.16 / 35.90（mAP50-95 / mAP50）。
从零 300 轮在 416 用当前默认配方（SiLU + `--obj-iou-target`）达到 **16.15 / 29.93**。详见
[docs/zh/models/yolov3-tiny.md](docs/zh/models/yolov3-tiny.md)。

> YOLOv3-tiny 的规范输入是 **416**（darknet；GFLOPs 列在该尺寸测量）。
> `config/train.yaml` 对所有架构保留 `imgsz: 640`，所以 v3 协议需要显式 `--imgsz 416`；
> 从零训练用 640 还应重聚类锚点。

YOLO26-pose 参考：官方 `yolo26n-pose` 权重经本管线在 COCO-pose val2017（2,346 图）达到
pose AP **0.5687** / AP50 **0.8250**（E2E；NMS 0.5670 / 0.8280），同数据 ultralytics 为
E2E 0.572 / 0.833、NMS 0.570 / 0.831。官方 pose checkpoint 是 O365 检测预训练 + COCO-pose
400 轮；从零训练不是 like-for-like。从零 300 轮 E2E 0.5529 / NMS 0.5541。详见
[docs/zh/models/yolo26-pose.md](docs/zh/models/yolo26-pose.md)。

Flash-YOLO-pose（flash-yolo backbone/neck + Pose26 头，3.08M / 5.9 GFLOPs）从零 300 轮达到
E2E **0.5004** / NMS **0.5055**，同预算下比 yolo26n-pose 低约 5 AP，参数少 16%。见
[docs/zh/models/flash-yolo-pose.md](docs/zh/models/flash-yolo-pose.md)。

## 安装

**要求：** Python 3.12 · PyTorch 2.x · NumPy · OpenCV。核心运行时为 PyTorch + NumPy；
ONNX Runtime 与 TensorRT 仅对应部署引擎需要。

```bash
git clone https://github.com/zjykzj/flash-yolo.git
cd flash-yolo
pip install -r requirements.txt
```

可选开发环境——跑测试套件与官方 checkpoint 转换：

```bash
pip install -r requirements-dev.txt   # adds pytest + ultralytics (dev-time reference only)
python model/summary.py --model flash-yolo   # 结构自检，无需数据
pytest tests/ -q
```

已验证环境（Python 3.12、CUDA 13、TensorRT 11.4）以 Docker 镜像提供：

```bash
docker build -t flash-yolo:dev .
docker/run.sh                          # 交互式 shell，仓库挂载在 /workspace
docker/run.sh pytest tests/            # 在容器内执行任意命令
```

宿主要求（NVIDIA 驱动 ≥ 580、nvidia-container-toolkit）见
[docs/zh/docker.md](docs/zh/docker.md)。

## 快速开始

从干净 checkout 到带标注的图片——无需准备数据集、无需训练。

```bash
# 1) 下载权重（--self all 一次下载全部已发布权重）
python scripts/download_weights.py --self flash-yolo-e300-640

# 2) 对内置样例跑推理
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --image assets/traffic.jpg

# 3) 打开结果
# -> runs/predict/predictN/traffic.jpg   （标注图片）
# -> runs/predict/predictN/labels/traffic.txt
```

分割用法相同——下载 `flash-yolo-seg-e300-640.safetensors`
（`python scripts/download_weights.py --self flash-yolo-seg-e300-640`），实例掩码直接叠加：

```bash
python scripts/infer.py --weights flash-yolo-seg-e300-640.safetensors \
    --image assets/traffic.jpg
```

同一个脚本支持视频、相机与 RTSP 流：

```bash
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --video /path/to/video.mp4
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --video 0 --max-frames 300        # 相机索引 / 实时流
```

一行命令导出 ONNX（加 `--trt` 出 TensorRT 引擎）：

```bash
python scripts/export.py --weights flash-yolo-e300-640.safetensors
# -> runs/export/flash-yolo-e300-640.onnx
```

其他已发布 checkpoint 及其指标：[docs/zh/models/README.md](docs/zh/models/README.md)
（或到 [Releases](https://github.com/zjykzj/flash-yolo/releases) 页面浏览全部资产）。

## 用法

所有任务通过同一描述符机制读数据。先把 `--data coco` 指到本地数据集根：

```bash
cp config/datasets/coco.yaml config/datasets/local/coco.yaml   # 然后编辑 `path:`
```

YOLO 格式描述符、分割标注与转换见
[docs/zh/datasets/README.md](docs/zh/datasets/README.md)。

### 检测

支持的架构：**YOLO26**（n/s/m/l/x）、**Flash-YOLO**、**YOLOv3-tiny / -SiLU**。

**训练**

```bash
# Flash-YOLO——本仓库的轻量架构
python scripts/train.py --data coco --model flash-yolo --name flash-coco-e300 --batch 32 --workers 8

# YOLO26（默认 n 档；其他档位 --scale s/m/l/x）
python scripts/train.py --data coco --model yolo26 --name yolo26n-coco-e300 --batch 32 --workers 8

# 多卡 DDP：--batch 是全局 batch（此处每卡 16），--workers 是每卡
python scripts/train.py --data coco --device 0,1 --batch 32 --workers 8

# 续训（可跨卡数 / 跨设备）
python scripts/train.py --data coco --device 0,1 --resume runs/train/train-<name>/resume.pt
```

产物落在 `runs/train/train-<name>/`（`best/last.safetensors`、`results.csv`、`diag/`、`samples/`）。
从零 / 微调 / DDP 细节：[docs/zh/pipeline/train.md](docs/zh/pipeline/train.md)。

**评估**

```bash
python scripts/eval.py --weights flash-yolo-e300-640.safetensors --data coco
# 导出后：评估 ONNX 图
python scripts/eval.py --weights flash-yolo-e300-640.onnx --engine onnx --data coco
# 默认 E2E（NMS-free）；加 --nms 走 one-to-many + NMS 路径。
```

`--split`、`--limit`、`--imgsz` 与指标细节：[docs/zh/pipeline/eval.md](docs/zh/pipeline/eval.md)。

**导出**

```bash
python scripts/export.py --weights flash-yolo-e300-640.safetensors --out flash-yolo-e300-640.onnx --trt
# --fp16 半精度；--dynamic 动态 batch 轴。

# 直接运行导出的图
python scripts/infer.py --weights flash-yolo-e300-640.onnx --engine onnx --image assets/traffic.jpg
python scripts/infer.py --weights flash-yolo-e300-640.engine --engine trt --image assets/traffic.jpg
```

`scripts/infer.py` 与 `scripts/eval.py` 都通过 `--engine onnx|trt` 消费导出的 ONNX /
TensorRT 文件；TensorRT 引擎绑定构建机的 GPU + TensorRT 版本。
ONNX / TensorRT 选项与输出契约：[docs/zh/pipeline/export.md](docs/zh/pipeline/export.md)。

**推理**

```bash
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --image assets/traffic.jpg          # 文件或目录
python scripts/infer.py --weights flash-yolo-e300-640.safetensors \
    --video 0 --max-frames 300          # 文件 / RTSP URL / 相机索引
```

完整引擎与输出说明：[docs/zh/pipeline/infer.md](docs/zh/pipeline/infer.md)。

<p align="center">
  <img src="assets/traffic_det.jpg" width="49%" alt="flash-yolo detections — street traffic">
  <img src="assets/baseball_det.jpg" width="49%" alt="flash-yolo detections — baseball">
  <br>
  <em>300 轮 Flash-YOLO checkpoint 的检测结果——COCO val2017 样例，640 输入</em>
</p>

### 分割

支持的架构：**YOLO26-seg**（n/s/m/l/x）、**Flash-YOLO-seg**。

**数据**

COCO 多边形标注与 YOLO-seg txt 行（`cls x1 y1 ...`）都接受；纯 bbox 行回退为矩形。
格式细节与 COCO 转换器：[docs/zh/datasets/README.md](docs/zh/datasets/README.md)。

**训练**

```bash
python scripts/train.py --data coco --model yolo26-seg --name seg-coco --batch 32 --workers 8
python scripts/train.py --data coco --model flash-yolo-seg --name flash-seg --batch 32 --workers 8
```

分割显存/吞吐说明（`--mask-ratio`、`--overlap-mask`、batch 选型）：
[docs/zh/pipeline/train.md](docs/zh/pipeline/train.md)。

**评估**——checkpoint 自动产出 Box 与 Mask 两张表：

```bash
python scripts/eval.py --weights flash-yolo-seg-e300-640.safetensors --data coco
```

**导出**——模型双输出（检测 + 掩码原型）：

```bash
python scripts/export.py --weights flash-yolo-seg-e300-640.safetensors --trt
```

**推理**——掩码叠加在图上；标签写成归一化多边形：

```bash
python scripts/infer.py --weights flash-yolo-seg-e300-640.safetensors \
    --image assets/traffic.jpg
```

完整引擎与输出说明：[docs/zh/pipeline/infer.md](docs/zh/pipeline/infer.md)。

<p align="center">
  <img src="assets/traffic_seg.jpg" width="49%" alt="flash-yolo-seg instance segmentation — street traffic">
  <img src="assets/baseball_seg.jpg" width="49%" alt="flash-yolo-seg instance segmentation — baseball">
  <br>
  <em>300 轮 Flash-YOLO-seg checkpoint 的实例分割——同一批 COCO val2017 样例，640 输入</em>
</p>

### 姿态估计

支持的架构：**YOLO26-pose**（n/s/m/l/x）与 **Flash-YOLO-pose**（flash 单档）。

**数据**

COCO keypoints json（`person_keypoints_*.json`，17 点，`nc=1`），描述符模板
`config/datasets/coco-pose.yaml`；复制到 `local/` 并指向数据集：

```bash
cp config/datasets/coco-pose.yaml config/datasets/local/coco-pose.yaml   # 然后编辑 `path:`
```

YOLO-pose txt 标签（`cls xc yc w h px py v ...`，D=2/D=3）同样支持训练、评估与推理。
关键点描述符字段（`kpt_shape`、`flip_idx`、`skeleton`）与 txt 格式见
[docs/zh/datasets/README.md](docs/zh/datasets/README.md)。COCO-pose 的 val 协议是
**2,346 张有有效关键点的图**，不是检测的 5,000 张。

**训练**

```bash
# YOLO26-pose 从零训练（default 配方）
python scripts/train.py --data coco-pose --model yolo26-pose \
    --name yolo26n-pose-coco --batch 32 --device 0 --no-amp

# Flash-YOLO-pose 从零训练（default 配方）
python scripts/train.py --data coco-pose --model flash-yolo-pose \
    --name flash-pose --batch 32 --device 0 --no-amp
```

官方权重微调、官方 COCO-pose 配方、Pose 损失（keypoint / kobj / RLE）与权重转换：
[docs/zh/models/yolo26-pose.md](docs/zh/models/yolo26-pose.md)。

**评估**

```bash
python scripts/eval.py --weights yolo26n-pose.safetensors --data coco-pose
# 默认 E2E（NMS-free）；加 --nms 走 one-to-many + NMS 路径。
```

**导出**

```bash
python scripts/export.py --weights yolo26n-pose.safetensors --trt --fp16
# 默认 E2E 单输出 (B,300,57)；--raw 出 (B,56,8400) 解码输出。
```

**推理**

```bash
python scripts/infer.py --weights yolo26n-pose.safetensors \
    --image /path/to/person.jpg --data coco-pose
# 画骨架 + 写 YOLO-pose 标签
```

Flash-YOLO-pose 结构与指标：[docs/zh/models/flash-yolo-pose.md](docs/zh/models/flash-yolo-pose.md)。

<p align="center">
  <img src="assets/traffic_pose.jpg" width="49%" alt="flash-yolo-pose keypoint estimation — street traffic">
  <img src="assets/baseball_pose.jpg" width="49%" alt="flash-yolo-pose keypoint estimation — baseball">
  <br>
  <em>300 轮 Flash-YOLO-pose checkpoint 的姿态估计——同一批 COCO val2017 样例，640 输入</em>
</p>

### 开放词汇（YOLOE-26）

支持的架构：**YOLOE-26**（n/s/m/l/x）——检测与实例分割一体，三种 prompt 模式：
**prompt-free（pf）**、**文本**与**视觉 prompt**。

**前置条件**

官方 checkpoint 转换与 MobileCLIP2-B 文本编码器见
[docs/zh/models/yoloe.md](docs/zh/models/yoloe.md)；下面的命令直接使用转换后的权重名。

**训练**——PE 线性探测 / 全量微调（文本模式，从官方文本权重出发）：

```bash
python scripts/train.py --data coco --model yoloe-26 --scale n --pe \
    --weights yoloe-26n-seg.safetensors --epochs 10 --batch 32 --lr0 0.1
python scripts/train.py --data coco --model yoloe-26 --scale n --full-finetune \
    --weights yoloe-26n-seg.safetensors --epochs 10 --batch 32 --lr0 0.001
```

**评估**——pf 走词汇映射；文本模式用数据集类别名作 prompt：

```bash
python scripts/eval.py --weights yoloe-26n-seg-pf.safetensors --data coco
python scripts/eval.py --weights yoloe-26n-seg.safetensors --data coco
```

**导出**——prompt 融合进分类卷积——类锁定、单输入 ONNX / TensorRT：

```bash
python scripts/export.py --weights yoloe-26n-seg.safetensors \
    --classes "person, bicycle, car" --trt [--fp16]
```

**推理**：

```bash
# prompt-free E2E
python scripts/infer.py --weights yoloe-26n-seg-pf.safetensors \
    --image assets/traffic.jpg

# 文本 prompt（任意类别名）
python scripts/infer.py --weights yoloe-26n-seg.safetensors \
    --image assets/traffic.jpg --classes "person, bicycle, car"
```

视觉 prompt、PE / 全量微调细节、LVIS 协议与延迟：
[docs/zh/models/yoloe.md](docs/zh/models/yoloe.md)。

<p align="center">
  <img src="assets/traffic_yoloe.jpg" width="49%" alt="yoloe-26 open-vocabulary detection and instance segmentation — street traffic">
  <img src="assets/baseball_yoloe.jpg" width="49%" alt="yoloe-26 open-vocabulary detection and instance segmentation — baseball">
  <br>
  <em>YOLOE-26 PE 产物的开放词汇检测 + 实例掩码（COCO 80 类，类锁定）——同一批 COCO val2017 样例，640 输入</em>
</p>

## 文档

完整手册从 [docs/zh/README.md](docs/zh/README.md) 开始：训练 / 评估 / 导出 / 推理 / 数据集 /
Docker / FAQ、已发布权重与延迟（[docs/zh/models/README.md](docs/zh/models/README.md)）、
各架构规格（YOLO26 / -seg / -pose、Flash-YOLO / -seg / -pose、YOLOv3-tiny、YOLOE-26），
以及与官方实现的对齐证据（[docs/zh/development/alignment.md](docs/zh/development/alignment.md)）。

## 贡献

欢迎提 issue 与 pull request。较大的改动请先开 issue 讨论实现方式。

### 开发环境

```bash
pip install -r requirements-dev.txt   # pytest + ultralytics (dev-time reference only)
pytest tests/ -q                      # CPU 核心套件——CI 跑的同一条命令
```

部分套件由环境变量门控：

```bash
FLASH_YOLO_SMOKE=1 pytest tests/test_train_smoke.py -q   # 端到端训练/导出冒烟，CPU ~2-5 min
FLASH_YOLO_REPRO=1 pytest tests/test_train_repro.py -q   # 逐位可复现训练（建议 GPU）
FLASH_YOLO_DDP=1   pytest tests/test_distributed.py -q   # 2 进程 CPU gloo DDP
FLASH_YOLO_TRT=1   pytest tests/test_yoloe_trt.py -q      # YOLOE-26 TensorRT 验收（@320 构建 4 个引擎）
```

请保持独立模块结构，并为行为变更补测试。不要从上游仓库复制代码（AGPL-3.0）——
[CONTRIBUTING.md](CONTRIBUTING.md) 描述了完整工作流与评审预期。

## 引用

如果你在工作中使用了 YOLO26 架构或其训练配方，请引用 YOLO26 论文。YOLOE-26 变体是开放
词汇扩展（文本 / 视觉 / prompt-free 三种 prompt）——使用该架构时请引 YOLOE 论文。
YOLOv3-tiny 变体沿袭 YOLOv3 原始设计（darknet cfg / `.weights`）——引用该架构时请引
YOLOv3 论文。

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

## 许可

代码以 **Apache-2.0** 许可——详见 [LICENSE](LICENSE)。
