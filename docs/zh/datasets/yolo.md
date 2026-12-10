# YOLO 格式

描述符公共字段见 [README.md](README.md)。YOLO 格式用 `labels/*.txt`，没有 json 标注。

## 1. 目录与描述符

```text
<root>/
├── images/train/      # 图片（或 .txt 图片清单）
├── images/val/
├── labels/train/      # 与图片 stem 对应的 txt
└── labels/val/
```

```yaml
format: yolo
path: /path/to/mydata
names: [cat, dog]
train: {images: images/train}     # labels 缺省 = images -> labels
val:   {images: images/val}
```

- `labels` 可选：缺省时把 `images` 路径里的 `images` 段替换成 `labels`。
- `images` 也可以是 `.txt` 图片清单（每行一个路径）。
- `ann` 键**禁止**出现（写了会报错）。

## 2. 检测标签

每行 `cls xc yc w h`，坐标归一化到 `[0,1]`；空文件 = 全背景。

**标签查找两级回退**：

1. `<stem>.txt` 优先；
2. 缺失时退 `str(int(stem)).txt`——兼容 dataflow-cv `coco2yolo` 按 **COCO image id** 命名
   （`000000397133.jpg` → `397133.txt`）与 `1.txt ↔ 000001.jpg` 两种命名。

**全背景守卫**：整目录零命中直接报错——否则会安静地训练 100% 背景。

## 3. 分割标签

用于 `--model yolo26-seg` / `flash-yolo-seg`：

- **多边形行**：`cls x1 y1 x2 y2 ...`（归一化，>=3 点）；框取多边形外接框。
- **bbox 行回退**：5 列 `cls xc yc w h` 按矩形处理（混合标注允许），计入 `n_seg_fallback`
  并在扫描行显示。
- 检测解析器遇到 >5 列会报错：`polygon labels require a segmentation dataset/model`。
- 像素 GT 依赖图尺寸：`load_image(idx)` 记录 `(h, w)` 之后 `targets()` / `gt_dict()` 才可用
  （评估循环天然满足；自己写脚本先取 GT 会得到明确报错）。

## 4. 姿态标签

用于 `--model yolo26-pose` / `flash-yolo-pose`，行格式与 `kpt_shape: [K, D]` 严格对应：

- **D=3**（带可见性，推荐）：`cls xc yc w h px py v ...`（5+3K 列）；v 为整数 **0/1/2**
  （0=未标注、1=标注不可见、2=可见——COCO keypoints 口径，训练侧目标统一为 v>0）。
- **D=2**（无可见性）：`cls xc yc w h px py ...`（5+2K 列）。
- **5 列 bbox 行回退**（仅 D=3）：按全 v=0 关键点处理（框监督、关键点不监督，与 COCO
  `num_keypoints=0` 标注同语义），计入 `n_kpt_fallback` 并在扫描行显示；D=2 无 v 掩码，
  回退点会成为真实监督目标，5 列行直接报错。
- `require_keypoints` 过滤：没有 ≥1 个 v>0 关键点的图被整体剔除（不算背景/负样本，
  与 COCO-pose 2,346 图口径一致）；全被过滤时直接报错。

描述符在检测基础上加 `kpt_shape`（结构参数）与可选的 `flip_idx` / `kpt_names` / `skeleton`
（训练翻转重排、评估 GT 关键点名、可视化骨架）：

```yaml
format: yolo
path: /path/to/mydata
names: [person]
kpt_shape: [17, 3]                       # 结构参数，必须与权重 metadata 一致
flip_idx: [0, 2, 1, 4, 3, ...]           # 水平翻转的关键点重排（可选）
kpt_names: {0: [nose, left_eye, ...]}    # 评估 GT / 可视化的关键点名（可选）
skeleton: [[15, 13], [13, 11], ...]      # 0-based 点对，画骨架用（可选）
train: {images: images/train}
val:   {images: images/val}
```

评估侧会把 txt 现搭成 COCO keypoints GT（`keypoints` + `num_keypoints` + 类别关键点名与
1-based 骨架）走 pycocotools OKS；**OKS 的面积用 bbox 面积**（txt 没有分割面积），与 COCO
json 的标注面积口径不同，跨格式数字不可直接对比（见「坑」）。

## 5. 转换

```bash
# COCO -> YOLO（检测 + 分割，一条命令；需 dataflow-cv >= 3.2.0）
dataflow-cv convert coco2yolo <json> <out-yolo>

# COCO keypoints -> YOLO-pose（需 dataflow-cv >= 4.0.0）
dataflow-cv convert coco2yolo <person_keypoints.json> <out-yolo> \
    --pose --save-kpts-config <kpts.yaml>
```

`dataflow-cv`（`pip install dataflow-cv`）的 `coco2yolo` 同时输出检测 bbox 行与
分割多边形行：多段多边形按官方 merge 口径合并为一条外轮廓、RLE 解码成多边形，
**iscrowd=1 默认剔除**（`--save-crowd` 显式保留），缺失 segmentation 的标注按 bbox 行回退。
`--pose` 写 5+3K 姿态行（v 保留 0/1/2，v=0 点归一化为 (0,0)），**跳过没有有效关键点的
实例**；`--save-kpts-config` 输出类别关键点名与骨架的 sidecar，可抄进描述符的
`kpt_names` / `skeleton`（sidecar 的骨架已是 0-based）。
产物 = `classes.txt` + `labels/<stem>.txt`（`images/` 为空，用符号链接接上）；`classes.txt`
只是转换副产品，本工程不消费——类别名来自描述符 `names`。

## 6. 坑

- YOLO 没有 crowd 概念（转换即丢弃）；COCO 侧 val 保留 crowd，两者 val 数字差异只来自这一项。
- `--limit N` 按文件名排序取前 N，与 COCO 的 json 顺序不同；跨格式比较用全量或对齐集合。
- 整目录零命中会报错（全背景守卫），不要用空 labels 目录训练。
- 分割全量 fallback 会报错；混合标注里允许部分 bbox 行，但需要至少有可用的多边形/框。
- **pose 的 OKS 面积口径**：YOLO txt 用 bbox 面积、COCO json 用标注（分割）面积；同一权重
  同图集下 YOLO 侧 AP 会偏高（实测 125 图子集差 ~0.1，面积一致后两格式 AP 差 <0.005）。
  趋势/对比只在同格式内做。
- pose 正式评估（`scripts/eval.py`）需要 D=3（pycocotools OKS 用 x,y,v）；D=2 只支持
  训练/推理。K≠17 的正式评估可用（本工程已把 sigmas 换成 ones(k)/k，与训练指标同口径）。
