"""YOLO txt 数据集读取（训练/评估共用扫描；路径由调用方从描述符解析后传入）

格式约定（数据信息全部来自描述符 yaml，见 config/datasets/spec.py）：

- images: 图片目录（扫描 jpg/png/... 后缀）或 .txt 图片清单（每行一张；
  相对项相对清单文件所在目录解析，`#` 与空行跳过）
- labels: 与图片同名的 .txt。检测：每行 `cls xc yc w h`（归一化 0-1）；
  分割：每行 `cls x1 y1 x2 y2 ...`（归一化多边形，>=3 点），也接受 5 列 bbox 行并
  按矩形回退（计入 n_seg_fallback，与 COCO 的 RLE/缺失回退同口径）；
  姿态（D=3）：每行 `cls xc yc w h px py v ...`（5+3K 列，v 为整数 0/1/2），
  5 列 bbox 行按全 v=0 关键点回退（计入 n_kpt_fallback）；
  姿态（D=2，无可见性）：每行 `cls xc yc w h px py ...`（5+2K 列，无 5 列回退）。
  标签查找：`<stem>.txt` 优先；缺失时退到 `str(int(stem)).txt`（既兼容 1.txt <-> 000001.jpg
  的常见约定，也兼容 dataflow-cv coco2yolo 按 COCO image id 命名的输出）
- 无标签文件 / 空标签文件 = 背景图（YOLO 合法样本）；YOLO 无 crowd 概念（iscrowd 恒 0）。
  pose 的 require_keypoints 过滤先于此判定：无 ≥1 个 v>0 关键点（D=2 为无实例行）的图
  被整体剔除（COCO-pose 2,346 图口径，不算背景/负样本、不计入任何统计）

与 COCO 侧的分工：扫描期只存**归一化**标签；归一化 -> 像素必须有图尺寸，而尺寸要解码图片才知道，
所以像素换算推迟到 load_image(idx)（记录 (h, w)）之后由 targets() 完成——扫描期不逐张解码，
否则白多一趟全量 I/O。
"""

import math
import time
from pathlib import Path

import cv2
import numpy as np

from data.loader import SharedCounter, TrainMixin
from data.scan import ScanStats
from data.segments import (clip_polygons, polygon_bbox, rasterize_segments_multi,
                           rectangle_from_bbox, transform_polygons)
from utils.progress import ProgressBar

__all__ = ["YoloDataset", "YoloTrainDataset", "list_images", "label_path_for", "parse_label_file",
           "parse_label_file_seg", "parse_label_file_pose", "scan_labels"]

IMG_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_images(src):
    """图片目录（按文件名排序）或 .txt 图片清单 -> [Path]"""
    src = Path(src)
    if src.suffix.lower() == ".txt":
        out = []
        for line in src.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = Path(line)
            out.append(p if p.is_absolute() else (src.parent / p))
        return out
    return sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_SUFFIXES)


def label_path_for(img, labels_dir):
    """<stem>.txt 优先，缺失退 str(int(stem)).txt；都没有 -> None（= 背景图）"""
    labels_dir = Path(labels_dir)
    p = labels_dir / f"{Path(img).stem}.txt"
    if p.is_file():
        return p
    try:
        alt = labels_dir / f"{int(Path(img).stem)}.txt"
    except ValueError:
        return None
    return alt if alt.is_file() else None


def parse_label_file(path, nc):
    """标签 txt -> (M,5) float32 [cls, xc, yc, w, h]（归一化）；空文件 -> (0,5) 背景"""
    out = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            extra = " — polygon labels require a segmentation dataset/model" if len(parts) > 5 else ""
            raise ValueError(f"{path}:{lineno}: expected 5 values (cls xc yc w h), got {len(parts)}{extra}")
        cls, xc, yc, w, h = (float(v) for v in parts)
        if not all(math.isfinite(v) for v in (cls, xc, yc, w, h)):
            raise ValueError(f"{path}:{lineno}: non-finite value in '{line.strip()}'")
        if not cls.is_integer() or not 0 <= cls < nc:
            raise ValueError(f"{path}:{lineno}: class id {parts[0]} out of range [0, {nc})")
        if not (w > 0 and h > 0):
            raise ValueError(f"{path}:{lineno}: degenerate box w={w} h={h}")
        out.append([cls, xc, yc, w, h])
    return np.array(out, np.float32).reshape(-1, 5)


def parse_label_file_seg(path, nc):
    """YOLO-seg 标签 -> (labels (M,5) 归一化 bbox, segments list[(K,2)|None], n_fallback)

    行格式（归一化 0-1）：
      - `cls x1 y1 x2 y2 ...`：多边形（>=3 点，token 数为奇数且 >=7）；
      - `cls xc yc w h`：bbox 行，按矩形回退（官方 YOLO 数据集允许检测/分割混用；
        与 COCO 侧 RLE/缺失 segmentation 的回退同口径，计数由调用方告警）。
    `labels` 的框由多边形外接框导出（与 COCO 训练侧一致），因此 targets()/增强看到的
    bbox 与多边形严格对应。
    """
    labels, segments = [], []
    n_fallback = 0
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) == 5:  # bbox 行 -> 矩形回退
            cls, xc, yc, w, h = (float(v) for v in parts)
            if not all(math.isfinite(v) for v in (cls, xc, yc, w, h)):
                raise ValueError(f"{path}:{lineno}: non-finite value in '{line.strip()}'")
            if not cls.is_integer() or not 0 <= cls < nc:
                raise ValueError(f"{path}:{lineno}: class id {parts[0]} out of range [0, {nc})")
            if not (w > 0 and h > 0):
                raise ValueError(f"{path}:{lineno}: degenerate box w={w} h={h}")
            labels.append([cls, xc, yc, w, h])
            segments.append(None)
            n_fallback += 1
            continue
        if len(parts) < 7 or len(parts) % 2 == 0:
            raise ValueError(f"{path}:{lineno}: expected `cls xc yc w h` or a polygon "
                             f"(`cls` + even number >= 6 of normalized coords), got {len(parts)} values")
        cls = float(parts[0])
        coords = np.array([float(v) for v in parts[1:]], np.float32).reshape(-1, 2)
        if not math.isfinite(cls) or not np.isfinite(coords).all():
            raise ValueError(f"{path}:{lineno}: non-finite value in '{line.strip()}'")
        if not cls.is_integer() or not 0 <= cls < nc:
            raise ValueError(f"{path}:{lineno}: class id {parts[0]} out of range [0, {nc})")
        x1, y1 = coords.min(0)
        x2, y2 = coords.max(0)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{path}:{lineno}: degenerate polygon bbox ({x1}, {y1}, {x2}, {y2})")
        labels.append([cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        segments.append(coords)
    return np.array(labels, np.float32).reshape(-1, 5), segments, n_fallback


def parse_label_file_pose(path, nc, kpt_shape):
    """YOLO-pose 标签 -> (labels (M,5) 归一化 bbox, keypoints (M,K,D) 归一化, n_fallback)

    行格式（归一化 0-1；关键点列数与 kpt_shape=(K,D) 严格对应）：
      - D=3: `cls xc yc w h px py v ...`（5+3K 列；v 为整数 0/1/2——COCO keypoints
        口径，1=标注不可见、2=可见，训练侧 BCE 目标统一为 v>0）；
      - D=2: `cls xc yc w h px py ...`（5+2K 列，无可见性）；
      - 5 列 bbox 行按全 v=0 关键点回退（计入 n_fallback；仅 D=3——D=2 无 v 掩码，
        回退点会成为真实监督目标，直接报错）。
    5 列回退与 COCO 侧 num_keypoints=0 标注同语义（框监督、关键点不监督），
    且不满足 require_keypoints 过滤（无 v>0 点）。
    """
    k, d = tuple(kpt_shape)
    expected = 5 + k * d
    labels, kps, n_fallback = [], [], 0
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) == 5:  # bbox 行 -> 全 v=0 关键点回退
            cls, xc, yc, w, h = (float(v) for v in parts)
            if not all(math.isfinite(v) for v in (cls, xc, yc, w, h)):
                raise ValueError(f"{path}:{lineno}: non-finite value in '{line.strip()}'")
            if not cls.is_integer() or not 0 <= cls < nc:
                raise ValueError(f"{path}:{lineno}: class id {parts[0]} out of range [0, {nc})")
            if not (w > 0 and h > 0):
                raise ValueError(f"{path}:{lineno}: degenerate box w={w} h={h}")
            if d != 3:
                raise ValueError(f"{path}:{lineno}: 5-column bbox rows are only a fallback for "
                                 f"D=3 pose datasets (D=2 has no visibility to mask missing keypoints)")
            labels.append([cls, xc, yc, w, h])
            kps.append(np.zeros((k, d), np.float32))
            n_fallback += 1
            continue
        if len(parts) != expected:
            raise ValueError(f"{path}:{lineno}: expected {expected} values "
                             f"(cls xc yc w h + {k} x,y{'[,v]' if d == 3 else ''} keypoints), "
                             f"got {len(parts)}")
        cls = float(parts[0])
        box = [float(v) for v in parts[1:5]]
        coords = np.array([float(v) for v in parts[5:]], np.float32).reshape(k, d)
        if not math.isfinite(cls) or not np.isfinite(box).all() or not np.isfinite(coords).all():
            raise ValueError(f"{path}:{lineno}: non-finite value in '{line.strip()}'")
        if not cls.is_integer() or not 0 <= cls < nc:
            raise ValueError(f"{path}:{lineno}: class id {parts[0]} out of range [0, {nc})")
        if not (box[2] > 0 and box[3] > 0):
            raise ValueError(f"{path}:{lineno}: degenerate box w={box[2]} h={box[3]}")
        if d == 3:
            for q, v in enumerate(coords[:, 2]):
                if not float(v).is_integer() or not 0 <= v <= 2:
                    raise ValueError(f"{path}:{lineno}: keypoint {q} visibility must be an "
                                     f"integer 0/1/2, got {v!r}")
        labels.append([cls, *box])
        kps.append(coords)
    return (np.array(labels, np.float32).reshape(-1, 5),
            np.stack(kps) if kps else np.zeros((0, k, d), np.float32), n_fallback)


def _labels_to_pixels(lbs_norm, h, w):
    """归一化 (cls,xc,yc,w,h) -> 像素 (cls,x1,y1,x2,y2)（与 COCO 训练侧标签口径一致）"""
    if not len(lbs_norm):
        return np.zeros((0, 5), np.float32)
    out = np.empty_like(lbs_norm)
    out[:, 0] = lbs_norm[:, 0]
    out[:, 1] = (lbs_norm[:, 1] - lbs_norm[:, 3] / 2) * w
    out[:, 2] = (lbs_norm[:, 2] - lbs_norm[:, 4] / 2) * h
    out[:, 3] = (lbs_norm[:, 1] + lbs_norm[:, 3] / 2) * w
    out[:, 4] = (lbs_norm[:, 2] + lbs_norm[:, 4] / 2) * h
    return out


def _keypoints_to_pixels(kps_norm, h, w):
    """归一化 (M,K,D) 关键点 -> 原图像素（v 通道原样保留，与 COCO 侧存储口径一致）"""
    if not len(kps_norm):
        return kps_norm
    out = np.empty_like(kps_norm)
    out[..., 0] = kps_norm[..., 0] * w
    out[..., 1] = kps_norm[..., 1] * h
    if kps_norm.shape[-1] >= 3:
        out[..., 2] = kps_norm[..., 2]
    return out


def _pixel_polys(labels_norm, segments_norm, h, w):
    """归一化标签 + 多边形 -> (像素 labels, 像素多边形)；bbox 行 -> 矩形多边形"""
    lbs = _labels_to_pixels(labels_norm, h, w)
    polys = []
    for row, seg in zip(lbs, segments_norm):
        if seg is not None:
            polys.append((seg * np.array([w, h], np.float32)).astype(np.float32))
        else:
            x1, y1, x2, y2 = row[1:].tolist()
            polys.append(rectangle_from_bbox((x1, y1, x2 - x1, y2 - y1)))
    return lbs, polys


def _polygon_area(poly):
    """多边形面积（shoelace，pycocotools GT area 口径）"""
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def scan_labels(src, images, labels_dir, nc, label="train", limit=0, progress=False, progress_file=None,
                build_segments=False, single_cls=False, build_keypoints=False, kpt_shape=None,
                require_keypoints=False):
    """单趟扫描（对标 data/coco.py::scan_split）

    build_segments=False -> (kept_images, labels_norm, ScanStats)；
    True -> (kept_images, labels_norm, segments_norm, ScanStats)；
    build_keypoints=True -> (kept_images, labels_norm, keypoints_norm, ScanStats)。
    缺图从清单剔除并计数；无/空标签文件 = 背景。**全背景守卫**：扫到图但零个标签文件命中时
    直接报错点名 labels 目录（否则会"安静地训练 100% 背景"——标签目录填错是最常见的事故）。

    pose 的 require_keypoints（COCO-pose 2,346 图口径）：无 ≥1 个 v>0 关键点的图
    （D=2 为无实例行）整体剔除——不算背景/负样本、不计入任何统计；全部被过滤时直接
    报错（标签目录填错 / 全 v=0 标注都会被这条守卫点名）。过滤先于缺图判定（与 COCO
    侧一致），因此"缺图且标签无有效关键点"的图会被静默剔除而非计入 n_missing。
    """
    if build_keypoints and build_segments:
        raise ValueError("scan_labels: build_keypoints and build_segments are mutually exclusive")
    if build_keypoints and kpt_shape is None:
        raise ValueError("scan_labels: build_keypoints requires kpt_shape")
    prefix = f"{label}:".ljust(7)
    if progress:
        print(f"{prefix}Scanning {src} ({len(images)} images) · labels {labels_dir} ...", flush=True)
    images = images[:limit] if limit else images
    t0 = time.monotonic()
    bar = (ProgressBar(len(images), width=12, file=progress_file, pct=True, min_interval=0.25, start=t0)
           if progress else None)
    stride = max(1, len(images) // 400)
    kept, labels = [], []
    segments = [] if build_segments else None
    keypoints = [] if build_keypoints else None
    n_missing = n_bg = n_instances = n_hits = n_seg_fallback = n_kpt_fallback = 0
    first_missing = None
    for i, img in enumerate(images, 1):
        lp = label_path_for(img, labels_dir)
        if build_keypoints:  # pose：先解析（过滤要用关键点内容），再判缺图
            if lp is not None:
                lbs, kps, nfb = parse_label_file_pose(lp, nc, kpt_shape)
            else:
                lbs, kps, nfb = np.zeros((0, 5), np.float32), np.zeros((0, *kpt_shape), np.float32), 0
            n_kpt_fallback += nfb
            if require_keypoints and not _has_labeled_kpts(kps):
                continue  # COCO-pose 口径：无有效关键点的图不参与（见 docstring）
            if not img.is_file():
                n_missing += 1
                first_missing = first_missing or img.name
                continue
            if single_cls and len(lbs):  # 单类：所有标签类别映射到 0
                lbs = lbs.copy()
                lbs[:, 0] = 0
            n_hits += lp is not None
            kept.append(img)
            labels.append(lbs)
            keypoints.append(kps)
            n_instances += len(lbs)
            n_bg += len(lbs) == 0
        elif not img.is_file():
            n_missing += 1
            first_missing = first_missing or img.name
        else:
            if build_segments:
                if lp is not None:
                    lbs, segs, nfb = parse_label_file_seg(lp, nc)
                else:
                    lbs, segs, nfb = np.zeros((0, 5), np.float32), [], 0
                segments.append(segs)
                n_seg_fallback += nfb
            else:
                lbs = parse_label_file(lp, nc) if lp is not None else np.zeros((0, 5), np.float32)
            if single_cls and len(lbs):  # 单类：所有标签类别映射到 0
                lbs = lbs.copy()
                lbs[:, 0] = 0
            n_hits += lp is not None
            kept.append(img)
            labels.append(lbs)
            n_instances += len(lbs)
            n_bg += len(lbs) == 0
        if bar is not None and (i % stride == 0 or i == len(images)):
            speed = i / max(time.monotonic() - t0, 1e-6)
            # desc 只用目录名：完整路径已在上面的静态提示行；过长还会折行坏掉 \r 刷新
            bar.update(i, speed, desc=f"{prefix}Scanning {Path(src).name} {len(kept)} images, "
                                      f"{n_bg} backgrounds, {n_missing} missing:")
    if bar is not None:
        bar.close()
    if kept and n_hits == 0:
        tried = ", ".join(f"{Path(im).stem}.txt" for im in kept[:3])
        raise ValueError(f"no label files found under {labels_dir} for {len(kept)} images "
                         f"(tried e.g. {tried}) — wrong labels dir, or a different naming scheme")
    if require_keypoints and not kept and n_missing < len(images):
        raise ValueError(f"{label}: require_keypoints dropped every image under {labels_dir} — "
                         f"no image has >=1 labeled keypoint (v>0); wrong labels dir, or all-v=0 labels")
    stats = ScanStats(n_missing, n_bg, 0, n_instances, 0.0, time.monotonic() - t0,
                      first_missing, n_seg_fallback, 0, n_kpt_fallback)
    if build_keypoints:
        return kept, labels, keypoints, stats
    if build_segments:
        return kept, labels, segments, stats
    return kept, labels, stats


def _has_labeled_kpts(kps):
    """(M,K,D) 关键点中是否存在有效标注点（require_keypoints 过滤判定）

    D=3 看 v>0（COCO num_keypoints 口径）；D=2 无可见性，任何非零坐标对都算有效
    （5 列回退行在 D=3 才存在，且全 v=0——两种 D 下回退/空行都不过滤）。
    """
    if not len(kps):
        return False
    return bool((kps[..., 2] > 0).any() if kps.shape[-1] >= 3 else (kps[..., :2] != 0).any())


class YoloDataset:
    """按图片索引读取一个 YOLO 角色的图片与标签（评估口径）

    标签在扫描期为归一化形式；`targets()` 需要图尺寸 -> 必须先 `load_image(idx)`
    （评估循环/训练验证的调用序天然满足：先读图、再取 GT）。
    """

    def __init__(self, images_src, labels_dir, names, label="val", progress=False, progress_file=None,
                 segment=False, single_cls=False, pose=False, kpt_shape=None, kpt_names=None,
                 skeleton=None, require_keypoints=False):
        self.images_src = Path(images_src)
        self.labels_dir = Path(labels_dir)
        self.label = label
        self.single_cls = bool(single_cls)
        self.names = {0: "item"} if self.single_cls else dict(names)
        self.segment = bool(segment)
        self.pose = bool(pose)
        self.kpt_shape = tuple(kpt_shape) if self.pose else None
        self.kpt_names = dict(kpt_names or {})
        self.skeleton = tuple(tuple(p) for p in (skeleton or ()))
        if self.pose and self.segment:
            raise ValueError("pose and segment datasets are mutually exclusive")

        n_label_classes = len(names)  # 原始类别数：single_cls 时解析仍按原 nc 校验，之后再映射到 0
        if self.pose:
            self.images, self.labels_norm, self.keypoints_norm, stats = scan_labels(
                self.images_src, list_images(self.images_src), self.labels_dir, n_label_classes,
                label=label, progress=progress, progress_file=progress_file,
                build_keypoints=True, kpt_shape=self.kpt_shape, require_keypoints=require_keypoints,
                single_cls=self.single_cls)
            self.segments_norm = None
        elif self.segment:
            self.images, self.labels_norm, self.segments_norm, stats = scan_labels(
                self.images_src, list_images(self.images_src), self.labels_dir, n_label_classes,
                label=label, progress=progress, progress_file=progress_file, build_segments=True,
                single_cls=self.single_cls)
            self.keypoints_norm = None
        else:
            self.images, self.labels_norm, stats = scan_labels(
                self.images_src, list_images(self.images_src), self.labels_dir, n_label_classes,
                label=label, progress=progress, progress_file=progress_file, single_cls=self.single_cls)
            self.segments_norm = None
            self.keypoints_norm = None
        self.n_instances = stats.n_instances
        self.n_categories = len(self.names)
        self.n_backgrounds = stats.n_backgrounds
        self.n_missing = stats.n_missing
        self.n_seg_fallback = stats.n_seg_fallback
        self.n_kpt_fallback = stats.n_kpt_fallback
        self.n_crowd_excluded = 0  # YOLO 无 crowd（字段对齐 COCO 侧，便于统一打印）
        self.parse_time = 0.0  # 无 json 解析段（scan_summary 据此省略 parse 项）
        self.scan_time = stats.scan_time
        self.first_missing = stats.first_missing
        self.n_corrupt = 0
        self.cat_id_to_idx = {i: i for i in self.names}
        self._dims = {}  # idx -> (h, w)，load_image 时记录

    def __len__(self):
        return len(self.images)

    def image_id(self, idx):
        """稳定图片 id（pycocotools 用；1-based）"""
        return idx + 1

    def load_image(self, idx):
        """(H, W, 3) BGR；读失败 -> 计数 + 空白图（GT 保留 → 记为漏检）"""
        img = cv2.imread(str(self.images[idx]))
        if img is None:
            self.n_corrupt += 1
            return np.zeros((1, 1, 3), np.uint8)
        self._dims[idx] = img.shape[:2]
        return img

    def _require_dims(self, idx):
        if idx not in self._dims:
            raise RuntimeError(f"normalized YOLO labels need the image size: call load_image({idx}) first")
        return self._dims[idx]

    def targets(self, idx, include_crowd=True):
        """第 idx 张图的 GT：[(xyxy, cls_idx), ...]（原图像素）

        include_crowd 接受但无意义（YOLO 无 crowd 概念，仅为与 COCO 侧接口一致）。
        """
        h, w = self._require_dims(idx)
        lbs = _labels_to_pixels(self.labels_norm[idx], h, w)
        return [([float(x1), float(y1), float(x2), float(y2)], int(c)) for c, x1, y1, x2, y2 in lbs]

    def keypoints(self, idx, include_crowd=False):
        """第 idx 张图的 GT 关键点：(M,K,D) 原图像素，与 targets(include_crowd) 逐行对齐

        include_crowd 接受但无意义（YOLO 无 crowd 概念，仅为与 COCO 侧接口一致）。
        """
        if self.kpt_shape is None:
            raise ValueError("YoloDataset.keypoints requires a pose dataset (kpt_shape)")
        h, w = self._require_dims(idx)
        return _keypoints_to_pixels(self.keypoints_norm[idx], h, w)

    def areas(self, idx, include_crowd=False):
        """第 idx 张图的 GT 面积 (M,) 原图像素：bbox 面积（YOLO 无标注 area）

        OKS 的 `area` 口径：COCO 侧用标注（分割）面积，txt 无此信息只能给框面积；
        与 FastPoseMetrics 的 gt_areas 回退口径一致。
        """
        h, w = self._require_dims(idx)
        lbs = self.labels_norm[idx]
        if not len(lbs):
            return np.zeros((0,), np.float32)
        return (lbs[:, 3] * w) * (lbs[:, 4] * h)

    def _pixel_polys(self, idx):
        """(像素 labels, 像素多边形)；分割数据集专用（bbox 行 -> 矩形）"""
        h, w = self._require_dims(idx)
        return _pixel_polys(self.labels_norm[idx], self.segments_norm[idx], h, w)

    def _seg_polys(self, idx, imgsz, ratio, pad):
        """第 idx 张图的 (letterbox 标签, letterbox 多边形)；框由变换后多边形外接框导出"""
        _, polys = self._pixel_polys(idx)
        polys = clip_polygons(transform_polygons(polys, ratio, pad), imgsz, imgsz)
        labels, kept = [], []
        for (_, cls), poly in zip(self.targets(idx), polys):
            box = polygon_bbox(poly)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            labels.append([cls, *box])
            kept.append(poly)
        return np.array(labels, np.float32).reshape(-1, 5), kept

    def seg_val(self, idx, imgsz, ratio, pad, mask_ratio=4, overlap=False, include_crowd=False):
        """分割验证：GT 多边形 -> letterbox 空间 (labels (M,5), masks)

        与 CocoDataset.seg_val 同口径；YOLO 无 crowd，include_crowd 仅为接口一致。
        多项需求用 seg_val_multi（多边形只变换/栅格化一次）。
        """
        return self.seg_val_multi(idx, imgsz, ratio, pad, [(mask_ratio, overlap)],
                                  include_crowd=include_crowd)[0]

    def seg_val_multi(self, idx, imgsz, ratio, pad, specs, include_crowd=False):
        lbs, polys = self._seg_polys(idx, imgsz, ratio, pad)
        out = []
        for masks, order in rasterize_segments_multi(polys, imgsz, imgsz, specs):
            out.append((lbs[order] if order is not None else lbs, masks))
        return out

    def gt_dict(self):
        """用已记录尺寸现搭 COCO GT dict（pycocotools 口径；未 load_image 过的图跳过）

        pose 侧补齐 keypoints 协议的三个字段：`keypoints`（K*3 扁平 x,y,v 原图像素）、
        `num_keypoints`（v>0 计数，pycocotools 以此忽略无有效关键点的标注）、
        类别 `keypoints`/`skeleton`（描述符 kpt_names 与骨架；骨架 0-based -> COCO GT 1-based）。
        D=2 无可见性通道，无法表达 x,y,v -> 直接报错（正式评估限 D=3）。
        """
        if self.pose and self.kpt_shape[1] != 3:
            raise ValueError("pycocotools keypoints protocol requires kpt_shape [K, 3] (x,y,v); "
                             "D=2 YOLO-pose datasets support training/inference only")
        images, anns = [], []
        aid = 0
        for idx in range(len(self.images)):
            if idx not in self._dims:
                continue
            h, w = self._dims[idx]
            iid = self.image_id(idx)
            images.append({"id": iid, "file_name": self.images[idx].name, "width": w, "height": h})
            tgt = self.targets(idx)
            polys = self._pixel_polys(idx)[1] if self.segment else [None] * len(tgt)
            kps_rows = self.keypoints(idx) if self.pose else None
            for r, ((x1, y1, x2, y2), cls) in enumerate(tgt):
                aid += 1
                ann = {"id": aid, "image_id": iid, "category_id": cls,
                       "bbox": [x1, y1, x2 - x1, y2 - y1],
                       "area": (x2 - x1) * (y2 - y1), "iscrowd": 0}
                if self.segment:  # pycocotools segm GT：绝对像素多边形 + 多边形面积
                    ann["segmentation"] = [polys[r].reshape(-1).tolist()]
                    ann["area"] = _polygon_area(polys[r])
                if self.pose:
                    ann["keypoints"] = [float(v) for v in kps_rows[r].reshape(-1)]
                    ann["num_keypoints"] = int(np.count_nonzero(kps_rows[r][:, 2] > 0))
                anns.append(ann)
        if self.pose:
            categories = [{"id": i, "name": self.names[i],
                           "keypoints": self.kpt_names.get(i)
                           or [f"kpt_{j}" for j in range(self.kpt_shape[0])],
                           "skeleton": [[a + 1, b + 1] for a, b in self.skeleton]}
                          for i in range(self.n_categories)]
        else:
            categories = [{"id": i, "name": self.names[i]} for i in range(self.n_categories)]
        return {"images": images,
                "categories": categories,
                "annotations": anns}

    def gt_source(self):
        """pycocotools 的 GT 来源：惰性 callable（尺寸要到 load_image 之后才有）"""
        return self.gt_dict


class YoloTrainDataset(TrainMixin):
    """YOLO 训练集：load_image 返回 (BGR, 像素标签)，其余（增强/corrupt 计数）在 TrainMixin"""

    def __init__(self, cfg, images_src, labels_dir, names, label="train", augment=True, limit=0,
                 progress=False, progress_file=None, segment=False, single_cls=False, pose=False,
                 kpt_shape=None, flip_idx=None, require_keypoints=False):
        self.cfg = cfg
        self.use_augment = augment
        self.segment = bool(segment)
        self.use_segments = self.segment
        self.pose = bool(pose)
        self.use_keypoints = self.pose  # TrainMixin 按此路由 pose 增强/collate 分支
        self.kpt_shape = tuple(kpt_shape) if self.pose else None
        self.flip_idx = tuple(flip_idx) if self.pose else None
        if self.pose and self.segment:
            raise ValueError("pose and segment datasets are mutually exclusive")
        self.images_src = Path(images_src)
        self.labels_dir = Path(labels_dir)
        self.label = label
        self.single_cls = bool(single_cls)
        self.names = {0: "item"} if self.single_cls else dict(names)

        n_label_classes = len(names)  # single_cls 时解析仍按原 nc 校验，之后映射到 0
        if self.pose:
            self.images, self.labels_norm, self.keypoints_norm, stats = scan_labels(
                self.images_src, list_images(self.images_src), self.labels_dir, n_label_classes,
                label=label, limit=limit, progress=progress, progress_file=progress_file,
                build_keypoints=True, kpt_shape=self.kpt_shape, require_keypoints=require_keypoints,
                single_cls=self.single_cls)
            self.segments_norm = None
        elif self.segment:
            self.images, self.labels_norm, self.segments_norm, stats = scan_labels(
                self.images_src, list_images(self.images_src), self.labels_dir, n_label_classes,
                label=label, limit=limit, progress=progress, progress_file=progress_file,
                build_segments=True, single_cls=self.single_cls)
            self.keypoints_norm = None
        else:
            self.images, self.labels_norm, stats = scan_labels(
                self.images_src, list_images(self.images_src), self.labels_dir, n_label_classes,
                label=label, limit=limit, progress=progress, progress_file=progress_file,
                single_cls=self.single_cls)
            self.segments_norm = None
            self.keypoints_norm = None
        self.n_instances = stats.n_instances
        self.n_categories = len(self.names)
        self.n_backgrounds = stats.n_backgrounds
        self.n_missing = stats.n_missing
        self.n_seg_fallback = stats.n_seg_fallback
        self.n_kpt_fallback = stats.n_kpt_fallback
        self.n_crowd_excluded = 0
        self.first_missing = stats.first_missing
        self.parse_time = 0.0
        self.scan_time = stats.scan_time
        self.cat_id_to_idx = {i: i for i in self.names}
        self._corrupt = SharedCounter()

    def __len__(self):
        return len(self.images)

    def image_id(self, idx):
        """稳定图片 id（调试/可视化用）"""
        return idx + 1

    def load_image(self, idx):
        """(BGR img, labels 像素副本[, segments 像素多边形 | keypoints 像素])——增强的邻图加载入口

        读不出来时计数 + 返回空白画布与空标签（当背景样本，不教假框），训练不因单张坏图中断。
        像素换算在这里完成（此刻有图尺寸）。分割数据集返回三元组（bbox 行按矩形回退），
        pose 数据集返回三元组（关键点与 labels 逐行对齐，v 通道原样保留）。
        """
        img = cv2.imread(str(self.images[idx]))
        if img is None:
            self._corrupt.bump()
            blank = np.zeros((self.cfg.imgsz, self.cfg.imgsz, 3), np.uint8)
            if self.segment:
                return blank, np.zeros((0, 5), np.float32), []
            if self.pose:
                return blank, np.zeros((0, 5), np.float32), np.zeros((0, *self.kpt_shape), np.float32)
            return blank, np.zeros((0, 5), np.float32)
        h, w = img.shape[:2]
        if self.segment:
            lbs, polys = _pixel_polys(self.labels_norm[idx], self.segments_norm[idx], h, w)
            return img, lbs, polys
        if self.pose:
            return (img, _labels_to_pixels(self.labels_norm[idx], h, w),
                    _keypoints_to_pixels(self.keypoints_norm[idx], h, w))
        return img, _labels_to_pixels(self.labels_norm[idx], h, w)
