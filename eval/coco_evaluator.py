"""COCO mAP 计算（pycocotools，COCO 评测事实标准）

选型说明：曾尝试纯 numpy 库 mean_average_precision，但其对小框（≤~19px）的匹配
完全失效（tests/test_evaluator.py 合成测试捕获），COCO 小目标（<32²）恰在其失效
区间，故弃用。pycocotools 是 COCO 官方评测实现，无此问题。

口径说明：官方 ultralytics 指标为自研实现（crowd 处理等细节略有差异），
本工程用 pycocotools 的结果与官方数字存在 ~0.1 量级的实现差异，属正常。

输出（compute() 返回 dict）：
    mAP@[.5:.95] / mAP@50 / mAP@75 / mAP_small / mAP_medium / mAP_large / AR@100
    P / R —— pycocotools 不直接给 P/R，这里取 **101 点召回网格上 F1 最大点**（= ultralytics
    "best-F1 置信度处取 P/R" 的插值近似，与训练侧 FastMetrics 同口径），"all" 行 = 各类均值
    per_class —— [(类别名, 图片数, 实例数, P, R, AP50, AP@[.5:.95], AR@100), ...]

iou_type（任务轴）："bbox" 只比框；"segm" 用掩码 IoU（结果需带 RLE segmentation，由
Detections.masks 现编码）。同一份结果里 bbox 与 segmentation 并存，故分割评估只需构造两个
评估器（bbox + segm），指标口径与官方发布的 Box/Mask 双表一致。
"""

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

__all__ = ["CocoEvaluator", "build_vocab_map", "encode_mask_rle"]


def build_vocab_map(vocab_names, dataset_names, synonyms=None):
    """YOLOE pf 评估映射：数据集类别名 -> 词汇索引

    返回 {vocab_idx: dataset_idx}（推理侧 Detections.class_ids 是词汇索引、评估器要的是
    数据集索引 0..nc-1，此函数是两者之间的唯一桥梁，scripts/eval.py 用）。
    类别名先在词汇里精确匹配，再走 synonyms（数据集类名 -> 词汇名，来自数据集描述符的
    vocab_synonyms 字段）；仍不中 -> ValueError（列出缺失类别名，诚实报错而非静默丢类）。
    """
    v2i = {n: i for i, n in enumerate(vocab_names)}
    mapping, missing = {}, []
    for j, n in enumerate(dataset_names):
        hit = n if n in v2i else (synonyms or {}).get(n)
        if hit is None or hit not in v2i:
            missing.append(n)
        else:
            mapping[v2i[hit]] = j
    if missing:
        raise ValueError(f"dataset classes not in the model vocabulary "
                         f"({len(missing)}/{len(dataset_names)}): {missing[:10]}"
                         f"{'...' if len(missing) > 10 else ''} — add vocab_synonyms entries "
                         f"to the dataset descriptor")
    return mapping

# COCOeval 数组索引：area 'all' = 0；maxDets=100 = 2（params.maxDets=[1,10,100]）
_AREA_ALL, _MAXDET_100 = 0, 2

def encode_mask_rle(mask):
    """二值掩码 -> pycocotools RLE（COCO 结果格式的 "segmentation" 字段）

    掩码须为原图分辨率（与 GT 掩码同尺度）；pycocotools.mask.encode 要求 Fortran 序 uint8。
    返回 {"size": [h, w], "counts": str}——counts 是官方压缩 RLE（bytes -> ASCII 字符串，
    loadRes 两种都收，字符串便于直接写 results.json）。
    """
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


_EMPTY_METRICS = {
    "mAP@[.5:.95]": 0.0,
    "mAP@50": 0.0,
    "mAP@75": 0.0,
    "mAP_small": 0.0,
    "mAP_medium": 0.0,
    "mAP_large": 0.0,
    "AR@100": 0.0,
    "P": 0.0,
    "R": 0.0,
    "images": 0,
    "per_class": [],
}

# COCO keypoints 的 stats 槽位与 bbox 不同（10 项，无 small；maxDets=20）：
# [AP, AP50, AP75, AP_medium, AP_large, AR, AR50, AR75, AR_medium, AR_large]
_EMPTY_POSE_METRICS = {
    "AP": 0.0, "AP50": 0.0, "AP75": 0.0,
    "AP_medium": 0.0, "AP_large": 0.0,
    "AR": 0.0, "AR50": 0.0, "AR75": 0.0,
    "AR_medium": 0.0, "AR_large": 0.0,
    "images": 0,
    "per_class": [],
}


def pr_at_max_f1(prec, rec_thrs, k, iou=0, area=_AREA_ALL, maxdet=_MAXDET_100):
    """per-class P/R：101 点召回网格上 F1 最大点的 (P, R)

    Args:
        prec: COCOeval `eval["precision"]`，(T, 101, K, A, M)，插值后的查准率
        rec_thrs: 召回网格（`params.recThrs`，0..1 共 101 点）
        k: 类别下标
    """
    p = prec[iou, :, k, area, maxdet]
    keep = p > -1  # -1 = 该组合无有效评估（无 GT / IoU 过严）
    p, r = p[keep], rec_thrs[keep]
    if not len(p):
        return 0.0, 0.0
    f1 = np.where(p + r > 0, 2.0 * p * r / np.maximum(p + r, 1e-12), 0.0)
    i = int(np.argmax(f1))
    return float(p[i]), float(r[i])


def _make_coco(gt):
    """ann json 路径或 GT dict -> pycocotools COCO 对象

    COCO() 只接受路径（内部直接 open()），dict 形态手动装配（赋 dataset + 建索引）。
    """
    if isinstance(gt, dict):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        return coco
    return COCO(gt)


class CocoEvaluator:
    """累积预测 -> COCOeval，compute() 输出 COCO 指标与 per-class 明细

    Args:
        gt: GT 来源——ann json 路径 | COCO GT dict | 返回 GT dict 的 callable（惰性物化）
            callable 形态供 YOLO 数据集使用：归一化标签的像素化要等图尺寸，尺寸在评估循环里才拿到，
            因此 GT dict 只能在 compute()（循环结束后）现搭
        nc: 类别数；callable 形态必填（dict 形态的 category_id 即 0..nc-1，建恒等映射）
        iou_type: "bbox"（框 IoU）| "segm"（掩码 IoU；update 需要 Detections.masks）
    """

    def __init__(self, gt=None, nc=None, iou_type="bbox"):
        if iou_type not in ("bbox", "segm", "keypoints"):
            raise ValueError(f"iou_type must be 'bbox', 'segm' or 'keypoints', got {iou_type!r}")
        self.iou_type = iou_type
        self._gt_lazy = None
        if callable(gt):
            if nc is None:
                raise ValueError("CocoEvaluator: `nc` is required when `gt` is a callable (lazy GT source)")
            self.coco_gt = None
            self._gt_lazy = gt
            self.idx_to_cat_id = {i: i for i in range(nc)}  # dict 形态：category_id 恰为 0..nc-1
        else:
            self.coco_gt = _make_coco(gt)
            cat_ids = sorted(self.coco_gt.getCatIds())
            self.idx_to_cat_id = {i: cid for i, cid in enumerate(cat_ids)}  # 0..nc-1 -> COCO category_id
        self.results = []
        self.image_ids = set()  # 全部评估图（含零检出）——compute 时作为 params.imgIds

    def _materialize(self):
        """惰性 GT：首次需要时调用 callable 现搭（compute 已在 redirect_prints 内，杂音不外泄）"""
        if self.coco_gt is None:
            self.coco_gt = _make_coco(self._gt_lazy())
        return self.coco_gt

    def update(self, image_id, detections):
        """累积一张图的结果（COCO 结果格式：xywh + category_id + score [+ segmentation RLE]）

        segm 口径下每条结果附 RLE（掩码现编码；Detections.masks 是原图分辨率，与 GT 同尺度）。
        keypoints 口径写 `keypoints`（K*3，原图像素 x,y,v）；COCO keypoints 结果格式没有 bbox。
        bbox 字段始终写——同一份结果可同时喂给 bbox 与 segm 两个评估器。
        即使 detections 为空也记录 image_id：漏检图必须计入评估，否则 mAP 虚高。
        """
        self.image_ids.add(int(image_id))
        masks = getattr(detections, "masks", None)
        keypoints = getattr(detections, "keypoints", None)
        if self.iou_type == "segm" and masks is None:
            raise ValueError("segm evaluation requires Detections.masks (engine returned none)")
        if self.iou_type == "keypoints" and keypoints is None:
            raise ValueError("keypoints evaluation requires Detections.keypoints (engine returned none)")
        for i, (box, score, cls_idx) in enumerate(zip(detections.boxes, detections.scores, detections.class_ids)):
            x1, y1, x2, y2 = box
            res = {
                "image_id": int(image_id),
                "category_id": self.idx_to_cat_id[int(cls_idx)],
                "score": float(score),
            }
            if self.iou_type == "keypoints":
                res["keypoints"] = [float(v) for v in keypoints[i].reshape(-1)]
            else:
                res["bbox"] = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            if self.iou_type == "segm":  # 只有 segm 评估器才付出 RLE 编码开销
                res["segmentation"] = encode_mask_rle(masks[i])
            self.results.append(res)

    def compute(self):
        """返回 COCO 指标 dict（无匹配时 -1 归一化为 0；完全无预测时 pycocotools 会崩溃，直接返回 0）"""
        if self.iou_type == "keypoints":
            return self._compute_keypoints()
        if not self.results:
            return dict(_EMPTY_METRICS)
        coco_gt = self._materialize()
        coco_dt = coco_gt.loadRes(self.results)
        coco_eval = COCOeval(coco_gt, coco_dt, self.iou_type)
        # 评估范围 = 本次实际遍历的图片集合（含零检出图；否则漏检不计入，--limit 也会被稀释）
        coco_eval.params.imgIds = (sorted(self.image_ids) if self.image_ids
                                   else sorted({r["image_id"] for r in self.results}))
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        s = np.nan_to_num(coco_eval.stats, nan=-1.0).clip(min=0.0)
        per_class = self._per_class(coco_eval, coco_gt)
        return {
            "mAP@[.5:.95]": round(float(s[0]), 4),
            "mAP@50": round(float(s[1]), 4),
            "mAP@75": round(float(s[2]), 4),
            "mAP_small": round(float(s[3]), 4),
            "mAP_medium": round(float(s[4]), 4),
            "mAP_large": round(float(s[5]), 4),
            "AR@100": round(float(s[8]), 4),  # stats[8] = AR @ maxDets=100
            # P/R 无官方 stats 槽位：取各类 best-F1 点的均值（ultralytics "all" 行同口径）
            "P": round(float(np.mean([r[3] for r in per_class])) if per_class else 0.0, 4),
            "R": round(float(np.mean([r[4] for r in per_class])) if per_class else 0.0, 4),
            "images": len(coco_eval.params.imgIds),
            "per_class": per_class,
        }

    def _compute_keypoints(self):
        """COCO keypoints 协议（OKS）：stats 槽位与 bbox 不同，单独一套返回结构"""
        if not self.results:
            return dict(_EMPTY_POSE_METRICS)
        coco_gt = self._materialize()
        coco_dt = coco_gt.loadRes(self.results)
        coco_eval = COCOeval(coco_gt, coco_dt, "keypoints")
        n_kpt = len(self.results[0]["keypoints"]) // 3  # 每条结果 K*3（x,y,v 交错）
        if n_kpt != 17:  # pycocotools 硬编码 COCO-17 sigmas；自定义 K 与 FastPoseMetrics 同口径
            coco_eval.params.kpt_oks_sigmas = np.ones(n_kpt, np.float64) / n_kpt
        coco_eval.params.imgIds = (sorted(self.image_ids) if self.image_ids
                                   else sorted({r["image_id"] for r in self.results}))
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        s = np.nan_to_num(coco_eval.stats, nan=-1.0).clip(min=0.0)
        return {
            "AP": round(float(s[0]), 4),
            "AP50": round(float(s[1]), 4),
            "AP75": round(float(s[2]), 4),
            "AP_medium": round(float(s[3]), 4),
            "AP_large": round(float(s[4]), 4),
            "AR": round(float(s[5]), 4),
            "AR50": round(float(s[6]), 4),
            "AR75": round(float(s[7]), 4),
            "AR_medium": round(float(s[8]), 4),
            "AR_large": round(float(s[9]), 4),
            "images": len(coco_eval.params.imgIds),
            "per_class": self._per_class_keypoints(coco_eval, coco_gt),
        }

    def _per_class_keypoints(self, coco_eval, coco_gt):
        """per-class pose 明细：row = (name, n_img, n_inst, AP, AP50, AP75, AP_medium, AP_large, AR)

        keypoints eval 的 precision 形状 (T, R, K, A, M)，A=3（all/medium/large）、M=1
        （maxDets=20）；AP 取 area=all 的 T×R 有效点均值，AR 取 recall 的有效点均值。
        """
        eval_img_ids = set(coco_eval.params.imgIds)
        prec = coco_eval.eval["precision"]  # (T, R, K, A, M)
        recall = coco_eval.eval["recall"]  # (T, K, A, M)
        rows = []
        for k, cat_id in self.idx_to_cat_id.items():
            img_ids = [i for i in coco_gt.getImgIds(catIds=cat_id) if i in eval_img_ids]
            if not img_ids:
                continue
            p_all = prec[:, :, k, 0, 0]
            p_all = p_all[p_all > -1]
            ap = float(p_all.mean()) if len(p_all) else 0.0
            p50 = prec[0, :, k, 0, 0]
            p50 = p50[p50 > -1]
            ap50 = float(p50.mean()) if len(p50) else 0.0
            p75 = prec[5, :, k, 0, 0]
            p75 = p75[p75 > -1]
            ap75 = float(p75.mean()) if len(p75) else 0.0
            p_med = prec[:, :, k, 1, 0]
            p_med = p_med[p_med > -1]
            ap_medium = float(p_med.mean()) if len(p_med) else 0.0
            p_large = prec[:, :, k, 2, 0]
            p_large = p_large[p_large > -1]
            ap_large = float(p_large.mean()) if len(p_large) else 0.0
            r_all = recall[:, k, 0, 0]
            r_all = r_all[r_all > -1]
            ar = float(r_all.mean()) if len(r_all) else 0.0
            name = coco_gt.cats[cat_id]["name"]
            n_inst = len(coco_gt.getAnnIds(imgIds=img_ids, catIds=cat_id))
            rows.append((name, len(img_ids), n_inst, ap, ap50, ap75, ap_medium, ap_large, ar))
        return rows

    def _per_class(self, coco_eval, coco_gt):
        """per-class 明细（仅含评估范围内有 GT 的类别）

        row = (类别名, 图片数, 实例数, P, R, AP50, AP@[.5:.95], AR@100)
        """
        eval_img_ids = set(coco_eval.params.imgIds)
        prec = coco_eval.eval["precision"]  # (T, R, K, A, M)
        rec_thrs = coco_eval.params.recThrs  # 101 点召回网格
        recall = coco_eval.eval["recall"]  # (T, K, A, M)
        rows = []
        for k, cat_id in self.idx_to_cat_id.items():
            img_ids = [i for i in coco_gt.getImgIds(catIds=cat_id) if i in eval_img_ids]
            if not img_ids:
                continue
            p50 = prec[0, :, k, _AREA_ALL, _MAXDET_100]
            p50 = p50[p50 > -1]
            ap50 = float(np.mean(p50)) if len(p50) else 0.0
            p = prec[:, :, k, _AREA_ALL, _MAXDET_100]
            p = p[p > -1]
            ap = float(np.mean(p)) if len(p) else 0.0
            r = recall[:, k, _AREA_ALL, _MAXDET_100]
            r = r[r > -1]
            ar = float(np.mean(r)) if len(r) else 0.0
            pr, rr = pr_at_max_f1(prec, rec_thrs, k)
            name = coco_gt.cats[cat_id]["name"]
            n_inst = len(coco_gt.getAnnIds(imgIds=img_ids, catIds=cat_id))
            rows.append((name, len(img_ids), n_inst, pr, rr, ap50, ap, ar))
        return rows
