"""YOLO-pose txt：关键点解析、数据集契约、require_keypoints 过滤、与 COCO json 路径等价"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from config.datasets import load_dataset
from config.train_config import TrainConfig
from data.build import build_eval_dataset, build_train_dataset
from data.loader import collate_pose_fn
from data.yolo import YoloDataset, YoloTrainDataset, parse_label_file_pose

SIZE = 64
K = 5
FLIP_IDX = [4, 3, 2, 1, 0]


def _write_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((SIZE, SIZE, 3), 200, np.uint8))


def _pose_descriptor(tmp_path, root, fmt, d=3, k=K):
    """format + POSE_KEYS 描述符（kpt_names/skeleton 逐类/逐点写全）"""
    flip = FLIP_IDX if k == K else list(range(k))
    names = ", ".join(f"k{i}" for i in range(k))
    pose = (f"kpt_shape: [{k}, {d}]\nflip_idx: {flip}\n"
            f"kpt_names: {{0: [{names}]}}\nskeleton: [[0, 1], [1, 2]]\n")
    if fmt == "yolo":
        body = (f"format: yolo\npath: {root}\nnames: [a, b]\n{pose}"
                f"train: {{images: images/train, labels: labels/train}}\n"
                f"val: {{images: images/train, labels: labels/train}}\n")
    else:
        body = (f"format: coco\npath: {root}\nnames: [a, b]\n{pose}"
                f"train: {{images: images/train, ann: annotations/instances_train.json}}\n"
                f"val: {{images: images/train, ann: annotations/instances_train.json}}\n")
    p = tmp_path / f"{fmt}-{d}.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def _pixel_kpts(x1, y1, x2, y2, v=None):
    """K 个落在框内的关键点（像素 x,y[,v] 交错）"""
    out = []
    for q in range(K):
        out += [x1 + (q + 0.5) / K * (x2 - x1), y1 + (q + 0.5) / K * (y2 - y1)]
        if v is not None:
            out.append(v[q])
    return out


def _make_pair(tmp_path, d=3):
    """同一几何：关键点实例 + 5 列 bbox 回退实例（COCO json / YOLO txt 各一份）"""
    root = tmp_path / "data"
    _write_image(root / "images" / "train" / "0001.jpg")
    (root / "labels" / "train").mkdir(parents=True)
    (root / "annotations").mkdir(parents=True)
    # class0: 框 [8,8,40,40]，关键点 v=[2,2,1,0,2]（num_keypoints=4）
    v = [2, 2, 1, 0, 2]
    kpx = _pixel_kpts(8, 8, 40, 40, v if d == 3 else None)
    kpn = []
    for i, x in enumerate(kpx):
        if d == 3 and i % 3 == 2:
            kpn.append(int(x))  # v 原样（0/1/2），只归一化 x/y
        else:
            kpn.append(round(x / SIZE, 6))
    line0 = "0 0.375 0.375 0.5 0.5 " + " ".join(str(x) for x in kpn)  # 框 [8,8,40,40]
    line1 = "1 0.78125 0.21875 0.1875 0.1875" if d == 3 else ""  # 5 列回退（仅 D=3）
    (root / "labels" / "train" / "0001.txt").write_text(
        line0 + "\n" + (line1 + "\n" if line1 else ""), encoding="utf-8")
    anns = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "bbox": [8, 8, 32, 32], "area": 1024,
             "keypoints": kpx, "num_keypoints": 4}]
    if d == 3:
        anns.append({"id": 2, "image_id": 1, "category_id": 2, "iscrowd": 0,
                     "bbox": [44, 8, 12, 12], "area": 144,
                     "keypoints": [0] * (3 * K), "num_keypoints": 0})
    (root / "annotations" / "instances_train.json").write_text(json.dumps(
        {"images": [{"id": 1, "file_name": "0001.jpg", "width": SIZE, "height": SIZE}],
         "annotations": anns,
         "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}))
    return _pose_descriptor(tmp_path, root, "coco", d=d), _pose_descriptor(tmp_path, root, "yolo", d=d)


def test_parse_label_file_pose(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.1 0.2 0.3 0.4 "
                 "0.01 0.02 2 0.03 0.04 1 0.05 0.06 0 0.07 0.08 2 0.09 0.1 2\n"
                 "1 0.7 0.3 0.2 0.1\n", encoding="utf-8")
    lbs, kps, nfb = parse_label_file_pose(p, 2, (K, 3))
    assert lbs.shape == (2, 5) and nfb == 1
    assert np.allclose(lbs[0], [0, 0.1, 0.2, 0.3, 0.4])
    assert kps.shape == (2, K, 3)
    assert np.allclose(kps[0, :, 2], [2, 1, 0, 2, 2]) and np.all(kps[1] == 0)
    row = " ".join(["0.3 0.4 2"] * K)
    bad = ["0 0.1 0.1 0.2 0.2 0.99\n",                                   # 6 列（预测带 conf）
           "0 0.1 0.1 0.2 0.2 0.3 0.4 2 0.3 0.4 2\n",                    # 列数不足
           f"2 0.1 0.1 0.2 0.2 {row}\n",                                 # 类越界
           "0 0.1 0.1 0 0.2 " + row + "\n",                              # 退化框
           "0 0.1 0.1 0.2 0.2 " + " ".join(["nan 0.4 2"] + ["0.3 0.4 2"] * (K - 1)) + "\n",  # 非有限
           "0 0.1 0.1 0.2 0.2 " + " ".join(["0.3 0.4 0.5"] + ["0.3 0.4 2"] * (K - 1)) + "\n",  # v 非整数
           "0 0.1 0.1 0.2 0.2 " + " ".join(["0.3 0.4 3"] + ["0.3 0.4 2"] * (K - 1)) + "\n"]   # v 越界
    for line in bad:
        p.write_text(line, encoding="utf-8")
        with pytest.raises(ValueError):
            parse_label_file_pose(p, 2, (K, 3))
    # D=2：正常行 / 5 列回退报错 / 列数错误报错
    p.write_text("0 0.1 0.2 0.3 0.4 " + " ".join(["0.01 0.02"] * K) + "\n", encoding="utf-8")
    lbs, kps, nfb = parse_label_file_pose(p, 2, (K, 2))
    assert lbs.shape == (1, 5) and kps.shape == (1, K, 2) and nfb == 0
    p.write_text("0 0.1 0.1 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="D=3"):
        parse_label_file_pose(p, 2, (K, 2))
    p.write_text("0 0.1 0.1 0.2 0.2 0.3 0.4\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_label_file_pose(p, 2, (K, 2))


def test_yolo_pose_dataset_contract(tmp_path):
    _, yolo_desc = _make_pair(tmp_path)
    cfg = TrainConfig(imgsz=SIZE, mosaic=0.0, fliplr=0.0, mixup=0.0, cutmix=0.0)
    spec = load_dataset(yolo_desc)
    ds = build_train_dataset(cfg, spec, "train", augment=False, task="pose")
    assert ds.use_keypoints and ds.n_kpt_fallback == 1
    assert ds.kpt_shape == (K, 3) and ds.flip_idx == tuple(FLIP_IDX)
    img, lbs, kpts = ds.load_image(0)
    assert img.shape == (SIZE, SIZE, 3) and lbs.shape == (2, 5)
    assert np.allclose(lbs[0, 1:], [8, 8, 40, 40]) and np.allclose(lbs[1, 1:], [44, 8, 56, 20])
    assert kpts.shape == (2, K, 3)
    assert np.allclose(kpts[0, :, 2], [2, 2, 1, 0, 2]) and np.all(kpts[1] == 0)  # v 原样
    assert np.allclose(kpts[0, 0, :2], [11.2, 11.2], atol=1e-3)  # 归一化 -> 像素
    # letterbox（图与 imgsz 同尺寸 -> ratio=1/pad=0）：ds[0] 与 load_image 一致
    t, t_lbs, t_kpts = ds[0]
    assert t.shape == (3, SIZE, SIZE) and t_lbs.shape == (2, 5) and t_kpts.shape == (2, K, 3)
    assert np.allclose(t_kpts, kpts, atol=1e-3)
    # 评估侧：keypoints/areas/gt_dict（keypoints 协议三字段 + 类别关键点名/骨架）
    ev = build_eval_dataset(spec, "train", task="pose")
    ev.load_image(0)
    assert ev.keypoints(0).shape == (2, K, 3)
    assert np.allclose(ev.areas(0), [1024.0, 144.0])
    gt = ev.gt_dict()
    anns = gt["annotations"]
    assert len(anns) == 2
    assert np.allclose(anns[0]["keypoints"],
                       np.array(_pixel_kpts(8, 8, 40, 40, [2, 2, 1, 0, 2]), np.float32), atol=1e-3)
    assert anns[0]["num_keypoints"] == 4 and anns[1]["num_keypoints"] == 0
    assert gt["categories"][0]["keypoints"] == [f"k{i}" for i in range(K)]
    assert gt["categories"][0]["skeleton"] == [[1, 2], [2, 3]]  # 描述符 0-based -> GT 1-based


def test_pose_corrupt_image_returns_empty(tmp_path):
    root = tmp_path / "data"
    _write_image(root / "images" / "train" / "0001.jpg")
    (root / "images" / "train" / "0002.jpg").write_bytes(b"not an image")
    (root / "labels" / "train").mkdir(parents=True)
    row = "0 0.25 0.25 0.5 0.5 " + " ".join(["0.3 0.4 2"] * K)
    for name in ("0001", "0002"):
        (root / "labels" / "train" / f"{name}.txt").write_text(row + "\n", encoding="utf-8")
    desc = _pose_descriptor(tmp_path, root, "yolo")
    cfg = TrainConfig(imgsz=SIZE)
    ds = build_train_dataset(cfg, load_dataset(desc), "train", augment=False, task="pose")
    img, lbs, kpts = ds.load_image(1)
    assert img.shape == (SIZE, SIZE, 3) and len(lbs) == 0 and kpts.shape == (0, K, 3)
    assert ds.n_corrupt == 1


def test_require_keypoints_filter(tmp_path):
    root = tmp_path / "data"
    for i in (1, 2, 3):
        _write_image(root / "images" / "train" / f"000{i}.jpg")
    (root / "labels" / "train").mkdir(parents=True)
    row_ok = "0 0.25 0.25 0.5 0.5 " + " ".join(["0.3 0.4 2"] * K)
    row_v0 = "0 0.25 0.25 0.5 0.5 " + " ".join(["0.3 0.4 0"] * K)
    (root / "labels" / "train" / "0001.txt").write_text(row_ok + "\n", encoding="utf-8")
    (root / "labels" / "train" / "0002.txt").write_text(row_v0 + "\n", encoding="utf-8")
    # 0003 无标签文件（pose 协议下同样被过滤，不算背景）
    desc = _pose_descriptor(tmp_path, root, "yolo")
    spec = load_dataset(desc)
    cfg = TrainConfig(imgsz=SIZE)
    ds = build_train_dataset(cfg, spec, "train", augment=False, task="pose")
    assert len(ds) == 1 and ds.n_instances == 1 and ds.n_backgrounds == 0
    # 全过滤 -> 明确报错（而不是安静地训练空集）
    (root / "labels" / "train" / "0001.txt").write_text(row_v0 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="require_keypoints"):
        build_train_dataset(cfg, spec, "train", augment=False, task="pose")


def test_pose_flip_lr_uses_descriptor_flip_idx(tmp_path):
    _, yolo_desc = _make_pair(tmp_path)
    cfg = TrainConfig(imgsz=SIZE, mosaic=0.0, fliplr=1.0, flipud=0.0, mixup=0.0, cutmix=0.0,
                      degrees=0.0, translate=0.0, aug_scale=0.0, shear=0.0, perspective=0.0)
    ds = build_train_dataset(cfg, load_dataset(yolo_desc), "train", augment=True, task="pose")
    assert ds.flip_idx == tuple(FLIP_IDX)
    for _ in range(3):
        img, labels, kpts = ds[0]
        assert img.shape == (3, SIZE, SIZE)
        assert len(labels) == len(kpts) and np.isfinite(kpts).all()
        # 恒等仿射 + 必然水平翻转：x = SIZE - 原x，再按 FLIP_IDX（反序）重排 -> 升序
        assert np.allclose(kpts[0, :, 0], sorted(SIZE - x for x in (11.2, 17.6, 24.0, 30.4, 36.8)),
                           atol=1e-3)
        assert np.allclose(kpts[0, :, 2], [2, 0, 1, 2, 2])  # v 随 flip_idx 重排
        assert np.all(kpts[1, :, 2] == 0)  # 回退行 v 恒 0（官方口径：坐标镜像、v 掩码）


def test_pose_collate_shapes(tmp_path):
    _, yolo_desc = _make_pair(tmp_path)
    cfg = TrainConfig(imgsz=SIZE, mosaic=0.0, fliplr=0.0, mixup=0.0, cutmix=0.0)
    ds = build_train_dataset(cfg, load_dataset(yolo_desc), "train", augment=False, task="pose")
    imgs, targets, keypoints = collate_pose_fn([ds[0]], (K, 3))
    assert imgs.shape == (1, 3, SIZE, SIZE)
    assert targets.shape == (2, 6) and keypoints.shape == (2, K, 3)
    assert np.allclose(targets[:, 0], [0, 0])  # batch_idx


def test_d2_train_supported_eval_gt_dict_errors(tmp_path):
    _, yolo_desc = _make_pair(tmp_path, d=2)
    cfg = TrainConfig(imgsz=SIZE, mosaic=0.0, fliplr=0.0, mixup=0.0, cutmix=0.0)
    spec = load_dataset(yolo_desc)
    ds = build_train_dataset(cfg, spec, "train", augment=False, task="pose")
    assert ds.kpt_shape == (K, 2)
    img, lbs, kpts = ds.load_image(0)
    assert lbs.shape == (1, 5) and kpts.shape == (1, K, 2)
    t, t_lbs, t_kpts = ds[0]
    assert t_kpts.shape == (1, K, 2)
    # 训练中验证路径可用（FastPoseMetrics 有 D=2 分支）；正式评估的 GT 现搭直接报错
    ev = build_eval_dataset(spec, "train", task="pose")
    ev.load_image(0)
    assert ev.keypoints(0).shape == (1, K, 2)
    with pytest.raises(ValueError, match=r"kpt_shape \[K, 3\]"):
        ev.gt_dict()


def test_factory_returns_yolo_classes_pose(tmp_path):
    _, yolo_desc = _make_pair(tmp_path)
    cfg = TrainConfig(imgsz=SIZE)
    spec = load_dataset(yolo_desc)
    ds = build_train_dataset(cfg, spec, "train", augment=False, task="pose")
    assert isinstance(ds, YoloTrainDataset) and ds.use_keypoints
    ev = build_eval_dataset(spec, "train", task="pose")
    assert isinstance(ev, YoloDataset) and ev.kpt_shape == (K, 3)


def test_yolo_pose_matches_coco_path(tmp_path):
    """同几何：YOLO-pose txt 与 COCO json 的训练标签/关键点、GT 字段逐项等价"""
    coco_desc, yolo_desc = _make_pair(tmp_path)
    cfg = TrainConfig(imgsz=SIZE, mosaic=0.0, fliplr=0.0, mixup=0.0, cutmix=0.0)
    coco = build_train_dataset(cfg, load_dataset(coco_desc), "train", augment=False, task="pose")
    yolo = build_train_dataset(cfg, load_dataset(yolo_desc), "train", augment=False, task="pose")
    _, c_lbs, c_kpts = coco.load_image(0)
    _, y_lbs, y_kpts = yolo.load_image(0)
    assert np.allclose(c_lbs, y_lbs, atol=1e-3)
    assert np.allclose(c_kpts, y_kpts, atol=1e-3)
    y_ev = build_eval_dataset(load_dataset(yolo_desc), "train", task="pose")
    y_ev.load_image(0)
    raw = json.loads((Path(tmp_path) / "data" / "annotations" / "instances_train.json").read_text())
    for ya, ca in zip(y_ev.gt_dict()["annotations"], raw["annotations"]):
        assert np.allclose(ya["bbox"], ca["bbox"], atol=1e-3)
        assert np.allclose(ya["keypoints"], ca["keypoints"], atol=1e-3)
        assert ya["num_keypoints"] == ca["num_keypoints"] and ya["area"] == ca["area"]


def test_pose_evaluator_metrics_identical(tmp_path):
    """同 GT 双来源：COCO json 路径 vs YOLO txt 惰性 dict，完美预测 -> 指标一致（K=5 走 ones/k）"""
    from eval.coco_evaluator import CocoEvaluator
    from utils.engines import Detections
    coco_desc, yolo_desc = _make_pair(tmp_path)
    c_ev = build_eval_dataset(load_dataset(coco_desc), "train", task="pose")
    y_ev = build_eval_dataset(load_dataset(yolo_desc), "train", task="pose")
    c_ev.load_image(0)
    y_ev.load_image(0)
    dets = Detections(boxes=np.array([[8, 8, 40, 40]], np.float32),
                      scores=np.array([0.9], np.float32),
                      class_ids=np.array([0], np.int64),
                      keypoints=c_ev.keypoints(0)[:1].astype(np.float32))
    m1 = CocoEvaluator(gt=c_ev.gt_source(), nc=2, iou_type="keypoints")
    m2 = CocoEvaluator(gt=y_ev.gt_source(), nc=2, iou_type="keypoints")
    for m in (m1, m2):
        m.update(1, dets)
    a, b = m1.compute(), m2.compute()
    assert a["AP"] == 1.0 and b["AP"] == 1.0
    for k in ("AP", "AP50", "AP75", "AR"):
        assert a[k] == b[k], f"{k}: {a[k]} vs {b[k]}"
