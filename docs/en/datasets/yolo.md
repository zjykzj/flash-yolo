# YOLO format

Shared descriptor fields: [README.md](README.md). The YOLO format uses `labels/*.txt`; there is
no json annotation file.

## 1. Layout and descriptor

```text
<root>/
├── images/train/      # images (or a .txt image list)
├── images/val/
├── labels/train/      # txt files matching image stems
└── labels/val/
```

```yaml
format: yolo
path: /path/to/mydata
names: [cat, dog]
train: {images: images/train}     # labels default = images -> labels
val:   {images: images/val}
```

- `labels` is optional: when omitted, the `images` segment in the `images` path is replaced with
  `labels`.
- `images` may also be a `.txt` image list (one path per line).
- The `ann` key is **forbidden** (errors out).

## 2. Detection labels

Each line is `cls xc yc w h`, coordinates normalized to `[0,1]`; an empty file = all background.

**Two-level label lookup fallback**:

1. `<stem>.txt` first;
2. on miss, fall back to `str(int(stem)).txt` — compatible both with dataflow-cv `coco2yolo`
   naming by **COCO image id** (`000000397133.jpg` → `397133.txt`) and with `1.txt ↔ 000001.jpg`.

**All-background guard**: zero hits across the whole directory errors out — otherwise training
would silently run on 100% background.

## 3. Segmentation labels

For `--model yolo26-seg` / `flash-yolo-seg`:

- **Polygon rows**: `cls x1 y1 x2 y2 ...` (normalized, >= 3 points); boxes are the polygon
  bounding box.
- **bbox row fallback**: 5 columns `cls xc yc w h` are treated as rectangles (mixed annotations
  allowed), counted in `n_seg_fallback` and shown in the scan line.
- The detection parser errors on >5 columns: `polygon labels require a segmentation dataset/model`.
- Pixel GT depends on image size: `targets()` / `gt_dict()` work only after `load_image(idx)` has
  recorded `(h, w)` (the eval loop satisfies this naturally; a custom script fetching GT first
  gets an explicit error).

## 4. Pose labels

For `--model yolo26-pose` / `flash-yolo-pose`, row format follows `kpt_shape: [K, D]` exactly:

- **D=3** (with visibility, recommended): `cls xc yc w h px py v ...` (5+3K columns); v is an
  integer **0/1/2** (0 = unlabeled, 1 = labeled but not visible, 2 = visible — COCO keypoints
  convention; the training target is v>0).
- **D=2** (no visibility): `cls xc yc w h px py ...` (5+2K columns).
- **5-column bbox row fallback** (D=3 only): treated as all-v=0 keypoints (box supervision,
  no keypoint supervision — same semantics as COCO `num_keypoints=0` annotations), counted in
  `n_kpt_fallback` and shown in the scan line; D=2 has no v mask, so fallback points would
  become real supervision targets — 5-column rows error out.
- `require_keypoints` filtering: images without >=1 v>0 keypoint are dropped entirely (not
  backgrounds, not negatives — the COCO-pose 2,346-image convention); an empty split after
  filtering errors out.

The descriptor adds `kpt_shape` (structural) plus optional `flip_idx` / `kpt_names` / `skeleton`
(flip reordering, eval GT keypoint names, visualization skeleton) on top of the detection fields:

```yaml
format: yolo
path: /path/to/mydata
names: [person]
kpt_shape: [17, 3]                       # structural, must match the weights metadata
flip_idx: [0, 2, 1, 4, 3, ...]           # keypoint reorder for horizontal flips (optional)
kpt_names: {0: [nose, left_eye, ...]}    # keypoint names for eval GT / visualization (optional)
skeleton: [[15, 13], [13, 11], ...]      # 0-based point pairs for drawing (optional)
train: {images: images/train}
val:   {images: images/val}
```

Evaluation assembles a COCO keypoints GT dict on the fly (`keypoints` + `num_keypoints` +
category keypoint names and a 1-based skeleton) and runs pycocotools OKS; **OKS uses the bbox
area** (txt has no segmentation area), which differs from the COCO json annotation-area
convention — cross-format numbers are not directly comparable (see Gotchas).

## 5. Conversion

```bash
# COCO -> YOLO (detection + segmentation, one command; requires dataflow-cv >= 3.2.0)
dataflow-cv convert coco2yolo <json> <out-yolo>

# COCO keypoints -> YOLO-pose (requires dataflow-cv >= 4.0.0)
dataflow-cv convert coco2yolo <person_keypoints.json> <out-yolo> \
    --pose --save-kpts-config <kpts.yaml>
```

dataflow-cv (`pip install dataflow-cv`) writes both detection bbox rows and
segmentation polygon rows: multi-segment polygons are merged into one outline (official merge
convention), RLE is decoded to polygons, **iscrowd=1 is skipped by default** (`--save-crowd`
keeps it), and annotations with missing segmentation fall back to bbox rows.
`--pose` writes 5+3K pose rows (v keeps 0/1/2, v=0 points normalized to (0,0)) and **skips
instances without valid keypoints**; `--save-kpts-config` writes a sidecar with per-class
keypoint names and the skeleton, which you can copy into the descriptor's `kpt_names` /
`skeleton` (the sidecar skeleton is already 0-based). Output =
`classes.txt` + `labels/<stem>.txt` (`images/` is empty — symlink it); `classes.txt` is a
conversion by-product this project does not consume — class names come from the descriptor
`names`.

## 6. Gotchas

- YOLO has no crowd concept (dropped at conversion); COCO val keeps crowd — the val-number
  difference between formats comes only from this.
- `--limit N` takes the first N by filename order, unlike COCO's json order; compare formats
  with the full set or aligned subsets.
- Zero hits across the directory errors out (all-background guard); never train on an empty
  labels directory.
- Segmentation all-fallback errors out; mixed annotations may contain some bbox rows, but at
  least one usable polygon/box must remain.
- **Pose OKS area convention**: YOLO txt uses bbox area while COCO json uses the annotation
  (segmentation) area; with the same weights and images the YOLO side scores higher (a 125-image
  subset measured ~0.1 AP; with equal areas the two formats agree within <0.005). Compare
  trends only within one format.
- Pose formal evaluation (`scripts/eval.py`) requires D=3 (pycocotools OKS uses x,y,v); D=2
  supports training/inference only. Formal evaluation with K≠17 works (sigmas become ones(k)/k,
  matching the training metrics).
