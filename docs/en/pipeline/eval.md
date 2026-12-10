# Eval

> Entry point: `python scripts/eval.py --weights <w> --data <name|.yaml>`.

## 1. Scope

- **This script is the only source of external numbers**: COCO protocol runs on pycocotools,
  LVIS protocol on faster_coco_eval (`lvis_style`); the FastMetrics / FastLvisMetrics printed
  during training are for trends and best-picking only.
- Default convention: conf 0.001 / iou 0.7 / maxDets 300 (COCO protocol fixed 100, pose 20),
  evaluating the descriptor's `val` role in full (`--limit` takes the first N images and
  restricts GT to the same subset).

## 2. Usage

```bash
python scripts/eval.py --weights weights/yolo26n.safetensors --data coco                # E2E
python scripts/eval.py --weights weights/yolo26n.safetensors --data coco --nms          # o2m + NMS
python scripts/eval.py --weights weights/yolo26n.onnx --engine onnx --data coco         # switch runtime
python scripts/eval.py --weights w.safetensors --data coco --imgsz 416                  # input size
python scripts/eval.py --weights w.safetensors --data coco --split val --limit 100      # subset
python scripts/eval.py --weights weights/yolo26n-seg.safetensors --data coco            # Box + Mask
python scripts/eval.py --weights weights/yolo26n-pose.safetensors --data coco-pose      # Pose (OKS)
python scripts/eval.py --weights weights/yolo26n-pose.safetensors --data coco-pose --nms  # Pose o2m+NMS
python scripts/eval.py --weights weights/yoloe-26n-seg-pf.safetensors --data coco       # pf vocab mapping
python scripts/eval.py --weights weights/yoloe-26n-seg.safetensors --data lvis          # text prompts (1203 classes)
python scripts/eval.py --weights weights/yoloe-26n-seg.safetensors --data lvis-minival  # LVIS minival (5k)
python scripts/eval.py --weights weights/yoloe-26n-seg.safetensors --data coco --visual-prompt prompt.json  # visual prompts
python scripts/eval.py --weights weights/yoloe-26n-seg.safetensors --data lvis-minival \
    --refer-data lvis --refer-split train --refer-limit 1000                            # refer-dataset visual prompts
python scripts/eval.py --weights w.safetensors --data lvis-minival --eval-max-dets 100  # ultralytics-matching protocol
```

| Argument | Default | Description |
|---|---|---|
| `--weights` | — | `.safetensors` / `.onnx` / `.engine` |
| `--data` | — | descriptor (see [../datasets/README.md](../datasets/README.md)); yoloe text mode uses its names as the prompts |
| `--split` | `val` | role key (train/val/test) |
| `--engine` | `pt` | `pt` / `onnx` / `trt` |
| `--model` / `--scale` | inferred from weights | pass explicitly when nothing can be inferred |
| `--nms` | off | o2m + NMS (yolo26 family incl. pose + yoloe-26 text; errors for v3, prompt-free is E2E only; onnx/trt must be exported with `--nms`, checked via metadata) |
| `--conf` / `--iou` / `--max-det` | 0.001 / 0.7 / 300 | matches the official val convention |
| `--imgsz` | metadata > 640 | onnx follows the graph shape (conflicts error out) |
| `--limit` | 0 (full) | evaluate the first N images only (GT restricted to the same subset) |
| `--eval-style` | `auto` | `auto` (descriptor `eval_style`) / `coco` / `lvis` |
| `--eval-max-dets` | LVIS 300 | evaluator maxDets; `100` mirrors ultralytics' current val behavior |
| `--visual-prompt` | — | yoloe-26 visual mode: single refer-image JSON (bbox/mask; pt only; mix with `--classes`) |
| `--classes` | — | yoloe-26 pt text-prompt subset; combine with `--visual-prompt` for mixed prompts |
| `--text-encoder` | next to weights | MobileCLIP2-B `.safetensors`; use it for run-dir fine-tune checkpoints |
| `--refer-data` | — | yoloe-26 visual mode: refer dataset descriptor, one vpe per class from GT boxes |
| `--refer-split` / `--refer-limit` | train / 0 | refer-dataset role / first N images (0 = all) |
| `--summary-only` | off | print only the all row |
| `--single-cls` | off | single-class evaluation: map GT classes to 0 (not applicable to pose; the CLI errors out) |
| `--device` | auto | pt engine device |

## 3. Metric conventions and evaluation protocols

| Convention | Implementation | Use | Approximations |
|---|---|---|---|
| **Formal · COCO protocol** (default) | pycocotools | COCO external numbers, acceptance | — |
| **Formal · LVIS protocol** | faster_coco_eval (`lvis_style=True`) | LVIS / YOLOE open-vocabulary comparisons | — |
| In-training | pure-numpy FastMetrics / FastPoseMetrics / FastLvisMetrics | per-epoch trends + picking `best.safetensors` | COCO: ignores crowd, maxDets=100 (pose 20), no area grouping; pose ignores `num_keypoints==0` annotations and uses the annotation `area`; LVIS: valid classes + maxDets=300 + APr/APc/APf; greedy matching + 101-point interpolation |

FastMetrics tracks the formal convention well, but **cross-run comparisons and external
references always use the formal convention**.

### 3.1 LVIS protocol (`eval_style: lvis`)

Dataset layout, compat conversion and descriptor: [../datasets/lvis.md](../datasets/lvis.md).

LVIS annotations are not exhaustive, so evaluation must honor two image-level fields that
pycocotools does not understand:

- `neg_category_ids`: categories **verified absent** in that image — detections count as FP;
- `not_exhaustive_category_ids`: annotations for that category are **incomplete** — its
  detections are ignored;
- detections on `(image, category)` pairs that are neither GT nor in either list are dropped.

LVIS dataset descriptors therefore set `eval_style: lvis`; the evaluator switches to
faster_coco_eval with `lvis_style=True`, the official maxDets=300, and additionally reports
`APr / APc / APf`. **Running pycocotools on LVIS does not produce the LVIS metric** (the same
predictions can differ by several times) and must not be compared with published numbers.

- `--eval-max-dets 100`: ultralytics' current val sets only `lvis_style` and leaves
  faster_coco_eval's default `maxDets=[1,10,100]`; use this for a literal code-level match.
  The product default remains the official 300.
- LVIS minival is the 5,000 COCO val2017 images; compat conversion and the `lvis-minival`
  descriptor are documented in [../datasets/lvis.md](../datasets/lvis.md); use
  `--data lvis-minival`.
- `lvis_style` requires a `frequency` (r/c/f) on every category; the evaluator errors out
  clearly when it is missing.
- Training (`eval_style: lvis`) switches to `FastLvisMetrics`: detections are filtered by each
  image's GT ∪ `neg_category_ids`, maxDets=300, and AP / APr / APc / APf are reported. On the
  same checkpoint it is within ~0.005–0.009 AP of the formal LVIS evaluator; training logs
  remain trend/best-picking only. The COCO path keeps using `FastMetrics`.

## 4. Reading the output

```text
      Class           Images Instances         P         R     mAP50  mAP50-95    AR@100
      all               5000     36781    0.6220    0.4594    0.4863    0.3377    0.5561
      person            2693     11004    0.7892    0.6300    0.7221    0.4776    0.6174
      Size buckets   mAP_small ... · mAP_medium ... · mAP_large ...
      Thresholds     mAP50 ... · mAP75 ... · mAP50-95 ...
Speed: 27.0 ms/image = load 2.5 + preprocess 1.8 + inference 7.5 + postprocess 14.5 + other 0.7
       model-only inference 7.5 ms/image (133 img/s) at shape (1, 3, 640, 640)
```

- The per-class table lists only classes with GT inside the evaluation scope; the evaluator's
  `-1` invalid combinations are dropped during aggregation.
- Under the LVIS protocol the last column is `AR@300` (or the `--eval-max-dets` value), plus an
  `LVIS freq  APr ... · APc ... · APf ...` line.
- `Speed` is the per-stage cost of the evaluation pipeline (including loading and
  postprocessing); `model-only` is pure inference.
- Results land in `runs/val/valN/` (with `run.log`); `results.json` is a COCO result list that
  can be rescored directly with faster_coco_eval.

## 5. E2E vs NMS

- **E2E (default)**: o2o head, no NMS, output `(B,300,6)`; the official 40.1 goes through this.
- **NMS**: o2m head + class-aware NMS, usually ~0.9 points higher, slightly slower;
  `--agnostic-nms` switches to cross-class suppression. Supported by the yolo26 family and
  **yoloe-26 text mode**; prompt-free (lrpc) remains E2E only.
- **Single-class models**: `--single-cls` maps GT classes to 0 (model nc must be 1).
- YOLOv3-tiny has a single "decode + obj×cls + NMS" path; `--nms` / `--raw` error out.

## 6. Segmentation (yolo26-seg / flash-yolo-seg)

Segmentation weights automatically produce two tables: the same results evaluated by **box IoU
(Box)** and by **mask IoU (Mask)**.

- Masks are decoded to the original resolution by `utils/postprocess.process_mask`; the
  evaluator encodes RLE on the fly for pycocotools (`iou_type="segm"`).
- `runs/val/valN/results.json` writes the Mask group (with RLE) — submittable as COCO results.
- Mask decoding is pixel-identical with the official val pipeline (cross-checked by
  `tests/test_seg_inference.py`).
- Datasets accept COCO json and YOLO-seg txt; YOLO has no crowd, so its GT lacks crowd instances.
- In-training validation computes Box + Mask simultaneously (low-resolution approximation), best
  fitness = box + mask mAP50-95; formal numbers still come from this script.

## 7. Pose (yolo26-pose / flash-yolo-pose)

- `--data coco-pose`: COCO `person_keypoints_*.json`; **YOLO-pose txt descriptors work too**
  (`format: yolo` + `kpt_shape`, GT assembled from labels — see
  [../datasets/yolo.md](../datasets/yolo.md)). The evaluator uses `iou_type="keypoints"`
  (pycocotools OKS, `maxDets=20`). **Val only evaluates images with valid keypoints** (2,346 of
  COCO-pose, not 5,000): COCO filters by `num_keypoints > 0`, YOLO by per-row v>0.
- The table is `Class Images Instances AP AP50 AP75 AP(M) AP(L) AR`; there is no bbox-style P/R
  and no small bucket. `results.json` writes COCO keypoints results (`keypoints` + `score`).
- `--nms` uses the pose o2m branch; `--single-cls` is not applicable to pose.
- Formal evaluation requires **D=3** (OKS needs x,y,v; D=2 errors out clearly); K≠17 works
  (sigmas switch to ones(k)/k). YOLO-side OKS uses the bbox area (txt has no segmentation
  area) — a different convention than COCO json, so cross-format numbers are not directly
  comparable.
- FastPoseMetrics now follows the COCO keypoint convention: it ignores `num_keypoints==0`
  annotations and uses the annotation `area`. On the same checkpoint it is within ~0.02 AP of
  pycocotools and AR@20 matches; training logs are trend-only — formal numbers come from this
  script.
- Official `yolo26n-pose` reference (same 2,346 images): this repo E2E **0.5687 / 0.8250**,
  NMS 0.5670 / 0.8280; Ultralytics E2E 0.572 / 0.833, NMS 0.570 / 0.831. Full conventions:
  [../models/yolo26-pose.md](../models/yolo26-pose.md). `flash-yolo-pose` has no official
  reference — evaluate it with this script; structure:
  [../models/flash-yolo-pose.md](../models/flash-yolo-pose.md).

## 8. YOLOE (open-vocabulary)

- **prompt-free (`-pf` weights)**: the head's baked 4,585-name vocabulary is mapped onto the
  dataset classes — exact name match first, `vocab_synonyms` fallback (11 COCO entries built
  into the descriptor), missing classes error out; predictions outside the dataset classes are
  dropped (the `CocoEvaluator` contract is unchanged).
- **text prompts (`-seg` weights)**: the dataset's own names become the prompts
  (`set_classes`); `--data lvis` evaluates against the 1,203 LVIS categories
  (`config/datasets/lvis.yaml`, first-synonym names — the official LVIS prompt convention).
  Compare with the official LVIS minival numbers via `--data lvis-minival` (faster_coco_eval
  `lvis_style`, see §3.1). The pt path defaults to `mobileclip2_b.safetensors` next to the
  model weights (run-dir fine-tune checkpoints use `--text-encoder`); `onnx` / `trt` consume
  the class-locked graph (the locked classes must cover every
  dataset class — use a subset descriptor for a subset export) and map the deploy-metadata class
  names onto the dataset classes.
- **visual prompts (`-seg` weights)**: `--visual-prompt` (one refer-image JSON, bbox/mask) or
  `--refer-data` (per-class exemplars from a refer dataset; `--refer-split` defaults to train,
  `--refer-limit` caps the number of refer images). Refer classes map onto the evaluation set by
  name; classes without exemplars get zero embeddings (AP 0). Pt engine only. `--classes`
  selects a text subset and combines with `--visual-prompt` for mixed prompts (text first;
  names must be distinct). The class-locked export is consumed through the text path.
- All three modes report Box + Mask tables like the other segmentation architectures.
- Model details: [../models/yoloe.md](../models/yoloe.md).

## 9. Reference baselines (COCO val2017)

| Weights | Input | E2E mAP50-95 / mAP50 | NMS mAP50-95 / mAP50 |
|---|---|---|---|
| YOLO26n official | 640 | 40.27 / 55.80 | 40.89 / 56.87 |
| YOLO26n from-scratch 300 ep | 640 | 37.82 / 53.24 | 38.65 / 54.46 |
| Flash-YOLO from-scratch 300 ep | 640 | 35.14 / 50.15 | 36.09 / 51.56 |
| YOLOv3-tiny official | 640 | — (single path) | 17.16 / 35.90 |

The full weight list, download links and latency live on the model pages
([../models/README.md](../models/README.md)).

**Official yolo26n-seg @640 acceptance**: Box 0.3967 / 0.5548, Mask 0.3367 / 0.5276 (mAP50-95 /
mAP50). The official training-time validator records box 0.3975 / mask 0.3386 — the ~0.002 gap
is metric-implementation noise.

## 10. Gotchas

- **LVIS `frequency`**: `lvis_style=True` requires `frequency` (r/c/f) on every category; a plain
  COCO json with `eval_style: lvis` errors out in the evaluator constructor.
- **LVIS maxDets default**: faster_coco_eval's `Params.maxDets` defaults to `[1,10,100]`; the
  official LVIS value is 300 and this project sets it explicitly. Use `--eval-max-dets 100` for
  an ultralytics-matching comparison.
- **`--eval-max-dets` is LVIS-only**: COCO protocol keeps maxDets=100 (pycocotools convention);
  passing the flag otherwise errors out.
- **crowd**: COCO keeps it (official convention); YOLO has no crowd — the val difference comes
  only from this.
- **segm without masks errors out**: `iou_type="segm"` receiving Detections without `masks`
  raises ValueError — no silent degradation to box evaluation.
- pt's `--imgsz` overriding metadata re-letterboxes; onnx/trt input sizes are decided by the
  exported graph.
- `eval` defaults to conf 0.001, `infer` to 0.25 — don't mix the two.
