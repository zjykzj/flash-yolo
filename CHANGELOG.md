# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.9.0] - 2026-12-10

### Added

- **YOLO-pose txt dataset support**: pose training and evaluation now accept YOLO-pose labels (`cls xc yc w h px py v ...`, D=2/D=3) alongside COCO keypoints json — 5-column rows fall back to all-v=0 keypoints, require_keypoints filtering matches the COCO 2,346-image protocol, and evaluation assembles the keypoints GT dict lazily for pycocotools OKS.
- **Custom keypoint counts in OKS evaluation**: pycocotools hardcodes COCO-17 sigmas; keypoints evaluation now uses uniform sigmas for K≠17 datasets (same convention as FastPoseMetrics), and formal pose evaluation rejects D=2 datasets with a clear error (OKS requires x,y,v).

## [1.8.0] - 2026-11-29

### Added

- **C++ inference examples**: an `examples/` directory adds six standalone C++17 CMake projects (detection / segmentation / pose × ONNX Runtime / TensorRT) with image and video modes, self-contained CTest suites, and no footprint outside the folder.

### Changed

- **Contribution workflow**: GitHub issue forms (bug report / feature request, auto-labelled) and a pull request template carrying the project checklist (tests, CHANGELOG, bilingual docs, AGPL-3.0) join the repo; CONTRIBUTING.md now documents the fork → branch → pull request flow and the Chinese-first bilingual documentation order.
- **COCO→YOLO conversion via dataflow-cv**: `scripts/convert_coco_seg.py` is retired (reference implementation moves to the private notes); conversion now uses `dataflow-cv convert coco2yolo` (≥3.2.0) — polygons merged, `iscrowd=1` skipped by default with `--save-crowd` opt-in; dataset docs updated.

## [1.7.0] - 2026-11-15

### Added

- **Release weight downloads**: `scripts/download_weights.py` gains `--self` / `--tag` / `--self all` for the unified weights release, plus `--model mobileclip2_b` for the MobileCLIP2-B encoder; the `scripts/convert_mobileclip_ts.py` converter is promoted to the public repo with contract tests.
- **YOLO26-pose**: official `yolo26*-pose` checkpoints convert, strict-load and run bit-identically; pt/ONNX/TensorRT inference, COCO keypoint (OKS) evaluation and export are wired, with skeleton drawing and YOLO-pose labels.
- **YOLO26-pose training**: COCO keypoint data/augmentation, pose + keypoint-objectness + RLE loss, OKS training metrics, the official 400-epoch COCO-pose recipe, and single-GPU/DDP Trainer support.
- **Flash-YOLO-pose**: the flash-yolo backbone/neck with a Pose26 head (3.08M params / 5.9 GFLOPs @640); training, OKS eval, E2E/raw export and inference are wired, including `kpt_shape` metadata and initialization from flash-yolo detection weights with a random pose head.
- **FastLvisMetrics**: LVIS training validation now filters detections by each image's GT ∪ `neg_category_ids`, uses maxDets=300, and reports AP / APr / APc / APf; the COCO and pose FastMetrics paths are unchanged.
- **LVIS dataset preparation**: `scripts/convert_lvis.py` converts raw LVIS annotations to the compat COCO JSON (file_name / iscrowd / class remap, optional minival filter), and a dedicated bilingual dataset page covers the descriptor, YOLOE training and LVIS evaluation.

### Changed

- **README positioning**: the front page now presents Flash-YOLO as a fully independent real-time vision framework (detection, segmentation, pose, YOLOE-26) with a four-item key-features block and accurate dependency wording; both READMEs are aligned.
- **Latency scale semantics**: the scalable-model latency sections now state that the tables use n as the representative scale and that n/s/m/l/x scales differ in latency; fixed-scale pages are unchanged.
- **Inference latency platforms**: public model pages, READMEs, FAQ and export notes now report RTX 4090 (server) and RTX 4060 Laptop only; the RTX 5090 rows were retired from the public tables.
- **README and docs layering**: README uses weight names only and from-scratch training commands (acquisition/conversion links to model pages); public training docs drop implementation-level DDP/export notes, training-debug Q&A and server-specific figures, and the docs index lists YOLOE-26.
- **Pose documentation**: bilingual YOLO26-pose model pages and task-specific train/eval/export/infer/dataset/model-matrix/alignment/FAQ sections document the new pipeline and its 2,346-image COCO-pose protocol.
- **Pose training parity evidence**: a 10-epoch official-weight finetune matches ultralytics 8.4.173 (E2E AP 0.5476 vs 0.5477, NMS 0.5528 vs 0.5508); the training-time metric offset was later fixed (see Fixed).
- **Pose 300-epoch from-scratch baselines**: yolo26n-pose reaches E2E 0.5529 / NMS 0.5541 AP and flash-yolo-pose reaches E2E 0.5004 / NMS 0.5055 on COCO-pose val2017 (2,346 images), giving a same-budget architecture comparison.
- **YOLOE and pose latency tables**: YOLOE (pf / text / PE / full-FT) and pose (flash-yolo-pose / yolo26n-pose) model pages document model-only b1/b8 latency for PyTorch and TensorRT on the RTX 4060 Laptop, with RTX 5090 / Xeon 8470Q rows left as placeholders; pf's TRT batch-8 engine is recorded as unbuildable on TRT 11.4.
- **README YOLOE and pose coverage**: the Usage chapter gains a YOLOE-26 subsection (three prompt modes, PE / full-FT commands), pose and YOLOE demo images close the remaining subsections, and the Citation section adds the YOLOE paper.
- **README YOLOE metrics, pose latency rows and convert flags**: the front page gains a YOLOE-26 cross-implementation table (COCO / LVIS minival, Non-E2E) and pose rows in the inference-latency table (server cells as placeholders); the YOLOE convert commands now use the required `--src` / `--dst` flags, and the Contributing env-gated list adds FLASH_YOLO_TRT.
- **CPU latency convention**: public latency tables now report CPU numbers from the Ultra 9 185H laptop only (ONNX Runtime fp32, batch-1, three-round best-case min); the Xeon 8470Q server rows and the ORT b8 column were retired, and the pose / YOLOE laptop tables gained measured ORT b1 rows.
- **Weight download convention**: model pages and the README quick start now download every weight through `scripts/download_weights.py` — release tags and download URLs no longer appear in the docs (a contract test enforces it); the pose from-scratch checkpoints join the unified weights release, and the MobileCLIP2-B encoder moves to a download + convert flow with an AMLR research-only note.

### Fixed

- **Pose training metrics**: FastPoseMetrics now ignores `num_keypoints==0` annotations and uses the COCO annotation `area` for OKS, matching pycocotools to ~0.02 AP with identical AR@20 on the same checkpoint.
- **Fixed-scale export metadata**: ONNX/TRT deploy metadata records the architecture default scale (`flash` / `tiny`) instead of the JSON `null` string for fixed-scale models.
- **Pose DDP**: pose training disables `find_unused_parameters` because `flow_model` is used by both the o2m and o2o losses (the flag raised `marked as ready twice`); a 2-rank pose smoke gate now covers `yolo26-pose` and `flash-yolo-pose`.

## [1.6.0] - 2026-11-10

### Added

- **YOLOE-26 full fine-tuning**: `--full-finetune --weights <text checkpoint>` caches the dataset class-name CLIP embeddings, runs reprta in-graph and trains every weight (mask/proto included) with the segmentation loss; outputs carry `full_finetune`/`struct_nc`/`names` metadata, and infer/export reuse those names without `--classes`.
- **YOLOE text-encoder override**: eval/infer/export accept `--text-encoder` so run-dir fine-tune checkpoints work without copying the MobileCLIP encoder next to the weights; the pt engine wires the path through `PtEngine`.

### Changed

- **YOLOE training boundary**: `--pe` (linear probing) and `--full-finetune` are the two wired modes; both require a text checkpoint and are mutually exclusive, while prompt-free and from-scratch training remain rejected. Docs and CLI help cover the ~100x learning-rate gap between them.

## [1.5.0] - 2026-11-09

### Added

- **YOLOE-26 PE linear probing training**: `--pe` fuses dataset class-name text embeddings into the cv3 tails and trains only the six tail convolutions; backbone, mask/proto branch and every BN stay frozen. Class-locked outputs carry `pe`/`fused`/`struct_nc` metadata and load directly in infer/eval/export.
- **YOLOE training forward**: the head returns the `one2many`/`one2one` raw-output dict in training mode (text logits, ltrb boxes, mask coefficients, proto) and implements `postprocess_val`; `yoloe-26` dispatches detection loss for fused PE heads and segmentation loss otherwise.
- **Federated-aware training masks**: COCO-format annotations carrying LVIS `neg_category_ids` / `not_exhaustive_category_ids` produce a per-image valid-class mask for the detection BCE; unknown classes are ignored instead of trained as negatives. Mosaic/mixup/cutmix/copy_paste are disabled for federated data; plain COCO batches and losses are unchanged.
- **Federated mask A/B switch**: `--no-federated-mask` restores the legacy all-classes-as-negatives training for LVIS comparisons; masks stay on by default and the COCO path is unchanged.

### Changed

- **YOLOE PE epoch budget**: the model pages now recommend 10 epochs — a COCO 20-epoch control added only +0.0002 E2E / +0.0012 Non-E2E at roughly twice the time, and LVIS 5 vs 10 epochs differ by ~0.002.
- **YOLOE docs match the code**: the model matrix no longer claims `--nms` is unsupported (text-mode YOLOE supports it) and describes the `mobileclip2_b.safetensors` text-encoder conversion as a release asset kept next to the model weights.
- **YOLOE text-mode training boundary**: only PE linear probing is wired; full fine-tuning and from-scratch YOLOE training are rejected by the CLI, and prompt-free weights remain inference-only.

### Fixed

- **YOLOE `fuse_text` on CUDA/half**: the fused convolution and BN fold now inherit the source convolution's device and dtype, so class-locked fusion works on GPU and fp16 export instead of emitting CPU float32 modules.

## [1.4.0] - 2026-11-08

### Added

- **LVIS train split**: the LVIS descriptor now has a `train` role (100,170 images / 1,270,141 instances) backed by COCO train2017 images and a compat annotation (file name + descriptor-aligned class names), enabling LVIS fine-tuning and refer datasets.
- **Class-locked YOLOE text deployment**: exported text-mode ONNX/TRT graphs now run through `infer.py` / `eval.py`; arch/scale/names/end2end travel in ONNX `metadata_props` or a `<engine>.json` sidecar, so the original `.safetensors`, `--model`, `--scale` and `--classes` are no longer needed (mismatched prompts or graph mode error out).
- **YOLOE text Non-E2E export**: `export --nms` emits the class-locked o2m graph (pixel xyxy + sigmoid, prototypes separate); `infer.py` / `eval.py --nms` consume it, and the deploy metadata rejects an E2E/NMS mode mismatch.
- **YOLOE-26 TensorRT**: pf, text E2E and text Non-E2E graphs export to TensorRT fp32/fp16 engines (with `<engine>.json` deploy metadata) and run through infer/eval; text E2E fp16 matches pt fp32 above conf=0.25 (boxes <0.35px, mask IoU ≥0.996 on the smoke image).
- **YOLOE visual prompts**: infer/eval/export accept a refer image + bbox/mask JSON (`--visual-prompt`) or a refer dataset (`--refer-data`); SAVPE vpe is bit-identical to the official pipeline, and the fused export runs class-locked on onnx/trt.
- **YOLOE visual prompt masks + mixed prompts**: the JSON accepts per-class PNG masks (bbox/mask one-of, 1/8 rasterization), and `--classes` + `--visual-prompt` combine text-first/visual-last (`get_cls_pe` order) in infer/eval/export; duplicate class names error out.

### Changed

- **YOLOE visual-prompt validation**: the model pages record the official `load_vp=True` self-refer protocol and the same-protocol LVIS comparison (0.3534 / 0.2805 vs 0.3557 / 0.2826), with the transductive-vs-paper-21.9 distinction.
- **Class-locked YOLOE mode line**: infer/eval now report `class-locked prompts` instead of `text prompts` for class-locked graphs, which may carry text, visual or mixed prompts.

## [1.3.0] - 2026-11-07

### Added

- **YOLOE-26 text Non-E2E**: `--nms` runs the o2m head + class-aware NMS for text-mode YOLOE (prompt-free stays E2E-only; `--raw` still rejected), in both infer and eval.
- **LVIS-protocol evaluation**: `eval_style: lvis` descriptors evaluate through `faster_coco_eval` (`lvis_style`, maxDets=300) and report APr/APc/APf; COCO descriptors keep pycocotools. `--eval-max-dets 100` mirrors ultralytics; faster-coco-eval is a runtime dependency.
- **LVIS minival descriptor**: `config/datasets/local/lvis-minival.yaml` evaluates the 5,000-image COCO val2017 minival split, with loader-compatible and Ultralytics-style image lists.
- **LVIS evaluator contract tests**: `tests/test_lvis_evaluator.py` covers negative-image FPs, not-exhaustive predictions, unlisted image/category pairs, zero-detection images, APr/APc/APf and the segm RLE path.

### Changed

- **YOLOE-26 verification**: the model pages record the E2E/Non-E2E cross-implementation results against Ultralytics (LVIS minival, COCO val2017) and the released seg-checkpoint vs paper detection-config gap.

### Fixed

- **YOLOE `set_classes` memory**: prompt chunks and the cached TPE are detached after encoding (value-preserving), keeping 1,203-prompt evaluation near 1.8 GiB instead of ~22 GiB.
- **Zero-detection images count as misses**: both evaluators now set `params.imgIds` to every image traversed (not only images with predictions), so missed GT is no longer excluded from AP/AR; fixes `--limit` subset dilution too.

## [1.2.0] - 2026-11-04

### Added

- **YOLOE-26 text mode**: custom prompts join prompt-free inference — the MobileCLIP2-B text encoder and a self-written CLIP BPE tokenizer (both bit-identical to the official pipeline) turn any class names into text embeddings via `infer --classes` and dataset names in eval, across all five scales.
- **Class-locked text-mode export**: `export --classes` fuses the text embeddings into the cls conv and emits a single-input ONNX that rejects new prompts; onnx and pt agree on every valid detection above conf=0.25.

### Changed

- **README mirrors synced**: the Chinese README catches up with the English one (version badge and the YOLOE-26 row), and both readmes' YOLOE row now covers text mode alongside prompt-free.
- **YOLOE-26 model pages cover text mode**: both language versions document the text-layout head, `--classes` usage, LVIS evaluation, class-locked export and the text-mode verification facts; the stale "not implemented" note is gone.
- **Pipeline manuals cover YOLOE**: the infer / export / eval manuals (both languages) gain YOLOE usage, the `--classes` argument, the export graph conventions (pf max_det=1000 / class-locked text export) and the text-mode pt-engine boundary.

### Fixed

- **YOLOE-26 architecture summary**: `model/summary.py --model yoloe-26` no longer crashes on the text-layout FLOPs profile, and m/l/x prompt-free checkpoints now convert (their per-scale proposal channels are recorded in the model yaml).

## [1.1.0] - 2026-11-03

### Added

- **YOLOE-26 (prompt-free)**: open-vocabulary instance segmentation joins the model matrix — the official `yoloe-26*-seg-pf.pt` checkpoints convert, strict-load, and run bit-identical against the official fp32 forward.
- **Vocabulary mapping for evaluation**: dataset class names map onto the baked 4,585-name vocabulary by exact match with a `vocab_synonyms` fallback (11 COCO entries built into `config/datasets/coco.yaml`); missing classes error out instead of silently dropping.
- **YOLOE-26 export**: the E2E fused graph + prototypes exports with the official conf=0 static proposal path; onnx and pt agree on every valid detection above conf=0.25.
- **Bilingual model page**: `docs/zh/models/yoloe.md` and `docs/en/models/yoloe.md` document structure, usage, verification and known limits; the model matrix lists the new architecture.

## [1.0.0] - 2026-11-02

### Added

- **Video / stream inference**: `scripts/infer.py --video <file|url|index>` writes an annotated video, with `--max-frames` for live streams and `--show` for preview. Image and directory modes are unchanged.
- **Resume across world size / device**: `resume.pt` now records world_size/device and loads through CPU, so continuing a run from 1 GPU on 2 GPUs (or CPU↔GPU) works; same-world-size resume stays bit-identical.
- **Distributed training (DDP)**: `--device 0,1` or torchrun now trains detection and segmentation on multiple GPUs (`--batch` is global, per-GPU = batch/world_size). Single-GPU runs stay bit-identical; multi-GPU runs are reproducible per world size but not vs single GPU (no SyncBatchNorm).
- **Bilingual documentation**: a full English manual under `docs/en/` joins the Chinese one (moved unchanged to `docs/zh/`), and `README.zh-CN.md` mirrors the English README — GitHub's language picker switches between the two.
- **From-scratch 300-epoch checkpoints**: six models (yolo26n / yolo26n-seg, flash-yolo / flash-yolo-seg, yolov3-tiny / -silu) trained with the built-in default recipe are published as the v1.0.0 release assets, with per-model COCO val2017 metrics and latency profiles on the model pages.

### Removed

- **Internal design-search tooling**: `scripts/search_arch.py` is no longer shipped; the architecture it produced is already fixed in `config/models/flash-yolo.yaml`.

### Fixed

- **Image-mode `--output`**: a single-image run now honors an explicit output filename (`.jpg`/`.png`/… or an existing file) and accepts a directory path; previously a directory was silently treated as a file path (only its parent was used) and the source filename always overrode the requested name. `labels/` now follows the output image's stem.

## [0.7.0] - 2026-10-24

### Added

- **YOLO26-seg**: segmentation is now end to end — official architecture/weights convert bit-for-bit, `train.py --model yolo26-seg` trains from COCO polygons (BCE mask loss, Box+Mask validation, `--mask-ratio`/`--overlap-mask`), and trained checkpoints run through infer, export, and pycocotools eval (official weights: box 39.67 / mask 33.67 mAP50-95).
- **Official seg training parity**: semseg (BCE-Dice) and flip-mode CopyPaste now train, the mask loss is batched (B=32/640 loss overhead 134 ms → 20 ms), and `yolo26-seg-coco-ft` records `mask_ratio=1` / `overlap_mask` / `copy_paste_mode=flip`.
- **Faster segmentation post-processing**: `process_mask` decodes masks in batches of 8 instead of one shot, keeping the intermediates in cache — measured p50 128 ms to 59 ms per 300-detection image with byte-identical masks, cutting a full COCO val run from 15.1 to 11.5 minutes.
- **Single-pass segmentation validation**: the training-time validator now rasterizes each GT polygon once and derives both the loss grid (`mask_ratio`/`overlap_mask`) and the metric grid (`imgsz/4`) from it; on COCO val at 640 the default `mask_ratio=4` path drops from 1.79 to 0.98 ms/image (8.9 s → 4.9 s per 5000-image pass) with byte-identical masks.
- **Fine-tuning from a different class count**: `--weights` now loads matching tensors by key and shape, re-initializing only class-dependent head tensors — the official 365-class Objects365 checkpoints initialize COCO 80-class training, while key, scale, or architecture mismatches still fail loudly.
- **YOLO-seg training labels**: `format: yolo` datasets now accept polygon rows plus bbox fallbacks for segmentation train/val/eval; `scripts/convert_coco_seg.py` converts COCO polygons with the official multi-part merge.
- **High-resolution mask-loss memory**: at `mask_ratio=1` (the official seg recipe) the mask BCE is evaluated on GT-box slices instead of the full 640² grid — per-step loss peak 12.0 → 1.1 GB and training peak at 640/batch 1 27.3 → 1.9 GB (1.4 GB with AMP), matching the official loss within the existing parity tolerance.
- **Seg recipe verified against official checkpoints**: `yolo26-seg-coco-ft` now records the per-scale `train_args` of all five released seg weights (m/l/x match the published table; s is an earlier baseline and n's augmentation differs) and starts from the `yolo26*-objv1-seg` weights instead of the detection O365 checkpoints.
- **Bias warmup learning rate**: `warmup_bias_lr` now follows the official training loop — bias parameter groups start at the configured value and decay to the target lr while other groups ramp from zero; `yolo26-seg-coco-ft` records the per-scale checkpoint values. Defaults to 0, so existing runs are unchanged.
- **Flash-YOLO-seg**: a segmentation variant of Flash-YOLO (`--model flash-yolo-seg`) reuses the identical backbone/neck with the `Segment26` head, so it trains, validates (Box+Mask), exports, and infers through the existing seg pipeline; 2,528,248 parameters / 7.6 GFLOPs at 640.
- **COCO RLE segmentation annotations**: RLE masks (compressed strings or counts lists) are now decoded to contour polygons for training and validation instead of falling back to bbox rectangles; damaged RLE still falls back and is counted, and the scan line reports how many were decoded.
- **Segmentation polygon labels from infer**: segmentation checkpoints now write normalized polygon rows to `labels/*.txt` (external contour, multi-part merged, fewer than 3 points skipped) matching the official `save_txt` format, instead of box rows.
- **Official segmentation comparison**: `scripts/compare_official.py` now handles segmentation checkpoints, decoding the dual output (detections + mask coefficients, prototypes) and reporting Box/Mask tables; on the same 200-image subset it matches `scripts/eval.py` to four decimals.
- **Perspective augmentation**: `perspective` joins the affine transform via the official P matrix (`warpPerspective` plus homogeneous box/polygon projection); it defaults to 0, where the RNG stream and outputs stay bit-identical, and only consumes two extra random draws when enabled.
- **CutMix augmentation**: `cutmix` samples three candidate regions that avoid existing objects, pastes one from another image, and clips/merges its instances (polygons included); it defaults to 0 and `close_mosaic` now disables it together with mosaic/mixup/copy_paste.
- **`cls_w` loss weight**: the checkpoint-recorded o2o classification factor is now configurable via `--cls-w`; it defaults to 1.0, preserving the released-code behavior and leaving existing runs unchanged.
- **GPU mask decoding**: `process_mask` runs on the engine's device when CUDA is available and produces bit-identical masks, cutting COCO seg post-processing from 48 to 19 ms/image and end-to-end eval from 102 to 66 ms/image on a 200-image check.
- **Training report plots**: runs now write `results.png`, `PR_curve.png` and confusion-matrix images at the end of training from the last validation's FastMetrics (`--no-plots` disables; matplotlib is optional and missing installs only skip the report).
- **Freeze layers**: `--freeze N` freezes the first N layers and keeps their BatchNorm in eval mode, excluding them from the optimizer; the default 0 leaves training unchanged.
- **Single-class training**: `--single-cls` remaps every label and GT to class 0 and builds an nc=1 model named `item`; `eval.py --single-cls` applies the same remap for COCO and YOLO datasets, and the default leaves multi-class runs unchanged.
- **Agnostic NMS**: `--agnostic-nms` (used with `--nms`) suppresses overlapping boxes across classes in eval and infer; the default keeps per-class suppression, and E2E runs reject the flag because they have no NMS stage.
- **Segmentation recipe records the experimental checkpoint values**: `yolo26-seg-coco-ft` now writes the per-scale `cls_w`, ProgLoss initial `o2m` (`prog_alpha_init`) and cutmix/perspective values read from the five released seg checkpoints, instead of keeping them in a comment.
- **O365 segmentation pretraining recipe**: `yolo26-seg-o365-pt` transcribes the five released `*-objv1-seg` checkpoints' stage-1 training args (150 epochs, 365 classes); the Objects365 dataset itself is not bundled or verified, and no values were tuned.
- **Detection recipe records the experimental checkpoint values**: `yolo26-coco-ft` now writes the per-scale `cls_w`, ProgLoss initial `o2m` (`prog_alpha_init`) and cutmix/perspective values read from the five released detection checkpoints instead of keeping them in a comment.

### Changed

- **Default MuSGD blend matches the released ultralytics code**: `muon_w/sgd_w` now default to `0.2/1.0` instead of the n-stage recipe values (`0.528/0.674`); the official COCO/seg recipes keep their checkpoint-recorded per-scale values, so published-weight reproduction is unchanged.
- **Faster training-time mask validation**: `process_mask_lowres` now sizes its chunk from a 32M-pixel budget instead of 8 masks; on coco-tiny val (1000 images) the validator drops 37.3 → 28.9 s with byte-identical masks and metrics.
- **README and reference docs reorganized**: the README now centers on detection/segmentation performance (including the 100-epoch Flash-YOLO-seg vs YOLO26n-seg comparison), supported models and the four workflows, while alignment/verification, structure and full latency profiles move to `docs/alignment.md`, `docs/architecture.md` and `docs/weights.md`.
- **README segmentation examples and docs index**: the detection renders now have matching Flash-YOLO-seg instance-segmentation renders on the same COCO samples, their provenance is recorded in `assets/README.md`, and the documentation index moves to `docs/README.md`.

### Fixed

- **Seg semantic head learning rate**: `proto.semseg` (and `SemanticSegment`) now joins `cv3`/`one2one_cv3` in the 3× MuSGD parameter group, matching the official optimizer; previously the auxiliary head trained at 1×.
- **Low-resolution mask-loss memory**: the default `mask_ratio=4` path now groups positives per image and reuses a `proto` view instead of retaining per-chunk gather copies — at 640/batch 32 the loss peak drops 9.5 → 1.7 GB, fixing OOM on dense COCO batches.

## [0.6.0] - 2026-10-15

### Added

- **Bit-reproducible training by default (`--deterministic`, on by default)**: deterministic cuDNN/CUBLAS settings make same-seed runs byte-identical on the same machine at noise-level cost (3-5% on isolated compute, indistinguishable end-to-end); `--no-deterministic` restores the throughput-first behavior.
- **Weight provenance in safetensors metadata (`version` / `repo` / `commit` / `describe`)**: every checkpoint and converter output records which flash-yolo code produced it; the git-derived keys are omitted when unavailable (e.g. inside Docker), and existing files load unchanged.
- **Switchable optimizer (`--optimizer sgd`)**: a plain SGD path (with `--[no-]nesterov`) for darknet-style reproductions; the default `musgd` leaves existing runs bit-identical.
- **TensorRT fp16 export (`scripts/export.py --trt --fp16`)**: builds half-precision engines the TRT 11 way (half-precision ONNX into a strongly-typed network, since the `FP16` builder flag is gone); fp32/fp16 artifacts coexist, a mismatched precision input is rejected, and engine outputs are normalized back to fp32.
- **Docker development environment**: `Dockerfile` + `docker/run.sh` + pinned constraints mirror the verified environment (Python 3.12, torch 2.13.0+cu130, CUDA 13.0, TensorRT 11.4.0.106, ultralytics 8.4.173), with the full train/evaluate/export/infer workflow running in the container.
- **Operator documentation set under `docs/`** (Chinese): six manuals (dataset, train, val, export, infer, docker), a FAQ of cross-cutting traps, and per-architecture design & training records.
- **YOLOv3-tiny SiLU operator-swap variant (`--model yolov3-tiny-silu`)**: line-for-line darknet topology with one change (LeakyReLU(0.1) → SiLU) — same state_dict keys, same 8,852,366 parameters, same 5.6 GFLOPs @416; the darknet-pure variant stays untouched for official-weight parity.
- **IoU-aware objectness for YOLOv3-tiny (`--obj-iou-target`)**: optional v3 loss mode where the positive objectness target becomes the box IoU (5× weight), so inference scores (obj × cls) rank by localization quality; default off, darknet hard 0/1 targets unchanged.

### Changed

- **README restructured around the four workflows** (train · evaluate · export · infer): comparison table vs YOLO26n, four one-command Quick Start subsections, dedicated Evaluation/Verification sections, a consolidated Results section, and the TensorRT compatibility story.
- **Demo assets refreshed**: hero images are COCO val2017 samples with rendered flash-yolo detections (image ids in `assets/README.md`); the ultralytics demo images are removed, and the export-parity test uses `traffic.jpg`.
- **Scorecard split into accuracy & latency tables** (ORT-CPU and TensorRT, b1/b8, fp32/fp16), re-measured on an idle machine with the final engines; flash-yolo's batch-8 latency lands at its 1.44× GFLOP ratio vs YOLO26n.
- **Scorecard carries the final 100-epoch results plus a YOLO26n alignment table**: 33.77/48.63 mAP@[.5:.95]/mAP@50 E2E and 34.72/50.16 with NMS — 2.4 points behind the budget-matched YOLO26n control for 31% fewer GFLOPs; the official YOLO26n checkpoint evaluates identically through both implementations.
- **README trimmed to the essentials**: the long-form Datasets/Training/Evaluation/Deployment sections and the Docker subsection move to `docs/`; the YOLOv3-tiny chapter is removed (code, tests and CLI unchanged).
- **Benchmark refresh + a released-checkpoint profile page** (`docs/weights.md`): every published checkpoint profiled — accuracy, ORT-CPU/TensorRT latency (b1/b8 × fp32/fp16), deployment artifacts and metadata/provenance.

### Removed

- **`yolov3-tiny-darknet` recipe retired**: the darknet-alignment investigation closed (official SGD numbers not reproducible under the unconditional grad-norm clip; remaining knobs probed flat). Recommended yolov3-tiny config: `--model yolov3-tiny-silu --obj-iou-target` — 16.52/30.44 on COCO val2017 @416 vs 14.23/27.50 for the plain default, 0.42 mAP50-95 short of the official darknet weights through the same pipeline.

### Fixed

- **Single-process training was never reproducible (`workers=0`)**: the main-process augmentation RNG fell back to an unseeded generator per call, so the same seed produced different weights; the stream is now seeded per epoch from `seed + epoch` (stdlib `random` too), making fixed-seed runs bit-identical and resumed runs match uninterrupted ones.
- **YOLOv3-tiny fp16 export**: the v3 decode grid used a half-dtype `torch.arange`, which the TorchScript ONNX exporter rejects — the whole `--trt --fp16` path failed; the grid is now built in fp32 and cast (same treatment as `make_anchors`).

## [0.5.0] - 2026-10-10

### Added

- **Multi-scale training + step LR schedule (with a `yolov3-tiny-darknet` recipe)**: `multi_scale: r` jitters each batch's input size within imgsz×(1±r) (quantized to stride multiples), and `lr_schedule: step` adds darknet step decay beside the linear/cosine curves (also via CLI); the recipe bundles both for the yolov3-tiny residual-gap experiment with single-variable toggles.
- **Flash-YOLO — the framework's own lightweight architecture**: a pooled-downsampling redesign (`PoolConv` = max-pool + 1×1, replacing every stride-2 3×3 conv) plus a channel-projection stem, budgeting **3.8 GFLOPs / 1.97M params @640** (−31%/−23% vs yolo26n) and beating yolo26n at batch-1 CPU/CUDA-graph inference (+45% ORT-CPU, +11% torch-CPU, +11% CUDA-graph). The design space was explored with an internal search tool (not shipped), `LiteBlock` joins `model/basic`, and `--cfg` trains unregistered variant yamls.
- **TensorRT inference — the three-engine matrix is complete**: `TRTEngine` joins the PyTorch and ONNX-Runtime-CPU engines behind the shared `predict` contract; `--trt` chains safetensors → onnx → `.engine` in one command and `eval.py`/`infer.py` take `--engine trt`. Batch-1 fp32: flash-yolo **1.35 ms** vs yolo26n 1.52 ms (+12.6% throughput). `tensorrt` is an optional dependency; a built engine is bound to the build machine's GPU + TRT version.

### Changed

- **onnxruntime sessions use a bounded thread pool**: `intra_op_num_threads` ≤16 / `inter_op_num_threads` 1 instead of ORT's core-count default — on container hosts that over-report CPU counts the default pool ran the engine 15-20× slow (120-196 ms → 10-14 ms per 640² image, batch 1); inference numbers unchanged.
- **flash-yolo adopts the DW-stem design**: the depthwise-3×3 stem (+0.67 mAP at equal GFLOPs, batch-1 latency unchanged) is now part of `config/models/flash-yolo.yaml`.
- **README training documentation**: a Training Results section (from-scratch commands + metric tables for YOLO26n and YOLOv3-tiny, official weights through the same pipeline) and a Flash-YOLO section with the design premise and structure summary.

### Fixed

- **TensorRT batch-dim strip**: `TRTEngine._forward` now strips the batch dimension like the other engines — `predict_timed` (and with it `eval.py`/`infer.py --engine trt`) crashed on the un-stripped `(1, …)` output.

## [0.4.0] - 2026-10-09

### Added

- **Weights metadata — model parameters that travel with the checkpoint**: every training save and both official-weight converters write an optional JSON block into the safetensors header (`arch`, `scale`, `nc`, `imgsz`, class names, v3 anchors) — header only, no tensor touched. Loading resolves through CLI > metadata > filename/default, so a custom-run `best.safetensors` evaluates without hand-passing parameters; weights without metadata behave exactly as before.
- **`--imgsz` for eval / inference / export**: the input size resolves end to end (CLI > weights metadata > 640); the ONNX engine reads its fixed size from the graph itself and rejects a conflicting `--imgsz` (re-export instead of silently mis-sizing).
- **YOLOv3-tiny model support**: a darknet-faithful architecture (LeakyReLU blocks, max-pool downsampling, route/upsample neck, anchor-based two-scale head with the official COCO anchors kept as-is, including the original mask quirk) assembled by the generalized `model/build.py` factory; anchors live as non-persistent buffers so checkpoints keep a converter-friendly key set.
- **YOLOv3-tiny training**: `train/loss_v3.py` (BCE objectness + one-hot BCE classes + CIoU box, per-level best-anchor matching with a 0.7 ignore band) runs through the existing Trainer; `TrainConfig.model` selects the architecture, and trainer/validator output derives from the loss' item keys, so yolo26 console/CSV output is byte-identical.
- **`scripts/compute_anchors.py`**: checks the current yolov3-tiny anchor set against a dataset's train split (YOLOv5-style coverage, `anchor_t` 4.0) and re-clusters deterministically, printing a paste-ready `anchors:` fragment with a swap verdict; custom-dataset from-scratch training should run it first.
- **YOLOv3-tiny weights and inference pipeline**: `download_weights.py --model yolov3-tiny` fetches the official darknet weights and `convert_weights.py` gains a darknet parser; the engines accept `model=` and decode + NMS the v3 head output, with filename inference (`resolve_arch_scale`) across eval/infer/export.

### Changed

- **Entry-point scripts now open with a resolved-parameter preview line**: every script logs `scripts/<name>.py: key=value, …` as its first line, showing effective values (inferred architecture, filled-in defaults).

### Fixed

- **In-training validation no longer grinds on early checkpoints (yolov3-tiny)**: with an untrained model every candidate cleared the confidence floor (~200k NMS candidates per image, 7.2 s/image — hours for a full val pass); `nms_per_image` is now a class-aware greedy over globally sorted candidates with an early exit — outputs unchanged, pathological case down to ~12 ms/image.
- **Progress lines no longer wrap (and smear) on narrow terminals**: the scan line shows just the file name, and every progress line clamps to terminal width with a word-boundary ellipsis (bar/count/speed suffix always kept), so a `\r` redraw can never wrap.

## [0.3.0] - 2026-10-08

### Added

- **Inference and export for models with a non-COCO class count**: `infer.py --data <descriptor>` builds the head with the descriptor's `nc` and renders its label names; `export.py --nc N` exports the right class count. A custom checkpoint's strict-load size mismatch stays the explicit error, now with a way to proceed.
- **`scripts/make_coco_subset.py`**: extracts a seeded small COCO subset (hard-linked, ready-to-use descriptors) so a full train + eval cycle runs in minutes instead of hours.
- **YOLO txt datasets (`data/yolo.py`) and the descriptor-driven factory (`data/build.py`)**: sibling `<stem>.txt` labels (normalized, numeric-stem fallback), missing labels count as background, a wrong labels dir fails loudly, and standalone evaluation works; shared scan/loader machinery keeps the two formats from drifting.
- **Dataset descriptors (`config/datasets/spec.py`)**: ultralytics-style yaml (`format`, `path`, `names`, role blocks) resolved into validated specs with actionable errors; machine paths live in gitignored `config/datasets/local/`.
- **`scripts/eval.py` reports the validation split the way training does**: same scan line, throttled progress bar and `└ instances · categories · parse + scan` summary; engine summaries are rendered per backend.
- **Dataset scan statistics + progress bar (`data/coco.py::scan_split`)**: the three passes over the training split are one loop that reports counts (images / backgrounds / missing) on a throttled bar plus a parse/scan summary line.
- **Lazy "corrupt" accounting**: unreadable images no longer abort training — they become blank-canvas backgrounds (train) or keep their GT (val), with a once-per-epoch warning and a `meta.json` count; no per-image decode at scan time, so startup is unaffected.

### Changed

- **`--data` takes a dataset descriptor and the model's `nc` follows it** (breaking): descriptors replace `(data_dir, train_split)`; passing a directory is a migration error; `eval --split` selects a role (default `val`); the trainer builds the model with `nc = len(descriptor names)`.
- **Config package reorganized: one home per kind of thing**: models under `config/models/`, dataset names under `config/datasets/`, and the training-config mechanism moved to `config/train_config.py` (removing the name collision with `scripts/train.py`). `resume.pt` files from before this release pin the old module path and can no longer be resumed — continue from `weights/*.safetensors`.
- **`scripts/eval.py` header follows the training layout**: env → model → dataset → eval parameters → details, with the parameters on their own line, no more silent ~1.5 s startup.
- **Training startup block now prints in build order**: environment + hyperparameters immediately, then model table → dataset scan → components → `Starting training` — the ~20 s silent startup is gone.

### Fixed

- **Classification bias prior follows the training image size**: `Detect.bias_init` hard-coded 640, so non-640 runs started with a per-cell classification prior off by `(640/imgsz)^2`; the size is now threaded through (default 640 runs and official-weight alignment unchanged).
- **`scripts/infer.py` can run non-`n` scales**: scale now derives from the weights filename (`yolo26s.safetensors` → `s`), `--scale` overrides it, and a scale-less name raises a clear CLI error; the weights load happens after `run.log` attaches, so load failures land in the log.
- **Missing-image warning no longer disappears**: it is now an aggregated `logger.warning` naming the first missing file, with the count carried into the scan line and `meta.json`.

## [0.2.0] - 2026-10-08

### Added

- **`scripts/bench_io.py` — training I/O throughput benchmark**: two-stage auto-narrowing (loader-only sweep, then end-to-end timing) because a faster loader does not mean faster training; the tool only advises — it never edits the defaults.
- **Worker thread capping (`data/dataset.py::worker_init_fn`)**: each DataLoader worker runs a single OpenCV/torch thread, avoiding N workers × cores oversubscription (measured +34% img/s at batch 64, up to +64% with more workers).
- **Training artifacts (default-on)**: periodic checkpoints, gradient diagnostics (pre-clip norm, per-group lr, loss breakdown), augmentation sample grids, `meta.json` (env/config/data stats/argv), `best_raw.safetensors` pairs, `stop_after` for epoch-aligned A/B screens, and the warmup momentum ramp.
- **Validation losses (results.csv only)**: every val round computes the same five losses on the same EMA model (val letterbox now follows `imgsz`); deliberately not printed, matching the official behavior.
- **Training pipeline (M3)**: complete from-scratch COCO training — TAL+STAL assigner, dual-head loss (CIoU + BCE + box-L1) with ProgLoss schedule, MuSGD optimizer, EMA, warmup + linear LR, resume checkpoints, per-epoch COCO validation and `scripts/train.py` (finetune via `--weights`, resume via `--resume`); official hyperparameters in `config/train.yaml`.

### Changed

- **Run logs now live in the run directory**: `runs/<kind>/<name>/run.log` instead of `logs/`, so a run directory is self-contained; a resumed run appends to the same log and `--resume <dir>` reuses the directory.
- **The eval console table now matches the training layout and shows P/R and size buckets**: 11-wide columns plus `P`/`R` (max-F1 convention) and `AR@100`; per-class rows by default with `--summary-only` to collapse; `metrics.txt` stores the full table. Two reporting bugs fixed along the way (progress-line collision, unreconcilable speed line).
- **No machine-specific paths in the config**: `--data` is required (omitting it is a hard error) and the shipped config keeps only portable values.
- **Training artifacts are on by default**: `save_period` 20, `aug_samples` 8 (~45 MB per 100-epoch run); opt out with `--save-period 0 --aug-samples 0`.
- **Five augmentation geometry/colour mismatches aligned with the official pipeline**: mosaic tile aspect ratio (stretch removed), additive HSV hue, correct BGR-swap semantics, official box filtering, affine translation/shear in official units, copy-paste inert by default; boxes kept per image 9.5 → 15.4 and a 20-epoch screen improves mAP 0.2435 → 0.2865 (+17.7%).
- **Three training-loop parity fixes**: official EMA decay ramp, BN momentum 0.03, affine scale gain `U(1-s, 1+s)`.
- **`dfl_loss` renamed to `l1_loss`** in the epoch table, results.csv and val row (reg_max=1 has no DFL; matches official naming); the config field stays `dfl_gain`.
- **Training throughput ~5×**: batched `(B,N,M)` assigner + loss and `_foreach_` MuSGD (step 1250 → 250 ms at batch 64/640² on RTX 5090), outputs bit-identical.
- **Training throughput, round 2 (~1.4×)**: channels_last + batched Newton-Schulz + `_foreach_` EMA (408.8 → 287.8 ms/step at batch 64); inference/export stay NCHW with untouched parity.
- **Faster in-training validation**: batched val forwards (89.5 → 146 img/s) and single-sync assigner trimming.
- **Training recipes split into files**: `config/train.yaml` is the general 100-epoch recipe; named recipes live in `config/recipes/<name>.yaml` (`--recipe <name>`, or a `.yaml` path) with provenance headers — shipped: `yolo26-coco-ft.yaml` (requires Objects365-pretrained init) and `yolo26-o365-pt.yaml` (unverified here).
- **Training display aligned with ultralytics semantics**: running-mean losses, cumulative-average speed, and peak (`GPU_peak`) memory in the epoch row.
- **Faster in-training metrics (~4×)**: vectorized `FastMetrics` (one IoU matrix reused across thresholds, short-circuit, vectorized AP interpolation), outputs bit-identical.

### Fixed

- **Training deadlocked at the first epoch boundary**: `cv2.setNumThreads(1)` inside forked DataLoader workers deadlocked against OpenCV's non-fork-safe thread pool once the parent had used cv2 — a COCO run froze after epoch 1 with all 16 workers parked in `futex`. The cap now happens at import time in the parent.
- **Training-time mAP was under-reported ~10×**: `FastMetrics` accumulated the PR curve in per-image order instead of global score order (mAP50 0.0183 → 0.1973 on a fixed set, matching pycocotools); P/R/AR were unaffected.
- **Added the official gradient clipping (global norm, max_norm=10)**: without it, from-scratch runs at full lr explode within ~15 steps; with it they are stable.
- **Training loss normalization now matches the official implementation**: cls divides by the soft-target sum (was diluted ~10⁶), L1 is normalized like the reference (was 10¹–10²× too strong), and TAL soft targets follow the official form — from-scratch runs never converged before this.
- **Removed the extra `cls_w` factor on the o2o classification loss**: it had no counterpart in the official implementation and made the o2o P3 head blow up once ProgLoss reached 0.9; the field is removed from config and CLI.

## [0.1.0] - 2026-10-05

### Added

- **Initial release (M1+M2)**: faithful YOLO26 detection reproduction — architecture with verified weight alignment, inference (.pt/.onnx, E2E NMS-free & NMS paths), pt→onnx export, COCO evaluation (40.27/40.89 vs official 40.1/40.9), ultralytics-style logging, progress bar and runs/ layout.
- **Export `--dynamic` flag**: dynamic batch opt-in (default fixed batch=1); `dynamo=False` pins the TorchScript exporter (torch 2.13's dynamo default splits weights into `.onnx.data`).
