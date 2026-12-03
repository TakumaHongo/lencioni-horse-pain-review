# Full-face localization and two baselines

This experiment runs alongside the original region-crop experiment. It does not alter the HAF scripts/results.

## Scope and labels

`prepare_fullface.py` uses Dataset-120's 120 original `Foto.jpg.jpg` images.
The three region labels are recovered by exact decoded-pixel matching of `Orelha`, `Olho`, and `Boca`
against the audited region manifest. Parent directory class is never used as region ground truth.
All 360 crops matched; the recovered M-prefix split is 89 development / 31 held-out test full faces.
There are 96 differences between the whole-face directory class and the 360 region labels.
Actual animal identity is unverified. Dataset-120 is not independent of the regional crop source.

## Models

| Model | Processing of each whole face and target region |
|---|---|
| A | Qwen anatomical ROI detection (no score) → predicted crop → frozen DINO ViT-B/8 → trained region SVM → Qwen full-face explanation/evidence |
| B | One Qwen3-VL-4B-Instruct call jointly returns region score, anatomy Box, evidence Boxes, explanation |

Both receive the same full-face image and requested region (ears/eyes/mouth_nostrils).
Neither receives source labels or human ground-truth boxes. A uses two Qwen calls and a DINO/SVM stage;
latency/call counts are recorded, so computational cost is not presented as identical.
Qwen is the initial LLM in A as well: "separate" means separate from DINO, not necessarily another LLM family.
This controls the explanation model when comparing separated vs Qwen-only processing.

Anatomy Boxes and evidence Boxes have different purposes:
- anatomy: one most-assessable ROI per target (ears may enclose both ears);
- evidence: zero to three localized observations that the model presents as support, contradiction, or uncertainty.

Coordinates refer to the original full image: integer x/y in [0,1000], origin at top left.
Invalid boxes are rejected rather than clamped. Null boxes explicitly mean not assessable.
A's anatomy Box is the actual crop used by DINO. The explanation is not allowed to silently change it.
LLM evidence Boxes are not proof of the SVM's internal attention or causal reasoning.

## Run

All server files, virtual environments, caches, and outputs belong under `/workspace`.
The following paths are examples to adapt to the actual installation. No command downloads model weights.

```bash
cd /workspace/JREP/lencioni_regions
export REGION_SOURCE=/workspace/datasets/lencioni_mendeley
export QWEN_WEIGHTS=/workspace/models/Qwen3-VL-4B-Instruct

python prepare_fullface.py --source "$REGION_SOURCE" \
  --region-manifest data/server_prepared/manifest.csv --out data/fullface

# Verify request/image integrity without loading models.
python ground_fullface.py --manifest data/fullface/fullface_manifest.jsonl \
  --images-root "$REGION_SOURCE" --model B --dry-run --out runs/fullface_requests_B

# First real smoke: one train-side face, three target regions, no fitting.
python ground_fullface.py --manifest data/fullface/fullface_manifest.jsonl \
  --images-root "$REGION_SOURCE" --model B --model-path "$QWEN_WEIGHTS" --out runs/fullface_B_smoke

# A needs the region classifiers already fitted via train_svm.py (see main README).
python ground_fullface.py --manifest data/fullface/fullface_manifest.jsonl \
  --images-root "$REGION_SOURCE" --model A --model-path "$QWEN_WEIGHTS" \
  --training-manifest data/server_prepared/manifest.csv --classifiers runs/svm/classifiers.pkl \
  --dino-repo /workspace/models/dino --dino-checkpoint /workspace/models/dino_vitbase8_pretrain.pth \
  --out runs/fullface_A_smoke

python evaluate_fullface.py --manifest data/fullface/fullface_manifest.jsonl \
  --predictions runs/fullface_A_smoke/predictions.jsonl runs/fullface_B_smoke/predictions.jsonl \
  --out runs/fullface_comparison_smoke

python render_fullface.py --manifest data/fullface/fullface_manifest.jsonl --images-root "$REGION_SOURCE" \
  --predictions runs/fullface_A_smoke/predictions.jsonl runs/fullface_B_smoke/predictions.jsonl \
  --out runs/fullface_visual_review
```

A's train-side full-face classification uses a final classifier fitted on all train crops.
It is explicitly **in-sample development**, not OOF performance and not final generalization performance.
The crop experiment's nested OOF predictions remain a separate evaluation.
Final full-face comparison uses `--split test --limit-images 0` for both models after settings are frozen.
Do not select prompts/thresholds using those test results.

## Human ground truth and quantitative localization

The source provides crop images, not verified anatomical coordinates in the full image.
We do NOT invent coordinates, use the entire image as GT, or turn model Boxes into GT.
Without human Box annotations, IoU results remain null, not zero and not a claimed accuracy.

```bash
python annotate_fullface.py --manifest data/fullface/fullface_manifest.jsonl \
  --images-root "$REGION_SOURCE" --split train --limit-images 20 --out runs/annotation_train
```

Open `runs/annotation_train/annotate.html` locally in a browser. It works offline and embeds only images,
opaque IDs and image hashes, without class labels, M-prefixes or model predictions.
Draw a selected anatomical ROI, enter a rater ID, explicitly confirm each target, and download the JSONL.
The editor does not save automatically; download before closing. Test annotations can be collected with
the same frozen annotation protocol, without using test performance to redesign that protocol.
Move downloaded annotations under `/workspace` when working on the server.

```bash
python evaluate_fullface.py --manifest data/fullface/fullface_manifest.jsonl \
  --predictions runs/fullface_A_smoke/predictions.jsonl runs/fullface_B_smoke/predictions.jsonl \
  --annotations /workspace/annotations/anatomy_annotations.completed.jsonl \
  --out runs/fullface_comparison_with_human_gt
```

Only `review_status=human_verified` with a nonempty annotator ID is scored.
For visible targets, missing predictions contribute IoU=0. Reports include mean IoU and localization
accuracy at IoU 0.5 / 0.75, plus missing Boxes and Boxes on human-marked invisible regions.
These are single-selected-ROI metrics, **not mAP** and not automatic explanation accuracy.
The separate evidence review checks whether the claimed observation is actually visible.
Coordinate-format validity alone does not show anatomical correctness or explainability.

## HAF extension

The generic Box geometry, prompts, rendering, human annotation protocol and metrics are reusable for HAF.
The current `prepare_fullface.py` importer is specific to Lencioni Dataset-120. It does not claim to import
HAF's binary labels as region scores. HAF needs its own manifest adapter and verified group mapping.
The previous HAF code remains available at the repository root for its binary/video task.
Keep binary pain evaluation separate from region-score evaluation when adding that adapter.
