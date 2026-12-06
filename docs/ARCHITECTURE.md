# How DINO and Qwen are currently connected

## Current baseline A (separate stages)

```mermaid
flowchart LR
  I[Full-face image] --> L[Qwen anatomical localization]
  L --> C[Predicted crop]
  C --> D[Frozen DINO ViT-B/8]
  D --> S[Region SVM]
  S --> P[Discrete predicted score]
  P --> Q[Qwen explanation and evidence Boxes]
  I --> Q
```

The original crop version omits the first localization/cropping step because the dataset supplies crops.
The current connection is a **prediction passed in text**. DINO's feature vectors are not given to Qwen.
The SVM output is discrete and the pipeline is not trained jointly. Qwen does not update DINO or SVM.
This baseline is needed to measure the benefit of a future learned connection.

## Current baseline B

```mermaid
flowchart LR
  I[Same full-face image + requested region] --> Q[Qwen3-VL-4B-Instruct]
  Q --> S[Ordinal region score]
  Q --> B[Anatomy and evidence Boxes]
  Q --> T[Explanation]
```

Qwen3-VL already has its own image encoder. Qwen-only does not contain the external DINO model.

## A possible learned connection for joint score, Box, and explanation

```mermaid
flowchart LR
  I[Image] --> D[DINO spatial patch features]
  D --> P[Learnable projector / connector]
  P --> Q[Qwen language model / multimodal integration]
  Q --> O[Score + Box coordinates + explanation]
  O --> Loss[Training losses against verified labels]
  Loss -. gradients .-> Q
  Loss -. gradients .-> P
  Loss -. optional later .-> D
```

This is a candidate interpretation of the proposed end-to-end direction; the exact scope should be
agreed with the supervisor. It does not imply that every parameter must be updated at once.

Important implementation decisions:
1. Use spatial DINO patch tokens for localization, rather than only today's 768-dimensional global feature.
2. Replace the nondifferentiable SVM/argmax boundary with a differentiable connector/head or generated score tokens.
3. Align DINO feature dimensions, image positions, and Qwen's multimodal positional/deep-stack processing.
   It is not enough to concatenate a 768-vector onto a text prompt.
4. Decide whether to replace Qwen's native vision encoder or add a DINO branch. These are different models.
5. Start by training a connector with DINO frozen; optionally use Qwen LoRA; consider unfreezing DINO later.
6. Region-label supervision exists. Human-verified full-image Box coordinates and explanation targets do not
   currently exist. Do not claim joint supervised Box/explanation training without collecting those targets.
7. Validate memory, trainable parameter counts and grouped splits before estimating A6000 training cost.

LoRA adapts selected model layers; it does not itself connect the external DINO to Qwen.
SVM margins, DINO attention and Qwen evidence Boxes are not interchangeable ground-truth explanations.

References:
- Qwen3-VL official model and training code: https://github.com/QwenLM/Qwen3-VL
- An example of visual-encoder/LLM instruction tuning (architecture inspiration, not this implementation):
  https://arxiv.org/abs/2304.08485

## Current pilots

The main experiment keeps DINO + SVM responsible for the score. Qwen receives evidence from
that classifier and describes visible findings. Run the scripts from this experiment directory
on an already prepared server using the existing local models and manifest.

```bash
/workspace/venvs/jrep/bin/python -B spatial_svm_pilot.py \
  --out /workspace/JREP/lencioni_regions/runs/spatial_pilot
/workspace/venvs/jrep/bin/python -B explain_spatial_context.py \
  --previous /workspace/JREP/lencioni_regions/runs/spatial_pilot \
  --out /workspace/JREP/lencioni_regions/runs/spatial_context
```

- The first script fits three linear SVMs on pooled, position-aware DINO features using a
  subset of M1–M4 and reconstructs each pairwise margin from tile contributions on M5.
- The second reuses the same scores and contribution boxes. Qwen receives the complete region
  image plus an enlarged contribution tile and proposes a separate box and observation.
  The two boxes are saved separately. Neither box is a human annotation, and a tile's feature
  contribution does not establish the effect of the underlying pixels in isolation.
- `run_overnight.py` runs the staged full-face A/B development comparison. Use `--plan`
  with a new output path under `/workspace/JREP/lencioni_regions/runs` to see its commands.
- `train_dino_qwen.py` is the end-to-end model; see the next section.
- M6/M7 are kept for final evaluation. M-prefixes are dataset groups with unverified animal identity.

## End-to-end training (`train_dino_qwen.py`)

```mermaid
flowchart LR
  I[Full-face image] --> D[DINO ViT-B/8 patch tokens, last block trainable]
  D --> P[Trainable projector]
  P --> Q[Qwen3-VL language model with LoRA]
  I --> V[Qwen's own vision encoder, frozen]
  V --> Q
  Q --> O["One JSON answer: region scores + Boxes, pain_level, explanation"]
  O --> Loss[Cross-entropy on the answer tokens]
  Loss -. gradients .-> Q
  Loss -. gradients .-> P
  Loss -. gradients .-> D
```

The projected DINO tokens replace the embeddings of `<|vision_pad|>` slots in the prompt, so Qwen's own
forward pass and `generate()` are used unchanged. One loss trains all three outputs.
`--no-qwen-vision` removes the image from Qwen's own encoder, so that DINO is the only visual input.

Supervision, all on the 120 Dataset-120 full faces (train side only; `--held-out` group is development):
- `pain_level` 0/1/2: the whole-face class folder (`No pain` / `Moderate pain` / `Present pain`).
- region scores: the audited crop labels already in the full-face manifest.
- Boxes: `locate_crops.py` finds each dataset crop inside its full face (`review_status=crop_match`).
  Human Boxes from `annotate_fullface.py` (`human_verified`) are accepted in the same file format.
- explanation: a sentence generated from the labels of that face. It verbalises the scores and is not an
  expert description. An `explanation` field on an annotation row replaces it.

```bash
/workspace/venvs/jrep/bin/python -B locate_crops.py \
  --manifest data/server_fullface/fullface_manifest.jsonl \
  --images-root /workspace/datasets/lencioni_mendeley --out runs/crop_boxes
/workspace/venvs/jrep/bin/python -B train_dino_qwen.py \
  --annotations runs/crop_boxes/crop_boxes.jsonl \
  --out /workspace/JREP/lencioni_regions/runs/dino_qwen_e2e
```

Check `runs/crop_boxes/summary.json` and a few Boxes by eye before training. `summary.json` of the training run reports, before and after training and
with blanked DINO tokens: pain-level and region-score metrics, Box IoU, and the number of invalid answers.
`predictions_after.jsonl` holds every generated answer. `tests/test_dino_qwen.py` checks the wiring with
tiny random models.

### Switching the method (`--method`)

The same script, data split, answer format and evaluation serve three methods, so their `summary.json`
files can be compared directly. Give each run a new `--out`.

| `--method` | What is trained | Who decides scores, pain level and Boxes | Who writes the explanation |
|---|---|---|---|
| `end_to_end` (default) | projector, last DINO block, Qwen LoRA (one language-model loss) | Qwen, reading DINO tokens and its own vision | Qwen (trained) |
| `dino_then_llm` | last DINO block and a linear head (cross-entropy on the four scores + Box L1) | the DINO head | frozen Qwen, given the image and DINO's result as text |
| `llm_only` | Qwen LoRA | Qwen with its own vision encoder; DINO is not used | Qwen (trained) |

```bash
for method in end_to_end dino_then_llm llm_only; do
  /workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method $method \
    --annotations runs/crop_boxes/crop_boxes.jsonl \
    --out /workspace/JREP/lencioni_regions/runs/compare_$method
done
```

- `before` in `summary.json` is the untrained state: for `llm_only` this is zero-shot Qwen, for
  `dino_then_llm` a random head.
- In `dino_then_llm` Qwen cannot change DINO's decision, and its explanation is not trained or scored.
  `dino_head` in `first_step.json` is the new linear head.
- The blanked-DINO evaluation exists only for `end_to_end`. `--projector-only` and `--no-qwen-vision`
  apply only to `end_to_end`.

### First run with the real weights (`end_to_end`, 2026-12-03, NVIDIA A40, default settings)

`locate_crops.py` matched all 267 train-side crops at scale 1 (correlation min 0.89, median 0.99).
Training used 66 faces (M1-M4) for 300 steps; the 23 M5 faces are the development set. The loss fell from
1.40 (steps 1-10) to 0.27 (steps 291-300); projector, last DINO block and LoRA all received gradients.
Peak GPU memory 14.2 GB; training plus the two final evaluations took 438 s.

| M5 development (23 faces) | before | after | after, DINO blanked |
|---|---:|---:|---:|
| invalid answers | 0 | 0 | 0 |
| pain_level accuracy (3 classes) | 0.22 | 0.39 | 0.22 |
| pain / no pain accuracy | 0.22 | 0.83 | 0.22 |
| region score accuracy: ears / eyes / mouth | 0.52 / 0.17 / 0.22 | 0.57 / 0.39 / 0.61 | 0.52 / 0.17 / 0.22 |
| Box mean IoU: ears / eyes / mouth | 0.45 / 0.35 / 0.44 | 0.61 / 0.66 / 0.67 | 0.58 / 0.67 / 0.64 |

Reading: the pipeline trains and every answer is valid JSON with scores, Boxes and an explanation. With the
DINO tokens blanked the scores fall back to the untrained values while the Boxes stay, so the trained model
takes its pain decision from DINO and its Boxes from Qwen's own vision encoder. This is not yet evidence of
accuracy: 18 of the 23 development faces are in pain, so always answering "pain" scores 0.78, and the
3-class accuracy (0.39) is below always answering the largest class (0.48). The model answered
"moderate" for 19 of 23 faces. One run, one seed, M6/M7 untouched.

### The three methods side by side (2026-12-04, same A40, data and defaults; one run each)

| M5 development (23 faces), after 300 steps | `end_to_end` | `dino_then_llm` | `llm_only` |
|---|---:|---:|---:|
| invalid answers | 0 | 0 | 0 |
| pain_level accuracy (3 classes) | 0.39 | 0.35 | 0.22 |
| pain / no pain accuracy | 0.83 | 0.48 | 0.57 |
| region score accuracy: ears / eyes / mouth | 0.57 / 0.39 / 0.61 | 0.52 / 0.30 / 0.35 | 0.52 / 0.22 / 0.43 |
| Box mean IoU: ears / eyes / mouth | 0.61 / 0.66 / 0.67 | 0.31 / 0.14 / 0.10 | 0.56 / 0.66 / 0.68 |
| loss, steps 1-10 → 291-300 | 1.40 → 0.27 | 1.94 → 0.69 | 1.47 → 0.28 |
| training + final evaluation, peak GPU memory | 438 s, 14.2 GB | 77 s, 8.9 GB | 275 s, 12.8 GB |

All three run with the real weights and give valid answers. This is a check that the switch works, not a
ranking: 23 faces, one seed, and always answering "pain" scores 0.78 on pain / no pain. What it does show:
- `llm_only` learns the Boxes as well as `end_to_end` but not the scores, which fits the blanked-DINO result
  above (Boxes come from Qwen's vision, the pain decision from DINO).
- `dino_then_llm` is undertrained at these defaults (the DINO loss is still 0.69 and the Boxes are poor); the
  linear head on 66 faces probably needs more steps, a higher `--lr` or augmentation before it is a fair baseline.
  In the one answer inspected, frozen Qwen accepted DINO's wrong 0/0/0 decision (truth 2/2/2) in its explanation.
