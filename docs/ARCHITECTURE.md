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
- `train_dino_qwen.py` is a separate score-only experiment that verifies gradient flow through
  the DINO–Qwen connection. It does not train Box generation or explanation.
- M6/M7 are kept for final evaluation. M-prefixes are dataset groups with unverified animal identity.
