# Bounded GPU verification

Verified server result: NVIDIA A40, PyTorch 2.8.0+cu129, real CUDA matrix computation succeeded.
The originally announced A6000 was not the GPU visible at this connection.
The server initially had no model weights, Transformers, scikit-learn, or PyArrow.
See [GPU_SMOKE.json](GPU_SMOKE.json) for the initial CUDA-only check and
[GPU_MODELS_SMOKE.json](GPU_MODELS_SMOKE.json) for real DINO/Qwen inference.
The latter intentionally exits nonzero because one Qwen response violated the abstention contract;
2/3 responses passed structural checks. Neither report establishes model accuracy.


Keep code, data, model weights, virtual environments, caches, logs and temporary data under `/workspace`.
No SSH credentials or API keys belong in this repository. Scripts do not connect to a server themselves.

Inference never installs packages or downloads models. Setup is a separate, explicitly opted-in step.
The verified environment is `/workspace/venvs/jrep`, with system PyTorch 2.8.0+cu129 reused.

```bash
python3 -m venv --system-site-packages /workspace/venvs/jrep
export TMPDIR=/workspace/tmp
export PIP_CACHE_DIR=/workspace/.cache/pip
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
/workspace/venvs/jrep/bin/python -m pip install -r requirements-gpu.txt
# Explicitly downloads about 9.22 GB of official weights; does not train.
/workspace/venvs/jrep/bin/python -B prepare_models.py --allow-download
```

The setup pins Qwen and DINO source revisions, verifies both Qwen weight hashes against official
LFS metadata, and records the DINO checkpoint hash and official URL. See `MODEL_DOWNLOAD.json`.
The DINO hash is locally computed, not compared with a separately published checksum.
Use the dedicated environment Python for every subsequent command.

```bash
cd /workspace/JREP/lencioni_regions
tmux new -s jrep-smoke

# First: driver + real PyTorch CUDA matrix operation. No DINO/Qwen weights needed.
python gpu_smoke.py --out /workspace/JREP/lencioni_regions/runs/gpu_only
```

`gpu_smoke.json` separately reports driver information, CUDA execution, DINO features, and Qwen execution.
A successful matrix test alone is not a claim that the model pipeline works.

When local model files are already present:

```bash
python gpu_smoke.py --out /workspace/JREP/lencioni_regions/runs/gpu_models \
  --images-root /workspace/datasets/lencioni_mendeley \
  --crop-manifest data/server_prepared/manifest.csv \
  --fullface-manifest data/fullface/fullface_manifest.jsonl \
  --dino-repo /workspace/models/dino \
  --dino-checkpoint /workspace/models/dino_vitbase8_pretrain.pth \
  --qwen-model-path /workspace/models/Qwen3-VL-4B-Instruct
```

This uses one real image for DINO and one full face / three targets for Qwen. It performs no fitting.
Add `--classifiers runs/svm/classifiers.pkl` only after the train-only SVM baseline has been fitted.
All generated predictions and raw responses remain in the new run directory; no server identifiers are
recorded in tracked files. Every output directory must be new.

`tmux` detach: Ctrl+B then D. Reattach: `tmux attach -t jrep-smoke`.
SSH disconnection does not stop the GPU server. Follow the supervisor's shutdown/contact procedure.

## Review checklist

- Driver and real CUDA compute pass.
- Model weights are from the intended pinned sources and remain offline at inference.
- Each target produces score/Box/evidence/explanation or an explicit failed/unevaluable record.
- Box coordinates are in the original full image, not crop coordinates.
- Human-GT IoU remains unavailable until reviewed annotations exist.
- No LoRA or joint training has been started.

## Manifest consistency

The server re-audit retained the same files/labels/splits and counts, but 3,804 decoded RGB hashes
differed from the local audit. Original file hashes all match. Cause is unconfirmed; the environments differ.
Use one manifest plus its matching full-face mapping, features and classifiers throughout each run.
The small GPU probe used the original local manifests and verified image byte hashes. Future server
runs should consistently use `data/server_prepared` and `data/server_fullface`. Never cross their IDs.

`fullface_grounding_v2` rejects scores/evidence on not-assessable targets. Raw responses remain saved;
classification for these failures is null and is counted as a failure, not a correct score-0 prediction.
The evaluator supports all-failed regions (zero confusion counts plus explicit invalid-class counts).
