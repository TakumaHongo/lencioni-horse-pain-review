# Review status

- Source audit: 4,847 regional crops; 2,896 unique training and 916 test images.
- All three regions supported. M-prefixes are groups, not verified animal IDs.
- Full-face mapping: 120 faces / 360 region targets, 89 train-side / 31 test-side images.
- Full-face folder and region labels differ for 96 of 360 targets; exact crop labels are used.
- CPU tests: 22 passed (synthetic features and model responses only).
- Real source images: full-face manifest and dry-run inputs verified.
- Offline annotation editor: generated from source images; JavaScript syntax checked.
- Real GPU inference: NVIDIA A40, PyTorch 2.8.0+cu129; DINO output (1, 768), Qwen 3 region responses on one train-side full face. See GPU_MODELS_SMOKE.json.
- Strict v2 response validation: 2/3 structurally valid targets; mouth/nose response said not_assessable but emitted 0, correctly rejected and stored with null score. Runtime exit=1 flags this model-output failure.
- Ear response emitted score 2 while describing upright, non-backward ears. Semantic score/explanation consistency remains a human-review issue, not a schema success.
- About 41 seconds, peak allocated PyTorch CUDA memory 9.48 GB (8.83 GiB). Not an accuracy or IoU estimate.
- Full-face source example contains multiple horses. Which anatomical target belongs to the labeled source crop requires human checking; no verified target-instance Box annotation exists.
- Model A integrated inference remains unverified: no SVM has been fitted in this GPU session.
- Official weights downloaded with explicit user approval; Qwen official LFS hashes verified. No SVM fitting, LoRA, or end-to-end training started.
- Full image archive transferred and verified; raw/deduplicated counts and 120-face/360-target mapping agree with the audit.
- All retained source paths, file SHA-256, labels, groups, splits, dimensions agree locally/server. Decoded RGB hashes differ for 3,804/3,812 images; exact cause unconfirmed. Pixel-derived IDs therefore differ. Never mix local/server manifests or feature artifacts. See SERVER_DATA_CHECK.json.
- Anatomy IoU: unavailable until human-verified Box annotations are collected.

See SERVER.md for bounded GPU checks and ARCHITECTURE.md for the current connection and future plan.
