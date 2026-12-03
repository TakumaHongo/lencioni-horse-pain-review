"""Bounded, offline CUDA GPU smoke test. All outputs and caches must live in /workspace."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import environment, new_output, read_manifest, resolve_image, sha256, write_json, write_jsonl


def workspace_environment(workspace):
    workspace = Path(workspace).resolve()
    if not workspace.is_relative_to(Path("/workspace")):
        raise ValueError("Persistent workspace must be /workspace or a subdirectory")
    cache = workspace / ".cache"
    values = {"HF_HOME": cache / "huggingface", "TORCH_HOME": cache / "torch",
              "XDG_CACHE_HOME": cache, "CUDA_CACHE_PATH": cache / "cuda", "TRITON_CACHE_DIR": cache / "triton",
              "PIP_CACHE_DIR": cache / "pip", "TMPDIR": workspace / "tmp"}
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tempfile.tempdir = str(values["TMPDIR"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, default=Path("/workspace"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images-root", type=Path)
    p.add_argument("--crop-manifest", type=Path)
    p.add_argument("--fullface-manifest", type=Path)
    p.add_argument("--qwen-model-path", type=Path)
    p.add_argument("--dino-repo", type=Path)
    p.add_argument("--dino-checkpoint", type=Path)
    p.add_argument("--classifiers", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    a = p.parse_args()
    if not a.out.resolve().is_relative_to(a.workspace.resolve()):
        raise ValueError("Output must be within the persistent workspace")
    workspace_environment(a.workspace)
    out = new_output(a.out)
    report = {"gpu_cuda_verified": False, "dino_features_verified": False,
              "qwen_generation_executed": False, "A_generation_executed": False,
              "heavy_model_downloads": False, "training_started": False, "environment": environment()}
    started = time.monotonic()
    failed = False
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20)
        report["nvidia_smi"] = {"returncode": smi.returncode, "stdout": smi.stdout, "stderr": smi.stderr}
        if smi.returncode:
            raise RuntimeError("nvidia-smi failed")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access CUDA")
        torch.manual_seed(42)
        x = torch.randn(512, 512, device="cuda")
        y = x @ x.T
        torch.cuda.synchronize()
        if not torch.isfinite(y).all().item():
            raise RuntimeError("Non-finite CUDA matrix product")
        report.update(gpu_cuda_verified=True, gpu_name=torch.cuda.get_device_name(0),
                      gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                      torch_version=torch.__version__, cuda_version=torch.version.cuda)
        del x, y
        from PIL import Image
        encoder = None
        if a.dino_repo or a.dino_checkpoint:
            if not all([a.dino_repo, a.dino_checkpoint, a.crop_manifest, a.images_root]):
                raise ValueError("DINO test needs repo, checkpoint, crop-manifest, images-root")
            from extract_dino import DinoEncoder
            encoder = DinoEncoder(a.dino_repo, a.dino_checkpoint)
            row = next(r for r in read_manifest(a.crop_manifest) if r["split"] == "train")
            with Image.open(resolve_image(row, a.images_root)) as im:
                feature = encoder.encode(im.convert("RGB"))
            report.update(dino_features_verified=True, dino_feature_shape=list(feature.shape),
                          dino_checkpoint_sha256=encoder.checkpoint_sha256)
        if a.qwen_model_path:
            if not all([a.fullface_manifest, a.images_root]):
                raise ValueError("Qwen test needs fullface-manifest and images-root")
            from fullface_common import load_faces
            from ground_fullface import CropClassifier, grounded_record
            from qwen_infer import QwenBackend
            face = next(r for r in sorted(load_faces(a.fullface_manifest), key=lambda r: r["sample_id"]) if r["split"] == "train")
            backend = QwenBackend(a.qwen_model_path, max_new_tokens=a.max_new_tokens)
            with Image.open(resolve_image(face, a.images_root)) as im:
                image = im.convert("RGB")
            records = [grounded_record(face, t, image, sha256(a.fullface_manifest), "B", backend) for t in face["targets"]]
            write_jsonl(out / "B_fullface_predictions.jsonl", records)
            report.update(qwen_generation_executed=True, qwen_valid_targets=sum(r["status"] == "ok" for r in records),
                          qwen=backend.provenance)
            failed = any(r["status"] != "ok" for r in records)
            if a.classifiers:
                if encoder is None or not a.crop_manifest:
                    raise ValueError("A test needs DINO and crop-manifest")
                classifier = CropClassifier(a.classifiers, a.crop_manifest, encoder)
                classifier.check_targets([face])
                records_a = [grounded_record(face, t, image, sha256(a.fullface_manifest), "A", backend, classifier)
                             for t in face["targets"]]
                write_jsonl(out / "A_fullface_predictions.jsonl", records_a)
                report.update(A_generation_executed=True, A_valid_targets=sum(r["status"] == "ok" for r in records_a))
                failed |= any(r["status"] != "ok" for r in records_a)
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        failed = True
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["status"] = "error" if failed else "ok"
        write_json(out / "gpu_smoke.json", report)
    print(json.dumps({k: report[k] for k in ["status", "gpu_cuda_verified", "dino_features_verified", "qwen_generation_executed"]}))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
