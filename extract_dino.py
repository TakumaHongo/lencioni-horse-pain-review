"""Offline DINO ViT-B/8 features; same image preprocessing as HAF 02 script."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from common import environment, new_output, read_manifest, resolve_image, sha256, write_json


def preprocess(image):
    # Kept independent of torch so geometry and normalization can be tested on CPU.
    image = ImageOps.pad(image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC,
                         color=(0, 0, 0), centering=(0.5, 0.5))
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (x - np.asarray([.485, .456, .406], dtype=np.float32)[:, None, None]) / np.asarray(
        [.229, .224, .225], dtype=np.float32)[:, None, None]


class DinoEncoder:
    """Reusable frozen encoder for a predicted full-face crop. Offline only."""
    def __init__(self, repository, checkpoint, device="cuda"):
        repository, checkpoint = Path(repository), Path(checkpoint)
        if not (repository / "hubconf.py").is_file() or not checkpoint.is_file():
            raise ValueError("Existing local DINO code and checkpoint required")
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.torch, self.device = torch, device
        self.model = torch.hub.load(str(repository.resolve()), "dino_vitb8", source="local", pretrained=False)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model = self.model.to(device).eval()
        self.checkpoint_sha256 = sha256(checkpoint)
        self.code_sha256 = {p: sha256(repository / p) for p in ["hubconf.py", "vision_transformer.py", "utils.py"]}

    def encode(self, image):
        tensor = self.torch.from_numpy(preprocess(image)[None]).to(self.device)
        with self.torch.inference_mode():
            result = self.model(tensor).float().cpu().numpy()
        if result.shape != (1, 768) or not np.isfinite(result).all():
            raise ValueError("Invalid DINO output")
        return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--dino-repo", type=Path, required=True, help="Trusted local facebookresearch/dino checkout")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Local official dino_vitbase8_pretrain.pth")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if not (args.dino_repo / "hubconf.py").is_file() or not args.checkpoint.is_file():
        raise ValueError("Local DINO code and checkpoint are required; no downloads are performed")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.out.exists():
        raise ValueError("Output already exists")
    rows = [r for r in read_manifest(args.manifest) if r["split"] == args.split]
    paths = [resolve_image(r, args.images_root) for r in rows]
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(42)
    model = torch.hub.load(str(args.dino_repo.resolve()), "dino_vitb8", source="local", pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()
    features = []
    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            images = []
            for p in paths[start:start + args.batch_size]:
                with Image.open(p) as im:
                    images.append(preprocess(im))
            x = torch.from_numpy(np.stack(images)).to(args.device)
            features.append(model(x).float().cpu().numpy())
            print(f"{min(start + args.batch_size, len(paths))}/{len(paths)}", flush=True)
    features = np.concatenate(features)
    if features.shape != (len(rows), 768) or not np.isfinite(features).all():
        raise ValueError("Unexpected DINO feature output")
    rev = subprocess.run(["git", "-C", str(args.dino_repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    code_hashes = {p: sha256(args.dino_repo / p) for p in ["hubconf.py", "vision_transformer.py", "utils.py"]}
    provenance = {"extractor": "dino_vitb8", "checkpoint_sha256": sha256(args.checkpoint),
                  "code_sha256": code_hashes, "repo_revision": rev.stdout.strip() if rev.returncode == 0 else None,
                  "preprocessing": "HAF_ImageOps.pad_224_bicubic_black_ImageNet_normalization_v1",
                  "environment": environment()}
    out = new_output(args.out)
    np.savez_compressed(out / "features.npz", features=features,
                        sample_ids=np.asarray([r["sample_id"] for r in rows]), split=np.asarray(args.split),
                        manifest_sha256=np.asarray(sha256(args.manifest)),
                        provenance=np.asarray(json.dumps(provenance)))
    write_json(out / "run.json", {**provenance, "split": args.split, "n": len(rows),
                                  "device": args.device, "batch_size": args.batch_size})


if __name__ == "__main__":
    main()
