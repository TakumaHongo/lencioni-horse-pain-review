"""Explicitly opted-in official model setup under /workspace; never starts training."""
import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path

from common import sha256, write_json
from gpu_smoke import workspace_environment

QWEN_REPO = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
DINO_REVISION = "7c446df5b9f45747937fb0d72314eb9f7b66930a"
DINO_URL = "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, default=Path("/workspace"))
    p.add_argument("--allow-download", action="store_true", help="Explicit authorization for roughly 9 GB of model files")
    a = p.parse_args()
    if not a.allow_download:
        p.error("No network/model acquisition without explicit --allow-download")
    workspace_environment(a.workspace)
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
    from huggingface_hub import snapshot_download
    models = a.workspace / "models"
    models.mkdir(parents=True, exist_ok=True)
    status = models / "preparation_status.json"
    record = {"training_started": False, "qwen_repo": QWEN_REPO, "qwen_revision": QWEN_REVISION,
              "dino_revision": DINO_REVISION, "dino_url": DINO_URL, "files": {}}
    write_json(status, {"phase": "qwen_metadata"})
    url = f"https://huggingface.co/api/models/{QWEN_REPO}/revision/{QWEN_REVISION}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    assert metadata["sha"] == QWEN_REVISION
    weights = [s for s in metadata["siblings"] if s["rfilename"].endswith(".safetensors")]
    expected_bytes = sum(s["size"] for s in weights)
    write_json(status, {"phase": "qwen_download", "expected_weight_bytes": expected_bytes})
    qwen = models / "Qwen3-VL-4B-Instruct"
    snapshot_download(QWEN_REPO, revision=QWEN_REVISION, local_dir=qwen, max_workers=2,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "README.md", "LICENSE*"])
    write_json(status, {"phase": "qwen_hash_verification"})
    for item in weights:
        file = qwen / item["rfilename"]
        digest = sha256(file)
        if file.stat().st_size != item["size"] or digest != item["lfs"]["sha256"]:
            raise ValueError(f"Official Qwen weight hash/size mismatch: {file.name}")
        record["files"]["qwen/" + file.name] = {"bytes": file.stat().st_size, "sha256": digest,
                                                "official_lfs_sha256_verified": True}
    write_json(status, {"phase": "dino_code"})
    code = models / "dino"
    if not code.exists():
        subprocess.run(["git", "clone", "--quiet", "https://github.com/facebookresearch/dino.git", str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "checkout", "--quiet", DINO_REVISION], check=True)
    actual = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if actual != DINO_REVISION:
        raise ValueError("DINO code revision mismatch")
    checkpoint = models / "dino_vitbase8_pretrain.pth"
    write_json(status, {"phase": "dino_checkpoint"})
    if not checkpoint.exists():
        partial = checkpoint.with_suffix(".pth.partial")
        with urllib.request.urlopen(DINO_URL, timeout=120) as response, partial.open("wb") as f:
            expected = response.headers.get("Content-Length")
            while chunk := response.read(8 * 1024 * 1024):
                f.write(chunk)
        if expected and partial.stat().st_size != int(expected):
            raise ValueError("Incomplete DINO checkpoint")
        partial.rename(checkpoint)
    record["files"]["dino/" + checkpoint.name] = {"bytes": checkpoint.stat().st_size, "sha256": sha256(checkpoint),
                                                 "hash_origin": "computed locally; downloaded over TLS from the official source"}
    record["weight_bytes_total"] = sum(f["bytes"] for f in record["files"].values())
    write_json(models / "download_manifest.json", record)
    write_json(status, {"phase": "done", "weight_bytes_total": record["weight_bytes_total"], "training_started": False})
    print(json.dumps({"phase": "done", "weight_bytes_total": record["weight_bytes_total"]}))


if __name__ == "__main__":
    main()
