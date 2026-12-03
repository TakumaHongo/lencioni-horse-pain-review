"""Shared contracts. Region scores are not whole-horse pain diagnoses."""
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
from PIL import Image

REGIONS = {"A": "ears", "B": "eyes", "C": "mouth_nostrils"}
TRAIN_GROUPS = {"M1", "M2", "M3", "M4", "M5"}
TEST_GROUPS = {"M6", "M7"}
HF_REVISION = "ba5799d2c29886e238f8a069fb3501d1d91444f5"
EXPECTED = {"train_raw": 3931, "test_raw": 916, "train_unique": 2896, "test_unique": 916}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_hashes(blob):
    import io
    with Image.open(io.BytesIO(blob)) as im:
        rgb = im.convert("RGB")
        pixel_hash = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        return hashlib.sha256(blob).hexdigest(), pixel_hash, rgb.width, rgb.height


def new_output(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Output already exists; choose a new run directory: {path}")
    path.mkdir(parents=True)
    return path


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty manifest")
    required = {"sample_id", "image_path", "region", "score", "group_id", "split", "sha256", "pixel_sha256"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Missing manifest columns: {required - rows[0].keys()}")
    ids, hashes = set(), {}
    for r in rows:
        r["score"] = int(r["score"])
        if r["region"] not in REGIONS.values() or r["score"] not in (0, 1, 2):
            raise ValueError("Invalid region/score")
        allowed = TRAIN_GROUPS if r["split"] == "train" else TEST_GROUPS if r["split"] == "test" else set()
        if r["group_id"] not in allowed or r["sample_id"] in ids:
            raise ValueError("Invalid split/group or duplicate sample ID")
        ids.add(r["sample_id"])
        if r["pixel_sha256"] in hashes:
            raise ValueError("Manifest contains duplicate decoded images (possibly across splits)")
        hashes[r["pixel_sha256"]] = r
    return rows


def resolve_image(row, root):
    root = Path(root).resolve()
    p = (root / row["image_path"]).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"Missing/unsafe image path: {p}")
    if sha256(p) != row["sha256"]:
        raise ValueError(f"Image changed since preparation: {p}")
    return p


def identity(row, manifest_hash):
    return {"sample_id": row["sample_id"], "region": row["region"], "group_id": row["group_id"],
            "split": row["split"], "true_score": row["score"], "manifest_sha256": manifest_hash}


def environment():
    versions = {}
    for name in ["numpy", "Pillow", "scikit-learn", "torch", "torchvision", "transformers", "pyarrow"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "packages": versions}


def metrics(y_true, y_pred):
    # A CUDA-only smoke check should not require the classification dependency stack.
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    y = np.asarray(y_true, dtype=int)
    pred = np.asarray([p if type(p) is int and p in (0, 1, 2) else -1 for p in y_pred])
    valid = pred != -1
    if len(y) == 0:
        raise ValueError("No evaluation samples")
    report = classification_report(y, pred, labels=[0, 1, 2], output_dict=True, zero_division=0)
    return {
        "n": len(y), "n_valid": int(valid.sum()), "coverage": float(valid.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "mae_valid_only": float(np.abs(y[valid] - pred[valid]).mean()) if valid.any() else None,
        "mae_worst_case_invalid": float(np.where(valid, np.abs(y - pred), 2).mean()),
        "confusion_matrix_labels": [0, 1, 2],
        "confusion_matrix": (confusion_matrix(y[valid], pred[valid], labels=[0, 1, 2]).tolist()
                             if valid.any() else np.zeros((3, 3), dtype=int).tolist()),
        "invalid_by_true_class": {str(c): int(((y == c) & ~valid).sum()) for c in (0, 1, 2)},
        "per_class": {str(c): report[str(c)] for c in (0, 1, 2)},
        "note": "Invalid predictions count as errors in Accuracy/Macro-F1; 3x3 matrix and MAE use valid predictions. No explanation correctness inferred.",
    }


def load_features(path, manifest_path, required_split):
    rows = read_manifest(manifest_path)
    with np.load(path, allow_pickle=False) as d:
        if str(d["manifest_sha256"].item()) != sha256(manifest_path):
            raise ValueError("Features belong to another manifest")
        if str(d["split"].item()) != required_split:
            raise ValueError("Wrong feature split")
        ids = d["sample_ids"].astype(str).tolist()
        x = d["features"].copy()
        provenance = json.loads(str(d["provenance"].item()))
    expected = [r for r in rows if r["split"] == required_split]
    if ids != [r["sample_id"] for r in expected] or x.shape != (len(ids), 768) or not np.isfinite(x).all():
        raise ValueError("Incomplete, misaligned, non-finite or wrong-dimensional feature cache")
    if provenance.get("extractor") != "dino_vitb8":
        raise ValueError("Unexpected feature extractor")
    return expected, x, provenance
