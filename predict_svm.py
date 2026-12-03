"""Explicit final held-out test prediction. Does not fit or select models."""
import argparse
import pickle
from pathlib import Path

from common import identity, load_features, new_output, sha256, write_json, write_jsonl


def predict(manifest, features, model_path, output):
    # Load only model files produced by this project; pickle is not safe for untrusted files.
    with Path(model_path).open("rb") as f:
        saved = pickle.load(f)
    rows, x, provenance = load_features(features, manifest, "test")
    digest = sha256(manifest)
    if saved["manifest_sha256"] != digest or saved["features_provenance"] != provenance:
        raise ValueError("Model, manifest, or feature-extraction provenance mismatch")
    result = []
    for r, xx in zip(rows, x):
        pred = int(saved["models"][r["region"]].predict(xx[None])[0])
        result.append({**identity(r, digest), "model": "A_classifier", "predicted_score": pred,
                       "status": "ok", "evaluation_role": "held_out_test"})
    out = new_output(output)
    write_jsonl(out / "predictions.jsonl", result)
    write_json(out / "run.json", {"manifest_sha256": digest, "classifier_sha256": sha256(model_path),
                                   "features_sha256": sha256(features), "evaluation_role": "held_out_test"})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--classifiers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    predict(a.manifest, a.features, a.classifiers, a.out)


if __name__ == "__main__":
    main()
