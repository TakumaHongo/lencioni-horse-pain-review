"""Matched-sample classification comparison and unscored human explanation review."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from common import (REGIONS, metrics, new_output, read_jsonl, read_manifest,
                    sha256, write_csv, write_json)


def validate_predictions(path, manifest_rows, digest):
    rows = read_jsonl(path)
    index = {r["sample_id"]: r for r in manifest_rows}
    seen = set()
    for p in rows:
        if p.get("sample_id") not in index or p["sample_id"] in seen:
            raise ValueError("Unknown or duplicate prediction sample")
        seen.add(p["sample_id"])
        ref = index[p["sample_id"]]
        if p.get("manifest_sha256") != digest or any(p.get(k) != ref[k] for k in ("region", "split", "group_id")):
            raise ValueError("Prediction provenance mismatch")
        if p.get("true_score") != ref["score"]:
            raise ValueError("Prediction ground truth differs from audited manifest")
        if p.get("predicted_score") is not None and (type(p["predicted_score"]) is not int or p["predicted_score"] not in (0, 1, 2)):
            raise ValueError("Malformed saved score; mark invalid outputs with null")
        if p.get("status") not in ("ok", "error"):
            raise ValueError("Not a prediction file (dry-run request files cannot be evaluated)")
    if not rows or len({p["model"] for p in rows}) != 1 or len({p["split"] for p in rows}) != 1:
        raise ValueError("Need nonempty predictions from one model and one split")
    return rows


def region_report(rows):
    result = {}
    for region in REGIONS.values():
        rr = [r for r in rows if r["region"] == region]
        if not rr:
            result[region] = {"n": 0}
            continue
        m = metrics([r["true_score"] for r in rr], [r["predicted_score"] for r in rr])
        m["generation_errors"] = sum(r.get("status") == "error" for r in rr)
        m["explanation_available"] = sum(bool(r.get("explanation")) for r in rr)
        m["visual_correctness"] = "not_automatically_assessed"
        m["per_group"] = {g: metrics([r["true_score"] for r in rr if r["group_id"] == g],
                                     [r["predicted_score"] for r in rr if r["group_id"] == g])
                          for g in sorted({r["group_id"] for r in rr})}
        m["mean_group_macro_f1"] = float(np.mean([v["macro_f1"] for v in m["per_group"].values()]))
        result[region] = m
    return result


def evaluate(manifest, files, output, allow_partial=False):
    manifest_rows = read_manifest(manifest)
    digest = sha256(manifest)
    datasets = [validate_predictions(p, manifest_rows, digest) for p in files]
    if len({r[0]["model"] for r in datasets}) != len(datasets):
        raise ValueError("Model names must differ for comparison")
    if len({r[0]["split"] for r in datasets}) != 1:
        raise ValueError("Cannot compare development and test results")
    sets = [{r["sample_id"] for r in rr} for rr in datasets]
    matched = set.intersection(*sets)
    if not matched or (not allow_partial and any(s != sets[0] for s in sets)):
        raise ValueError("Different sample sets; use same samples or explicitly --allow-partial")
    report = {"manifest_sha256": digest, "split": datasets[0][0]["split"], "matched_samples": len(matched),
              "group_identity_verified": False, "models": {}, "explanation_evaluation": "human review required"}
    review, summary = [], []
    index = {r["sample_id"]: r for r in manifest_rows}
    for path, rows in zip(files, datasets):
        model = rows[0]["model"]
        selected = [r for r in rows if r["sample_id"] in matched]
        report["models"][model] = {"prediction_file_sha256": sha256(path), "n_submitted": len(rows),
                                    "n_excluded_from_matched_comparison": len(rows) - len(selected),
                                    "matched_metrics": region_report(selected)}
        for region, m in report["models"][model]["matched_metrics"].items():
            if m["n"]:
                summary.append({"model": model, "region": region, **{k: m[k] for k in
                                ["n", "accuracy", "macro_f1", "mae_valid_only", "coverage", "generation_errors"]}})
        for p in selected:
            if "explanation" not in p:
                continue
            review.append({"sample_id": p["sample_id"], "model": model, "region": p["region"],
                           "image_path": index[p["sample_id"]]["image_path"], "predicted_score": p["predicted_score"],
                           "observations": " | ".join(p.get("observations", [])), "explanation": p.get("explanation", ""),
                           "limitations": p.get("limitations", ""), "generation_status": p["status"],
                           "human_score_explanation_consistency": "", "human_visual_grounding": "",
                           "human_hallucination_present": "", "rater_id": "", "review_notes": ""})
    out = new_output(output)
    write_json(out / "comparison.json", report)
    write_csv(out / "classification_summary.csv", summary)
    if review:
        write_csv(out / "human_review.csv", review)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--predictions", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    evaluate(a.manifest, a.predictions, a.out, a.allow_partial)


if __name__ == "__main__":
    main()
