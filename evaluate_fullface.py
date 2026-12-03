"""Separate ordinal classification, HUMAN-GT anatomical localization, explanation review."""
import argparse
import json
from pathlib import Path

from boxes import iou, validate_box
from common import REGIONS, metrics, new_output, read_jsonl, sha256, write_csv, write_json
from fullface_common import SCHEMA_VERSION, load_faces


def load_annotations(path, faces):
    if not path:
        return {}
    reference = {r["sample_id"]: r for r in faces}
    result = {}
    for row in read_jsonl(path):
        if row["sample_id"] not in reference or row["image_sha256"] != reference[row["sample_id"]]["sha256"]:
            raise ValueError("Annotation image mismatch")
        seen = set()
        for t in row["targets"]:
            region = t["region"]
            if region not in REGIONS.values() or region in seen:
                raise ValueError("Unknown/duplicate annotation region")
            seen.add(region)
            if t["review_status"] == "unreviewed":
                continue
            if t["review_status"] != "human_verified" or not str(t.get("annotator_id", "")).strip():
                raise ValueError("Only explicit human_verified annotations with annotator ID are scored")
            if type(t.get("visible")) is not bool:
                raise ValueError("Human visibility must be boolean")
            box = validate_box(t.get("bbox_1000"), allow_none=True)
            if t["visible"] != (box is not None):
                raise ValueError("Human box/visibility conflict")
            key = (row["sample_id"], region)
            if key in result:
                raise ValueError("Duplicate human annotation")
            result[key] = t
    return result


def validate_results(path, faces, digest):
    rows = read_jsonl(path)
    lookup = {(f["sample_id"], t["region"]): (f, t) for f in faces for t in f["targets"]}
    seen = set()
    for r in rows:
        key = (r["sample_id"], r["region"])
        if key not in lookup or key in seen:
            raise ValueError("Unknown or repeated full-face target")
        seen.add(key)
        face, target = lookup[key]
        if r.get("schema_version") != SCHEMA_VERSION or r.get("fullface_manifest_sha256") != digest:
            raise ValueError("Full-face prediction version/manifest mismatch")
        if r.get("image_sha256") != face["sha256"] or any(r[k] != face[k] for k in ("split", "group_id")):
            raise ValueError("Image/group/split mismatch")
        if r["true_score"] != target["true_score"]:
            raise ValueError("Wrong evaluation label")
        p = r.get("predicted_score")
        if p is not None and (type(p) is not int or p not in (0, 1, 2)):
            raise ValueError("Invalid saved score")
        validate_box(r.get("bbox_1000"), allow_none=True)
        if r.get("status") not in ("ok", "error"):
            raise ValueError("Not a completed prediction record")
    if not rows or len({r["model"] for r in rows}) != 1 or len({r["split"] for r in rows}) != 1:
        raise ValueError("Need one model and split per prediction file")
    # Do not hide truncated jobs as a smaller evaluation set.
    for sample in {r["sample_id"] for r in rows}:
        if {r["region"] for r in rows if r["sample_id"] == sample} != set(REGIONS.values()):
            raise ValueError("Incomplete full-face job: each submitted image needs all three targets")
    return rows


def localization_metrics(rows, annotations):
    eligible = [(r, annotations[(r["sample_id"], r["region"])]) for r in rows
                if (r["sample_id"], r["region"]) in annotations]
    visible = [(r, a) for r, a in eligible if a["visible"]]
    invisible = [(r, a) for r, a in eligible if not a["visible"]]
    overlaps = [iou(r["bbox_1000"], a["bbox_1000"]) if r.get("bbox_1000") else 0.0 for r, a in visible]
    return {"human_reviewed_targets": len(eligible), "visible_targets": len(visible),
            "not_visible_targets": len(invisible),
            "mean_iou_visible_including_misses": sum(overlaps) / len(overlaps) if overlaps else None,
            "localization_accuracy_iou_0_5": sum(v >= .5 for v in overlaps) / len(overlaps) if overlaps else None,
            "localization_accuracy_iou_0_75": sum(v >= .75 for v in overlaps) / len(overlaps) if overlaps else None,
            "missing_boxes_on_visible_targets": sum(r.get("bbox_1000") is None for r, a in visible),
            "boxes_on_not_visible_targets": sum(r.get("bbox_1000") is not None for r, a in invisible),
            "scope": "one selected anatomical ROI per region; not evidence correctness or SVM faithfulness"}


def evaluate_fullface(manifest, files, output, annotation_path=None):
    faces, digest = load_faces(manifest), sha256(manifest)
    annotations = load_annotations(annotation_path, faces)
    results = [validate_results(p, faces, digest) for p in files]
    keys = [{(r["sample_id"], r["region"]) for r in rr} for rr in results]
    if any(k != keys[0] for k in keys) or len({rr[0]["split"] for rr in results}) != 1:
        raise ValueError("Compare the same full-face targets and split")
    if len({rr[0]["model"] for rr in results}) != len(results):
        raise ValueError("Distinct model IDs required")
    lookup = {f["sample_id"]: f for f in faces}
    report = {"fullface_manifest_sha256": digest, "n_matched_targets": len(keys[0]),
              "split": results[0][0]["split"], "group_identity_verified": False,
              "human_ground_truth_available": bool(annotations), "models": {}}
    if annotation_path:
        report["annotation_sha256"] = sha256(annotation_path)
    review = []
    for file, rows in zip(files, results):
        model = rows[0]["model"]
        report["models"][model] = {"prediction_file_sha256": sha256(file), "regions": {}}
        for region in REGIONS.values():
            rr = [r for r in rows if r["region"] == region]
            report["models"][model]["regions"][region] = {
                "classification": metrics([r["true_score"] for r in rr], [r["predicted_score"] for r in rr]),
                "anatomical_localization": localization_metrics(rr, annotations),
                "generation_errors": sum(r["status"] == "error" for r in rr),
                "mean_model_calls": sum(r["model_calls"] for r in rr) / len(rr),
                "mean_elapsed_seconds": sum(r["elapsed_seconds"] for r in rr) / len(rr),
                "in_sample_classifier_development": any(r["evaluation_role"] == "development_in_sample_classifier" for r in rr)}
        for r in rows:
            review.append({"sample_id": r["sample_id"], "region": r["region"], "model": model,
                           "image_path": lookup[r["sample_id"]]["image_path"],
                           "predicted_score": r["predicted_score"], "bbox_1000": json.dumps(r["bbox_1000"]),
                           "evidence": json.dumps(r["evidence"], ensure_ascii=False),
                           "explanation": r["explanation"], "limitations": r["limitations"],
                           "status": r["status"], "human_score_consistency": "", "human_evidence_grounding": "",
                           "human_hallucination": "", "rater_id": "", "notes": ""})
    out = new_output(output)
    write_json(out / "comparison.json", report)
    write_csv(out / "human_review.csv", review)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    p.add_argument("--annotations", type=Path, help="Manually reviewed anatomy template; never model-generated GT")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    evaluate_fullface(a.manifest, a.predictions, a.out, a.annotations)


if __name__ == "__main__":
    main()
