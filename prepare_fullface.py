"""Dataset-120 full faces with region labels recovered by exact crop hashes, never folder class."""
import argparse
import json
from pathlib import Path

from common import image_hashes, new_output, read_manifest, sha256, write_json, write_jsonl

CROPS = {"ears": "Orelha.jpg.jpg", "eyes": "Olho.jpg.jpg", "mouth_nostrils": "Boca.jpg.jpg"}


def prepare_fullface(source, region_manifest, output):
    source = Path(source).resolve()
    region_rows = read_manifest(region_manifest)
    lookup = {r["pixel_sha256"]: r for r in region_rows}
    rows, seen, disagreements = [], set(), 0
    for directory in sorted((source / "Dataset-120").glob("*/*")):
        if not directory.is_dir():
            continue
        face = directory / "Foto.jpg.jpg"
        digest, pixel, width, height = image_hashes(face.read_bytes())
        if pixel in seen:
            raise ValueError("Repeated full-face image; investigate before deriving a new sample")
        seen.add(pixel)
        targets, groups, splits = [], set(), set()
        folder_score = {"No pain": 0, "Moderate pain": 1, "Present pain": 2}.get(directory.parent.name)
        if folder_score is None:
            raise ValueError("Unexpected Dataset-120 class folder")
        for region, filename in CROPS.items():
            crop = directory / filename
            _, crop_pixel, _, _ = image_hashes(crop.read_bytes())
            original = lookup.get(crop_pixel)
            if not original or original["region"] != region:
                raise ValueError(f"No exact original-region correspondence for {crop}")
            groups.add(original["group_id"])
            splits.add(original["split"])
            disagreements += original["score"] != folder_score
            targets.append({"region": region, "true_score": original["score"],
                            "source_region_sample_id": original["sample_id"],
                            "label_provenance": "exact_decoded_crop_match_to_audited_region_manifest"})
        if len(groups) != 1 or len(splits) != 1:
            raise ValueError("Full-face sample has conflicting M-prefix groups/splits")
        rows.append({"sample_id": "face_" + pixel, "image_path": str(face.relative_to(source)),
                     "sha256": digest, "pixel_sha256": pixel, "width": width, "height": height,
                     "group_id": next(iter(groups)), "split": next(iter(splits)), "targets": targets,
                     "source_frame_folder": directory.name})
    if len(rows) != 120:
        raise ValueError(f"Expected 120 source full faces, found {len(rows)}")
    out = new_output(output)
    write_jsonl(out / "fullface_manifest.jsonl", rows)
    # This is an empty HUMAN annotation template, not source ground truth or model output.
    annotation = [{"sample_id": r["sample_id"], "image_sha256": r["sha256"],
                   "targets": [{"region": t["region"], "review_status": "unreviewed", "annotator_id": "",
                                "visible": None, "bbox_1000": None, "notes": ""} for t in r["targets"]]} for r in rows]
    write_jsonl(out / "anatomy_annotations.template.jsonl", annotation)
    audit = {"images": len(rows), "region_targets": sum(len(r["targets"]) for r in rows),
             "train_images": sum(r["split"] == "train" for r in rows),
             "test_images": sum(r["split"] == "test" for r in rows),
             "wholeface_folder_vs_region_label_disagreements": disagreements,
             "source_region_manifest_sha256": sha256(region_manifest), "image_root": str(source),
             "anatomical_ground_truth_boxes_available": False, "group_identity_verified": False,
             "independent_of_region_training_data": False,
             "note": "Dataset-120 is a nested subset of the crop source. Train images are development only. Test M6/M7 remains held out from crop-classifier fitting."}
    write_json(out / "audit.json", audit)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--region-manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare_fullface(a.source, a.region_manifest, a.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
