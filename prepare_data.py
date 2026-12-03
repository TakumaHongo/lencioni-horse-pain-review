"""Create an audited manifest from local Mendeley crops OR offline HF raw Parquet."""
import argparse
import io
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import (EXPECTED, HF_REVISION, REGIONS, TEST_GROUPS, TRAIN_GROUPS,
                    image_hashes, new_output, write_csv, write_json)

FOLDERS = {
    "Ears/Ears no pain": ("A", 0), "Ears/Ears moderate pain": ("A", 1), "Ears/Ears present pain": ("A", 2),
    "Eyes/Eyes pain not present": ("B", 0), "Eyes/Eyes moderate pain": ("B", 1), "Eyes/Eyes present pain": ("B", 2),
    "Mouth and Nostrils/Mouth and nostrils No pain": ("C", 0),
    "Mouth and Nostrils/Mouth and nostrils moderate pain": ("C", 1),
    "Mouth and Nostrils/Mouth and nostrils present pain": ("C", 2),
}
EXPECTED_REGION_COUNTS = {"ears": {0: 1991, 1: 201, 2: 185},
                          "eyes": {0: 477, 1: 488, 2: 471},
                          "mouth_nostrils": {0: 505, 1: 393, 2: 136}}
NAME = re.compile(r"(M[1-7])_([ABC])([012])\s*\((\d+)\)\.jpg", re.IGNORECASE)


def parse_name(filename):
    m = NAME.fullmatch(filename)
    if not m:
        raise ValueError(f"Unrecognized source filename: {filename}")
    return m[1].upper(), m[2].upper(), int(m[3])


def local_records(root):
    for folder, (code, score) in FOLDERS.items():
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f"Missing source folder: {directory}")
        for p in sorted(directory.iterdir()):
            if p.name.startswith("."):
                continue
            group, actual_code, actual_score = parse_name(p.name)
            if (code, score) != (actual_code, actual_score):
                raise ValueError(f"Folder/filename label conflict: {p}")
            yield {"filename": p.name, "group": group, "code": code, "score": score,
                   "path": str(p.relative_to(root)), "blob": p.read_bytes(), "source_file_id": ""}


def hf_records(directory):
    # Explicit offline files only; balanced train/test files are NEVER concatenated.
    import pyarrow.parquet as pq
    for split in ("train_raw", "test_raw"):
        files = sorted(directory.glob(split + "-*.parquet"))
        if not files:
            raise ValueError(f"No offline Parquet files for {split}")
        for p in files:
            for r in pq.read_table(p).to_pylist():
                group, code, score = parse_name(r["source_filename"])
                if (r["horse_id"], r["face_region"], r["face_region_code"], r["pain_score"]) != (group, REGIONS[code], code, score):
                    raise ValueError("HF filename/metadata conflict")
                if (split == "test_raw") != (group in TEST_GROUPS):
                    raise ValueError("HF raw split/group conflict")
                blob = r["image"].get("bytes")
                if not isinstance(blob, bytes):
                    raise ValueError("Embedded image bytes required in offline Parquet")
                yield {"filename": r["source_filename"], "group": group, "code": code, "score": score,
                       "path": "", "blob": blob, "expected_sha256": r["source_sha256"],
                       "source_file_id": r["source_file_id"]}


def prepare(records, output, image_root, source_kind, strict=True):
    raw, seen, kept, members = [], {}, [], []
    blobs = {}
    for rec in records:
        byte_hash, pixel_hash, width, height = image_hashes(rec["blob"])
        if rec.get("expected_sha256", byte_hash) != byte_hash:
            raise ValueError("Published image hash mismatch")
        split = "train" if rec["group"] in TRAIN_GROUPS else "test"
        r = {"sample_id": "", "image_path": rec["path"], "region": REGIONS[rec["code"]],
             "score": rec["score"], "group_id": rec["group"], "split": split,
             "sha256": byte_hash, "pixel_sha256": pixel_hash, "width": width, "height": height,
             "source_filename": rec["filename"], "source_file_id": rec["source_file_id"],
             "group_semantics": "filename_prefix_actual_animal_identity_unverified"}
        if rec["group"] not in TRAIN_GROUPS | TEST_GROUPS:
            raise ValueError("Unknown group")
        raw.append(r)
        if pixel_hash in seen:
            first = seen[pixel_hash]
            if any(r[k] != first[k] for k in ("region", "score", "group_id", "split")):
                raise ValueError("Same decoded image has conflicting region/score/group/split")
            members.append({"source_filename": r["source_filename"], "source_file_id": r["source_file_id"],
                            "sha256": byte_hash, "kept_sample_id": first["sample_id"]})
            continue
        r["sample_id"] = r["region"] + "_" + pixel_hash
        if source_kind == "hf_offline_raw":
            r["image_path"] = "media/" + r["sample_id"] + ".jpg"
            blobs[r["image_path"]] = rec["blob"]
        seen[pixel_hash] = r
        kept.append(r)
    counts = {s + "_raw": sum(r["split"] == s for r in raw) for s in ("train", "test")}
    counts.update({s + "_unique": sum(r["split"] == s for r in kept) for s in ("train", "test")})
    if strict and counts != EXPECTED:
        raise ValueError(f"Source differs from prior audit: {counts}; expected {EXPECTED}. Investigate, do not silently proceed.")
    raw_counts = {reg: dict(Counter(r["score"] for r in raw if r["region"] == reg)) for reg in REGIONS.values()}
    if strict and raw_counts != EXPECTED_REGION_COUNTS:
        raise ValueError(f"Source region/score counts differ from audited distribution: {raw_counts}")
    if not kept:
        raise ValueError("No images")
    out = new_output(output)
    for relative, blob in blobs.items():
        p = out / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    kept.sort(key=lambda r: (r["split"], r["region"], r["sample_id"]))
    write_csv(out / "manifest.csv", kept)
    write_csv(out / "duplicate_members.csv", members,
              ["source_filename", "source_file_id", "sha256", "kept_sample_id"])
    breakdown = Counter((r["split"], r["region"], r["score"], r["group_id"]) for r in kept)
    audit = {"source_kind": source_kind, "source_doi": "10.17632/t8rtzcgwxm.3",
             "hf_reference_revision": HF_REVISION, "counts": counts, "expected_counts_match": counts == EXPECTED,
             "raw_region_score_counts": raw_counts,
             "image_root": str(out.resolve() if blobs else Path(image_root).resolve()),
             "deduplication": "identical decoded RGB dimensions+pixels; conflicts fail; original files preserved",
             "train_groups": sorted(TRAIN_GROUPS), "test_groups": sorted(TEST_GROUPS),
             "group_identity_verified": False, "cross_split_exact_duplicates": 0,
             "near_duplicates_cleared": False,
             "excluded": ["Dataset-120", "balanced train/test views"],
             "breakdown": [{"split": s, "region": reg, "score": sc, "group_id": g, "n": n}
                           for (s, reg, sc, g), n in sorted(breakdown.items())]}
    write_json(out / "audit.json", audit)
    return audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--local-source", type=Path)
    source.add_argument("--hf-parquet-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.local_source:
        audit = prepare(local_records(args.local_source), args.out, args.local_source, "local_mendeley")
    else:
        audit = prepare(hf_records(args.hf_parquet_dir), args.out, args.out, "hf_offline_raw")
    print(audit["counts"])


if __name__ == "__main__":
    main()
