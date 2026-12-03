"""CPU pHash screening across M-prefix train/test groups, not animal identification."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from common import REGIONS, new_output, read_manifest, resolve_image, sha256, write_csv, write_json


def phash(image):
    a = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    c = dctn(a, norm="ortho")[:8, :8].flatten()
    bits = c > np.median(c[1:])
    bits[0] = False
    return sum(int(b) << i for i, b in enumerate(bits))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--max-distance", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not 0 <= a.max_distance <= 63:
        raise ValueError("Distance must be 0..63")
    rows = read_manifest(a.manifest)
    hashes = {}
    for r in rows:
        p = resolve_image(r, a.images_root)
        with Image.open(p) as im:
            hashes[r["sample_id"]] = (phash(im), phash(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
    candidates = []
    for region in REGIONS.values():
        train = [r for r in rows if r["region"] == region and r["split"] == "train"]
        test = [r for r in rows if r["region"] == region and r["split"] == "test"]
        for tr in train:
            for te in test:
                for orientation in (0, 1):
                    distance = (hashes[tr["sample_id"]][0] ^ hashes[te["sample_id"]][orientation]).bit_count()
                    if distance <= a.max_distance:
                        candidates.append({"region": region, "train_sample_id": tr["sample_id"],
                                           "test_sample_id": te["sample_id"], "train_image_path": tr["image_path"],
                                           "test_image_path": te["image_path"], "distance": distance,
                                           "test_mirrored": bool(orientation), "same_frame_verified": "",
                                           "same_animal_verified": "", "review_notes": ""})
    out = new_output(a.out)
    write_csv(out / "candidates.csv", sorted(candidates, key=lambda r: (r["distance"], r["region"])),
              ["region", "train_sample_id", "test_sample_id", "train_image_path", "test_image_path", "distance",
               "test_mirrored", "same_frame_verified", "same_animal_verified", "review_notes"])
    write_json(out / "audit.json", {"manifest_sha256": sha256(a.manifest), "max_distance": a.max_distance,
                                    "candidate_pairs_with_orientation": len(candidates),
                                    "group_identity_verified": False,
                                    "note": "pHash is a screening heuristic; low contrast can produce false positives. Does not clear all near duplicates or establish animal IDs."})


if __name__ == "__main__":
    main()
