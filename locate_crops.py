"""Recover each Dataset-120 region Box by locating the dataset's own crop inside its full face.

The result is the rectangle the dataset authors cut out, not a human-verified anatomy annotation.
It is written with review_status=crop_match, which evaluate_fullface.py refuses to score as human GT.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from common import new_output, resolve_image, sha256, write_json, write_jsonl
from fullface_common import load_faces
from prepare_fullface import CROPS

SCALES = np.geomspace(0.5, 2, 17)  # Includes 1.0: a crop saved at the full image's own resolution.


def ncc(image, template):
    t = template - template.mean()
    ones = np.ones_like(t)
    s1 = fftconvolve(image, ones, mode="valid")
    variance = fftconvolve(image ** 2, ones, mode="valid") - s1 ** 2 / t.size
    energy = variance * (t ** 2).sum()
    return np.where(energy > 1e-6, fftconvolve(image, t[::-1, ::-1], mode="valid") / np.sqrt(np.maximum(energy, 1e-6)), 0)


def locate(face, crop, work=320):
    """Return (bbox_1000, correlation, crop scale) of the best match of crop inside face."""
    factor = min(1, work / max(face.size))
    small = face.convert("L").resize((round(face.width * factor), round(face.height * factor)), Image.Resampling.BILINEAR)
    image = np.asarray(small, dtype=np.float64)
    best = (-1, None, None)
    for scale in SCALES:
        w, h = round(crop.width * factor * scale), round(crop.height * factor * scale)
        if min(w, h) < 8 or w > small.width or h > small.height:
            continue
        template = np.asarray(crop.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float64)
        scores = ncc(image, template)
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        if scores[y, x] > best[0]:
            best = (float(scores[y, x]), (x, y, x + w, y + h), float(scale))
    if best[1] is None:
        return None, -1.0, None
    x1, y1, x2, y2 = best[1]
    box = {"x1": math.floor(1000 * x1 / small.width), "y1": math.floor(1000 * y1 / small.height),
           "x2": min(1000, math.ceil(1000 * x2 / small.width)), "y2": min(1000, math.ceil(1000 * y2 / small.height))}
    return box, best[0], best[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True, help="fullface_manifest.jsonl")
    p.add_argument("--images-root", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--min-score", type=float, default=0.8, help="Weaker matches stay unreviewed and are not trained on")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    faces = [f for f in load_faces(a.manifest) if f["split"] == a.split]
    rows, scores, rescaled = [], [], 0
    for face in faces:
        path = resolve_image(face, a.images_root)
        with Image.open(path) as im:
            image = im.convert("RGB")
        targets = []
        for t in face["targets"]:
            with Image.open(path.parent / CROPS[t["region"]]) as im:
                box, score, scale = locate(image, im.convert("RGB"))
            ok = score >= a.min_score
            scores.append(score)
            rescaled += ok and scale != 1
            targets.append({"region": t["region"], "review_status": "crop_match" if ok else "unreviewed",
                            "annotator_id": "locate_crops.py", "visible": True if ok else None,
                            "bbox_1000": box if ok else None, "match_score": score, "match_scale": scale, "notes": ""})
        rows.append({"sample_id": face["sample_id"], "image_sha256": face["sha256"], "targets": targets})
        print(face["image_path"], [round(t["match_score"], 3) for t in targets], flush=True)
    out = new_output(a.out)
    write_jsonl(out / "crop_boxes.jsonl", rows)
    summary = {"fullface_manifest_sha256": sha256(a.manifest), "split": a.split, "targets": len(scores),
               "accepted": sum(s >= a.min_score for s in scores), "min_score_threshold": a.min_score,
               "accepted_with_scale_other_than_1": int(rescaled),
               "match_score_min_median_max": [float(np.min(scores)), float(np.median(scores)), float(np.max(scores))],
               "meaning": "location of the dataset's own region crop; not a human-verified anatomy Box"}
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
