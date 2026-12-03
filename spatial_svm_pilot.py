"""Decompose the spatial DINO + linear SVM decision and describe its evidence with Qwen."""
import argparse
import base64
from collections import defaultdict
from html import escape
import io
from itertools import combinations
import json
import pickle
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import REGIONS, metrics, new_output, read_manifest, resolve_image, sha256, write_json, write_jsonl
from extract_dino import DinoEncoder, preprocess
from fullface_common import parse_object
from gpu_smoke import workspace_environment
from qwen_infer import QwenBackend

GRID = 4
SIZE = 224


def tiles_for_image(image):
    """Return input pixels, area weights and tile coordinates in the original image."""
    fitted = ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.BICUBIC)
    fw, fh = fitted.size
    left, top = (SIZE - fw) // 2, (SIZE - fh) // 2
    canvas = Image.new("RGB", (SIZE, SIZE))
    canvas.paste(fitted, (left, top))
    weights, boxes = [], []
    side = SIZE // GRID
    for y in range(0, SIZE, side):
        for x in range(0, SIZE, side):
            x1, y1 = max(x, left), max(y, top)
            x2, y2 = min(x + side, left + fw), min(y + side, top + fh)
            if x2 <= x1 or y2 <= y1:
                weights.append(0)
                boxes.append(None)
                continue
            weights.append((x2 - x1) * (y2 - y1))
            boxes.append([
                (x1 - left) / fw, (y1 - top) / fh, (x2 - left) / fw, (y2 - top) / fh
            ])
    weight = np.asarray(weights, dtype=np.float64)
    return preprocess(canvas), weight / weight.sum(), boxes


def pairwise_evidence(classifier, tokens, weights):
    """Each linear one-vs-one margin equals the sum of local terms plus the intercept."""
    scaler, svm = classifier.steps[0][1], classifier.steps[1][1]
    pooled = weights @ tokens
    standardized_tiles = scaler.transform(tokens.astype(np.float64))
    terms = (standardized_tiles @ svm.coef_.T) * weights[:, None]
    reconstructed = terms.sum(axis=0) + svm.intercept_
    actual = classifier.decision_function(pooled[None])[0]
    np.testing.assert_allclose(reconstructed, actual, atol=1e-8, rtol=1e-8)
    prediction = int(classifier.predict(pooled[None])[0])
    pairs = list(combinations(map(int, svm.classes_), 2))
    records = [{"classes": list(pair), "margin": float(actual[i]),
                "intercept": float(svm.intercept_[i]), "tile_terms": terms[:, i].tolist()}
               for i, pair in enumerate(pairs)]
    support = []
    for i, pair in enumerate(pairs):
        if prediction in pair:
            sign = 1 if prediction == pair[0] else -1
            support.append((sign * actual[i], i, sign))
    wins = [value for value in support if value[0] > 0]
    # Describe the winning comparison closest to its boundary.
    chosen = None
    if wins:
        margin, i, sign = min(wins)
        index = int(np.argmax(sign * terms[:, i]))
        contribution = float(sign * terms[index, i])
        if contribution > 0:
            chosen = {"tile": index, "against": int(next(c for c in pairs[i] if c != prediction)),
                      "signed_margin": float(margin), "signed_tile_contribution": contribution}
    return prediction, records, chosen, float(np.abs(reconstructed - actual).max())


def dataset(manifest, n_fit, n_dev):
    buckets = defaultdict(list)
    for row in read_manifest(manifest):
        if row["split"] == "train":
            buckets[row["group_id"], row["region"], row["score"]].append(row)
    rng = random.Random(42)
    train, dev = [], []
    for (group, _, _), rows in sorted(buckets.items()):
        rows = sorted(rows, key=lambda r: r["sample_id"])
        split, limit = (dev, n_dev) if group == "M5" else (train, n_fit)
        split.extend(rng.sample(rows, min(len(rows), limit)))
    return train, dev


def encode(encoder, rows, images_root):
    torch = encoder.torch
    result = {}
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        inputs = []
        for row in batch:
            with Image.open(resolve_image(row, images_root)) as im:
                inputs.append(tiles_for_image(im.convert("RGB")))
        image_tensor = torch.from_numpy(np.stack([x[0] for x in inputs])).to(encoder.device)
        with torch.inference_mode():
            patch = encoder.model.get_intermediate_layers(image_tensor, n=1)[0][:, 1:]
            if patch.shape[1:] != (784, 768):
                raise ValueError(f"Unexpected DINO feature shape {patch.shape}")
            grid = patch.transpose(1, 2).reshape(len(batch), 768, 28, 28)
            tiles = torch.nn.functional.avg_pool2d(grid, kernel_size=7).flatten(2).transpose(1, 2).cpu().numpy()
        for row, feature, (_, weights, boxes) in zip(batch, tiles, inputs):
            result[row["sample_id"]] = feature, weights, boxes
        if start == 0 or (start // 8 + 1) % 10 == 0:
            print(f"DINO: {start + len(batch)}/{len(rows)}", flush=True)
    return result


def pixel_box(box, image):
    return (int(np.floor(box[0] * image.width)), int(np.floor(box[1] * image.height)),
            int(np.ceil(box[2] * image.width)), int(np.ceil(box[3] * image.height)))


def describe(backend, image, record):
    evidence = record["evidence"]
    crop = image.crop(pixel_box(evidence["box_xyxy_normalized"], image))
    instruction = (
        f"対象部位は {record['region']}。入力画像は全体のうち、分類器が根拠として出力した領域のみです。"
        f"固定SVM予測は{record['predicted_score']}。クラス{evidence['against']}と比較したとき、"
        f"この領域の寄与は予測クラス側に{evidence['signed_tile_contribution']:+.4f}です。"
        "これは確率ではありません。再判定や座標の変更はせず、"
        "見える特徴だけを短い日本語で記述してください。特徴が読み取れなければその旨を書いてください。"
        "寄与の数値から解剖学的な理由を推測しないでください。"
        'JSONのみ {"observation":"画像で確認できる所見","limitations":"判断の限界"}'
    )
    return backend.generate(crop, instruction)


def render(out, cases):
    blocks = []
    for record, image in cases:
        image = image.copy()
        image.thumbnail((490, 380), Image.Resampling.LANCZOS)
        e = record["evidence"]
        box = pixel_box(e["box_xyxy_normalized"], image)
        ImageDraw.Draw(image).rectangle(box, outline="#1a9c60", width=4)
        b = io.BytesIO()
        image.save(b, "JPEG", quality=82)
        encoded = base64.b64encode(b.getvalue()).decode()
        label = {"ears": "耳", "eyes": "眼", "mouth_nostrils": "口鼻部"}[record["region"]]
        text = record.get("observation", record.get("explanation_error", ""))
        limitation = record.get("limitations", "")
        blocks.append(f'<article><h2>{label} · 予測 {record["predicted_score"]}／ラベル {record["true_score"]}</h2>'
                      f'<img width="{image.width}" height="{image.height}" alt="根拠候補の座標" src="data:image/jpeg;base64,{encoded}">'
                      f'<p>クラス{e["against"]}との比較で、緑枠の寄与 {e["signed_tile_contribution"]:+.3f}</p>'
                      f'<p>{escape(text)}</p><p>{escape(limitation)}</p></article>')
    (out / "review.html").write_text(
        '<!doctype html><html lang="ja"><meta charset="utf-8"><title>DINO＋SVMの領域別寄与</title>'
        '<style>body{font:16px system-ui;margin:2rem;background:#f4f7f6;color:#19322b}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}'
        'article{background:white;padding:1rem}img{max-width:100%;height:auto}</style>'
        '<h1>DINO＋SVMの領域別寄与</h1><p>M5の開発例。緑枠は分類器の寄与から選んだ領域。'
        '画像上の所見はQwenが記述。寄与の数値は確率ではありません。</p><main>'
        + "".join(blocks) + "</main></html>", encoding="utf-8")


def main():
    root = Path("/workspace")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=root / "JREP/lencioni_regions/data/server_prepared/manifest.csv")
    p.add_argument("--images-root", type=Path, default=root / "datasets/lencioni_mendeley")
    p.add_argument("--dino-repo", type=Path, default=root / "models/dino")
    p.add_argument("--checkpoint", type=Path, default=root / "models/dino_vitbase8_pretrain.pth")
    p.add_argument("--qwen", type=Path, default=root / "models/Qwen3-VL-4B-Instruct")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit-per-bucket", type=int, default=8)
    p.add_argument("--dev-per-bucket", type=int, default=6)
    p.add_argument("--explain-per-region", type=int, default=2)
    a = p.parse_args()
    if not a.out.resolve().is_relative_to(root) or a.out.resolve() == root:
        p.error("--out must be a new subdirectory of /workspace")
    if min(a.fit_per_bucket, a.dev_per_bucket) < 1 or a.explain_per_region < 0:
        p.error("Sample limits must be positive; --explain-per-region can be zero")
    workspace_environment(root)
    train, dev = dataset(a.manifest, a.fit_per_bucket, a.dev_per_bucket)
    out = new_output(a.out)
    encoder = DinoEncoder(a.dino_repo, a.checkpoint)
    features = encode(encoder, train + dev, a.images_root)
    records = []
    score_report = {}
    classifiers = {}
    for region in REGIONS.values():
        fit_rows = [r for r in train if r["region"] == region]
        labels = [r["score"] for r in fit_rows]
        if set(labels) != {0, 1, 2}:
            raise ValueError(f"Training subset lacks a class for {region}")
        X = np.stack([features[r["sample_id"]][1] @ features[r["sample_id"]][0] for r in fit_rows])
        classifier = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0, class_weight="balanced",
                                                        decision_function_shape="ovo")).fit(X, labels)
        classifiers[region] = classifier
        subset = []
        for row in (r for r in dev if r["region"] == region):
            tokens, weights, boxes = features[row["sample_id"]]
            score, margins, evidence, error = pairwise_evidence(classifier, tokens, weights)
            if evidence:
                evidence["box_xyxy_normalized"] = boxes[evidence["tile"]]
            subset.append({"sample_id": row["sample_id"], "region": region, "group_id": row["group_id"],
                           "true_score": row["score"], "predicted_score": score, "pairwise_margins": margins,
                           "reconstruction_error": error, "tiles_xyxy_normalized": boxes, "tile_weights": weights.tolist(),
                           "evidence": evidence})
        score_report[region] = metrics([r["true_score"] for r in subset], [r["predicted_score"] for r in subset])
        records.extend(subset)
    write_jsonl(out / "decisions.jsonl", records)
    with (out / "spatial_classifiers.pkl").open("wb") as f:
        pickle.dump({"classifiers": classifiers, "grid": GRID, "size": SIZE,
                     "manifest_sha256": sha256(a.manifest), "dino_sha256": encoder.checkpoint_sha256}, f)
    summary = {"train_count": len(train), "dev_count": len(dev), "dev_group": "M5", "fixed_C": 1.0,
               "train_ids": [r["sample_id"] for r in train], "manifest_sha256": sha256(a.manifest),
               "dino_sha256": encoder.checkpoint_sha256,
               "verified_pairwise_margins": sum(len(r["pairwise_margins"]) for r in records),
               "max_margin_reconstruction_error": max(r["reconstruction_error"] for r in records),
               "metrics": score_report, "explanations_attempted": 0, "explanations_valid_json": 0}
    write_json(out / "summary.json", summary)
    cases = []
    if a.explain_per_region:
        backend = QwenBackend(a.qwen, max_new_tokens=384)
        summary["qwen"] = backend.provenance
        rows_by_id = {r["sample_id"]: r for r in dev}
        for region in REGIONS.values():
            eligible = sorted((r for r in records if r["region"] == region and r["evidence"]),
                              key=lambda r: r["sample_id"])
            for record in eligible[:a.explain_per_region]:
                row = rows_by_id[record["sample_id"]]
                with Image.open(resolve_image(row, a.images_root)) as im:
                    image = im.convert("RGB")
                record = record.copy()
                try:
                    record["raw_response"] = describe(backend, image, record)
                    answer = parse_object(record["raw_response"])
                    for k in ("observation", "limitations"):
                        if not isinstance(answer.get(k), str) or not answer[k].strip():
                            raise ValueError(f"Missing {k}")
                    record.update({k: answer[k] for k in ("observation", "limitations")})
                except Exception as exc:
                    record["explanation_error"] = f"{type(exc).__name__}: {exc}"
                cases.append((record, image))
                print("Qwen:", region, "ok" if "observation" in record else record["explanation_error"], flush=True)
    write_jsonl(out / "explanations.jsonl", [r for r, _ in cases])
    render(out, cases)
    summary["explanations_attempted"] = len(cases)
    summary["explanations_valid_json"] = sum("observation" in r for r, _ in cases)
    write_json(out / "summary.json", summary)
    print("Completed:", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
