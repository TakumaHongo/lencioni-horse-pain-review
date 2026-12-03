"""CPU integration/guard tests. Synthetic features and fake responses are NOT model results."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from common import (image_hashes, load_features, metrics, read_manifest, resolve_image,
                    sha256, write_csv, write_jsonl)
from evaluate import evaluate
from extract_dino import preprocess
from prepare_data import local_records, parse_name, prepare
from predict_svm import predict
from qwen_infer import classifier_lookup, generate_record, parse_response, prompt, select_rows
from train_svm import train


def blob(color):
    b = io.BytesIO()
    Image.new("RGB", (40, 60), color).save(b, format="PNG")
    return b.getvalue()


def fixture_data(tmp_path):
    records = []
    i = 0
    for group in range(1, 8):
        for code in "ABC":
            for score in range(3):
                i += 1
                records.append({"filename": f"M{group}_{code}{score} (1).jpg", "group": f"M{group}",
                                "code": code, "score": score, "path": f"{i}.png",
                                "source_file_id": "", "blob": blob((i * 3 % 256, i * 5 % 256, i * 7 % 256))})
    source = tmp_path / "source"
    source.mkdir()
    for r in records:
        (source / r["path"]).write_bytes(r["blob"])
    out = tmp_path / "prepared"
    prepare(records, out, source, "synthetic_TEST_FIXTURE", strict=False)
    return out / "manifest.csv", source, records


def features(path, manifest, split, seed=42):
    rows = [r for r in read_manifest(manifest) if r["split"] == split]
    # Synthetic, deliberately easy classification fixture. Never reported as DINO performance.
    x = np.random.default_rng(seed).normal(0, .01, (len(rows), 768)).astype("float32")
    for i, r in enumerate(rows):
        x[i, r["score"]] += 10
    np.savez_compressed(path, features=x, sample_ids=np.asarray([r["sample_id"] for r in rows]),
                        manifest_sha256=np.asarray(sha256(manifest)), split=np.asarray(split),
                        provenance=np.asarray(json.dumps({"extractor": "dino_vitb8", "TEST_FIXTURE_ONLY": True})))


class FakeBackend:
    def __init__(self, score):
        self.score = score

    def generate(self, image, text):
        assert image.mode == "RGB"
        region = next(r for r in ["mouth_nostrils", "ears", "eyes"] if f"対象部位: {r}。" in text)
        return json.dumps({"region": region, "predicted_score": self.score, "observations": [],
                           "explanation": "TEST FIXTURE: visual correctness unassessed",
                           "limitations": "TEST FIXTURE ONLY", "evidence_status": "uncertain"})


def test_nested_svm_and_both_inference_contracts(tmp_path):
    manifest, source, _ = fixture_data(tmp_path)
    tr, te = tmp_path / "train.npz", tmp_path / "test.npz"
    features(tr, manifest, "train")
    features(te, manifest, "test")
    train(manifest, tr, tmp_path / "svm", [{"kernel": "linear", "C": 1.0}])
    assert not json.loads((tmp_path / "svm/run.json").read_text())["test_evaluated"]
    predict(manifest, te, tmp_path / "svm/classifiers.pkl", tmp_path / "test_predictions")
    rows = select_rows(read_manifest(manifest), "train", 1)
    fixed = classifier_lookup(tmp_path / "svm/development_predictions.jsonl", rows, sha256(manifest))
    arows, brows = [], []
    for row in rows:
        path = resolve_image(row, source)
        # Fixed fake score avoids interpreting source labels as model output.
        brows.append(generate_record(row, path, sha256(manifest), "B", FakeBackend(1)))
        score = fixed[row["sample_id"]]["predicted_score"]
        arows.append(generate_record(row, path, sha256(manifest), "A", FakeBackend(score), score))
    assert all(r["status"] == "ok" for r in arows + brows)
    write_jsonl(tmp_path / "a.jsonl", arows)
    write_jsonl(tmp_path / "b.jsonl", brows)
    report = evaluate(manifest, [tmp_path / "a.jsonl", tmp_path / "b.jsonl"], tmp_path / "comparison")
    assert report["matched_samples"] == 3
    assert (tmp_path / "comparison/human_review.csv").exists()
    assert all(r["visual_correctness"] is None and r["hallucination"] is None for r in arows + brows)


def test_duplicate_and_conflict_detection(tmp_path):
    _, source, records = fixture_data(tmp_path)
    same = dict(records[0], filename="M1_A0 (2).jpg")
    result = prepare([records[0], same], tmp_path / "dedup", source, "fixture", strict=False)
    assert result["counts"]["train_unique"] == 1
    conflicting = dict(same, group="M6")
    with pytest.raises(ValueError, match="conflicting"):
        prepare([records[0], conflicting], tmp_path / "bad", source, "fixture", strict=False)
    assert not (tmp_path / "bad").exists()


def test_schema_rejects_bad_score_changed_fixed_and_wrong_region():
    raw = FakeBackend(1).generate(Image.new("RGB", (2, 2)), prompt("ears"))
    assert parse_response(raw, "ears")["predicted_score"] == 1
    for replacement in [True, 3, "1"]:
        obj = json.loads(raw)
        obj["predicted_score"] = replacement
        with pytest.raises(ValueError):
            parse_response(json.dumps(obj), "ears")
    with pytest.raises(ValueError, match="fixed"):
        parse_response(raw, "ears", fixed_score=0)
    with pytest.raises(ValueError, match="region"):
        parse_response(raw, "eyes")


def test_no_target_or_source_metadata_in_prompt():
    for region in ("ears", "eyes", "mouth_nostrils"):
        text = prompt(region)
        for forbidden in ["true_score", "source_filename", "M1_", "group_id", "image_path"]:
            assert forbidden not in text


def test_invalid_prediction_not_silently_excluded():
    m = metrics([0, 1, 2], [0, None, 2])
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["coverage"] == pytest.approx(2 / 3)
    assert m["invalid_by_true_class"]["1"] == 1
    assert m["mae_valid_only"] == 0
    assert m["mae_worst_case_invalid"] == pytest.approx(2 / 3)


def test_feature_split_mismatch_and_changed_images_fail(tmp_path):
    manifest, source, _ = fixture_data(tmp_path)
    features(tmp_path / "test.npz", manifest, "test")
    with pytest.raises(ValueError, match="split"):
        load_features(tmp_path / "test.npz", manifest, "train")
    row = read_manifest(manifest)[0]
    p = source / row["image_path"]
    p.write_bytes(blob((0, 0, 0)))
    with pytest.raises(ValueError, match="changed"):
        resolve_image(row, source)


def test_incomplete_comparisons_fail(tmp_path):
    manifest, source, _ = fixture_data(tmp_path)
    rows = select_rows(read_manifest(manifest), "train", 1)
    preds = [generate_record(r, resolve_image(r, source), sha256(manifest), "B", FakeBackend(1)) for r in rows]
    write_jsonl(tmp_path / "b.jsonl", preds)
    write_jsonl(tmp_path / "a.jsonl", [{**p, "model": "A"} for p in preds[:-1]])
    with pytest.raises(ValueError, match="Different sample"):
        evaluate(manifest, [tmp_path / "a.jsonl", tmp_path / "b.jsonl"], tmp_path / "bad")


def test_preprocessing_preserves_haf_geometry():
    x = preprocess(Image.new("RGB", (100, 200), (255, 255, 255)))
    assert x.shape == (3, 224, 224)
    assert x.dtype == np.float32
    assert x[0, 100, 0] == pytest.approx(-.485 / .229)
    assert x[0, 100, 112] == pytest.approx((1 - .485) / .229)


def test_source_filename_and_folder_validation(tmp_path):
    assert parse_name("M3_A1(13).jpg") == ("M3", "A", 1)
    with pytest.raises(ValueError):
        parse_name("A1.mp4-frame.jpg")
    p = tmp_path / "Ears/Ears no pain"
    p.mkdir(parents=True)
    (p / "M1_A2 (1).jpg").write_bytes(blob((1, 2, 3)))
    with pytest.raises(ValueError, match="conflict"):
        list(local_records(tmp_path))


def test_model_selection_does_not_depend_on_test_labels(tmp_path):
    manifest, _, _ = fixture_data(tmp_path)
    first_features = tmp_path / "features1.npz"
    features(first_features, manifest, "train")
    candidates = [{"kernel": "linear", "C": c} for c in [.1, 1.0]]
    first = train(manifest, first_features, tmp_path / "first", candidates)
    changed = read_manifest(manifest)
    for r in changed:
        if r["split"] == "test":
            r["score"] = (r["score"] + 1) % 3
    second_manifest = tmp_path / "changed_test_labels.csv"
    write_csv(second_manifest, changed)
    second_features = tmp_path / "features2.npz"
    features(second_features, second_manifest, "train")
    second = train(second_manifest, second_features, tmp_path / "second", candidates)
    assert first == second


def test_a_invalid_explanation_keeps_svm_classification(tmp_path):
    manifest, source, _ = fixture_data(tmp_path)
    row = select_rows(read_manifest(manifest), "train", 1)[0]
    p = generate_record(row, resolve_image(row, source), sha256(manifest), "A", FakeBackend(2), fixed_score=0)
    assert p["status"] == "error"
    assert p["predicted_score"] == 0
    assert p["raw_response"]
    assert p["schema_score_consistent"] is False


def test_offline_hf_raw_input_and_materialization(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from prepare_data import hf_records
    directory = tmp_path / "parquet"
    directory.mkdir()
    for group, split, color in [(1, "train_raw", (2, 4, 6)), (6, "test_raw", (3, 5, 7))]:
        b = blob(color)
        r = {"source_filename": f"M{group}_B1 (1).jpg", "horse_id": f"M{group}", "face_region": "eyes",
             "face_region_code": "B", "pain_score": 1, "image": {"bytes": b, "path": None},
             "source_sha256": image_hashes(b)[0], "source_file_id": str(group)}
        pq.write_table(pa.Table.from_pylist([r]), directory / (split + "-00000-of-00001.parquet"))
    # A balanced split must not enter hf_records.
    (directory / "train-00000-of-00001.parquet").write_bytes(b"NOT_A_RAW_FILE")
    output = tmp_path / "hf_prepared"
    result = prepare(hf_records(directory), output, output, "hf_offline_raw", strict=False)
    assert result["counts"]["train_raw"] == result["counts"]["test_raw"] == 1
    rows = read_manifest(output / "manifest.csv")
    assert len(rows) == 2
    assert all(resolve_image(r, output).is_file() for r in rows)
