"""No downloaded models. Protocol, geometric evaluation and leak guard tests."""
import json

import pytest
from PIL import Image

from boxes import iou, pixel_box, validate_box
from common import write_jsonl, sha256
from evaluate_fullface import evaluate_fullface, load_annotations, localization_metrics
from fullface_common import grounding_prompt, parse_grounded
from ground_fullface import grounded_record

BOX = {"x1": 100, "y1": 200, "x2": 400, "y2": 600}


def face_fixture(tmp_path):
    face = {"sample_id": "face_test", "sha256": "test_sha", "pixel_sha256": "test_pixel", "image_path": "test.png",
            "group_id": "M1", "split": "train", "width": 50, "height": 50,
            "targets": [{"region": r, "true_score": 1, "source_region_sample_id": r} for r in ["ears", "eyes", "mouth_nostrils"]]}
    manifest = tmp_path / "faces.jsonl"
    write_jsonl(manifest, [face])
    return face, manifest


class FakeQwen:
    def generate(self, image, text):
        region = next(r for r in ["ears", "eyes", "mouth_nostrils"] if f"対象部位: {r}。" in text)
        obj = {"region": region, "bbox_1000": BOX, "visibility": "visible"}
        if "分類や痛みの判定をせず" not in text:
            obj.update(predicted_score=1, evidence=[{"finding": "TEST only", "bbox_1000": BOX, "relation": "uncertain"}],
                       explanation="TEST explanation", limitations="TEST only")
        return json.dumps(obj)


class FakeClassifier:
    def predict(self, image, region):
        assert image.size[0] > 0 and image.size[1] > 0
        return 1


def test_box_iou_and_no_clamping_of_invalid_model_boxes():
    assert iou(BOX, BOX) == 1
    assert iou(BOX, {"x1": 500, "y1": 700, "x2": 700, "y2": 900}) == 0
    assert pixel_box(BOX, (100, 200)) == (10, 40, 40, 120)
    for bad in [dict(BOX, x1=-1), dict(BOX, x1=True), dict(BOX, x2=100), dict(BOX, y2=1001)]:
        with pytest.raises(ValueError):
            validate_box(bad)


def test_both_baselines_use_same_full_image_and_evaluate_separate_boxes(tmp_path):
    face, manifest = face_fixture(tmp_path)
    img = Image.new("RGB", (50, 50))
    for model in ["A", "B"]:
        rows = [grounded_record(face, t, img, sha256(manifest), model, FakeQwen(), FakeClassifier()) for t in face["targets"]]
        assert all(r["status"] == "ok" and r["predicted_score"] == 1 for r in rows)
        assert all(r["model_calls"] == (2 if model == "A" else 1) for r in rows)
        assert all(r["visual_correctness"] is None for r in rows)
        write_jsonl(tmp_path / f"{model}.jsonl", rows)
    report = evaluate_fullface(manifest, [tmp_path / "A.jsonl", tmp_path / "B.jsonl"], tmp_path / "eval")
    assert not report["human_ground_truth_available"]
    assert report["models"]["B"]["regions"]["ears"]["anatomical_localization"]["mean_iou_visible_including_misses"] is None


def test_human_gt_is_required_and_missed_boxes_count_as_zero_iou(tmp_path):
    face, manifest = face_fixture(tmp_path)
    annotation = [{"sample_id": face["sample_id"], "image_sha256": face["sha256"], "targets": [
        {"region": "ears", "review_status": "human_verified", "annotator_id": "rater_1", "visible": True, "bbox_1000": BOX}]}]
    path = tmp_path / "annotations.jsonl"
    write_jsonl(path, annotation)
    anns = load_annotations(path, [face])
    result = localization_metrics([{"sample_id": face["sample_id"], "region": "ears", "bbox_1000": None}], anns)
    assert result["mean_iou_visible_including_misses"] == 0
    assert result["missing_boxes_on_visible_targets"] == 1
    annotation[0]["targets"][0]["review_status"] = "model_generated"
    write_jsonl(path, annotation)
    with pytest.raises(ValueError, match="human_verified"):
        load_annotations(path, [face])


def test_no_label_or_source_metadata_in_fullface_prompt():
    text = grounding_prompt("eyes")
    for forbidden in ["true_score", "M1_B", "source_filename", "source_frame_folder", "test_sha"]:
        assert forbidden not in text


def test_a_explanation_cannot_change_actual_classifier_crop():
    raw = FakeQwen().generate(Image.new("RGB", (5, 5)), grounding_prompt("eyes"))
    with pytest.raises(ValueError, match="box actually used"):
        parse_grounded(raw, "eyes", 1, dict(BOX, x1=101))


def test_invalid_explanation_does_not_erase_valid_anatomy_or_score(tmp_path):
    face, _ = face_fixture(tmp_path)
    class BadEvidence(FakeQwen):
        def generate(self, image, text):
            obj = json.loads(super().generate(image, text))
            obj["evidence"] = "not an array"
            return json.dumps(obj)
    r = grounded_record(face, face["targets"][0], Image.new("RGB", (50, 50)), "digest", "B", BadEvidence())
    assert r["status"] == "error"
    assert r["predicted_score"] == 1
    assert r["bbox_1000"] == BOX


def test_gpu_probe_import_does_not_require_classification_packages():
    import subprocess
    import sys
    from pathlib import Path
    code = '''import builtins
original = builtins.__import__
def checked(name, *args, **kwargs):
    if name == "sklearn" or name.startswith("sklearn."):
        raise ModuleNotFoundError("Classification packages intentionally unavailable")
    return original(name, *args, **kwargs)
builtins.__import__ = checked
import gpu_smoke
'''
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_model_setup_requires_explicit_download_authorization():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-B", str(root / "prepare_models.py")],
                       capture_output=True, text=True)
    assert r.returncode == 2
    assert "--allow-download" in r.stderr


def test_not_assessable_zero_is_not_counted_as_a_correct_negative(tmp_path):
    face, _ = face_fixture(tmp_path)
    class UnassessableZero:
        def generate(self, image, text):
            return json.dumps({"region": "ears", "visibility": "not_assessable", "bbox_1000": None,
                               "predicted_score": 0, "evidence": [], "explanation": "Cannot see",
                               "limitations": "Occluded"})
    raw = UnassessableZero().generate(None, None)
    with pytest.raises(ValueError, match="null score"):
        parse_grounded(raw, "ears")
    r = grounded_record(face, face["targets"][0], Image.new("RGB", (50, 50)), "digest", "B", UnassessableZero())
    assert r["status"] == "error" and r["predicted_score"] is None
    assert r["raw_responses"]["joint"] == raw
    valid = json.loads(raw)
    valid["predicted_score"] = None
    assert parse_grounded(json.dumps(valid), "ears")["predicted_score"] is None


def test_all_failed_targets_still_produce_an_evaluation():
    from common import metrics
    m = metrics([0, 1, 2], [None, None, None])
    assert m["coverage"] == 0 and m["accuracy"] == 0 and m["macro_f1"] == 0
    assert m["confusion_matrix"] == [[0, 0, 0]] * 3
    assert m["invalid_by_true_class"] == {"0": 1, "1": 1, "2": 1}
    assert m["mae_valid_only"] is None and m["mae_worst_case_invalid"] == 2
