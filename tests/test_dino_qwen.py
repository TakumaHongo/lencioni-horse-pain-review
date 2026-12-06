"""End-to-end DINO + Qwen training on tiny random models. Checks wiring, not accuracy."""
import io
import json

import numpy as np
import pytest
from PIL import Image

from boxes import iou
from locate_crops import locate

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import train_dino_qwen as tdq  # noqa: E402

BOX = {"x1": 100, "y1": 200, "x2": 400, "y2": 600}
FACE = {"sample_id": "face_test", "sha256": "test_sha", "image_path": "Dataset-120/Present pain/A2/Foto.jpg.jpg",
        "group_id": "M1", "split": "train",
        "targets": [{"region": r, "true_score": s} for r, s in [("ears", 2), ("eyes", 0), ("mouth_nostrils", 1)]]}
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% for c in m['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }}{% endif %}"
    "{% endfor %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


class FakeDino(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = torch.nn.Conv2d(3, 768, 8, 8)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(768, 768) for _ in range(2)])

    def get_intermediate_layers(self, x, n=1):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([x[:, :1], x], dim=1)
        for block in self.blocks:
            x = x + block(x)
        return [x]


def tiny_model(**options):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen3VLConfig,
                              Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLVideoProcessor)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
               "<|image_pad|>", "<|video_pad|>", tdq.SLOT]
    tokenizer = Qwen2TokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=special)
    ids = {t: tokenizer.convert_tokens_to_ids(t) for t in special}
    processor = Qwen3VLProcessor(Qwen2VLImageProcessor(patch_size=16, merge_size=2, min_pixels=64 * 64, max_pixels=96 * 96),
                                 tokenizer, Qwen3VLVideoProcessor(), chat_template=TEMPLATE)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, pad_token_id=ids["<|endoftext|>"],
                         eos_token_id=ids["<|im_end|>"],
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=16,
                           out_hidden_size=64, num_position_embeddings=64, deepstack_visual_indexes=[0]),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"], vision_end_token_id=ids["<|vision_end|>"])
    torch.manual_seed(0)
    qwen = Qwen3VLForConditionalGeneration(config)
    qwen.generation_config.eos_token_id = ids["<|im_end|>"]
    qwen.generation_config.pad_token_id = ids["<|endoftext|>"]
    return tdq.DinoQwen(FakeDino(), qwen, processor, **options)


def example():
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (120, 90, 3), dtype=np.uint8))
    boxes = {("face_test", region): BOX for region in tdq.REGIONS.values()}
    boxes["face_test", "mouth_nostrils"] = None
    return image, torch.from_numpy(tdq.preprocess(image)[None]), tdq.target_answer(FACE, boxes)


def test_target_holds_pain_level_boxes_and_explanation_and_round_trips():
    _, _, answer = example()
    assert answer["pain_level"] == 2 and [r["score"] for r in answer["regions"]] == [2, 0, 1]
    assert answer["regions"][0]["bbox_1000"] == [100, 200, 400, 600] and answer["regions"][2]["bbox_1000"] is None
    assert "耳" in answer["explanation"] and "明らか" in answer["explanation"]
    parsed = tdq.parse_answer(json.dumps(answer, ensure_ascii=False))
    assert parsed["regions"][0]["bbox_1000"] == BOX and parsed["pain_level"] == 2
    for bad in [dict(answer, pain_level=3), dict(answer, explanation=""), dict(answer, regions=answer["regions"][:2])]:
        with pytest.raises(ValueError):
            tdq.parse_answer(json.dumps(bad))


def test_boxes_come_only_from_reviewed_or_crop_matched_targets(tmp_path):
    def target(region, status, box=BOX):
        return {"region": region, "review_status": status, "visible": box is not None, "bbox_1000": box}
    row = {"sample_id": "face_test", "image_sha256": "test_sha", "targets": [
        target("ears", "crop_match"), target("eyes", "human_verified", None),
        {"region": "mouth_nostrils", "review_status": "unreviewed", "visible": None, "bbox_1000": None}]}
    path = tmp_path / "boxes.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert tdq.load_boxes(path, [FACE]) == {("face_test", "ears"): BOX, ("face_test", "eyes"): None}
    path.write_text(json.dumps(dict(row, image_sha256="other")) + "\n")
    with pytest.raises(ValueError):
        tdq.load_boxes(path, [FACE])


def test_one_loss_sends_gradients_to_lora_projector_and_dino():
    model = tiny_model()
    image, pixels, answer = example()
    loss = model.loss(image, pixels, answer)
    loss.backward()
    for name, params in model.trainable_groups().items():
        assert params and max(p.grad.norm().item() for p in params) > 0, name
    assert all(p.grad is None for p in model.dino.blocks[0].parameters())
    # The DINO tokens reach the language model: another image changes the loss of the same text.
    with torch.no_grad():
        assert not torch.isclose(loss, model.loss(image, torch.zeros_like(pixels), answer))
    assert isinstance(model.generate(image, pixels, 5), str)
    assert isinstance(tiny_model(no_qwen_vision=True).generate(image, pixels, 5), str)


def test_training_reproduces_the_supervised_answer():
    """Overfit one face with everything trainable: the generated answer must equal the target."""
    model = tiny_model(grid=2)
    model.requires_grad_(True)
    image, pixels, answer = example()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        loss = model.loss(image, pixels, answer)
        loss.backward()
        optimizer.step()
        if loss.item() < 0.01:
            break
    predicted = tdq.parse_answer(model.generate(image, pixels, 700))
    assert predicted["pain_level"] == 2 and predicted["explanation"] == answer["explanation"]
    assert predicted["regions"][0] == {"region": "ears", "score": 2, "bbox_1000": BOX}


def test_llm_only_trains_qwen_alone_and_ignores_dino():
    model = tiny_model(method="llm_only")
    image, pixels, answer = example()
    assert set(model.trainable_groups()) == {"qwen_lora"}
    loss = model.loss(image, pixels, answer)
    loss.backward()
    assert max(p.grad.norm().item() for p in model.trainable_groups()["qwen_lora"]) > 0
    assert tdq.SLOT not in model.processor.decode(model.inputs(image)[0]["input_ids"][0])
    with torch.no_grad():
        assert torch.equal(loss, model.loss(image, torch.zeros_like(pixels), answer))
    assert isinstance(model.generate(image, pixels, 5), str)


def test_dino_then_llm_trains_dino_alone_and_qwen_only_adds_the_explanation():
    model = tiny_model(method="dino_then_llm", grid=2)
    image, pixels, answer = example()
    groups = model.trainable_groups()
    assert set(groups) == {"dino_head", "dino_last_block"}
    assert not any(p.requires_grad for p in model.qwen.parameters())
    optimizer = torch.optim.Adam([p for params in groups.values() for p in params], lr=1e-4)
    for _ in range(300):
        optimizer.zero_grad()
        loss = model.loss(image, pixels, answer)
        loss.backward()
        optimizer.step()
    produced = json.loads(model.generate(image, pixels, 5))
    assert isinstance(produced.pop("explanation"), str) and produced == model.dino_result(pixels)
    assert produced["pain_level"] == 2 and [r["score"] for r in produced["regions"]] == [2, 0, 1]
    for got, expected in zip(produced["regions"][0]["bbox_1000"], [100, 200, 400, 600]):
        assert abs(got - expected) <= 30
    # A region without a Box target still gets a valid Box in the answer.
    tdq.validate_box(dict(zip(("x1", "y1", "x2", "y2"), produced["regions"][2]["bbox_1000"])))


def test_crop_location_recovers_the_source_rectangle():
    rng = np.random.default_rng(1)
    coarse = Image.fromarray(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8))
    face = coarse.resize((640, 480), Image.Resampling.BICUBIC)
    true = {"x1": 250, "y1": 500, "x2": 500, "y2": 750}
    crop = face.crop((160, 240, 320, 360))
    buffer = io.BytesIO()
    crop.save(buffer, "JPEG", quality=80)
    box, score, scale = locate(face, Image.open(buffer))
    assert score > 0.95 and scale == 1 and iou(box, true) > 0.9
    box, score, _ = locate(face, crop.resize((240, 180)))
    assert score > 0.9 and iou(box, true) > 0.8


@pytest.mark.parametrize("method,trained", [
    ("end_to_end", {"projector", "dino_last_block", "qwen_lora"}),
    ("dino_then_llm", {"dino_head", "dino_last_block"}), ("llm_only", {"qwen_lora"})])
def test_full_training_run_on_a_synthetic_dataset(tmp_path, monkeypatch, method, trained):
    import argparse
    import hashlib
    from types import SimpleNamespace
    rng = np.random.default_rng(2)
    faces, rows = [], []
    for i, (group, folder) in enumerate([("M1", "No pain"), ("M2", "Present pain"), ("M5", "Moderate pain")]):
        path = tmp_path / "images" / "Dataset-120" / folder / f"A{i}" / "Foto.jpg.jpg"
        path.parent.mkdir(parents=True)
        Image.fromarray(rng.integers(0, 255, (100, 80, 3), dtype=np.uint8)).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        faces.append({"sample_id": f"face_{i}", "sha256": digest, "pixel_sha256": f"pixel_{i}", "group_id": group,
                      "split": "train", "image_path": str(path.relative_to(tmp_path / "images")),
                      "targets": [{"region": r, "true_score": i % 3} for r in tdq.REGIONS.values()]})
        rows.append({"sample_id": f"face_{i}", "image_sha256": digest, "targets": [
            {"region": r, "review_status": "crop_match", "visible": True, "bbox_1000": BOX} for r in tdq.REGIONS.values()]})
    tdq.write_jsonl(tmp_path / "faces.jsonl", faces)
    tdq.write_jsonl(tmp_path / "boxes.jsonl", rows)
    model = tiny_model()
    model.qwen.save_pretrained(tmp_path / "qwen")
    model.processor.save_pretrained(tmp_path / "qwen")
    (tmp_path / "dino.pth").write_bytes(b"test")
    monkeypatch.setattr(tdq, "workspace_environment", lambda root: None)
    monkeypatch.setattr(tdq, "DinoEncoder", lambda *a: SimpleNamespace(model=FakeDino()))
    tdq.train(argparse.Namespace(
        manifest=tmp_path / "faces.jsonl", annotations=tmp_path / "boxes.jsonl", images_root=tmp_path / "images",
        dino_repo=tmp_path, dino_checkpoint=tmp_path / "dino.pth", qwen=tmp_path / "qwen", out=tmp_path / "run",
        held_out="M5", steps=3, lr=1e-4, dino_grid=2, max_new_tokens=4, seed=0, device="cpu",
        projector_only=False, no_qwen_vision=False, method=method))
    summary = json.loads((tmp_path / "run/summary.json").read_text())
    assert summary["train_count"] == 2 and summary["dev_count"] == 1 and summary["steps"] == 3
    assert summary["method"] == method and set(summary["first_step"]) == trained
    assert (tmp_path / "run/predictions_after.jsonl").is_file()
    assert (summary["after_blank_dino"] is not None) == (method == "end_to_end")
    if method != "dino_then_llm":
        assert summary["after"]["invalid_answers"] == 1  # Untrained tiny model: failures are counted, not hidden.
