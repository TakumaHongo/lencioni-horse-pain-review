"""Train DINO and/or Qwen3-VL on full faces: pain level, region Boxes and explanation.

--method end_to_end     One generated JSON answer carries all three outputs, so a single language-model
                        loss sends gradients through Qwen (LoRA), the DINO-to-Qwen projector and the
                        last DINO block.
--method dino_then_llm  Only DINO is trained (last block + a linear head for scores and Boxes). The
                        frozen Qwen receives the image and DINO's result as text and writes the explanation.
--method llm_only       Qwen alone (LoRA) generates the same JSON answer; DINO is not used.

All three write the same answer format and are scored by the same evaluation.
"""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from boxes import iou, validate_box
from common import REGIONS, TRAIN_GROUPS, environment, metrics, new_output, read_jsonl, resolve_image, sha256, write_json, write_jsonl
from extract_dino import DinoEncoder, preprocess
from fullface_common import load_faces, parse_object
from gpu_smoke import workspace_environment

SLOT = "<|vision_pad|>"  # Unused Qwen special token; its embeddings are replaced by DINO tokens.
PAIN_FOLDERS = {"No pain": 0, "Moderate pain": 1, "Present pain": 2}
BOX_SOURCES = ("human_verified", "crop_match")
FINDING = {"ears": "耳の後方への向き・固定", "eyes": "眼窩の引き締まり・眼上部の緊張",
           "mouth_nostrils": "口・顎・鼻孔の緊張"}
DEGREE = {0: "は認められない", 1: "が中程度に認められる", 2: "が明らかに認められる"}
PAIN = {0: "痛みの表情は認められない", 1: "中程度の痛みの表情", 2: "明らかな痛みの表情"}
PROMPT = """馬の顔全体の画像です。耳(ears)・眼(eyes)・口鼻部(mouth_nostrils)の痛み関連所見を評価してください。
各部位のscoreは0=所見なし、1=中程度、2=明らか。bbox_1000は画像全体を横0〜1000、縦0〜1000とした[x1,y1,x2,y2]、見えない部位はnull。
pain_levelは顔全体の痛みの程度で0=なし、1=中程度、2=明らか。explanationは判定の根拠となる所見の日本語の説明。
JSONのみ: {"regions":[{"region":"ears","score":整数,"bbox_1000":[x1,y1,x2,y2]},{"region":"eyes",...},{"region":"mouth_nostrils",...}],"pain_level":整数,"explanation":"説明"}"""
METHODS = ("end_to_end", "dino_then_llm", "llm_only")
EXPLAIN_PROMPT = """馬の顔全体の画像です。別の画像分類器が耳(ears)・眼(eyes)・口鼻部(mouth_nostrils)について次の判定を出しました。
{result}
scoreとpain_levelは0=所見なし、1=中程度、2=明らか。bbox_1000は画像全体を横0〜1000、縦0〜1000とした[x1,y1,x2,y2]。
この判定は変更せず、画像で確認できる所見に基づいて判定の根拠を日本語で2〜3文で説明してください。
画像と判定が合わない場合はその旨を述べてください。説明文のみを出力してください。"""
BOX_LOSS_WEIGHT = 5  # Box L1 is on a 0..1 scale and would otherwise be small next to the cross-entropy.


def pain_level(face):
    """Whole-face class of Dataset-120, read from the class folder in the manifest path."""
    folder = Path(face["image_path"]).parts[-3]
    if folder not in PAIN_FOLDERS:
        raise ValueError(f"Cannot read the whole-face pain class from {face['image_path']}")
    return PAIN_FOLDERS[folder]


def load_boxes(path, faces):
    """Region Boxes in the annotation format of prepare_fullface.py / annotate_fullface.py."""
    reference = {f["sample_id"]: f for f in faces}
    result = {}
    for row in read_jsonl(path):
        face = reference.get(row["sample_id"])
        if face is None:
            continue
        if row["image_sha256"] != face["sha256"]:
            raise ValueError("Box annotation belongs to another image")
        for t in row["targets"]:
            if t["review_status"] in BOX_SOURCES:
                box = validate_box(t.get("bbox_1000"), allow_none=True)
                if (box is not None) != (t.get("visible") is True):
                    raise ValueError("Box/visibility conflict in annotation")
                result[row["sample_id"], t["region"]] = box
            elif t["review_status"] != "unreviewed":
                raise ValueError(f"Unknown review_status {t['review_status']}")
        if row.get("explanation"):
            result[row["sample_id"], "explanation"] = row["explanation"]
    return result


def target_answer(face, boxes):
    """Supervised answer. The default explanation only verbalises the labels; expert text can replace it."""
    regions = []
    for t in face["targets"]:
        box = boxes[face["sample_id"], t["region"]]
        regions.append({"region": t["region"], "score": t["true_score"],
                        "bbox_1000": box and [box[k] for k in ("x1", "y1", "x2", "y2")]})
    level = pain_level(face)
    explanation = boxes.get((face["sample_id"], "explanation")) or (
        "".join(f"{FINDING[r['region']]}{DEGREE[r['score']]}。" for r in regions) + f"顔全体としては{PAIN[level]}。")
    return {"regions": regions, "pain_level": level, "explanation": explanation}


def parse_answer(raw):
    obj = parse_object(raw)
    regions = obj.get("regions")
    if not isinstance(regions, list) or [r.get("region") if isinstance(r, dict) else None for r in regions] != list(REGIONS.values()):
        raise ValueError("Expected ears, eyes, mouth_nostrils in order")
    result = {"regions": []}
    for r in regions:
        box = r.get("bbox_1000")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError("bbox_1000 must be null or four integers")
            box = validate_box(dict(zip(("x1", "y1", "x2", "y2"), box)))
        if type(r.get("score")) is not int or r["score"] not in (0, 1, 2):
            raise ValueError("Invalid region score")
        result["regions"].append({"region": r["region"], "score": r["score"], "bbox_1000": box})
    if type(obj.get("pain_level")) is not int or obj["pain_level"] not in (0, 1, 2):
        raise ValueError("Invalid pain_level")
    if not isinstance(obj.get("explanation"), str) or not obj["explanation"].strip():
        raise ValueError("Missing explanation")
    return {**result, "pain_level": obj["pain_level"], "explanation": obj["explanation"]}


class LoRAProjection(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x.float())).to(x.dtype)


class DinoQwen(nn.Module):
    def __init__(self, dino, qwen, processor, grid=7, projector_only=False, no_qwen_vision=False, method="end_to_end"):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        self.dino = dino.requires_grad_(False).eval()
        self.qwen = qwen.requires_grad_(False).eval()
        self.processor, self.grid, self.method = processor, grid, method
        self.qwen_vision = not no_qwen_vision
        embedding = qwen.get_input_embeddings()
        self.device = embedding.weight.device
        self.projector = self.head = None
        if method == "end_to_end":
            self.projector = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, embedding.embedding_dim)).to(self.device)
        if method == "dino_then_llm":
            # 4 x 3 class logits (three region scores, pain_level) and 3 x 4 Box coordinates.
            self.head = nn.Sequential(nn.LayerNorm(768), nn.Flatten(), nn.Linear(768 * grid ** 2, 24)).to(self.device)
        if method != "llm_only" and not projector_only:
            self.dino.blocks[-1].requires_grad_(True)
        if method != "dino_then_llm" and not projector_only:
            # Box coordinates and explanation text are generated, so adapt every decoder layer.
            for layer in qwen.model.language_model.layers:
                layer.self_attn.q_proj = LoRAProjection(layer.self_attn.q_proj)
                layer.self_attn.v_proj = LoRAProjection(layer.self_attn.v_proj)
        tokenizer = processor.tokenizer
        self.slot_id = tokenizer.convert_tokens_to_ids(SLOT)
        if tokenizer.encode(SLOT, add_special_tokens=False) != [self.slot_id]:
            raise ValueError(f"{SLOT} must be a single token of the Qwen tokenizer")
        self.end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        self.visual = None
        if method == "end_to_end":
            embedding.register_forward_hook(self.insert_dino)

    def insert_dino(self, module, args, output):
        """Qwen's own forward and generate() stay unchanged; only the slot embeddings are replaced."""
        if self.visual is None:
            return None
        mask = args[0] == self.slot_id
        if mask.sum().item() != self.visual.shape[0] * self.visual.shape[1]:
            return None  # Later cached generation steps contain no slots.
        output = output.clone()
        output[mask] = self.visual.flatten(0, 1).to(output.dtype)
        return output

    def dino_grid(self, pixels):
        tokens = self.dino.get_intermediate_layers(pixels, n=1)[0][:, 1:]
        if tokens.shape[1:] != (784, 768):
            raise ValueError(f"Expected ViT-B/8 spatial tokens, got {tuple(tokens.shape)}")
        grid = tokens.transpose(1, 2).reshape(len(pixels), 768, 28, 28)
        return F.adaptive_avg_pool2d(grid, (self.grid, self.grid)).flatten(2).transpose(1, 2)

    def dino_tokens(self, pixels, blank_visual=False):
        if self.method != "end_to_end":
            return None
        pooled = self.dino_grid(pixels)
        return self.projector(torch.zeros_like(pooled) if blank_visual else pooled)

    def head_output(self, pixels):
        # Divided by the number of positions: otherwise one optimizer step moves the outputs in proportion to grid ** 2.
        return self.head(self.dino_grid(pixels))[0] / self.grid ** 2

    def dino_result(self, pixels):
        """Scores, pain level and Boxes predicted by the DINO head alone."""
        out = self.head_output(pixels)
        scores = out[:12].view(4, 3).argmax(1).tolist()
        regions = []
        for region, score, box in zip(REGIONS.values(), scores, out[12:].sigmoid().view(3, 4).tolist()):
            x1, x2 = sorted(min(999, round(1000 * v)) for v in box[0::2])
            y1, y2 = sorted(min(999, round(1000 * v)) for v in box[1::2])
            regions.append({"region": region, "score": score, "bbox_1000": [x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)]})
        return {"regions": regions, "pain_level": scores[3]}

    def inputs(self, image, answer=None, prompt=None):
        content = [{"type": "image", "image": image}] if self.qwen_vision else []
        content.append({"type": "text", "text": prompt or (SLOT * self.grid ** 2 if self.method == "end_to_end" else "") + PROMPT})
        data = self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                                  tokenize=True, return_dict=True, return_tensors="pt")
        labels = None
        if answer is not None:
            ids = self.processor.tokenizer.encode(json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
                                                  add_special_tokens=False) + self.end_ids
            ids = torch.tensor([ids])
            labels = torch.cat([torch.full_like(data["input_ids"], -100), ids], dim=1).to(self.device)
            data["input_ids"] = torch.cat([data["input_ids"], ids], dim=1)
            data["attention_mask"] = torch.ones_like(data["input_ids"])
        return data.to(self.device), labels

    def loss(self, image, pixels, answer):
        if self.method == "dino_then_llm":
            out = self.head_output(pixels)
            scores = torch.tensor([r["score"] for r in answer["regions"]] + [answer["pain_level"]], device=out.device)
            loss = F.cross_entropy(out[:12].view(4, 3), scores)
            known = [i for i, r in enumerate(answer["regions"]) if r["bbox_1000"]]
            if known:
                target = torch.tensor([answer["regions"][i]["bbox_1000"] for i in known], device=out.device) / 1000
                loss = loss + BOX_LOSS_WEIGHT * F.l1_loss(out[12:].sigmoid().view(3, 4)[known], target)
            return loss
        data, labels = self.inputs(image, answer)
        self.visual = self.dino_tokens(pixels)
        try:
            logits = self.qwen(**data).logits
        finally:
            self.visual = None
        return F.cross_entropy(logits[0, :-1].float(), labels[0, 1:], ignore_index=-100)

    @torch.no_grad()
    def generate(self, image, pixels, max_new_tokens, blank_visual=False):
        result = self.dino_result(pixels) if self.method == "dino_then_llm" else None
        data, _ = self.inputs(image, prompt=result and EXPLAIN_PROMPT.format(
            result=json.dumps(result, ensure_ascii=False, separators=(",", ":"))))
        self.visual = self.dino_tokens(pixels, blank_visual)
        try:
            out = self.qwen.generate(**data, do_sample=False, max_new_tokens=max_new_tokens)
        finally:
            self.visual = None
        text = self.processor.decode(out[0, data["input_ids"].shape[-1]:], skip_special_tokens=True)
        if result:  # Same answer format as the other methods: DINO's decision plus Qwen's explanation.
            return json.dumps({**result, "explanation": text.strip()}, ensure_ascii=False, separators=(",", ":"))
        return text

    def trainable_groups(self):
        groups = {
            "projector": list(self.projector.parameters()) if self.projector is not None else [],
            "dino_head": list(self.head.parameters()) if self.head is not None else [],
            "dino_last_block": [p for p in self.dino.parameters() if p.requires_grad],
            "qwen_lora": [p for p in self.qwen.parameters() if p.requires_grad],
        }
        return {name: params for name, params in groups.items() if params}


def sample_sets(manifest, annotations, held_out):
    faces = [f for f in load_faces(manifest) if f["split"] == "train"]
    boxes = load_boxes(annotations, faces)
    usable = [f for f in faces if all((f["sample_id"], t["region"]) in boxes for t in f["targets"])]
    print(f"{len(usable)}/{len(faces)} train-side faces have a Box target for all three regions", flush=True)
    train = sorted((f for f in usable if f["group_id"] != held_out), key=lambda f: f["sample_id"])
    dev = sorted((f for f in usable if f["group_id"] == held_out), key=lambda f: f["sample_id"])
    if not train or not dev:
        raise ValueError("No faces with Box targets; run locate_crops.py or annotate_fullface.py first")
    return train, dev, boxes


def load_images(faces, root):
    images = {}
    for f in faces:
        with Image.open(resolve_image(f, root)) as image:
            image = image.convert("RGB")
        images[f["sample_id"]] = image, torch.from_numpy(preprocess(image)[None])
    return images


def evaluate(model, faces, images, boxes, args, blank_visual=False):
    records = []
    for face in faces:
        image, pixels = images[face["sample_id"]]
        truth = target_answer(face, boxes)
        record = {"sample_id": face["sample_id"], "group_id": face["group_id"], "truth": truth, "prediction": None}
        record["raw_response"] = model.generate(image, pixels.to(args.device), args.max_new_tokens, blank_visual)
        try:
            record["prediction"] = parse_answer(record["raw_response"])
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
    predicted = [r["prediction"] or {"pain_level": None, "regions": [{"score": None, "bbox_1000": None}] * 3} for r in records]
    true_pain = [r["truth"]["pain_level"] for r in records]
    report = {"n": len(records), "invalid_answers": sum(r["prediction"] is None for r in records),
              "pain_level": metrics(true_pain, [p["pain_level"] for p in predicted]),
              "pain_binary_accuracy": float(np.mean([p["pain_level"] is not None and (p["pain_level"] > 0) == (t > 0)
                                                     for p, t in zip(predicted, true_pain)])),
              "regions": {}}
    for i, region in enumerate(REGIONS.values()):
        truth = [r["truth"]["regions"][i] for r in records]
        overlaps = [iou(p["regions"][i]["bbox_1000"], dict(zip(("x1", "y1", "x2", "y2"), t["bbox_1000"])))
                    if p["regions"][i]["bbox_1000"] else 0.0 for p, t in zip(predicted, truth) if t["bbox_1000"]]
        report["regions"][region] = {
            "score": metrics([t["score"] for t in truth], [p["regions"][i]["score"] for p in predicted]),
            "mean_iou_including_misses": float(np.mean(overlaps)) if overlaps else None,
            "localization_accuracy_iou_0_5": float(np.mean([v >= .5 for v in overlaps])) if overlaps else None}
    return report, records


def train(args):
    workspace_environment("/workspace")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not (args.qwen / "config.json").is_file():
        raise ValueError("Qwen must be a local model directory")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train_faces, dev_faces, boxes = sample_sets(args.manifest, args.annotations, args.held_out)
    images = load_images([*train_faces, *dev_faces], args.images_root)
    out = new_output(args.out)
    write_json(out / "run.json", {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "manifest_sha256": sha256(args.manifest), "annotations_sha256": sha256(args.annotations),
        "dino_checkpoint_sha256": sha256(args.dino_checkpoint),
        "qwen_config_sha256": sha256(args.qwen / "config.json"), "environment": environment(),
        "train_ids": [f["sample_id"] for f in train_faces], "dev_ids": [f["sample_id"] for f in dev_faces],
        "objective": ("cross_entropy(region scores, pain_level) + box L1 on a DINO head; Qwen is frozen and only explains"
                      if args.method == "dino_then_llm" else
                      "teacher_forced_cross_entropy_on_json_answer(regions+boxes, pain_level, explanation)"),
        "explanation_targets": ("none: the explanation is not trained" if args.method == "dino_then_llm" else
                                "label-derived template unless the annotation row has an explanation"),
    })
    dino = DinoEncoder(args.dino_repo, args.dino_checkpoint, args.device).model
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        args.qwen, local_files_only=True, dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        attn_implementation="sdpa").to(args.device)
    processor = AutoProcessor.from_pretrained(args.qwen, local_files_only=True, min_pixels=65536, max_pixels=262144)
    model = DinoQwen(dino, qwen, processor, args.dino_grid, args.projector_only, args.no_qwen_vision, args.method)
    groups = model.trainable_groups()
    optimizer = torch.optim.AdamW([
        {"params": params, "lr": args.lr * (0.1 if name == "dino_last_block" else 1)}
        for name, params in groups.items()
    ])
    before, records = evaluate(model, dev_faces, images, boxes, args)
    write_json(out / "before.json", before)
    write_jsonl(out / "predictions_before.jsonl", records)
    train_log, gradient_proof = [], None
    start = time.monotonic()
    while len(train_log) < args.steps:
        order = train_faces[:]
        rng.shuffle(order)
        for face in order:
            image, pixels = images[face["sample_id"]]
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(image, pixels.to(args.device), target_answer(face, boxes))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            snapshots = {}
            if not train_log:
                for name, params in groups.items():
                    candidates = [(p, p.grad.detach().norm().item()) for p in params if p.grad is not None]
                    param, norm = max(candidates, key=lambda pair: pair[1])
                    if not np.isfinite(norm) or norm <= 0:
                        raise RuntimeError(f"No finite nonzero gradient for {name}")
                    snapshots[name] = (param, param.detach().clone(), norm)
            torch.nn.utils.clip_grad_norm_([p for params in groups.values() for p in params], 1.0,
                                          error_if_nonfinite=True)
            optimizer.step()
            if snapshots:
                gradient_proof = {name: {"grad_l2": norm, "parameter_update_l2": (p.detach() - old).norm().item()}
                                  for name, (p, old, norm) in snapshots.items()}
                if any(v["parameter_update_l2"] <= 0 for v in gradient_proof.values()):
                    raise RuntimeError("First optimizer step did not update every trainable component")
                write_json(out / "first_step.json", gradient_proof)
            row = {"step": len(train_log) + 1, "sample_id": face["sample_id"], "loss": loss.item()}
            train_log.append(row)
            with (out / "training.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(row, flush=True)
            if len(train_log) == args.steps:
                break
    after, records = evaluate(model, dev_faces, images, boxes, args)
    write_jsonl(out / "predictions_after.jsonl", records)
    blank = None
    if args.method == "end_to_end":
        blank, blank_records = evaluate(model, dev_faces, images, boxes, args, blank_visual=True)
        write_jsonl(out / "predictions_after_blank_dino.jsonl", blank_records)
    torch.save({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
               out / "trained_parameters.pt")
    report = {"method": args.method, "train_count": len(train_faces), "dev_count": len(dev_faces), "steps": len(train_log),
              "development_group": args.held_out, "first_step": gradient_proof,
              "before": before, "after": after, "after_blank_dino": blank,
              "elapsed_training_and_final_eval_seconds": time.monotonic() - start,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None}
    write_json(out / "summary.json", report)
    print("Example development answer:", records[0]["raw_response"], flush=True)
    print("Completed:", out / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=METHODS, default="end_to_end")
    root = Path("/workspace")
    project = root / "JREP/lencioni_regions"
    p.add_argument("--manifest", type=Path, default=project / "data/server_fullface/fullface_manifest.jsonl")
    p.add_argument("--annotations", type=Path, required=True,
                   help="Region Boxes from locate_crops.py (crop_match) or annotate_fullface.py (human_verified)")
    p.add_argument("--images-root", type=Path, default=root / "datasets/lencioni_mendeley")
    p.add_argument("--dino-repo", type=Path, default=root / "models/dino")
    p.add_argument("--dino-checkpoint", type=Path, default=root / "models/dino_vitbase8_pretrain.pth")
    p.add_argument("--qwen", type=Path, default=root / "models/Qwen3-VL-4B-Instruct")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--held-out", choices=sorted(TRAIN_GROUPS), default="M5")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dino-grid", type=int, default=7, help="DINO tokens per side given to Qwen (28 must be divisible)")
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--projector-only", action="store_true", help="end_to_end only: freeze DINO and Qwen")
    p.add_argument("--no-qwen-vision", action="store_true",
                   help="end_to_end only: do not give the image to Qwen's own vision encoder")
    args = p.parse_args()
    if args.method != "end_to_end" and (args.projector_only or args.no_qwen_vision):
        p.error("--projector-only and --no-qwen-vision apply to --method end_to_end only")
    if not args.out.resolve().is_relative_to(root) or args.out.resolve() == root:
        p.error("--out must be a new directory under /workspace")
    if min(args.steps, args.max_new_tokens) < 1 or not 0 < args.lr < 1 or args.dino_grid not in (1, 2, 4, 7, 14, 28):
        p.error("Use positive counts, 0 < --lr < 1 and a --dino-grid that divides 28")
    train(args)


if __name__ == "__main__":
    main()
