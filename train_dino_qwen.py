"""Train a DINO visual prefix for Qwen3-VL on region scores, using local weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from common import REGIONS, TRAIN_GROUPS, environment, metrics, new_output, read_manifest, resolve_image, sha256, write_json
from extract_dino import DinoEncoder, preprocess
from gpu_smoke import workspace_environment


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
    def __init__(self, dino, qwen, tokenizer, projector_only=False):
        super().__init__()
        self.dino = dino.requires_grad_(False).eval()
        self.qwen = qwen.requires_grad_(False).eval()
        self.decoder = qwen.model.language_model
        device = qwen.get_input_embeddings().weight.device
        width = qwen.config.text_config.hidden_size
        self.projector = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width)).to(device)
        if not projector_only:
            self.dino.blocks[-1].requires_grad_(True)
            attn = self.decoder.layers[-1].self_attn
            attn.q_proj = LoRAProjection(attn.q_proj)
            attn.v_proj = LoRAProjection(attn.v_proj)
        digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(3)]
        if any(len(ids) != 1 for ids in digits) or len({ids[0] for ids in digits}) != 3:
            raise ValueError("Expected three distinct single-token labels")
        answer_rows = qwen.get_output_embeddings().weight[[ids[0] for ids in digits]].detach()
        self.register_buffer("answer_rows", answer_rows)
        self.prompts = {}
        for region in REGIONS.values():
            message = (f"Horse facial region: {region}. Classify the visible pain-related facial sign. "
                       "0 = absent; 1 = moderately present; 2 = clearly present. Answer with one digit.")
            ids = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                tokenize=True, add_generation_prompt=True)
            self.prompts[region] = torch.tensor(ids, device=device)

    def forward(self, images, region, blank_visual=False):
        tokens = self.dino.get_intermediate_layers(images, n=1)[0][:, 1:]
        if tokens.shape[1:] != (784, 768):
            raise ValueError(f"Expected ViT-B/8 spatial tokens, got {tuple(tokens.shape)}")
        grid = tokens.transpose(1, 2).reshape(len(images), 768, 28, 28)
        pooled = F.adaptive_avg_pool2d(grid, (4, 4)).flatten(2).transpose(1, 2)
        visual = self.projector(torch.zeros_like(pooled) if blank_visual else pooled)
        text = self.qwen.get_input_embeddings()(self.prompts[region])
        prefix = torch.cat([visual.to(text.dtype), text.unsqueeze(0).expand(len(images), -1, -1)], dim=1)
        hidden = self.decoder(inputs_embeds=prefix, use_cache=False).last_hidden_state[:, -1]
        return F.linear(hidden, self.answer_rows).float()

    def trainable_groups(self):
        return {
            "projector": list(self.projector.parameters()),
            "dino_last_block": [p for p in self.dino.parameters() if p.requires_grad],
            "qwen_lora": [p for p in self.qwen.parameters() if p.requires_grad],
        }


def sample_sets(manifest, held_out, per_train, per_dev, seed):
    buckets = defaultdict(list)
    for row in read_manifest(manifest):
        if row["split"] == "train":
            buckets[row["group_id"], row["region"], row["score"]].append(row)
    rng = random.Random(seed)
    train, dev = [], []
    for (group, _, _), rows in sorted(buckets.items()):
        rows = sorted(rows, key=lambda r: r["sample_id"])
        limit = per_dev if group == held_out else per_train
        (dev if group == held_out else train).extend(rng.sample(rows, min(limit, len(rows))))
    for subset in (train, dev):
        for region in REGIONS.values():
            if {r["score"] for r in subset if r["region"] == region} != {0, 1, 2}:
                raise ValueError(f"Missing class in pilot subset for {region}")
    return train, dev


def batches(rows, batch_size, rng=None):
    for region in REGIONS.values():
        subset = [r for r in rows if r["region"] == region]
        if rng:
            rng.shuffle(subset)
        yield from ((region, subset[i:i + batch_size]) for i in range(0, len(subset), batch_size))


def load_pixels(rows, root):
    pixels = {}
    for r in rows:
        with Image.open(resolve_image(r, root)) as image:
            pixels[r["sample_id"]] = preprocess(image)
    return pixels


def tensors(rows, pixels, device):
    return (torch.from_numpy(np.stack([pixels[r["sample_id"]] for r in rows])).to(device),
            torch.tensor([r["score"] for r in rows], device=device))


@torch.no_grad()
def evaluate(model, rows, pixels, args, blank_visual=False):
    report = {}
    for region, subset in batches(rows, args.batch_size):
        x, y = tensors(subset, pixels, args.device)
        logits = model(x, region, blank_visual=blank_visual)
        pairs = report.setdefault(region, [[], []])
        pairs[0].extend(y.tolist())
        pairs[1].extend(logits.argmax(-1).tolist())
    return {region: metrics(y, pred) for region, (y, pred) in report.items()}


def train(args):
    workspace_environment("/workspace")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if not (args.qwen / "config.json").is_file():
        raise ValueError("Qwen must be a local model directory")
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train_rows, dev_rows = sample_sets(args.manifest, args.held_out, args.train_per_bucket, args.dev_per_bucket, args.seed)
    pixels = load_pixels([*train_rows, *dev_rows], args.images_root)
    out = new_output(args.out)
    write_json(out / "run.json", {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "manifest_sha256": sha256(args.manifest), "dino_checkpoint_sha256": sha256(args.dino_checkpoint),
        "qwen_config_sha256": sha256(args.qwen / "config.json"), "environment": environment(),
        "train_ids": [r["sample_id"] for r in train_rows], "dev_ids": [r["sample_id"] for r in dev_rows],
        "objective": "closed_set_next_token_cross_entropy_on_digits_0_1_2",
    })
    dino = DinoEncoder(args.dino_repo, args.dino_checkpoint, args.device).model
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        args.qwen, local_files_only=True, dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        attn_implementation="sdpa").to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
    model = DinoQwen(dino, qwen, tokenizer, args.projector_only)
    groups = {name: params for name, params in model.trainable_groups().items() if params}
    optimizer = torch.optim.AdamW([
        {"params": params, "lr": args.lr * (0.1 if name == "dino_last_block" else 1)}
        for name, params in groups.items()
    ])
    before = evaluate(model, dev_rows, pixels, args)
    write_json(out / "before.json", before)
    train_log, gradient_proof = [], None
    start = time.monotonic()
    while len(train_log) < args.steps:
        jobs = list(batches(train_rows, args.batch_size, rng))
        rng.shuffle(jobs)
        for region, rows in jobs:
            x, y = tensors(rows, pixels, args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, region), y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite classification loss")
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
            row = {"step": len(train_log) + 1, "region": region, "loss": loss.item()}
            train_log.append(row)
            with (out / "training.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(row, flush=True)
            if len(train_log) == args.steps:
                break
    after = evaluate(model, dev_rows, pixels, args)
    blank = evaluate(model, dev_rows, pixels, args, blank_visual=True)
    torch.save({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
               out / "trained_parameters.pt")
    report = {"train_count": len(train_rows), "dev_count": len(dev_rows), "steps": len(train_log),
              "development_group": args.held_out, "first_step": gradient_proof,
              "before": before, "after": after, "after_blank_visual": blank,
              "elapsed_training_and_final_eval_seconds": time.monotonic() - start,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None}
    write_json(out / "summary.json", report)
    print("Completed:", out / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("/workspace")
    p.add_argument("--manifest", type=Path, default=root / "JREP/lencioni_regions/data/server_prepared/manifest.csv")
    p.add_argument("--images-root", type=Path, default=root / "datasets/lencioni_mendeley")
    p.add_argument("--dino-repo", type=Path, default=root / "models/dino")
    p.add_argument("--dino-checkpoint", type=Path, default=root / "models/dino_vitbase8_pretrain.pth")
    p.add_argument("--qwen", type=Path, default=root / "models/Qwen3-VL-4B-Instruct")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--held-out", choices=sorted(TRAIN_GROUPS), default="M5")
    p.add_argument("--train-per-bucket", type=int, default=8)
    p.add_argument("--dev-per-bucket", type=int, default=6)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--projector-only", action="store_true")
    args = p.parse_args()
    if not args.out.resolve().is_relative_to(root) or args.out.resolve() == root:
        p.error("--out must be a new directory under /workspace")
    if min(args.steps, args.batch_size, args.train_per_bucket, args.dev_per_bucket) < 1 or not 0 < args.lr < 1:
        p.error("Use positive counts and 0 < --lr < 1")
    train(args)


if __name__ == "__main__":
    main()
