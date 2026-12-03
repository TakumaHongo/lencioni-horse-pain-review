"""Model A explanations or model B classification+explanation, offline, one crop at a time."""
import argparse
import json
import os
import time
from pathlib import Path

from PIL import Image

from common import (REGIONS, environment, identity, new_output, read_jsonl, read_manifest,
                    resolve_image, sha256, write_json, write_jsonl)

PROMPT_VERSION = "region_ordinal_ja_v1"
REGION_NOTES = {
    "ears": "耳の位置・向き・後方への固定など。静止画像から動きを断定しない。",
    "eyes": "眼窩の引き締まり、眼上部の緊張など。個々のHGS項目の独立採点ではない。",
    "mouth_nostrils": "咀嚼筋・口・顎・鼻孔・鼻の輪郭の緊張など。見えない構造は評価しない。",
}


def prompt(region, fixed_score=None):
    if region not in REGION_NOTES or (fixed_score is not None and (type(fixed_score) is not int or fixed_score not in (0, 1, 2))):
        raise ValueError("Invalid prompt inputs")
    score_example = str(fixed_score) if fixed_score is not None else '"整数0・1・2のいずれか"'
    task = ("画像だけから所見スコア0・1・2を1つ選び、判断を説明してください。" if fixed_score is None else
            f"別の画像分類器の固定予測は{fixed_score}です。predicted_scoreは{fixed_score}のままにしてください。"
            "分類器の内部の判断根拠は分かりません。画像所見との一致・不一致を率直に説明し、予測を無理に正当化しないでください。")
    return f"""馬の顔面の切り出し画像1枚を研究用に評価します。対象部位: {region}。
評価対象: {REGION_NOTES[region]}
ラベルはこの部位のHGS由来の痛み関連所見の程度です。
0=所見が認められない、1=中程度に認められる、2=明らかに認められる。
これは馬全体のPain/No Pain、臨床診断、HGS総得点ではありません。
{task}
観察事実と解釈を区別し、日本語で説明してください。画像で確認できない部位・動き・病歴を創作しないでください。
低画質や遮蔽で確認できない場合は明記してください。0でも見えない特徴の不存在を断定しないでください。
以下のキーを持つJSONオブジェクト1つだけを出力してください。Markdownや前置きは不要です。
{{"region":"{region}","predicted_score":{score_example},"observations":["画像から観察できる所見"],
"explanation":"所見とスコアの関係・不一致も含めた説明","limitations":"見えにくさや判断の限界",
"evidence_status":"visible"}}
predicted_scoreは整数0/1/2、evidence_statusはvisible/uncertain/not_assessableのいずれかです。
observationsは文字列の配列で、確認できる所見がなければ空配列で構いません。
""".strip()


def parse_response(raw, region, fixed_score=None):
    text = raw.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    elif text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    obj = json.loads(text)
    if not isinstance(obj, dict) or obj.get("region") != region:
        raise ValueError("Invalid/mismatched region")
    score = obj.get("predicted_score")
    if type(score) is not int or score not in (0, 1, 2):
        raise ValueError("Score must be an integer 0/1/2")
    if fixed_score is not None and score != fixed_score:
        raise ValueError("Qwen changed the fixed classifier score")
    for key in ("explanation", "limitations"):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            raise ValueError(f"Missing/non-string {key}")
    obs = obj.get("observations")
    if not isinstance(obs, list) or any(not isinstance(s, str) or not s.strip() for s in obs):
        raise ValueError("Invalid observations")
    if obj.get("evidence_status") not in ("visible", "uncertain", "not_assessable"):
        raise ValueError("Invalid evidence status")
    return {k: obj[k] for k in ["region", "predicted_score", "observations", "explanation", "limitations", "evidence_status"]}


def select_rows(rows, split, limit_per_region):
    if limit_per_region < 0:
        raise ValueError("Use 0 for all images, otherwise a positive limit")
    result = []
    for region in REGIONS.values():
        subset = sorted((r for r in rows if r["split"] == split and r["region"] == region), key=lambda r: r["sample_id"])
        result.extend(subset if limit_per_region == 0 else subset[:limit_per_region])
    if not result:
        raise ValueError("Empty selected sample set")
    return result


def classifier_lookup(path, rows, manifest_hash):
    predictions = read_jsonl(path)
    lookup = {}
    expected_role = "nested_development_oof" if rows[0]["split"] == "train" else "held_out_test"
    for p in predictions:
        if p["sample_id"] in lookup:
            raise ValueError("Duplicate classifier prediction")
        lookup[p["sample_id"]] = p
    for row in rows:
        p = lookup.get(row["sample_id"])
        if not p or p.get("manifest_sha256") != manifest_hash or p.get("region") != row["region"]:
            raise ValueError("Classifier prediction missing or from another manifest/region")
        if p.get("evaluation_role") != expected_role or p.get("split") != row["split"] or p.get("group_id") != row["group_id"]:
            raise ValueError("Wrong classifier evaluation role; never use in-sample train predictions")
        if type(p.get("predicted_score")) is not int or p["predicted_score"] not in (0, 1, 2):
            raise ValueError("Invalid classifier score")
    return lookup


class QwenBackend:
    def __init__(self, model_path, device="cuda", max_new_tokens=768):
        # No remote identifiers; no trust_remote_code; no automatic network requests.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        model_path = Path(model_path).resolve()
        config = json.loads((model_path / "config.json").read_text())
        tc = config.get("text_config", {})
        if config.get("model_type") != "qwen3_vl" or (tc.get("hidden_size"), tc.get("num_hidden_layers"), tc.get("intermediate_size")) != (2560, 36, 9728):
            raise ValueError("Expected the official Qwen3-VL-4B architecture; provide the Instruct weights")
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True,
                                                       min_pixels=65536, max_pixels=262144)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path), local_files_only=True, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        torch.manual_seed(42)
        self.provenance = {"intended_model": "Qwen/Qwen3-VL-4B-Instruct", "local_model_path": str(model_path),
                           "reference_hf_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
                           "config_sha256": sha256(model_path / "config.json"),
                           "parameters": sum(p.numel() for p in self.model.parameters()),
                           "min_pixels": 65536, "max_pixels": 262144, "device": device,
                           "decoding": "greedy", "max_new_tokens": max_new_tokens,
                           "snapshot_directory_name": model_path.name,
                           "weight_files": [{"name": p.name, "bytes": p.stat().st_size}
                                            for p in sorted(model_path.glob("*.safetensors"))]}

    def generate(self, image, text):
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                     return_dict=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(generated[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


def generate_record(row, path, manifest_hash, model_name, backend, fixed_score=None):
    text = prompt(row["region"], fixed_score)
    result = {**identity(row, manifest_hash), "model": model_name, "predicted_score": fixed_score,
              "status": "error", "observations": [], "explanation": "", "limitations": "",
              "prompt_version": PROMPT_VERSION, "prompt_sha256": __import__("hashlib").sha256(text.encode()).hexdigest(),
              "schema_score_consistent": None, "visual_correctness": None, "hallucination": None,
              "evaluation_role": "development" if row["split"] == "train" else "held_out_test"}
    start = time.monotonic()
    try:
        with Image.open(path) as im:
            raw = backend.generate(im.convert("RGB"), text)
        result["raw_response"] = raw
        parsed = parse_response(raw, row["region"], fixed_score)
        result.update(parsed)
        result.update(status="ok", schema_score_consistent=True)
    except Exception as exc:
        # Keep classification for A, invalid/None for B. Never silently discard failures.
        result["error"] = f"{type(exc).__name__}: {exc}"
        if "raw_response" in result:
            result["schema_score_consistent"] = False
    result["elapsed_seconds"] = time.monotonic() - start
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--images-root", type=Path, required=True)
    ap.add_argument("--model", choices=["A", "B"], required=True)
    ap.add_argument("--model-path", type=Path, help="Existing local Qwen3-VL-4B-Instruct snapshot")
    ap.add_argument("--classifier-predictions", type=Path)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--limit-per-region", type=int, default=2, help="0=all; default=small development smoke test")
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="Verify images and write requests only; no model loading")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = select_rows(read_manifest(a.manifest), a.split, a.limit_per_region)
    digest = sha256(a.manifest)
    fixed = {}
    if a.model == "A":
        if not a.classifier_predictions:
            raise ValueError("A requires out-of-fold/train or held-out/test classifier predictions")
        fixed = classifier_lookup(a.classifier_predictions, rows, digest)
    paths = {r["sample_id"]: resolve_image(r, a.images_root) for r in rows}
    if not a.dry_run and (not a.model_path or not (a.model_path / "config.json").is_file()):
        raise ValueError("Existing local model required; use --dry-run to check requests without weights")
    requests = [{"sample_id": r["sample_id"], "region": r["region"],
                 "prompt": prompt(r["region"], fixed[r["sample_id"]]["predicted_score"] if fixed else None)} for r in rows]
    # Requests deliberately omit true labels, group IDs, source names and path strings.
    out = new_output(a.out)
    write_jsonl(out / "requests.jsonl", requests)
    run = {"model": a.model, "split": a.split, "sample_ids": [r["sample_id"] for r in rows],
           "manifest_sha256": digest, "dry_run": a.dry_run, "prompt_version": PROMPT_VERSION,
           "environment": environment(), "true_labels_sent_to_model": False,
           "filename_group_sent_to_model": False, "visual_correctness_automatically_evaluated": False}
    if a.classifier_predictions:
        run["classifier_predictions_sha256"] = sha256(a.classifier_predictions)
    if a.dry_run:
        write_json(out / "run.json", run)
        print(f"Dry run: {len(rows)} verified image requests; no predictions generated")
        return
    backend = QwenBackend(a.model_path, a.device, a.max_new_tokens)
    run.update(backend.provenance)
    write_json(out / "run.json", run)
    # Append per sample to preserve progress; a new output directory is required for every run.
    with (out / "predictions.jsonl").open("w") as f:
        for r in rows:
            fixed_score = fixed[r["sample_id"]]["predicted_score"] if fixed else None
            result = generate_record(r, paths[r["sample_id"]], digest, a.model, backend, fixed_score)
            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            print(r["sample_id"], result["status"], flush=True)


if __name__ == "__main__":
    main()
