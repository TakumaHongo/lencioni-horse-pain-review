"""Explain fixed spatial SVM evidence with the complete source crop and its evidence patch."""
import argparse
import base64
import io
import json
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw

from boxes import pixel_box as to_pixels, validate_box
from common import new_output, read_jsonl, read_manifest, resolve_image, sha256, write_json, write_jsonl
from fullface_common import parse_object
from gpu_smoke import workspace_environment
from qwen_infer import QwenBackend
from spatial_svm_pilot import pixel_box

REGION = {"ears": "耳", "eyes": "眼", "mouth_nostrils": "口鼻部"}
ORANGE = "#ff6a00"
GREEN = "#1a9c60"


def parse(raw):
    obj = parse_object(raw)
    coords = obj.get("bbox_1000")
    if coords is not None:
        if not isinstance(coords, list) or len(coords) != 4:
            raise ValueError("bbox_1000 must be null or four integers")
        coords = validate_box(dict(zip(("x1", "y1", "x2", "y2"), coords)))
    if "bbox_1000" not in obj:
        raise ValueError("bbox_1000 is missing")
    result = {"qwen_bbox_1000": coords}
    for key in ("contribution_area_observation", "explanation"):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            raise ValueError(f"Missing {key}")
        result[key] = obj[key]
    return result


def draw_box(image, box, color, width):
    x1, y1, x2, y2 = box
    ImageDraw.Draw(image).rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=width)


def ask(backend, image, zoom, row):
    evidence = row["evidence"]
    prompt = f"""画像1は部位画像の全体、画像2はオレンジ枠の拡大です。次の順番でJSONを出してください。
1. bbox_1000: 画像1の全体から、実際に見えている「{REGION[row['region']]}」を一つ囲む。左上からの正規化座標 [左,上,右,下]（0〜1000の整数）。
オレンジ枠は探索範囲ではありません。枠の内外を問わず対象部位を探してください。痛み関連の所見が分からなくても、部位の位置が分かれば4つの座標を返す。部位の位置自体が全く分からない場合だけnull。
2. contribution_area_observation: オレンジ枠と拡大画像に実際に写るものを一文で記述。対象部位が含まれていない場合は、そのことを述べる。
3. explanation: 1で選んだ部位で、実際に見える形・向き・緊張などを一文で記述。読み取れなければその旨を述べる。
SVMが固定した所見の強さは{row['predicted_score']}（0=なし、1=中程度、2=明らか）。
クラス{evidence['against']}との二者比較におけるオレンジ枠の寄与は予測クラス側に{evidence['signed_tile_contribution']:+.4f}。
この数値は診断や部位名ではありません。スコアは再予測せず、所見と寄与領域を混同しないでください。
余分なキーや前置きは付けず、bbox_1000, contribution_area_observation, explanation の順にJSONオブジェクトを1つ返してください。"""
    content = [{"type": "text", "text": "画像1: 入力全体"},
               {"type": "image", "image": image},
               {"type": "text", "text": "画像2: SVM寄与領域の拡大"},
               {"type": "image", "image": zoom},
               {"type": "text", "text": prompt}]
    data = backend.processor.apply_chat_template([{"role": "user", "content": content}],
                                                 add_generation_prompt=True, tokenize=True,
                                                 return_dict=True, return_tensors="pt").to(backend.device)
    with backend.torch.inference_mode():
        generated = backend.model.generate(**data, do_sample=False, max_new_tokens=backend.max_new_tokens)
    return backend.processor.decode(generated[0, data["input_ids"].shape[-1]:], skip_special_tokens=True)


def img_html(im, alt):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=87)
    data = base64.b64encode(b.getvalue()).decode()
    return f'<img alt="{alt}" width="{im.width}" height="{im.height}" src="data:image/jpeg;base64,{data}">'


def render(out, entries):
    cards = []
    for r, image, zoom in entries:
        image.thumbnail((580, 450), Image.Resampling.LANCZOS)
        zoom.thumbnail((185, 185), Image.Resampling.LANCZOS)
        draw_box(image, pixel_box(r["evidence"]["box_xyxy_normalized"], image), ORANGE, 3)
        if r.get("qwen_bbox_1000"):
            draw_box(image, to_pixels(r["qwen_bbox_1000"], image.size), GREEN, 3)
        cards.append(
            f'<article><h2>{REGION[r["region"]]} · SVM {r["predicted_score"]}／部位ラベル {r["true_score"]}</h2>'
            f'<div class="views"><figure>{img_html(image,"入力画像全体")}<figcaption>入力全体</figcaption></figure>'
            f'<figure>{img_html(zoom,"SVM寄与領域の拡大")}<figcaption>オレンジ枠の拡大</figcaption></figure></div>'
            f'<p><b>オレンジ枠に写るもの</b> {escape(r.get("contribution_area_observation", "—"))}</p>'
            f'<p><b>Qwenの説明</b> {escape(r.get("explanation", r.get("error", "—")))}</p>'
            f'<details><summary>前回の説明と今回の元応答</summary>'
            f'<p>{escape(r.get("crop_only_observation") or "—")}</p><pre>{escape(r.get("raw_response", ""))}</pre></details></article>')
    (out / "review.html").write_text(
        '<!doctype html><html lang="ja"><meta charset="utf-8"><title>SVM寄与BoxとQwenの説明Box</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem;background:#f4f6f5;color:#17312b}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:1rem}'
        'article{background:white;padding:1rem}.views{display:grid;grid-template-columns:2fr 1fr;gap:.7rem}'
        'figure{margin:0}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
        '<h1>SVM寄与BoxとQwenの説明Box</h1><p>オレンジはSVMの寄与領域。緑はQwenが画像全体から選んだ説明用の領域。'
        '全体画像はSVMに渡した部位の切り出し画像です。</p><main>'
        + "".join(cards) + "</main></html>", encoding="utf-8")


def main():
    root = Path("/workspace")
    project = root / "JREP/lencioni_regions"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, default=project / "runs/spatial_svm_pilot_v1")
    p.add_argument("--manifest", type=Path, default=project / "data/server_prepared/manifest.csv")
    p.add_argument("--images-root", type=Path, default=root / "datasets/lencioni_mendeley")
    p.add_argument("--qwen", type=Path, default=root / "models/Qwen3-VL-4B-Instruct")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not a.out.resolve().is_relative_to(root) or a.out.resolve() == root:
        p.error("--out must be a new subdirectory of /workspace")
    summary = json.loads((a.previous / "summary.json").read_text())
    if summary["manifest_sha256"] != sha256(a.manifest):
        raise ValueError("Manifest differs from the spatial SVM run")
    annotations = read_jsonl(a.previous / "explanations.jsonl")
    rows = {r["sample_id"]: r for r in read_manifest(a.manifest) if r["split"] == "train" and r["group_id"] == "M5"}
    if not annotations or any(r["sample_id"] not in rows or not r.get("evidence") for r in annotations):
        raise ValueError("Expected saved M5 evaluation cases with classifier evidence")
    workspace_environment(root)
    out = new_output(a.out)
    backend = QwenBackend(a.qwen, max_new_tokens=420)
    entries = []
    for original in annotations:
        with Image.open(resolve_image(rows[original["sample_id"]], a.images_root)) as im:
            image = im.convert("RGB")
        box = pixel_box(original["evidence"]["box_xyxy_normalized"], image)
        zoom = image.crop(box)
        guide = image.copy()
        draw_box(guide, box, ORANGE, max(2, round(min(guide.size) * 0.02)))
        r = {k: original[k] for k in ("sample_id", "region", "true_score", "predicted_score", "evidence")}
        r.update(crop_only_observation=original.get("observation"), status="error")
        try:
            r["raw_response"] = ask(backend, guide, zoom, r)
            r.update(parse(r["raw_response"]), status="ok")
        except Exception as exc:
            r["error"] = f"{type(exc).__name__}: {exc}"
        entries.append((r, image, zoom))
        print(r["region"], r["status"], flush=True)
    write_jsonl(out / "predictions.jsonl", [r for r, _, _ in entries])
    write_json(out / "summary.json", {
        "source_cases_sha256": sha256(a.previous / "explanations.jsonl"), "qwen": backend.provenance,
        "attempted": len(entries), "valid": sum(r["status"] == "ok" for r, _, _ in entries),
        "valid_boxes": sum(r.get("qwen_bbox_1000") is not None for r, _, _ in entries)})
    render(out, entries)
    print("Completed:", out / "review.html", flush=True)


if __name__ == "__main__":
    main()
