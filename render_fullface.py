"""Self-contained HTML review: anatomical boxes green, evidence boxes orange."""
import argparse
import base64
import html
import io
from pathlib import Path

from PIL import Image, ImageDraw

from boxes import pixel_box
from common import new_output, resolve_image, sha256
from evaluate_fullface import validate_results
from fullface_common import load_faces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--images-root", type=Path, required=True)
    p.add_argument("--predictions", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    faces = load_faces(a.manifest)
    index = {r["sample_id"]: r for r in faces}
    entries = []
    for file in a.predictions:
        rows = validate_results(file, faces, sha256(a.manifest))
        for r in rows:
            path = resolve_image(index[r["sample_id"]], a.images_root)
            with Image.open(path) as im:
                image = im.convert("RGB")
            draw = ImageDraw.Draw(image)
            if r["bbox_1000"]:
                draw.rectangle(pixel_box(r["bbox_1000"], image.size), outline="#00cc55", width=3)
            for e in r["evidence"]:
                draw.rectangle(pixel_box(e["bbox_1000"], image.size), outline="#ff8c00", width=3)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode()
            title = html.escape(f"{r['model']} / {r['region']} / score={r['predicted_score']} / {r['status']}")
            entries.append(f'<article><h2>{title}</h2><img alt="predicted boxes" src="data:image/png;base64,{encoded}">'
                           f'<p>{html.escape(r["explanation"])}</p><p>{html.escape(r["limitations"])}</p>'
                           f'<small>{html.escape(r["sample_id"])}</small></article>')
    out = new_output(a.out)
    (out / "report.html").write_text('<!doctype html><html lang="ja"><meta charset="utf-8"><title>Grounding review</title>'
        '<style>body{font:16px sans-serif;margin:2rem;background:#f4f4f4}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}article{background:white;padding:1rem}img{max-width:100%}h2{font-size:18px}</style>'
        '<h1>Full-face grounding review</h1><p>Green: anatomy; orange: evidence. Model predictions, not human ground truth. This report is not blinded.</p><main>'
        + ''.join(entries) + '</main></html>')


if __name__ == "__main__":
    main()
