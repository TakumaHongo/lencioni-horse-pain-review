"""Create an offline HUMAN box editor. No predictions or score labels are shown."""
import argparse
import base64
import json
from pathlib import Path

from common import new_output, resolve_image
from fullface_common import load_faces

PAGE = r'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>Human anatomical box annotation</title>
<style>body{font:16px sans-serif;margin:20px;background:#fafafa}canvas{max-width:100%;border:1px solid #aaa;touch-action:none}button,input,select{font:inherit;margin:5px;padding:5px}#status{white-space:pre-wrap}.warn{color:#933}</style>
<h1>解剖学的ROIの人手アノテーション</h1>
<p>元画像上の対象部位をドラッグして囲んでください。正解スコア・モデル出力は表示しません。
各部位で最も評価しやすい領域を一つ。耳は両耳を含めても構いません。説明の根拠Boxとは別の注釈です。</p>
<label>評価者ID<input id="rater" autocomplete="off"></label>
<button id="prev">前の画像</button><button id="next">次の画像</button>
<select id="region"><option>ears</option><option>eyes</option><option>mouth_nostrils</option></select>
<label><input type="checkbox" id="invisible">対象部位が見えず評価不能</label>
<button id="confirm">この部位の注釈を確認・保存</button><button id="download">JSONLをダウンロード</button>
<p id="status"></p><canvas id="canvas"></canvas>
<p class="warn">ブラウザーを閉じる前にJSONLをダウンロードしてください。未確認の項目は採点されません。
このページはネットワークへ画像を送信しません。</p>
<script id="dataset" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('dataset').textContent);
const regions=['ears','eyes','mouth_nostrils'];
const annotations=data.map(r=>({sample_id:r.sample_id,image_sha256:r.sha256,
targets:regions.map(region=>({region,review_status:'unreviewed',annotator_id:'',visible:null,bbox_1000:null,notes:''}))}));
const c=document.getElementById('canvas'),ctx=c.getContext('2d'),sel=document.getElementById('region');
const hidden=document.getElementById('invisible'),status=document.getElementById('status');
let index=0,img=new Image(),box=null,start=null;
function target(){return annotations[index].targets.find(t=>t.region===sel.value)}
function redraw(){ctx.clearRect(0,0,c.width,c.height);ctx.drawImage(img,0,0,c.width,c.height);
 if(box){ctx.strokeStyle='#00cc55';ctx.lineWidth=Math.max(2,c.width/300);
 ctx.strokeRect(box.x1*c.width/1000,box.y1*c.height/1000,(box.x2-box.x1)*c.width/1000,(box.y2-box.y1)*c.height/1000)}}
function update(){const t=target();box=t.bbox_1000;hidden.checked=t.visible===false;
 const n=annotations.reduce((s,r)=>s+r.targets.filter(x=>x.review_status==='human_verified').length,0);
 status.textContent=`画像 ${index+1}/${data.length} / ${sel.value} / ${t.review_status} / 確認済み ${n}/${data.length*3}`;redraw()}
function load(){const selected=index;img=new Image();img.onload=()=>{if(index!==selected)return;c.width=img.naturalWidth;c.height=img.naturalHeight;update()};img.src=data[index].image}
function point(e){const r=c.getBoundingClientRect();return [Math.round(Math.max(0,Math.min(1000,(e.clientX-r.left)*1000/r.width))),Math.round(Math.max(0,Math.min(1000,(e.clientY-r.top)*1000/r.height)))]}
c.onpointerdown=e=>{start=point(e);c.setPointerCapture(e.pointerId);hidden.checked=false};
c.onpointermove=e=>{if(!start)return;const p=point(e);box={x1:Math.min(start[0],p[0]),y1:Math.min(start[1],p[1]),x2:Math.max(start[0],p[0]),y2:Math.max(start[1],p[1])};redraw()};
c.onpointerup=e=>{if(!start)return;const p=point(e);box={x1:Math.min(start[0],p[0]),y1:Math.min(start[1],p[1]),x2:Math.max(start[0],p[0]),y2:Math.max(start[1],p[1])};start=null;redraw()};
document.getElementById('confirm').onclick=()=>{const who=document.getElementById('rater').value.trim();
 if(!who){alert('評価者IDを入力してください');return}
 if(!hidden.checked&&(!box||box.x1>=box.x2||box.y1>=box.y2)){alert('有効なBoxを囲むか評価不能を選択してください');return}
 Object.assign(target(),{review_status:'human_verified',annotator_id:who,visible:!hidden.checked,bbox_1000:hidden.checked?null:{...box}});update()};
sel.onchange=update;
document.getElementById('prev').onclick=()=>{index=Math.max(0,index-1);load()};
document.getElementById('next').onclick=()=>{index=Math.min(data.length-1,index+1);load()};
hidden.onchange=()=>{if(hidden.checked){box=null;redraw()}};
document.getElementById('download').onclick=()=>{const blob=new Blob([annotations.map(r=>JSON.stringify(r)).join('\n')+'\n'],{type:'application/x-ndjson'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='anatomy_annotations.completed.jsonl';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
load();
</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--images-root", type=Path, required=True)
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--limit-images", type=int, default=20, help="0=all")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.limit_images < 0:
        raise ValueError("limit-images must be >=0")
    rows = sorted((r for r in load_faces(a.manifest) if r["split"] == a.split), key=lambda r:r["sample_id"])
    if a.limit_images:
        rows = rows[:a.limit_images]
    if not rows:
        raise ValueError("No selected images")
    data = []
    for r in rows:
        path = resolve_image(r, a.images_root)
        data.append({"sample_id":r["sample_id"], "sha256":r["sha256"],
                     "image":"data:image/jpeg;base64,"+base64.b64encode(path.read_bytes()).decode()})
    # No source filename, target score, group or predictions are embedded.
    out = new_output(a.out)
    (out / "annotate.html").write_text(PAGE.replace('__DATA__',json.dumps(data).replace('<','\\u003c')))


if __name__ == "__main__":
    main()
