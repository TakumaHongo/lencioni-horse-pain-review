"""Full-face targets, original-image coordinates, and strict grounded responses."""
import json

from boxes import validate_box
from common import REGIONS, TEST_GROUPS, TRAIN_GROUPS, read_jsonl
from qwen_infer import REGION_NOTES

SCHEMA_VERSION = "fullface_grounding_v2"


def load_faces(path):
    rows = read_jsonl(path)
    seen, pixels = set(), set()
    for r in rows:
        if r["sample_id"] in seen or r["pixel_sha256"] in pixels:
            raise ValueError("Duplicate full-face identity/image")
        seen.add(r["sample_id"])
        pixels.add(r["pixel_sha256"])
        allowed = TRAIN_GROUPS if r["split"] == "train" else TEST_GROUPS if r["split"] == "test" else set()
        if r["group_id"] not in allowed:
            raise ValueError("Full-face split/group mismatch")
        targets = r["targets"]
        if {t["region"] for t in targets} != set(REGIONS.values()) or len(targets) != 3:
            raise ValueError("Exactly three distinct anatomical target regions required")
        if any(type(t["true_score"]) is not int or t["true_score"] not in (0, 1, 2) for t in targets):
            raise ValueError("Invalid region ground truth")
    if not rows:
        raise ValueError("Empty full-face manifest")
    return rows


def parse_object(raw):
    text = raw.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    elif text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("JSON object required")
    return obj


def parse_location(raw, region):
    obj = parse_object(raw)
    if obj.get("region") != region or obj.get("visibility") not in ("visible", "partial", "not_assessable"):
        raise ValueError("Invalid region/visibility")
    box = validate_box(obj.get("bbox_1000"), allow_none=True)
    if (box is None) != (obj["visibility"] == "not_assessable"):
        raise ValueError("Box and visibility disagree")
    return {"region": region, "bbox_1000": box, "visibility": obj["visibility"]}


def parse_grounded(raw, region, fixed_score=None, fixed_box=None):
    obj = parse_object(raw)
    loc = parse_location(raw, region)
    score = obj.get("predicted_score")
    if score is not None and (type(score) is not int or score not in (0, 1, 2)):
        raise ValueError("Invalid region score")
    if score is None and loc["visibility"] != "not_assessable":
        raise ValueError("Null score requires not_assessable visibility")
    if loc["visibility"] == "not_assessable" and (score is not None or obj.get("evidence") != []):
        raise ValueError("Not-assessable targets require null score and empty evidence")
    if fixed_score is not None and score != fixed_score:
        raise ValueError("Changed fixed classifier score")
    if fixed_box is not None and loc["bbox_1000"] != fixed_box:
        raise ValueError("Changed the box actually used by DINO")
    for k in ("explanation", "limitations"):
        if not isinstance(obj.get(k), str) or not obj[k].strip():
            raise ValueError(f"Missing {k}")
    evidence = obj.get("evidence")
    if not isinstance(evidence, list) or len(evidence) > 3:
        raise ValueError("Evidence must contain zero to three items")
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("finding"), str) or not item["finding"].strip():
            raise ValueError("Evidence finding required")
        validate_box(item.get("bbox_1000"))
        if item.get("relation") not in ("supports", "contradicts", "uncertain"):
            raise ValueError("Invalid evidence relation")
    return {**loc, "predicted_score": score, "evidence": evidence,
            "explanation": obj["explanation"], "limitations": obj["limitations"]}


def location_prompt(region):
    return f"""馬の顔全体の画像です。対象部位: {region}。
分類や痛みの判定をせず、この部位の画像上の位置だけを検出してください。
最も評価しやすい一つの領域を囲んでください。earsは左右の耳を一緒に含めても構いません。
見えない場合はbbox_1000=null、visibility=not_assessable。推測で位置を補わないでください。
座標は入力画像全体を横0〜1000、縦0〜1000に正規化し、左上原点です。
JSONのみ: {{"region":"{region}","bbox_1000":{{"x1":整数,"y1":整数,"x2":整数,"y2":整数}},
"visibility":"visibleまたはpartialまたはnot_assessable"}}
""".strip()


def grounding_prompt(region, fixed_score=None, fixed_box=None):
    task = "画像からこの部位のスコア0/1/2、部位のBox、所見の根拠Box、説明を同時に生成してください。"
    if fixed_score is not None:
        task = (f"DINOとSVMが次のBox内の切り出し画像から予測した固定スコアは{fixed_score}です。"
                f"predicted_scoreは{fixed_score}、bbox_1000は{json.dumps(fixed_box)}のままにしてください。"
                "分類器の内部の注目領域は分かりません。支持・反証所見を率直に示し、無理に正当化しないでください。")
    return f"""馬の顔全体の画像です。対象部位: {region}。評価項目: {REGION_NOTES[region]}
0=その部位の所見なし、1=中程度に認められる、2=明らかに認められる。
これは部位のHGS由来の所見の強さであり、馬全体のPain/No Painや臨床診断ではありません。
{task}
観察可能な特徴だけを日本語で記述してください。動き・病歴・見えない特徴を作らないでください。
解剖学的な部位Boxと、説明中の所見を示す根拠Boxを分けてください。
すべてのBoxは元の全顔画像の横0〜1000、縦0〜1000の整数、左上原点です。
0<=x1<x2<=1000、0<=y1<y2<=1000。耳以外は最も評価しやすい一つの部位を囲みます。
所見がない場合も、観察した局所領域に根拠Boxを付けられます。根拠は0〜3個で十分です。
対象が評価不能ならvisibility=not_assessable、bbox_1000=null、predicted_score=null、evidence=[]。
評価不能をスコア0として扱わないでください。0は観察して所見なしと判断できた場合だけです。
JSONのみ。キー: region, predicted_score(整数0/1/2またはnull), bbox_1000,
visibility(visible/partial/not_assessable), evidence, explanation, limitations。
evidence各項目: {{"finding":"観察所見","bbox_1000":{{"x1":整数,"y1":整数,"x2":整数,"y2":整数}},
"relation":"supportsまたはcontradictsまたはuncertain"}}。
""".strip()
