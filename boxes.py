"""Image-space boxes. Anatomy overlap and explanation correctness are distinct."""
import math


def validate_box(box, allow_none=False):
    if box is None and allow_none:
        return None
    if not isinstance(box, dict) or set(box) != {"x1", "y1", "x2", "y2"}:
        raise ValueError("bbox_1000 must contain x1,y1,x2,y2")
    if any(type(v) is not int or not 0 <= v <= 1000 for v in box.values()):
        raise ValueError("Box coordinates must be integers in 0..1000")
    if box["x1"] >= box["x2"] or box["y1"] >= box["y2"]:
        raise ValueError("Box must have positive width and height")
    return box


def iou(a, b):
    validate_box(a)
    validate_box(b)
    intersection = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])) * max(
        0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
    area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    return intersection / (area_a + area_b - intersection)


def pixel_box(box, size):
    validate_box(box)
    w, h = size
    left = min(w - 1, math.floor(box["x1"] * w / 1000))
    top = min(h - 1, math.floor(box["y1"] * h / 1000))
    right = min(w, max(left + 1, math.ceil(box["x2"] * w / 1000)))
    bottom = min(h, max(top + 1, math.ceil(box["y2"] * h / 1000)))
    return left, top, right, bottom
