"""Reusable browser inspector; the opening view never imports a vision library."""
from base64 import b64encode
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import re

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SAMPLES = ASSETS / "signal"


def data_url(data, subtype="png"):
    return f"data:image/{subtype};base64," + b64encode(data).decode("ascii")


@lru_cache(maxsize=48)
def bundled(name):
    return data_url((SAMPLES / name).read_bytes(), "jpeg" if name.endswith(".jpg") else "png")


@lru_cache(maxsize=12)
def metadata(name):
    return json.loads((SAMPLES / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def inspector_template():
    html, css, javascript = ((ASSETS / f"inspector.{file}").read_text(encoding="utf-8")
                              for file in ("html", "css", "js"))
    return html.replace("__CSS__", css).replace("__JS__", javascript)


def inspector(payload, title):
    width, height = payload["size"]
    configuration = {name: value for name, value in payload.items() if name != "photo"}
    template_values = {
        "RATIO": f"{width} / {height}",
        "PHOTO": payload["photo"],
        "DATA": json.dumps(configuration, ensure_ascii=True).replace("<", r"\u003c"),
        "TITLE": escape(title),
        "STATUS": escape(payload["stages"][0]["status"]),
        "CREDIT": (f'<p class="asset-credit">Adapted photo: <a href="{escape(payload["source"])}">'
                   f'{escape(payload["credit"])}</a>. Cropped and resized. Saved computation.</p>'
                   if "source" in payload else ""),
    }
    return re.sub(r"__(RATIO|PHOTO|DATA|TITLE|STATUS|CREDIT)__",
                  lambda match: template_values[match.group(1)], inspector_template())


@lru_cache(maxsize=1)
def opening(standalone=False):
    record = metadata("scene.json")
    variants = [
        {"label": f"{item['low']} / {item['high']}", "right": bundled(item["asset"]),
         "status": f"Saved Canny · {item['edge_pixels']:,} edge pixels · Gaussian 3×3"}
        for item in record["edge_presets"]
    ]
    semantic_legend = [["#%02x%02x%02x" % tuple(color), name.replace("__", "")]
                       for _, name, color in record["semantic"]["classes"]]
    return inspector({
        "size": record["size"], "photo": bundled("scene.jpg"),
        **({"source": record["source"], "credit": record["credit"]} if standalone else {}),
        "stages": [
            {"name": "01 Photo", "after": "Photo", "status": "Saved input · 1120 × 630"},
            {"name": "02 Edges", "after": "Edges", "variants": variants, "defaultVariant": 1,
             "position": 15, "sweep": True, "pixel": {"hit": "Canny edge", "empty": "Not a Canny edge"},
             "legend": [["#e0f472", "Canny edge pixels"]]},
            {"name": "03 Boxes", "after": "YOLO11n", "status": "Saved YOLO11n · confidence ≥ 0.25",
             "boxes": record["yolo"]["boxes"], "position": 0},
            {"name": "04 Mask", "after": "DeepLabV3", "status": "Saved DeepLabV3 · ResNet-50",
             "right": bundled("semantic.png"), "position": 15, "sweep": True,
             "legend": semantic_legend, "pixel": {"colors": dict(semantic_legend), "empty": "background"}},
        ]
    }, "London street · scene 01")


def encode(image):
    import cv2

    ok, output = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode the result for the browser.")
    return data_url(output.tobytes())


def comparison(branches, settings):
    first, second = branches
    left, right = encode(first["photo"]), encode(second["photo"])
    stages = [{
        "name": title, "after": "CLAHE", "position": 50,
        "left": encode(first[key]) if key else None, "right": encode(second[key]) if key else None,
        "status": status, "legend": legend, "pixel": {"colors": dict(legend)},
    } for title, key, status, legend in [
        ("Intensity", None, f"CLAHE {settings['clip']:g} · {settings['tiles']}×{settings['tiles']} tiles", []),
        ("Canny", "edge", f"Same Canny thresholds: {settings['low']}/{settings['high']}", [["#d7ed76", "Edge pixels"]]),
        ("Otsu", "mask", "Otsu cutoff estimated separately per branch", [["#abd381", "Foreground"]]),
        ("Errors", "error", "Each branch compared with the same drawn ground truth",
         [["#ff7490", "Missed foreground"], ["#45b8ff", "Extra foreground"]]),
    ]]
    h, w = first["photo"].shape
    return inspector({"size": [w, h], "photo": left, "right": right,
                      "before": "Untreated", "play": False, "stages": stages}, "Manufactured target")


def compact(before, after, title, description):
    h, w = before.shape[:2]
    if after.shape[:2] != (h, w):
        raise ValueError("Comparison layers must have identical dimensions.")
    base = encode(before)
    return inspector({"size": [w, h], "photo": base, "right": encode(after),
                      "play": False, "stages": [{"name": "Compare", "position": 50,
                                                   "after": "Result", "status": description}]}, title)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export the interactive opening console as self-contained HTML.")
    parser.add_argument("--output", type=Path, default=Path("output/signal-scene.html"))
    parser.add_argument("--guide", action="store_true", help="Export the saved baseline comparison instead")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.guide:
        from .signal import SETTINGS, compare

        branches, _ = compare(**SETTINGS)
        html = comparison(branches, SETTINGS)
    else:
        html = opening(standalone=True)
    args.output.write_text(html, encoding="utf-8")
    print(args.output)
