import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.platypus.tableofcontents import TableOfContents

from labs.catalog import LABS
from labs.console import SAMPLES

ROOT = Path(__file__).resolve().parent
EVIDENCE = Path(".cache/evidence")
OUT = Path("output/pdf")
CONTENT = json.loads((ROOT / "content.json").read_text(encoding="utf-8"))
INK = colors.HexColor("#14283A")
BLUE = colors.HexColor("#245575")
MUTED = colors.HexColor("#40596A")
LINE = colors.HexColor("#CFDCE3")
STYLE = {
    "tag": ParagraphStyle("tag", fontName="Helvetica-Bold", fontSize=9, textColor=BLUE, leading=12, spaceAfter=10),
    "cover": ParagraphStyle("cover", fontName="Helvetica-Bold", fontSize=33, leading=37, textColor=INK, spaceAfter=18),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=INK, spaceAfter=13),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=3, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.2, leading=14.1, textColor=INK, spaceAfter=7, alignment=TA_LEFT),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=8.6, leading=11.7, textColor=MUTED, spaceBefore=4, spaceAfter=7),
}


def p(value, style="body"):
    clean = str(value).replace("–", "-").replace("—", "-").replace("→", " to ").replace("≥", ">=")
    return Paragraph(escape(clean), STYLE[style])


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def figure(path, caption, height=95 * mm):
    if not path.is_file():
        return []
    with Raster.open(path) as image:
        width, pixels_h = image.size
    factor = min(174 * mm / width, height / pixels_h)
    return [Image(str(path), width * factor, pixels_h * factor), p(caption, "caption")]


def fig(name, caption, height=95 * mm):
    return figure(EVIDENCE / f"{name}.png", f"Figure. {caption}", height)


def screenshot(lab, height=94 * mm):
    return figure(EVIDENCE / f"ui-lab{lab}.png",
                  f"Screen capture. Running Streamlit interface, Lab {lab}.", height)


def details(title, text):
    return [p(title, "h2"), p(text)]


def header(canvas, document):
    w, h = A4
    canvas.setStrokeColor(LINE)
    canvas.line(18*mm, 16*mm, w-18*mm, 16*mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(18*mm, 11.5*mm, "KVISION  /  CSST106 Perception and Computer Vision")
    canvas.drawRightString(w-18*mm, 11.5*mm, str(document.page))


class IndexedDocument(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and hasattr(flowable, "toc_title"):
            key = "section-" + str(flowable.toc_index)
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (0, flowable.toc_title, self.page, key))


def section(title, index):
    heading = p(title, "h1")
    heading.toc_title = f"{index}. {title}" if index else title
    heading.toc_index = index
    return heading


def doc(name, story, title):
    document = IndexedDocument(str(OUT / name), pagesize=A4, leftMargin=17*mm, rightMargin=17*mm,
                               topMargin=18*mm, bottomMargin=21*mm, title=title, invariant=1)
    document.multiBuild(story, onFirstPage=header, onLaterPages=header)


def metric_table(report):
    rows = [["Identity", "Precision", "Recall", "F1", "Support"]]
    for name, values in report.items():
        if isinstance(values, dict):
            rows.append([name, *[f"{values[key]:.3f}" for key in ("precision", "recall", "f1-score")],
                         f"{values['support']:.0f}"])
    table = Table(rows, colWidths=[65 * mm, 26 * mm, 26 * mm, 26 * mm, 24 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EAF0F4")]),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]))
    return table


def make_report():
    classic = read(EVIDENCE / "classic.json")
    pca = read(Path(".cache/pca/metrics.json"))
    detection = read(EVIDENCE / "detection.json")
    custom = read(EVIDENCE / "custom.json")
    semantic = read(EVIDENCE / "semantic.json")
    meta = read(ROOT / "verification.json")
    scene = read(SAMPLES / "scene.json")
    guide = read(SAMPLES / "guide.json")
    story = [
        Spacer(1, 29*mm), p("COLLEGE OF COMPUTER STUDIES", "tag"),
        p("Perception and Computer Vision", "cover"),
        p("CSST106  /  Seven Laboratory Exercises", "h1"), p(CONTENT["intro"]),
        Spacer(1, 14*mm),
        *[p(f"{label}:  ___________________________________________") for label in
          ("Student name", "Student number", "Program and section", "Instructor", "Submission date")],
        PageBreak(), p("Table of Contents", "h1"),
    ]
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc", parent=STYLE["body"], spaceBefore=5)]
    toc.dotsMinLevel = 0
    story.extend([toc, Spacer(1, 8*mm),
                  p("The separate Lab 4 companion contains the handwritten answer prompts. "
                    "Lab 5's commented standalone entry point is labs/pca.py.")])
    for n, ((title, objective), content) in enumerate(zip(LABS, CONTENT["labs"]), 1):
        story.extend([PageBreak(), p(f"CSST106  /  LAB {n:02}", "tag"), section(title, n),
                      *details("Objective", objective), *details("Procedure and settings", content["procedure"])])
        if n == 1:
            if "shape" in classic:
                story.extend(details("Results", f"Card array shape {tuple(classic['shape'])}; pixel (65, 65) "
                                     f"changed from {classic['old_pixel']} to [25, 70, 255]."))
            story.extend(fig("lab1", "Original, grayscale and edited/geometric outputs."))
        elif n == 2:
            if "sobel_max" in classic:
                story.extend(details("Results", f"{classic['edge_source']}. Peak Sobel magnitude "
                                     f"{classic['sobel_max']:.1f}; {classic['canny_pixels']:,} Canny pixels."))
            story.extend(fig("lab2", "Grayscale, Sobel magnitude and binary Canny."))
        elif n == 3:
            if "contrast_endpoints" in classic:
                ranges = ", ".join(f"{v:.1f}" for v in classic["contrast_std"])
                story.extend(details("Results", f"Stretch endpoints: {classic['contrast_endpoints']}. "
                                     f"Measured luma standard deviations: {ranges} (original, global, stretch, CLAHE)."))
            story.extend(fig("lab3", "Original and the three adjusted outputs.", 47*mm))
            story.extend(fig("histogram", "Normalized comparable working-luma histograms.", 51*mm))
        elif n == 4:
            for name, result in classic.get("features", {}).items():
                if "counts" in result:
                    a, b, matches = result["counts"]
                    geometry = result.get("geometry")
                    geometric = f" {geometry[0]}/{geometry[1]} within 4 px of known geometry." if geometry else ""
                    story.append(p(f"{name}: {a}/{b} keypoints, {matches} accepted matches, "
                                   f"{result['ms']:.1f} ms.{geometric}"))
                else:
                    story.append(p(f"{name}: detector creation failed; no result was substituted."))
            if meta.get("surf"):
                story.append(p(meta["surf"]))
        elif n == 5:
            if pca:
                story.extend(details("Results", f"{pca['shape'][0]} samples, {pca['shape'][1]} × {pca['shape'][2]} pixels. "
                                     f"{pca['split'][0]} train, {pca['split'][1]} test. Held-out accuracy "
                                     f"{pca['report']['accuracy']:.2%}. The 150-component run retained "
                                     f"{pca['variance_150']:.2%}; exact training-only PCA first reached 90% at {pca['threshold']}."))
                story.append(metric_table(pca["report"]))
            else:
                story.extend(details("Evidence unavailable", meta.get("pca", "LFW metrics have not been generated.")))
        elif n == 6:
            if "boxes" in detection:
                names = ", ".join(f"{b[0]} ({b[1]:.2f})" for b in detection["boxes"])
                story.extend(details("Pretrained result", f"{names or 'No boxes at this confidence'}. "
                                     f"Predict call {detection['wall_ms']:.1f} ms; forward {detection['forward_ms']:.1f} ms. "
                                     f"Sample video checked at frames {', '.join(str(f['frame']) for f in detection['frames'])}."))
            else:
                story.extend(details("Pretrained result", detection.get("blocked", "Unverified.")))
            story.extend(fig("yolo", "Pretrained COCO detections on the bus photograph.", 76*mm))
        elif n == 7:
            if "iou" in classic:
                scores = "; ".join(f"{key} {val:.3f}" for key, val in classic["iou"].items())
                story.extend(details("Touching disks", f"Otsu cutoff {classic['otsu_threshold']:.0f}; "
                                     f"watershed foreground markers {classic['watershed_markers']}. Binary IoU: {scores}."))
        story.extend(details("Discussion and handout answers", content["analysis"]))
        story.extend(details("Conclusion", content["conclusion"]))
        if n in (4, 5, 6, 7):
            story.extend([PageBreak(), p(f"LAB {n:02}  /  EVIDENCE", "tag")])
        if n == 4:
            story.append(p("Keypoint Matching", "h1"))
            for alg in ("SURF", "SIFT", "ORB"):
                story.extend(fig(alg, f"{alg}: up to 35 accepted matches drawn.", 49*mm))
        elif n == 5:
            story.append(p("Eigenfaces and Failure Analysis", "h1"))
            path = Path(".cache/pca")
            for file, label, height in [
                ("eigenfaces", "PCs 1-12 on a common signed scale.", 55),
                ("comparison", "First three vs PCs 148-150.", 33),
                ("variance", "Randomized and exact training variance.", 38),
                ("misclassifications", "First four actual held-out mistakes.", 33),
            ]:
                story.extend(figure(path / f"{file}.png", f"Figure. {label}", height*mm))
            story.append(p(meta.get("pca_observations", "Without the plots above, visual findings remain unverified.")))
        elif n == 6:
            story.append(p("Custom Shape Detector", "h1"))
            if "train" in custom:
                run = custom["train"]
                result = run["validation"]
                story.append(p(f"Smoke test: {run['epochs']} epoch(s), {run['imgsz']} pixels, {run['device']}; "
                               f"{run['seconds']:.1f} seconds. Validation precision {result['mp']:.3f}, "
                               f"recall {result['mr']:.3f}, mAP50 {result['map50']:.3f}, mAP50-95 {result['map']:.3f}."))
                test = read(Path(".cache/yolo_test_metrics.json"))
                if test and test.get("checkpoint") == custom["checkpoint"]:
                    story.append(p(f"Separate test split: precision {test['mp']:.3f}, recall {test['mr']:.3f}, "
                                   f"mAP50 {test['map50']:.3f}, mAP50-95 {test['map']:.3f}."))
                detected = ", ".join(f"{box[0]} ({box[1]:.2f})" for box in custom["boxes"]) or "none"
                missed = ", ".join(custom.get("missed", [])) or "none recorded"
                story.append(p(f"Held-out image 000, confidence 0.25: {detected}. Missed classes: {missed}. "
                               "Image 000 contains one square and one circle. The fixed-confidence preview "
                               "and the confidence-swept validation metrics do not measure the same operating point."))
            else:
                story.append(p(custom.get("blocked", "Custom checkpoint results were not recorded.")))
            story.extend(fig("custom", "Held-out prediction and missed annotations. Pink marks ground truth "
                             "without a same-class detection at IoU 0.50."))
            story.append(p(meta.get("webcam", "Live webcam hardware and permissions were not verified.")))
        elif n == 7:
            story.append(p("Segmentation Comparisons", "h1"))
            story.extend(fig("lab7", "Foreground masks and watershed instances for the generated disks.", 85*mm))
            if "classes" in semantic:
                story.append(p("DeepLabV3 predicted: " + ", ".join(name for _, name, _ in semantic["classes"]) + "."))
            else:
                story.append(p(semantic.get("blocked", "DeepLabV3 execution was not recorded.")))
            story.extend(fig("semantic", "Natural scene, DeepLabV3 class mask and overlay.", 65*mm))
            if "iou" in classic:
                story.append(p(meta.get("seg_observations", "Compare foreground coverage and boundaries against the generated truth.")))
    if scene and "presets" in guide:
        story.extend([PageBreak(), p("KVISION / SAVED MODEL OUTPUTS", "tag"),
                      section("Street Scene Console", "A")])
        story.append(p(f"One {scene['size'][0]} × {scene['size'][1]} image underlies every stage. "
                       f"Canny (3 × 3 Gaussian, thresholds 100/200) marked {scene['canny']['edge_pixels']:,} pixels. "
                       "YOLO11n at 0.25 detected " +
                       ", ".join(f"{name} ({score:.2f})" for name, score, _ in scene["yolo"]["boxes"]) +
                       ". DeepLabV3 predicted " +
                       ", ".join(name.replace("__", "") for _, name, _ in scene["semantic"]["classes"]) +
                       ". No compatible semantic ground truth was available."))
        story.extend(figure(EVIDENCE / "signal-detection.jpg",
                            "Figure. Actual YOLO11n results on the bundled street photograph.", 74 * mm))
        story.extend(figure(EVIDENCE / "signal-semantic.jpg",
                            "Figure. DeepLabV3 pixel classes from the same source geometry.", 65 * mm))
        story.append(p("Credit: London Transport bus 04, Ad Meskens, Wikimedia Commons. CC BY-SA 4.0. "
                       "Cropped and resized; derived street layers and clip retain the same license."))
        story.append(p("The browser probe reads unblended RGB values from the saved photo and reads the "
                       "edge or semantic label from the aligned output pixel. Changing display opacity does not "
                       "change these observations."))
        story.extend([PageBreak(), p("KVISION / LABS 03, 02 AND 07", "tag"),
                      section("One Image Two Pipelines", "B")])
        story.append(p("The known answer is a binary mask of a generated test target. CLAHE, clip 3 and "
                       "8 × 8 tiles, is the only difference between branches. Both run Canny 100/200 "
                       "and Gaussian 5 × 5 followed by automatic Otsu. Replay the baseline or stress presets."))
        for name, (base, enhanced) in guide["presets"].items():
            story.append(p(f"{name}: Otsu IoU {base['iou']:.3f} to {enhanced['iou']:.3f}; "
                           f"missed foreground {base['missed']:,} to {enhanced['missed']:,}; "
                           f"Canny pixels {base['edge_pixels']:,} to {enhanced['edge_pixels']:,}."))
        story.extend(figure(EVIDENCE / "signal-errors.jpg",
                            "Figure. Clean replay error overlays: untreated (left), CLAHE (right). "
                            "Pink marks missed foreground; blue marks extra foreground.", 57 * mm))
        story.append(p("Noise is a counterexample to judging success by a single number: CLAHE improves "
                       "foreground IoU here by removing many false positives, but misses much more foreground "
                       "and puts thousands of additional texture/noise pixels into Canny. On defocus neither "
                       "branch passes the chosen Canny thresholds, even though the Otsu mask improves."))
        captures = [(name, caption) for name, caption in [
            ("ui-signal-home.png", "Screen capture. Kvision street-scene console."),
            ("ui-signal-guide.png", "Screen capture. Interactive guided comparison.")]
                    if (EVIDENCE / name).is_file()]
        if captures:
            story.extend([PageBreak(), p("KVISION / BROWSER VERIFICATION", "tag"),
                          p("Opening and Guided Workspaces", "h1")])
            for name, caption in captures:
                story.extend(figure(EVIDENCE / name, caption, 91 * mm))
    story.extend([PageBreak(), section("References and Verification", 0)])
    story.extend(p(reference) for reference in CONTENT["references"])
    story.extend(p(note) for note in meta.get("checks", []))
    missing = [str(i) for i in range(1, 8) if not (EVIDENCE / f"ui-lab{i}.png").exists()]
    if missing:
        story.append(p(f"No browser capture available for lab(s) {', '.join(missing)}. "
                       "Available programmatic evidence is identified as figures."))
    captured = [i for i in range(1, 8) if str(i) not in missing]
    for offset in range(0, len(captured), 2):
        story.extend([PageBreak(), p("WEB UI VERIFICATION", "tag"),
                      section("Browser Screenshots", "C") if offset == 0 else p("Browser Screenshots", "h1")])
        for index in captured[offset:offset+2]:
            story.extend(screenshot(index, 96 * mm))
        if len(captured[offset:offset+2]) == 1:
            story.extend(figure(EVIDENCE / "ui-signal-mobile.png",
                                "Screen capture. Touch inspection in Kvision on a narrow viewport.", 94 * mm))
    doc("CSST106-Lab-Report.pdf", story, "CSST106 Perception and Computer Vision Laboratory Report")


def make_companion():
    story = [p("CSST106  /  LAB 04", "tag"), p("SURF Handwritten Answer Guide", "h1"),
             p("Copy the answers in your own words onto A4 bond paper. Add your name and section."),
             p("Name: ______________________________     Section: ______________")]
    for index, (question, answer) in enumerate(CONTENT["surf_answers"], 1):
        story.extend(details(f"{index}. {question}", answer))
    sample = read(EVIDENCE / "classic.json")
    sample_row = []
    for name, result in sample.get("features", {}).items():
        sample_row.append(f"{name}: {result['counts'][2]} matches, {result['ms']:.1f} ms"
                          if "counts" in result else f"{name}: unavailable")
    if sample_row:
        story.extend(details("Class comparison at Hessian 400", "; ".join(sample_row) + "."))
    doc("CSST106-Lab4-Handwritten-Guide.pdf", story, "CSST106 SURF Handwritten Answer Guide")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_report()
    make_companion()
