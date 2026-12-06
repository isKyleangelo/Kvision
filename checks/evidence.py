import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from labs import features, images, segmentation

OUT = Path(".cache/evidence")


def save(name, figure):
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}.png", dpi=155, facecolor="white")


def grid(name, panels, columns=3):
    rows = (len(panels) + columns - 1) // columns
    figure = Figure(figsize=(10, rows * 2.3), layout="constrained")
    for i, ax in enumerate(figure.subplots(rows, columns, squeeze=False).flat):
        ax.axis("off")
        if i < len(panels):
            label, image = panels[i]
            ax.imshow(images.rgb(image), cmap="gray", **({"vmin": 0, "vmax": 255} if
                                                         image.dtype == np.uint8 else {}))
            ax.set_title(label, fontsize=11)
    save(name, figure)


def classic():
    from labs.interface import histogram, low_contrast_sample

    demo = images.demo()
    old, gray, marked, zoom, transformed = images.manipulate(
        demo, (65, 65), [25, 70, 255], (20, 30, 220, 170), (220, 140)
    )
    assert transformed[2].shape == (440, 280, 3)
    assert images.decode(cv2.imencode(".png", gray)[1].tobytes()).ndim == 2
    assert images.decode(cv2.imencode(".jpg", demo)[1].tobytes()).shape == demo.shape
    for bad_call in (lambda: images.decode(b"invalid"), lambda: images.edges(demo, 200, 100),
                     lambda: images.manipulate(demo, (-1, 0), 0, (0, 0, 1, 1), (1, 1)),
                     lambda: images.manipulate(demo, (0, 0), 0, (10, 0, 1, 1), (1, 1))):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input passed validation")
    grid("lab1", list(zip(["Original", "Grayscale", "Edited pixel and marker", "Zoom", "Crop",
                           "Resize", "90° clockwise"], [demo, gray, marked, zoom, *transformed])), 4)
    source, label = images.edge_input()
    original, sobel, canny = images.edges(source)
    grid("lab2", [("Grayscale", original), ("Sobel magnitude", sobel), ("Canny edges", canny)])
    enhanced, planes, endpoints = images.contrast(low_contrast_sample())
    grid("lab3", list(zip(["Original", "Global", "Linear stretch", "CLAHE"], enhanced)), 4)
    save("histogram", histogram(planes))
    matches = {}
    first, second, affine = images.pair_with_transform()
    for name, result in features.compare(first, second, transform=affine):
        if "error" not in result:
            grid(name, [(f"{name} ratio-test matches", result["matches"])], 1)
            matches[name] = {key: result[key] for key in ("counts", "ms", "geometry")}
        else:
            matches[name] = result
    matches["U-SURF"] = next(features.compare(first, second, upright=True, transform=affine))[1]
    matches["U-SURF"] = {k: v for k, v in matches["U-SURF"].items() if k in ("counts", "ms", "geometry", "error")}
    assert all(result["counts"][2] == 0 for name, result in
               features.compare(np.zeros((128, 128), np.uint8), np.zeros((128, 128), np.uint8))
               if "counts" in result)
    sample, truth = segmentation.example(touching=True)
    masks, labels, edge, threshold, markers = segmentation.classical(sample, 145, 125)
    grid("lab7", [("Touching objects", sample), ("Ground truth", truth),
                  ("Watershed instances", labels), *masks.items(),
                  ("Watershed overlay", segmentation.overlay(sample, labels))])
    return {"shape": demo.shape, "old_pixel": old, "edge_source": label,
            "sobel_max": float(sobel.max()), "canny_pixels": int(np.count_nonzero(canny)),
            "contrast_endpoints": endpoints, "contrast_std": [float(p.std()) for p in planes],
            "features": matches, "watershed_markers": markers, "otsu_threshold": threshold,
            "iou": {name: segmentation.iou(mask, truth) for name, mask in masks.items()}}


def deep():
    from labs.yolo import fetch_sample

    image = fetch_sample()
    mask, classes = segmentation.semantic(image)
    grid("semantic", [("Original", image), ("DeepLabV3 classes", mask),
                      ("Overlay", segmentation.overlay(image, mask))])
    return {"classes": classes}


def detection():
    from labs import yolo

    sample = yolo.fetch_sample()
    model = yolo.Detector("yolo11n.pt")
    rendered, boxes, timing, forward = model.predict(sample, .25)
    grid("yolo", [("Bus example: original", sample), ("YOLO11n: confidence ≥ 0.25", rendered)], 2)
    frames = [{"frame": index, "boxes": len(result[1]), "ms": result[2]}
              for index, result in yolo.video_frames(model, None, ".mp4", .25, 3, 3, sample)]
    return {"boxes": boxes, "wall_ms": timing, "forward_ms": forward, "frames": frames}


def custom():
    from labs import yolo

    checkpoints = [path for path in Path("runs/detect").glob("shapes*/weights/best.pt")
                   if (path.parents[1] / "lab_metrics.json").is_file()]
    if not checkpoints:
        raise ValueError("No completed custom training run was found.")
    checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime_ns)
    sample, labels = yolo.custom_example("test", 0)
    model = yolo.Detector(str(checkpoint))
    rendered, boxes, timing, _ = model.predict(sample, .25)
    inspection, missed = yolo.held_out_misses(rendered, boxes)
    grid("custom", [("Held-out test image 000", sample), ("Prediction and missed annotations", inspection)], 2)
    summary = json.loads((checkpoint.parents[1] / "lab_metrics.json").read_text())
    return {"boxes": boxes, "missed": missed, "wall_ms": timing, "train": summary, "checkpoint": str(checkpoint)}


def main():
    runs = {"classic": classic, "semantic": deep, "detection": detection, "custom": custom}
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=runs)
    target = parser.parse_args().target
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        record = runs[target]()
    except Exception as error:
        (OUT / f"{target}.json").write_text(json.dumps({"blocked": str(error)}, indent=2))
        raise
    payload = json.dumps(record, indent=2)
    (OUT / f"{target}.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
