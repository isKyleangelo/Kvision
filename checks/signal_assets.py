"""Build the offline scene from actual Lab 2, 6 and 7 results."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

from labs import features, images, segmentation, signal
from labs.yolo import Detector, sample_video

SOURCE = "https://upload.wikimedia.org/wikipedia/commons/d/d4/London_Transport_bus_04.jpg"
CREDIT = "Ad Meskens / Wikimedia Commons / CC BY-SA 4.0"
SOURCE_PAGE = "https://commons.wikimedia.org/wiki/File:London_Transport_bus_04.jpg"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


def save(folder, name, image, quality=None):
    if not cv2.imwrite(str(folder / name), image, quality or []):
        raise OSError(f"Failed to write {name}")


def acquire():
    cache = Path(".cache/signal-bus.jpg")
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True)
        with urlopen(Request(SOURCE, headers={"User-Agent": "KvisionCoursework/1.0"}),
                     timeout=45) as response:
            cache.write_bytes(response.read(15 * 1024 * 1024))
    return cache


def thumbnails(folder, source, edges, detection, semantic):
    first, second, affine = images.pair_with_transform()
    orb = features.measurement(first, second, cv2.ORB_create(), cv2.NORM_HAMMING, affine)
    low_light, _ = signal.target("Clean")
    eigenfaces = cv2.imread(".cache/pca/comparison.png")
    if eigenfaces is None:
        raise OSError("Run python -m labs.pca to generate the Lab 5 thumbnail source.")
    for index, image in enumerate((images.gray(first), edges, images.contrast(low_light, 3)[0][-1],
                                   orb["matches"], eigenfaces, detection,
                                   segmentation.overlay(source, semantic)), 1):
        width = min(image.shape[1], 520)
        thumb = cv2.resize(image, (width, max(1, round(width / image.shape[1] * image.shape[0]))),
                           interpolation=cv2.INTER_AREA)
        save(folder, f"thumb-{index}.jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 86])


def edge_presets(folder, source):
    variants = []
    for low, high in ((50, 100), (100, 200), (170, 260)):
        _, _, edges = images.edges(source, low, high)
        name = "edge.png" if low == 100 else f"edge-{low}-{high}.png"
        save(folder, name, signal.color_mask(edges, (114, 244, 224)))
        variants.append({"asset": name, "low": low, "high": high,
                         "edge_pixels": int(np.count_nonzero(edges))})
    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Local copy of the attributed Commons original")
    parser.add_argument("--edges-only", action="store_true", help="Refresh Canny presets without running models")
    args = parser.parse_args()
    if args.edges_only:
        path = signal.ASSETS / "scene.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata["edge_presets"] = edge_presets(signal.ASSETS, signal.scene())
        path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(json.dumps(metadata["edge_presets"], indent=2))
        return
    origin = args.source or acquire()
    source = images.decode(origin.read_bytes())
    # All detectors operate on this exact, centered 16:9 crop, not the original high-resolution file.
    h, w = source.shape[:2]
    crop_height = min(h, round(w * 9 / 16))
    top = (h - crop_height) // 2
    source = cv2.resize(source[top:top + crop_height], (1120, 630), interpolation=cv2.INTER_AREA)
    folder = signal.ASSETS
    folder.mkdir(parents=True, exist_ok=True)
    save(folder, "scene.jpg", source, [cv2.IMWRITE_JPEG_QUALITY, 88])
    source = signal.scene()
    _, _, edges = images.edges(source, 100, 200)
    variants = edge_presets(folder, source)
    mask, classes = segmentation.semantic(source)
    alpha = np.where(mask.any(axis=2), 255, 0).astype(np.uint8)
    save(folder, "semantic.png", np.dstack((mask, alpha)))
    marked, boxes, _, forward = Detector("yolo11n.pt").predict(source, .25)
    sample_video(folder / "street-motion.mp4", source)
    thumbnails(folder, source, edges, marked, mask)
    metadata = {
        "size": [1120, 630], "source": SOURCE_PAGE, "license": LICENSE, "credit": CREDIT,
        "original_sha256": hashlib.sha256(origin.read_bytes()).hexdigest(),
        "changes": "Centered 16:9 crop and resize; separate machine-vision layers",
        "canny": {"gaussian": 3, "low": 100, "high": 200, "edge_pixels": int(np.count_nonzero(edges))},
        "edge_presets": variants,
        "yolo": {"weights": "yolo11n.pt", "confidence": .25, "inference_ms": forward, "boxes": boxes},
        "semantic": {"weights": "DeepLabV3 ResNet50 COCO_WITH_VOC_LABELS_V1", "classes": classes},
        "opencv": cv2.__version__,
    }
    (folder / "scene.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    evidence = Path(".cache/evidence")
    evidence.mkdir(exist_ok=True)
    save(evidence, "signal-photo.jpg", source)
    save(evidence, "signal-detection.jpg", marked)
    save(evidence, "signal-semantic.jpg", segmentation.overlay(source, mask))
    payload = {"settings": signal.SETTINGS,
               "presets": {}}
    for stress in signal.STRESSES:
        branches, truth = signal.compare(**{**signal.SETTINGS, "stress": stress})
        payload["presets"][stress] = [
            {key: value for key, value in branch.items() if not isinstance(value, np.ndarray)}
            for branch in branches
        ]
        if stress == "Clean":
            error_panels = [segmentation.overlay(branch["photo"], branch["error"][:, :, :3])
                            for branch in branches]
            save(evidence, "signal-errors.jpg", np.hstack(error_panels))
            save(evidence, "signal-truth.png", truth)
    (folder / "guide.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
