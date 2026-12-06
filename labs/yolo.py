import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import cv2
import numpy as np

from .images import decode

CACHE = Path(".cache")
DATA = CACHE / "shapes"
TEST_IMAGE = DATA / "images/test/000.png"
COCO_SAMPLE = "https://ultralytics.com/images/bus.jpg"


def configure():
    config = (CACHE / "ultralytics").resolve()
    config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config))


def fetch_sample():
    from urllib.request import urlopen

    path = CACHE / "bus.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(COCO_SAMPLE, timeout=20) as response:
            contents = response.read(10 * 1024**2)
        decode(contents)
        path.write_bytes(contents)
    return decode(path.read_bytes())


def custom_example(split, index):
    rng = np.random.default_rng({"train": 106, "val": 206, "test": 306}[split] + index * 13)
    size = 224
    image = rng.integers(8, 45, (size, size, 3), dtype=np.uint8)
    labels = []
    for cls, x0 in enumerate((8, 118)):
        if index % 2:
            x0 = 126 - x0
        x, y = int(x0 + rng.integers(0, 28)), int(rng.integers(15, 150))
        span = int(rng.integers(38, 67))
        color = [int(rng.integers(90, 255)) for _ in range(3)]
        if cls == 0:
            center = (x + span // 2, y + span // 2)
            cv2.circle(image, center, span // 2, color, -1)
            x1, y1 = center[0] + span // 2, center[1] + span // 2
        else:
            x1, y1 = x + span, y + span
            cv2.rectangle(image, (x, y), (x1, y1), color, -1)
        values = [(x+x1+1)/(2*size), (y+y1+1)/(2*size), (x1-x+1)/size, (y1-y+1)/size]
        labels.append(f"{cls} " + " ".join(f"{v:.7f}" for v in values))
    return image, labels


def held_out_misses(annotated, boxes):
    """Compare the supplied output with example 000's generated YOLO annotations."""
    reference, labels = custom_example("test", 0)
    height, width = reference.shape[:2]
    output = annotated.copy()
    missing = []
    for line in labels:
        category, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        known = [round((cx - w / 2) * width), round((cy - h / 2) * height),
                 round((cx + w / 2) * width), round((cy + h / 2) * height)]
        name = ("circle", "square")[int(category)]
        x1, y1, x2, y2 = known
        expected_area = (x2 - x1) * (y2 - y1)
        overlaps = []
        for label, _, (a, b, c, d) in boxes:
            if label == name:
                intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
                union = expected_area + (c - a) * (d - b) - intersection
                overlaps.append(intersection / union if union else 0)
        if max(overlaps, default=0) < .5:
            missing.append(name)
            cv2.rectangle(output, (x1, y1), (x2, y2), (135, 120, 255), 2)
            cv2.putText(output, f"missed {name}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        .42, (135, 120, 255), 1, cv2.LINE_AA)
    return output, missing


def dataset():
    for split, count in {"train": 32, "val": 8, "test": 8}.items():
        images, labels = (DATA / group / split for group in ("images", "labels"))
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image, annotation = custom_example(split, index)
            cv2.imwrite(str(images / f"{index:03}.png"), image)
            (labels / f"{index:03}.txt").write_text("\n".join(annotation) + "\n", encoding="utf-8")
    config = DATA / "data.yaml"
    root = json.dumps(DATA.resolve().as_posix())
    config.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                      "nc: 2\nnames: [circle, square]\n", encoding="utf-8")
    return config.resolve()


class Detector:
    def __init__(self, checkpoint):
        configure()
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = YOLO(checkpoint)
        self.imgsz = int(self.model.overrides.get("imgsz", 640))
        self.lock = Lock()

    def predict(self, image, confidence):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        with self.lock:
            started = perf_counter()
            result = self.model.predict(image, conf=confidence, imgsz=self.imgsz,
                                        device="cpu", verbose=False)[0]
            elapsed = (perf_counter() - started) * 1000
            summary = [(result.names[int(c)], float(s), [round(v) for v in box])
                       for c, s, box in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy.tolist())]
            return result.plot(), summary, elapsed, result.speed.get("inference", 0)


def sample_video(path, photo=None):
    photo = custom_example("test", 0)[0] if photo is None else photo
    base = cv2.resize(photo, (512, 384))
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (512, 384))
    if not video.isOpened():
        raise ValueError("OpenCV could not encode the sample MP4.")
    try:
        for i in range(30):
            frame = np.roll(base, i - 15, axis=1)
            video.write(frame)
    finally:
        video.release()


def video_frames(detector, data, suffix, confidence, every, maximum, sample=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as folder:
        file = Path(folder) / ("source" + suffix)
        if data is None:
            sample_video(file, sample)
        else:
            file.write_bytes(data)
        cap = cv2.VideoCapture(str(file))
        try:
            if not cap.isOpened():
                raise ValueError("Video could not be decoded. Try an MP4 with H.264 encoding.")
            for index in range(maximum * every):
                ok, frame = cap.read()
                if not ok:
                    break
                if index % every == 0:
                    yield index, detector.predict(frame, confidence)
        finally:
            cap.release()


def metrics(result):
    return {key: float(getattr(result.box, key)) for key in ("mp", "mr", "map50", "map")}


def main():
    parser = argparse.ArgumentParser(description="Generate original shape data, train YOLO11n, or evaluate.")
    parser.add_argument("action", choices=["data", "train", "val"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--name", default="shapes")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    data = dataset()
    if args.action == "data":
        print(data)
        return
    configure()
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.action == "train":
        from ultralytics.models.yolo.detect import DetectionTrainer

        class LabDetectionTrainer(DetectionTrainer):
            def read_results_csv(self):
                # Checkpoint metrics need only this small numeric CSV, not a native Polars reader.
                try:
                    with self.csv.open(newline="", encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                except FileNotFoundError:
                    return {}
                if not rows:
                    return {}
                return {key.strip(): [float(row[key]) for row in rows] for key in rows[0]}

        started = perf_counter()
        model = YOLO(str(args.checkpoint or "yolo11n.pt"))
        result = model.train(trainer=LabDetectionTrainer, data=str(data), epochs=args.epochs,
                             imgsz=args.imgsz, device=args.device,
                             project=str(Path("runs/detect").resolve()), name=args.name, workers=0,
                             batch=8, plots=False, amp=False, seed=106, verbose=False)
        path = Path(model.trainer.save_dir) / "lab_metrics.json"
        summary = {"epochs": args.epochs, "imgsz": args.imgsz, "device": args.device,
                   "seconds": perf_counter()-started, "validation": metrics(result)}
    else:
        path = CACHE / f"yolo_{args.split}_metrics.json"
        checkpoint = args.checkpoint or Path("runs/detect/shapes/weights/best.pt")
        model = YOLO(str(checkpoint))
        result = model.val(data=str(data), split=args.split, imgsz=args.imgsz, device=args.device,
                           workers=0, batch=8, plots=False, verbose=False)
        summary = {"split": args.split, "imgsz": args.imgsz, "checkpoint": str(checkpoint), **metrics(result)}
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
