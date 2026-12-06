from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .images import gray


def example(touching=False):
    h, w = 250, 390
    truth = np.zeros((h, w), np.uint8)
    centers = [(145, 125), (245, 125)] if touching else [(100, 125), (265, 125)]
    for center in centers:
        cv2.circle(truth, center, 61, 255, -1)
    background = np.broadcast_to(np.linspace(22, 100, w), (h, w))
    noise = np.random.default_rng(106).normal(0, 2, truth.shape)
    image = np.clip(background + (truth > 0) * 135 + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), truth


def overlay(image, mask):
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask.ndim == 2 else mask
    occupied = colored.any(axis=2)
    if mask.ndim == 2:
        colored[occupied] = (40, 195, 245)
    return np.where(occupied[:, :, None], cv2.addWeighted(bgr, .55, colored, .45, 0), bgr)


def iou(mask, truth):
    a, b = mask != 0, truth != 0
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else None


def classical(image, x, y, tolerance=25, block=41, offset=-6, distance=.82, low=45, high=110,
              dark=False):
    original = gray(image)
    blurred = cv2.GaussianBlur(original, (5, 5), 0)
    binary_type = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    threshold, otsu = cv2.threshold(blurred, 0, 255, binary_type | cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     binary_type, block, offset)
    h, w = original.shape
    if not (0 <= x < w and 0 <= y < h and 0 <= low < high):
        raise ValueError("Use a seed within the image and Canny low < high.")
    flood_mask = np.zeros((h+2, w+2), np.uint8)
    cv2.floodFill(blurred.copy(), flood_mask, (x, y), 0, tolerance, tolerance,
                  4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
    grown = flood_mask[1:-1, 1:-1]
    dt = cv2.distanceTransform(otsu, cv2.DIST_L2, 5)
    seeds = (dt > dt.max() * distance).astype(np.uint8)
    count, markers = cv2.connectedComponents(seeds)
    markers += 1
    markers[(otsu > 0) & (seeds == 0)] = 0
    cv2.watershed(cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR), markers)
    # Preserve instance labels, but evaluate their foreground union against binary truth.
    watershed = ((markers > 1) & (otsu > 0)).astype(np.uint8) * 255
    instances = np.zeros((h, w, 3), np.uint8)
    for label in range(2, count + 1):
        instances[(markers == label) & (otsu > 0)] = label_color(label)
    edge = cv2.Canny(blurred, low, high)
    closed = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 40]
    fill = np.zeros_like(edge)
    cv2.drawContours(fill, contours, -1, 255, cv2.FILLED)
    masks = {"Otsu": otsu, "Adaptive": adaptive, "Seed growing": grown,
             "Watershed": watershed, "Canny contour fill": fill}
    return masks, instances, edge, threshold, count - 1


def label_color(index):
    return tuple(int((index * step + 43) % 192 + 60) for step in (73, 113, 151))


@lru_cache(maxsize=1)
def semantic_model():
    import torch
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.hub.set_dir(str(Path(".cache/torch").resolve()))
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    return deeplabv3_resnet50(weights=weights).eval(), weights


def semantic(image):
    import torch
    from PIL import Image

    from .images import rgb

    model, weights = semantic_model()
    source = Image.fromarray(rgb(image)).convert("RGB")
    batch = weights.transforms()(source).unsqueeze(0)
    with torch.inference_mode():
        logits = model(batch)["out"]
        logits = torch.nn.functional.interpolate(logits, image.shape[:2], mode="bilinear",
                                                 align_corners=False)
    labels = logits.argmax(1)[0].numpy()
    palette = np.array([(0, 0, 0)] + [label_color(i) for i in range(1, 21)], np.uint8)
    legend = [(int(i), weights.meta["categories"][i], tuple(int(v) for v in palette[i][::-1]))
              for i in np.unique(labels)]
    return palette[labels], legend
