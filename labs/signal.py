"""Shared inputs and computations for the Signal Lab guided experiment."""
from pathlib import Path

import cv2
import numpy as np

from .images import contrast, edges
from .segmentation import classical, iou

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "signal"
SETTINGS = {"clip": 3.0, "tiles": 8, "stress": "Clean", "low": 100, "high": 200}
STRESSES = ("Clean", "Defocus", "Sensor noise", "Uneven light")


def scene():
    image = cv2.imread(str(ASSETS / "scene.jpg"))
    if image is None:
        raise OSError("The bundled street photo is missing. Restore assets/signal/scene.jpg.")
    return image


def target(stress):
    height, width = 350, 600
    truth = np.zeros((height, width), np.uint8)
    cv2.circle(truth, (240, 175), 87, 255, -1)
    cv2.circle(truth, (375, 175), 87, 255, -1)
    cv2.rectangle(truth, (65, 105), (110, 247), 255, -1)
    cv2.rectangle(truth, (497, 105), (552, 247), 255, -1)
    x = np.linspace(-1, 1, width)[None, :]
    y = np.linspace(-1, 1, height)[:, None]
    rng = np.random.default_rng(106)
    plate = 86 + 19 * x + 6 * y + 32 * (truth > 0) + rng.normal(0, 1.6, truth.shape)
    if stress == "Defocus":
        plate = cv2.GaussianBlur(plate, (23, 23), 5)
    elif stress == "Sensor noise":
        plate += rng.normal(0, 14, truth.shape)
    elif stress == "Uneven light":
        plate += 31 * np.exp(-((x - .55) ** 2 + (y + .1) ** 2) * 6)
    elif stress != "Clean":
        raise ValueError("Unknown stress preset.")
    return np.clip(plate, 0, 255).astype(np.uint8), truth


def color_mask(mask, bgr):
    output = np.zeros((*mask.shape, 4), np.uint8)
    output[mask > 0] = (*bgr, 255)
    return output


def compare(clip=3.0, tiles=8, stress="Clean", low=100, high=200):
    untouched, truth = target(stress)
    enhanced = contrast(untouched, clip, tiles)[0][-1]
    branches = []
    for image in (untouched, enhanced):
        _, _, canny = edges(image, low, high)
        masks, _, _, cutoff, markers = classical(image, 240, 175, low=low, high=high)
        mask = masks["Otsu"]
        missed = (truth > 0) & (mask == 0)
        extra = (truth == 0) & (mask > 0)
        errors = color_mask(missed, (144, 116, 255))
        errors[extra] = (255, 184, 69, 255)
        branches.append({"photo": image, "edge": color_mask(canny, (118, 237, 215)),
                         "mask": color_mask(mask, (129, 211, 171)), "error": errors,
                         "iou": round(iou(mask, truth), 5), "missed": int(missed.sum()),
                         "extra": int(extra.sum()), "edge_pixels": int(np.count_nonzero(canny)),
                         "cutoff": int(cutoff), "markers": markers})
    return branches, truth
