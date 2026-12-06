from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(4)


def decode(data):
    if not data or len(data) > 25 * 1024**2:
        raise ValueError("Choose a non-empty image under 25 MB.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8:
        raise ValueError("Choose a readable 8-bit PNG, JPEG, or WebP image.")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def rgb(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def demo():
    rng = np.random.default_rng(106)
    image = rng.integers(20, 65, (280, 440, 3), dtype=np.uint8)
    for _ in range(105):
        x, y = map(int, rng.integers([8, 8], [432, 272]))
        color = tuple(map(int, rng.integers(75, 245, 3)))
        cv2.circle(image, (x, y), int(rng.integers(2, 15)), color, -1)
    cv2.rectangle(image, (22, 35), (205, 160), (170, 112, 40), -1)
    cv2.putText(image, "CSST106", (37, 107), cv2.FONT_HERSHEY_DUPLEX, 0.95,
                (255, 255, 255), 2, cv2.LINE_AA)
    return image


def edge_input():
    path = Path("input.jpg")
    return (decode(path.read_bytes()), "Handout input.jpg") if path.is_file() else (
        demo(), "Generated textured card (substitute for input.jpg)"
    )


def pair_with_transform():
    first = demo()
    h, w = first.shape[:2]
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), 17, 0.91)
    return first, cv2.warpAffine(first, transform, (w, h)), transform


def pair():
    first, second, _ = pair_with_transform()
    return first, second


def manipulate(image, point, value, bounds, size):
    h, w = image.shape[:2]
    x, y = point
    left, top, right, bottom = bounds
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Pixel coordinates are outside the image.")
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("The crop needs positive width and height within the image.")
    if not all(1 <= n <= 4096 for n in size):
        raise ValueError("Resize dimensions must be between 1 and 4096.")
    edited = image.copy()
    previous = edited[y, x].tolist()
    edited[y, x] = value
    marked = cv2.cvtColor(edited, cv2.COLOR_GRAY2BGR) if edited.ndim == 2 else edited.copy()
    cv2.circle(marked, (x, y), 7, (0, 255, 255), 1)
    zoom = edited[max(0, y-5):y+6, max(0, x-5):x+6]
    return previous, gray(image), marked, cv2.resize(zoom, (143, 143), interpolation=cv2.INTER_NEAREST), (
        edited[top:bottom, left:right],
        cv2.resize(edited, size),
        cv2.rotate(edited, cv2.ROTATE_90_CLOCKWISE),
    )


def edge_analysis(image, low=100, high=200):
    if not 0 <= low < high:
        raise ValueError("Canny requires 0 ≤ low < high.")
    original = gray(image)
    blur = cv2.GaussianBlur(original, (3, 3), 0)
    dx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    return original, blur, dx, dy, cv2.magnitude(dx, dy), cv2.Canny(blur, low, high)


def edges(image, low=100, high=200):
    original, _, _, _, magnitude, canny = edge_analysis(image, low, high)
    return original, magnitude, canny


def contrast(image, clip=2., tiles=8, lower=2., upper=98.):
    if not 0 <= lower < upper <= 100:
        raise ValueError("Stretch requires 0 ≤ lower percentile < upper percentile ≤ 100.")
    color = image.ndim == 3
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb) if color else None
    plane = yuv[:, :, 0].copy() if color else image
    lo, hi = np.percentile(plane, [lower, upper])
    stretched = plane.copy() if hi <= lo else np.clip((plane - lo) * 255 / (hi - lo), 0, 255).astype("uint8")
    planes = [plane, cv2.equalizeHist(plane), stretched,
              cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(plane)]
    results = [image]
    for adjusted in planes[1:]:
        if color:
            yuv[:, :, 0] = adjusted
            adjusted = cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)
        results.append(adjusted)
    return results, planes, (lo, hi)
