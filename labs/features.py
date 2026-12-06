import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .images import gray

NATIVE = Path(".cache/surf/install/python")


def measurement(first, second, detector, norm, transform=None):
    a, b = gray(first), gray(second)
    start = perf_counter()
    k1, d1 = detector.detectAndCompute(a, None)
    k2, d2 = detector.detectAndCompute(b, None)
    matches = []
    if d1 is not None and d2 is not None and len(d2) >= 2:
        neighbors = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
        matches = [p[0] for p in neighbors if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    elapsed = (perf_counter() - start) * 1000
    rich = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    ranked = sorted(matches, key=lambda match: match.distance)
    view = cv2.drawMatches(first, k1, second, k2, ranked[:35], None,
                           matchColor=(65, 235, 190), flags=2)
    geometry = None
    if transform is not None and matches:
        source = np.float32([k1[match.queryIdx].pt for match in ranked])[None, :, :]
        actual = np.float32([k2[match.trainIdx].pt for match in ranked])
        good = np.linalg.norm(cv2.transform(source, transform)[0] - actual, axis=1) <= 4
        geometry = (int(good.sum()), len(ranked))
        view = cv2.drawMatches(first, k1, second, k2, ranked[:35], None,
                               matchColor=(65, 235, 190), matchesMask=good[:35].astype(int).tolist(), flags=2)
        for valid, match in zip(good[:35], ranked[:35]):
            if not valid:
                x, y = k1[match.queryIdx].pt
                u, v = k2[match.trainIdx].pt
                cv2.line(view, (round(x), round(y)), (round(u) + first.shape[1], round(v)),
                         (115, 99, 255), 1, cv2.LINE_AA)
    return {
        "counts": (len(k1), len(k2), len(matches)),
        "ms": elapsed,
        "keypoints": [cv2.drawKeypoints(im, kp, None, (70, 225, 80), rich)
                      for im, kp in [(first, k1), (second, k2)]],
        "matches": view, "geometry": geometry,
    }


def create_surf(hessian, upright):
    return cv2.xfeatures2d.SURF_create(hessianThreshold=hessian, upright=upright)


def native_surf(first, second, hessian, upright, transform):
    # Keep the wheel's video codecs available in the main application process.
    env = dict(os.environ, PYTHONPATH=str(NATIVE.resolve()))
    with TemporaryDirectory(dir=NATIVE.parent.parent) as folder:
        files = Path(folder)
        np.savez(files / "in.npz", first=first, second=second,
                 transform=np.empty(0) if transform is None else transform)
        result = subprocess.run(
            [sys.executable, "-m", "labs.features", folder, str(hessian), str(int(upright))],
            env=env, capture_output=True, text=True, timeout=120,
        )
        if result.returncode:
            raise ValueError(result.stderr.strip() or result.stdout.strip())
        with np.load(files / "out.npz") as record:
            return {"counts": record["counts"].tolist(), "ms": float(record["ms"].item()),
                    "keypoints": [record["k1"], record["k2"]], "matches": record["matches"],
                    "geometry": record["geometry"].tolist() or None}


def compare(first, second, hessian=400, upright=False, transform=None):
    try:
        result = measurement(first, second, create_surf(hessian, upright), cv2.NORM_L2, transform)
    except (AttributeError, cv2.error) as error:
        result = {"error": str(error)}
        if (NATIVE / "cv2").is_dir():
            try:
                result = native_surf(first, second, hessian, upright, transform)
            except (OSError, ValueError, subprocess.TimeoutExpired) as native_error:
                result["error"] += f"\nLocal nonfree build: {native_error}"
    yield "U-SURF" if upright else "SURF", result
    for name, factory, norm in [
        ("SIFT", cv2.SIFT_create, cv2.NORM_L2), ("ORB", cv2.ORB_create, cv2.NORM_HAMMING)
    ]:
        yield name, measurement(first, second, factory(), norm, transform)


if __name__ == "__main__":
    directory, threshold, upright = sys.argv[1:]
    path = Path(directory)
    with np.load(path / "in.npz") as inputs:
        transform = inputs["transform"]
        found = measurement(inputs["first"], inputs["second"],
                            create_surf(int(threshold), bool(int(upright))), cv2.NORM_L2,
                            transform if transform.size else None)
    np.savez(path / "out.npz", counts=found["counts"], ms=found["ms"], k1=found["keypoints"][0],
             k2=found["keypoints"][1], matches=found["matches"], geometry=found["geometry"] or [])
