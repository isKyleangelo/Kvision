"""Capture actual rendered results and verify representative upload/error paths."""
import argparse
from pathlib import Path

import cv2
from playwright.sync_api import sync_playwright

from labs.images import demo, gray

RUNS = [
    ("Run image manipulation", "Edited pixel marked"),
    ("Run edge detection", "Canny edge pixels"),
    ("Run contrast adjustment", "Stretch endpoints"),
    ("Run feature comparison", "Reference keypoints"),
    ("Run eigenface experiment", "Held-out accuracy"),
    ("Run YOLO11", "Annotated image"),
    ("Run segmentation", "Watershed foreground markers"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labs", type=int, nargs="*", default=list(range(1, 8)))
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    output = Path(".cache/evidence")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 950})
        page.set_default_timeout(120000)
        page.goto(args.url)
        page.get_by_role("heading", name="Kvision", exact=True, level=1).wait_for()
        page.get_by_role("link", name="Start with image manipulation").click()
        page.wait_for_url("**/lab-1")
        page.get_by_role("heading", name="Image Manipulation", exact=True).wait_for()
        page.get_by_role("link", name="Overview").click()
        page.get_by_role("heading", name="Kvision", exact=True, level=1).wait_for()
        for n in args.labs:
            button, marker = RUNS[n - 1]
            page.goto(f"{args.url}/lab-{n}")
            page.get_by_role("button", name=button).click()
            page.get_by_text(marker, exact=False).first.wait_for(timeout=180000)
            page.locator('[data-testid="stImage"] img').first.wait_for()
            page.wait_for_function(
                "() => [...document.querySelectorAll('[data-testid=stImage] img')].every(i => i.complete)"
            )
            reference = page.get_by_text(marker, exact=False).first
            reference.scroll_into_view_if_needed()
            if n == 7:
                page.get_by_role("heading", name="Otsu · foreground IoU", exact=False).first.evaluate(
                    "(heading) => heading.scrollIntoView({block: 'start'})"
                )
            page.screenshot(path=output / f"ui-lab{n}.png", timeout=120000)
            print(f"Lab {n} verified in browser.", flush=True)
        if 1 in args.labs:
            page.goto(f"{args.url}/lab-1")
            # Upload via the browser file input, not by calling the processing module.
            data = cv2.imencode(".png", gray(demo()))[1].tobytes()
            page.locator('input[type="file"]').set_input_files(
                {"name": "gray.png", "mimeType": "image/png", "buffer": data}
            )
            page.get_by_text("Channels: 1", exact=False).wait_for()
            page.get_by_role("button", name=RUNS[0][0]).click()
            page.get_by_text("Edited pixel marked").wait_for()
            page.locator('input[type="file"]').set_input_files(
                {"name": "broken.png", "mimeType": "image/png", "buffer": b"broken"}
            )
            page.get_by_text("Choose a readable 8-bit", exact=False).wait_for()
            print("Browser grayscale upload and invalid image verified.", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
