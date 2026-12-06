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
    parser.add_argument("--visual-only", action="store_true", help="Check the desktop and mobile console flows")
    args = parser.parse_args()
    output = Path(".cache/evidence")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 950})
        page.set_default_timeout(120000)
        page.goto(args.url)
        page.get_by_role("heading", name="Kvision", level=1).wait_for()
        page.locator('.signal-card[href="/lab-1"]').click()
        page.wait_for_url("**/lab-1")
        page.get_by_role("heading", name="Image Manipulation", exact=True).wait_for()
        page.get_by_role("link", name="Image console").click()
        page.get_by_role("heading", name="Kvision", level=1).wait_for()
        scene = page.frame_locator("iframe").first
        scene.get_by_role("button", name="Play sequence").click()
        scene.get_by_role("button", name="02 Edges").click()
        assert scene.get_by_role("button", name="Play sequence").is_visible()
        divider = scene.get_by_role("slider", name="Before and after divider")
        divider.focus()
        divider.press("ArrowRight")
        assert int(divider.input_value()) == 16
        presets = scene.get_by_role("combobox", name="Canny thresholds")
        presets.select_option(label="50 / 100")
        assert "40,100" not in scene.locator("#status").inner_text()
        assert int(divider.input_value()) == 16
        presets.select_option(label="100 / 200")
        scene.get_by_text("40,100 edge pixels", exact=False).wait_for()
        assert scene.locator(".inspector").evaluate(
            "(element) => element.offsetHeight <= element.ownerDocument.documentElement.clientHeight"
        ), "Desktop inspector clips controls"
        scene.get_by_role("button", name="03 Boxes").click()
        scene.get_by_role("checkbox", name="person (2)").uncheck()
        assert scene.locator(".box:visible").count() == 1
        scene.get_by_role("checkbox", name="person (2)").check()
        scene.get_by_role("button", name="04 Mask").click()
        scene.get_by_text("bus", exact=True).wait_for()
        scene.get_by_role("button", name="Inspect pixels").click()
        probe = scene.locator("#probe-surface")
        probe.press("ArrowRight")
        assert scene.locator("#probe-coordinate").inner_text() == "Pixel 561, 315"
        assert scene.locator("#probe-color").inner_text().startswith("RGB ")
        assert scene.locator("#probe-output").inner_text() == "bus"
        page.locator('[data-testid="stMain"]').evaluate("(element) => element.scrollTo({top: 0})")
        page.screenshot(path=output / "ui-signal-home.png")
        probe.press("Escape")
        assert divider.is_enabled()
        page.get_by_role("link", name="Guided demo").click()
        page.wait_for_url("**/compare?replay=baseline")
        page.get_by_text("CLAHE improved", exact=False).wait_for()
        page.get_by_role("button", name="Run both pipelines").click()
        comparison = page.frame_locator("iframe").first
        comparison.get_by_role("button", name="Errors").click()
        comparison.get_by_text("Missed foreground").wait_for()
        page.locator(".st-key-signal-guide-console").evaluate("(element) => element.scrollIntoView({block: 'start'})")
        page.screenshot(path=output / "ui-signal-guide.png")
        page.get_by_role("link", name="Noise replay").click()
        page.wait_for_url("**/compare?replay=noise")
        page.get_by_text("Displayed: Sensor noise", exact=False).wait_for()
        page.go_back()
        page.get_by_text("Displayed: Clean", exact=False).wait_for()
        page.goto(f"{args.url}/lab-2?replay=street")
        page.get_by_text("Signal street photo", exact=False).wait_for()
        page.get_by_role("button", name="Run edge detection").click()
        page.get_by_text("40,100", exact=False).wait_for()
        print("Opening sequence, replay URLs, browser history and guided comparison passed.", flush=True)
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce", has_touch=True)
        mobile.goto(args.url)
        mobile.get_by_role("heading", name="Kvision", level=1).wait_for()
        assert mobile.locator(".signal-gallery").evaluate(
            "(gallery) => getComputedStyle(gallery).gridTemplateColumns.split(' ').length") == 1
        reduced = mobile.frame_locator("iframe").first
        reduced.get_by_role("button", name="02 Edges").tap()
        assert reduced.locator("#right").evaluate("(plane) => getComputedStyle(plane).transitionDuration") == "0s"
        reduced.get_by_role("button", name="Inspect pixels").tap()
        reduced.locator("#probe-surface").tap(position={"x": 125, "y": 75})
        assert reduced.locator("#probe-color").inner_text().startswith("RGB ")
        assert reduced.locator(".inspector").evaluate(
            "(element) => element.offsetHeight <= element.ownerDocument.documentElement.clientHeight"
        ), "Mobile inspector clips controls"
        mobile.screenshot(path=output / "ui-signal-mobile.png")
        mobile.close()
        for n in (() if args.visual_only else args.labs):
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
        if 1 in args.labs and not args.visual_only:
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
