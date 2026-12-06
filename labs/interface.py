from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure

from . import console, features, images, segmentation, signal


def upload(label="Upload an image"):
    file = st.file_uploader(label, type=["png", "jpg", "jpeg", "webp", "bmp", "tiff"])
    return images.decode(file.getvalue()) if file is not None else None


def display(columns, collection):
    for column, (title, image) in zip(columns, collection):
        column.image(images.rgb(image), caption=title, width="stretch")


def number(label, minimum, maximum, value):
    return int(st.number_input(label, minimum, maximum, value))


def lab1():
    source = upload()
    source = images.demo() if source is None else source
    h, w = source.shape[:2]
    channels = 1 if source.ndim == 2 else source.shape[2]
    st.caption(f"Array shape: {source.shape} · Height: {h} · Width: {w} · Channels: {channels}")
    st.write("OpenCV stores color as blue, green, red (BGR); the display converts it to RGB. "
             "A grayscale pixel has a single intensity. Array access is [y, x].")
    with st.form("manipulate"):
        a, b, c = st.columns(3)
        with a:
            x = number("Pixel x", 0, w-1, min(65, w-1))
            y = number("Pixel y", 0, h-1, min(65, h-1))
            value = ([number(f"New {channel}", 0, 255, v) for channel, v in
                      zip(("blue", "green", "red"), (25, 70, 255))] if channels == 3
                     else number("New intensity", 0, 255, 255))
        with b:
            left = number("Crop left", 0, w-1, min(20, w-1))
            top = number("Crop top", 0, h-1, min(30, h-1))
            right = number("Crop right (exclusive)", 1, w, min(220, w))
            bottom = number("Crop bottom (exclusive)", 1, h, min(170, h))
        with c:
            width = number("Resize width", 1, 4096, min(w, 220))
            height = number("Resize height", 1, 4096, min(h, 140))
        if not st.form_submit_button("Run image manipulation", type="primary"):
            return
    old, gray, marked, zoom, transformed = images.manipulate(
        source, (x, y), value, (left, top, right, bottom), (width, height)
    )
    st.write(f"Pixel ({x}, {y}): {old} → {value}.")
    display(st.columns(4), zip(["Original", "Grayscale", "Edited pixel marked", "Pixel neighborhood (zoom)"],
                              [source, gray, marked, zoom]))
    display(st.columns(3), zip(["Crop", "Resize", "90° clockwise"], transformed))


def lab2():
    source = upload()
    source, label = images.edge_input() if source is None else (source, "Uploaded image")
    if st.query_params.get("replay") == "street" and label != "Uploaded image":
        source, label = signal.scene(), "Signal street photo · saved settings: Canny 100/200"
    st.caption(label)
    with st.form("edge"):
        low = number("Canny low", 0, 1024, 100)
        high = number("Canny high", 0, 1024, 200)
        if not st.form_submit_button("Run edge detection", type="primary"):
            return
    original, blur, dx, dy, sobel, canny = images.edge_analysis(source, low, high)
    normalized = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    display(st.columns(3), zip(["Original grayscale", "Sobel magnitude (scaled for display)", "Canny edges"],
                              [original, normalized, canny]))
    st.write(f"Sobel maximum: {sobel.max():.1f} · Canny edge pixels: {np.count_nonzero(canny):,}.")
    st.write("Sobel shades gradients by strength, including broad transitions and faint texture. "
             "Canny selects thin ridges and keeps weak pixels only where hysteresis links them to strong edges.")
    with st.expander("Aligned original / Canny inspector"):
        components.html(console.compact(original, canny, "Edge comparison", f"Canny {low}/{high} · Gaussian 3×3"),
                        height=500, scrolling=True)
    with st.expander("Inspect the Gaussian and signed Sobel components"):
        extent = max(1, float(np.abs(dx).max()), float(np.abs(dy).max()))
        display(st.columns(3), zip(["Gaussian 3×3", "Sobel X signed", "Sobel Y signed"],
                                  [blur, (127.5 + 127.5 * dx / extent).astype(np.uint8),
                                   (127.5 + 127.5 * dy / extent).astype(np.uint8)]))
        st.caption("The X/Y images share a symmetric scale. Middle gray is zero derivative.")


def low_contrast_sample():
    return (images.demo() * .25 + 82).astype(np.uint8)


def histogram(planes, labels=("Original", "Global", "Stretch", "CLAHE")):
    fig = Figure(figsize=(10, 3), layout="constrained")
    axis = fig.subplots()
    for plane, name in zip(planes, labels):
        axis.plot(np.arange(256), np.bincount(plane.ravel(), minlength=256) / plane.size, label=name)
    axis.set(xlim=(0, 255), xlabel="Intensity or luma bin", ylabel="Fraction of pixels")
    axis.legend()
    return fig


def lab3():
    source = upload()
    source = low_contrast_sample() if source is None else source
    with st.form("contrast"):
        a, b, c, d = st.columns(4)
        with a:
            clip = st.slider("CLAHE clip limit", .5, 10., 2.)
        with b:
            tiles = number("Tiles per axis", 2, 24, 8)
        with c:
            low = st.slider("Lower stretch percentile", 0., 49., 2.)
        with d:
            high = st.slider("Upper stretch percentile", 51., 100., 98.)
        if not st.form_submit_button("Run contrast adjustment", type="primary"):
            return
    result, planes, endpoints = images.contrast(source, clip, tiles, low, high)
    display(st.columns(4), zip(["Original", "Global equalization", "Contrast stretch", "CLAHE"], result))
    st.pyplot(histogram(planes))
    st.caption(f"Stretch endpoints: {endpoints[0]:.1f}–{endpoints[1]:.1f}. Color histograms measure the working Y channel.")
    st.write("Global equalization remaps by the whole-image cumulative distribution. CLAHE uses "
             "clipped local histograms and smooth tile blending; it can enhance local texture without "
             "pushing the entire image to extremes, but can still reveal noise.")


def lab4():
    a, b = st.columns(2)
    with a:
        first = upload("Upload reference image")
    with b:
        second = upload("Upload second image")
    sample_first, sample_second, affine = images.pair_with_transform()
    verified_pair = first is None and second is None
    first = sample_first if first is None else first
    second = sample_second if second is None else second
    st.caption("Default pair: generated textured card and its rotated, scaled copy.")
    with st.form("features"):
        hessian = number("SURF Hessian threshold", 1, 100000, 400)
        upright = st.checkbox("U-SURF (skip orientation estimation)")
        stress = st.checkbox("Stress test: defocus the transformed sample", disabled=not verified_pair)
        if not st.form_submit_button("Run feature comparison", type="primary"):
            return
    if stress and verified_pair:
        second = cv2.GaussianBlur(second, (13, 13), 3)
    for name, record in features.compare(first, second, hessian, upright, affine if verified_pair else None):
        st.subheader(name)
        if "error" in record:
            remedy = ("The local nonfree binding also failed; see the detector error below."
                      if "Local nonfree build:" in record["error"] else
                      "Build OpenCV with contrib and OPENCV_ENABLE_NONFREE=ON using the README.")
            st.warning(f"{name} is unavailable. {remedy} No SURF result is substituted.")
            with st.expander("Detector error"):
                st.code(record["error"])
            continue
        a_count, b_count, matches = record["counts"]
        st.write(f"Keypoints: {a_count} / {b_count} · Ratio-test matches: {matches} · "
                 f"CPU detection, description and matching: {record['ms']:.1f} ms "
                 "(single run, excludes rendering and validation).")
        if record["geometry"]:
            correct, total = record["geometry"]
            st.write(f"{correct}/{total} matches within 4 px of the known transform. Pink lines miss that tolerance.")
        display(st.columns(2), zip(["Reference keypoints", "Second-image keypoints"], record["keypoints"]))
        st.image(images.rgb(record["matches"]), caption="Up to 35 best matches; ratio 0.75", width="stretch")


@st.cache_data(show_spinner="Downloading or loading LFW and fitting the CPU model…")
def eigenfaces():
    from .pca import run

    return run()


def lab5():
    st.caption("LFW · at least 70 faces per person · resize 0.4 · first run requires dataset download")
    if not st.button("Run eigenface experiment", type="primary"):
        return
    try:
        from .pca import figures

        result = eigenfaces()
    except Exception as error:
        st.error(f"LFW/PCA unavailable: {error}. Check network access to Figshare and the writable "
                 ".cache/sklearn directory; retry after the download succeeds.")
        return
    n, h, w = result["shape"]
    train, test = result["split"]
    st.write(f"**{n} images · {h} × {w} pixels · {len(result['names'])} identities.** "
             f"Training: {train}; test: {test}. Held-out accuracy: {result['report']['accuracy']:.1%}.")
    st.table([{**{"Identity": name}, **result["report"][name]} for name in result["names"]])
    st.write(f"The randomized run retained {result['cumulative'][-1]:.2%} at 150 components. "
             f"The separate exact training spectrum first reached 90% at {result['threshold']} components.")
    labels = {"eigenfaces": "First 12 eigenfaces", "comparison": "First and last three components",
              "variance": "Cumulative explained variance", "misclassifications": "Actual held-out mistakes"}
    for name, figure in figures(result):
        st.subheader(labels[name])
        st.pyplot(figure)


@st.cache_resource
def detector(checkpoint, version):
    from .yolo import Detector

    return Detector(checkpoint)


def lab6():
    from . import yolo

    checkpoints = sorted(Path("runs").glob("detect/*/weights/best.pt"),
                         key=lambda path: path.stat().st_mtime_ns, reverse=True)
    mode = st.selectbox("Checkpoint", ["Pretrained COCO (yolo11n.pt)", *map(str, checkpoints)])
    custom = mode != "Pretrained COCO (yolo11n.pt)"
    street = st.query_params.get("replay") == "street"
    source_mode = st.radio("Input", ["Example image", "Upload image", "Example video",
                                     "Upload video", "Live browser webcam"], horizontal=True)
    source = upload() if source_mode == "Upload image" else None
    video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"]) if source_mode == "Upload video" else None
    confidence = st.slider("Minimum confidence", .01, .95, .25)
    maximum = number("Maximum sampled frames", 1, 50, 12) if "video" in source_mode else 1
    every = number("Sample every Nth frame", 1, 60, 3) if "video" in source_mode else 1
    if source_mode == "Live browser webcam":
        st.caption("Runs inference continuously through streamlit-webrtc when enabled. Stop the stream "
                   "before changing settings. Browser camera permission and HTTPS or localhost are required.")
    run = st.button("Run YOLO11", type="primary")
    if source_mode == "Live browser webcam" and run:
        st.session_state["webcam_enabled"] = True
    if source_mode != "Live browser webcam":
        st.session_state["webcam_enabled"] = False
    if not run and not (source_mode == "Live browser webcam" and st.session_state.get("webcam_enabled")):
        return
    try:
        if (source_mode == "Upload image" and source is None) or (source_mode == "Upload video" and video is None):
            raise ValueError("Choose a file before running the upload mode.")
        model = detector(mode if custom else "yolo11n.pt", Path(mode).stat().st_mtime_ns if custom else 0)
        if source_mode == "Live browser webcam":
            from streamlit_webrtc import webrtc_streamer

            def process(frame):
                import av

                rendered, _, _, forward = model.predict(frame.to_ndarray(format="bgr24"), confidence)
                cv2.putText(rendered, f"Forward: {forward:.1f} ms", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
                return av.VideoFrame.from_ndarray(rendered, format="bgr24")

            webrtc_streamer(key="live-yolo", video_frame_callback=process,
                            media_stream_constraints={"video": True, "audio": False})
            return
        sample = None
        if source_mode.startswith("Example"):
            sample = yolo.custom_example("test", 0)[0] if custom else signal.scene() if street else yolo.fetch_sample()
            st.caption("Held-out synthetic test image 000" if custom else
                       "Signal street photo · replay" if street else "Ultralytics bus photograph")
        observed = []
        if "video" in source_mode:
            frames = st.empty()
            bundled_clip = signal.ASSETS / "street-motion.mp4"
            video_bytes = video.getvalue() if video else (
                bundled_clip.read_bytes() if not custom and bundled_clip.is_file() else None)
            if not video and video_bytes is not None:
                st.caption("Bundled clip: synthetic camera shift on the licensed street still.")
            for index, result in yolo.video_frames(model, video_bytes,
                                                   Path(video.name).suffix if video else ".mp4",
                                                   confidence, every, maximum, sample):
                frames.image(images.rgb(result[0]), caption=f"Source frame {index}", width="stretch")
                observed.append((index, *result[1:]))
            if not observed:
                raise ValueError("No frames were decoded from this video.")
        else:
            annotated, boxes, elapsed, forward = model.predict(sample if source is None else source, confidence)
            st.image(images.rgb(annotated), caption="Annotated image", width=490)
            observed.append((0, boxes, elapsed, forward))
            if custom and source_mode == "Example image":
                from .yolo import held_out_misses

                inspection, missing = held_out_misses(annotated, boxes)
                st.image(images.rgb(inspection), caption="Pink: unmatched ground-truth annotation (IoU ≥ 0.50 required)",
                         width=490)
                st.caption("Missed at displayed confidence: " + (", ".join(missing) or "none"))
        st.table([{"Frame": n, "Detections": len(boxes), "Predict call ms": round(ms, 1),
                   "Model forward ms": round(fw, 1)} for n, boxes, ms, fw in observed])
        st.write([{"Frame": n, "Label": label, "Confidence": round(conf, 3), "xyxy": box}
                  for n, boxes, _, _ in observed for label, conf, box in boxes])
        if custom:
            metrics_path = Path(mode).parents[1] / "lab_metrics.json"
            if metrics_path.is_file():
                st.caption("Recorded training run; metrics use validation split.")
                st.json(metrics_path.read_text(encoding="utf-8"))
    except Exception as error:
        st.error(f"YOLO unavailable for this input: {error}. Install requirements-ml.txt, allow weight/sample "
                 "downloads, or select a local checkpoint; live camera also requires streamlit-webrtc.")


def lab7():
    from .yolo import fetch_sample

    source = upload()
    street = st.query_params.get("replay") == "street"
    scenario = st.selectbox("Example (used when no image is uploaded)",
                            ["Touching objects", "Simple objects", "Natural scene (Ultralytics bus)",
                             "Signal street photo"], index=3 if street else 0)
    method = st.radio("Run", ["Classical comparison", "Semantic DeepLabV3"], horizontal=True,
                      index=1 if street else 0)
    truth = None
    if source is None:
        if scenario.startswith("Natural"):
            try:
                source = fetch_sample()
            except Exception as error:
                st.error(f"Natural scene download failed: {error}. Upload a photo or choose a synthetic example.")
                return
        elif scenario == "Signal street photo":
            source = signal.scene()
        else:
            source, truth = segmentation.example(scenario.startswith("Touching"))
    st.image(images.rgb(source), caption="Segmentation input", width=390)
    h, w = source.shape[:2]
    with st.form("segments"):
        if method.startswith("Classical"):
            a, b, c = st.columns(3)
            with a:
                x = number("Seed x", 0, w-1, min(145 if scenario.startswith("Touching") else 100, w-1))
                y = number("Seed y", 0, h-1, min(125, h-1))
                tolerance = number("Seed intensity tolerance", 0, 255, 25)
            with b:
                block = st.select_slider("Adaptive block size", options=list(range(3, 102, 2)), value=41)
                offset = number("Adaptive C", -30, 30, -6)
                dark = st.checkbox("Dark foreground")
            with c:
                fraction = st.slider("Watershed seed fraction", .1, .98, .82)
                low = number("Canny low", 0, 1024, 45)
                high = number("Canny high", 0, 1024, 110)
        if not st.form_submit_button("Run segmentation", type="primary"):
            return
    if method.startswith("Semantic"):
        try:
            colors, legend = segmentation.semantic(source)
        except Exception as error:
            st.error(f"DeepLabV3 unavailable: {error}. Install matching torch/torchvision builds and allow "
                     "the torchvision checkpoint download into .cache/torch.")
            return
        display(st.columns(2), [("Class mask", colors), ("Semantic overlay", segmentation.overlay(source, colors))])
        for index, name, color in legend:
            swatch = "#%02x%02x%02x" % color
            st.markdown(f"<span style='color:{swatch}'>■</span> {index}: {name}", unsafe_allow_html=True)
        st.caption("No compatible semantic ground-truth mask; IoU is not reported.")
        return
    masks, instances, edge, threshold, count = segmentation.classical(
        source, x, y, tolerance, block, offset, fraction, low, high, dark
    )
    st.caption(f"Otsu threshold: {threshold:.0f} · Watershed foreground markers: {count}.")
    st.write(f"Separated watershed instances with foreground pixels: "
             f"{len(np.unique(instances[np.any(instances, axis=2)], axis=0))}.")
    if truth is not None:
        st.image(truth, caption="Generated binary foreground ground truth", width=280)
    for name, mask in masks.items():
        overlap = segmentation.iou(mask, truth) if truth is not None else None
        st.subheader(name if overlap is None else f"{name} · foreground IoU {overlap:.3f}")
        display(st.columns(2), [("Mask", mask), ("Overlay", segmentation.overlay(source, instances if name == "Watershed" else mask))])
    st.image(edge, caption="Raw Canny boundaries before morphological closing", width=360)


PAGES = [lab1, lab2, lab3, lab4, lab5, lab6, lab7]
