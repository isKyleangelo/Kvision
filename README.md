# CSST106 Perception and Computer Vision

One Streamlit application for the seven numbered laboratory handouts, using the model named inside the Lab 6 handout (YOLO11n, not the older model name in its filename).

## Setup and launch

Use 64-bit Python 3.12. On Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -r requirements-ml.txt   # Labs 6 and 7 semantic mode
.venv/Scripts/python.exe -m streamlit run app.py
```

On Linux or macOS, use `python3.12` to create the environment and `.venv/bin/python` in place of the Windows interpreter path. Use mutually compatible torch and torchvision builds for the target platform. The CPU defaults do not require a GPU. Browser webcam is optional: install `streamlit-webrtc`, select Live browser webcam, click Run YOLO11 and start the camera widget. Use localhost or HTTPS and grant browser camera access. The sample video does not need a camera.

## Lab index

| Lab | Page | Default input |
| --- | --- | --- |
| 01 | Image Manipulation | Generated textured card |
| 02 | Edge Detection | Local `input.jpg`, if present; otherwise the generated card |
| 03 | Histogram Equalization and Contrast Adjustment | Low-contrast generated card |
| 04 | SURF Feature Detection and Matching | Generated card and its rotated/scaled copy |
| 05 | PCA and Eigenfaces | LFW, downloaded on first run |
| 06 | YOLO11 Object Detection and Custom Training | Ultralytics bus photo, sample video, or held-out synthetic shape image |
| 07 | Image Segmentation | Generated touching disks, simple objects, or Ultralytics bus photo |

Launch on CPU and click each page's **Run** button. Uploaded images remain in the app session; video uploads are decoded from a temporary file under the ignored cache and removed afterward. Image uploads accept common 8-bit RGB and grayscale formats. A failure to obtain one model does not prevent visiting other pages.

## Genuine SURF

The normal OpenCV wheel runs SIFT and ORB. Normal contrib wheels also typically exclude SURF even if the factory exists. To run SURF and U-SURF use matching OpenCV/contrib 4.12.0 source, CMake, and a C++ toolchain, with `OPENCV_ENABLE_NONFREE=ON`. On Windows with Visual Studio Community 2026 (C++ desktop workload and CMake):

```powershell
./scripts/build-surf.ps1
.venv/Scripts/python.exe -m streamlit run app.py
```

Pass `-CMake <path-to-cmake.exe>` if CMake is not on PATH, or `-Generator 'Visual Studio 17 2022'` on VS 2022. The script builds and probes an isolated binding. Lab 4 automatically uses it in a subprocess when the normal wheel cannot create SURF. The main app keeps the standard wheel and its video codecs.

## Models, assets and runs

- LFW downloads to `.cache/sklearn` via scikit-learn. Run the commented standalone Lab 5 entry point with `python -m labs.pca`; figures and metrics go to `.cache/pca`. The SVC sees only training projections, and the larger variance analysis also uses only training data.
- YOLO11 downloads `yolo11n.pt` into the repo root on first use. The documented example photo downloads into `.cache/bus.jpg`. The generated example video animates that photo (or the held-out custom example); video mode samples frames and displays frame-level results rather than exporting a new video.
- Torchvision caches DeepLabV3 weights in `.cache/torch/checkpoints`. Run semantic mode on the natural scene for the pretrained demo. Semantic IoU is not calculated without compatible pixel labels.
- The synthetic shape dataset uses deterministic seeds and annotations generated directly from the drawing bounds. It is an original teaching example with 32 train, 8 validation, and 8 disjoint test images. It contains two simple bright shapes on low-noise backgrounds and is not representative of real-world detection.

From the activated environment (or substitute the full virtual-environment interpreter path):

```powershell
python -m labs.yolo data
python -m labs.yolo train --device cpu --epochs 25 --imgsz 160 --name shapes-submission
python -m labs.yolo val --device cpu --imgsz 160 --split test --checkpoint runs/detect/shapes-submission/weights/best.pt
# Handout configuration; use an available GPU device if desired:
python -m labs.yolo train --device cpu --epochs 100 --imgsz 640
```

Training creates `lab_metrics.json` alongside each run and keeps validation separate from the final test command. Select a run's best checkpoint in Lab 6, then choose Example image to run on test image 000. If the run name gets a numeric suffix, use that run's checkpoint. Checkpoints and inputs are not checked in.

## Evidence and report

Install `requirements-report.txt`, then render the report and separate A4 handwritten answers guide:

```powershell
python -m checks.pages
python -m checks.evidence classic
python -m labs.pca
python -m checks.evidence detection
python -m checks.evidence custom
python -m checks.evidence semantic
python -m report.build
```

Build the native SURF binding before `checks.evidence classic` to include genuine SURF results. Optional browser capture: install Playwright (`python -m pip install playwright`), start the app, then run `python -m checks.browser` with Microsoft Edge installed. The printable files go to [output/pdf](output/pdf/); editable narrative is [report/content.json](report/content.json) and layout is [report/build.py](report/build.py). The main PDF and evidence stay local because they may contain third-party photographs; regenerate them after cloning. See [verification](report/verification.json) for this submission's actual runs.

## Attribution

The numbered CSST106 handouts informed the assignment. LFW is by Huang et al. and the original photographs retain their respective rights ([dataset](https://vis-www.cs.umass.edu/lfw/)). The YOLO11n checkpoint and [bus image](https://ultralytics.com/images/bus.jpg) come from [Ultralytics](https://docs.ultralytics.com/models/yolo11/); see Ultralytics licensing for its code/weights. DeepLabV3 ResNet-50 COCO_WITH_VOC_LABELS_V1 is provided by [Torchvision](https://pytorch.org/vision/stable/models/deeplabv3.html). The textured cards, custom annotations and classical segmentation masks are generated by this project.
