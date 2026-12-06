# Kvision

Kvision is the CSST106 Perception and Computer Vision submission. All seven local handouts were read and numbered by filename. Lab 6 uses YOLO11n as specified inside the handout.

## Two-minute instructor route

1. **0:00–0:30:** In the image console, switch Canny thresholds, then activate **Inspect pixels**. Move the probe with a mouse, tap a pixel, or use the arrow keys to read its RGB values and processing label. The homepage uses saved results; no model is initialized there.
2. **0:30–1:15:** Open [the guided comparison](http://localhost:8501/compare?replay=baseline). Switch between Intensity, Canny, and Errors. Then open the [sensor-noise replay](http://localhost:8501/compare?replay=noise) to see why IoU and missed foreground can move in opposite directions.
3. **1:15–2:00:** Use [Lab 2's street replay](http://localhost:8501/lab-2?replay=street), [Lab 6's YOLO replay](http://localhost:8501/lab-6?replay=street), or [Lab 7's semantic replay](http://localhost:8501/lab-7?replay=street) and click **Run** to reproduce the saved example. Other labs use their default handout settings at their numbered links.

**No connection available?** Download and open [the offline street console](output/signal-scene.html) and [the offline baseline comparison](output/signal-comparison.html) in a browser. They are self-contained and support scrubbing, comparison, and zoom without Python. Live model runs and arbitrary parameter changes need the app. See [asset provenance](assets/signal/PROVENANCE.md).

## Setup and launch

Use 64-bit Python 3.12. On Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

On Linux or macOS, use `python3.12` to create the environment and `.venv/bin/python` in place of the Windows interpreter path. Use mutually compatible torch and torchvision builds for the target platform. The CPU defaults do not require a GPU. Browser webcam is optional: install `streamlit-webrtc`, select Live browser webcam, click Run YOLO11 and start the camera widget. Use localhost or HTTPS and grant browser camera access. The sample video does not need a camera.

## Publish to GitHub and deploy

1. On [GitHub](https://github.com/new), create a repository named **Kvision** under your account. Leave README, .gitignore, and license unchecked so the repository starts empty. Choose public or private visibility according to who should be able to see the source.
2. From this repository's root, replace `YOUR-USERNAME` and run:

   ```powershell
   git remote add origin https://github.com/YOUR-USERNAME/Kvision.git
   git push -u origin main
   ```

   If Git reports dubious ownership for this trusted local folder, run `git config --global --add safe.directory C:/Users/kyleski/comp_vis` and retry. If `origin` already exists, run `git remote -v` and verify that it points to Kvision rather than adding a second `origin`.
3. Open the GitHub repository to confirm that `app.py` is on `main`. In [Streamlit Community Cloud](https://share.streamlit.io/), sign in with GitHub, choose **Create app → Yup, I have an app**, then select your repository, branch `main`, and file `app.py`. Choose **Python 3.12** in **Advanced settings**, then click **Deploy**. See the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

The repository declares the Community Cloud dependencies, including CPU-only PyTorch builds on Linux x86-64. Training checkpoints, private inputs, caches, and the print report are local and are not pushed. A hosted app will download the pretrained models on first use; local checkpoints and the Windows SURF build will not be there.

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
python -m labs.yolo train --device cpu --epochs 25 --imgsz 160 --name shapes-signal
python -m labs.yolo val --device cpu --imgsz 160 --split test --checkpoint runs/detect/shapes-signal/weights/best.pt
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
python -m checks.signal_assets
python -m labs.console
python -m labs.console --guide --output output/signal-comparison.html
python -m report.build
python -m checks.render_pdf
```

Build the native SURF binding before `checks.evidence classic` to include genuine SURF results. Optional browser capture: install Playwright (`python -m pip install playwright`), start the app, then run `python -m checks.browser` with Microsoft Edge installed. The printable files go to [output/pdf](output/pdf/); editable narrative is [report/content.json](report/content.json) and layout is [report/build.py](report/build.py). The main PDF and evidence stay local because they may contain third-party photographs; regenerate them after cloning. See [verification](report/verification.json) for this submission's actual runs.

## Attribution

The numbered CSST106 handouts informed the assignment. LFW is by Huang et al. and the original photographs retain their respective rights ([dataset](https://vis-www.cs.umass.edu/lfw/)). The YOLO11n checkpoint and [bus image](https://ultralytics.com/images/bus.jpg) come from [Ultralytics](https://docs.ultralytics.com/models/yolo11/); see Ultralytics licensing for its code/weights. DeepLabV3 ResNet-50 COCO_WITH_VOC_LABELS_V1 is provided by [Torchvision](https://pytorch.org/vision/stable/models/deeplabv3.html). The textured cards, custom annotations and classical segmentation masks are generated by this project.

//comment: to run (.venv/Scripts/python.exe -m streamlit run app.py)
