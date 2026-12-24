# AI-Assisted Underwater Bubble Detection and Measurement System

A web app that takes an uploaded underwater MP4 and automatically **detects, tracks and
measures bubbles**: bounding boxes with confidence, a unique ID per bubble, diameter (px),
speed (px/s), and a live analytics dashboard.

![App screenshot](docs/screenshot.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                     # opens http://localhost:8501
```

Upload an MP4 (e.g. `samples/real_bubbles_cam2.mp4`), then click **Process video**.

## How the requirements are covered

| Task | What the app does | Where |
|---|---|---|
| 1. Video upload | MP4 upload, preview of the original, live processed frames, annotated output video that plays in the browser + download | `app.py` |
| 2. Detection | Two detectors: **YOLO** (deep learning, true model confidence) or **classical CV** (no training). Bounding boxes and confidence drawn on every bubble | `bubbles/detector.py` |
| 3. Tracking | SORT-style tracker: constant-velocity prediction + Hungarian matching on distance and size. A bubble counts as *unique* after it is tracked for N frames | `bubbles/tracker.py` |
| 4. Size | Diameter per bubble (equivalent-circle diameter from the contour, or the mean box side for YOLO). Median over the track, ignoring frames where it is cut off by the frame edge | detector + tracker |
| 5. Speed | Displacement over a 5-frame window × fps, EMA-smoothed, shown live per bubble (px/s) | `bubbles/tracker.py` |
| 6. Dashboard | Total bubbles, currently visible, average / max size, average / max speed (live while processing, final afterwards) | `app.py`, `bubbles/pipeline.py` |

## Pipeline

1. **Pre-process**: resize to the processing width (all px values refer to this width), grey-scale, CLAHE contrast boost for murky water, blur.
2. **Detect**
   * *Classical*: MOG2 background subtraction (moving things) + adaptive local-contrast mask (bright bubble rims), morphology, hole filling, watershed split of touching bubbles. Each contour is kept if it is round enough (circularity), solid, and contrasts with the surrounding water (this rejects caustics and lighting flicker). Its *confidence* is a 0–1 shape score from circularity, solidity, aspect ratio and contrast.
   * *YOLO*: Ultralytics YOLOv8/11 fine-tuned on bubbles; confidence is the network's score.
3. **Track**: predict each track's next position, then match detections with the Hungarian algorithm (scipy) on a distance + size-change cost, gated to a max distance.
4. **Measure**: per-bubble median diameter, smoothed speed, history.
5. **Annotate & report**: boxes, `#id d=..px v=..px/s c=..`, motion trails, on-video summary, dashboard.

## Real-world data and the trained model

![Real footage, YOLOv8n detections](docs/real_detections.jpg)

**Footage:** real underwater bubble-plume videos (air stone in a test tank, 1920×1080, 60 fps,
two synchronised cameras) from the **BURST** project: Marcon et al. (2025), *Deep learning-based
characterization of underwater methane bubbles using simple dual camera platform*,
<https://github.com/BUbbleRST/BURST> (GPL-3.0).
`samples/real_bubbles_cam2.mp4` is BURST's `testvideoRIGHT.mp4`, unchanged.

**Annotation (teacher → student):** BURST ships a YOLOv4 network trained on hand-annotated
real bubbles. `training/label_with_burst.py` uses it to label every 3rd frame, and the labels
were spot-checked by eye (zoomed crops of the boxes). Then a small, fast **YOLOv8n** was
fine-tuned on them (`training/train_yolo.py`, 30 epochs, 640 px, CPU).

**No data leakage:** trained on **camera 1 only** (142 frames, 339 bubbles) and evaluated on
**camera 2** (158 frames, 340 bubbles), a different viewpoint the model never saw.

| Held-out camera 2 | Value |
|---|---|
| Precision | 0.97 |
| Recall | 0.90 |
| mAP50 | 0.94 |
| mAP50-95 | 0.59 |

**End-to-end on the full camera-2 video** (1199 frames; reference = the BURST teacher run on every
2nd frame through the same tracker):

| Metric | BURST YOLOv4 (reference) | This app, YOLOv8n | This app, classical (min d=10, contrast=20) |
|---|---|---|---|
| Unique bubbles | 31 | **31** | 37 |
| Avg size (px) | 13.7 | 13.7 | 12.2 |
| Avg speed (px/s) | 670 | 684 | 437 |
| Max speed (px/s) | 731 | 728 | 780 |
| Speed (CPU) | ~1 s / frame | ~17 frames / s | ~50 frames / s |

The YOLOv8n student matches the much larger research model while running ~17× faster. The
classical detector works with no training but picks up sand particles and compression noise
on real footage (182 tracks with default settings), which is why YOLO is the default.

Full training report with curves, per-threshold counts and known weaknesses: [docs/TRAINING_RESULTS.md](docs/TRAINING_RESULTS.md).

### Re-create / extend the dataset

```bash
git clone --depth 1 https://github.com/BUbbleRST/BURST.git
cd BURST/dnn_model_bubbles && cat 20230413_yolo-obj_1class_final.tar.0* | tar -x && cd ../..
pip install "opencv-python-headless<4.11"     # Darknet support was removed in OpenCV 5 (labelling script only)
python training/label_with_burst.py --burst BURST \
    --train-videos BURST/input_videos/testvideoLEFT.mp4 \
    --val-videos BURST/input_videos/testvideoRIGHT.mp4 --out datasets/real_bubbles
python training/train_yolo.py --data datasets/real_bubbles/data.yaml --epochs 30 --device 0
```

To add your own footage: `training/autolabel.py` (classical pre-labels) or `label_with_burst.py`
(teacher pre-labels), then correct the labels in **CVAT** or **Roboflow** and export as YOLOv8.

## Validation on synthetic ground truth

`tools/make_synthetic_video.py` renders bubbles with known diameters and speeds (with lighting
shimmer and noise), so counting, size and speed can be checked exactly. Classical detector,
default settings, on `samples/synthetic_bubbles.mp4`:

| Metric | Ground truth | Measured |
|---|---|---|
| Unique bubbles | 40 | 46 |
| Mean speed (px/s) | 128.6 | 126.0 |
| Max speed (px/s) | 198.0 | 199.3 |
| Mean diameter (px) | 28.8 nominal (≈33.6 visible incl. rim) | 33.0 |

## Limitations / next steps

* **One scene so far.** The model was trained on one tank setup (two viewpoints). Before using it on open-sea or murky footage, add labelled frames from that footage.
* **Units are pixels.** For mm and mm/s, film a scale reference at the bubble plane and multiply by mm/px.
* **Camera motion** breaks background subtraction. For a moving camera (e.g. an ROV), use YOLO mode, or add frame stabilisation.
* **Dense plumes**: heavily overlapping bubbles are hard for any 2D method. YOLO trained on labelled plume data, or instance segmentation (YOLO-seg) for true bubble outlines, would help.
* Speeds include sideways wobble (total speed, not only rise velocity). Rise velocity = |vy| can be added easily.

## Project structure

```
app.py                       Streamlit web app (upload, processing, dashboard)
bubbles/detector.py          Classical + YOLO detectors
bubbles/tracker.py           Multi-object tracker, size & speed
bubbles/pipeline.py          Video loop, drawing, statistics, H.264 writer
training/autolabel.py        Video -> YOLO-format dataset
training/label_with_burst.py Real frames -> labels with the BURST YOLOv4 teacher
training/train_yolo.py       Fine-tune YOLO, export models/bubbles_yolo.pt
models/bubbles_yolo.pt       YOLOv8n trained on real bubble footage
tools/make_synthetic_video.py  Synthetic test video with ground truth
samples/                     Real + synthetic sample videos
```

## Sample videos

* `samples/real_bubbles_cam2.mp4`: real footage from BURST (source link above, GPL-3.0).
* `samples/synthetic_bubbles.mp4`: generated by this project, with ground truth CSV.
