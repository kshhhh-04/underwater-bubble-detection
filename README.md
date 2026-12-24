# Underwater Bubble Detection and Measurement

Web app that takes an uploaded underwater MP4 and automatically detects, tracks and measures
bubbles: bounding boxes with confidence, a unique ID per bubble, diameter (px), speed (px/s),
and an analytics dashboard (total bubbles, currently visible, average/max size, average/max speed).

![App screenshot](bubble-tracker/docs/screenshot.png)

## Run it

```bash
cd bubble-tracker
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, upload an MP4 (e.g. `bubble-tracker/samples/real_bubbles_cam2.mp4`)
and click **Process video**.

## Results (real footage, camera never seen in training)

| Metric | Value |
|---|---|
| Precision / Recall | 0.97 / 0.90 |
| mAP50 / mAP50-95 | 0.94 / 0.59 |
| Unique bubbles counted | 31 (reference model: 31) |
| Avg / max speed | 684 / 728 px/s (reference: 670 / 731) |

## Documentation

* [Full README](bubble-tracker/README.md): how it works, pipeline, limitations
* [Training results](bubble-tracker/docs/TRAINING_RESULTS.md): curves, per-threshold counts, known weaknesses

## Data

Real bubble footage from the BURST project (Marcon et al., 2025,
<https://github.com/BUbbleRST/BURST>, GPL-3.0), used with attribution.
