# YOLOv8 Bubble Detector: Training Results

## Summary

| | |
|---|---|
| Model | YOLOv8n (nano), 3.1 M parameters, 8.6 GFLOPs, 6.5 MB |
| Starting point | COCO-pretrained `yolov8n.pt` (transfer learning) |
| Classes | 1 (`bubble`) |
| Training data | 142 frames / 339 bubbles, real tank footage, **camera 1** |
| Test data | 158 frames / 340 bubbles, same plume, **camera 2** (never seen in training) |
| Epochs / image size / batch | 30 / 640 px / 8 (CPU) |
| Best epoch | 27 (by mAP50-95) |

## Accuracy on the held-out camera

| Metric | Value | Meaning |
|---|---|---|
| Precision | **0.968** | 97% of the boxes it draws are real bubbles |
| Recall | **0.896** | finds 90% of the bubbles |
| F1 | 0.931 | balance of precision and recall |
| mAP50 | **0.941** | detection quality, box must overlap the label by ≥50% |
| mAP75 | 0.716 | stricter: overlap ≥75% |
| mAP50-95 | 0.594 | average over overlap 50–95% (COCO-style, the strictest) |
| Inference | ~51 ms / frame on a 2-core CPU (~20 fps), no GPU | |

Box-level counts (IoU ≥ 0.5) at different confidence thresholds:

| Threshold | Correct (TP) | False alarms (FP) | Missed (FN) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0.25 | 304 | 18 | 36 | 0.944 | 0.894 | 0.918 |
| **0.40 (app default)** | **290** | **1** | **50** | **0.997** | **0.853** | **0.919** |
| 0.50 | 272 | 0 | 68 | 1.000 | 0.800 | 0.889 |

0.4 is the default because it removes almost every false alarm while keeping F1 at its peak.
Recall per frame matters less here: a bubble is visible for ~30 frames, so the tracker still
picks it up even if a few frames are missed.

## End-to-end result on the full test video (1199 frames)

| | BURST YOLOv4 (reference) | Our YOLOv8n |
|---|---|---|
| Unique bubbles | 31 | **31** |
| Average size | 13.7 px | 13.7 px |
| Average / max speed | 670 / 731 px/s | 684 / 728 px/s |
| Speed on CPU | ~1 s / frame | ~17 frames / s |

## Plots

| File | What it shows |
|---|---|
| `training_results/results.png` | Losses and metrics per epoch |
| `training_results/pr_curve.png` | Precision vs recall |
| `training_results/f1_curve.png` | F1 vs confidence threshold |
| `training_results/val_predictions.jpg` / `val_labels.jpg` | Model output vs labels on camera-2 frames |
| `training_results/labels.jpg` | Where the labelled bubbles are and their box sizes |
| `training_results/train_batch_example.jpg` | Training images after augmentation |
| `training_results/results.csv`, `args.yaml` | Raw numbers and exact training settings |

![Training curves](training_results/results.png)

**Reading the curves:**
* Train and validation losses both fall steadily, and validation loss does not rise at the end, so there's **no sign of overfitting** in 30 epochs.
* mAP50 rises from 0.87 (epoch 1, thanks to COCO pretraining) to ~0.94 by epoch 12 and then plateaus.
* The single dip at epoch 5 is normal early instability (learning-rate warm-up on a small dataset); it recovers the next epoch.
* mAP50-95 keeps improving until ~epoch 27: the boxes are getting tighter even after detection itself has plateaued.

## How the data was labelled

1. Footage: BURST project (Marcon et al., 2025, github.com/BUbbleRST/BURST, GPL-3.0), two synchronised 1080p 60 fps cameras of an air-stone bubble plume in a test tank.
2. Every 3rd frame was labelled by BURST's YOLOv4, which its authors trained on hand-annotated real bubbles (`training/label_with_burst.py`).
3. Labels were spot-checked by eye (random frames + zoomed crops of boxes).
4. Train on camera 1, test on camera 2, so no frame from the test viewpoint is used in training. Splitting frames of one video at random would leak near-identical frames into the test set and inflate the scores.

## Known weaknesses (be upfront about these)

* **One scene.** Trained on one tank; accuracy on open-sea or murky footage is unknown until tested and fine-tuned on it.
* **Teacher labels, not hand labels.** The labels are only as good as the BURST model, so the scores measure agreement with it. Fix: correct a sample by hand in CVAT/Roboflow.
* **Where it misses:** of the 50 misses at 0.4, 34 are in the bottom third of the frame, where bubbles leave the air stone in front of a busy background (the blue stone, rope and tubing) and often overlap. 9 are near the surface, 7 mid-frame. The tracker still counts most of these bubbles because it sees them again higher up.
* **One recurring false alarm:** the white rope tip at the left edge (confidence 0.3–0.4). The 0.4 threshold, plus the tracker ignoring anything that doesn't move, removes it.
* **mAP50-95 = 0.59** is lower than mAP50 because bubbles are only ~10–15 px wide: a 2 px box offset already drops the overlap below 75%.
