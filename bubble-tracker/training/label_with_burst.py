"""Label real bubble video frames with the pretrained BURST YOLOv4 bubble model (teacher).

BURST (Marcon et al., 2025, https://github.com/BUbbleRST/BURST, GPL-3.0) ships a YOLOv4
network trained on hand-annotated real underwater bubble footage, plus real test videos.
This script uses that network to produce YOLO-format labels, which are then used to
fine-tune the small, fast YOLOv8n detector used in the app (knowledge distillation).

Setup (OpenCV 5 dropped Darknet support, so use OpenCV 4.x for this script only):
    git clone --depth 1 https://github.com/BUbbleRST/BURST.git
    cd BURST/dnn_model_bubbles && cat 20230413_yolo-obj_1class_final.tar.0* | tar -x
    pip install "opencv-python-headless<4.11"

    python training/label_with_burst.py --burst path/to/BURST \
        --train-videos BURST/input_videos/testvideoLEFT.mp4 \
        --val-videos BURST/input_videos/testvideoRIGHT.mp4 --out datasets/real_bubbles
Then review the labels (CVAT / Roboflow) if you like and train:
    python training/train_yolo.py --data datasets/real_bubbles/data.yaml
"""
import argparse
import os
import random

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--burst", required=True, help="path to the cloned BURST repo")
    ap.add_argument("--train-videos", nargs="+", required=True)
    ap.add_argument("--val-videos", nargs="*", default=[])
    ap.add_argument("--out", default="datasets/real_bubbles")
    ap.add_argument("--every", type=int, default=3, help="label every Nth frame")
    ap.add_argument("--conf", type=float, default=0.4, help="teacher confidence for a label")
    ap.add_argument("--empty-keep", type=float, default=0.15,
                    help="fraction of frames without bubbles kept as negatives")
    ap.add_argument("--save-width", type=int, default=960)
    a = ap.parse_args()
    random.seed(0)

    d = os.path.join(a.burst, "dnn_model_bubbles")
    net = cv2.dnn.readNetFromDarknet(os.path.join(d, "yolo-obj_for_detection.cfg"),
                                     os.path.join(d, "20230413_yolo-obj_1class_final.weights"))
    model = cv2.dnn_DetectionModel(net)
    model.setInputParams(size=(608, 608), scale=1 / 255, swapRB=True)

    stats = {}
    for split, videos in (("train", a.train_videos), ("val", a.val_videos)):
        os.makedirs(os.path.join(a.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", split), exist_ok=True)
        n_img = n_box = 0
        for vid in videos:
            stem = os.path.splitext(os.path.basename(vid))[0]
            cap = cv2.VideoCapture(vid)
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % a.every == 0:
                    H, W = frame.shape[:2]
                    _, confs, boxes = model.detect(frame, confThreshold=a.conf, nmsThreshold=0.4)
                    if len(boxes) or random.random() < a.empty_keep:
                        s = a.save_width / W
                        small = cv2.resize(frame, (a.save_width, int(H * s)),
                                           interpolation=cv2.INTER_AREA)
                        name = f"{stem}_{i:05d}"
                        cv2.imwrite(os.path.join(a.out, "images", split, name + ".jpg"), small,
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])
                        with open(os.path.join(a.out, "labels", split, name + ".txt"), "w") as fh:
                            for (x, y, w, h) in np.array(boxes).reshape(-1, 4):
                                x, y = max(0, x), max(0, y)
                                w, h = min(w, W - x), min(h, H - y)
                                fh.write(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                                         f"{w / W:.6f} {h / H:.6f}\n")
                                n_box += 1
                        n_img += 1
                i += 1
            cap.release()
        stats[split] = (n_img, n_box)

    with open(os.path.join(a.out, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\n"
                 f"val: images/{'val' if a.val_videos else 'train'}\nnames:\n  0: bubble\n")
    for k, (n, b) in stats.items():
        print(f"{k}: {n} images, {b} boxes")


if __name__ == "__main__":
    main()
