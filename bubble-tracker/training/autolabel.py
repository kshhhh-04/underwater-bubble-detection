"""Build a YOLO bubble dataset from your own video(s) by auto-labelling.

The classical detector + tracker labels frames; only *confirmed* tracks (seen in several
consecutive frames) become labels, which removes most one-frame false positives.
Review/correct the labels in a tool like CVAT, Label Studio or Roboflow before
training if you want a cleaner model, then train with train_yolo.py.

    python training/autolabel.py --videos samples/my_video.mp4 --out datasets/bubbles --every 3
"""
import argparse
import os
import random
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bubbles.detector import ClassicalDetector, nms  # noqa: E402
from bubbles.tracker import BubbleTracker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default="datasets/bubbles")
    ap.add_argument("--every", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--val", type=float, default=0.2, help="validation fraction")
    ap.add_argument("--max-width", type=int, default=960)
    a = ap.parse_args()
    random.seed(0)
    for split in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", split), exist_ok=True)

    n_img = n_box = 0
    for vid in a.videos:
        stem = os.path.splitext(os.path.basename(vid))[0]
        cap = cv2.VideoCapture(vid)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        det, trk = ClassicalDetector(), BubbleTracker(fps)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            H, W = frame.shape[:2]
            if W > a.max_width:
                s = a.max_width / W
                frame = cv2.resize(frame, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
                H, W = frame.shape[:2]
            visible = trk.update(nms(det.detect(frame)))
            if i % a.every == 0 and visible:
                split = "val" if random.random() < a.val else "train"
                name = f"{stem}_{i:06d}"
                cv2.imwrite(os.path.join(a.out, "images", split, name + ".jpg"), frame)
                with open(os.path.join(a.out, "labels", split, name + ".txt"), "w") as fh:
                    for t in visible:
                        d = t.det
                        fh.write(f"0 {d.cx / W:.6f} {d.cy / H:.6f} {d.w / W:.6f} {d.h / H:.6f}\n")
                        n_box += 1
                n_img += 1
            i += 1
        cap.release()

    with open(os.path.join(a.out, "data.yaml"), "w") as fh:
        fh.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\n"
                 f"names:\n  0: bubble\n")
    print(f"{n_img} images, {n_box} boxes -> {a.out}/data.yaml")


if __name__ == "__main__":
    main()
