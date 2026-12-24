"""Fine-tune a YOLO detector on a bubble dataset (YOLO format).

    python training/train_yolo.py --data datasets/bubbles/data.yaml --epochs 50
Copies the best weights to models/bubbles_yolo.pt, which the web app picks up automatically.

Use a GPU (or Google Colab) for real training; CPU works for a small demo run.
"""
import argparse
import os
import shutil

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/bubbles/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained start point")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project="runs", name="bubbles", exist_ok=True,
                # bubbles look the same upside-down / mirrored; keep colour aug mild
                fliplr=0.5, flipud=0.2, hsv_h=0.01, mosaic=1.0)
    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    os.makedirs("models", exist_ok=True)
    shutil.copy(best, os.path.join("models", "bubbles_yolo.pt"))
    metrics = YOLO(best).val(data=a.data, imgsz=a.imgsz, device=a.device)
    print(f"mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")
    print("saved models/bubbles_yolo.pt")


if __name__ == "__main__":
    main()
