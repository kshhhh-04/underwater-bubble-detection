"""Generate a synthetic underwater bubble video with known ground truth.

Useful to sanity-check counting, size and speed (real footage has no ground truth).

    python tools/make_synthetic_video.py --out samples/synthetic_bubbles.mp4
Writes the video and a <name>_groundtruth.csv (id, diameter_px, speed_px_s).
"""
import argparse
import csv
import os

import cv2
import imageio_ffmpeg
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/synthetic_bubbles.mp4")
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--bubbles", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    W, H, fps = a.width, a.height, a.fps
    n_frames = int(a.seconds * fps)

    # static murky-water background: vertical blue-green gradient + low-frequency texture
    yy = np.linspace(0, 1, H)[:, None]
    bg = np.zeros((H, W, 3), np.float32)
    bg[..., 0] = 110 - 50 * yy   # B
    bg[..., 1] = 95 - 45 * yy    # G
    bg[..., 2] = 25 - 10 * yy    # R
    tex = cv2.resize(rng.normal(0, 1, (H // 24, W // 24)).astype(np.float32), (W, H),
                     interpolation=cv2.INTER_CUBIC)
    bg += tex[..., None] * 6
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    bubbles = []
    for i in range(a.bubbles):
        d = float(rng.uniform(8, 46))
        speed = float(rng.uniform(60, 200))          # px/s upward
        start = int(rng.integers(0, n_frames - fps * 2))
        bubbles.append(dict(id=i + 1, d=d, v=speed, x=float(rng.uniform(40, W - 40)),
                            start=start, phase=float(rng.uniform(0, 6.28)),
                            wob=float(rng.uniform(2, 10))))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    writer = imageio_ffmpeg.write_frames(a.out, (W, H), fps=fps, codec="libx264",
                                         output_params=["-preset", "veryfast", "-crf", "20",
                                                        "-pix_fmt", "yuv420p"])
    writer.send(None)
    visible_ids = set()
    for f in range(n_frames):
        frame = bg.copy()
        # moving caustic shimmer (lighting change the detector must ignore)
        shimmer = (np.sin(np.linspace(0, 6, W)[None, :] + f * 0.05) * 4).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + shimmer[..., None], 0, 255).astype(np.uint8)
        for b in bubbles:
            t = (f - b["start"]) / fps
            if t < 0:
                continue
            y = H + b["d"] - b["v"] * t
            if y < -b["d"]:
                continue
            x = b["x"] + b["wob"] * np.sin(b["phase"] + t * 4)
            r = b["d"] / 2
            c = (int(round(x * 4)), int(round(y * 4)))
            R = int(round(r * 4))
            # bubble: pale interior, bright rim, specular highlight
            cv2.circle(frame, c, R, (170, 175, 150), -1, cv2.LINE_AA, shift=2)
            cv2.circle(frame, c, R, (235, 240, 225), max(1, int(r / 6)), cv2.LINE_AA, shift=2)
            hc = (int(round((x - r / 3) * 4)), int(round((y - r / 3) * 4)))
            cv2.circle(frame, hc, max(4, int(r * 4 / 4)), (255, 255, 255), -1, cv2.LINE_AA,
                       shift=2)
            if 0 < y < H:
                visible_ids.add(b["id"])
        noise = rng.integers(0, 6, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)
        writer.send(np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    writer.close()

    gt = os.path.splitext(a.out)[0] + "_groundtruth.csv"
    with open(gt, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bubble_id", "diameter_px", "speed_px_s", "appears"])
        for b in bubbles:
            w.writerow([b["id"], round(b["d"], 1), round(b["v"], 1), b["id"] in visible_ids])
    print(f"wrote {a.out} ({n_frames} frames) and {gt}; "
          f"{len(visible_ids)} bubbles appear in frame")


if __name__ == "__main__":
    main()
