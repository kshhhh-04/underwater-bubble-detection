"""Video processing pipeline: read -> detect -> track -> measure -> annotate -> stats."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

from .detector import Detection, nms
from .tracker import BubbleTracker, Track, TrackerConfig


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    h = int(rng.integers(0, 180))
    hsv = np.uint8([[[h, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


@dataclass
class FrameStats:
    frame: int
    time_s: float
    visible: int
    total_unique: int
    avg_size_px: float
    avg_speed_pxs: float
    max_size_px: float
    max_speed_pxs: float


@dataclass
class Summary:
    """Dashboard numbers, computed over every confirmed (unique) bubble."""
    total_unique: int = 0
    visible_now: int = 0
    avg_size_px: float = 0.0
    avg_speed_pxs: float = 0.0
    max_size_px: float = 0.0
    max_speed_pxs: float = 0.0


def summarise(tracks: list[Track], visible_now: int) -> Summary:
    if not tracks:
        return Summary(visible_now=visible_now)
    sizes = [t.diameter for t in tracks]
    # per-bubble speed = median of its smoothed speed samples (robust to ID-switch spikes)
    speeds = [float(np.median(t.speeds)) for t in tracks if t.speeds]
    peak_speeds = speeds
    return Summary(
        total_unique=len(tracks),
        visible_now=visible_now,
        avg_size_px=float(np.mean(sizes)),
        avg_speed_pxs=float(np.mean(speeds)) if speeds else 0.0,
        max_size_px=float(max(sizes)),
        max_speed_pxs=float(max(peak_speeds)) if peak_speeds else 0.0,
    )


def draw(frame: np.ndarray, visible: list[Track], summary: Summary, show_conf: bool = True,
         show_trails: bool = True) -> np.ndarray:
    out = frame.copy()
    scale = max(0.4, min(1.0, frame.shape[1] / 1280))
    for t in visible:
        d = t.det
        col = _color(t.id)
        if show_trails and len(t.history) > 1:
            pts = np.array([(int(x), int(y)) for _, x, y in t.history], np.int32)
            cv2.polylines(out, [pts], False, col, 1, cv2.LINE_AA)
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), col, 2, cv2.LINE_AA)
        label = f"#{t.id} d={t.diameter:.0f}px v={t.speed:.0f}px/s"
        if show_conf:
            label += f" c={d.conf:.2f}"
        fs = 0.42 * scale
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = int(d.y1) - 4
        if y0 - th - 4 < 0:
            y0 = int(d.y2) + th + 6
        x0 = max(0, min(int(d.x1), out.shape[1] - tw - 4))
        cv2.rectangle(out, (x0, y0 - th - 4), (x0 + tw + 4, y0 + 2), col, -1)
        cv2.putText(out, label, (x0 + 2, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1,
                    cv2.LINE_AA)

    # HUD
    lines = [
        f"Total bubbles: {summary.total_unique}",
        f"Visible now:   {summary.visible_now}",
        f"Avg size: {summary.avg_size_px:.1f}px  Max: {summary.max_size_px:.1f}px",
        f"Avg speed: {summary.avg_speed_pxs:.1f}px/s  Max: {summary.max_speed_pxs:.1f}px/s",
    ]
    fs = 0.55 * scale
    lh = int(22 * scale) + 4
    box_w = int(390 * scale)
    overlay = out.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 14 + lh * len(lines)), (20, 20, 20), -1)
    out = cv2.addWeighted(overlay, 0.6, out, 0.4, 0)
    for i, s in enumerate(lines):
        cv2.putText(out, s, (16, 8 + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


@dataclass
class Result:
    frame_stats: list[FrameStats] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    summary: Summary = field(default_factory=Summary)
    fps: float = 30.0
    n_frames: int = 0
    width: int = 0
    height: int = 0

    def frames_df(self) -> pd.DataFrame:
        return pd.DataFrame([s.__dict__ for s in self.frame_stats])

    def bubbles_df(self) -> pd.DataFrame:
        rows = []
        for t in sorted(self.tracks, key=lambda t: t.id):
            rows.append({
                "bubble_id": t.id,
                "first_seen_s": round(t.first_frame / self.fps, 2),
                "last_seen_s": round(t.last_frame / self.fps, 2),
                "frames_tracked": t.hits,
                "diameter_px": round(t.diameter, 2),
                "max_diameter_px": round(max(t.diameters), 2),
                "speed_px_s": round(float(np.median(t.speeds)), 2) if t.speeds else 0.0,
                "p90_speed_px_s": round(float(np.percentile(t.speeds, 90)), 2) if t.speeds else 0.0,
                "mean_conf": round(float(np.mean(t.confs)), 3),
            })
        return pd.DataFrame(rows)


def video_info(path: str) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def process_video(path: str, detector, tracker_cfg: TrackerConfig | None = None,
                  max_width: int = 960, apply_nms: bool = True, show_conf: bool = True,
                  show_trails: bool = True, result: Result | None = None
                  ) -> Iterator[tuple[int, np.ndarray, Summary]]:
    """Generator: yields (frame_index, annotated_bgr_frame, summary) for every frame.

    Fills `result` in place so the caller has everything once iteration ends.
    Frames wider than `max_width` are downscaled first (speed + consistent px units).
    """
    result = result if result is not None else Result()
    fps, n, w, h = video_info(path)
    s = min(1.0, max_width / w) if w else 1.0
    result.fps, result.n_frames = fps, n
    result.width, result.height = int(w * s), int(h * s)

    tracker = BubbleTracker(fps, tracker_cfg)
    cap = cv2.VideoCapture(path)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if s < 1.0:
                frame = cv2.resize(frame, (result.width, result.height),
                                   interpolation=cv2.INTER_AREA)
            dets: list[Detection] = detector.detect(frame)
            if apply_nms:
                dets = nms(dets)
            visible = tracker.update(dets)
            summ = summarise(tracker.all_confirmed(), len(visible))
            result.frame_stats.append(FrameStats(
                i, round(i / fps, 3), len(visible), summ.total_unique, summ.avg_size_px,
                summ.avg_speed_pxs, summ.max_size_px, summ.max_speed_pxs))
            yield i, draw(frame, visible, summ, show_conf, show_trails), summ
            i += 1
    finally:
        cap.release()
        result.tracks = tracker.all_confirmed()
        result.summary = summarise(result.tracks, 0)
        result.n_frames = i


class VideoWriter:
    """Writes browser-playable H.264 MP4 via the ffmpeg binary bundled with imageio-ffmpeg."""

    def __init__(self, path: str, fps: float, size: tuple[int, int]):
        import imageio_ffmpeg

        w, h = size
        self._w, self._h = w - w % 2, h - h % 2  # yuv420p needs even dims
        self._gen = imageio_ffmpeg.write_frames(
            path, (self._w, self._h), fps=fps, codec="libx264", pix_fmt_in="rgb24",
            output_params=["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart"], macro_block_size=1)
        self._gen.send(None)

    def write(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr[: self._h, : self._w], cv2.COLOR_BGR2RGB)
        self._gen.send(np.ascontiguousarray(rgb))

    def close(self) -> None:
        self._gen.close()
