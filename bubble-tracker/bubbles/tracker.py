"""Multi-object tracker for bubbles.

SORT-style tracker tuned for bubbles:
  * constant-velocity motion prediction (bubbles rise steadily),
  * Hungarian assignment (scipy) on a cost that mixes centre distance and size change,
  * a track becomes "confirmed" (and is counted as a unique bubble) only after
    `min_hits` matched frames - this filters one-frame noise,
  * a track is dropped after `max_missed` frames without a match.

Speed (px/s) = displacement of the track centre over a short window / elapsed time,
smoothed with an exponential moving average.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detection


@dataclass
class TrackerConfig:
    max_distance: float = 60.0   # px, max centre jump between frames (after prediction)
    size_weight: float = 0.5     # weight of relative-size change in matching cost
    min_hits: int = 4            # frames needed before a track counts as a bubble
    max_missed: int = 8          # frames a track may go unmatched before deletion
    speed_window: int = 5        # frames used to compute speed
    speed_ema: float = 0.4       # smoothing factor for speed (1 = no smoothing)
    min_speed: float = 20.0      # px/s; bubbles rise, so slower tracks are static objects


@dataclass
class Track:
    id: int
    det: Detection
    first_frame: int
    last_frame: int
    hits: int = 1
    missed: int = 0
    confirmed: bool = False
    vx: float = 0.0              # px / frame
    vy: float = 0.0
    speed: float = 0.0           # px / s (smoothed)
    history: deque = field(default_factory=lambda: deque(maxlen=60))  # (frame, cx, cy)
    diameters: list = field(default_factory=list)
    speeds: list = field(default_factory=list)
    confs: list = field(default_factory=list)

    @property
    def predicted(self) -> tuple[float, float]:
        k = self.missed + 1
        return self.det.cx + self.vx * k, self.det.cy + self.vy * k

    def is_moving(self, min_speed: float) -> bool:
        if min_speed <= 0 or len(self.speeds) < 3:
            return True  # not enough evidence yet
        return float(np.median(self.speeds)) >= min_speed

    @property
    def diameter(self) -> float:
        # median of the last measurements: stable against single bad frames
        return float(np.median(self.diameters[-10:])) if self.diameters else self.det.diameter


class BubbleTracker:
    def __init__(self, fps: float, cfg: TrackerConfig | None = None):
        self.fps = fps if fps and fps > 0 else 30.0
        self.cfg = cfg or TrackerConfig()
        self.tracks: dict[int, Track] = {}
        self.finished: list[Track] = []   # confirmed tracks that have ended
        self._next_id = 1
        self._tmp_id = 0
        self.frame_idx = -1

    # ------------------------------------------------------------------ public
    def update(self, dets: list[Detection]) -> list[Track]:
        """Feed detections of one frame. Returns confirmed tracks visible in this frame."""
        self.frame_idx += 1
        f = self.frame_idx
        tracks = list(self.tracks.values())
        matched_t, matched_d = set(), set()

        if tracks and dets:
            cost = self._cost_matrix(tracks, dets)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e5:
                    self._update_track(tracks[r], dets[c], f)
                    matched_t.add(r)
                    matched_d.add(c)

        for i, t in enumerate(tracks):
            if i not in matched_t:
                t.missed += 1
                if t.missed > self.cfg.max_missed:
                    if t.confirmed:
                        self.finished.append(t)
                    del self.tracks[t.id]

        for j, d in enumerate(dets):
            if j not in matched_d:
                self._new_track(d, f)

        ms = self.cfg.min_speed
        return [t for t in self.tracks.values()
                if t.confirmed and t.last_frame == f and t.is_moving(ms)]

    def all_confirmed(self) -> list[Track]:
        ms = self.cfg.min_speed
        return [t for t in self.finished + [t for t in self.tracks.values() if t.confirmed]
                if t.is_moving(ms)]

    @property
    def unique_count(self) -> int:
        return len(self.all_confirmed())

    # ------------------------------------------------------------------ internals
    def _cost_matrix(self, tracks: list[Track], dets: list[Detection]) -> np.ndarray:
        cost = np.full((len(tracks), len(dets)), 1e6, dtype=float)
        for i, t in enumerate(tracks):
            px, py = t.predicted
            gate = max(self.cfg.max_distance, 1.5 * t.diameter)
            for j, d in enumerate(dets):
                dist = np.hypot(d.cx - px, d.cy - py)
                if dist > gate:
                    continue
                size_change = abs(d.diameter - t.diameter) / max(t.diameter, d.diameter, 1.0)
                cost[i, j] = dist / gate + self.cfg.size_weight * size_change
        return cost

    def _new_track(self, d: Detection, f: int) -> None:
        t = Track(id=-1, det=d, first_frame=f, last_frame=f)
        t.history.append((f, d.cx, d.cy))
        t.diameters.append(d.diameter)
        t.confs.append(d.conf)
        t.confirmed = self.cfg.min_hits <= 1
        if t.confirmed:
            t.id = self._take_id()
        else:
            self._tmp_id -= 1
            t.id = self._tmp_id  # temporary (negative) id until confirmed
        self.tracks[t.id] = t

    def _take_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _update_track(self, t: Track, d: Detection, f: int) -> None:
        gap = max(1, f - t.last_frame)
        vx_new = (d.cx - t.det.cx) / gap
        vy_new = (d.cy - t.det.cy) / gap
        a = 0.5
        t.vx = a * vx_new + (1 - a) * t.vx if t.hits > 1 else vx_new
        t.vy = a * vy_new + (1 - a) * t.vy if t.hits > 1 else vy_new
        t.det, t.last_frame = d, f
        t.hits += 1
        t.missed = 0
        t.history.append((f, d.cx, d.cy))
        if not d.touches_border or not t.diameters:
            t.diameters.append(d.diameter)
        t.confs.append(d.conf)

        # speed over a short window (px/s)
        w = self.cfg.speed_window
        if len(t.history) >= 2:
            f0, x0, y0 = t.history[max(0, len(t.history) - 1 - w)]
            dt_frames = f - f0
            if dt_frames > 0:
                inst = np.hypot(d.cx - x0, d.cy - y0) / dt_frames * self.fps
                e = self.cfg.speed_ema
                t.speed = inst if t.speed == 0 else e * inst + (1 - e) * t.speed
                t.speeds.append(t.speed)

        if not t.confirmed and t.hits >= self.cfg.min_hits:
            # promote: give it a permanent, sequential id
            del self.tracks[t.id]
            t.id = self._take_id()
            t.confirmed = True
            self.tracks[t.id] = t
