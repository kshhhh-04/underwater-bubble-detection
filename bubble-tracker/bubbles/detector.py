"""Bubble detectors.

Two interchangeable detectors share one interface:  detect(frame_bgr) -> list[Detection]

* YoloDetector      - deep-learning detector (Ultralytics YOLOv8/YOLO11). Gives true
                      model confidence scores. Needs a weights file trained on bubbles
                      (see training/ for how to produce one from your own video).
* ClassicalDetector - OpenCV pipeline (background subtraction + contour shape analysis).
                      Works out of the box with no training. Its "confidence" is a
                      shape score in [0, 1] built from circularity, solidity and contrast.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    diameter: float  # pixels
    touches_border: bool = False  # partially outside the frame -> size not reliable

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1


# --------------------------------------------------------------------------- classical
@dataclass
class ClassicalConfig:
    min_diameter: float = 6.0        # px, ignore specks smaller than this
    max_diameter: float = 200.0      # px
    min_circularity: float = 0.45    # 4*pi*A / P^2  (1.0 = perfect circle)
    min_score: float = 0.35          # drop detections with a lower shape score
    min_contrast: float = 10.0       # grey levels between blob and its surroundings
    history: int = 120               # MOG2 background history (frames)
    var_threshold: float = 25.0      # MOG2 sensitivity (lower = more sensitive)
    use_edges: bool = True           # also use local-contrast mask (helps static bubbles)
    clahe: bool = True               # contrast-limited histogram equalisation (murky water)
    warmup_frames: int = 5           # frames used to initialise the background model
    split_touching: bool = True      # watershed-split blobs made of several touching bubbles


class ClassicalDetector:
    name = "Classical CV (OpenCV)"
    has_true_confidence = False

    def __init__(self, cfg: ClassicalConfig | None = None):
        self.cfg = cfg or ClassicalConfig()
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.history, varThreshold=self.cfg.var_threshold, detectShadows=False
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._n = 0

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.cfg.clahe:
            gray = self._clahe.apply(gray)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def foreground_mask(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = self._preprocess(frame)
        fg = self.bg.apply(gray)
        _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
        if self.cfg.use_edges:
            # Bubbles have a strong bright/dark rim against the water: local contrast mask.
            local = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -12
            )
            # Only keep contrast blobs that are also (near) moving pixels, or the static
            # background texture (rocks, sand) would be detected too.
            near_motion = cv2.dilate(fg, self._k3, iterations=1)
            fg = cv2.bitwise_or(fg, cv2.bitwise_and(local, near_motion))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._k5, iterations=1)
        # Fill holes: a bubble often shows only as a ring.
        filled = fg.copy()
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled, gray

    def _split_touching(self, mask: np.ndarray, contours) -> list:
        """Split non-convex blobs (two or more touching bubbles) with a distance-transform
        watershed. Convex blobs are returned unchanged."""
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            hull = cv2.contourArea(cv2.convexHull(cnt))
            x, y, w, h = cv2.boundingRect(cnt)
            H, W = mask.shape
            at_edge = x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2
            if area < 150 or hull <= 0 or area / hull > 0.88 or at_edge:
                out.append(cnt)
                continue
            blob = np.zeros((h + 2, w + 2), np.uint8)
            cv2.drawContours(blob, [cnt - [x - 1, y - 1]], -1, 255, cv2.FILLED)
            dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
            # peaks = bubble centres: local maxima well inside the blob
            k = max(3, int(dist.max() * 0.8) | 1)
            peaks = (dist == cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist > 0.5 * dist.max())
            n, markers = cv2.connectedComponents(peaks.astype(np.uint8))
            if n - 1 < 2:
                out.append(cnt)
                continue
            markers = markers + 1
            markers[(blob > 0) & (markers == 1)] = 0  # unknown region to be flooded
            ws = cv2.watershed(cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
            for lbl in range(2, n + 1):
                part = ((ws == lbl) & (blob > 0)).astype(np.uint8) * 255
                pcs, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                out.extend(pc + [x - 1, y - 1] for pc in pcs)
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._n += 1
        mask, gray = self.foreground_mask(frame)
        if self._n <= self.cfg.warmup_frames:
            return []
        c = self.cfg
        dets: list[Detection] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if c.split_touching:
            contours = self._split_touching(mask, contours)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < np.pi * (c.min_diameter / 2) ** 2:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim <= 0:
                continue
            circularity = min(1.0, 4 * np.pi * area / (perim * perim))
            if circularity < c.min_circularity:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            solidity = area / hull_area if hull_area > 0 else 0.0
            # Equivalent-area diameter: robust for slightly elliptical bubbles.
            diameter = float(np.sqrt(4 * area / np.pi))
            if diameter > c.max_diameter:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = min(w, h) / max(w, h)
            # Contrast of the blob against a ring of surrounding water. Bubbles have a
            # bright rim/highlight; lighting flicker and caustics produce low-contrast blobs.
            pad = max(3, int(0.4 * max(w, h)))
            X0, Y0 = max(0, x - pad), max(0, y - pad)
            X1, Y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
            roi = gray[Y0:Y1, X0:X1]
            blob = np.zeros(roi.shape, np.uint8)
            cv2.drawContours(blob, [cnt - [X0, Y0]], -1, 255, cv2.FILLED)
            ring = cv2.subtract(cv2.dilate(blob, self._k5, iterations=2), blob)
            if not ring.any():
                continue
            inside = roi[blob > 0]
            # use the brightest part of the blob (rim + highlight), not the mean
            contrast = float(np.percentile(inside, 90)) - float(np.median(roi[ring > 0]))
            if abs(contrast) < c.min_contrast:
                continue
            score = (0.45 * circularity + 0.25 * solidity + 0.15 * aspect
                     + 0.15 * min(1.0, abs(contrast) / 60.0))
            if score < c.min_score:
                continue
            H, W = mask.shape
            border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
            dets.append(Detection(x, y, x + w, y + h, round(float(score), 3), diameter, border))
        return dets


# --------------------------------------------------------------------------- YOLO
class YoloDetector:
    name = "YOLO (deep learning)"
    has_true_confidence = True

    def __init__(self, weights: str, conf: float = 0.4, iou: float = 0.5, imgsz: int = 640,
                 class_ids: list[int] | None = None):
        from ultralytics import YOLO  # imported lazily: optional dependency

        self.model = YOLO(weights)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.class_ids = class_ids

    def _split_touching(self, mask: np.ndarray, contours) -> list:
        """Split non-convex blobs (two or more touching bubbles) with a distance-transform
        watershed. Convex blobs are returned unchanged."""
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            hull = cv2.contourArea(cv2.convexHull(cnt))
            x, y, w, h = cv2.boundingRect(cnt)
            H, W = mask.shape
            at_edge = x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2
            if area < 150 or hull <= 0 or area / hull > 0.88 or at_edge:
                out.append(cnt)
                continue
            blob = np.zeros((h + 2, w + 2), np.uint8)
            cv2.drawContours(blob, [cnt - [x - 1, y - 1]], -1, 255, cv2.FILLED)
            dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
            # peaks = bubble centres: local maxima well inside the blob
            k = max(3, int(dist.max() * 0.8) | 1)
            peaks = (dist == cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist > 0.5 * dist.max())
            n, markers = cv2.connectedComponents(peaks.astype(np.uint8))
            if n - 1 < 2:
                out.append(cnt)
                continue
            markers = markers + 1
            markers[(blob > 0) & (markers == 1)] = 0  # unknown region to be flooded
            ws = cv2.watershed(cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
            for lbl in range(2, n + 1):
                part = ((ws == lbl) & (blob > 0)).astype(np.uint8) * 255
                pcs, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                out.extend(pc + [x - 1, y - 1] for pc in pcs)
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 classes=self.class_ids, verbose=False)[0]
        dets: list[Detection] = []
        if res.boxes is None:
            return dets
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), cf in zip(xyxy, confs):
            # Bubble ~ circle inscribed in the box: diameter = mean of box sides.
            diameter = float(((x2 - x1) + (y2 - y1)) / 2.0)
            H, W = frame.shape[:2]
            border = x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1
            dets.append(Detection(float(x1), float(y1), float(x2), float(y2),
                                  round(float(cf), 3), diameter, border))
        return dets


def nms(dets: list[Detection], iou_thr: float = 0.4) -> list[Detection]:
    """Simple NMS to merge duplicate boxes (used for the classical detector)."""
    if not dets:
        return dets
    boxes = [[d.x1, d.y1, d.w, d.h] for d in dets]
    scores = [d.conf for d in dets]
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, iou_thr)
    return [dets[i] for i in np.array(keep).flatten()]
