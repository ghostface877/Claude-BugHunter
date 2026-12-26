"""Object tracking: YOLO + ByteTrack when available, else motion blobs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .util import compass_from_delta


@dataclass
class TrackState:
    track_id: int
    label: str
    bbox: list[float]
    conf: float
    history: list[dict[str, Any]] = field(default_factory=list)
    missed: int = 0


class YoloByteTracker:
    def __init__(self, model_name: str, conf: float) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf = conf
        self.backend = "yolo+bytetrack"

    def update(self, frame_bgr: np.ndarray, t: float) -> list[dict[str, Any]]:
        results = self.model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf,
            verbose=False,
        )
        out: list[dict[str, Any]] = []
        if not results:
            return out
        r0 = results[0]
        if r0.boxes is None or r0.boxes.id is None:
            return out
        names = r0.names or {}
        ids = r0.boxes.id.int().tolist()
        xyxy = r0.boxes.xyxy.tolist()
        cls = r0.boxes.cls.int().tolist()
        confs = r0.boxes.conf.tolist()
        for tid, box, c, cf in zip(ids, xyxy, cls, confs):
            out.append(
                {
                    "track_id": int(tid),
                    "label": str(names.get(int(c), c)),
                    "bbox": [round(float(x), 1) for x in box],
                    "conf": round(float(cf), 3),
                    "t": t,
                }
            )
        return out


class SimpleMotionTracker:
    """Background-subtraction blobs with greedy centroid matching."""

    def __init__(self) -> None:
        self.backend = "simple-motion"
        self.bg = cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=24, detectShadows=False)
        self.tracks: dict[int, TrackState] = {}
        self.next_id = 1

    def update(self, frame_bgr: np.ndarray, t: float) -> list[dict[str, Any]]:
        mask = self.bg.apply(frame_bgr)
        mask = cv2.medianBlur(mask, 5)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame_bgr.shape[:2]
        min_area = max(80.0, 0.004 * h * w)
        max_area = 0.45 * h * w
        dets: list[list[float]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            dets.append([float(x), float(y), float(x + bw), float(y + bh)])
        assigned = self._match(dets, t)
        return assigned

    def _match(self, dets: list[list[float]], t: float) -> list[dict[str, Any]]:
        unused_tracks = set(self.tracks)
        unused_dets = set(range(len(dets)))
        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            tc = _center(tr.bbox)
            for i, box in enumerate(dets):
                iou = _iou(tr.bbox, box)
                dist = float(np.hypot(tc[0] - _center(box)[0], tc[1] - _center(box)[1]))
                # Prefer IoU; fall back to centroid proximity when the blob jumped
                # between sparse samples.
                score = iou if iou >= 0.12 else (0.11 if dist <= 90 else 0.0)
                pairs.append((score, tid, i))
        pairs.sort(reverse=True)
        for score, tid, i in pairs:
            if score < 0.11:
                break
            if tid not in unused_tracks or i not in unused_dets:
                continue
            unused_tracks.remove(tid)
            unused_dets.remove(i)
            tr = self.tracks[tid]
            tr.bbox = dets[i]
            tr.missed = 0
            tr.history.append({"t": t, "bbox": dets[i]})
        for tid in list(unused_tracks):
            self.tracks[tid].missed += 1
            if self.tracks[tid].missed > 8:
                del self.tracks[tid]
        for i in unused_dets:
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = TrackState(
                track_id=tid,
                label="moving-region",
                bbox=dets[i],
                conf=0.4,
                history=[{"t": t, "bbox": dets[i]}],
            )
        out = []
        for tr in self.tracks.values():
            if tr.missed == 0:
                out.append(
                    {
                        "track_id": tr.track_id,
                        "label": tr.label,
                        "bbox": [round(x, 1) for x in tr.bbox],
                        "conf": tr.conf,
                        "t": t,
                    }
                )
        return out


def build_tracker(use_yolo: bool, model_name: str, conf: float) -> tuple[Any, str, str | None]:
    if use_yolo:
        try:
            tracker = YoloByteTracker(model_name, conf)
            return tracker, tracker.backend, None
        except Exception as exc:
            simple = SimpleMotionTracker()
            return simple, simple.backend, f"YOLO unavailable ({exc}); using simple tracker"
    simple = SimpleMotionTracker()
    return simple, simple.backend, None


def summarize_tracks(observations: list[dict[str, Any]], frame_w: int, frame_h: int) -> list[dict[str, Any]]:
    by_id: dict[int, list[dict[str, Any]]] = {}
    for obs in observations:
        by_id.setdefault(int(obs["track_id"]), []).append(obs)
    summaries = []
    diag = max(1.0, float(np.hypot(frame_w, frame_h)))
    for tid, items in sorted(by_id.items()):
        items = sorted(items, key=lambda x: x["t"])
        c0 = _center(items[0]["bbox"])
        c1 = _center(items[-1]["bbox"])
        dx = c1[0] - c0[0]
        dy = c1[1] - c0[1]
        direction, mag = compass_from_delta(dx, dy, min_mag=max(8.0, 0.02 * diag))
        labels = [it["label"] for it in items]
        label = max(set(labels), key=labels.count)
        summaries.append(
            {
                "track_id": tid,
                "label": label,
                "first_t": items[0]["t"],
                "last_t": items[-1]["t"],
                "n_obs": len(items),
                "start_center": [round(c0[0], 1), round(c0[1], 1)],
                "end_center": [round(c1[0], 1), round(c1[1], 1)],
                "dx": round(dx, 1),
                "dy": round(dy, 1),
                "direction": direction,
                "displacement_px": round(mag, 1),
            }
        )
    return summaries


def displacement_after(
    observations: list[dict[str, Any]],
    t_after: float,
    track_id: int | None = None,
    frame_w: int = 640,
    frame_h: int = 480,
) -> list[dict[str, Any]]:
    later = [o for o in observations if o["t"] >= t_after - 1e-6]
    if track_id is not None:
        later = [o for o in later if int(o["track_id"]) == track_id]
    return summarize_tracks(later, frame_w, frame_h)


def _center(bbox: list[float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def _iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0
