"""Adaptive sampling, scene cuts, and optical flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import EyesConfig
from .util import compass_from_delta


@dataclass
class SampleDecision:
    keep: bool
    target_fps: float
    motion: float
    scene_cut: bool
    hist_corr: float


class AdaptiveSampler:
    def __init__(self, cfg: EyesConfig) -> None:
        self.cfg = cfg
        self.prev_gray: np.ndarray | None = None
        self.prev_hsv: np.ndarray | None = None
        self.last_kept_gray: np.ndarray | None = None
        self.last_kept_t = -1e9
        self.interval_motion = 0.0

    def observe(self, frame_bgr: np.ndarray, t: float, force: bool = False) -> SampleDecision:
        small = _resize_width(frame_bgr, 240)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        motion = 0.0
        corr = 1.0
        cut = False
        if self.prev_gray is not None:
            # Consecutive-frame difference catches cuts and fast changes.
            step_diff = cv2.absdiff(gray, self.prev_gray)
            step = motion_score(step_diff)
            # Difference versus the last kept frame catches slow motion that
            # looks quiet from one source frame to the next.
            held = (
                motion_score(cv2.absdiff(gray, self.last_kept_gray))
                if self.last_kept_gray is not None
                else step
            )
            motion = max(step, held)
            self.interval_motion = max(self.interval_motion, held)
            corr = _hist_corr(self.prev_hsv, hsv)
            cut = corr < self.cfg.scene_corr_thresh or float(step_diff.mean()) >= self.cfg.scene_diff_thresh
        # Rate follows change since the last kept frame, so a slow mover still
        # raises FPS before a full static second has elapsed.
        rate_motion = self.interval_motion if self.last_kept_gray is not None else motion
        target = target_fps(rate_motion, self.cfg)
        due = (t - self.last_kept_t) >= (1.0 / max(target, 0.1) - 1e-3)
        keep = force or cut or self.prev_gray is None or due
        if keep:
            self.last_kept_t = t
            self.last_kept_gray = gray
            self.interval_motion = 0.0
        self.prev_gray = gray
        self.prev_hsv = hsv
        return SampleDecision(keep=keep, target_fps=target, motion=motion, scene_cut=cut, hist_corr=corr)


def motion_score(diff: np.ndarray) -> float:
    """Score that stays sensitive when only part of the frame moves."""
    mean = float(diff.mean())
    p95 = float(np.percentile(diff, 95))
    frac = float((diff > 12).mean())
    # Small moving objects change few pixels; weight the changed-pixel fraction
    # so a circle or person still lifts the sample rate.
    return max(mean * 4.0, p95 * 0.18, frac * 280.0)


def target_fps(motion: float, cfg: EyesConfig) -> float:
    if motion <= cfg.static_motion:
        return cfg.min_fps
    # Once the picture is no longer static, jump into the 8 FPS band, then
    # climb toward max_fps as motion increases.
    motion_floor = min(cfg.max_fps, max(cfg.min_fps, 8.0))
    if motion >= cfg.high_motion:
        return cfg.max_fps
    span = max(1e-6, cfg.high_motion - cfg.static_motion)
    alpha = (motion - cfg.static_motion) / span
    return motion_floor + alpha * (cfg.max_fps - motion_floor)


def _resize_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    nh = max(1, int(round(h * (width / w))))
    return cv2.resize(frame, (width, nh), interpolation=cv2.INTER_AREA)


def _hist_corr(prev_hsv: np.ndarray, hsv: np.ndarray) -> float:
    hist_a = cv2.calcHist([prev_hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))


class FlowEstimator:
    def __init__(self, cfg: EyesConfig) -> None:
        self.cfg = cfg
        self.method = cfg.flow_method
        self._raft = None
        self._raft_failed = False
        if self.method == "raft":
            self._try_load_raft()

    def _try_load_raft(self) -> None:
        try:
            import torch
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

            weights = Raft_Small_Weights.DEFAULT
            model = raft_small(weights=weights, progress=False)
            model.eval()
            self._raft = (torch, model, weights.transforms())
            self.method = "raft"
        except Exception:
            self._raft = None
            self._raft_failed = True
            self.method = "farneback"

    def estimate(self, prev_bgr: np.ndarray, next_bgr: np.ndarray) -> dict[str, Any]:
        prev = _resize_width(prev_bgr, self.cfg.flow_width)
        nxt = _resize_width(next_bgr, self.cfg.flow_width)
        if prev.shape != nxt.shape:
            nxt = cv2.resize(nxt, (prev.shape[1], prev.shape[0]))
        if self.method == "raft" and self._raft is not None:
            flow = self._raft_flow(prev, nxt)
        else:
            flow = _farneback(prev, nxt)
        return summarize_flow(flow, self.method)

    def _raft_flow(self, prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
        torch, model, _transforms = self._raft
        h, w = prev.shape[:2]
        nh, nw = (h // 8) * 8, (w // 8) * 8
        nh, nw = max(nh, 8), max(nw, 8)
        a = cv2.resize(prev, (nw, nh))
        b = cv2.resize(nxt, (nw, nh))
        ta = torch.from_numpy(a[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
        tb = torch.from_numpy(b[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
        ta = (ta - 0.5) / 0.5
        tb = (tb - 0.5) / 0.5
        with torch.no_grad():
            pred = model(ta.unsqueeze(0), tb.unsqueeze(0))[-1][0]
        flow = pred.permute(1, 2, 0).cpu().numpy()
        if (nh, nw) != (h, w):
            flow = cv2.resize(flow, (w, h))
            flow[..., 0] *= w / nw
            flow[..., 1] *= h / nh
        return flow


def _farneback(prev_bgr: np.ndarray, next_bgr: np.ndarray) -> np.ndarray:
    prev = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    nxt = cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def summarize_flow(flow: np.ndarray, method: str) -> dict[str, Any]:
    dx = flow[..., 0]
    dy = flow[..., 1]
    mag = np.sqrt(dx * dx + dy * dy)
    mean_dx = float(dx.mean())
    mean_dy = float(dy.mean())
    med_dx = float(np.median(dx))
    med_dy = float(np.median(dy))
    mean_mag = float(mag.mean())
    # Residual after removing camera (median) translation.
    res = np.sqrt((dx - med_dx) ** 2 + (dy - med_dy) ** 2)
    obj_mask = res > max(1.0, float(np.median(res)) * 1.8)
    if obj_mask.any():
        obj_dx = float(dx[obj_mask].mean())
        obj_dy = float(dy[obj_mask].mean())
    else:
        obj_dx, obj_dy = mean_dx, mean_dy
    cam_dir, cam_mag = compass_from_delta(med_dx, med_dy, min_mag=0.35)
    obj_dir, obj_mag = compass_from_delta(obj_dx, obj_dy, min_mag=0.6)
    glob_dir, glob_mag = compass_from_delta(mean_dx, mean_dy, min_mag=0.45)
    return {
        "method": method,
        "mean_dx": round(mean_dx, 3),
        "mean_dy": round(mean_dy, 3),
        "median_dx": round(med_dx, 3),
        "median_dy": round(med_dy, 3),
        "mean_magnitude": round(mean_mag, 3),
        "global_direction": glob_dir,
        "global_magnitude": round(glob_mag, 3),
        "camera_direction": cam_dir,
        "camera_magnitude": round(cam_mag, 3),
        "object_direction": obj_dir,
        "object_magnitude": round(obj_mag, 3),
        "object_dx": round(obj_dx, 3),
        "object_dy": round(obj_dy, 3),
    }


def scenes_from_cuts(cut_times: list[float], duration: float) -> list[dict[str, Any]]:
    bounds = [0.0] + [t for t in cut_times if 0.05 < t < duration - 0.05] + [duration]
    # Dedup near-duplicate cuts.
    cleaned = [bounds[0]]
    for t in bounds[1:]:
        if t - cleaned[-1] >= 0.35:
            cleaned.append(t)
    if cleaned[-1] < duration:
        cleaned.append(duration)
    scenes = []
    for i in range(len(cleaned) - 1):
        scenes.append(
            {
                "scene_id": i,
                "start": round(cleaned[i], 3),
                "end": round(cleaned[i + 1], 3),
            }
        )
    return scenes
