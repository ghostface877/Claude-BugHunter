"""Contact sheets with burned-in timecodes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .util import fmt_tc


def burn_timecode(frame_bgr: np.ndarray, t: float, extra: str = "") -> np.ndarray:
    out = frame_bgr.copy()
    label = fmt_tc(t)
    if extra:
        label = f"{label}  {extra}"
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 280), 28), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def make_contact_sheet(
    frames: list[tuple[float, np.ndarray]],
    dest: Path,
    cols: int = 4,
    thumb_w: int = 320,
    title: str = "",
) -> Path | None:
    if not frames:
        return None
    thumbs = []
    for t, frame in frames:
        h, w = frame.shape[:2]
        tw = thumb_w
        th = max(1, int(round(h * (tw / max(w, 1)))))
        thumb = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        thumbs.append(burn_timecode(thumb, t))
    th = thumbs[0].shape[0]
    tw = thumbs[0].shape[1]
    cols = max(1, cols)
    rows = (len(thumbs) + cols - 1) // cols
    header = 28 if title else 0
    canvas = np.zeros((header + rows * th, cols * tw, 3), dtype=np.uint8)
    if title:
        cv2.putText(canvas, title[:80], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        y, x = header + r * th, c * tw
        canvas[y : y + th, x : x + tw] = thumb
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), canvas)
    return dest
