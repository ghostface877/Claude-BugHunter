"""On-screen text via Tesseract, with a no-op fallback."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def ocr_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def read_frame(frame_bgr: np.ndarray, min_conf: float = 45.0) -> list[dict[str, Any]]:
    try:
        import pytesseract
    except Exception:
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = 2.0 if max(h, w) < 700 else 1.0
    if scale != 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 5, 40, 40)
    try:
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    lines: dict[tuple[int, int, int], list[str]] = {}
    confs: dict[tuple[int, int, int], list[float]] = {}
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not text or conf < min_conf:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        lines.setdefault(key, []).append(text)
        confs.setdefault(key, []).append(conf)
    out = []
    for key, parts in lines.items():
        joined = " ".join(parts).strip()
        if len(joined) < 2:
            continue
        out.append(
            {
                "text": joined,
                "confidence": round(sum(confs[key]) / len(confs[key]), 1),
            }
        )
    return out


def similar(a: str, b: str) -> bool:
    aa = "".join(ch.lower() for ch in a if ch.isalnum() or ch.isspace()).split()
    bb = "".join(ch.lower() for ch in b if ch.isalnum() or ch.isspace()).split()
    if not aa or not bb:
        return False
    sa, sb = set(aa), set(bb)
    return len(sa & sb) / max(1, len(sa | sb)) >= 0.7
