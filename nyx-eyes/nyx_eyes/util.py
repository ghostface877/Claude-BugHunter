"""Small shared helpers."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_tc(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m = int(seconds // 60)
    s = seconds - 60 * m
    return f"{m:02d}:{s:05.2f}"


def estimate_tokens(text: str) -> dict[str, int]:
    """Cheap local token estimate. Not a model tokenizer."""
    chars = len(text)
    words = len(text.split())
    return {
        "chars": chars,
        "words": words,
        "tokens_chars_div_4": max(1, chars // 4) if text else 0,
        "tokens_words_x_1_3": int(round(words * 1.3)) if text else 0,
    }


def compass_from_delta(dx: float, dy: float, min_mag: float = 1.5) -> tuple[str, float]:
    """Image coordinates: +x right, +y down. Returns (direction, magnitude)."""
    mag = math.hypot(dx, dy)
    if mag < min_mag:
        return "stationary", mag
    # atan2: 0 = right, pi/2 = down
    ang = math.degrees(math.atan2(dy, dx))
    dirs = [
        (0, "right"),
        (45, "down-right"),
        (90, "down"),
        (135, "down-left"),
        (180, "left"),
        (-180, "left"),
        (-135, "up-left"),
        (-90, "up"),
        (-45, "up-right"),
    ]
    best = min(dirs, key=lambda item: abs(_angle_diff(ang, item[0])))
    return best[1], mag


def _angle_diff(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return d


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> float:
        now = time.perf_counter()
        elapsed = now - self.t0
        self.marks[name] = elapsed
        return elapsed

    def span(self, start_mark: str | None = None) -> float:
        if start_mark is None:
            return time.perf_counter() - self.t0
        return time.perf_counter() - (self.t0 + self.marks.get(start_mark, 0.0) - self.marks.get(start_mark, 0.0))
