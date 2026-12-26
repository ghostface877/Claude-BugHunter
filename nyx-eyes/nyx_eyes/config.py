"""Runtime configuration for the perception pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class EyesConfig:
    min_fps: float = 1.0
    max_fps: float = 12.0
    static_motion: float = 1.8
    high_motion: float = 6.5
    scene_corr_thresh: float = 0.55
    scene_diff_thresh: float = 28.0
    flow_width: int = 320
    whisper_model: str = "base.en"
    whisper_device: str = "cpu"
    whisper_compute: str = "int8"
    yolo_model: str = "yolov8n.pt"
    yolo_conf: float = 0.30
    ocr_min_conf: float = 45.0
    ocr_every_sec: float = 1.0
    memory_window_sec: float = 8.0
    contact_cols: int = 4
    contact_thumb_w: int = 320
    use_yolo: bool = True
    flow_method: str = "farneback"  # farneback | raft
    max_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
