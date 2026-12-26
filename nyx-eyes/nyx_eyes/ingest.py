"""Media ingest: local files, URLs via yt-dlp, ffmpeg audio extract."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def which_or_raise(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Required tool not found on PATH: {name}")
    return path


def is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"}


def download_url(url: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(dest_dir / "source.%(ext)s")
    yt = shutil.which("yt-dlp")
    if yt:
        cmd = [
            yt,
            "-f",
            "bv*[height<=720]+ba/b[height<=720]/b",
            "--no-playlist",
            "-o",
            out_tmpl,
            url,
        ]
        subprocess.run(cmd, check=True)
    else:
        # Direct file fallback.
        import urllib.request

        suffix = Path(urlparse(url).path).suffix or ".mp4"
        dest = dest_dir / f"source{suffix}"
        urllib.request.urlretrieve(url, dest)
        return dest
    matches = sorted(dest_dir.glob("source.*"))
    if not matches:
        raise RuntimeError(f"Download produced no file for {url}")
    return matches[0]


def resolve_source(source: str, work_dir: Path) -> Path:
    if is_url(source):
        return download_url(source, work_dir / "download")
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def probe(path: Path) -> dict[str, Any]:
    ffprobe = which_or_raise("ffprobe")
    raw = subprocess.check_output(
        [
            ffprobe,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(raw)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not video:
        raise RuntimeError(f"No video stream in {path}")
    fps = _parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1")
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0.0)
    return {
        "path": str(path),
        "duration_sec": duration,
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": fps,
        "video_codec": video.get("codec_name"),
        "has_audio": audio is not None,
        "audio_codec": None if audio is None else audio.get("codec_name"),
        "nb_frames": int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None,
    }


def extract_audio(video_path: Path, wav_path: Path, max_seconds: float | None = None) -> Path | None:
    meta_has_audio = probe(video_path)["has_audio"]
    if not meta_has_audio:
        return None
    ffmpeg = which_or_raise("ffmpeg")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000"]
    if max_seconds is not None:
        cmd.extend(["-t", str(max_seconds)])
    cmd.append(str(wav_path))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return wav_path


def _parse_fps(rate: str) -> float:
    if not rate or rate == "0/0":
        return 0.0
    if "/" in rate:
        num, den = rate.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(rate)
