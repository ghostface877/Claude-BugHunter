#!/usr/bin/env python3
"""Download a short public clip, run Nyx Eyes, and answer temporal questions."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nyx_eyes.config import EyesConfig
from nyx_eyes.pipeline import run_pipeline
from nyx_eyes.query import answer

COMMONS_URL = "https://commons.wikimedia.org/wiki/Special:FilePath/Edison_speech,_1920s.ogv"
SOURCE_PAGE = "https://commons.wikimedia.org/wiki/File:Edison_speech,_1920s.ogv"


def main() -> int:
    work = ROOT / "runs" / "public_edison"
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "edison_speech_1920s.ogv"
    clip = work / "edison_24s.mp4"
    if not raw.exists():
        req = urllib.request.Request(COMMONS_URL, headers={"User-Agent": "NyxEyes/2.0 (local perception test)"})
        with urllib.request.urlopen(req) as resp, raw.open("wb") as fh:
            fh.write(resp.read())
    # Short public clip: first 24 seconds of the Commons newsreel, starting at 8s
    # so the test window 12-18s falls inside continuous speech.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            "8",
            "-t",
            "24",
            "-i",
            str(raw),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(clip),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cfg = EyesConfig(max_fps=12.0, whisper_model="base.en", use_yolo=True)
    result = run_pipeline(str(clip), work / "eyes", cfg)
    questions = [
        "what happened at 12-18s",
        "which direction did the person move after speaking",
    ]
    answers = [answer(work / "eyes", q) for q in questions]
    payload = {
        "source_page": SOURCE_PAGE,
        "download_url": COMMONS_URL,
        "clip": str(clip),
        "clip_note": "24s excerpt starting at 8s of the public-domain Commons file",
        "metrics": result["metrics"],
        "answers": answers,
        "transcript": result["timeline"].get("transcript", {}).get("text"),
        "track_summaries": result["timeline"].get("track_summaries"),
        "backends": result["timeline"].get("backends"),
    }
    out = work / "public_test_results.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
