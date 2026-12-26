#!/usr/bin/env python3
"""Build a short synthetic clip with known motion, text, and speech."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=20.0)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    fps = 24
    w, h = 640, 360
    n = int(args.seconds * fps)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        silent = td_path / "silent.mp4"
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(silent),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for i in range(n):
            t = i / fps
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            if t < 6:
                frame[:] = (40, 40, 40)
                cv2.putText(frame, "NYX EYES TEST", (120, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            elif t < 12:
                frame[:] = (20, 60, 20)
                x = int(60 + (t - 6) / 6 * 480)
                cv2.circle(frame, (x, 180), 28, (0, 0, 220), -1)
                cv2.putText(frame, "RIGHT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            elif t < 16:
                frame[:] = (60, 20, 20)
                cv2.circle(frame, (540, 180), 28, (0, 0, 220), -1)
                cv2.putText(frame, "SPEAKING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            else:
                frame[:] = (20, 20, 70)
                x = int(540 - (t - 16) / max(args.seconds - 16, 0.1) * 460)
                cv2.circle(frame, (x, 180), 28, (0, 0, 220), -1)
                cv2.putText(frame, "LEFT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode fixture video")

        wav = td_path / "speech.wav"
        _make_speech(wav, args.seconds)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(silent),
                "-i",
                str(wav),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-t",
                str(args.seconds),
                str(out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(out)
    return 0


def _make_speech(wav: Path, seconds: float) -> None:
    line = wav.with_name("line.wav")
    spoken = wav.with_suffix(".aiff")
    if shutil.which("say"):
        subprocess.run(["say", "-o", str(spoken), "the red marker is moving"], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(spoken), "-ar", "16000", "-ac", "1", str(line)],
            check=True,
        )
    elif shutil.which("espeak-ng") or shutil.which("espeak"):
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        subprocess.run([exe, "-w", str(line), "the red marker is moving"], check=True)
    else:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2",
                "-ar",
                "16000",
                str(line),
            ],
            check=True,
        )
    # Place the spoken line at t=12s on a silent bed of the full clip length.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=16000:cl=mono:d={seconds}",
            "-i",
            str(line),
            "-filter_complex",
            "[1:a]adelay=12000:all=1[s];[0:a][s]amix=inputs=2:duration=first:dropout_transition=0[a]",
            "-map",
            "[a]",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(wav),
        ],
        check=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
