"""Local speech recognition with word timestamps.

Run as a module so OpenCV and PyAV are not loaded in the same process:
    python -m nyx_eyes.asr audio.wav out.json --model tiny.en
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_wav_mono16k(wav_path: Path):
    """Load PCM WAV as float32 mono 16 kHz without PyAV.

    faster-whisper 1.2.x calls av.open(..., metadata_errors=...), which breaks on
    PyAV 19. Feeding a numpy array skips that decoder path.
    """
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sampwidth != 2:
        raise RuntimeError(f"Expected 16-bit WAV, got sampwidth={sampwidth}")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and len(audio):
        duration = len(audio) / float(rate)
        target_n = int(round(duration * 16000))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=max(target_n, 1), endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


def transcribe_wav(
    wav_path: Path,
    model_name: str = "tiny.en",
    device: str = "cpu",
    compute_type: str = "int8",
) -> dict[str, Any]:
    from faster_whisper import WhisperModel

    audio = load_wav_mono16k(wav_path)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        audio,
        word_timestamps=True,
        vad_filter=True,
        beam_size=1,
    )
    segments: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    for seg in segments_iter:
        seg_words = []
        for w in seg.words or []:
            item = {
                "word": (w.word or "").strip(),
                "start": float(w.start),
                "end": float(w.end),
                "probability": float(getattr(w, "probability", 0.0) or 0.0),
            }
            if item["word"]:
                words.append(item)
                seg_words.append(item)
        segments.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": (seg.text or "").strip(),
                "words": seg_words,
            }
        )
    text = " ".join(s["text"] for s in segments).strip()
    return {
        "model": model_name,
        "language": getattr(info, "language", None),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "duration": float(getattr(info, "duration", 0.0) or 0.0),
        "text": text,
        "segments": segments,
        "words": words,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe a WAV with faster-whisper")
    parser.add_argument("wav")
    parser.add_argument("out_json")
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    args = parser.parse_args(argv)
    result = transcribe_wav(Path(args.wav), args.model, args.device, args.compute_type)
    Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
