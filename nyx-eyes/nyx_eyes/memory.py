"""Rolling buffer, episodic summaries, and local vector search."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RollingMemory:
    def __init__(self, window_sec: float) -> None:
        self.window_sec = window_sec
        self.events: deque[dict[str, Any]] = deque()

    def push(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        t = float(event.get("t", event.get("start", 0.0)))
        cutoff = t - self.window_sec
        while self.events:
            et = float(self.events[0].get("t", self.events[0].get("end", 0.0)))
            if et >= cutoff:
                break
            self.events.popleft()

    def snapshot(self) -> list[dict[str, Any]]:
        return list(self.events)


class VectorIndex:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def add(self, doc_id: str, text: str, meta: dict[str, Any] | None = None) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.docs.append({"id": doc_id, "text": text, "meta": meta or {}})

    def build(self) -> None:
        if not self.docs:
            self._vectorizer = None
            self._matrix = None
            return
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self._matrix = self._vectorizer.fit_transform([d["text"] for d in self.docs])

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self.docs or self._vectorizer is None or self._matrix is None:
            return []
        q = self._vectorizer.transform([query])
        sims = cosine_similarity(q, self._matrix)[0]
        order = np.argsort(-sims)[:k]
        hits = []
        for i in order:
            hits.append(
                {
                    "id": self.docs[int(i)]["id"],
                    "score": round(float(sims[int(i)]), 4),
                    "text": self.docs[int(i)]["text"],
                    "meta": self.docs[int(i)]["meta"],
                }
            )
        return hits

    def to_dict(self) -> dict[str, Any]:
        return {"n_docs": len(self.docs), "docs": self.docs}


def episode_summary(scene: dict[str, Any], events: list[dict[str, Any]]) -> str:
    start, end = scene["start"], scene["end"]
    speech = [e["text"] for e in events if e["type"] == "speech_segment"]
    ocr = []
    for e in events:
        if e["type"] == "ocr":
            ocr.extend(e.get("texts") or [])
    tracks = {}
    for e in events:
        if e["type"] != "track":
            continue
        for obj in e.get("objects") or []:
            tracks.setdefault(obj["track_id"], obj["label"])
    cams = [e.get("camera_direction") for e in events if e["type"] == "flow"]
    cam = _mode([c for c in cams if c]) or "unknown"
    motion = [e.get("motion", 0.0) for e in events if e["type"] == "frame"]
    mean_motion = float(np.mean(motion)) if motion else 0.0
    track_txt = ", ".join(f"{lab}#{tid}" for tid, lab in tracks.items()) or "no tracks"
    speech_txt = " ".join(speech) if speech else "no speech"
    ocr_txt = "; ".join(dict.fromkeys(ocr)) if ocr else "no OCR text"
    return (
        f"Scene {scene['scene_id']} ({start:.2f}-{end:.2f}s): "
        f"mean motion {mean_motion:.2f}, camera {cam}. "
        f"Tracks: {track_txt}. Speech: {speech_txt}. On-screen text: {ocr_txt}."
    )


def _mode(items: list[str]) -> str | None:
    if not items:
        return None
    return max(set(items), key=items.count)
