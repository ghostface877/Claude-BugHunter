"""Answer temporal questions from a finished run directory."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .memory import VectorIndex
from .track import displacement_after
from .util import fmt_tc, read_json

RANGE_RE = re.compile(
    r"(?P<a>\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?\s*(?:-|–|—|to)\s*(?P<b>\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?",
    re.I,
)
AT_RE = re.compile(r"\bat\s+(?P<t>\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)?\b", re.I)
DIR_RE = re.compile(r"\b(direction|move|moved|moving|went|goes)\b", re.I)
AFTER_SPEECH_RE = re.compile(r"after\s+(speaking|speech|talking|saying|he spoke|she spoke)", re.I)


def load_run(run_dir: Path) -> dict[str, Any]:
    timeline = read_json(run_dir / "timeline.json")
    memory = read_json(run_dir / "memory.json") if (run_dir / "memory.json").exists() else {}
    return {"timeline": timeline, "memory": memory, "run_dir": str(run_dir)}


def answer(run_dir: Path, question: str) -> dict[str, Any]:
    data = load_run(run_dir)
    timeline = data["timeline"]
    events = timeline.get("events") or []
    q = question.strip()
    evidence: list[str] = []
    parts: list[str] = []

    rng = RANGE_RE.search(q)
    at = AT_RE.search(q)
    t0 = t1 = None
    if rng:
        t0, t1 = float(rng.group("a")), float(rng.group("b"))
        if t1 < t0:
            t0, t1 = t1, t0
    elif at:
        t = float(at.group("t"))
        t0, t1 = max(0.0, t - 0.75), t + 0.75

    if t0 is not None and t1 is not None:
        window = [e for e in events if _overlaps(e, t0, t1)]
        parts.append(_describe_window(window, t0, t1))
        evidence.append(f"events overlapping {t0:.2f}-{t1:.2f}s: {len(window)}")

    if DIR_RE.search(q) or AFTER_SPEECH_RE.search(q):
        parts.append(_direction_answer(timeline, q))

    # Retrieval over episodic memory for anything else, or as support.
    hits = _search_memory(data["memory"], q)
    if hits:
        evidence.append("vector hits: " + "; ".join(f"{h['id']} ({h['score']})" for h in hits[:3]))
        if not parts:
            parts.append("Closest episodic notes: " + " | ".join(h["text"] for h in hits[:3]))

    if not parts:
        text = timeline.get("transcript", {}).get("text") or ""
        parts.append(
            "No structured parse matched. Transcript excerpt: "
            + (text[:400] if text else "(empty)")
        )

    return {
        "question": q,
        "answer": " ".join(p for p in parts if p).strip(),
        "evidence": evidence,
        "retrieval": hits[:5],
        "limits": "Answers come from sampled frames, local ASR, OCR, and tracks. They are not human watching.",
    }


def _overlaps(event: dict[str, Any], t0: float, t1: float) -> bool:
    if "start" in event and "end" in event:
        return not (float(event["end"]) < t0 or float(event["start"]) > t1)
    t = float(event.get("t", 0.0))
    return t0 <= t <= t1


def _describe_window(events: list[dict[str, Any]], t0: float, t1: float) -> str:
    speech = [e.get("text", "") for e in events if e.get("type") == "speech_segment"]
    words = [e.get("word", "") for e in events if e.get("type") == "speech_word"]
    ocr = []
    for e in events:
        if e.get("type") == "ocr":
            ocr.extend(e.get("texts") or [])
    tracks: dict[int, str] = {}
    dirs = []
    cams = []
    cuts = [e for e in events if e.get("type") == "scene_cut"]
    for e in events:
        if e.get("type") == "track":
            for obj in e.get("objects") or []:
                tracks[int(obj["track_id"])] = obj.get("label", "object")
        if e.get("type") == "flow":
            dirs.append(e.get("object_direction"))
            cams.append(e.get("camera_direction"))
    speech_txt = " ".join(speech).strip() or " ".join(words).strip() or "no transcribed speech"
    ocr_txt = "; ".join(dict.fromkeys(ocr)) if ocr else "no OCR text"
    track_txt = ", ".join(f"{lab}#{tid}" for tid, lab in tracks.items()) or "no tracks"
    motion_txt = _mode(dirs) or "unknown"
    cam_txt = _mode(cams) or "unknown"
    cut_txt = f"{len(cuts)} scene cut(s)" if cuts else "no scene cut"
    return (
        f"From {fmt_tc(t0)} to {fmt_tc(t1)}: speech [{speech_txt}]. "
        f"Visible tracks: {track_txt}. Dominant object-flow direction: {motion_txt}. "
        f"Camera: {cam_txt}. {cut_txt}. On-screen text: {ocr_txt}."
    )


def _direction_answer(timeline: dict[str, Any], question: str) -> str:
    speech_segments = timeline.get("transcript", {}).get("segments") or []
    track_obs = []
    for e in timeline.get("events") or []:
        if e.get("type") == "track":
            for obj in e.get("objects") or []:
                item = dict(obj)
                item["t"] = e["t"]
                track_obs.append(item)
    meta = timeline.get("video") or {}
    w, h = int(meta.get("width") or 640), int(meta.get("height") or 480)
    duration = float(meta.get("duration_sec") or 0.0)
    if AFTER_SPEECH_RE.search(question) and speech_segments:
        speech_end = float(speech_segments[-1]["end"])
        speech_start = float(speech_segments[0]["start"])
        # If speech runs to the end of the clip, "after speaking" has little post-speech video.
        if duration and (duration - speech_end) < 1.5:
            t_after = speech_start
            when = (
                f"during speech, because speech continues nearly to the end of the clip "
                f"({speech_start:.2f}-{speech_end:.2f}s) and leaves under 1.5s afterward"
            )
        else:
            t_after = speech_end
            when = f"after speech ended at {t_after:.2f}s"
        summaries = displacement_after(track_obs, t_after, frame_w=w, frame_h=h)
    else:
        summaries = timeline.get("track_summaries") or []
        when = "across the clip"
        t_after = 0.0
    label_hint = _label_hint(question)
    if label_hint:
        filtered = [s for s in summaries if label_hint in str(s.get("label", "")).lower()]
        if filtered:
            summaries = filtered
    if not summaries:
        # Fall back to optical-flow object direction after t_after.
        flows = [
            e
            for e in timeline.get("events") or []
            if e.get("type") == "flow" and float(e.get("t", 0)) >= t_after
        ]
        dirs = [e.get("object_direction") for e in flows if e.get("object_direction")]
        direction = _mode(dirs) or "unknown"
        return f"No stable track {when}. Optical-flow object motion is mostly {direction}."
    bits = []
    for s in summaries:
        bits.append(
            f"{s['label']}#{s['track_id']} moved {s['direction']} "
            f"(dx={s['dx']}, dy={s['dy']}, {s['displacement_px']} px) "
            f"from {s['first_t']:.2f}s to {s['last_t']:.2f}s"
        )
    return f"Track motion {when}: " + "; ".join(bits) + "."


def _label_hint(question: str) -> str | None:
    q = question.lower()
    for word in ("person", "man", "woman", "car", "bicycle", "bike", "dog", "cat", "circle", "marker"):
        if word in q:
            return "person" if word in {"man", "woman"} else word
    return None


def _search_memory(memory: dict[str, Any], query: str) -> list[dict[str, Any]]:
    docs = memory.get("docs") or []
    index = VectorIndex()
    for doc in docs:
        index.add(doc["id"], doc["text"], doc.get("meta") or {})
    index.build()
    return index.search(query, k=5)


def _mode(items: list[Any]) -> str | None:
    vals = [str(x) for x in items if x]
    if not vals:
        return None
    return max(set(vals), key=vals.count)
