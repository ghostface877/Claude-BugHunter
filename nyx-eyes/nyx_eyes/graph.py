"""Persistent scene graph: entities, relations, camera motion."""

from __future__ import annotations

from typing import Any

from .track import _center


def build_scene_graph(
    scenes: list[dict[str, Any]],
    track_obs: list[dict[str, Any]],
    flow_events: list[dict[str, Any]],
    ocr_events: list[dict[str, Any]],
    speech_segments: list[dict[str, Any]],
    track_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    entities = []
    for tr in track_summaries:
        entities.append(
            {
                "id": f"track-{tr['track_id']}",
                "kind": "object",
                "label": tr["label"],
                "track_id": tr["track_id"],
                "first_t": tr["first_t"],
                "last_t": tr["last_t"],
                "direction": tr["direction"],
            }
        )
    if speech_segments:
        entities.append(
            {
                "id": "speech-main",
                "kind": "speech",
                "label": "narration-or-dialogue",
                "first_t": speech_segments[0]["start"],
                "last_t": speech_segments[-1]["end"],
            }
        )
    seen_text: dict[str, dict[str, Any]] = {}
    for ev in ocr_events:
        for text in ev.get("texts") or []:
            key = text.lower()
            if key not in seen_text:
                seen_text[key] = {
                    "id": f"ocr-{len(seen_text)+1}",
                    "kind": "onscreen_text",
                    "label": text,
                    "first_t": ev["t"],
                    "last_t": ev["t"],
                }
            else:
                seen_text[key]["last_t"] = ev["t"]
    entities.extend(seen_text.values())

    scene_nodes = []
    for scene in scenes:
        sid = scene["scene_id"]
        t0, t1 = scene["start"], scene["end"]
        flows = [f for f in flow_events if t0 <= f["t"] <= t1]
        cam_dirs = [f.get("camera_direction") for f in flows if f.get("camera_direction")]
        cam = max(set(cam_dirs), key=cam_dirs.count) if cam_dirs else "unknown"
        mean_cam_mag = (
            sum(float(f.get("camera_magnitude") or 0.0) for f in flows) / len(flows) if flows else 0.0
        )
        objs = [o for o in track_obs if t0 <= o["t"] <= t1]
        relations = _relations_at_mid(objs, t0, t1)
        present = sorted({f"track-{o['track_id']}" for o in objs})
        speech_here = [
            s["text"] for s in speech_segments if not (s["end"] < t0 or s["start"] > t1)
        ]
        scene_nodes.append(
            {
                "scene_id": sid,
                "start": t0,
                "end": t1,
                "camera_motion": cam,
                "camera_magnitude": round(mean_cam_mag, 3),
                "entities_present": present,
                "relations": relations,
                "speech": speech_here,
            }
        )
    return {"entities": entities, "scenes": scene_nodes}


def _relations_at_mid(objs: list[dict[str, Any]], t0: float, t1: float) -> list[dict[str, Any]]:
    if not objs:
        return []
    mid = 0.5 * (t0 + t1)
    # nearest observation time
    times = sorted({o["t"] for o in objs})
    t_ref = min(times, key=lambda t: abs(t - mid))
    frame_objs = [o for o in objs if abs(o["t"] - t_ref) < 1e-6]
    rels = []
    for i, a in enumerate(frame_objs):
        for b in frame_objs[i + 1 :]:
            ca, cb = _center(a["bbox"]), _center(b["bbox"])
            if ca[0] < cb[0] - 8:
                rels.append({"a": f"track-{a['track_id']}", "rel": "left_of", "b": f"track-{b['track_id']}", "t": t_ref})
            elif cb[0] < ca[0] - 8:
                rels.append({"a": f"track-{b['track_id']}", "rel": "left_of", "b": f"track-{a['track_id']}", "t": t_ref})
            if ca[1] < cb[1] - 8:
                rels.append({"a": f"track-{a['track_id']}", "rel": "above", "b": f"track-{b['track_id']}", "t": t_ref})
            elif cb[1] < ca[1] - 8:
                rels.append({"a": f"track-{b['track_id']}", "rel": "above", "b": f"track-{a['track_id']}", "t": t_ref})
    return rels[:40]
