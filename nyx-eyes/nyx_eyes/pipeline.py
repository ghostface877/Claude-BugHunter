"""End-to-end Nyx Eyes v2 pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2

from .config import EyesConfig, ensure_dir
from .contact import make_contact_sheet
from .graph import build_scene_graph
from .ingest import extract_audio, probe, resolve_source
from .memory import RollingMemory, VectorIndex, episode_summary
from .ocr import ocr_available, read_frame, similar
from .track import build_tracker, summarize_tracks
from .util import estimate_tokens, fmt_tc, write_json
from .vision import AdaptiveSampler, FlowEstimator, scenes_from_cuts


def run_pipeline(source: str, out_dir: Path, cfg: EyesConfig | None = None) -> dict[str, Any]:
    cfg = cfg or EyesConfig()
    out_dir = ensure_dir(Path(out_dir))
    t_all = time.perf_counter()
    stages: dict[str, float] = {}

    t0 = time.perf_counter()
    video_path = resolve_source(source, out_dir)
    meta = probe(video_path)
    if cfg.max_seconds is not None:
        meta["duration_sec"] = min(meta["duration_sec"], cfg.max_seconds)
    stages["ingest"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    wav = extract_audio(video_path, out_dir / "audio.wav", cfg.max_seconds)
    transcript = _run_asr(wav, out_dir, cfg) if wav else _empty_transcript()
    stages["asr"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    visual = _visual_pass(video_path, meta, cfg, out_dir)
    stages["vision"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    events = _merge_events(visual, transcript)
    scenes = visual["scenes"]
    track_summaries = summarize_tracks(visual["track_obs"], meta["width"], meta["height"])
    graph = build_scene_graph(
        scenes,
        visual["track_obs"],
        visual["flow_events"],
        visual["ocr_events"],
        transcript.get("segments") or [],
        track_summaries,
    )
    memory_payload = _build_memory(scenes, events, transcript, cfg)
    stages["graph_memory"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sheets = _write_contact_sheets(visual["kept_frames"], scenes, out_dir, cfg)
    stages["contact_sheets"] = time.perf_counter() - t0

    wall = time.perf_counter() - t_all
    duration = float(meta["duration_sec"] or 0.0)
    n_src = visual["source_frames"]
    n_kept = len(visual["kept_frames"])
    timeline = {
        "schema": "nyx-eyes-v2-timeline",
        "video": meta,
        "config": cfg.to_dict(),
        "backends": visual["backends"]
        | {
            "asr": (
                "faster-whisper"
                if wav and not transcript.get("error")
                else ("failed" if wav else "none")
            ),
            "ocr": "tesseract" if visual["backends"].get("ocr") else "unavailable",
        },
        "scenes": scenes,
        "transcript": transcript,
        "track_summaries": track_summaries,
        "events": events,
        "contact_sheets": sheets,
    }
    write_json(out_dir / "timeline.json", timeline)
    write_json(out_dir / "scene_graph.json", graph)
    write_json(out_dir / "memory.json", memory_payload)
    write_json(out_dir / "transcript.json", transcript)

    timeline_text = json.dumps(timeline, ensure_ascii=False)
    summary_text = "\n".join(ep["summary"] for ep in memory_payload["episodes"])
    metrics = {
        "wall_sec": round(wall, 3),
        "video_duration_sec": round(duration, 3),
        "realtime_factor": round(wall / duration, 3) if duration else None,
        "source_frames_decoded": n_src,
        "frames_kept": n_kept,
        "source_fps": meta["fps"],
        "effective_sample_fps": round(n_kept / duration, 3) if duration else None,
        "decode_fps": round(n_src / stages["vision"], 2) if stages["vision"] else None,
        "perception_fps": round(n_kept / stages["vision"], 2) if stages["vision"] else None,
        "stage_sec": {k: round(v, 3) for k, v in stages.items()},
        "latency_first_kept_frame_sec": visual["latency_first_frame_sec"],
        "token_estimate_timeline": estimate_tokens(timeline_text),
        "token_estimate_summaries": estimate_tokens(summary_text),
        "backends": timeline["backends"],
        "notes": [
            "Token counts are character/word estimates, not a specific LLM tokenizer.",
            "perception_fps is kept frames divided by vision-stage wall time.",
        ],
    }
    write_json(out_dir / "metrics.json", metrics)
    report = _render_report(timeline, graph, memory_payload, metrics)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return {"out_dir": str(out_dir), "metrics": metrics, "timeline": timeline}


def _run_asr(wav: Path, out_dir: Path, cfg: EyesConfig) -> dict[str, Any]:
    out_json = out_dir / "transcript.json"
    cmd = [
        sys.executable,
        "-m",
        "nyx_eyes.asr",
        str(wav),
        str(out_json),
        "--model",
        cfg.whisper_model,
        "--device",
        cfg.whisper_device,
        "--compute-type",
        cfg.whisper_compute,
    ]
    try:
        env = dict(**{k: v for k, v in __import__("os").environ.items()})
        root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = root + ((":" + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
        subprocess.run(cmd, check=True, cwd=root, env=env)
        return json.loads(out_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return _empty_transcript(error=str(exc))


def _empty_transcript(error: str | None = None) -> dict[str, Any]:
    data = {
        "model": None,
        "language": None,
        "text": "",
        "segments": [],
        "words": [],
    }
    if error:
        data["error"] = error
    return data


def _visual_pass(video_path: Path, meta: dict[str, Any], cfg: EyesConfig, out_dir: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")
    src_fps = float(meta["fps"] or cap.get(cv2.CAP_PROP_FPS) or 25.0)
    sampler = AdaptiveSampler(cfg)
    flow = FlowEstimator(cfg)
    tracker, track_backend, track_note = build_tracker(cfg.use_yolo, cfg.yolo_model, cfg.yolo_conf)
    ocr_on = ocr_available()

    kept_frames: list[tuple[float, Any]] = []
    frame_events: list[dict[str, Any]] = []
    flow_events: list[dict[str, Any]] = []
    track_events: list[dict[str, Any]] = []
    track_obs: list[dict[str, Any]] = []
    ocr_events: list[dict[str, Any]] = []
    cut_times: list[float] = []
    last_ocr_t = -1e9
    last_ocr_texts: list[str] = []
    prev_kept = None
    idx = 0
    source_frames = 0
    t_vis0 = time.perf_counter()
    first_keep_latency = None
    max_t = cfg.max_seconds

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / src_fps if src_fps else float(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        idx += 1
        source_frames += 1
        if max_t is not None and t > max_t:
            break
        decision = sampler.observe(frame, t, force=(idx == 1))
        if decision.scene_cut:
            cut_times.append(t)
        # Keep the cheap motion tracker warm on every decoded frame.
        live_objects = None
        if track_backend == "simple-motion":
            live_objects = tracker.update(frame, t)
        if not decision.keep:
            continue
        if first_keep_latency is None:
            first_keep_latency = time.perf_counter() - t_vis0
        kept_frames.append((t, frame.copy()))
        frame_events.append(
            {
                "type": "frame",
                "t": round(t, 3),
                "motion": round(decision.motion, 3),
                "target_fps": round(decision.target_fps, 2),
                "scene_cut": decision.scene_cut,
                "hist_corr": round(decision.hist_corr, 3),
            }
        )
        if decision.scene_cut:
            frame_events.append({"type": "scene_cut", "t": round(t, 3), "hist_corr": round(decision.hist_corr, 3)})
        if prev_kept is not None:
            summary = flow.estimate(prev_kept, frame)
            summary.update({"type": "flow", "t": round(t, 3)})
            flow_events.append(summary)
        objects = live_objects if live_objects is not None else tracker.update(frame, t)
        if objects:
            track_events.append({"type": "track", "t": round(t, 3), "objects": objects})
            track_obs.extend(objects)
        if ocr_on and (decision.scene_cut or (t - last_ocr_t) >= cfg.ocr_every_sec):
            lines = read_frame(frame, cfg.ocr_min_conf)
            texts = [ln["text"] for ln in lines]
            fresh = [tx for tx in texts if not any(similar(tx, prev) for prev in last_ocr_texts)]
            if texts:
                ocr_events.append(
                    {
                        "type": "ocr",
                        "t": round(t, 3),
                        "texts": texts,
                        "new_texts": fresh,
                        "lines": lines,
                    }
                )
                last_ocr_texts = texts
            last_ocr_t = t
        prev_kept = frame

    cap.release()
    duration = float(meta["duration_sec"] or (source_frames / src_fps if src_fps else 0.0))
    if max_t is not None:
        duration = min(duration, max_t)
    scenes = scenes_from_cuts(cut_times, duration)
    frames_dir = ensure_dir(out_dir / "kept_frames")
    # Keep a sparse on-disk record for debugging; contact sheets are the review surface.
    for i, (t, frame) in enumerate(kept_frames):
        if i % max(1, len(kept_frames) // 24) == 0:
            cv2.imwrite(str(frames_dir / f"t{t:07.3f}.jpg"), frame)

    backends = {
        "vision": "opencv",
        "flow": flow.method,
        "tracker": track_backend,
        "ocr": ocr_on,
        "raft_fallback": bool(getattr(flow, "_raft_failed", False)),
    }
    if track_note:
        backends["tracker_note"] = track_note
    return {
        "kept_frames": kept_frames,
        "frame_events": frame_events,
        "flow_events": flow_events,
        "track_events": track_events,
        "track_obs": track_obs,
        "ocr_events": ocr_events,
        "scenes": scenes,
        "source_frames": source_frames,
        "latency_first_frame_sec": None if first_keep_latency is None else round(first_keep_latency, 4),
        "backends": backends,
    }


def _merge_events(visual: dict[str, Any], transcript: dict[str, Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    events.extend(visual["frame_events"])
    events.extend(visual["flow_events"])
    events.extend(visual["track_events"])
    events.extend(visual["ocr_events"])
    kept_times = [t for t, _ in visual["kept_frames"]]
    for seg in transcript.get("segments") or []:
        events.append(
            {
                "type": "speech_segment",
                "t": seg["start"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
        )
    for word in transcript.get("words") or []:
        nearest = _nearest_time(kept_times, 0.5 * (word["start"] + word["end"]))
        events.append(
            {
                "type": "speech_word",
                "t": word["start"],
                "start": word["start"],
                "end": word["end"],
                "word": word["word"],
                "nearest_frame_t": nearest,
            }
        )
    events.sort(key=lambda e: (float(e.get("t", e.get("start", 0.0))), e.get("type", "")))
    return events


def _event_in_scene(event: dict[str, Any], scene: dict[str, Any], is_last: bool = False) -> bool:
    start, end = float(scene["start"]), float(scene["end"])
    if "start" in event and "end" in event and str(event.get("type", "")).startswith("speech"):
        return not (float(event["end"]) <= start or float(event["start"]) >= end)
    t = float(event.get("t", event.get("start", 0.0)))
    if t < start:
        return False
    return t < end or (is_last and t <= end + 1e-6)


def _nearest_time(times: list[float], t: float) -> float | None:
    if not times:
        return None
    return min(times, key=lambda x: abs(x - t))


def _build_memory(
    scenes: list[dict[str, Any]],
    events: list[dict[str, Any]],
    transcript: dict[str, Any],
    cfg: EyesConfig,
) -> dict[str, Any]:
    rolling = RollingMemory(cfg.memory_window_sec)
    snapshots = []
    for ev in events:
        rolling.push(ev)
        if ev.get("type") in {"scene_cut", "speech_segment"}:
            snapshots.append({"t": ev.get("t"), "window": rolling.snapshot()[-12:]})
    index = VectorIndex()
    episodes = []
    for scene in scenes:
        is_last = scene["scene_id"] == scenes[-1]["scene_id"]
        scene_events = [e for e in events if _event_in_scene(e, scene, is_last=is_last)]
        summary = episode_summary(scene, scene_events)
        episodes.append({"scene_id": scene["scene_id"], "start": scene["start"], "end": scene["end"], "summary": summary})
        index.add(f"episode-{scene['scene_id']}", summary, {"scene_id": scene["scene_id"], "start": scene["start"]})
    for i, seg in enumerate(transcript.get("segments") or []):
        index.add(f"speech-{i}", seg["text"], {"start": seg["start"], "end": seg["end"]})
    for ev in events:
        if ev.get("type") == "ocr":
            index.add(f"ocr-{ev['t']}", " ".join(ev.get("texts") or []), {"t": ev["t"]})
    index.build()
    payload = index.to_dict()
    payload["episodes"] = episodes
    payload["rolling_window_sec"] = cfg.memory_window_sec
    payload["rolling_snapshots"] = snapshots[-20:]
    return payload


def _write_contact_sheets(
    kept_frames: list[tuple[float, Any]],
    scenes: list[dict[str, Any]],
    out_dir: Path,
    cfg: EyesConfig,
) -> list[str]:
    sheet_dir = ensure_dir(out_dir / "contact_sheets")
    paths: list[str] = []
    overview = _subsample(kept_frames, 16)
    p = make_contact_sheet(
        overview,
        sheet_dir / "overview.jpg",
        cols=cfg.contact_cols,
        thumb_w=cfg.contact_thumb_w,
        title="Nyx Eyes overview",
    )
    if p:
        paths.append(str(p))
    for scene in scenes:
        frames = [(t, fr) for t, fr in kept_frames if scene["start"] - 1e-6 <= t <= scene["end"] + 1e-6]
        frames = _subsample(frames, 12)
        p = make_contact_sheet(
            frames,
            sheet_dir / f"scene_{scene['scene_id']:02d}.jpg",
            cols=cfg.contact_cols,
            thumb_w=cfg.contact_thumb_w,
            title=f"Scene {scene['scene_id']} {fmt_tc(scene['start'])}-{fmt_tc(scene['end'])}",
        )
        if p:
            paths.append(str(p))
    return paths


def _subsample(frames: list[tuple[float, Any]], n: int) -> list[tuple[float, Any]]:
    if len(frames) <= n:
        return frames
    step = (len(frames) - 1) / (n - 1)
    idxs = sorted({int(round(i * step)) for i in range(n)})
    return [frames[i] for i in idxs]


def _render_report(
    timeline: dict[str, Any],
    graph: dict[str, Any],
    memory: dict[str, Any],
    metrics: dict[str, Any],
) -> str:
    lines = [
        "# Nyx Eyes v2 run report",
        "",
        f"- Video: `{timeline['video']['path']}`",
        f"- Duration: {timeline['video']['duration_sec']:.2f}s",
        f"- Backends: {json.dumps(timeline['backends'])}",
        f"- Wall time: {metrics['wall_sec']}s (realtime factor {metrics['realtime_factor']})",
        f"- Frames kept: {metrics['frames_kept']} / decoded {metrics['source_frames_decoded']}",
        f"- Effective sample rate: {metrics['effective_sample_fps']} FPS",
        f"- Timeline token estimate: {metrics['token_estimate_timeline']}",
        "",
        "## Transcript",
        "",
        timeline.get("transcript", {}).get("text") or "(none)",
        "",
        "## Episodes",
        "",
    ]
    for ep in memory.get("episodes") or []:
        lines.append(f"- {ep['summary']}")
    lines.extend(["", "## Tracks", ""])
    for tr in timeline.get("track_summaries") or []:
        lines.append(
            f"- {tr['label']}#{tr['track_id']}: {tr['direction']} "
            f"({tr['first_t']:.2f}-{tr['last_t']:.2f}s, {tr['displacement_px']} px)"
        )
    lines.extend(["", "## Scene graph", ""])
    for sc in graph.get("scenes") or []:
        lines.append(
            f"- Scene {sc['scene_id']} {sc['start']:.2f}-{sc['end']:.2f}s "
            f"camera={sc['camera_motion']} entities={sc['entities_present']}"
        )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "This report is machine perception from sparse sampled frames, not human watching.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"
