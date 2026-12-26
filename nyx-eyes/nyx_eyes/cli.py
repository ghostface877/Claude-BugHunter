"""Command-line interface for Nyx Eyes v2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import EyesConfig
from .ingest import download_url
from .pipeline import run_pipeline
from .query import answer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nyx-eyes",
        description="Local video perception pipeline for Nyx. No cloud APIs.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Perceive a local file or URL")
    run.add_argument("source", help="Video path or http(s) URL")
    run.add_argument("--out", required=True, help="Output directory")
    run.add_argument("--min-fps", type=float, default=1.0)
    run.add_argument("--max-fps", type=float, default=12.0)
    run.add_argument("--whisper-model", default="base.en")
    run.add_argument("--flow", choices=["farneback", "raft"], default="farneback")
    run.add_argument("--no-yolo", action="store_true")
    run.add_argument("--max-seconds", type=float, default=None)

    ask = sub.add_parser("ask", help="Ask a temporal question about a finished run")
    ask.add_argument("run_dir")
    ask.add_argument("question")

    fetch = sub.add_parser("fetch", help="Download a URL with yt-dlp")
    fetch.add_argument("url")
    fetch.add_argument("--out", required=True, help="Destination directory")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        cfg = EyesConfig(
            min_fps=args.min_fps,
            max_fps=args.max_fps,
            whisper_model=args.whisper_model,
            flow_method=args.flow,
            use_yolo=not args.no_yolo,
            max_seconds=args.max_seconds,
        )
        result = run_pipeline(args.source, Path(args.out), cfg)
        print(json.dumps({"out_dir": result["out_dir"], "metrics": result["metrics"]}, indent=2))
        return 0
    if args.cmd == "ask":
        result = answer(Path(args.run_dir), args.question)
        print(json.dumps(result, indent=2))
        return 0
    if args.cmd == "fetch":
        path = download_url(args.url, Path(args.out))
        print(path)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
