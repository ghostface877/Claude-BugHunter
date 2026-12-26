# Nyx Eyes v2

Local video-perception pipeline for an AI named Nyx. It samples a video onto one master timeline and writes JSON events, a scene graph, rolling/episodic memory, and contact sheets with burned timecodes.

This is machine perception from sampled frames, audio, OCR, and trackers. It is **not** human-equivalent watching.

No paid APIs, signups, or cloud keys. First run may download free local model weights (Whisper, optional YOLO / RAFT).

## What it does

- Adaptive sampling: about **1 FPS** when the picture is static, up to **8–24 FPS** when frame-difference motion is high
- Scene-cut detection from HSV histogram correlation and frame difference
- Optical flow with **Farneback** (default) or **RAFT-small** if torch/torchvision are installed (`--flow raft`)
- Object tracking with **YOLO + ByteTrack** when `ultralytics` is installed, otherwise a simple motion-blob tracker
- **faster-whisper** word timestamps aligned to the nearest kept frame
- **Tesseract** OCR for on-screen text
- Persistent scene graph: entities, spatial relations, camera motion
- Rolling memory buffer, episodic scene summaries, TF-IDF vector search
- JSON event timeline, metrics, and contact sheets

## Linux setup

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg tesseract-ocr python3 python3-venv python3-pip

cd nyx-eyes
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -r requirements-optional.txt   # YOLO+ByteTrack and RAFT; omit to use the simple tracker
```

`yt-dlp` is installed from `requirements.txt`. System `ffmpeg`/`ffprobe` and `tesseract` must be on `PATH`.

macOS equivalent:

```bash
brew install ffmpeg tesseract
cd nyx-eyes
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -r requirements-optional.txt
```

Python 3.10–3.12 is the supported range. Newer interpreters may lack wheels for ctranslate2 / torch.

## Run

From the `nyx-eyes` directory, with the venv active:

```bash
# Local file
PYTHONPATH=. python -m nyx_eyes run /path/to/video.mp4 --out runs/demo --whisper-model base.en

# URL (yt-dlp). Some hosts, including YouTube, may refuse unauthenticated downloads.
PYTHONPATH=. python -m nyx_eyes fetch 'https://example.com/video.mp4' --out runs/download
PYTHONPATH=. python -m nyx_eyes run runs/download/source.mp4 --out runs/demo

# Ask temporal questions about a finished run
PYTHONPATH=. python -m nyx_eyes ask runs/demo "what happened at 12-18s"
PYTHONPATH=. python -m nyx_eyes ask runs/demo "which direction did the person move after speaking"

# Optional: RAFT flow, higher motion ceiling, no YOLO
PYTHONPATH=. python -m nyx_eyes run video.mp4 --out runs/demo --flow raft --max-fps 24
PYTHONPATH=. python -m nyx_eyes run video.mp4 --out runs/demo --no-yolo
```

Outputs in `--out`:

| File | Contents |
|---|---|
| `timeline.json` | Master event timeline (frames, cuts, flow, tracks, OCR, words) |
| `transcript.json` | Whisper segments and word timestamps |
| `scene_graph.json` | Entities, relations, per-scene camera motion |
| `memory.json` | Episodes, TF-IDF documents, rolling snapshots |
| `metrics.json` | Wall time, FPS, latency, token estimates |
| `report.md` | Short human-readable summary |
| `contact_sheets/*.jpg` | Grids with burned timecodes |

## Public-video test

The checked-in test uses a 24-second excerpt of the public-domain Wikimedia Commons newsreel [Edison speech, 1920s](https://commons.wikimedia.org/wiki/File:Edison_speech,_1920s.ogv) (U.S. National Archives). The excerpt starts at 8s of the source so 12–18s sits inside continuous speech.

```bash
PYTHONPATH=. python scripts/run_public_test.py
```

That writes `runs/public_edison/public_test_results.json` with answers to:

- what happened at 12-18s
- which direction did the person move after speaking

Measured numbers from the checked run are in `TEST_RESULTS.md`. Re-running the script refreshes `runs/public_edison/public_test_results.json`.

A synthetic fixture with known left/right motion is also available:

```bash
PYTHONPATH=. python scripts/make_fixture.py --out samples/fixture.mp4
PYTHONPATH=. python -m nyx_eyes run samples/fixture.mp4 --out runs/fixture --no-yolo
PYTHONPATH=. python -m nyx_eyes ask runs/fixture "what happened at 12-18s"
PYTHONPATH=. python -m nyx_eyes ask runs/fixture "which direction did the marker move after speaking"
```

Unit tests (no model download):

```bash
PYTHONPATH=. python -m unittest tests.test_core -v
```

## Limits

Read this before treating the output as sight.

- **Not human watching.** The pipeline never builds a full visual understanding of intent, identity, or off-screen cause. It records measurements.
- **Adaptive sampling can miss brief events.** A flash, cutaway, or gesture shorter than the current sample interval may never be kept.
- **1 FPS static sampling is sparse.** Lip motion, small hand moves, and short text may be skipped until motion or the 1-second timer fires.
- **Farneback / RAFT are pixel flow, not semantics.** A pan and a walking person can look similar. Camera direction is the median flow, which fails on large foreground objects.
- **YOLO sees COCO classes only.** Unusual objects become missed detections. The simple fallback tracks moving blobs and does not name them.
- **ByteTrack IDs break** across long gaps, heavy occlusion, and 1 FPS static stretches.
- **Whisper `base.en` / `tiny.en` are error-prone** on archival audio, accents, music, and overlapping speech. Word times are model estimates. The default is `base.en`; `tiny.en` is faster and usually less accurate.
- **Tesseract fails** on small, stylized, curved, or low-contrast text, and on non-English unless language packs are installed.
- **OCR and ASR are not grounded to boxes.** A word is tied to a nearby frame time, not to a mouth or a sign region.
- **Vector search is TF-IDF** over local summaries. It is not a multimodal embedding model.
- **Scene cuts are heuristic.** Dissolves, whip pans, and lighting flashes can false-trigger or be missed.
- **Token counts are estimates** (`chars/4` and `words*1.3`), not a specific LLM tokenizer.
- **CPU latency** is often slower than realtime once YOLO and OCR run on every kept frame.
- **Host policy:** YouTube and some CDNs block unauthenticated `yt-dlp` downloads. Use a file you already have, or a host that allows the fetch.
- **Legal / privacy:** only run this on video you have the right to process. Tracking people in a clip is still processing personal data.

Do not claim the system watched the video the way a person would.
