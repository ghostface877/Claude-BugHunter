# Nyx Eyes v2 test results

These numbers are from one local run. They are not a claim of human-equivalent watching.

## Machine

The requested target is a Linux VM. This build was executed on the available environment:

- macOS ARM, 6 CPU cores, 10 GB RAM
- Python 3.12.16, ffmpeg 9.1, Tesseract 5.5.6
- Backends used: faster-whisper `base.en`, OpenCV Farneback, YOLO `yolov8n` + ByteTrack, Tesseract
- No paid API, signup, or cloud key

Linux commands are in `README.md`. The same Python package is intended to run there after `ffmpeg` and `tesseract-ocr` are installed.

## Public video

Source: Wikimedia Commons, [Edison speech, 1920s](https://commons.wikimedia.org/wiki/File:Edison_speech,_1920s.ogv), public-domain U.S. National Archives newsreel.

YouTube download of other short clips was refused without login cookies, so this Commons file was used instead.

Test clip: 24.0 seconds, starting at 8.0 seconds of the source, so the 12–18s window sits inside continuous speech.

Command:

```bash
cd nyx-eyes
PYTHONPATH=. python scripts/run_public_test.py
```

### What the frames actually show

Contact sheet `runs/public_edison/eyes/contact_sheets/overview.jpg` and frames near 12s and 18s show Thomas Edison seated in a wicker chair, speaking, with small head and hand movement. He does not walk or cross the frame. There is no on-screen text. There is no scene cut in the 24s excerpt.

### Pipeline answers

**what happened at 12-18s**

> From 00:12.00 to 00:18.00: speech [permit a production mission of the light into small units analogous to gas units. And its commercial economy is the free-risk for the prevailing gas system. So rough miles]. Visible tracks: person#1, chair#7. Dominant object-flow direction: stationary. Camera: stationary. no scene cut. On-screen text: no OCR text.

Visual check: the seated speaker and stationary camera match the frames. The quoted speech is Whisper output, and it is only partly right. The published Commons transcript for this passage is about subdividing light into small units analogous to gas jets and commercial economy versus the prevailing gas system. `base.en` recovered some of those phrases and invented others (`production mission`, `gas units`, `free-risk`, `rough miles`). `tiny.en` was worse on the same audio.

**which direction did the person move after speaking**

> Track motion during speech, because speech continues nearly to the end of the clip (0.00-23.32s) and leaves under 1.5s afterward: person#1 moved stationary (dx=-4.4, dy=1.5, 4.6 px) from 0.00s to 23.89s.

Visual check: stationary is the right coarse answer. The 4.6 px net shift is small posture change, not travel. Speech never really stops before the clip ends, so there is no clean “after speaking” interval.

YOLO also emitted brief `chair` tracks on the wicker chair. That label is plausible and unstable: the chair track appears for a few tenths of a second, drops, and returns.

### Measured cost, public clip

| Metric | Value |
|---|---|
| Wall time | 12.2 s |
| Realtime factor | 0.51 (faster than realtime on this CPU) |
| Source frames decoded | 719 at 29.97 fps |
| Frames kept | 239 |
| Effective sample rate | 9.96 FPS |
| Vision decode rate | 65.1 source FPS |
| Perception rate | 21.7 kept FPS |
| First kept-frame latency | 0.002 s |
| ASR stage | 1.2 s |
| Vision stage | 11.0 s |
| Timeline token estimate | 42,793 (`chars/4`) or 21,789 (`words*1.3`) |
| Episode-summary token estimate | 106 (`chars/4`) or 91 (`words*1.3`) |

Film grain and continuous talking kept the adaptive sampler near 10 FPS for the whole excerpt. A clean static shot is what drops toward 1 FPS.

Token counts are local estimates, not a specific LLM tokenizer. Feeding the full `timeline.json` to a model would be expensive; the episode summaries are the cheap text surface.

## Controlled fixture

A 20 s synthetic clip was generated locally so direction after speech has a known answer: a red marker moves right, a voice says “the red marker is moving,” then the marker moves left.

```bash
PYTHONPATH=. python scripts/make_fixture.py --out samples/fixture.mp4
PYTHONPATH=. python -m nyx_eyes run samples/fixture.mp4 --out runs/fixture --no-yolo
PYTHONPATH=. python -m nyx_eyes ask runs/fixture "what happened at 12-18s"
PYTHONPATH=. python -m nyx_eyes ask runs/fixture "which direction did the marker move after speaking"
```

Results:

- Transcript: `The red marker is moving.`
- 12–18s answer included that speech, OCR `SPEAKING` then `LEFT`, and leftward object flow
- After speech ended at 13.17s, track `moving-region#3` moved **left** (dx=-425.5 px)
- Adaptive rate: 1.00 FPS on the static title, 4.83 FPS while the marker moved right, 1.00 FPS while it sat still during speech, 8.00 FPS while it moved left
- Wall time 3.60 s for 20 s of video, realtime factor 0.18
- Timeline token estimate: 12,104 (`chars/4`)

The simple tracker was used here because YOLO does not name a drawn circle. The public run used YOLO+ByteTrack.

## Optional RAFT smoke test

```bash
PYTHONPATH=. python -m nyx_eyes run samples/fixture.mp4 --out runs/fixture_raft --no-yolo --flow raft --max-seconds 4
```

RAFT-small loaded and ran on CPU. On the first 4 s of the fixture, vision took 5.64 s and perception fell to 0.89 kept FPS. Farneback remains the default.

## Unit tests

```bash
PYTHONPATH=. python -m unittest tests.test_core -v
```

11 tests passed: timecode, compass direction, adaptive FPS bounds, static vs moving sample rate, local motion score, Farneback summary, simple tracker, TF-IDF search, time-range parse, token estimate.

## Honest limits

See the Limits section in `README.md`. Short version:

- This system measures sampled frames, optical flow, detections, OCR, and ASR. It does not watch like a person.
- Archival speech broke `tiny.en` and still damaged `base.en`.
- Adaptive sampling on grainy film stayed near 10 FPS instead of dropping to 1 FPS.
- A 4.6 px person-track drift was labeled stationary. That threshold can hide a small lean.
- Full timeline JSON for 24 s was about 43k estimated tokens. That is a cost, not understanding.
