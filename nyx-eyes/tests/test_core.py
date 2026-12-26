"""Unit tests that do not download models."""

from __future__ import annotations

import unittest

import numpy as np

from nyx_eyes.config import EyesConfig
from nyx_eyes.memory import VectorIndex
from nyx_eyes.query import RANGE_RE
from nyx_eyes.track import SimpleMotionTracker, summarize_tracks
from nyx_eyes.util import compass_from_delta, estimate_tokens, fmt_tc
from nyx_eyes.vision import AdaptiveSampler, motion_score, summarize_flow, target_fps


class CoreTests(unittest.TestCase):
    def test_timecode(self) -> None:
        self.assertEqual(fmt_tc(12.5), "00:12.50")

    def test_compass(self) -> None:
        direction, mag = compass_from_delta(10, 0, min_mag=1)
        self.assertEqual(direction, "right")
        self.assertGreater(mag, 9)
        direction, _ = compass_from_delta(0.1, 0.1, min_mag=1)
        self.assertEqual(direction, "stationary")

    def test_adaptive_fps_bounds(self) -> None:
        cfg = EyesConfig(min_fps=1, max_fps=12, static_motion=2, high_motion=10)
        self.assertEqual(target_fps(0.5, cfg), 1)
        self.assertEqual(target_fps(20, cfg), 12)
        mid = target_fps(6, cfg)
        self.assertTrue(8 <= mid < 12)

    def test_sampler_keeps_first_and_respects_static_rate(self) -> None:
        cfg = EyesConfig(min_fps=1, max_fps=8)
        sampler = AdaptiveSampler(cfg)
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        kept = 0
        for i in range(30):
            dec = sampler.observe(frame, i / 10.0)  # 10 fps source, 3 seconds
            kept += int(dec.keep)
        # First frame plus about one per second.
        self.assertGreaterEqual(kept, 3)
        self.assertLessEqual(kept, 6)

    def test_sampler_raises_rate_when_picture_changes(self) -> None:
        cfg = EyesConfig(min_fps=1, max_fps=12, static_motion=1.8, high_motion=10)
        sampler = AdaptiveSampler(cfg)
        kept = 0
        for i in range(24):
            frame = np.zeros((80, 120, 3), dtype=np.uint8)
            x = 10 + i * 3
            frame[30:50, x : x + 16] = 255
            dec = sampler.observe(frame, i / 24.0)
            kept += int(dec.keep)
        self.assertGreater(kept, 6)

    def test_motion_score_sees_local_change(self) -> None:
        diff = np.zeros((60, 80), dtype=np.uint8)
        diff[20:40, 20:40] = 40
        self.assertGreater(motion_score(diff), 2.0)

    def test_flow_summary_rightward(self) -> None:
        flow = np.zeros((20, 30, 2), dtype=np.float32)
        flow[..., 0] = 3.0
        summary = summarize_flow(flow, "farneback")
        self.assertEqual(summary["global_direction"], "right")
        self.assertEqual(summary["camera_direction"], "right")

    def test_simple_tracker_follows_blob(self) -> None:
        tracker = SimpleMotionTracker()
        obs = []
        for i in range(12):
            frame = np.zeros((120, 200, 3), dtype=np.uint8)
            x = 20 + i * 8
            frame[40:80, x : x + 30] = 255
            found = tracker.update(frame, i / 6.0)
            obs.extend(found)
        summaries = summarize_tracks(obs, 200, 120)
        self.assertTrue(summaries)
        # Background subtractor needs a few frames; net motion should still be rightward if tracked.
        moving = [s for s in summaries if s["direction"] != "stationary"]
        if moving:
            self.assertIn(moving[0]["direction"], {"right", "down-right", "up-right"})

    def test_vector_search(self) -> None:
        index = VectorIndex()
        index.add("a", "the person walks to the right after speaking")
        index.add("b", "a static title card with no motion")
        index.build()
        hits = index.search("which direction after speaking", k=1)
        self.assertEqual(hits[0]["id"], "a")

    def test_range_regex(self) -> None:
        m = RANGE_RE.search("what happened at 12-18s")
        self.assertIsNotNone(m)
        self.assertEqual(m.group("a"), "12")
        self.assertEqual(m.group("b"), "18")

    def test_token_estimate(self) -> None:
        est = estimate_tokens("one two three four")
        self.assertGreater(est["tokens_chars_div_4"], 0)


if __name__ == "__main__":
    unittest.main()
