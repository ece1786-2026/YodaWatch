import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from monitoring_agent import monitor, review_window
from yodawatch import build_timeline, main


def decision(number, action):
    return {"event_id": number, "action": action, "reason": "Check the chewing target."}


def observation():
    return {
        "behavior": "chewing",
        "start_seconds": 4,
        "end_seconds": 8,
        "chewing_target": "unknown",
        "visible_evidence": "The dog bites an object."
    }


class AgentTest(unittest.TestCase):
    def test_video_review_updates_one_event(self):
        # Ask for two reviews to check that only one is allowed.
        raw = {"events": [observation(), observation()]}
        plan = {"decisions": [decision(1, "review_clip"), decision(2, "review_clip")]}
        finding = {"finding": "ordinary_activity", "evidence": "The dog bites a toy."}
        replies = iter([raw, plan, finding])
        requests = []

        def send(url, method, headers, body=None):
            # Return fake replies instead of calling Gemini.
            if method == "DELETE":
                requests.append(method)
                return {}, {}
            requests.append(body["input"])
            part = {"type": "text", "text": json.dumps(next(replies))}
            return {}, {"status": "completed", "steps": [{"type": "model_output", "content": [part]}]}

        file = {"name": "files/test", "uri": "video-uri", "state": "ACTIVE",
                "videoMetadata": {"videoDuration": "9s"}}
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "dog.mp4"
            video.write_bytes(b"test")
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}):
                with patch("gemini_video.upload", return_value=file) as upload:
                    with patch("gemini_video.send", send):
                        main(["--video", str(video), "--out-dir", folder, "--agent"])
            upload.assert_called_once()
            result = json.loads((Path(folder) / "dog.json").read_text())
            saved = json.loads((Path(folder) / "observations/dog.json").read_text())
        self.assertEqual(saved, raw)
        self.assertEqual(len(requests), 4)
        self.assertEqual(requests[3], "DELETE")
        # The review should reuse the upload and use the right time window.
        window = requests[2][0]
        self.assertEqual(requests[0][0]["uri"], window["uri"])
        self.assertEqual(window["processing"], {"type": "static", "start_offset": "2.000000s",
                                               "end_offset": "9.000000s", "fps": 3})
        first, second = result["events"]
        self.assertEqual(first["baseline_action"], "review")
        self.assertEqual(first["agent_decision"]["action"], "record_only")
        self.assertEqual(second["agent_decision"]["action"], "uncertain")
        self.assertEqual(result["agent_run"]["review_calls"], 1)

    def test_empty_and_clear_cases_skip_visual_review(self):
        timeline = build_timeline("test", {"events": []})
        with patch("monitoring_agent.ask_json") as ask:
            monitor(timeline, {}, None, "model", "key")
            ask.assert_not_called()
            event = observation()
            event["chewing_target"] = "household object"
            timeline = build_timeline("test", {"events": [event]})
            ask.return_value = {"decisions": [decision(1, "alert_candidate")]}
            monitor(timeline, {}, None, "model", "key")
            ask.assert_called_once()
        self.assertEqual(timeline["events"][0]["agent_decision"]["action"], "alert_candidate")

    def test_failures_stay_uncertain(self):
        # An API failure should leave the event uncertain.
        cases = [
            ([{"decisions": []}], "planner_failed"),
            ([{"decisions": [decision(1, "review_clip")]}, OSError("Network unavailable")], "review_failed")
        ]
        for replies, status in cases:
            timeline = build_timeline("test", {"events": [observation()]})
            with patch("monitoring_agent.ask_json", side_effect=replies) as ask:
                monitor(timeline, {}, None, "model", "key")
            self.assertEqual(ask.call_count, len(replies))
            self.assertEqual(timeline["agent_run"]["status"], status)
            self.assertEqual(timeline["events"][0]["agent_decision"]["action"], "uncertain")

    def test_long_and_invalid_ranges(self):
        self.assertEqual(review_window({"start_seconds": 0, "end_seconds": 60}, "60s"), (24, 36))
        with self.assertRaises(ValueError):
            review_window(observation(), "3s")
