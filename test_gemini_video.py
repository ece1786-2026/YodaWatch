import io
import json
import os
import socket
import tempfile
import unittest
from urllib.error import HTTPError, URLError
from pathlib import Path
from unittest.mock import patch

import gemini_video
from yodawatch import main


class VideoTest(unittest.TestCase):
    def test_analysis_timeout_recovers(self):
        # Simulate both ways urllib can report a timeout.
        errors = [socket.timeout("read timed out"), URLError(socket.timeout("connection timed out"))]
        for error in errors:
            response = io.BytesIO(b'{"status": "completed"}')
            response.headers = {}
            with patch("gemini_video.urlopen", side_effect=[error, response]) as api:
                with patch("gemini_video.time.sleep"):
                    headers, body = gemini_video.send("https://example.test/interactions", "POST", {}, {"input": "test"})
            self.assertEqual(body["status"], "completed")
            self.assertEqual(api.call_count, 2)
            self.assertEqual(api.call_args[1]["timeout"], 300)

    def test_timeout_limit_and_step_are_reported(self):
        cases = [
            ("https://example.test/interactions", {}, 3, "model analysis"),
            ("https://example.test/upload", io.BytesIO(b"clip"), 1, "video byte upload")
        ]
        for url, data, attempts, stage in cases:
            with patch("gemini_video.urlopen", side_effect=socket.timeout("read timed out")) as api:
                with patch("gemini_video.time.sleep"):
                    with self.assertRaisesRegex(ValueError, "Timeout during " + stage):
                        gemini_video.send(url, "POST", {}, data)
            self.assertEqual(api.call_count, attempts)

    def test_certificate_error_is_not_retried(self):
        error = URLError("CERTIFICATE_VERIFY_FAILED")
        with patch("gemini_video.urlopen", side_effect=error) as api:
            with patch("gemini_video.time.sleep") as sleep:
                with self.assertRaisesRegex(ValueError, "Connection failed during upload session setup"):
                    gemini_video.send("https://example.test/upload", "POST", {})
        api.assert_called_once()
        sleep.assert_not_called()

    def test_temporary_analysis_failure_recovers(self):
        error = HTTPError("https://example.test/interactions", 503, "Unavailable", {}, io.BytesIO(b""))
        response = io.BytesIO(b'{"status": "completed"}')
        response.headers = {}
        with patch("gemini_video.urlopen", side_effect=[error, response]) as api:
            with patch("gemini_video.time.sleep") as sleep:
                headers, body = gemini_video.send("https://example.test/interactions", "POST", {}, {"input": "test"})
        self.assertEqual(body["status"], "completed")
        self.assertEqual(api.call_count, 2)
        sleep.assert_called_once_with(2)
        self.assertEqual(api.call_args_list[0][0][0].data, api.call_args_list[1][0][0].data)

    def test_retries_are_bounded_and_uploads_are_not_replayed(self):
        cases = [(503, None, 3), (403, None, 1), (503, io.BytesIO(b"video"), 1)]
        for code, data, count in cases:
            errors = []
            for attempt in range(count):
                error = HTTPError("https://example.test", code, "Failure", {}, io.BytesIO(b""))
                errors.append(error)
            with patch("gemini_video.urlopen", side_effect=errors) as api:
                with patch("gemini_video.time.sleep") as sleep:
                    with self.assertRaisesRegex(ValueError, "Gemini HTTP " + str(code)):
                        gemini_video.send("https://example.test", "POST", {}, data)
            self.assertEqual(api.call_count, count)
            self.assertEqual(sleep.call_count, count - 1)

    def test_video_to_timeline_and_offline_replay(self):
        # Use sample observations so this test can run offline.
        example = Path(__file__).with_name("examples") / "synthetic_observation.json"
        expected = json.loads(example.read_text())
        calls = []

        def fake_google(request, timeout):
            # Act like Google's upload, processing and analysis endpoints.
            method = request.get_method()
            calls.append((method, request.full_url))
            headers = {}
            if "/upload/v1beta/" in request.full_url:
                self.assertEqual(json.loads(request.data)["file"]["display_name"], "dog-clip")
                headers["X-Goog-Upload-URL"] = "https://upload.example/test"
                body = {}
            elif request.full_url == "https://upload.example/test":
                self.assertEqual(request.data.read(), b"test clip")
                body = {"file": {"name": "files/abc", "state": "PROCESSING"}}
            elif method == "GET":
                body = {"name": "files/abc", "state": "ACTIVE", "uri": "https://file.example/abc"}
            elif method == "DELETE":
                body = {}
            else:
                sent = json.loads(request.data)
                self.assertFalse(sent["store"])
                self.assertEqual(sent["input"][0]["mime_type"], "video/mov")
                self.assertEqual(sent["input"][0]["uri"], "https://file.example/abc")
                self.assertEqual(sent["input"][1]["text"], "Look at this dog.")
                result = {"type": "text", "text": json.dumps(expected)}
                body = {"status": "completed", "steps": [{"type": "model_output", "content": [result]}]}
            response = io.BytesIO(json.dumps(body).encode())
            response.headers = headers
            return response

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "dog01.MOV"
            video.write_bytes(b"test clip")
            prompt = root / "prompt.txt"
            prompt.write_text("Look at this dog.")
            args = ["--video", str(video), "--prompt", str(prompt), "--out-dir", str(root / "v1")]
            with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
                with patch("gemini_video.urlopen", fake_google):
                    with patch("gemini_video.time.sleep"):
                        main(args)
                        with self.assertRaises(SystemExit):
                            main(args)  # Same run shouldn't send the video again.
                        raw = root / "v1/observations/dog01.json"
                        self.assertEqual(json.loads(raw.read_text()), expected)
                        main(["--clip-id", "dog01", "--observations", str(raw), "--out-dir", str(root / "replay")])
            live = json.loads((root / "v1/dog01.json").read_text())
            replay = json.loads((root / "replay/dog01.json").read_text())
            self.assertEqual(live["events"], replay["events"])
            self.assertEqual(live["run"]["prompt"], "Look at this dog.")
            self.assertEqual(live["events"][0]["baseline_action"], "record_only")
            self.assertEqual(live["events"][1]["baseline_action"], "alert_candidate")
            methods = []
            for method, url in calls:
                methods.append(method)
            self.assertEqual(methods, ["POST", "POST", "GET", "POST", "DELETE"])

    def test_cleanup_if_response_is_unusable(self):
        # A failed analysis should still delete the uploaded copy.
        uploaded = {"name": "files/abc", "state": "ACTIVE", "uri": "https://file.example/abc"}
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "dog.mp4"
            video.write_bytes(b"test clip")
            for response in ({"status": "failed"}, {"status": "completed", "steps": []}):
                with patch("gemini_video.upload", return_value=uploaded):
                    with patch("gemini_video.send", return_value=({}, response)) as api:
                        with self.assertRaises(ValueError):
                            gemini_video.analyze_video(video, "prompt", "model", "key")
                        self.assertEqual(api.call_args[0][1], "DELETE")
