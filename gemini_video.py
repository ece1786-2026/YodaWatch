"""Send one clip to Gemini and return its observations."""
import json
import socket
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE = "https://generativelanguage.googleapis.com"
FORMATS = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mov", ".webm": "video/webm"}
SCHEMA = Path(__file__).with_name("observation_schema.json")


def send(url, method, headers, data=None):
    if isinstance(data, dict):
        data = json.dumps(data).encode("utf-8")
    stage = "upload session setup"
    timeout = 60
    if url.endswith("/interactions"):
        stage = "model analysis"
        timeout = 300
    elif method == "GET":
        stage = "video processing check"
    elif method == "DELETE":
        stage = "uploaded file cleanup"

    attempts = 3
    if hasattr(data, "read"):
        # A failed upload may already have received some bytes.
        attempts = 1
        stage = "video byte upload"
        timeout = 300
    for attempt in range(attempts):
        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout) as response:
                body = response.read()
                return response.headers, json.loads(body) if body.strip() else {}
        except HTTPError as error:
            code = error.code
            error.close()
            if code in (500, 502, 503, 504) and attempt + 1 < attempts:
                delay = 2 ** (attempt + 1)
                print(f"Gemini HTTP {code} during {stage}; retrying in {delay}s ({attempt + 1}/2)...", file=sys.stderr)
                time.sleep(delay)
                continue
            hints = {400: "Check the input, model ID and API key.", 403: "Check API key permissions.",
                     404: "Check the model ID.", 429: "Check your Gemini quota or try later.",
                     503: "Gemini is temporarily unavailable. Try again later."}
            raise ValueError(f"Gemini HTTP {code} during {stage}. " + hints.get(code, "Check the API service.")) from error
        except (socket.timeout, URLError) as error:
            if isinstance(error, URLError) and not isinstance(error.reason, socket.timeout):
                raise ValueError(f"Connection failed during {stage}: {error.reason}") from error
            if attempt + 1 < attempts:
                delay = 2 ** (attempt + 1)
                print(f"Timeout during {stage}; retrying in {delay}s ({attempt + 1}/2)...", file=sys.stderr)
                time.sleep(delay)
                continue
            raise ValueError(f"Timeout during {stage} after {attempts} attempt(s), with a {timeout}s timeout per attempt.") from error


def upload(video, mime, key):
    size = str(video.stat().st_size)
    print("Creating Gemini upload session...", flush=True)
    headers = {"x-goog-api-key": key, "Content-Type": "application/json",
               "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
               "X-Goog-Upload-Header-Content-Length": size, "X-Goog-Upload-Header-Content-Type": mime}
    response_headers, _ = send(BASE + "/upload/v1beta/files", "POST", headers,
                               {"file": {"display_name": "dog-clip"}})
    url = response_headers.get("X-Goog-Upload-URL")
    if not url:
        raise ValueError("Gemini did not return an upload URL.")
    headers = {"Content-Length": size, "Content-Type": mime, "X-Goog-Upload-Offset": "0",
               "X-Goog-Upload-Command": "upload, finalize"}
    print(f"Uploading video ({int(size) / 1024 / 1024:.1f} MB)...", flush=True)
    with video.open("rb") as stream:
        _, body = send(url, "POST", headers, stream)
    file = body.get("file", {})
    if not file.get("name"):
        raise ValueError("Gemini did not confirm the upload.")
    print("Video uploaded.", flush=True)
    return file


def read_observations(result):
    if result.get("status") != "completed":
        raise ValueError("Gemini did not complete the analysis: " + str(result.get("status")))
    for step in reversed(result.get("steps", [])):
        if step.get("type") == "model_output":
            text = ""
            for part in step.get("content", []):
                if part.get("type") == "text":
                    text += part["text"]
            if text.strip():
                return json.loads(text)
    raise ValueError("Gemini returned no final observation text.")


def ask_json(parts, schema, model, key):
    body = {"model": model, "store": False, "input": parts,
            "response_format": {"type": "text", "mime_type": "application/json", "schema": schema}}
    headers = {"x-goog-api-key": key, "Content-Type": "application/json", "Api-Revision": "2026-05-20"}
    print("Waiting for Gemini model response...", flush=True)
    _, result = send(BASE + "/v1beta/interactions", "POST", headers, body)
    return read_observations(result)


@contextmanager
def ready_video(video, key):
    mime = FORMATS.get(video.suffix.lower())
    if not mime or video.stat().st_size == 0:
        raise ValueError("Choose a nonempty MP4, M4V, MOV or WebM file.")
    file = upload(video, mime, key)
    file_url = BASE + "/v1beta/" + file["name"]
    auth = {"x-goog-api-key": key}
    try:
        deadline = time.monotonic() + 300
        print("Waiting for Gemini video processing...", flush=True)
        while file.get("state") in (None, "PROCESSING", "STATE_UNSPECIFIED") and time.monotonic() < deadline:
            time.sleep(2)
            _, file = send(file_url, "GET", auth)
        if file.get("state") != "ACTIVE" or not file.get("uri"):
            raise ValueError("Video did not become ready: " + str(file.get("state")))

        print("Video ready for analysis.", flush=True)

        part = {"type": "video", "uri": file["uri"], "mime_type": mime}
        duration = file.get("videoMetadata", {}).get("videoDuration")
        yield part, duration
    finally:
        # We only need the uploaded copy for this run.
        try:
            send(file_url, "DELETE", auth)
        except (ValueError, OSError):
            print("Could not delete the Gemini file: " + file_url.rsplit("/", 1)[-1], file=sys.stderr)


def observe(part, prompt, model, key):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    return ask_json([part, {"type": "text", "text": prompt}], schema, model, key)


def analyze_video(video, prompt, model, key):
    with ready_video(video, key) as (part, duration):
        return observe(part, prompt, model, key)
