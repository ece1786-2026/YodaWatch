import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
# Use the right format for each video player.
VIDEO_FORMATS = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/mp4",
    ".webm": "video/webm"
}
QUESTIONS = {
    "Did my dog chew furniture?": ["household object", "household objects", "furniture"],
    "Did my dog chew a toy?": ["toy", "toys"],
    "Were there signs of vomiting?": [],
    "Did my dog scratch furniture?": []
}


def reset_reel():
    st.session_state["reel"] = None


def reset_results():
    st.session_state["events"] = None
    st.session_state["selected_event"] = None
    st.session_state["reviewed"] = []
    st.session_state["partial_results"] = False
    st.session_state["analysis_error"] = ""
    st.session_state["analysis_log"] = ""
    st.session_state["analysis_path"] = None
    st.session_state["analysis_json"] = None
    reset_reel()


def load_events(timeline):
    timeline.seek(0)
    data = json.load(timeline)
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ValueError("Choose a YodaWatch timeline with an events list.")
    for event in data["events"]:
        if not isinstance(event, dict) or not isinstance(event.get("behavior"), str):
            raise ValueError("Each event needs a behavior.")
        start = event.get("start_seconds")
        end = event.get("end_seconds")
        for time in (start, end):
            if type(time) not in (int, float) or not math.isfinite(time):
                raise ValueError("Each event needs valid start and end times.")
        if not 0 <= start < end:
            raise ValueError("An event has an invalid time range.")
    return sorted(data["events"], key=lambda event: event["start_seconds"])


def show_live_results(data, status, results):
    progress = data.get("progress", {})
    windows = progress.get("completed_windows", 0)
    end = progress.get("analyzed_until_seconds", 0)
    pending = progress.get("pending_reviews", 0)
    message = f"{windows} windows analyzed, through {end:g} seconds."
    if progress.get("status") == "reviewing":
        message += " Finishing video reviews."
    if pending:
        message += f" {pending} reviews pending."
    status.info(message)
    with results.container():
        for event in data["events"]:
            with st.container(border=True):
                st.subheader(event["behavior"].replace("_", " ").capitalize())
                st.caption(f'{event["start_seconds"]:g} to {event["end_seconds"]:g} seconds')
                if event.get("visible_evidence"):
                    st.text(event["visible_evidence"])
                action = event_action(event)
                if action == "alert_candidate":
                    st.warning("ALERT")
                elif action == "review_pending":
                    st.info("Review in progress")
                elif action == "uncertain" and (event.get("agent_decision") or {}).get("finding") == "unclear":
                    st.info("Still uncertain after AI review")
                    st.caption("Please check the clip to confirm.")
                elif action in ("uncertain", "review", "review_clip"):
                    st.info("Needs review")
                else:
                    st.caption("Recorded")


def run_monitor(video, filename):
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("Set GEMINI_API_KEY before starting the monitor.")
    script = PROJECT_DIR / "yodawatch.py"
    if not script.is_file():
        raise ValueError("Put UI.py in the same folder as yodawatch.py.")
    upload_path = Path(filename)
    stem = upload_path.stem
    suffix = upload_path.suffix.lower()
    if not stem or suffix not in VIDEO_FORMATS:
        raise ValueError("Choose a named MP4, MOV, M4V or WebM recording.")
    clip_id = re.sub(r"[^\w-]+", "_", stem)
    final_path = PROJECT_DIR / "output" / (stem + ".json")

    with TemporaryDirectory() as folder:
        source = Path(folder) / ("recording" + suffix)
        source.write_bytes(video)
        output_dir = Path(folder) / "outputs"
        command = [
            sys.executable, str(script), "--video", str(source),
            "--splitvideo", "--agent", "--clip-id", clip_id,
            "--out-dir", str(output_dir)
        ]
        status = st.empty()
        player, timeline = st.columns([3, 2])
        with player:
            preview = st.empty()
            video_type = VIDEO_FORMATS[suffix]
            preview.video(video, format=video_type)
        with timeline:
            results = st.empty()
        status.info("Preparing the video. Waiting for the first analysis result...")
        timeline_path = output_dir / (clip_id + ".json")
        log_path = Path(folder) / "analysis.log"
        previous = ""
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=PROJECT_DIR, stdout=log,
                                       stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if timeline_path.is_file():
                        try:
                            text = timeline_path.read_text(encoding="utf-8")
                        except (FileNotFoundError, PermissionError):
                            text = ""
                        if text and text != previous:
                            data = json.loads(text)
                            st.session_state["events"] = data["events"]
                            st.session_state["partial_results"] = True
                            reset_reel()
                            show_live_results(data, status, results)
                            previous = text
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        status.empty()
        results.empty()
        preview.empty()
        if process.returncode != 0:
            detail = log_path.read_text(encoding="utf-8", errors="replace")
            st.session_state["analysis_log"] = detail
            message = "Analysis failed. Open error details below."
            for line in reversed(detail.splitlines()):
                if line.strip():
                    message = line.strip()[:500]
                    break
            raise ValueError(message)
        with timeline_path.open(encoding="utf-8") as timeline:
            events = load_events(timeline)
            timeline.seek(0)
            data = json.load(timeline)
        if data.get("progress", {}).get("status") != "completed":
            raise ValueError("Analysis stopped before all windows and reviews finished.")
        if data.get("agent_run", {}).get("status") == "completed_with_errors":
            st.session_state["events"] = events
            st.session_state["partial_results"] = True
            st.session_state["analysis_log"] = log_path.read_text(encoding="utf-8", errors="replace")
            raise ValueError("An agent planning or review step failed. The analysis was not saved.")

        data["video"] = upload_path.name
        payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=final_path.parent) as save_folder:
            temporary = Path(save_folder) / "analysis.json"
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(final_path)
        st.session_state["analysis_path"] = str(final_path)
        st.session_state["analysis_json"] = payload
        st.session_state["partial_results"] = False
        st.success("Analysis complete")
        return events


def event_action(event):
    decision = event.get("agent_decision") or {}
    return decision.get("action") or event.get("baseline_action", "record_only")


def find_events(events, question):
    matches = []
    targets = QUESTIONS[question]
    for event in events:
        behavior = event["behavior"].lower().strip()
        target = str(event.get("chewing_target", "")).lower().strip()
        if question == "Did my dog scratch furniture?":
            if behavior == "furniture_scratching":
                matches.append(event)
        elif question == "Were there signs of vomiting?":
            if behavior == "suspected vomiting":
                matches.append(event)
        elif behavior == "chewing" and target in targets:
            matches.append(event)
    return matches


def make_reel(video, suffix, events):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Install FFmpeg and add it to PATH to build a reel.")
    filters = []
    clips = []
    for index, event in enumerate(events):
        start = event["start_seconds"]
        end = event["end_seconds"]
        label = f"[clip{index}]"
        filters.append(f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS{label}")
        clips.append(label)
    filters.append("".join(clips) + f"concat=n={len(clips)}:v=1:a=0[reel]")
    with TemporaryDirectory() as folder:
        source = Path(folder) / ("recording" + suffix)
        output = Path(folder) / "evidence.mp4"
        source.write_bytes(video)
        command = [
            ffmpeg, "-v", "error", "-i", str(source),
            "-filter_complex", ";".join(filters), "-map", "[reel]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output)
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError("Could not build the reel. Check the video and event times.")
        return output.read_bytes()


def show_events(video, video_type, events):
    player, timeline = st.columns([3, 2])
    with player:
        selected = st.session_state["selected_event"]
        if selected is None:
            st.video(video, format=video_type)
        else:
            event = events[selected]
            start = math.floor(event["start_seconds"])
            end = math.ceil(event["end_seconds"])
            st.video(video, format=video_type, start_time=start, end_time=end)
            if st.button("Back to full recording"):
                st.session_state["selected_event"] = None
                st.rerun()
    with timeline:
        if not events:
            st.info("No events were reported in this recording")
        for index, event in enumerate(events):
            with st.container(border=True):
                st.subheader(event["behavior"].replace("_", " ").capitalize())
                st.caption(f'{event["start_seconds"]:g} to {event["end_seconds"]:g} seconds')
                if event.get("chewing_target"):
                    st.text("Target: " + event["chewing_target"])
                if event.get("visible_evidence"):
                    st.text(event["visible_evidence"])
                if event.get("uncertainty_reason"):
                    st.text("Uncertainty: " + event["uncertainty_reason"])
                action = event_action(event)
                needs_review = action in ("alert_candidate", "review", "review_clip", "review_pending", "uncertain")
                if index in st.session_state["reviewed"]:
                    st.success("Reviewed")
                elif action == "alert_candidate":
                    st.warning("ALERT")
                elif action == "review_pending":
                    st.info("Review in progress")
                elif action == "uncertain" and (event.get("agent_decision") or {}).get("finding") == "unclear":
                    st.info("Still uncertain after AI review")
                    st.caption("Please check the clip to confirm.")
                elif needs_review:
                    st.info("Needs review")
                else:
                    st.caption("Recorded")
                if st.button("Review clip", key=f"clip_{index}"):
                    st.session_state["selected_event"] = index
                    st.rerun()
                if needs_review and index not in st.session_state["reviewed"]:
                    if st.button("Mark as reviewed", key=f"review_{index}"):
                        st.session_state["reviewed"].append(index)
                        st.rerun()


st.set_page_config(page_title="YodaWatch", layout="wide")
st.title("YodaWatch")
st.caption("Analyze recorded videos and review the evidence")
if "events" not in st.session_state:
    reset_results()

monitor_tab, detective_tab = st.tabs(["Monitor", "Pet Detective"])
video = None
suffix = ".mp4"
with monitor_tab:
    upload = st.file_uploader("Recorded video", type=["mp4", "mov", "m4v", "webm"], on_change=reset_results)
    if upload is not None:
        video = upload.getvalue()
        suffix = Path(upload.name).suffix.lower()

    saved = st.checkbox("Use saved analysis", on_change=reset_results)
    if saved:
        timeline = st.file_uploader("Matching YodaWatch timeline JSON", type=["json"],
                                    on_change=reset_results)
        if timeline is not None:
            try:
                st.session_state["events"] = load_events(timeline)
            except (ValueError, OverflowError) as error:
                st.error(str(error))
    elif video is not None:
        st.caption("Events and review decisions update as analysis runs")
        if st.button("Start monitor"):
            reset_results()
            try:
                st.session_state["events"] = run_monitor(video, upload.name)
            except (ValueError, OSError, OverflowError) as error:
                st.session_state["analysis_error"] = str(error)

    if st.session_state.get("analysis_error"):
        st.error(st.session_state["analysis_error"])
        if st.session_state.get("analysis_log"):
            with st.expander("Error details"):
                st.code(st.session_state["analysis_log"], language="text")

    if st.session_state.get("analysis_path"):
        analysis_path = Path(st.session_state["analysis_path"])
        st.text(f"Saved analysis location: {analysis_path}")
        st.download_button("Download analysis JSON", st.session_state["analysis_json"],
                           file_name=analysis_path.name, mime="application/json")

    video_type = VIDEO_FORMATS[suffix]
    events = st.session_state["events"]
    if video is None:
        st.info("Choose a recording to get started")
    elif events is None:
        st.video(video, format=video_type)
    else:
        if st.session_state.get("partial_results"):
            st.warning("Showing partial results because the analysis is incomplete")
        show_events(video, video_type, events)

with detective_tab:
    events = st.session_state["events"]
    if video is None or events is None:
        st.info("Choose a video and run analysis in Monitor first or load saved results")
    else:
        if st.session_state.get("partial_results"):
            st.warning("These matches come from partial analysis results")
        question = st.radio("What do you want to find?", list(QUESTIONS), on_change=reset_reel)
        matches = find_events(events, question)
        if not matches:
            st.info("No matching events found")
        else:
            st.subheader(f"{len(matches)} matching detections")
            for number, event in enumerate(matches, 1):
                st.write(f'Clip {number}: {event["start_seconds"]:g} to {event["end_seconds"]:g} seconds in the original recording')
                if event.get("visible_evidence"):
                    st.text(event["visible_evidence"])
            if st.button("Build evidence reel"):
                reset_reel()
                try:
                    with st.spinner("Putting the clips together..."):
                        st.session_state["reel"] = make_reel(video, suffix, matches)
                except (ValueError, OSError) as error:
                    st.error(str(error))
            if st.session_state["reel"]:
                st.video(st.session_state["reel"])
