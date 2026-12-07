import json
import hashlib
from datetime import datetime
from pet_history import HISTORY_DIR, pet_folder, recording_time, read_records, pet_summary, history_events
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import streamlit as st
from streamlit.components.v2 import component


PROJECT_DIR = Path(__file__).resolve().parent
# Use the right format for each video player.
VIDEO_FORMATS = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/mp4",
    ".webm": "video/webm"
}
QUESTIONS = {
    "All alerts and uncertain events": [],
    "Did my dog chew furniture?": ["household object", "household objects", "furniture"],
    "Did my dog chew a toy?": ["toy", "toys"],
    "Were there signs of vomiting?": [],
    "Did my dog scratch furniture?": [],
    "Was my dog panting?": []
}


def reset_reel():
    st.session_state["reel"] = None


def reset_results():
    job = st.session_state.get("monitor_job")
    if job:
        if job["process"].poll() is None:
            return
        job["folder"].cleanup()
    st.session_state["monitor_job"] = None
    st.session_state["monitor_review_mode"] = False
    st.session_state["events"] = None
    st.session_state["selected_event"] = None
    st.session_state["reviewed"] = []
    st.session_state["partial_results"] = False
    st.session_state["analysis_error"] = ""
    st.session_state["analysis_log"] = ""
    st.session_state["analysis_path"] = None
    st.session_state["analysis_json"] = None
    st.session_state["replay_event"] = None
    st.session_state["replay_count"] = 0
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


def show_live_results(data, status, results, source=None, video_type="video/mp4"):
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
        for index, event in enumerate(data["events"]):
            with st.container(border=True):
                st.subheader(event["behavior"].replace("_", " ").capitalize())
                st.caption(f'{event["start_seconds"]:g} to {event["end_seconds"]:g} seconds')
                if event.get("visible_evidence"):
                    st.text(event["visible_evidence"])
                action = event_action(event)
                event_id = event.get("event_id", str(index))
                if event_id in st.session_state["reviewed"]:
                    st.success("Reviewed")
                elif action == "alert_candidate":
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
                if source is not None:
                    if st.button("Review clip", key="live_clip_" + event_id):
                        # Keep the chosen range fixed while new results arrive.
                        st.session_state["replay_event"] = event.copy()
                        st.session_state["replay_count"] = st.session_state.get("replay_count", 0) + 1
                    if action != "record_only" and event_id not in st.session_state["reviewed"]:
                        if st.button("Mark as reviewed", key="live_review_" + event_id):
                            st.session_state["reviewed"].append(event_id)
        selected = st.session_state.get("replay_event")
        if selected is not None and source is not None:
            st.subheader("Evidence replay")
            st.caption(f"{selected['start_seconds']:g} to {selected['end_seconds']:g} seconds")
            # A new container also lets the same clip be replayed again.
            with st.container(key="evidence_replay_" + str(st.session_state["replay_count"])):
                st.video(str(source), format=video_type, start_time=math.floor(selected["start_seconds"]),
                         end_time=math.ceil(selected["end_seconds"]), autoplay=True, muted=True)


def start_monitor(video, filename, pet_id=None, recorded_at=None, simulated=False):
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("Set GEMINI_API_KEY before starting the monitor.")
    suffix = Path(filename).suffix.lower()
    if suffix not in VIDEO_FORMATS:
        raise ValueError("Choose an MP4, MOV, M4V or WebM recording.")
    clip_id = re.sub(r"[^\w-]+", "_", Path(filename).stem)
    folder = TemporaryDirectory(prefix="yodawatch-monitor-")
    root = Path(folder.name)
    source = root / ("recording" + suffix)
    source.write_bytes(video)
    playback = root / "playback.json"
    playback.write_text('{"available_until_seconds": 0, "ended": false}')
    output_dir = root / "outputs"
    command = [
        sys.executable, str(PROJECT_DIR / "yodawatch.py"), "--video", str(source),
        "--splitvideo", "--agent", "--clip-id", clip_id,
        "--playback-file", str(playback), "--out-dir", str(output_dir)
    ]
    if pet_id:
        recording_time(recorded_at)
        archive = pet_folder(HISTORY_DIR, pet_id) / "videos"
        archive.mkdir(parents=True, exist_ok=True)
        saved_source = archive / (hashlib.sha256(video).hexdigest() + suffix)
        if not saved_source.exists():
            saved_source.write_bytes(video)
        command[command.index(str(source))] = str(saved_source)
        source = saved_source
        command.extend(["--pet-id", pet_id, "--recorded-at", recorded_at])
        if simulated:
            command.append("--simulated-history")
    log_path = root / "analysis.log"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=PROJECT_DIR, stdout=log, stderr=subprocess.STDOUT)
    except OSError:
        folder.cleanup()
        raise
    st.session_state["monitor_job"] = {
        "folder": folder, "process": process, "source": source, "filename": filename,
        "timeline": output_dir / (clip_id + ".json"), "log": log_path,
        "playback_file": playback, "available": 0, "clock": {},
        "data": {"events": [], "progress": {}}, "finished": False, "stopping": False
    }


def playback_changed():
    # Receiving the player's position reruns the page.
    pass


monitor_clock = component(
    "yodawatch_monitor_clock", html="<span></span>",
    js=(PROJECT_DIR / "monitor_clock.js").read_text(encoding="utf-8")
)


def update_playback(job, clock):
    if not clock:
        return
    job["clock"] = clock
    job["available"] = max(job["available"], clock.get("seconds", 0))
    payload = {"available_until_seconds": job["available"], "ended": clock.get("ended", False)}
    temporary = job["playback_file"].with_suffix(".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    for attempt in range(30):
        try:
            temporary.replace(job["playback_file"])
            break
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(0.1)

def finish_monitor(job):
    detail = job["log"].read_text(encoding="utf-8", errors="replace")
    data = job["data"]
    job["finished"] = True
    if job["stopping"]:
        st.session_state["analysis_error"] = ""
        st.session_state["analysis_log"] = ""
        st.session_state["partial_results"] = True
        return
    if job["process"].returncode != 0 or data.get("progress", {}).get("status") != "completed":
        st.session_state["analysis_error"] = "Analysis did not finish. Showing any completed results."
        st.session_state["analysis_log"] = detail
        return
    if data.get("agent_run", {}).get("status") == "completed_with_errors":
        st.session_state["analysis_error"] = "An AI step failed. Showing partial results."
        st.session_state["analysis_log"] = detail
        return
    data["video"] = Path(job["filename"]).name
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    final_path = PROJECT_DIR / "output" / (Path(job["filename"]).stem + ".json")
    final_path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=final_path.parent) as folder:
        temporary = Path(folder) / "analysis.json"
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(final_path)
    st.session_state["analysis_path"] = str(final_path)
    st.session_state["analysis_json"] = payload
    st.session_state["partial_results"] = False


# Stop polling once the monitor has finished.
active_monitor = st.session_state.get("monitor_job")
refresh_interval = None
if active_monitor and not active_monitor["finished"]:
    refresh_interval = 0.5


@st.fragment(run_every=refresh_interval)
def monitor_updates():
    job = st.session_state["monitor_job"]
    if job["timeline"].is_file():
        try:
            data = json.loads(job["timeline"].read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = job["data"]
        job["data"] = data
        st.session_state["events"] = data["events"]
        if not job["finished"]:
            st.session_state["partial_results"] = True
    if job["process"].poll() is not None and not job["finished"]:
        finish_monitor(job)
        st.rerun()
    clock = job["clock"]
    progress = job["data"].get("progress", {})
    played, analyzed = st.columns(2)
    played.metric("Playback", f"{clock.get('seconds', 0):.0f}s")
    analyzed.metric("Analyzed through", f"{progress.get('analyzed_until_seconds', 0):g}s")
    if clock.get("error"):
        st.error(clock["error"])
    elif job["finished"]:
        if job["stopping"]:
            st.session_state["analysis_error"] = ""
            st.session_state["analysis_log"] = ""
            st.info("Monitor stopped. Completed results are still available.")
        elif st.session_state["analysis_error"]:
            st.warning("Monitor ended with partial results")
        else:
            st.success("Monitoring complete")
    elif job["stopping"]:
        st.info("Stopping monitor; finishing active requests.")
    elif clock.get("ended"):
        st.info("Recording ended. Finishing remaining analysis and reviews.")
    elif clock.get("paused", True):
        st.info("Playback paused. No new footage is being released for analysis.")
    else:
        st.info("MONITORING · Recorded video simulation · 1× playback")
    status = st.empty()
    results = st.empty()
    suffix = job["source"].suffix.lower()
    show_history_notices(job["data"], "monitor_history")
    show_live_results(job["data"], status, results, job["source"], VIDEO_FORMATS[suffix])
    if not job["data"]["events"]:
        st.caption("No events reported yet. Analysis may be behind playback.")
    if st.session_state["analysis_error"] and not job["stopping"]:
        st.error(st.session_state["analysis_error"])
        if st.session_state["analysis_log"].strip():
            with st.expander("Error details"):
                st.code(st.session_state["analysis_log"], language="text")
    if not job["finished"] and st.button("Stop monitor", disabled=job["stopping"]):
        job["stopping"] = True
        job["process"].send_signal(signal.SIGINT)
        st.rerun()


def event_action(event):
    decision = event.get("agent_decision") or {}
    return decision.get("action") or event.get("baseline_action", "record_only")


def find_events(events, question):
    matches = []
    targets = QUESTIONS[question]
    for event in events:
        behavior = event["behavior"].lower().strip()
        target = str(event.get("chewing_target", "")).lower().strip()
        if question == "All alerts and uncertain events":
            if event_action(event) != "record_only":
                matches.append(event)
        elif question == "Did my dog scratch furniture?":
            if behavior == "furniture_scratching":
                matches.append(event)
        elif question == "Was my dog panting?":
            if behavior == "panting":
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


def show_reel(video, suffix, events, key):
    signature = []
    for event in events:
        signature.append((event["behavior"], event["start_seconds"], event["end_seconds"]))
    if st.button("Build evidence reel", key="build_" + key):
        reset_reel()
        try:
            with st.spinner("Putting the clips together..."):
                source = video
                if isinstance(source, Path):
                    source = source.read_bytes()
                st.session_state["reel"] = make_reel(source, suffix, events)
                st.session_state["reel_signature"] = signature
        except (ValueError, OSError) as error:
            st.error(str(error))
    if st.session_state.get("reel") and st.session_state.get("reel_signature") == signature:
        st.video(st.session_state["reel"])
        st.download_button("Download evidence reel", st.session_state["reel"],
                           file_name="evidence.mp4", mime="video/mp4", key="download_" + key)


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
            with st.container(key="saved_replay_" + str(st.session_state.get("replay_count", 0))):
                st.video(video, format=video_type, start_time=start, end_time=end, autoplay=True, muted=True)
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
                event_id = event.get("event_id", str(index))
                action = event_action(event)
                needs_review = action in ("alert_candidate", "review", "review_clip", "review_pending", "uncertain")
                if event_id in st.session_state["reviewed"]:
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
                    st.session_state["replay_count"] = st.session_state.get("replay_count", 0) + 1
                    st.rerun()
                if needs_review and event_id not in st.session_state["reviewed"]:
                    if st.button("Mark as reviewed", key=f"review_{index}"):
                        st.session_state["reviewed"].append(event_id)
                        st.rerun()


def show_history_notices(record, key="saved_history"):
    for number, notice in enumerate(record.get("history_notices", [])):
        st.warning(notice["title"])
        st.write(notice["message"])
        counts = notice["counts"]
        st.caption(
            f"Your dog was panting {counts.get('panting', 0)} times "
            f"and showed signs of vomiting {counts.get('suspected vomiting', 0)} times "
            "in the 24 hours leading up to this recording"
        )
        with st.expander("Related video evidence"):
            evidence = notice["evidence"]
            if not evidence:
                st.caption("No evidence clips available.")
                continue
            # Load one clip instead of rebuilding every historical player.
            selected = st.selectbox("Related event", range(len(evidence)),
                                    format_func=lambda i: evidence[i]["behavior"] + " · " + evidence[i]["occurred_at"],
                                    key=key + "_" + str(number))
            event = evidence[selected]
            source = event.get("video")
            if source and Path(source).is_file():
                st.video(source, format=VIDEO_FORMATS.get(Path(source).suffix.lower(), "video/mp4"),
                         start_time=math.floor(event["start_seconds"]),
                         end_time=math.ceil(event["end_seconds"]))
            else:
                st.caption("Source video is no longer available.")


st.set_page_config(page_title="YodaWatch", layout="wide")
st.title("YodaWatch")
st.caption("Watch your dog’s activity and review events as they are detected")
if "events" not in st.session_state:
    reset_results()

with st.sidebar:
    st.subheader("Pet record")
    current_job = st.session_state.get("monitor_job")
    busy = current_job is not None and not current_job["finished"]
    keep_history = st.checkbox("Save pet history", value=True, disabled=busy)
    pet_id = st.text_input("Pet ID", placeholder="e.g. yoda", disabled=busy).strip()
    date = st.date_input("Recording date", disabled=busy)
    clock_time = st.time_input("Recording start time", disabled=busy)
    offset = st.text_input("UTC offset", value="-05:00", disabled=busy)
    simulated = st.checkbox("Simulated history / dates", disabled=busy)
    st.caption("Use the actual recording time. Mark generated scenarios or invented dates as simulated.")
    recorded_at = datetime.combine(date, clock_time).isoformat() + offset.strip()

monitor_tab, detective_tab, history_tab = st.tabs(["Monitor", "Pet Detective", "Pet history"])
video = None
suffix = ".mp4"
with monitor_tab:
    job = st.session_state.get("monitor_job")
    running = job is not None and not job["finished"]
    st.caption("Monitor simulation")
    with st.expander("Choose monitor recording", expanded=job is None):
        upload = st.file_uploader("Monitor recording", type=["mp4", "mov", "m4v", "webm"],
                                  on_change=reset_results, disabled=running)
        saved = st.checkbox("Use saved analysis", on_change=reset_results, disabled=running)
    if upload is not None:
        video = upload.getvalue()
        suffix = Path(upload.name).suffix.lower()
    if saved:
        timeline = st.file_uploader("Matching YodaWatch timeline JSON", type=["json"], on_change=reset_results)
        if timeline is not None:
            try:
                st.session_state["events"] = load_events(timeline)
            except (ValueError, OverflowError) as error:
                st.error(str(error))
    elif video is not None:
        if st.button("Start monitor", disabled=running):
            reset_results()
            try:
                if keep_history and not pet_id:
                    raise ValueError("Enter a Pet ID or turn off Save pet history.")
                start_monitor(video, upload.name, pet_id if keep_history else None, recorded_at, simulated)
                st.rerun()
            except (ValueError, OSError) as error:
                st.session_state["analysis_error"] = str(error)
    job = st.session_state.get("monitor_job")
    video_type = VIDEO_FORMATS[suffix]
    if job is not None and not st.session_state["monitor_review_mode"]:
        player, timeline = st.columns([3, 2])
        with player:
            st.subheader("Monitor view")
            with st.container(key="monitor_feed"):
                st.video(video, format=video_type, autoplay=True, muted=True)
            clock = monitor_clock(
                key=Path(job["folder"].name).name.replace("_", "-"),
                data={"run_id": job["folder"].name, "seconds": job["clock"].get("seconds", 0),
                      "stopping": job["stopping"], "finished": job["finished"],
                      "has_clock": bool(job["clock"]),
                      "ended": job["clock"].get("ended", False)},
                default={"playback": {}}, on_playback_change=playback_changed
            )
            update_playback(job, clock.playback)
            st.caption("1× playback. Pausing pauses new input; pending analysis continues.")
        with timeline:
            st.subheader("Alerts and event timeline")
            monitor_updates()
    elif video is None:
        st.info("Choose a recording, then start the simulated monitor.")
    elif st.session_state["events"] is None:
        st.video(video, format=video_type)
        if st.session_state["analysis_error"]:
            st.error(st.session_state["analysis_error"])
    else:
        if st.session_state.get("partial_results"):
            st.warning("Showing partial analysis results")
        show_events(video, video_type, st.session_state["events"])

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
            show_reel(video, suffix, matches, "detective")


with history_tab, st.expander(
    "History for " + (pet_id or "your pet"),
    expanded=keep_history
):
    if not pet_id:
        st.info("Enter a Pet ID to view its saved recordings.")
    else:
        try:
            records = []
            for record in read_records(HISTORY_DIR, pet_id):
                if record.get("simulated_history", False) == simulated:
                    records.append(record)
            summary = pet_summary(records)
            if simulated:
                st.info("Simulated history: these records do not establish a real behavioral baseline.")
            st.write(str(summary["recording_count"]) + " saved recordings")
            rows = []
            for behavior, count in summary["event_counts"].items():
                rows.append({"Behavior": behavior, "Recorded events": count,
                             "Duration (seconds)": round(summary["event_duration_seconds"][behavior], 1)})
            if rows:
                st.dataframe(rows, hide_index=True)
            st.caption("Counts include uncertain observations. Selected clips do not show the dog's full day.")
            st.caption("Each video is stored once per pet. Rerunning it updates its record.")
            if records:
                records.sort(key=lambda item: recording_time(item["recorded_at"]), reverse=True)
                selected = st.selectbox("Recording", range(len(records)),
                                        format_func=lambda i: records[i]["recorded_at"] + " · " + records[i]["clip_id"])
                record = records[selected]
                with st.container(border=True):
                    st.caption("Status: " + record.get("progress", {}).get("status", "saved"))
                    show_history_notices(record)
                    for event in history_events(record):
                        st.write(event["behavior"])
                        st.caption(event.get("visible_evidence", ""))
                        if event.get("uncertainty_reason"):
                            st.caption("Uncertainty: " + event["uncertainty_reason"])
                        source = record.get("video")
                        if source and Path(source).is_file():
                            st.video(source, format=VIDEO_FORMATS.get(Path(source).suffix.lower(), "video/mp4"),
                             start_time=math.floor(event["start_seconds"]),
                                     end_time=math.ceil(event["end_seconds"]))
                        else:
                            st.caption("Source video is no longer available.")
        except (ValueError, OSError, KeyError) as error:
            st.error("Could not read pet history: " + str(error))
