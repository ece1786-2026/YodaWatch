"""Analyse a dog video with Gemini or import observations offline."""
import argparse
import copy
import getpass
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from gemini_video import observe, observe_window, ready_video, video_windows
from monitoring_agent import monitor, review_event
from pet_history import HISTORY_DIR, attach_pet, file_id, pet_folder, recording_time, update_pet_record


def baseline_action(event):
    # Keep a simple rule result to compare with the agent.
    evidence = str(event.get("visible_evidence") or "").strip()
    if event.get("uncertainty_reason") or not evidence:
        return "review"
    if event["behavior"] == "suspected vomiting":
        return "alert_candidate"
    if event["behavior"] == "furniture_scratching":
        return "alert_candidate"
    if event["behavior"] == "chewing":
        target = event.get("chewing_target")
        if target in ("household object", "household objects"):
            return "alert_candidate"
        if target not in ("toy", "toys", "food"):
            return "review"
    return "record_only"


def merge_window_observations(windows):
    """Add each window start time to its events and merge duplicates."""
    merged = []
    limitations = []
    targets = {"toys": "toy", "household objects": "household object"}
    for window in windows:
        offset = window["start_seconds"]
        duration = window["end_seconds"] - offset
        observations = window["observations"]
        events = build_timeline("window", observations)["events"]
        if observations.get("limitations"):
            limitations.append(f'{offset:g}s: {observations["limitations"]}')

        matches = []
        match_counts = {}
        for event in events:
            event.pop("baseline_action")
            if event["end_seconds"] > duration + 1e-6:
                raise ValueError(f"Window at {offset:g}s returned a timestamp outside its bounds.")
            event["start_seconds"] += offset
            event["end_seconds"] = min(event["end_seconds"] + offset, window["end_seconds"])
            if event["start_seconds"] >= event["end_seconds"]:
                raise ValueError(f"Window at {offset:g}s returned an empty event.")
            candidates = []
            for index, earlier in enumerate(merged):
                same_behavior = earlier["behavior"] == event["behavior"]
                # The model sometimes uses a plural for the same target.
                earlier_target = earlier.get("chewing_target")
                current_target = event.get("chewing_target")
                same_target = targets.get(earlier_target, earlier_target) == targets.get(current_target, current_target)
                overlaps = (
                    earlier["start_seconds"] < event["end_seconds"]
                    and event["start_seconds"] < earlier["end_seconds"]
                )
                if same_behavior and same_target and overlaps:
                    candidates.append(index)
                    match_counts[index] = match_counts.get(index, 0) + 1
            matches.append(candidates)

        # Keep events separate if either side has more than one match.
        for event, candidates in zip(events, matches):
            single_match = len(candidates) == 1 and match_counts[candidates[0]] == 1
            if not single_match:
                event["event_id"] = f"event_{len(merged) + 1:03d}"
                merged.append(event)
                continue
            earlier = merged[candidates[0]]
            earlier["start_seconds"] = min(earlier["start_seconds"], event["start_seconds"])
            earlier["end_seconds"] = max(earlier["end_seconds"], event["end_seconds"])
            if "agent_decision" in event:
                earlier["agent_decision"] = event["agent_decision"].copy()
            for field in ("visible_evidence", "uncertainty_reason"):
                values = []
                for text in (earlier.get(field), event.get(field)):
                    if text:
                        for value in text.split(" | "):
                            if value not in values:
                                values.append(value)
                if values:
                    earlier[field] = " | ".join(values)

    return {
        "events": sorted(merged, key=lambda event: event["start_seconds"]),
        "limitations": " | ".join(limitations),
        "windows": windows
    }


def build_timeline(clip_id, observations, video=None):
    if not re.fullmatch(r"[\w-]+", clip_id):
        raise ValueError("clip-id must use only letters, digits, underscores or hyphens")
    if not isinstance(observations, dict) or not isinstance(observations.get("events"), list):
        raise ValueError("expected an object containing an events array")
    timeline = []
    for number, event in enumerate(observations["events"], 1):
        if not isinstance(event, dict):
            raise ValueError(f"event {number}: missing behavior")
        behavior = event.get("behavior")
        if not isinstance(behavior, str) or not behavior.strip():
            raise ValueError(f"event {number}: missing behavior")

        # Check the times before adding the event.
        start = event.get("start_seconds")
        end = event.get("end_seconds")
        for value in (start, end):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"event {number}: invalid time interval")
        if not 0 <= start < end:
            raise ValueError(f"event {number}: invalid time interval")

        # Copy it so the original model output stays available.
        saved_event = event.copy()
        saved_event["baseline_action"] = baseline_action(event)
        timeline.append(saved_event)

    timeline.sort(key=lambda event: event["start_seconds"])
    return {
        "clip_id": clip_id,
        "video": video,
        "events": timeline,
        "limitations": observations.get("limitations")
    }


def save_json(dest, value):
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        # "x" creates a new file instead of replacing an old result.
        with dest.open("x", encoding="utf-8") as output:
            output.write(payload)
    except FileExistsError:
        if dest.read_text(encoding="utf-8") != payload:
            raise ValueError("Different output already exists; use a new --out-dir.")


def save_progress(dest, value):
    temporary = dest.with_suffix(".json.tmp")
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    temporary.write_text(payload, encoding="utf-8")

    for attempt in range(30):
        try:
            temporary.replace(dest)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(0.1)
            

def show_window_result(record, window, previous, alerted, reviewed=False):
    start = window["start_seconds"]
    end = window["end_seconds"]
    label = "ANALYZED"
    if reviewed:
        label = "REVIEW COMPLETE"
    print(f"\n[{label}] Video {start:g}-{end:g}s", flush=True)
    if not window["observations"]["events"]:
        print("No target events detected in this window.", flush=True)
    messages = {
        "record_only": "Recorded; no alert needed.",
        "review_pending": "Visual review pending; no confirmed alert yet.",
        "review": "Needs a closer look; no confirmed alert.",
        "uncertain": "Uncertain; please check the video."
    }
    history_key = "history:vomiting_panting"
    notices = record.get("history_notices", [])
    if notices and history_key not in alerted:
        print("[HISTORY NOTICE] " + notices[0]["title"], flush=True)
        print("Observed counts in 24 hours: " + str(notices[0]["counts"]), flush=True)
        alerted.add(history_key)
    elif not notices and history_key in alerted:
        print("[HISTORY UPDATE] Review no longer supports the combined notice.", flush=True)
        alerted.remove(history_key)
    for event in record["events"]:
        event_id = event["event_id"]
        if previous.get(event_id) == event:
            continue
        label = "NEW EVENT"
        if event_id in previous:
            label = "EVENT UPDATE"
        detail = event["behavior"]
        if event.get("chewing_target"):
            detail += " - " + event["chewing_target"]
        print(f"[{label}] {event_id}: {event['start_seconds']:g}-{event['end_seconds']:g}s, {detail}", flush=True)
        decision = event.get("agent_decision")
        if decision:
            action = decision["action"]
            reason = decision["reason"]
        else:
            action = event["baseline_action"]
            reason = event.get("uncertainty_reason") or "Fixed-rule decision."
        if action == "alert_candidate" and event_id not in alerted:
            print("[ALERT] Possible " + detail + ". Please check the video.", flush=True)
            alerted.add(event_id)
        elif action == "alert_candidate":
            print("Existing alert updated; no duplicate alert.", flush=True)
        elif event_id in alerted:
            print("[ALERT UPDATE] " + messages.get(action, action), flush=True)
        else:
            print(messages.get(action, action), flush=True)
        print("Reason: " + reason, flush=True)
        print("Evidence: " + str(event.get("visible_evidence") or "Not available."), flush=True)


def analyze_window(part, window, prompt, args, key, clip_id, video_path, window_file):
    """Each analysis thread owns its window and agent decision."""
    window = observe_window(part, window, prompt, args.model, key)
    save_json(window_file, window)
    current = build_timeline(clip_id, merge_window_observations([window]), video_path)
    attach_pet(current, args)
    if "pet_id" in current:
        current["history_directory"] = str(args.history_dir)
    if args.agent:
        monitor(current, part, f"{window['end_seconds']:g}s", args.model, key, defer_review=True)
    return {"window": window, "timeline": current}


def save_window_timeline(record, results, dest, window, previous, alerted, reviewed=False):
    decided_windows = []
    record["window_runs"] = []
    summary = {"model": record["run"]["model"], "status": "no_candidates",
               "plan_calls": 0, "review_calls": 0}
    for result in results:
        source = result["window"]
        current = result["timeline"]
        events = []
        for event in current["events"]:
            event = event.copy()
            event["start_seconds"] -= source["start_seconds"]
            event["end_seconds"] -= source["start_seconds"]
            events.append(event)
        decided = source.copy()
        decided["observations"] = {
            "events": events,
            "limitations": source["observations"].get("limitations")
        }
        decided_windows.append(decided)
        if "agent_run" in current:
            run = current["agent_run"]
            record["window_runs"].append({
                "start_seconds": source["start_seconds"],
                "end_seconds": source["end_seconds"], "agent_run": run
            })
            summary["plan_calls"] += run["plan_calls"]
            summary["review_calls"] += run["review_calls"]
    if record["window_runs"]:
        summary["status"] = "completed"
        for item in record["window_runs"]:
            status = item["agent_run"]["status"]
            if status in ("planner_failed", "review_failed"):
                summary["status"] = "completed_with_errors"
        if record["progress"]["pending_reviews"]:
            summary["status"] = "review_pending"
        elif summary["plan_calls"] == 0:
            summary["status"] = "no_candidates"
        record["agent_run"] = summary
    timeline = build_timeline(record["clip_id"], merge_window_observations(decided_windows), record["video"])
    record["events"] = timeline["events"]
    record["limitations"] = timeline["limitations"]
    if "pet_id" in record:
        update_pet_record(record, record["history_directory"])
    save_progress(dest, record)
    show_window_result(record, window, previous, alerted, reviewed)
    previous = {}
    for event in record["events"]:
        previous[event["event_id"]] = event.copy()
    print("[TIMELINE SAVED] " + str(dest), flush=True)
    return previous


def playback_position(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    seconds = data.get("available_until_seconds", 0)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid playback position.")
    if data.get("ended") is True:
        return math.inf
    return seconds


def run_windows(part, duration, prompt, args, key, clip_id, video_path, raw, dest):
    ranges = video_windows(duration, args.window_seconds, args.overlap_seconds)
    windows = []
    results = []
    previous = {}
    alerted = set()
    record = build_timeline(clip_id, {"events": []}, video_path)
    record["run"] = {
        "model": args.model, "prompt_file": args.prompt.name, "prompt": prompt,
        "window_seconds": args.window_seconds, "overlap_seconds": args.overlap_seconds,
        "analysis_workers": 2, "review_workers": 1,
        "playback_gated": bool(getattr(args, "playback_file", None))
    }
    attach_pet(record, args)
    if "pet_id" in record:
        record["history_directory"] = str(args.history_dir)
    record["window_runs"] = []
    record["progress"] = {"status": "analyzing", "completed_windows": 0,
                          "analyzed_until_seconds": 0, "pending_reviews": 0}
    save_json(dest, record)
    save_json(raw, {"events": [], "windows": []})
    analysis_pool = ThreadPoolExecutor(max_workers=2)
    review_pool = ThreadPoolExecutor(max_workers=1)
    analysis_jobs = {}
    ready = {}
    review_jobs = {}
    review_queue = []
    next_submit = 0
    next_window = 0
    print("Using 2 analysis threads and 1 review thread.", flush=True)
    try:
        while next_window < len(ranges) or review_jobs or review_queue:
            available = math.inf
            playback_file = getattr(args, "playback_file", None)
            if playback_file:
                available = playback_position(playback_file)
            # Keep only two uncommitted analysis windows in flight.
            while next_submit < len(ranges) and len(analysis_jobs) + len(ready) < 2:
                # A simulated camera cannot analyze footage that has not played.
                if ranges[next_submit]["end_seconds"] > available + 1e-6:
                    break
                window_file = raw.parent / clip_id / f"window_{next_submit + 1:04d}.json"
                job = analysis_pool.submit(analyze_window, part, ranges[next_submit], prompt,
                                           args, key, clip_id, video_path, window_file)
                analysis_jobs[job] = next_submit
                next_submit += 1
            if review_queue and not review_jobs:
                index = review_queue.pop(0)
                # The review thread gets a copy and never edits the shared timeline.
                current = copy.deepcopy(results[index]["timeline"])
                end = results[index]["window"]["end_seconds"]
                job = review_pool.submit(review_event, current, part, f"{end:g}s", args.model, key)
                review_jobs[job] = index

            jobs = list(analysis_jobs) + list(review_jobs)
            if jobs:
                done, _ = wait(jobs, timeout=0.2, return_when=FIRST_COMPLETED)
                for job in done:
                    if job in analysis_jobs:
                        index = analysis_jobs.pop(job)
                        ready[index] = job
                    else:
                        index = review_jobs.pop(job)
                        results[index]["timeline"] = job.result()
                        record["progress"]["pending_reviews"] = len(review_jobs) + len(review_queue)
                        previous = save_window_timeline(record, results, dest, results[index]["window"],
                                                        previous, alerted, reviewed=True)
            else:
                time.sleep(0.1)

            # A faster later window waits here, keeping event IDs and merging stable.
            while next_window in ready:
                result = ready.pop(next_window).result()
                results.append(result)
                window = result["window"]
                windows.append(window)
                save_progress(raw, merge_window_observations(windows))
                current = result["timeline"]
                if args.agent and current["agent_run"]["status"] == "review_pending":
                    review_queue.append(next_window)
                next_window += 1
                record["progress"]["completed_windows"] = next_window
                record["progress"]["analyzed_until_seconds"] = window["end_seconds"]
                record["progress"]["pending_reviews"] = len(review_jobs) + len(review_queue)
                previous = save_window_timeline(record, results, dest, window, previous, alerted)
            if next_window == len(ranges) and (review_jobs or review_queue):
                record["progress"]["status"] = "reviewing"
                save_progress(dest, record)
    except (ValueError, OSError, KeyboardInterrupt) as error:
        record["progress"]["status"] = "failed"
        if isinstance(error, KeyboardInterrupt):
            record["progress"]["status"] = "interrupted"
        record["progress"]["error"] = str(error)
        if "pet_id" in record:
            update_pet_record(record, args.history_dir)
        save_progress(dest, record)
        print("Partial results kept in " + str(dest), file=sys.stderr, flush=True)
        raise
    finally:
        for job in analysis_jobs:
            job.cancel()
        for job in review_jobs:
            job.cancel()
        # Finish active requests before deleting the shared uploaded video.
        analysis_pool.shutdown(wait=True)
        review_pool.shutdown(wait=True)
    record["progress"]["status"] = "completed"
    save_progress(dest, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-id", help="defaults to the video filename without its extension")
    parser.add_argument("--observations", type=Path, help="import JSON offline; no video is uploaded")
    parser.add_argument("--video", type=Path, help="send this video to Google unless --observations is given")
    parser.add_argument("--pet-id", help="save observations for this dog")
    parser.add_argument("--recorded-at", help="actual recording start, e.g. 2026-12-06T14:00:00-05:00")
    parser.add_argument("--history-dir", type=Path, default=HISTORY_DIR)
    parser.add_argument("--simulated-history", action="store_true", help="mark dates and history as a test scenario")
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--prompt", type=Path, default=Path(__file__).resolve().parent / "prompts/dog_v2.txt")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--agent", action="store_true", help="let Gemini request one focused visual review")
    parser.add_argument(
        "--splitvideo",
        action="store_true",
        help="show and save results after each video window, merging duplicate events",
    )
    parser.add_argument("--window-seconds", type=float, default=12, help="window length for --splitvideo (default: 12)")
    parser.add_argument("--overlap-seconds", type=float, default=2, help="window overlap for --splitvideo (default: 2)")
    parser.add_argument("--playback-file", type=Path, help="wait for played windows using the web monitor's progress file")
    args = parser.parse_args(argv)
    try:
        if args.playback_file and (not args.splitvideo or args.observations):
            raise ValueError("--playback-file requires --splitvideo with live model analysis.")
        if args.playback_file and not args.playback_file.is_file():
            raise ValueError("Playback progress file does not exist.")
        if not math.isfinite(args.window_seconds) or args.window_seconds <= 0:
            raise ValueError("Window length must be positive.")
        if not math.isfinite(args.overlap_seconds) or not 0 <= args.overlap_seconds < args.window_seconds:
            raise ValueError("Overlap must be at least 0 and shorter than the window.")
        if args.splitvideo and args.observations:
            raise ValueError("--splitvideo requires live video analysis.")
        if args.agent and args.observations:
            raise ValueError("--agent requires live video analysis; --observations runs offline.")
        if args.video and not args.video.is_file():
            raise ValueError("local evidence video does not exist")
        if not args.video and not args.observations:
            raise ValueError("Pass --video to analyse a clip, or --observations for offline use.")
        if args.pet_id:
            pet_folder(args.history_dir, args.pet_id)
            recording_time(args.recorded_at)
            args.recording_id = file_id(args.video or args.observations)
        elif args.recorded_at or args.simulated_history:
            raise ValueError("Recording metadata requires --pet-id.")
        clip_id = args.clip_id
        if not clip_id and args.video:
            clip_id = re.sub(r"[^\w-]+", "_", args.video.stem)
        if not clip_id or not re.fullmatch(r"[\w-]+", clip_id):
            raise ValueError("Pass a --clip-id containing only letters, digits, underscores or hyphens.")
        dest = args.out_dir / (clip_id + ".json")
        raw = args.out_dir / "observations" / (clip_id + ".json")
        video_path = None
        if args.video:
            video_path = str(args.video.resolve())
        if args.observations:
            # Saved observations let us test the rules offline.
            observations = json.loads(args.observations.read_text(encoding="utf-8"))
            record = build_timeline(clip_id, observations, video_path)
        else:
            # Don't pay for a call if this run already exists.
            if dest.exists() or raw.exists() or (raw.parent / clip_id).exists():
                raise ValueError("Run already exists; choose a new --out-dir or replay the saved observations.")
            prompt = args.prompt.read_text(encoding="utf-8").strip()
            if not prompt:
                raise ValueError("Prompt file is empty.")
            raw.parent.mkdir(parents=True, exist_ok=True)
            key = os.environ.get("GEMINI_API_KEY")
            if not key and sys.stdin.isatty():
                key = getpass.getpass("Gemini API key (hidden): ")
            if not key:
                raise ValueError("Set GEMINI_API_KEY locally before running video analysis.")
            print(f"Sending one clip to Gemini ({args.model})...")
            # This also cleans up the uploaded file when the block ends.
            with ready_video(args.video, key) as (part, duration):
                if args.splitvideo:
                    record = run_windows(part, duration, prompt, args, key, clip_id, video_path, raw, dest)
                else:
                    observations = observe(part, prompt, args.model, key)
                    # Save the first pass before asking the agent to decide.
                    save_json(raw, observations)
                    record = build_timeline(clip_id, observations, video_path)
                    attach_pet(record, args)
                    if "pet_id" in record:
                        record["history_directory"] = str(args.history_dir)
                    if args.agent:
                        monitor(record, part, duration, args.model, key)
                        print("Monitoring agent:", record["agent_run"]["status"])
                    record["run"] = {
                        "model": args.model,
                        "prompt_file": args.prompt.name,
                        "prompt": prompt
                    }
            print(f"Gemini observations: {raw}")
        attach_pet(record, args)
        if "pet_id" in record:
            record["history_directory"] = str(args.history_dir)
            update_pet_record(record, args.history_dir)
            if not args.splitvideo:
                for notice in record["history_notices"]:
                    print("[HISTORY NOTICE] " + notice["title"], flush=True)
                    print("Observed counts in 24 hours: " + str(notice["counts"]), flush=True)
            if args.splitvideo:
                save_progress(dest, record)
            else:
                save_json(dest, record)
        else:
            save_json(dest, record)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"{len(record['events'])} event(s): {dest}")


if __name__ == "__main__":
    main()
