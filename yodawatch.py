"""Analyse a dog video with Gemini or import observations offline."""
import argparse
import getpass
import json
import math
import os
import re
import sys
from pathlib import Path

from gemini_video import observe, observe_windows, ready_video
from monitoring_agent import monitor


def baseline_action(event):
    # Keep a simple rule result to compare with the agent.
    evidence = str(event.get("visible_evidence") or "").strip()
    if event.get("uncertainty_reason") or not evidence:
        return "review"
    if event["behavior"] == "suspected vomiting":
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
                same_target = earlier.get("chewing_target") == event.get("chewing_target")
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
                merged.append(event)
                continue
            earlier = merged[candidates[0]]
            earlier["start_seconds"] = min(earlier["start_seconds"], event["start_seconds"])
            earlier["end_seconds"] = max(earlier["end_seconds"], event["end_seconds"])
            for field in ("visible_evidence", "uncertainty_reason"):
                values = []
                for value in (earlier.get(field), event.get(field)):
                    if value and value not in values:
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-id", help="defaults to the video filename without its extension")
    parser.add_argument("--observations", type=Path, help="import JSON offline; no video is uploaded")
    parser.add_argument("--video", type=Path, help="send this video to Google unless --observations is given")
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--prompt", type=Path, default=Path(__file__).resolve().parent / "prompts/dog_v1.txt")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--agent", action="store_true", help="let Gemini request one focused visual review")
    parser.add_argument(
        "--splitvideo",
        action="store_true",
        help="analyze video in windows of 12 seconds and merge duplicate events",
    )
    args = parser.parse_args(argv)
    try:
        if args.splitvideo and args.observations:
            raise ValueError("--splitvideo requires live video analysis.")
        if args.agent and args.observations:
            raise ValueError("--agent requires live video analysis; --observations runs offline.")
        if args.video and not args.video.is_file():
            raise ValueError("local evidence video does not exist")
        if not args.video and not args.observations:
            raise ValueError("Pass --video to analyse a clip, or --observations for offline use.")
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
            if dest.exists() or raw.exists():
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
                    windows = observe_windows(part, duration, prompt, args.model, key)
                    observations = merge_window_observations(windows)
                else:
                    observations = observe(part, prompt, args.model, key)
                # Save the first pass before asking the agent to decide.
                save_json(raw, observations)
                record = build_timeline(clip_id, observations, video_path)
                if args.agent:
                    monitor(record, part, duration, args.model, key)
                    print("Monitoring agent:", record["agent_run"]["status"])
            record["run"] = {
                "model": args.model,
                "prompt_file": args.prompt.name,
                "prompt": prompt
            }
            print(f"Gemini observations: {raw}")
        save_json(dest, record)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"{len(record['events'])} event(s): {dest}")


if __name__ == "__main__":
    main()
