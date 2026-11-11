"""Import model observations for one dog clip into a local event timeline."""
import argparse
import json
import math
import re
from pathlib import Path


def baseline_action(event):
    # Proposed actions for comparison with the future agent. No notification is sent.
    if event.get("uncertainty_reason") or not str(event.get("visible_evidence") or "").strip():
        return "review"
    if event["behavior"] == "suspected vomiting":
        return "alert_candidate"
    if event["behavior"] == "chewing":
        target = event.get("chewing_target")
        if target in ("household object", "household objects"):
            return "alert_candidate"
        if target not in ("toy", "toys"):
            return "review"
    return "record_only"


def build_timeline(clip_id, observations, video=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", clip_id):
        raise ValueError("clip-id must use only letters, digits, underscores or hyphens")
    if not isinstance(observations, dict) or not isinstance(observations.get("events"), list):
        raise ValueError("expected an object containing an events array")
    timeline = []
    for i, event in enumerate(observations["events"], 1):
        if not isinstance(event, dict) or not isinstance(event.get("behavior"), str) or not event["behavior"].strip():
            raise ValueError(f"event {i}: missing behavior")
        start, end = event.get("start_seconds"), event.get("end_seconds")
        if not all(type(t) in (float, int) and math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
            raise ValueError(f"event {i}: invalid time interval")
        timeline.append({**event, "baseline_action": baseline_action(event)})
    timeline.sort(key=lambda e: e["start_seconds"])
    return {"clip_id": clip_id, "video": video, "events": timeline,
            "limitations": observations.get("limitations")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="optional local evidence video; never uploaded")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        if args.video and not args.video.is_file():
            raise ValueError("local evidence video does not exist")
        observations = json.loads(args.observations.read_text(encoding="utf-8"))
        record = build_timeline(args.clip_id, observations, str(args.video.resolve()) if args.video else None)
        payload = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        dest = args.out_dir / (args.clip_id + ".json")
        try:
            with dest.open("x", encoding="utf-8") as output:
                output.write(payload)
        except FileExistsError:
            if dest.read_text(encoding="utf-8") != payload:
                raise ValueError("different output already exists; use a new --out-dir for a new run")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"{len(record['events'])} event(s): {dest}")


if __name__ == "__main__":
    main()
