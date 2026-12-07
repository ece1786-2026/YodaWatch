"""Let the model choose an action, with one visual review per clip."""
import json
import math
from pathlib import Path

from gemini_video import ask_json
from datetime import timedelta
from pet_history import related_history, recording_time


PROMPTS = Path(__file__).resolve().parent / "prompts"
ACTIONS = ["alert_candidate", "record_only", "uncertain", "review_clip"]
# Tell Gemini which fields its decision should contain.
PLAN_SCHEMA = {
    "type": "object",
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["event_id", "action", "reason"],
                "properties": {
                    "event_id": {"type": "integer"},
                    "action": {"type": "string", "enum": ACTIONS},
                    "reason": {"type": "string"}
                }
            }
        }
    }
}

# Turn each review finding into an action for the timeline.
FINDINGS = {
    "household_chewing": "alert_candidate",
    "suspected_vomiting": "alert_candidate",
    "furniture_scratching": "alert_candidate",
    "panting": "record_only",
    "ordinary_activity": "record_only",
    "unclear": "uncertain"
}
REVIEW_SCHEMA = {
    "type": "object",
    "required": ["finding", "evidence"],
    "properties": {
        "finding": {"type": "string", "enum": list(FINDINGS)},
        "evidence": {"type": "string"}
    }
}


def review_window(event, duration):
    start = event["start_seconds"]
    end = event["end_seconds"]
    # Google's duration looks like "13.5s". Don't guess extra footage at the end.
    limit = end
    if isinstance(duration, str) and duration.endswith("s"):
        limit = float(duration[:-1])
    if not math.isfinite(limit) or start >= limit:
        raise ValueError("Event falls outside the available video.")
    end = min(end, limit)
    middle = (start + end) / 2
    # Add nearby footage and keep the window within 12 seconds.
    review_start = max(0, start - 2, middle - 6)
    review_end = min(limit, end + 2, middle + 6)
    return review_start, review_end


def read_plan(result, count):
    rows = None
    if isinstance(result, dict):
        rows = result.get("decisions")
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("Expected one decision per event.")
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid agent decision.")
        number = row.get("event_id")
        action = row.get("action")
        reason = row.get("reason")
        # Every input event should get exactly one decision.
        if type(number) is not int or not 1 <= number <= count or number in by_id:
            raise ValueError("Unknown or duplicate event ID.")
        if action not in ACTIONS or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Invalid action or missing reason.")
        by_id[number] = row
    return by_id


def monitor(timeline, video_part, duration, model, key, defer_review=False):
    events = timeline["events"]
    run = {
        "model": model,
        "status": "no_candidates",
        "plan_calls": 0,
        "review_calls": 0,
        "review": None
    }
    timeline["agent_run"] = run
    if not events:
        return
    policy = (PROMPTS / "monitor_v2.txt").read_text(encoding="utf-8")
    review_prompt = (PROMPTS / "review_v2.txt").read_text(encoding="utf-8")
    run["status"] = "completed"
    run["plan_calls"] = 1
    run["policy"] = policy
    run["review_prompt"] = review_prompt
    # The agent sees observations, without the rule's suggested actions.
    inputs = []
    for number, event in enumerate(events, 1):
        item = {"event_id": number}
        for field in ("start_seconds", "end_seconds", "behavior", "chewing_target", "visible_evidence", "uncertainty_reason"):
            item[field] = event.get(field)
        inputs.append(item)
    data = {"events": inputs, "limitations": timeline.get("limitations")}
    if "pet_id" in timeline:
        before = recording_time(timeline["recorded_at"])
        before += timedelta(seconds=min(event["start_seconds"] for event in events))
        history = related_history(timeline, timeline["history_directory"], before)
        data["pet_id"] = timeline["pet_id"]
        data["related_history"] = history
        timeline["agent_history_context"] = history
        policy += "\n" + (PROMPTS / "history_v1.txt").read_text(encoding="utf-8")
        run["policy"] = policy
    try:
        question = policy + "\n" + json.dumps(data)
        response = ask_json(
            [{"type": "text", "text": question}], PLAN_SCHEMA, model, key
        )
        plan = read_plan(response, len(events))
    except (OSError, ValueError) as error:
        run.update(status="planner_failed", error=str(error))
        for event in events:
            event["agent_decision"] = {"action": "uncertain", "reason": "No usable agent decision."}
        return

    # Give an explicit review request first choice of the one review slot.
    review_number = None
    for number in range(1, len(events) + 1):
        if plan[number]["action"] == "review_clip":
            review_number = number
            break
    if review_number is None:
        for number, event in enumerate(events, 1):
            action = plan[number]["action"]
            blocked_alert = action == "alert_candidate" and event["baseline_action"] != "alert_candidate"
            if action == "uncertain" or blocked_alert:
                review_number = number
                break

    for number, event in enumerate(events, 1):
        choice = plan[number]
        action = choice["action"]
        reason = choice["reason"]
        trigger = "agent_request"
        if action == "uncertain":
            action = "review_clip"
            trigger = "uncertain_decision"
        elif action == "alert_candidate" and event["baseline_action"] != "alert_candidate":
            action = "review_clip"
            trigger = "insufficient_first_pass_evidence"
        if action != "review_clip":
            event["agent_decision"] = {"action": action, "reason": reason}
            continue
        # Only one event can use the extra video review.
        if number != review_number:
            event["agent_decision"] = {
                "action": "uncertain",
                "reason": "Another event has priority for the single video review."
            }
            continue
        trace = {"tool": "review_clip", "event_id": number, "request_reason": reason,
                 "trigger": trigger, "initial_action": choice["action"], "status": "pending"}
        run["review"] = trace
        run["status"] = "review_pending"
        event["agent_decision"] = {"action": "review_pending", "reason": "Waiting for visual review."}

    if run["review"] is not None and not defer_review:
        review_event(timeline, video_part, duration, model, key)


def review_event(timeline, video_part, duration, model, key):
    """Finish the one review selected by the monitoring agent."""
    run = timeline["agent_run"]
    trace = run["review"]
    number = trace["event_id"]
    event = timeline["events"][number - 1]
    try:
        start, end = review_window(event, duration)
        trace["start_seconds"] = start
        trace["end_seconds"] = end
        trace["fps"] = 3
        window = video_part.copy()
        window["processing"] = {
            "type": "static",
            "start_offset": f"{start:.6f}s",
            "end_offset": f"{end:.6f}s",
            "fps": 3
        }
        observation = {"event_id": number}
        for field in ("start_seconds", "end_seconds", "behavior", "chewing_target", "visible_evidence", "uncertainty_reason"):
            observation[field] = event.get(field)
        question = run["review_prompt"] + "\nInitial observation: " + json.dumps(observation)
        run["review_calls"] += 1
        print(f"[REVIEW] Checking event {number}, video {start:g}-{end:g}s...", flush=True)
        result = ask_json([window, {"type": "text", "text": question}], REVIEW_SCHEMA, model, key)
        if not isinstance(result, dict) or result.get("finding") not in list(FINDINGS):
            raise ValueError("Invalid review finding.")
        evidence = result.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Review returned no evidence.")
        finding = result["finding"]
        trace["finding"] = finding
        trace["status"] = "completed"
        run["status"] = "completed"
        # Update this event instead of adding it a second time.
        event["agent_decision"] = {"action": FINDINGS[finding], "finding": finding, "reason": evidence}
    except (OSError, ValueError) as error:
        run["status"] = "review_failed"
        trace["status"] = "failed"
        trace["error"] = str(error)
        event["agent_decision"] = {"action": "uncertain", "reason": "Could not verify the event."}
    return timeline
