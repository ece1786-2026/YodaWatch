"""Let the model choose an action, with one visual review per clip."""
import json
import math
from pathlib import Path

from gemini_video import ask_json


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


def monitor(timeline, video_part, duration, model, key):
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
    policy = (PROMPTS / "monitor_v1.txt").read_text(encoding="utf-8")
    review_prompt = (PROMPTS / "review_v1.txt").read_text(encoding="utf-8")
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

    for number, event in enumerate(events, 1):
        choice = plan[number]
        action = choice["action"]
        reason = choice["reason"]
        if action != "review_clip":
            if action == "alert_candidate" and event["baseline_action"] != "alert_candidate":
                action = "uncertain"
                reason = "First-pass evidence does not support an alert without review."
            event["agent_decision"] = {"action": action, "reason": reason}
            continue
        # Only one event can use the extra video review.
        if run["review"] is not None:
            event["agent_decision"] = {"action": "uncertain", "reason": "Clip review budget already used."}
            continue
        trace = {"tool": "review_clip", "event_id": number, "request_reason": reason}
        run["review"] = trace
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
            question = review_prompt + "\nInitial observation: " + json.dumps(inputs[number - 1])
            run["review_calls"] += 1
            result = ask_json([window, {"type": "text", "text": question}], REVIEW_SCHEMA, model, key)
            if not isinstance(result, dict) or result.get("finding") not in list(FINDINGS):
                raise ValueError("Invalid review finding.")
            evidence = result.get("evidence")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError("Review returned no evidence.")
            finding = result["finding"]
            trace["finding"] = finding
            # Update this event instead of adding it a second time.
            event["agent_decision"] = {"action": FINDINGS[finding], "finding": finding, "reason": evidence}
        except (OSError, ValueError) as error:
            run.update(status="review_failed")
            trace["error"] = str(error)
            event["agent_decision"] = {"action": "uncertain", "reason": "Could not verify the event."}
