"""Save each dog's recordings and find related observations."""
import hashlib
import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile


HISTORY_DIR = Path(__file__).resolve().parent / "pet_history"
RELATED = {
    "suspected vomiting": ["suspected vomiting", "panting"],
    "panting": ["suspected vomiting", "panting"],
    "chewing": ["chewing"],
    "furniture_scratching": ["furniture_scratching"]
}


def pet_folder(root, pet_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", pet_id):
        raise ValueError("Pet ID must use 1-60 letters, numbers, underscores or hyphens.")
    return Path(root) / pet_id


def recording_time(value):
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError("Recording time must be an ISO date and time with a timezone.")
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("Include the recording timezone, for example -05:00.")
    return result


def file_id(path):
    # The same video keeps its ID when it is uploaded again.
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def attach_pet(record, args):
    if not getattr(args, "pet_id", None):
        return
    record["pet_id"] = args.pet_id
    record["recorded_at"] = args.recorded_at
    record["recording_id"] = args.recording_id
    record["simulated_history"] = args.simulated_history


def read_records(root, pet_id):
    records = []
    folder = pet_folder(root, pet_id) / "recordings"
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("pet_id") != pet_id:
            raise ValueError("Pet history contains a mismatched pet ID.")
        recording_time(data["recorded_at"])
        records.append(data)
    return records


def history_events(record):
    rows = []
    start = recording_time(record["recorded_at"])
    finding_names = {"household_chewing": "chewing", "suspected_vomiting": "suspected vomiting",
                     "furniture_scratching": "furniture_scratching", "panting": "panting"}
    for index, event in enumerate(record.get("events", []), 1):
        decision = event.get("agent_decision") or {}
        finding = decision.get("finding")
        behavior = finding_names.get(finding, event["behavior"])
        # A review can correct the first label without creating another event.
        if finding == "ordinary_activity":
            behavior = "ordinary_activity"
        action = decision.get("action", event.get("baseline_action", "record_only"))
        clear = bool(event.get("visible_evidence")) and not event.get("uncertainty_reason")
        if finding in finding_names:
            clear = True
        if action in ("review", "review_clip", "review_pending", "uncertain"):
            clear = False
        seconds = event["start_seconds"]
        end = event["end_seconds"]
        if not all(type(t) in (int, float) and math.isfinite(t) for t in (seconds, end)) or not 0 <= seconds < end:
            raise ValueError("Pet history contains an invalid event interval.")
        rows.append({
            "reference_id": record["recording_id"] + ":" + str(index),
            "recording_id": record["recording_id"], "behavior": behavior,
            "occurred_at": (start + timedelta(seconds=seconds)).isoformat(),
            "ended_at": (start + timedelta(seconds=end)).isoformat(),
            "start_seconds": seconds, "end_seconds": end,
            "video": record.get("video"), "clear_observation": clear,
            "visible_evidence": decision.get("reason") if finding else event.get("visible_evidence"),
            "uncertainty_reason": None if clear else event.get("uncertainty_reason"), "action": action
        })
    return rows


def related_history(record, root, before=None):
    if "pet_id" not in record:
        return {"events": [], "counts": {}}
    if before is None:
        before = recording_time(record["recorded_at"])
    after = before - timedelta(hours=24)
    wanted = set()
    for event in record.get("events", []):
        for behavior in RELATED.get(event["behavior"], [event["behavior"]]):
            wanted.add(behavior)
    matches = []
    counts = {}
    for saved in read_records(root, record["pet_id"]):
        if saved["recording_id"] == record["recording_id"]:
            continue
        if saved.get("simulated_history", False) != record.get("simulated_history", False):
            continue
        for event in history_events(saved):
            when = recording_time(event["occurred_at"])
            # Don't read future events or an event still in progress at the cutoff.
            if after <= when < before and recording_time(event["ended_at"]) <= before:
                if event["behavior"] in wanted:
                    matches.append(event)
                    name = event["behavior"]
                    counts[name] = counts.get(name, 0) + 1
    matches.sort(key=lambda row: recording_time(row["occurred_at"]))
    return {"lookback_hours": 24, "simulated_history": record.get("simulated_history", False),
            "counts": counts, "events": matches[-20:],
            "matching_event_count": len(matches), "returned_event_count": min(len(matches), 20)}


def save_pet_record(record, root):
    if "pet_id" not in record:
        return
    folder = pet_folder(root, record["pet_id"]) / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "simulated_" if record.get("simulated_history", False) else "real_"
    path = folder / (prefix + record["recording_id"] + ".json")
    if not re.fullmatch(r"[a-f0-9]{64}", record["recording_id"]):
        raise ValueError("Invalid recording ID.")
    # Replace this recording's snapshot, including any review corrections.
    with NamedTemporaryFile(mode="w", dir=folder, suffix=".tmp", delete=False, encoding="utf-8") as temp:
        json.dump(record, temp, indent=2, ensure_ascii=False)
        temporary = Path(temp.name)
    temporary.replace(path)


def update_pet_record(record, root):
    if "pet_id" not in record:
        return
    current = history_events(record)
    latest = recording_time(record["recorded_at"])
    for event in current:
        latest = max(latest, recording_time(event["ended_at"]))
    context = related_history(record, root, latest)
    record["history_context"] = context
    # Counts below use all matches, not just the 20 sent to the agent.
    relevant = []
    after = latest - timedelta(hours=24)
    for saved in read_records(root, record["pet_id"]):
        if saved["recording_id"] != record["recording_id"] and saved.get("simulated_history", False) == record.get("simulated_history", False):
            relevant.extend(history_events(saved))
    relevant.extend(current)
    counts = {}
    evidence = []
    for event in relevant:
        when = recording_time(event["occurred_at"])
        if after <= when <= latest and recording_time(event["ended_at"]) <= latest and event["clear_observation"]:
            name = event["behavior"]
            counts[name] = counts.get(name, 0) + 1
            if name in ("suspected vomiting", "panting"):
                evidence.append(event)
    record["recent_clear_counts"] = counts
    record["history_notices"] = []
    current_related = any(e["behavior"] in ("suspected vomiting", "panting") and e["clear_observation"] for e in current)
    if current_related and counts.get("suspected vomiting", 0) >= 2 and counts.get("panting", 0) >= 1:
        record["history_notices"].append({
            "title": "Repeated vomiting-related observations with panting",
            "message": "Recent recordings contain repeated suspected vomiting and observed panting. Please check your dog and share the clips with a veterinarian.",
            "lookback_hours": 24, "counts": counts, "evidence": evidence,
            "rule_note": "Based on recent observations. Please consult a veterinarian if concerned."
        })
    save_pet_record(record, root)


def pet_summary(records):
    totals = {}
    seconds = {}
    events = []
    for record in records:
        for event in history_events(record):
            events.append(event)
            name = event["behavior"]
            totals[name] = totals.get(name, 0) + 1
            seconds[name] = seconds.get(name, 0) + event["end_seconds"] - event["start_seconds"]
    events.sort(key=lambda row: recording_time(row["occurred_at"]), reverse=True)
    return {"recording_count": len(records), "event_counts": totals,
            "event_duration_seconds": seconds, "events": events}
