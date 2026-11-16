import argparse
import json
import math
from collections import Counter
from pathlib import Path

def load_events(directory):
    clips = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        clip = data["clip_id"]
        events = data["events"]
        if not isinstance(clip, str) or not clip or clip in clips:
            raise ValueError(f"{path}: empty, invalid or duplicate clip ID")
        if not isinstance(events, list):
            raise ValueError(f"{path}: events must be an array")
        for index, event in enumerate(events, 1):
            start, end = event["start_seconds"], event["end_seconds"]
            behavior = event["behavior"]
            if (not isinstance(behavior, str) or not behavior.strip()
                    or not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end))
                    or not 0 <= start < end):
                raise ValueError(f"{path}: invalid event {index}")
        clips[clip] = events
    if not clips:
        raise ValueError(f"No clip JSON files found in {directory}")
    return clips

def temporal_iou(left, right):
    a, b = left["start_seconds"], left["end_seconds"]
    c, d = right["start_seconds"], right["end_seconds"]
    return max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))

def match_events(predictions, labels, threshold, same_behavior=True):
    candidates = []
    for pred in predictions:
        overlaps = [
            (temporal_iou(pred, label), index)
            for index, label in enumerate(labels)
            if (pred["behavior"] == label["behavior"]) == same_behavior
        ]
        candidates.append([index for score, index in sorted(
            overlaps, key=lambda pair: (-pair[0], pair[1])
        ) if score >= threshold])

    owners = {}

    def assign(pred_index, visited):
        for label_index in candidates[pred_index]:
            if label_index in visited:
                continue
            visited.add(label_index)
            if label_index not in owners or assign(owners[label_index], visited):
                owners[label_index] = pred_index
                return True
        return False

    for pred_index in range(len(predictions)):
        assign(pred_index, set())
    return sorted((pred_index, label_index) for label_index, pred_index in owners.items())

def compare(args):
    predictions = load_events(args.predictions)
    labels = load_events(args.labels)
    if predictions.keys() != labels.keys():
        raise ValueError(
            f"Clip IDs differ. Missing predictions: {sorted(labels.keys() - predictions.keys())}. "
            f"Missing labels: {sorted(predictions.keys() - labels.keys())}. "
            "Use an empty events array for clips with no events."
        )
    for clip, observed in predictions.items():
        expected = labels[clip]
        pairs = match_events(observed, expected, args.iou)
        matched_predictions = {p for p, _ in pairs}
        matched_labels = {l for _, l in pairs}
        yield (clip, [(observed[p], expected[l]) for p, l in pairs],
               [event for p, event in enumerate(observed) if p not in matched_predictions],
               [event for l, event in enumerate(expected) if l not in matched_labels])

def metrics(tp, fp, fn):
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }

def evaluate(args):
    totals = Counter()
    by_behavior = {}
    clips = {}
    for clip, matches, false_positives, false_negatives in compare(args):
        counts = (len(matches), len(false_positives), len(false_negatives))
        clips[clip] = metrics(*counts)
        for category, events in (("tp", [p for p, _ in matches]),
                                 ("fp", false_positives), ("fn", false_negatives)):
            for event in events:
                by_behavior.setdefault(event["behavior"], Counter())[category] += 1
                totals[category] += 1
    return {
        "iou_threshold": args.iou, "clip_count": len(clips),
        "overall": metrics(totals["tp"], totals["fp"], totals["fn"]),
        "by_behavior": {name: metrics(c["tp"], c["fp"], c["fn"])
                        for name, c in sorted(by_behavior.items())},
        "by_clip": clips,
    }

def run(description, report):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--predictions", required=True, type=Path, help="Timeline JSON directory")
    parser.add_argument("--labels", required=True, type=Path, help="Human annotation JSON directory")
    parser.add_argument("--iou", default=0.5, type=float, help="Minimum temporal IoU (default 0.5)")
    parser.add_argument("--output", type=Path, help="Optional destination for the JSON report")
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be greater than 0 and at most 1")
    try:
        payload = json.dumps(report(args), indent=2, ensure_ascii=True) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(payload)
        else:
            print(payload, end="")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")

if __name__ == "__main__":
    run("YodaWatch evaluation", evaluate)
