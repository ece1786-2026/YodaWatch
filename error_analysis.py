from evaluation import compare, match_events, run, temporal_iou

def describe_pair(prediction, label):
    return {
        "prediction": prediction,
        "label": label,
        "temporal_iou": temporal_iou(prediction, label),
        "start_error_seconds": prediction["start_seconds"] - label["start_seconds"],
        "end_error_seconds": prediction["end_seconds"] - label["end_seconds"],
    }

def analyze(args):
    clips = {}
    for clip, matches, false_positives, false_negatives in compare(args):
        confusions = match_events(false_positives, false_negatives, args.iou, same_behavior=False)
        clips[clip] = {
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "possible_class_confusions": [
                describe_pair(false_positives[p], false_negatives[l]) for p, l in confusions
            ],
            "matched_timestamp_differences": sorted(
                [describe_pair(prediction, label) for prediction, label in matches],
                key=lambda pair: pair["temporal_iou"],
            ),
        }
    return {"iou_threshold": args.iou, "by_clip": clips}

if __name__ == "__main__":
    run("YodaWatch error_analysis", analyze)
