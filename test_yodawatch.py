import unittest
from yodawatch import build_timeline


def observed(behavior, **fields):
    # Make a small event that each test can adjust.
    event = {
        "behavior": behavior,
        "start_seconds": 1,
        "end_seconds": 4,
        "visible_evidence": "Example visual cue"
    }
    event.update(fields)
    return event


class TimelineTest(unittest.TestCase):
    def test_action_depends_on_evidence_and_target(self):
        events = [
            observed("chewing", chewing_target="toys"),
            observed("chewing", chewing_target="household objects"),
            observed("suspected vomiting"),
            observed("suspected vomiting", uncertainty_reason="mouth occluded"),
            observed("chewing", chewing_target="unknown targets"),
        ]
        result = build_timeline("case-1", {"events": events})
        actions = []
        for event in result["events"]:
            actions.append(event["baseline_action"])
        self.assertEqual(
            actions,
            ["record_only", "alert_candidate", "alert_candidate", "review", "review"]
        )

    def test_no_detection_is_valid_but_a_reversed_interval_is_not(self):
        self.assertEqual(build_timeline("rest", {"events": []})["events"], [])
        with self.assertRaisesRegex(ValueError, "time interval"):
            build_timeline("bad", {"events": [observed("chewing", end_seconds=0)]})


if __name__ == "__main__":
    unittest.main()
