import tempfile
import unittest
from pathlib import Path

from evaluate import BIN, checks, evaluate, features, feedback, rank
from metrics import labeled, paired


class QualityTests(unittest.TestCase):
    def test_unavailable_unreviewed_and_censored(self):
        result = labeled([1, 1, None, 0, 1, 1, None, 0, 1], [None, 0, 1, 1, 1, 0, 0, 0, 1], 5)
        self.assertEqual((result["valid"], result["reviewed"]), (6, 8))
        self.assertEqual((result["tp"], result["fn"], result["fp"]), (2, 1, 2))
        self.assertEqual(result["false_starts"], 0)
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["mttd_min"], 10)
        self.assertIsNone(result["recovery_min"])

    def test_runs_and_coverage(self):
        r = labeled([1, 1, 0, 1, 1, 1, 0], [0, 0, 0, 0, 1, 0, 0], 5)
        self.assertEqual(r["false_starts"], 2)
        self.assertEqual(r["recovery_min"], 10)
        self.assertEqual(labeled([None], [1], 5)["event_recall"], 0)
        self.assertIsNone(labeled([None], [1], 5)["recall"])
        with self.assertRaises(ValueError):
            labeled([1], [], 5)

    def test_false_positive_rate_uses_only_valid_normal_labels(self):
        row = labeled([1, 1, 0, None, 1], [0, 1, 0, 0, None], 5)
        self.assertEqual(row["false_positive_rate"], 0.5)
        self.assertIsNone(labeled([1], [1], 5)["false_positive_rate"])

    def test_duration_crosses_hours_and_stops_at_missing_points(self):
        event = {"kind": "flat", "start": 1, "end": 2, "signals": [0] * 12}
        rows = [
            {"control": [0] * 10 + [1, 1], "events": [event]},
            {"control": [1, None, 1, 1, 0, 1] + [0] * 6, "events": [event]},
        ]
        (result,) = paired(rows)
        self.assertEqual((result["episodes"], result["two_plus"], result["three_plus"]), (3, 2, 1))

    def test_forecast_gate_rejects_extra_false_or_sustained_alerts(self):
        row = dict(source="zanbil", metric="requests", config="forecast-adaptive", kind="flat", split="all",
                   control_coverage=1, event_coverage=1, events=89, hits=89, alert_points=140, two_plus=28, three_plus=10)
        labels = dict(source="nab-nyc-taxi", metric="count", config="forecast-adaptive", events=1, hits=1,
                      valid=607, false_starts=0, mttd_min=30, tp=21, fp=1)
        errors = checks([row], [labels])
        for field in ["two_plus=28", "three_plus=10", "fp=1"]:
            self.assertTrue(any(field in error for error in errors))

    def test_paired_only_counts_new_evidence(self):
        events = [
            {"kind": "burst", "start": 1, "end": 3, "signals": [0, 1, 1, 0]},
            {"kind": "missing", "start": 1, "end": 3, "signals": [0, None, None, None]},
        ]
        (result,) = paired(
            [{"control": [0, 1, 1, 0], "events": events}, {"control": [0, 1, 0, 0], "events": events}]
        )
        self.assertEqual((result["raw_hits"], result["hits"], result["events"]), (2, 1, 2))
        self.assertEqual((result["mttd_min"], result["recovery_min"]), (10, 5))

    def test_budget_and_incomplete_data(self):
        def row(rate, hours, coverage=1):
            return [
                {
                    "alert_hours": hours,
                    "detection_rate": rate,
                    "first_bin": 1,
                    "control_coverage": coverage,
                    "event_coverage": 1,
                }
            ]

        candidates = {
            "old": row(0.3, 2),
            "better": row(0.6, 2),
            "noisy": row(0.9, 3),
            "gaps": row(1, 0, 0.9),
        }
        self.assertEqual(rank(candidates, "old"), "better")
        with self.assertRaises(ValueError):
            rank({"old": row(1, 0, 0.1)}, "old")

    def test_holdout_has_no_vote_and_manual_labels_are_optional(self):
        start = 1432083600000

        def sample(name, i, hit):
            return {
                "source": "elastic-apache",
                "metric": "requests",
                "config": name,
                "start": start + i * 12 * BIN,
                "control": [0] * 12,
                "events": [{"kind": "burst", "start": 2, "end": 3, "signals": [0, 0, hit] + [0] * 9}],
            }

        trials = [sample("legacy-24h-99", i, int(i == 2)) for i in range(3)]
        trials.extend(sample("new", i, int(i != 2)) for i in range(3))
        _, manual, choices, profiles = evaluate(trials, {("elastic-apache", "requests", start): 1})
        self.assertEqual(profiles[0]["holdout_start_ms"], start + 24 * BIN)
        self.assertEqual((choices[1]["config"], choices[1]["hits"]), ("new", 0))
        self.assertEqual([r["reviewed"] for r in manual], [1, 1])
        with self.assertRaises(ValueError):
            evaluate(trials, {("elastic-apache", "requests", start - BIN): 1})

    def test_feedback_can_match_only_the_forecast_window(self):
        start = 1548201600000
        row = dict(source="zanbil", metric="requests", config="forecast-adaptive",
                   start=start, control=[1] + [0] * 11, events=[])
        _, labels, _, _ = evaluate([row], {("zanbil", "requests", start): 1})
        self.assertEqual([(r["config"], r["tp"]) for r in labels], [("forecast-adaptive", 1)])
        with self.assertRaisesRegex(ValueError, "outside evaluated hours"):
            evaluate([row], {("zanbil", "requests", start - BIN): 1})

    def test_reject_duplicate_reviews(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "labels.csv"
            f.write_text("source,metric,timestamp_ms,is_anomaly\n" + "zanbil,requests,0,1\n" * 2)
            with self.assertRaises(ValueError):
                feedback(f)

    def test_regression_gate_rejects_lost_data_and_hits(self):
        row = {
            "source": "elastic-apache",
            "metric": "requests",
            "config": "sparse-24h-99",
            "kind": "plus100",
            "split": "all",
            "control_coverage": 1,
            "event_coverage": 0.5,
            "events": 58,
            "hits": 57,
            "alert_hours": 1,
            "alert_points": 1,
            "mttd_min": None,
        }
        errors = checks([row], [])
        for expected in [
            "Lost coverage",
            "Missing or duplicate",
            "hits=57",
            "alert_hours=1",
            "mttd_min=None",
        ]:
            self.assertTrue(any(expected in e for e in errors))

    def test_periodicity_requires_two_cycles(self):
        f = features(list(range(288)) * 2)
        self.assertEqual(f["daily_acf"], 1)
        self.assertIsNone(f["weekly_acf"])
        self.assertIsNone(features([0] * 600)["daily_acf"])
