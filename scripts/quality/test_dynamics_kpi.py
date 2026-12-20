import unittest
from unittest.mock import patch

from dynamics_kpi import DAY, distance, five_minutes, gate, historical_precision, measure, spans, summarize


class KpiReplayTests(unittest.TestCase):
    def test_historical_screen_never_passes_test_values_or_labels_to_worker(self):
        times = [i*DAY//2 for i in range(48)]
        inputs = dict(times=times, values=list(range(46))+[999, 999], first=46, step_ms=DAY//2)
        with patch("dynamics_kpi.decisions", return_value=([1]*20+[0]*8, [])) as call:
            result = historical_precision(None, inputs, [0]*18 + [1]*10 + [0]*18)
        self.assertEqual(result["passes"], 1)
        self.assertEqual(call.call_args.args[1], dict(times=times[:46], values=list(range(46)),
                                                     first=18, step_ms=DAY//2))

    def test_confirmation_never_backdates_and_restarts_after_gaps(self):
        times = [0, 10, 20, 30, 50, 60, 70, 80]
        raw = [1, 1, 1, 1, 1, None, 1, 1]
        d = [-1.5, 1.2, 1.5, -1.2, -1.4, None, -1.2, -1.4]
        self.assertEqual(gate(raw, d, times, 10, "pair"), [0, 0, 1, 1, 0, None, 0, 1])
        for method in ("pair", "support", "extreme"):
            flags = gate(raw, d, times, 10, method)
            for end in range(1, len(times)):
                self.assertEqual(flags[:end], gate(raw[:end], d[:end], times[:end], 10, method))

    def test_strong_and_supported_breaches(self):
        raw = [0, 1, 0, 1, 0, 1]
        d = [-.7, -1.4, .7, -1.2, 0, 2.]
        self.assertEqual(gate(raw, d, range(6), 1, "support"), [0, 1, 0, 0, 0, 1])
        self.assertEqual(gate(raw, d, range(6), 1, "extreme"), [0, 0, 0, 0, 0, 1])
        self.assertEqual(distance(4, 10, 7, 14), -2.)
        self.assertEqual(distance(11, 10, 10, 10), float("inf"))
        self.assertIsNone(distance(2, None, None, None))

    def test_missing_observations_split_events_and_do_not_inflate_recall(self):
        times = [0, 60000, 180000, 240000, 300000, 360000]
        truth = [1, 1, 1, 0, 0, 1]
        self.assertEqual(list(spans(truth, times, 60000)), [(0, 2), (2, 3), (5, 6)])
        row = measure([0, 1, None, 1, 0, 0], truth, times, 60000, [1, 1, None, 1, 0, 1])
        totals = summarize("case", "pair", [row])
        self.assertEqual((row["lost"], row["later"], row["false_runs"]), (1, 1, 1))
        self.assertEqual(totals["recall_all"], .25)
        self.assertEqual(totals["p95_minutes"], 1.)
        self.assertEqual(totals["fpr"], .5)

    def test_partial_and_boundary_buckets_are_excluded_from_paired_comparison(self):
        minutes = [i for i in range(25) if i != 11]
        inputs = dict(times=[i*60000 for i in minutes], values=minutes, first=7, step_ms=60000)
        labels = [int(i == 16) for i in minutes[7:]]
        flags = [None if i == 22 else int(i == 15) for i in minutes[7:]]
        coarse, truth, raw = five_minutes(inputs, labels, flags)
        self.assertEqual(coarse, dict(times=[0, 900000, 1200000], values=[2., 17., 22.], first=1, step_ms=300000))
        self.assertEqual(truth, [1, 0])
        self.assertEqual(raw, [1, None])
