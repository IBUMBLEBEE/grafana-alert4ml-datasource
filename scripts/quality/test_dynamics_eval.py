import unittest

from dynamics_eval import (aggregate, check_breakout, check_event_quality, check_stack_quality,
                           clean_history, common_points, evaluate, unpack, workload)


class DynamicsTests(unittest.TestCase):
    def test_unavailable_positives_are_only_in_full_denominator(self):
        signals = [None, 1, 0, None]
        labels = [1, 1, 0, 1]
        row = evaluate(signals, labels, [0, 60_000, 120_000, 180_000], 60_000)
        total = aggregate("nab", "micro", [row])
        self.assertEqual(total["unscored_positive"], 2)
        self.assertEqual(total["coverage"], .5)
        self.assertEqual(total["recall"], 1.)
        self.assertEqual(total["recall_all"], .333333)
        self.assertEqual(total["event_recall"], .5)
        self.assertEqual(total["new_hits"], 0)
        self.assertEqual(total["p95_minutes"], 2)

    def test_new_alert_requires_transition_without_a_gap(self):
        row = evaluate([1, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1], [0, 1, 2, 4, 5, 6], 1)
        self.assertEqual(row["hits"], 3)
        self.assertEqual(row["new_hits"], 1)

    def test_common_mask_preserves_positions_and_requires_alignment(self):
        self.assertEqual(common_points([[0, None, 1], [0, 1, None]]), [True, False, False])
        with self.assertRaises(ValueError):
            common_points([[1], [1, 0]])

    def test_missing_band_is_not_zero_width(self):
        inputs = dict(first=1, times=[0, 1, 2])
        block = dict(pos=1, s=[None, 0], pred=[None, 2], lo=[None, 2], hi=[None, 2])
        self.assertEqual(unpack(inputs, [block]), ([None, 0], 1))
        for blocks in ([], [dict(block, pos=0)], [dict(block, hi=[])], [block, block]):
            with self.assertRaises(ValueError):
                unpack(inputs, blocks)

    def test_stack_rejects_extra_false_alarms_and_abstentions(self):
        daily = dict(config="daily-7d-2sd", source="micro", group="nab_clean", reviewed=100,
                     valid=100, unscored_positive=0, fpr=.05, false_starts=3)
        current = dict(daily, config="stack-median-7d-2sd", fpr=.02, false_starts=1)
        check_stack_quality([daily, current])
        for change in (dict(valid=99), dict(fpr=.06), dict(false_starts=4)):
            with self.assertRaises(ValueError):
                check_stack_quality([daily, dict(current, **change)])

    def test_event_handling_cannot_trade_one_real_series_for_another(self):
        reference = dict(config="stack-calibrated", group="nab", source="A", valid=100,
                         fp=5, false_starts=3, hits=2, new_hits=2)
        candidate = dict(reference, config="stack-events", fp=4, false_starts=2)
        rows = [reference, candidate, dict(reference, source="B")]
        check_event_quality([*rows, dict(candidate, source="B")])
        for change in (dict(fp=6), dict(false_starts=4), dict(valid=99), dict(hits=1), dict(new_hits=1)):
            with self.assertRaises(ValueError):
                check_event_quality([*rows, dict(candidate, source="B", **change)])

    def test_breakout_may_only_add_labeled_true_positives(self):
        before = [None, 0, 0, 1]
        labels = [0, 0, 1, 1]
        check_breakout("test", labels, before, [None, 0, 1, 1])
        for after in ([None, 1, 1, 1], [None, 0, 1, 0], [0, 0, 1, 1], [None, None, 1, 1], [None]):
            with self.assertRaises(ValueError):
                check_breakout("test", labels, before, after)

    def test_clean_control_and_performance_windows(self):
        self.assertEqual(sorted(len(y) for _, _, _, y in clean_history()), [1008, 6048])
        case = workload(60, 7)
        self.assertEqual(case["first"], 10_080)
        self.assertEqual(len(case["values"]), 11_520)
        self.assertEqual(case["times"][case["first"]] % 86_400_000, 0)
