import unittest
from unittest.mock import patch

from dynamics_select import ALL, DAY, HOUR, choose, guarded_shift, predict, selection, tails, trend_offset, widened


class ModelSelectionTest(unittest.TestCase):
    def test_residual_review_blocks_unsupported_suppression(self):
        # Identical upper breaches after a clean hour. Only the middle one
        # lies inside the selected candidate's observed error distribution.
        inputs = dict(times=[i*HOUR for i in range(6)], values=[0, 4.5]*3, first=1, step_ms=HOUR)
        blocks = [dict(pred=[0.]*6, lo=[-4.]*6, hi=[4.]*6)]
        bands = [None, None, None, (-3., 3.), None, (-1., 1.)]
        stream = [(0, "stack", "level", band, {"stack": 0., "level": 2.}) for band in bands]
        with patch("dynamics_select.decisions", return_value=([0, 1]*3, blocks)), \
                patch("dynamics_select.selection", return_value=stream):
            results, _ = predict(None, inputs)
        self.assertEqual(results["guarded"][0], [0, 0, 0, 0, 0])
        self.assertEqual(results["calibrated"][0], [1, 0, 0, 0, 1])

    def test_signed_quantiles_are_specific_to_the_selected_model(self):
        records = [{"level": list(range(-100, 100)), "weekly": [900]*199}]
        self.assertEqual(tails(records, "level"), (-99, 97))
        self.assertIsNone(tails(records, "weekly"))
        self.assertIsNone(tails(records, "stack"))

    def test_nab_windows_and_kpi_events_have_different_gap_semantics(self):
        from dynamics_kpi import measure
        from metrics import runs
        flags, truth, times = [1, 0], [1, 1], [0, 3*HOUR]
        self.assertEqual(measure(flags, truth, times, HOUR, flags)["events"], 2)
        window = measure(flags, truth, times, HOUR, flags, event_ranges=runs(truth))
        self.assertEqual((window["events"], window["hits"]), (1, 1))

    def test_slope_uses_completed_levels_and_tolerates_one_outlier(self):
        self.assertEqual(trend_offset([10, 12, 14, 16, 18, 20, 22]), 8)
        self.assertEqual(trend_offset([10, 12, 14, 16, 18, 200, 22]), 8)
        self.assertEqual(trend_offset([3, 2, 1, 0, -1, -2, -3]), -4)
        self.assertIsNone(trend_offset([1, 2, 3, None, 5, 6, 7]))

    def test_minimum_history_and_margin(self):
        self.assertEqual(choose([{"level": (0., 1.)}]*4, ALL), "stack")
        self.assertEqual(choose([{"level": (.95, 1.)}]*7, ALL), "stack")
        self.assertEqual(choose([{"level": (0., 1.)}]*5 + [{}, {}], ALL), "level")
        self.assertEqual(choose([{"level": (0., 0.)}]*7, ALL), "stack")
        self.assertEqual(choose([{"level": (9., 10.)}]*7, ALL), "level")

    def test_guard_sees_only_completed_slots_and_checks_the_entire_hour(self):
        step = HOUR//2
        times = [0, step, 2*step, 2*step+13, 3*step, 4*step, 5*step, 6*step, 7*step, 9*step]
        flags = [0, 0, 1, 0, 0, 0, None, 0, 0, 1]
        limits = list(guarded_shift(times, flags, [10]*10, [6]*10, [18]*10, step))
        self.assertEqual([i for i, v in enumerate(limits) if v != (0., 0.)], [2, 3, 6])
        self.assertEqual(limits[2], (-1., 2.))

    def test_same_slot_updates_once_and_gap_clears_level(self):
        t = [0, 5, 10, HOUR, 2*HOUR, 4*HOUR]
        stream = list(selection(t, [10, 11, 12, 13, 14, 15], [10]*6, HOUR))
        self.assertNotIn("level", stream[2][-1])
        self.assertEqual(stream[3][-1]["level"], 12)
        self.assertEqual(stream[3][-1]["adjusted"], 12)
        self.assertNotIn("level", stream[-1][-1])

    def test_no_current_or_future_data_in_predictions(self):
        t = list(range(0, 22*DAY, HOUR))
        x = [100 + i//24 + i%24 for i in range(len(t))]
        centers = [value - 4 for value in x]
        original = list(selection(t, x, centers, HOUR))
        self.assertEqual(original[-1][1], "trend")
        for i in (0, 24, 14*24, 20*24+11, len(t)-1):
            changed = x[:i] + [999.]*(len(t)-i)
            self.assertEqual(list(selection(t, changed, centers, HOUR))[:i+1], original[:i+1])

    def test_utc_day_replay_is_independent_of_visible_range(self):
        t = list(range(0, 33*DAY, HOUR))
        x = [100 + (i//24)%7 + i%24 for i in range(len(t))]
        centers = [100.]*len(t)
        full = list(selection(t, x, centers, HOUR))
        start = 10*24
        zoom = list(selection(t[start:], x[start:], centers[start:], HOUR))
        self.assertEqual(full[31*24+5:], zoom[21*24+5:])
        self.assertEqual(full[-1][1], "weekly")

    def test_envelope_keeps_null_and_never_creates_alarms(self):
        for delta in (-100, -1, 0, 1, 100):
            self.assertIsNone(widened(None, 1, None, None, delta))
            for x in range(-10, 11):
                flag = int(abs(x) > 3)
                result = widened(flag, x, -3, 3, delta)
                self.assertEqual(result, int(x < min(-3, -3+delta) or x > max(3, 3+delta)))
                self.assertLessEqual(result, flag)
