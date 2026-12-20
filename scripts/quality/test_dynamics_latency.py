import unittest

from dynamics_latency import latency, reference_slices, summaries


class ReferenceLatencyTests(unittest.TestCase):
    def test_reference_clips_prewarm_and_splits_shared_window(self):
        times = [100, 200, 300, 400, 500]
        segments = list(reference_slices(times, [50, 150, 400, 600], [(0, 400), (500, 650)]))
        self.assertEqual(segments, [(150, 1, 3), (400, 3, 4)])
        flags = [1, None, 0, 1, 1]
        self.assertEqual(latency(flags, times, *segments[0], 100, False),
                         dict(valid=1, points=2, hit=0, onset_minutes=None, minutes=None, active_at_ref=0))
        self.assertEqual(latency(flags, times, *segments[1], 100, False),
                         dict(valid=1, points=1, hit=1, onset_minutes=0, minutes=0, active_at_ref=1))

    def test_elapsed_time_includes_gaps_and_ignores_early_alerts(self):
        result = latency([1, None, 0, 1], [0, 60_000, 120_000, 900_000], 60_000, 1, 4, 60_000, False)
        self.assertEqual(result, dict(valid=2, points=3, hit=1, onset_minutes=None, minutes=14, active_at_ref=0))

    def test_already_active_is_not_an_onset_and_missing_calls_stay_in_denominator(self):
        times = [2, 11, 21, 33]
        hit = latency([1, 1, 0, 1], times, 11, 1, 4, 10, True)
        self.assertEqual(hit["minutes"], 0)
        self.assertEqual(hit["onset_minutes"], 22 / 60000)
        miss = latency([None]*4, times, 11, 1, 4, 10, True)
        summary, = summaries([dict(matching="utc", config="reduce", **r) for r in (hit, miss)])
        self.assertEqual((summary["hits"], summary["references"], summary["unavailable"]), (1, 2, 1))
        self.assertEqual(summary["p95_minutes"], 0)

    def test_unknown_is_never_scored_as_normal(self):
        result = latency([None, None], [0, 1], 0, 0, 2, 1, False)
        self.assertEqual(result["valid"], 0)
        self.assertIsNone(result["minutes"])
        with self.assertRaises(ValueError):
            list(reference_slices([0, 1], [1], [(0, 0)]))
