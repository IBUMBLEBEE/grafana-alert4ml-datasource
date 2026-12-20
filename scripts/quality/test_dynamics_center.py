import statistics
import unittest

from dynamics_center import DAY, aligned, hourly_metrics, metrics


class CenterTests(unittest.TestCase):
    def test_only_exact_earlier_slots_contribute(self):
        data = dict(times=[0, 1, DAY, DAY + 1, 2 * DAY + 1, 3 * DAY, 3 * DAY + 1],
                    values=[1, 2, 3, 4, 6, 100, 200], first=5)
        self.assertEqual(list(aligned(data, 1, 2, statistics.mean)), [3, 5])
        self.assertEqual(list(aligned(data, 7, 7, statistics.mean)), [None, None])

    def test_hour_mean_can_mask_phase_error(self):
        times = [0, 1_800_000, 3_600_000]
        actual, pred = [10, 30, 50], [20, 20, None]
        self.assertEqual(metrics(actual, pred)["wape"], .5)
        self.assertEqual(hourly_metrics(times, actual, pred, 1_800_000),
                         dict(hours=1, valid_hours=1, hourly_wape=0))

    def test_missing_is_not_zero(self):
        self.assertIsNone(metrics([2, 3], [None, None])["mae"])
        self.assertIsNone(metrics([0], [5])["wape"])
        self.assertEqual(metrics([1, 2], [None, 0])["coverage"], .5)
        with self.assertRaises(ValueError):
            metrics([1], [])
