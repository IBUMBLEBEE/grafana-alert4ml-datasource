import unittest

from dynamics_graphite import check_centers, compare, slots


class GraphiteReplayTests(unittest.TestCase):
    def test_last_row_per_interval_preserves_gaps_and_negative_times(self):
        inputs = dict(step_ms=10, times=[-11, -10, -1, 10, 19, 20])
        self.assertEqual(slots(inputs), {-20: 0, -10: 2, 10: 4, 20: 5})

    def test_common_and_added_false_positives_are_counted_separately(self):
        counts = compare("example", [0, 1, None, None, None, None],
                         [1, 0, 1, 1, 0, None], [0, 0, 0, 1, 0, 1])
        self.assertEqual(counts, dict(common=2, common_normal=2, old_fp=1, kept_set_fp=1,
                                      normal_to_fp=1, fp_to_normal=1, added=3, added_normal=2,
                                      added_fp=1, added_tp=1))
        with self.assertRaises(ValueError):
            compare("example", [0, None], [None, 0], [0, 0])

    def test_graphite_comparison_checks_missing_centers_and_length(self):
        check_centers("example", [None, 1.], [None, 1. + 1e-14])
        for changed in ([None], [None, 1.01], [None, None], [0, 1.]):
            with self.assertRaises(ValueError):
                check_centers("example", [None, 1.], changed)
