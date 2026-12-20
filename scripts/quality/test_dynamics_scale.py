import unittest

from dynamics_scale import DAY, REDUCE, WORKER, paired, regression


class ScaleGateTests(unittest.TestCase):
    def test_rejects_each_regression_independently(self):
        base = dict(new_fp=0, false_starts=3, false_runs=1, lost=0, later=0)
        self.assertFalse(regression(base, base))
        for key in base:
            self.assertTrue(regression(base, {**base, key: base[key]+1}), key)


@unittest.skipUnless(WORKER.is_file(), "build the dynamics_eval release example for engine replay")
class ScaleReplayTests(unittest.TestCase):
    def test_four_spikes_do_not_turn_flat_recovery_into_reverse_spikes(self):
        step = DAY//24
        first = 7*24
        for sign in (-1, 1):
            values = [10.]*(first+9*24)
            for day in range(4):
                values[first+day*24] += sign*12
            inputs = dict(times=list(range(0, len(values)*step, step)), values=values,
                          first=first, step_ms=step)
            for stack in ({}, REDUCE):
                original, fixed, changes = paired(None, WORKER, inputs, stack)
                self.assertEqual(changes, [48, 72])
                self.assertEqual(fixed[48:96:24], [1, 1])
                self.assertEqual(fixed[96:], original[96:])

    def test_missing_adjacent_evidence_disables_limit(self):
        step = DAY//24
        times = list(range(0, 8*DAY, step))
        values = [10.]*len(times)
        for day in (5, 6, 7):
            values[day*24] = 22.
        del times[6*24-1]
        del values[6*24-1]
        inputs = dict(times=times, values=values, first=7*24-1, step_ms=step)
        original, fixed, changes = paired(None, WORKER, inputs, {})
        self.assertEqual(original[0], 0)
        self.assertEqual(fixed, original)
        self.assertFalse(changes)
