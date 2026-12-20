import math
import unittest

from dynamics_history import DAY, HOUR, REDUCE, WORKER, Result, clipped, combine, plan, predict, score
from dynamics_kpi import decisions


def result(flags, center=10.):
    return Result(flags, [center]*len(flags), [center-1]*len(flags), [center+1]*len(flags))


class HistoryTests(unittest.TestCase):
    def test_clip_changes_only_historical_copy(self):
        values = [1., 50., 8., 10., 60.]
        training = clipped(values, 1, result([1, 1, 0, None]))
        self.assertEqual(training, [1., 11., 9., 10., 60.])
        self.assertEqual(values, [1., 50., 8., 10., 60.])

    def test_daily_snapshot_uses_only_completed_evidence_and_expires(self):
        times = list(range(0, 23*DAY, HOUR))
        flags = [0]*len(times)
        flags[168:171] = [1]*3
        values = [15. if f else 10. for f in flags]
        for hold in (7, 14):
            self.assertEqual(plan(times, values, HOUR, 0, result(flags), hold),
                             {7+d: (d, 1) for d in range(1, hold+1)})
        values[169] = 5.
        self.assertEqual(plan(times, values, HOUR, 0, result(flags), 7), {})
        values[169] = 15.
        self.assertEqual(plan(times[7:], values[7:], HOUR, 0, result(flags[7:]), 7), {})

    def test_duplicate_and_missing_slots_do_not_count_as_continuity(self):
        times = list(range(0, 7*DAY, HOUR)) + [7*DAY, 7*DAY+1, 7*DAY+2, 7*DAY+HOUR, 7*DAY+3*HOUR, 8*DAY]
        flags = [1]*5+[0]
        self.assertEqual(plan(times, [15.]*len(times), HOUR, 168, result(flags), 7), {})

    def test_suppression_is_directional_and_needs_prior_clean_slots(self):
        times = [0, 1, HOUR, 2*HOUR, 3*HOUR, 5*HOUR, 6*HOUR]
        raw = result([1]*6+[None], 20.)
        frozen = result([0]*5+[None, 0])
        full, filters, unavailable = combine(times, [10.]*7, HOUR, raw, frozen, {0: (1, 1)})
        self.assertEqual(unavailable, [5])
        self.assertEqual(full.flags, [0]*5+[1, None])
        self.assertEqual(filters["recovery"], [0]*5+[1, None])
        self.assertEqual(filters["confirmed"], [1, 1, 1, 1, 0, 1, None])
        _, opposite, _ = combine(times, [10.]*7, HOUR, raw, frozen, {0: (1, -1)})
        self.assertEqual(opposite["recovery"], raw.flags)
        self.assertEqual(raw.flags, [1]*6+[None])

    def test_overlapping_bands_do_not_pass_strict_check(self):
        times = list(range(0, 5*HOUR, HOUR))
        raw, frozen = result([1]*5, 11.5), result([0]*5)
        _, filters, _ = combine(times, [10.]*5, HOUR, raw, frozen, {0: (1, 1)})
        self.assertEqual(filters["confirmed"], raw.flags)
        self.assertEqual(filters["recovery"], [0]*5)

    def test_onset_filter_only_withholds_a_prefix(self):
        times = list(range(0, 10*HOUR, HOUR))
        raw = result([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], 20.)
        frozen = result([0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
        _, filters, _ = combine(times, [10.]*10, HOUR, raw, frozen, {0: (1, 1)})
        self.assertEqual(filters["onset"], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(filters["confirmed"][-1], 0)


@unittest.skipUnless(WORKER.is_file(), "build the dynamics_eval release example for engine replay")
class HistoryReplayTests(unittest.TestCase):
    def test_limit_preserves_the_other_tail_and_catches_the_third_and_fourth_spike(self):
        times = list(range(0, 8*DAY, HOUR))
        first = 7*24
        for sign in (-1, 1):
            side, opposite = ("hi", "lo") if sign > 0 else ("lo", "hi")
            for count in (1, 2, 3):
                values = [10.]*len(times)
                for k in range(count+1):
                    values[first-24*k] += sign*12
                data = dict(times=times, values=values, first=first, step_ms=HOUR)
                old, original = decisions(WORKER, data, {})
                flags, blocks = decisions(WORKER, data, {"limitRepeatedSpikes": True})
                width = 24*math.sqrt(count*8/42)
                self.assertAlmostEqual(original[0][side][0], 10 + sign*width)
                self.assertEqual(old[0], int(count == 1))
                self.assertEqual(blocks[0]["pred"], original[0]["pred"])
                self.assertEqual(blocks[0][opposite], original[0][opposite])
                self.assertEqual(blocks[0][side][1:], original[0][side][1:])
                # One transition out of 6*24 seasonal pairs.
                radius = width if count == 1 else 12 - 12*math.sqrt(math.pi/2)/144
                self.assertAlmostEqual(blocks[0][side][0], 10 + sign*radius)
                self.assertEqual(flags, [1] + [0]*23)
                values[first] = blocks[0][side][0]
                boundary, other = decisions(WORKER, data, {"limitRepeatedSpikes": True})
                self.assertEqual(other[0][side], blocks[0][side])
                self.assertEqual(boundary[0], 0)

    def test_training_does_not_override_scored_values_and_freeze_preserves_phase(self):
        times = list(range(0, 10*DAY, HOUR))
        values = [float(i%24) for i in range(len(times))]
        first = 9*24
        values[7*24:] = [x+20 for x in values[7*24:]]
        inputs = dict(times=times, values=values, step_ms=HOUR, first=first)
        frozen = score(WORKER, dict(inputs, freeze_days={9*DAY: 2}))
        self.assertEqual(frozen.center, list(range(24)))
        training = [float(i%24) for i in range(len(times))]
        clipped_result = score(WORKER, dict(inputs, training_values=training))
        self.assertEqual(clipped_result, frozen)
        self.assertEqual(frozen.flags, [1]*24)

    def test_zoom_and_future_prefix_equivalence(self):
        step = 5*60000
        n = DAY//step
        times = [i*step+13 for i in range(35*n)]
        values = [10.+(i%12)/10 + (20. if 21*n <= i < 30*n else 0.) for i in range(len(times))]
        data = dict(times=times, values=values, step_ms=step, first=16*n)
        models, filters, _ = predict(WORKER, data)
        self.assertEqual(models["reduce"].flags, decisions(WORKER, data, REDUCE)[0])
        a, b = 30*n+27, 32*n+11
        self.assertNotEqual(filters["confirmed14"], models["reduce"].flags)
        zoom, filtered, _ = predict(WORKER, dict(data, times=times[:b], values=values[:b], first=a))
        for mode, fitted in zoom.items():
            for column in ("flags", "center", "lo", "hi"):
                self.assertEqual(getattr(fitted, column), getattr(models[mode], column)[a-16*n:b-16*n])
        for mode, flags in filtered.items():
            self.assertEqual(flags, filters[mode][a-16*n:b-16*n])
