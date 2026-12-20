import unittest

from dynamics_level import DAY, REDUCE, WORKER, paired, predictions


@unittest.skipUnless(WORKER.is_file(), "build the dynamics_eval release example for engine replay")
class LevelReplayTests(unittest.TestCase):
    def setUp(self):
        self.n = DAY//300000
        n = self.n
        values = [10.]*(16*n) + [22.]*(9*n) + [10.]*(16*n)
        self.data = dict(times=list(range(0, len(values)*300000, 300000)),
                         values=values, first=16*n, step_ms=300000)

    def test_recovery_uses_only_previous_observations_and_has_no_reverse_hold(self):
        n = self.n
        for config in ({}, REDUCE):
            raw, base, flags, fixed = paired(WORKER, self.data, config, "high")
            self.assertEqual(flags[:n], raw[:n])
            self.assertEqual(flags[n:9*n], [1]*(8*n))
            self.assertEqual(fixed[8]["pred"], [10.]*n)
            self.assertEqual(flags[9*n:], [0]*(16*n))
            self.assertEqual(fixed[9]["pred"], [10.]*n)
            # Six consecutive returns end the 12-vote majority. The upper
            # bound is rolling again, while the lower side covers recovery.
            self.assertEqual(fixed[9]["hi"][:6], [16.]*6)
            self.assertEqual(fixed[9]["hi"][6:], base[9]["hi"][6:])
            self.assertEqual(fixed[9]["lo"], [4.]*n)
            self.assertEqual(fixed[-1], base[-1] | {"history": fixed[-1]["history"]})
            self.assertEqual(predictions(WORKER, self.data, config, "low")[0], raw)

    def test_zoom_replays_hidden_prefix_and_truncating_future_does_not_change_bounds(self):
        n = self.n
        data = self.data
        _, full = predictions(WORKER, data, REDUCE, "high")
        a, b = 25*n + 3, 25*n + 17
        zoom = dict(data, times=data["times"][:b], values=data["values"][:b], first=a)
        _, blocks = predictions(WORKER, zoom, REDUCE, "high")
        for col in ("pred", "lo", "hi", "s"):
            self.assertEqual(blocks[0][col], full[9][col][3:17])

    def test_gap_breaks_the_hour_of_support_and_keeps_the_original_grid(self):
        n = self.n
        data = self.data
        gap = 24*n + 4
        sparse = dict(data, first=gap)
        for k in ("times", "values"):
            sparse[k] = data[k][:gap]+data[k][gap+1:]
        _, base, _, fixed = paired(WORKER, sparse, REDUCE, "high")
        self.assertEqual(fixed[0]["pred"][:12], base[0]["pred"][:12])
        self.assertEqual(fixed[0]["pred"][12], 10.)

    def test_long_shift_needs_ongoing_evidence_and_returns_without_reverse_alarms(self):
        n = self.n
        for direction, value in (("high", 22.), ("low", -2.)):
            values = [10.]*(16*n) + [value]*(16*n) + [10.]*(9*n)
            raw, _, flags, fixed = paired(WORKER, dict(self.data, values=values), REDUCE, direction)
            self.assertEqual(fixed[15]["pred"], [10.]*n)
            self.assertEqual(flags[:16*n], [1]*(16*n))
            self.assertEqual(flags[16*n:], [0]*(9*n))
            self.assertGreater(sum(raw[16*n:]), 0)
            # A full normal day between two shorter shifts invalidates renewal.
            values[22*n:23*n] = [10.]*n
            _, blocks = predictions(WORKER, dict(self.data, values=values), REDUCE, direction)
            self.assertEqual(blocks[15]["pred"], [value]*n)

    def test_longer_requested_history_extends_replay_across_zoom(self):
        n = self.n
        values = [10.]*(16*n) + [22.]*(60*n) + [10.]*(8*n)
        data = dict(self.data, times=list(range(0, len(values)*300000, 300000)), values=values)
        _, limited = predictions(WORKER, data, REDUCE, "high")
        self.assertEqual(limited[59]["pred"][0], 22.)
        flags, full = predictions(WORKER, data, REDUCE, "high", 90)
        self.assertEqual(flags, [1]*(60*n)+[0]*(8*n))
        zoom = dict(data, first=75*n+36)
        _, cut = predictions(WORKER, zoom, REDUCE, "high", 90)
        for col in ("s", "pred", "lo", "hi"):
            self.assertEqual(cut[0][col], full[59][col][36:])
            self.assertEqual(cut[1][col], full[60][col])

    def test_reverse_fault_still_breaches_the_recovery_band(self):
        n = self.n
        values = self.data["values"].copy()
        values[25*n+10] = -2.
        flags, blocks = predictions(WORKER, dict(self.data, values=values), REDUCE, "high")
        self.assertEqual(flags[9*n:9*n+15], [0]*10+[1]+[0]*4)
        self.assertEqual(blocks[9]["lo"][10], 4.)

    def test_intraday_confirmation_at_24h_replays_from_hidden_prefix(self):
        n = self.n
        first = 16*n + 97
        at = first+n
        for direction, value in (("high", 22.), ("low", -2.)):
            values = [10.]*first + [value]*(3*n)
            data = dict(self.data, times=self.data["times"][:len(values)], values=values, first=first)
            raw, _, flags, blocks = paired(WORKER, data, REDUCE, direction)
            self.assertEqual(flags[:n], raw[:n])
            self.assertEqual(flags[n:], [1]*(2*n))
            self.assertEqual(blocks[1]["lo"][97], 4.)
            self.assertEqual(blocks[1]["hi"][97], 16.)
            for start in (at-1, at, at+1):
                end = at+7
                zoom = dict(data, first=start, times=data["times"][:end], values=values[:end])
                _, cut = predictions(WORKER, zoom, REDUCE, direction)
                for col in ("pred", "lo", "hi", "s"):
                    self.assertEqual(cut[0][col], blocks[1][col][start-17*n:104])
            # A gap in the first day must prevent the accelerated check.
            sparse = dict(data, first=first)
            for k in ("times", "values"):
                sparse[k] = data[k][:at-20]+data[k][at-19:]
            _, base, _, fixed = paired(WORKER, sparse, REDUCE, direction)
            self.assertEqual(fixed[1]["hi"], base[1]["hi"])
            self.assertEqual(fixed[1]["lo"], base[1]["lo"])

    def test_scattered_pair_gaps_need_two_days_and_replay_across_zoom(self):
        n = self.n
        # 95.8% of each day is present, but only 91.7% of consecutive
        # days can be paired. No phase loses more than one weekly sample.
        gaps = {day*n+j for day in range(16) for j in range(8+day%7, n, 24)}
        def series(values, missing):
            return dict(times=[t for i, t in enumerate(self.data["times"]) if i not in missing],
                        values=[x for i, x in enumerate(values) if i not in missing],
                        first=16*n-len(gaps), step_ms=300000)

        for direction, value in (("high", 22.), ("low", -2.)):
            values = [10.]*(16*n)+[value]*(9*n)+[10.]*(16*n)
            data = series(values, gaps)
            raw, base, flags, fixed = paired(WORKER, data, REDUCE, direction)
            self.assertEqual(flags[:2*n], raw[:2*n])
            self.assertEqual(flags[2*n:9*n], [1]*(7*n))
            self.assertEqual(fixed[6]["pred"], [10.]*n)
            self.assertEqual(fixed[9]["pred"][1:], base[9]["pred"][1:])
            cut = data["first"]+6*n+10
            zoom = dict(data, first=cut, times=data["times"][:cut+18], values=data["values"][:cut+18])
            _, blocks = predictions(WORKER, zoom, REDUCE, direction)
            for col in ("pred", "lo", "hi", "s"):
                self.assertEqual(blocks[0][col], fixed[6][col][10:28])

            # A contiguous hour without data invalidates the sparse path
            # immediately and when rebuilding it on the following day.
            sparse = series(values, gaps | set(range(22*n+20, 22*n+32)))
            _, original, _, stopped = paired(WORKER, sparse, REDUCE, direction)
            self.assertEqual(stopped[6]["pred"][20:], original[6]["pred"][20:])
            self.assertEqual(stopped[7]["pred"], original[7]["pred"])

            values[17*n:18*n] = [10.]*n
            raw, _, flags, _ = paired(WORKER, series(values, gaps), REDUCE, direction)
            self.assertEqual(flags, raw)

    def test_a_full_recovery_day_prevents_rearming_on_a_short_run(self):
        n = self.n
        values = self.data["values"].copy()
        values[26*n:26*n+24] = [22.]*24
        _, base, flags, fixed = paired(WORKER, dict(self.data, values=values), REDUCE, "high")
        self.assertEqual(flags[10*n:10*n+24], [0]*24)
        self.assertEqual(fixed[10]["hi"][:24], base[10]["hi"][:24])
