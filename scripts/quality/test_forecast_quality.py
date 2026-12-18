import unittest

from forecast_quality import failures, real_cases, score, summary, synthetic_cases


class ForecastQualityTests(unittest.TestCase):
    def test_paired_synthetic_sequences(self):
        cases = iter(synthetic_cases(1941))
        for hours in (6, 24, 168):
            _, name, clean, baseline = next(cases)
            _, other, rare, labels = next(cases)
            self.assertEqual(name, other)
            self.assertEqual(rare["periods"], f"{hours}h")
            start = rare["first"]
            self.assertEqual(clean["times"], rare["times"])
            self.assertEqual(clean["values"][:start], rare["values"][:start])
            self.assertEqual(len(labels), 28 * 96)
            self.assertEqual(sum(baseline), 0)
            self.assertEqual(sum(labels), 25)
            self.assertEqual(
                [a != b for a, b in zip(clean["values"][start:], rare["values"][start:])],
                labels,
            )

    def test_labels_remain_outside_worker_inputs(self):
        for _, _, inputs, labels in real_cases():
            self.assertEqual(set(inputs), {"values", "times", "first", "periods", "step_ms"})
            self.assertEqual(len(labels), len(inputs["values"]) - inputs["first"])

    def test_elapsed_delay_coverage_and_micro_aggregation(self):
        a = score([0, 1, 1, None], [1, 1, 0, 0], [0, 180000, 240000, 300000], 60000)
        b = score([0], [0], [0], 60000)
        total = summary("nab", "micro", [a, b])
        self.assertEqual(total["p95_minutes"], 4)
        for field in ("recall", "precision", "accuracy", "f1", "fpr"):
            self.assertEqual(total[field], .5)
        self.assertEqual(total["coverage"], .8)
        self.assertIn("incomplete coverage", list(failures(total)))

    def test_clean_has_no_positive_denominator(self):
        row = summary("clean", "micro", [score([0], [0], [0], 60000)])
        self.assertIsNone(row["recall"])
        self.assertIsNone(row["precision"])
        self.assertIsNone(row["f1"])
        self.assertEqual(list(failures(row)), [])
        self.assertTrue(list(failures(dict(row, group="rare"))))


class ForecastErrorTests(unittest.TestCase):
    def test_one_step_errors_use_only_the_training_grid(self):
        from forecast_errors import errors

        # Two adjacent training differences, 2 and 4. Exclude the gap, the
        # unscored midnight prefix and all test samples from the MASE scale.
        inputs = dict(first=5, step_ms=1000, times=[-5000, -4000, -2000, -1000, 0, 1000, 2000],
                      values=[1, 3, 40, 44, 1000, 10, 20])
        block = dict(pos=5, history=4, pred=[8, 24], s=[0, 1])
        row = errors(inputs, [block])
        self.assertEqual(row["scored"], 2)
        self.assertEqual(row["mae"], 3)
        self.assertAlmostEqual(row["rmse"], 10 ** .5)
        self.assertEqual(row["wape"], .2)
        self.assertEqual(row["mase"], 1)

    def test_no_zero_denominator_or_imputation(self):
        from forecast_errors import errors

        inputs = dict(first=2, step_ms=1000, times=[-2000, -1000, 0, 1000], values=[3, 3, 0, 7])
        row = errors(inputs, [dict(pos=2, history=2, pred=[1, 7], s=[0, None])])
        self.assertEqual((row["points"], row["scored"], row["scaled"]), (2, 1, 0))
        self.assertIsNone(row["wape"])
        self.assertIsNone(row["mase"])
        self.assertEqual(row["mae"], 1)

    def test_raw_coverage_excludes_fallback_and_display_checks_signals(self):
        import csv
        import tempfile
        from pathlib import Path
        from forecast_errors import intervals, interval_report
        inputs = dict(first=1, values=[10, 12, 9])
        block = dict(pos=1, pred=[10], s=[0], lo=[8], hi=[12], diagnostics={
            "conformal": {"fallback": False, "horizons": [{"radius": 1}]}})
        fallback = dict(block, pos=2, diagnostics={"conformal": {"fallback": True}})
        points = intervals(inputs, [block, fallback], [0, 1])
        with tempfile.TemporaryDirectory() as d:
            interval_report(Path(d), [("nab", "test", {"intervals": points})])
            with (Path(d) / "intervals.csv").open() as f:
                visible, raw, *_ = csv.DictReader(f)
            self.assertEqual((visible["inside"], raw["inside"], raw["scored"]), ("2", "0", "1"))
        with self.assertRaises(ValueError):
            intervals(inputs, [dict(block, hi=[11])], [0])
