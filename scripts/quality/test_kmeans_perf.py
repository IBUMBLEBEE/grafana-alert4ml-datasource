import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from kmeans_grafana_perf import PHASES, STORES, write_report
from kmeans_perf import BASELINES, read_summary, report, storage_expectations, verified_samples


class KmeansPerfTests(unittest.TestCase):
    def test_drift_or_missing_results_fail_before_timing_comparison(self):
        ref = {("dense", "roll"): dict(case="dense", phase="roll", reused="17", digest="v1")}
        header = "case,phase,reused,digest,ns\n"
        row = "dense,roll,17,v1,10\n"
        self.assertEqual(verified_samples(header + row, 1, ref), {("dense", "roll"): [10]})
        for data in [header, header + row * 2, header + row.replace("17", "18"),
                     header + row.replace("v1", "v2"), "case,phase,ns\ndense,roll,10\n"]:
            with self.assertRaises(ValueError):
                verified_samples(data, 1, ref)

    def test_v2_preserves_v1_decisions_and_restores_the_rolled_model(self):
        old = read_summary(BASELINES / "v1.csv")
        current = read_summary(BASELINES / "v2.csv")
        self.assertEqual(current.keys(), old.keys())
        self.assertEqual(len(current), 21)
        cases = storage_expectations(current)
        self.assertEqual(len(cases), 28)
        for key, row in current.items():
            for field in ("digest", "alerts", "trained", "reused", "history", "current"):
                self.assertEqual(row[field], old[key][field])
            if key[1] == "roll":
                self.assertEqual(cases[key[0], "restore"],
                                 dict(row, phase="restore", trained="0", reused="18"))

    def test_grafana_enforces_each_phase_and_quantile(self):
        data = {(store, phase): [10.0 if store == "sqlite" else 11.0] * 20
                for store in STORES for phase in PHASES}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            write_report(Path(tmp), data, 20, 0.10)
            data["postgres", "roll"][-2:] = [11.01, 11.01]
            with self.assertRaisesRegex(SystemExit, "roll/p95"):
                write_report(Path(tmp), data, 20, 0.10)
            data["postgres", "cold"] = [11.01] * 20
            with self.assertRaisesRegex(SystemExit, "cold/p50"):
                write_report(Path(tmp), data, 20, 0.10)

    def test_quantiles_and_units(self):
        key = ("dense", "cold")
        ref = {key: dict(case="dense", phase="cold", samples="1", p50_us="1", p95_us="1")}
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "run.csv"
            report(path, {key: [i * 1000 for i in range(20, 0, -1)]}, ref)
            row = read_summary(path)[key]
            self.assertEqual((row["samples"], row["p50_us"], row["p95_us"]),
                             ("20", "10.500", "19.000"))
