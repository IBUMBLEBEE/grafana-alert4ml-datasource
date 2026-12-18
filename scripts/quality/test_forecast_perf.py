import csv
import json
import tempfile
import unittest
from pathlib import Path

from forecast_perf import compare, matrix, quantiles, workloads


class ForecastPerfTests(unittest.TestCase):
    def test_fixtures_and_optional_nasa(self):
        cases = workloads(None)
        self.assertEqual([v["history"] for v in cases.values()], [859, 455, 24, 10080])
        self.assertEqual(len(list(matrix(cases))), 9)
        extra = set(matrix(cases, True)) - set(matrix(cases))
        self.assertEqual(extra, {(name, "conformal", 1) for name in cases} | {("zanbil", "conformal", 2)})
        self.assertEqual(quantiles(list(range(1, 21)))["p95_ms"], 19)

    def test_comparison_excludes_only_missing_nasa_and_rejects_signal_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            after = Path(tmp) / "after"
            for path in (base, after):
                path.mkdir()
                meta = {"params": {}, "rayon_threads": 1, "refreshes": 3, "inputs": {"zanbil": "v1"}}
                values = {"zanbil/adaptive/288": "ok"}
                if path == base:
                    meta["inputs"]["nasa"] = "v1"
                    values["nasa/adaptive/288"] = "ok"
                (path / "metadata.json").write_text(json.dumps(meta))
                (path / "fingerprints.json").write_text(json.dumps(values))
                (path / "engine.csv").write_text(
                    "source,mode,workers,phase,p50_ms,p95_ms,peak_mib\n"
                    f"zanbil,adaptive,1,cold,{10 if path == base else 8},15,32\n"
                )
            compare(after, base)
            with (after / "delta-engine.csv").open() as f:
                self.assertEqual(float(next(csv.DictReader(f))["p50_ms_change_pct"]), -20)
            (after / "fingerprints.json").write_text('{"zanbil/adaptive/288":"changed"}')
            with self.assertRaisesRegex(ValueError, "output changed"):
                compare(after, base)
