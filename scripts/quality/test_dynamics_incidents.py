import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from dynamics_incidents import check_reduction, series


class IncidentReplayTests(unittest.TestCase):
    def test_reduction_cannot_add_alerts_or_drop_coverage(self):
        base = ([0, 1, None], [3., 4., None])
        check_reduction("example", base, ([0, 0, None], base[1]))
        for candidate in [([1, 0, None], base[1]), ([None, 1, None], base[1]),
                          ([0, 1, 0], base[1]), (base[0], [3., 5., None])]:
            with self.assertRaises(ValueError):
                check_reduction("example", base, candidate)

    def test_external_split_keeps_gaps_and_excludes_entire_development_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data/realKnownCause"
            data.mkdir(parents=True)
            (root / "labels").mkdir()
            (root / "labels/combined_windows.json").write_text(json.dumps({
                "realKnownCause/sample.csv": [["2025-01-04 00:00:00", "2025-01-04 01:00:00"]]
            }))
            (data / "nyc_taxi.csv").write_text("excluded")
            with (data / "sample.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "value"])
                for i in [*range(74), 75, 73]:
                    writer.writerow([datetime(2025, 1, 1) + timedelta(hours=i), i if i != 73 else 1])
                writer.writerow(["2025-01-04 01:00:00", 4])
            (name, inputs, labels), = series(root)
            self.assertEqual(name, "sample")
            self.assertEqual(inputs["first"], 72)
            self.assertEqual(inputs["step_ms"], 3600000)
            self.assertEqual(inputs["values"][72:], [72., 2., 75.])
            self.assertEqual(labels, [1, 1, 0])
