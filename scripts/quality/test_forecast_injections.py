import unittest

from evaluate import BIN
from forecast_injections import FILTERS, MODES, summarize


def trial(mode, start=0):
    event = dict(kind="drop80", start=2, end=8, signals=[0, 0, 1, 1] + [0] * 8)
    return dict(source="zanbil", config=f"forecast-{mode}", params={"intervalMode": mode},
                start=start, control=[0, 0, 1] + [0] * 9, events=[event])


class InjectionTests(unittest.TestCase):
    def test_hit_requires_new_alarm_during_the_event(self):
        rows = [trial(m) for m in MODES]
        rows[1]["events"][0]["signals"][3] = 0
        by_mode = {r["mode"]: r for r in summarize(rows, ["zanbil"]) if r["kind"] == "all"}
        self.assertEqual(by_mode["adaptive"]["p95_minutes"], 10)
        self.assertEqual(by_mode["conformal"]["hits"], 0)
        self.assertIsNone(by_mode["conformal"]["p95_minutes"])

    def test_gaps_break_episodes(self):
        rows = [trial(m, start) for m in MODES for start in (0, 12 * BIN, 36 * BIN)]
        for row in rows:
            row["control"] = row["events"][0]["signals"] = [1] * 12
        for summary in summarize(rows, ["zanbil"]):
            self.assertEqual((summary["episodes"], summary["alert_points"]), (2, 36))

    def test_rejects_missing_and_inconsistent_pairs(self):
        rows = [trial(m) for m in MODES]
        with self.assertRaisesRegex(ValueError, "different windows"):
            summarize(rows[:1], ["zanbil"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(rows + rows, ["zanbil"])
        with self.assertRaisesRegex(ValueError, "Missing replay"):
            summarize(rows, ["zanbil", "nasa"])
        rows[1]["events"][0]["signals"][0] = 1
        with self.assertRaisesRegex(ValueError, "prefix"):
            summarize(rows, ["zanbil"])

    def test_requires_all_filter_settings_on_the_same_events(self):
        rows = [trial(m) for m in FILTERS]
        for i, row in enumerate(rows[1:], 1):
            row["params"] = dict(intervalMode="adaptive", volatilityScaling=True, tolerancePct=1, confirmPoints=i)
        results = summarize(rows, ["zanbil"], FILTERS)
        self.assertEqual({r["mode"] for r in results}, set(FILTERS))
        with self.assertRaisesRegex(ValueError, "different windows"):
            summarize(rows[:-1], ["zanbil"], FILTERS)
        rows[2]["params"]["confirmPoints"] = 1
        with self.assertRaisesRegex(ValueError, "Unexpected detector"):
            summarize(rows, ["zanbil"], FILTERS)

    def test_rejects_same_nasa_bucket_in_two_history_windows(self):
        sources = ["nasa", "nasa-late"]
        rows = [dict(trial(mode), source=src) for mode in MODES for src in sources]
        with self.assertRaisesRegex(ValueError, "Overlapping NASA"):
            summarize(rows, sources)
