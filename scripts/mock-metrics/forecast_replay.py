"""Verify an unlooped Zanbil holdout and a clock-aligned replay via Grafana."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import grafana_replay as g

DAY = 86_400_000
STEP = 300_000
FAST = 15_000
SOURCE = "zanbil"
UID = "forecast-zanbil-once"
with (Path(__file__).parent / "fixtures/zanbil.csv").open() as f:
    ROWS = [(int(r["timestamp_ms"]), int(r["requests"])) for r in csv.DictReader(f)]
FIRST = ROWS[0][0]
# Last full UTC day. Keep the partial final day outside the test.
END = (ROWS[-1][0] + STEP) // DAY * DAY
START = END - DAY


def forecast(step, panel_id, output, confirmed=False, tuned=True):
    fast = step == FAST
    q = g.detector(SOURCE, step, panel_id, output)
    source = q["rawQuery"]
    source["url"] += "&replayMode=" + ("gap" if fast else "once")
    params = dict(intervalMode="adaptive", periods="72m" if fast else "24h",
                  autoLags=True, nLags=5, detectShifts=True, detectFreezes=True,
                  numThreads=1, seed=0, budget=1.0, maxBin=255,
                  volatilityScaling=tuned, tolerancePct=1 if tuned else 0,
                  confirmPoints=2 if confirmed else 1, gapWarmupPoints=5 if fast else 0)
    q.update(detectType="forecast", hyperParams=params,
             historyTimeRange=dict(durationMs=2016 * step))
    q["uniqueKeys"]["dashboardUid"] = "forecast-fast" if fast else UID
    return q


def verify_holdout():
    # Request more than the entire fixture to catch silent wrapping anywhere,
    # including in the plugin's seven-day upstream history.
    query = forecast(STEP, 1, "visualization")
    upstream, = g.frames(query["rawQuery"], START - 7 * DAY, END + DAY)
    times, counts = upstream["data"]["values"]
    assert list(zip(times, counts)) == ROWS and len(set(times)) == len(ROWS)
    train = [t for t in times if t < START]
    test = [(t, x) for t, x in ROWS if START <= t < END]
    assert train and max(train) < min(t for t, _ in test) and len(test) == 288
    for tuned in (False, True):
        query = forecast(STEP, 1, "visualization", tuned=tuned)
        observed, model = g.frames(query, START, END)
        assert list(zip(*observed["data"]["values"])) == test
        info = model["schema"]["meta"]["custom"]["alert4ml"]
        assert info["forecast"]["usableHistory"] == info["forecast"]["historyPoints"] == len(train)
        assert info["validPoints"] == len(test)
        t, pred, _, _, markers = model["data"]["values"]
        assert t == [stamp for stamp, _ in test]
        raw = [int(m is not None) for m in markers]
        confirmed, = g.frames(forecast(STEP, 2, "alert_signal", True, tuned), START, END)
        expected = [0] + [a * b for a, b in zip(raw, raw[1:])]
        assert confirmed["data"]["values"] == [t, expected]
        error = sum(abs(p - x) for p, (_, x) in zip(pred, test))
        print("Zanbil", "tuned" if tuned else "base", "history", len(train), "test", len(test),
              "MAE", round(error / len(test), 2), "WAPE", f"{error/sum(x for _, x in test):.2%}",
              "raw", sum(raw), "confirmed", sum(expected))


def verify_gap():
    # One fixed wrap, independent of wall clock. Select an interior UTC time.
    seam = FIRST + len(ROWS) * FAST
    start, end = seam - 32 * FAST, seam + 32 * FAST
    observed, model = g.frames(forecast(FAST, 1, "visualization"), start, end)
    times, x = observed["data"]["values"]
    assert times == list(range(start, end, FAST))
    assert x[30:34] == [ROWS[-2][1], None, None, ROWS[1][1]]
    raw_query = forecast(FAST, 2, "alert_signal")
    raw, = g.frames(raw_query, start, end)
    flags = raw["data"]["values"][1]
    assert [i for i, flag in enumerate(flags) if flag is None] == list(range(31, 38))
    assert [m is not None for m in model["data"]["values"][-1]] == [v == 1 for v in flags]
    query = forecast(FAST, 2, "alert_signal", True)
    full, = g.frames(query, start, end)
    zoom, = g.frames(query, seam, end)
    assert zoom["data"]["values"] == [col[32:] for col in full["data"]["values"]]
    for i, v in enumerate(full["data"]["values"][1][1:], 1):
        expected = None if flags[i] is None else int(flags[i-1] == flags[i] == 1)
        assert v == expected
    print("Zanbil seam, warmup, chart markers, confirmation and zoom verified")


def holdout_board():
    board = g.dashboard(STEP)
    panels = board["panels"][:3]
    panels[0]["targets"] = [forecast(STEP, 1, "visualization")]
    panels[1]["targets"] = [forecast(STEP, 2, "alert_signal", True)]
    panels[1]["title"] = "Zanbil · 连续两点确认信号"
    for target in panels[2]["targets"]:
        target["url"] += "&replayMode=once"
    board.update(uid=UID, title="Forecast · Zanbil 独立评测", panels=panels,
                 description="2019-01-25 UTC 单次回放。图表展示原始异常，信号要求连续两点。请保留固定时间范围。",
                 timezone="utc", refresh="", links=[],
                 time={k: datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()
                       for k, ms in [("from", START), ("to", END)]})
    return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Create the missing holdout dashboard")
    args = parser.parse_args()
    verify_holdout()
    verify_gap()
    if args.install:
        if UID not in {d["uid"] for d in g.api("search?type=dash-db")}:
            g.api("dashboards/db", dict(dashboard=holdout_board(), overwrite=False))
        print(g.GRAFANA + g.api("dashboards/uid/" + UID)["meta"]["url"])
