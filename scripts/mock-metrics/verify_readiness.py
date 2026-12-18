"""Read-only Grafana checks for the three detectors on finite HTTP histories."""

import csv
from pathlib import Path

from grafana_replay import detector, frames, upstream

STEP = 300_000
DAY = 86_400_000


def replay(source, algorithm, params, days=1):
    with (Path(__file__).parent / "fixtures" / (source + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    first = int(rows[0]["timestamp_ms"])
    start = (first // DAY + 1) * DAY
    end = min(start + days * DAY, int(rows[-1]["timestamp_ms"]) + STEP)
    q = detector(source, STEP, 21, "alert_signal")
    up = upstream(source, STEP)
    # Exclude looped observations preceding the first recorded request. Keep
    # queries with different history lengths separate in the upstream cache.
    up["root_selector"] = f"$[time >= {first}]"
    up["url"] += f"&replay={algorithm}-{params.get('maxModels', 0)}"
    q.update(rawQuery=up, targets=[up], detectType=algorithm, hyperParams=params,
             supportDetect="baseline" if algorithm == "dynamics" else "machine_learning",
             historyTimeRange=dict(durationMs=DAY * 7 if algorithm != "kmeans" else 3600000))
    q["uniqueKeys"]["dashboardUid"] = "readiness-replay"
    signal, = frames(q, start, end)
    times, values = signal["data"]["values"]
    state = signal["schema"]["meta"]["custom"]["alert4ml"]
    assert times == list(range(start, end, STEP))
    assert set(values) <= {None, 0, 1}
    assert state["algorithm"] == algorithm and state["points"] == len(times)
    assert state["validPoints"] == len(times) - values.count(None)
    assert state["firstValidMs"] == next((t for t, v in zip(times, values) if v is not None), None)

    chart = frames(dict(q, outputMode="visualization"), start, end)[-1]
    assert chart["schema"]["meta"]["custom"]["alert4ml"] == state
    columns = {f["name"]: v for f, v in zip(chart["schema"]["fields"], chart["data"]["values"])}
    assert columns["Time"] == times
    markers = columns.get("Anomaly", [None] * len(times))
    assert [v is not None for v in markers] == [v == 1 for v in values]
    if algorithm != "kmeans":
        for key in ("lower_bound", "upper_bound"):
            assert [v is None for v in columns[key]] == [v is None for v in values]
    print(source, algorithm, state["readiness"], state["validPoints"], "/", len(times))
    return values, state


def main():
    weekly, state = replay("zanbil", "dynamics", dict(trend="weekly"))
    assert state["readiness"] == "warming_up" and weekly == [None] * 288
    daily, state = replay("elastic-apache", "dynamics", dict(trend="daily"), days=2)
    assert daily[:120] == [None] * 120 and None not in daily[120:]
    assert state["readiness"] == "ready" and len(daily) == 576

    params = dict(periods="24h,7d", numThreads=1, seed=0, calibrateIntervals=True)
    cold, state = replay("worldcup98", "forecast", params)
    assert state["readiness"] == "warming_up" and cold == [None] * 264
    assert state["forecast"]["usableHistory"] == 24
    assert state["forecast"]["periodPairs"] == [[288, 0], [2016, 0]]
    warm, state = replay("elastic-apache", "forecast", params, days=2)
    assert warm[:288] == [None] * 288 and None not in warm[288:]
    assert state["forecast"]["calibrationPoints"] >= 100
    assert state["forecast"]["previousValueMae"] is not None

    assert state["forecast"]["intervalMode"] == "calibrated"
    holdout, state = replay("elastic-apache", "forecast", dict(params, intervalMode="holdout"), days=2)
    assert holdout[:288] == [None] * 288 and None not in holdout[288:]
    assert state["forecast"]["intervalMode"] == "holdout"

    # The same model can serve different intervals, but cached decisions must
    # be distinct. Verify old and new spellings on a complete training window.
    train = dict(numThreads=1, seed=0)
    legacy, state = replay("zanbil", "forecast", dict(train, nlags=12))
    assert state["forecast"]["nLags"] == 12
    canonical, state = replay("zanbil", "forecast", dict(train, nLags=12, nlags=5))
    assert canonical == legacy and state["forecast"]["nLags"] == 12
    standard, state = replay("zanbil", "forecast", train)
    assert state["forecast"]["intervalMode"] == "standard"
    dynamic, changed = replay("zanbil", "forecast", dict(train, intervalMode="dynamic"))
    assert changed["forecast"]["intervalMode"] == "dynamic"
    assert changed["forecast"]["intervalSigma"] == state["forecast"]["intervalSigma"]
    assert 0 < dynamic.count(1) < standard.count(1)
    assert all(v <= u for u, v in zip(standard, dynamic))
    restored, _ = replay("zanbil", "forecast", train)
    assert restored == standard

    adaptive = dict(train, intervalMode="adaptive")
    world, state = replay("worldcup98", "forecast", adaptive)
    assert state["forecast"]["adaptivePath"] == "short history, previous value"
    assert state["forecast"]["patternsEnabled"] and None not in world
    bounds, state = replay("worldcup98", "forecast", dict(adaptive, detectPatterns=False))
    assert not state["forecast"].get("patternsEnabled")
    assert None not in bounds and world.count(1) > bounds.count(1)
    assert all(v <= u for u, v in zip(world, bounds))
    freezes, state = replay("worldcup98", "forecast", dict(adaptive, detectPatterns=False, detectFreezes=True))
    assert state["forecast"]["freezesEnabled"] and not state["forecast"]["shiftsEnabled"]
    shifts, state = replay("worldcup98", "forecast", dict(adaptive, detectFreezes=False))
    assert state["forecast"]["shiftsEnabled"] and not state["forecast"]["freezesEnabled"]
    assert world == [max(f, s) for f, s in zip(freezes, shifts)]
    assert all(a <= b <= c for a, b, c in zip(bounds, freezes, world))
    dense, state = replay("zanbil", "forecast", adaptive)
    assert state["forecast"]["adaptivePath"] == "separate residual tails"
    assert state["forecast"]["calibrationPoints"] >= 100 and None not in dense
    sparse, state = replay("elastic-apache", "forecast", adaptive, days=2)
    assert state["forecast"]["adaptivePath"] == "sparse counts, dynamic interval"
    assert not state["forecast"].get("patternsEnabled")
    assert sparse == replay("elastic-apache", "forecast", dict(train, intervalMode="dynamic"), days=2)[0]
    assert state["forecast"]["lagReference"] == "fixed lags"
    automatic, state = replay("elastic-apache", "forecast", dict(adaptive, autoLags=True), days=2)
    assert state["forecast"]["lagReference"].startswith("auto, cycle of ")
    assert automatic != sparse and None not in automatic
    assert automatic == replay("elastic-apache", "forecast", dict(adaptive, autoLags=True), days=2)[0]
    assert sparse == replay("elastic-apache", "forecast", dict(adaptive, autoLags=False), days=2)[0]

    conformal = dict(train, intervalMode="conformal", autoLags=True)
    signals, state = replay("zanbil", "forecast", conformal)
    model = state["forecast"]["conformal"]
    assert not model["fallback"] and model["coverage"] == .95
    assert [h["buckets"] for h in model["horizons"]] == [1, 4, 16]
    assert model["onlineUpdates"] == len(signals) and None not in signals
    _, more = replay("zanbil", "forecast", dict(conformal, coverage=.99))
    other = more["forecast"]["conformal"]
    assert other["coverage"] == .99 and other["horizons"][0]["radius"] >= model["horizons"][0]["radius"]
    assert replay("zanbil", "forecast", conformal) == (signals, state)
    short, state = replay("worldcup98", "forecast", conformal)
    assert state["forecast"]["conformal"]["fallback"] and short == world
    signed, state = replay("worldcup98", "forecast", dict(conformal, allowNegativeBounds=True))
    assert state["forecast"]["conformal"]["fallback"] and state["forecast"]["intervalMode"] == "standard"
    assert not state["forecast"]["calibrationEnabled"] and None not in signed
    intermittent, state = replay("elastic-apache", "forecast", conformal, days=2)
    assert state["forecast"]["conformal"]["fallback"] and intermittent == automatic

    single = dict(maxModels=1, minModelsForAlert=1, trainWindowSecs=86400,
                  retrainEverySecs=3600, minTrainVectors=20, seed=42, persistModel=False,
                  v2=dict(profile="balanced", noiseFilter=False))
    values, state = replay("worldcup98", "kmeans", single)
    assert state["activeModels"] == state["requiredModels"] == 1
    assert values[:252] == [None] * 252 and None not in values[252:]
    strict = dict(maxModels=18, minModelsForAlert=18, v2=dict(profile="balanced", noiseFilter=True))
    normal, state = replay("zanbil", "kmeans", strict, days=2)
    partial, _ = replay("zanbil", "kmeans", dict(strict, v2=dict(**strict["v2"], partialReady=True)), days=2)
    assert state["requiredModels"] == 18 and normal.count(None) > partial.count(None)
    assert all(a is None or a == b for a, b in zip(normal, partial))


if __name__ == "__main__":
    main()
