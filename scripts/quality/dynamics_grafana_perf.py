"""Benchmark AlertSignal on an isolated Grafana with Alert4ML and TestData."""

import argparse
from collections import Counter
import json
import math
import statistics
import time
from functools import lru_cache
from pathlib import Path
from urllib.request import Request

from dynamics_eval import DAY, WORKER, replay, unpack, write_csv
from kmeans_grafana_perf import g, login

STEP = 60_000
END = 1736467200000  # 2025-01-10 UTC
WAVE = [100 if i < 4 else 10 + i % 13 for i in range(239)]


STACKS = {"stack": {}, "level": {"protectLevelShift": "high"}, "limited": {"limitRepeatedSpikes": True}, "calibrated": {"residualCoverage": .98},
          "confirm": {"alignToInterval": True, "residualCoverage": .98, "adaptHighLevel": True,
                      "reduceOnly": True, "confirmBias": True},
          "grid": {"alignToInterval": True, "residualCoverage": .98, "adaptHighLevel": True, "reduceOnly": True},
          "guard": {"residualCoverage": .98, "adaptHighLevel": True, "reduceOnly": True,
                    "historyGuard": {"min": 0, "max": 50, "reserveShifts": 7}},
          "reduce": {"residualCoverage": .98, "adaptHighLevel": True, "reduceOnly": True},
          "events": {"residualCoverage": .98, "adaptHighLevel": True},
          "breakout": {"residualCoverage": .98, "adaptHighLevel": True, "earlyBreakout": True}}


def reference(days, trend):
    history = 49 if trend == "level" else 7 + STACKS.get(trend, {}).get("historyGuard", {}).get("reserveShifts", 0)
    times = list(range(END - (days + history) * DAY, END, STEP))
    inputs = dict(times=times, values=[WAVE[t // STEP % len(WAVE)] for t in times],
                  step_ms=STEP, first=history * DAY // STEP)
    blocks, _ = replay(WORKER, inputs, (trend, history, 2), time_stack=STACKS.get(trend))
    return [times[inputs["first"]:], unpack(inputs, blocks)[0]]


def hits(client):
    url = g.GRAFANA + "/api/plugins/" + g.ML["type"] + "/metrics"
    with client.open(url, timeout=10) as f:
        return next(int(line.split()[1]) for line in f.read().decode().splitlines()
                    if line.startswith("alert4ml_detection_window_hits_total "))


def dynamics_query(args, params, history):
    base = dict(type="grafana-testdata-datasource", uid=args.base)
    target = dict(refId="A", datasource=base, scenarioId="predictable_csv_wave",
                  csvWave=[dict(name="cpu", timeStep=60, valuesCSV=",".join(map(str, WAVE)))])
    return dict(refId="A", datasource=dict(g.ML, uid=args.ml), baseDsUid=args.base,
                 supportDetect="baseline", detectType="dynamics", targets=[target],
                 hyperParams=params,
                 historyTimeRange=dict(durationMs=history), detectIntervalMs=STEP,
                 outputMode="alert_signal", intervalMs=STEP, maxDataPoints=1500)


@lru_cache(maxsize=16)
def seasonal_floor(anchor, offsets):
    unit = offsets.step * DAY
    start = anchor - offsets[-1] * DAY
    stop = anchor - offsets[0] * DAY + unit
    errors = (abs(WAVE[t // STEP % len(WAVE)] - WAVE[(t - unit) // STEP % len(WAVE)])
              for t in range(start + unit, stop, STEP))
    return statistics.mean(errors) * math.sqrt(math.pi / 2)


@lru_cache(maxsize=4)
def calibrated_day(anchor, coverage):
    """Independent histogram reference. Include the hidden prefix from UTC midnight."""
    def wave(t):
        return WAVE[t // STEP % len(WAVE)]

    def samples(t):
        return [wave(t - k * DAY) for k in range(1, 8) if t - k * DAY >= anchor - 7 * DAY]

    errors = [(t, wave(t) - statistics.median(samples(t))) for t in range(anchor - 6 * DAY, anchor, STEP)]
    total = Counter(x for _, x in errors)
    tail = (1 - coverage) / 2
    offsets = []
    for hour in range(24):
        local = Counter(x for t, x in errors if (t % DAY) // 3_600_000 == hour)
        size = sum(local.values())

        def quantile(p):
            pooled = nearby = 0
            for x in sorted(total):
                pooled += total[x]
                nearby += local[x]
                if nearby + 60 * pooled / len(errors) >= p * (size + 60):
                    return x
            raise ValueError("Incomplete weighted distribution")

        offsets.append((-quantile(tail), quantile(1 - tail)))
    bounds, adjust = {}, [0., 0.]
    for t in range(anchor, anchor + DAY, STEP):
        history = samples(t)
        center = statistics.median(history)
        width = 2 * max(statistics.stdev(history, xbar=center) * math.sqrt(8 / 7), seasonal_floor(anchor, range(1, 8)))
        raw = offsets[(t % DAY) // 3_600_000]
        widths = [min(1.25 * width, max(width, min(1.25 * width, max(width, q)) + a * width))
                  for q, a in zip(raw, adjust)]
        lo, hi = center - widths[0], center + widths[1]
        bounds[t] = (lo, hi)
        for side, hit in enumerate((wave(t) < lo, wave(t) > hi)):
            adjust[side] = min(.25, max(-.25, adjust[side] + .05 * (hit - tail)))
    return bounds


def check_time_stack(args):
    # Request only one day of history. The engine must extend it automatically.
    for stack, offsets, reducer in [
        ({}, range(1, 8), statistics.median),
        (dict(alignToInterval=True), range(1, 8), statistics.median),
        (STACKS["calibrated"], range(1, 8), statistics.median),
        (dict(timeShiftUnit="7d", timeShiftEnd=5, aggregate="average"), range(7, 29, 7), statistics.mean),
        (dict(timeShiftEnd=2), [1], statistics.median),
    ]:
        query = dynamics_query(args, dict(timeStack=stack), DAY)
        for mode in ("visualization", "alert_signal"):
            query["outputMode"] = mode
            end = END + 30 * STEP
            times = list(range(end - 120 * STEP, end, STEP))
            body = {"from": str(times[0]), "to": str(end), "queries": [query]}
            frames = g.api("ds/query", body)["results"]["A"]["frames"]
            frame = next(f for f in frames if mode == "alert_signal" or
                         any(field["name"].lower() == "baseline" for field in f["schema"]["fields"]))
            ts, *columns = frame["data"]["values"]
            if ts != times:
                raise ValueError("Unexpected timeStack timestamps")
            for i, t in enumerate(ts):
                samples = [WAVE[(t - k * DAY) // STEP % len(WAVE)] for k in offsets]
                center = reducer(samples)
                width = None
                n = len(samples)
                if n >= 2:
                    local = statistics.stdev(samples, xbar=center) * math.sqrt(1 + 1 / n)
                    width = 2 * max(local, seasonal_floor(t // DAY * DAY, offsets))
                lo = center - width if width is not None else None
                hi = center + width if width is not None else None
                if "residualCoverage" in stack:
                    lo, hi = calibrated_day(t // DAY * DAY, stack["residualCoverage"])[t]
                x = WAVE[t // STEP % len(WAVE)]
                alarm = int(x < lo or x > hi) if width is not None else None
                expected = [alarm] if mode == "alert_signal" else [center, lo, hi, x if alarm else None]
                for col, value in zip(columns, expected, strict=True):
                    if col[i] != value and (col[i] is None or value is None or
                                            not math.isclose(col[i], value, abs_tol=1e-10)):
                        raise ValueError(f"{stack} {mode} at {t} returned {col[i]}, expected {value}")


def check_resolution(args):
    """Compare zoom and width changes against one full-resolution, multi-block query."""
    end = END + 17 * STEP
    longest = 7 * 1440 + 13
    rows = []

    def fetch(query, minutes, interval, budget, mode, stop=end):
        q = dict(query, intervalMs=interval, maxDataPoints=budget, outputMode=mode)
        body = {"from": str(stop - minutes * STEP - 1234), "to": str(stop + 3210), "queries": [q]}
        result = g.api("ds/query", body)["results"]["A"]
        if result.get("error"):
            raise ValueError(result["error"])
        frames = result["frames"]
        frame = next(f for f in frames if mode == "alert_signal" or
                     any(field["name"].lower() == "baseline" for field in f["schema"]["fields"]))
        info = frame["schema"]["meta"]["custom"]["alert4ml"]
        ts, *columns = frame["data"]["values"]
        if mode == "visualization":
            (obs,) = [f for f in frames if f is not frame]
            times, values = obs["data"]["values"]
            if times != ts:
                raise ValueError("Misaligned timeStack display frames")
            columns.insert(0, values)
        data = dict(zip(ts, zip(*columns, strict=True), strict=True))
        if len(data) != len(ts):
            raise ValueError("Duplicate resolution test timestamp")
        return data, info

    for name in ("stack", "confirm"):
        query = dynamics_query(args, dict(timeStack=STACKS[name]), DAY)
        raw, _ = fetch(query, longest, 1000, 20000, "visualization")
        if list(raw) != list(range(end - longest * STEP, end, STEP)):
            raise ValueError("Reference is missing detection timestamps")
        for minutes, interval, budget in [
            (longest, 1000, 400), (longest, 600000, 20000),
            (1440, 97000, 1500), (1440, 1000, 64), (60, 1000, 1500), (60, 300000, 64),
        ]:
            times = range(end - minutes * STEP, end, STEP)
            display = max(STEP, math.ceil(interval / STEP) * STEP, math.ceil(minutes / budget) * STEP)
            buckets = {}
            flags = {}
            for t in times:
                flags[t] = (int(raw[t][-1] is not None),)
                buckets.setdefault(t // display, []).append(t)

            def priority(t):
                x, _, lo, hi, marker = raw[t]
                if marker is not None:
                    return (1, max(lo - x, x - hi))
                return (0, -abs(t % display - display // 2))

            selected = [max(group, key=priority) for group in buckets.values()]
            expected = {t: raw[t] for t in selected}
            alarms = sum(v[0] for v in flags.values())
            for mode, wanted in [("visualization", expected), ("alert_signal", flags)]:
                actual, info = fetch(query, minutes, interval, budget, mode)
                if list(actual.items()) != list(wanted.items()):
                    bad = next((t for t in wanted if actual.get(t) != wanted[t]), None)
                    raise ValueError(f"{name} {minutes=} {interval=} {budget=} {mode} mismatch at {bad}")
                stats = dict(detectIntervalMs=STEP, displayIntervalMs=display if mode == "visualization" else STEP,
                             points=minutes, validPoints=minutes, anomalyPoints=alarms, displayPoints=len(wanted),
                             observedIntervals=minutes, expectedIntervals=minutes)
                if any(info.get(k) != v for k, v in stats.items()):
                    raise ValueError(f"Unexpected {mode} metadata {info}, expected {stats}")
            rows.append(dict(model=name, minutes=minutes, interval_ms=interval, max_data_points=budget,
                             display_ms=display, display_rows=len(expected), raw_alerts=alarms,
                             anomaly_buckets=sum(raw[t][-1] is not None for t in selected)))
    # Zoom cannot fill holes in a coarser upstream series. Only an explicit
    # change of detection step changes the number of expected intervals.
    sparse = dynamics_query(args, dict(timeStack={}), DAY)
    sparse["targets"][0]["csvWave"][0]["timeStep"] = 300
    for step in (STEP, 5 * STEP):
        sparse["detectIntervalMs"] = step
        raw, info = fetch(sparse, 60, 1000, 1500, "alert_signal", END)
        if (list(raw) != list(range(END - 60 * STEP, END, 5 * STEP))
                or info["observedIntervals"] != 12 or info["expectedIntervals"] != 60 * STEP // step):
            raise ValueError(f"Incorrect coverage for a five-minute source: {info}")
        coarse, _ = fetch(sparse, 60, 600000, 6, "alert_signal", END)
        if raw != coarse:
            raise ValueError("Panel interval changed sparse-source decisions")
    write_csv(args.output / "resolution.csv", rows)

    # Three equal hourly spikes one day apart. Check both query modes on
    # overlapping ranges, including a zoom with a hidden same-day prefix.
    hour = 60 * STEP
    peak = END + 12 * hour
    wave = [10] * (8 * 24)
    for k in range(3):
        wave[(peak - k * DAY) // hour % len(wave)] = 22
    spikes = []
    for enabled in (False, True):
        stack = {"limitRepeatedSpikes": True} if enabled else {}
        q = dynamics_query(args, dict(timeStack=stack), DAY)
        q["detectIntervalMs"] = hour
        q["targets"][0]["csvWave"][0].update(timeStep=3600, valuesCSV=",".join(map(str, wave)))
        expected_hi = 22 - 12 * math.sqrt(math.pi/2) / 144 if enabled else 10 + 24 * math.sqrt(16/42)
        for hours, interval, budget in [(24, STEP, 1500), (24, 4*hour, 6), (6, STEP, 3)]:
            stop = peak + 3 * hour
            flags, _ = fetch(q, hours*60, interval, budget, "alert_signal", stop)
            if flags != {t: (int(enabled and t == peak),) for t in range(stop-hours*hour, stop, hour)}:
                raise ValueError(f"Repeated spike signal mismatch {flags}")
            display, _ = fetch(q, hours*60, interval, budget, "visualization", stop)
            markers = [t for t, row in display.items() if row[-1] is not None]
            if markers != ([peak] if enabled else []):
                raise ValueError(f"Unexpected repeated spike markers {markers}")
            hi = None
            if enabled or budget >= hours:
                obs, center, lo, hi, marker = display[peak]
                if ((obs, center, marker) != (22, 10, 22 if enabled else None)
                        or not math.isclose(lo, 10 - 24 * math.sqrt(16/42))
                        or not math.isclose(hi, expected_hi)):
                    raise ValueError(f"Unexpected repeated spike bounds {display[peak]}")
            spikes.append(dict(enabled=enabled, hours=hours, interval_ms=interval, budget=budget,
                               signals=len(flags), display_rows=len(display), markers=len(markers),
                               peak_signal=flags[peak][0], displayed_peak_upper=hi))
    write_csv(args.output / "spikes.csv", spikes)

    # Start off midnight. A short history request must be extended to 49d.
    # A 90d request must be usable beyond the automatic minimum as well.
    levels = []
    for days, history in ((9, 1), (28, 1), (60, 90)):
        for direction, value in (("high", 22), ("low", -2)):
            wave = [10] * (120 * 24)
            recovery = END + 11*hour
            for t in range(recovery-days*DAY, recovery, hour):
                wave[t // hour % len(wave)] = value
            for enabled in (False, True):
                stack = {"protectLevelShift": direction} if enabled else {}
                q = dynamics_query(args, dict(timeStack=stack), history*DAY)
                q["detectIntervalMs"] = hour
                q["targets"][0]["csvWave"][0].update(timeStep=3600, valuesCSV=",".join(map(str, wave)))
                stop = recovery + 6 * hour
                for hours, interval, budget in [(48, STEP, 1500), (48, 4*hour, 12), (12, STEP, 4)]:
                    flags, _ = fetch(q, hours*60, interval, budget, "alert_signal", stop)
                    expected = {t: (int((t < recovery) == enabled),)
                                for t in range(stop - hours*hour, stop, hour)}
                    if flags != expected:
                        raise ValueError(f"Unexpected shift signals {days} {direction} {enabled} {flags}")
                    display, info = fetch(q, hours*60, interval, budget, "visualization", stop)
                    if enabled and "pre-change" not in (info.get("reason") or ""):
                        raise ValueError(f"Missing pre-change status {info}")
                    for t, (obs, center, lo, hi, marker) in display.items():
                        bounds = (4, 16) if t <= recovery else (min(value, 4), max(16, value))
                        if (center != (10 if enabled else value)
                                or (enabled and (lo, hi) != bounds)
                                or marker != (obs if expected[t][0] else None)):
                            raise ValueError(f"Unexpected shift display at {t} {display[t]}")
                    levels.append(dict(days=days, history=history, direction=direction, enabled=enabled, hours=hours,
                                       interval_ms=interval, budget=budget, signals=len(flags),
                                       alarms=sum(f[0] for f in flags.values()), display_rows=len(display)))
    write_csv(args.output / "level.csv", levels)


def measure(client, args, trend, days):
    params = dict(timeStack=STACKS[trend]) if trend in STACKS else dict(trend=trend, stdDevMultiplier=2, transitionMinutes=15)
    query = dynamics_query(args, params, 7 * DAY)
    expected = reference(days, trend)
    samples = {"new": [], "refresh": []}
    for i in range(args.rounds + 1):
        query["uniqueKeys"] = dict(dashboardUid=f"dyn-{time.time_ns()}", panelId=1, seriesRefId="A")
        body = {"from": str(END - days * DAY), "to": str(END), "queries": [query]}
        if i == 1:
            before = hits(client)
        for phase in samples:
            req = Request(g.GRAFANA + "/api/ds/query", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
            start = time.perf_counter_ns()
            with client.open(req, timeout=30) as response:
                data = json.load(response)["results"]["A"]
            ms = (time.perf_counter_ns() - start) / 1e6
            if data.get("error"):
                raise ValueError(data["error"])
            (frame,) = data["frames"]
            if frame["data"]["values"] != expected:
                raise ValueError(f"Grafana and Dynamics disagree for {trend}/{days}d/{phase}")
            if i:
                samples[phase].append(ms)
    reused = hits(client) - before
    if reused != args.rounds * (days - 1):
        raise ValueError(f"Unexpected number of cached day windows: {reused}")
    (args.output / f"{trend}-{days}d.json").write_text(json.dumps(samples))
    for phase, ms in samples.items():
        yield dict(trend=trend, days=days, phase=phase, rounds=args.rounds, points=len(expected[0]),
                   alerts=sum(expected[1]), p50_ms=round(statistics.median(ms), 4),
                   p95_ms=round(sorted(ms)[math.ceil(.95 * len(ms)) - 1], 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--base", required=True, help="TestData datasource UID")
    parser.add_argument("--ml", required=True, help="Alert4ML datasource UID")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected positive rounds")
    args.output.mkdir(parents=True, exist_ok=False)
    check_time_stack(args)
    check_resolution(args)
    client = login()
    rows = []
    for trend, days in (("weekly", 1), ("daily", 1), ("stack", 1), ("level", 1), ("limited", 1), ("calibrated", 1), ("events", 1), ("breakout", 1),
                        ("reduce", 1), ("grid", 1), ("confirm", 1), ("guard", 1),
                        ("weekly", 7), ("stack", 7), ("level", 7), ("limited", 7), ("calibrated", 7), ("events", 7), ("breakout", 7),
                        ("reduce", 7), ("grid", 7), ("confirm", 7), ("guard", 7)):
        rows.extend(measure(client, args, trend, days))
    write_csv(args.output / "grafana.csv", rows)


if __name__ == "__main__":
    main()
