"""Run the release Forecast detector and optionally verify Grafana query latency."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOCK = ROOT / "scripts/mock-metrics"
WORKER = ROOT / "rsod/target/release/examples/forecast_perf"
MODES = ("standard", "dynamic", "adaptive")
STEP = 300_000
DAY = 288
PARAMS = {
    "periods": "24h,7d",
    "numThreads": 1,
    "seed": 0,
    "nLags": 5,
    "budget": 1.0,
    "maxBin": 255,
    "stdDevMultiplier": 2.0,
}


def fixture(path, anchor, history):
    with path.open() as f:
        rows = list(csv.reader(f))[1:]
    points = {int(r[0]): float(r[1]) for r in rows}
    if anchor is None:
        anchor = (min(points) // (STEP * DAY) + history + 1) * DAY * STEP
    start = max(min(points), anchor - 7 * STEP * DAY)
    stop = min(max(points) + STEP, anchor + STEP * DAY)
    return {
        "start_ms": start,
        "step_ms": STEP,
        "history": (anchor - start) // STEP,
        "values": [points[t] for t in range(start, stop, STEP)],
    }


def workloads(nasa):
    fixtures = MOCK / "fixtures"
    data = {
        name: fixture(fixtures / (name + ".csv"), None, extra)
        for name, extra in [("zanbil", 2), ("elastic-apache", 1), ("worldcup98", 0)]
    }
    if nasa:
        data["nasa"] = fixture(nasa, 805248000000, 0)  # UTC 1995-07-09
    # Eight days of deterministic dense synthetic counts. The last day is scored.
    values = [200 + (i % 1440) // 8 + (i * 17 % 31) + 180 * (i % 239 < 4) for i in range(8 * 1440)]
    data["minute"] = {"start_ms": 1735689600000, "step_ms": 60000, "history": 7 * 1440, "values": values}
    return data


def engine(data, mode, workers, refreshes):
    payload = dict(**data, params=dict(**PARAMS, intervalMode=mode), workers=workers, refreshes=refreshes)
    result = subprocess.run(
        [WORKER],
        input=json.dumps(payload),
        text=True,
        stdout=subprocess.PIPE,
        env=dict(os.environ, RAYON_NUM_THREADS="1"),
        check=True,
    )
    return json.loads(result.stdout.splitlines()[-1])


def matrix(data, conformal=False):
    for name in data:
        modes = ("adaptive",) if name in ("worldcup98", "elastic-apache") else MODES
        for mode in modes:
            yield name, mode, 1
        if conformal:
            yield name, "conformal", 1
        if name == "zanbil":
            yield name, "adaptive", 2
            if conformal:
                yield name, "conformal", 2


def measure(data, destination, repeats, refreshes, conformal=False):
    cases = list(matrix(data, conformal))
    with (destination / "engine.jsonl").open("x") as out:
        for trial in range(repeats):
            # Reverse alternate rounds so the last mode is not always the warmest.
            for name, mode, workers in cases[:: 1 if trial % 2 == 0 else -1]:
                result = engine(data[name], mode, workers, refreshes)
                row = dict(source=name, mode=mode, workers=workers, trial=trial, **result)
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            print(f"Finished round {trial + 1}/{repeats}", flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def quantiles(ms):
    xs = sorted(ms)
    return {
        "n": len(ms),
        "p50_ms": round(statistics.median(xs), 3),
        "p95_ms": round(xs[math.ceil(len(xs) * 0.95) - 1], 3),
        "max_ms": round(xs[-1], 3),
    }


def metadata(data, out, repeats, refreshes):
    def command(*args):
        return subprocess.check_output(args, cwd=ROOT / "rsod", text=True).strip()

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD", "--", "rsod"], cwd=ROOT)
    (out / "rsod.patch").write_bytes(patch)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    inputs = {
        k: {
            "start_ms": v["start_ms"],
            "history": v["history"],
            "step_ms": v["step_ms"],
            "points": len(v["values"]) - v["history"],
            "sha256": hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest(),
        }
        for k, v in data.items()
    }
    meta = {
        "head": command("git", "rev-parse", "HEAD"),
        "patch_sha256": digest(out / "rsod.patch"),
        "rust": command("rustc", "-V"),
        "kernel": platform.release(),
        "cpu": cpu,
        "cpus": len(os.sched_getaffinity(0)),
        "rayon_threads": 1,
        "tick_hz": os.sysconf("SC_CLK_TCK"),
        "worker_sha256": digest(WORKER),
        "lock_sha256": digest(ROOT / "rsod/Cargo.lock"),
        "params": PARAMS,
        "inputs": inputs,
        "repeats": repeats,
        "refreshes": refreshes,
        "runner_sha256": digest(Path(__file__)),
        "example_sha256": digest(ROOT / "rsod/crates/rsod-backend/examples/forecast_perf.rs"),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def summarize(data, out, repeats, refreshes, conformal=False):
    groups = defaultdict(list)
    fingerprints = {}
    signals = {}
    with (out / "engine.jsonl").open() as f:
        for row in map(json.loads, f):
            case = row["source"], row["mode"], row["workers"]
            key = "/".join(case[:2])
            if signals.setdefault(key, row["signals"]) != row["signals"]:
                raise ValueError(f"Inconsistent alert decisions for {case}")
            for phase in row["phases"]:
                for sample in phase["samples"]:
                    k = f"{key}/{sample['points']}"
                    if fingerprints.setdefault(k, sample["digest"]) != sample["digest"]:
                        raise ValueError(f"Forecast, interval or signal mismatch for {k}")
                groups[case, phase["phase"]].append(phase)
    summary = []
    for case in matrix(data, conformal):
        source, mode, workers = case
        for phase in ("cold", "refresh", "append"):
            runs = groups[case, phase]
            ms = [s["ms"] for r in runs for s in r["samples"]]
            if len(runs) != repeats or len(ms) != workers * repeats * (1 if phase == "cold" else refreshes):
                raise ValueError(f"Incomplete measurement for {case} {phase}")
            summary.append(
                dict(
                    source=source,
                    mode=mode,
                    workers=workers,
                    phase=phase,
                    **quantiles(ms),
                    cpu_ms_per_call=round(
                        sum(r["cpu_ticks"] for r in runs) * 1000 / os.sysconf("SC_CLK_TCK") / len(ms), 3
                    ),
                    batch_qps=round(len(ms) * 1000 / sum(r["batch_ms"] for r in runs), 2),
                    rss_mib=round(statistics.median(r["rss_kib"] for r in runs) / 1024, 2),
                    peak_mib=round(max(r["peak_kib"] for r in runs) / 1024, 2),
                    trained=sum(r["trained"] for r in runs),
                    reused=sum(r["reused"] for r in runs),
                    full_window_alerts=int(sum(signals[f"{source}/{mode}"])),
                )
            )
    write_csv(out / "engine.csv", summary)
    (out / "fingerprints.json").write_text(json.dumps(fingerprints, sort_keys=True, indent=2) + "\n")
    return signals


def compare(out, reference):
    current = json.loads((out / "metadata.json").read_text())
    old = json.loads((reference / "metadata.json").read_text())
    # Only NASA is optional. The other four cases must always be present.
    skip_nasa = "nasa" not in current["inputs"] and "nasa" in old["inputs"]
    if skip_nasa:
        print("Skipping optional NASA comparison (no --nasa file supplied)")
        old["inputs"].pop("nasa")
    for key in ("inputs", "params", "refreshes", "rayon_threads"):
        if current[key] != old[key]:
            raise ValueError(f"Changed benchmark setting: {key}")
    expected = json.loads((reference / "fingerprints.json").read_text())
    if skip_nasa:
        expected = {k: v for k, v in expected.items() if not k.startswith("nasa/")}
    if json.loads((out / "fingerprints.json").read_text()) != expected:
        raise ValueError(
            "Forecast output changed. Review predictions, bounds and alerts before comparing latency."
        )

    def read(path):
        with path.open() as f:
            return {tuple(r[k] for k in ("source", "mode", "workers", "phase")): r for r in csv.DictReader(f)}

    for filename in ("engine.csv", "grafana.csv"):
        if not (out / filename).exists() or not (reference / filename).exists():
            continue
        a, b = read(reference / filename), read(out / filename)
        if skip_nasa:
            a = {k: v for k, v in a.items() if k[0] != "nasa"}
        if a.keys() != b.keys():
            raise ValueError(f"Workload mismatch for {filename}")
        rows = []
        for k, row in b.items():
            pct = {}
            for field in ("p50_ms", "p95_ms", "peak_mib"):
                base = float(a[k][field] or 0)
                value = row[field]
                pct[field + "_change_pct"] = (
                    round(100 * (float(value) / base - 1), 2) if base and value else None
                )
            rows.append(dict(case="/".join(k), **pct))
        write_csv(out / ("delta-" + filename), rows)


def grafana_counts(g):
    import base64
    from urllib.request import Request

    auth = os.getenv("GRAFANA_ADMIN_USER", "admin") + ":" + os.environ["GRAFANA_ADMIN_PASSWORD"]
    req = Request(
        g.GRAFANA + "/api/plugins/" + g.ML["type"] + "/metrics",
        headers={"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()},
    )
    with g.OPENER.open(req, timeout=10) as response:
        metrics = dict(
            line.split()[:2] for line in response.read().decode().splitlines() if line.startswith("alert4ml_")
        )
    keys = {
        "trained": 'models_total{algorithm="forecast",event="trained"}',
        "reused": 'models_total{algorithm="forecast",event="reused"}',
        "upstream": "upstream_duration_seconds_count",
        "wait_s": "worker_wait_seconds_sum",
        "upstream_s": "upstream_duration_seconds_sum",
    }
    return {k: float(metrics["alert4ml_" + v]) for k, v in keys.items()}


def grafana(data, out, signals, repeats, refreshes, pid, conformal=False):
    # Requires an isolated instance with the HTTP replay data sources already installed.
    sys.path.insert(0, str(MOCK))
    import grafana_replay as g

    source = "zanbil"
    start = data["start_ms"] + STEP * data["history"]
    n = len(data["values"]) - data["history"]
    run = time.time_ns()
    groups = defaultdict(list)

    def query(uid, mode, points):
        up = g.upstream(source, STEP)
        up["root_selector"] = f"$[time >= {data['start_ms']}]"
        q = g.detector(source, STEP, 21, "alert_signal")
        q.update(
            rawQuery=up,
            targets=[up],
            detectType="forecast",
            supportDetect="machine_learning",
            historyTimeRange={"durationMs": 7 * DAY * STEP},
            hyperParams=dict(**PARAMS, intervalMode=mode),
        )
        q["uniqueKeys"]["dashboardUid"] = uid
        t0 = time.perf_counter_ns()
        (frame,) = g.frames(q, start, start + points * STEP)
        ms = (time.perf_counter_ns() - t0) / 1e6
        times, values = frame["data"]["values"]
        if (
            times != list(range(start, start + points * STEP, STEP))
            or values != signals[f"{source}/{mode}"][:points]
        ):
            raise ValueError(f"Grafana signal mismatch for {mode} at {points} points")
        return ms

    info = {
        "version": g.api("health")["version"],
        "source": source,
        "trials": repeats,
        "refreshes": refreshes,
    }
    (out / "grafana.json").write_text(json.dumps(info, indent=2) + "\n")
    cases = [(mode, w) for src, mode, w in matrix([source], conformal) if src == source]
    # Initialize the plugin and HTTP history cache outside the timed workload.
    query(f"init-{run}", "standard", n)

    def batches():
        for trial in range(repeats):
            for mode, workers in cases[:: 1 if trial % 2 == 0 else -1]:
                ids = [f"perf-{run}-{trial}-{mode[0]}{workers}{i}" for i in range(workers)]
                yield trial, mode, ids, "cold", [n]
                yield trial, mode, ids, "refresh", [n] * refreshes
                yield trial, mode, ids, "append", range(n - refreshes + 1, n + 1)
        # A fixed set of dashboards avoids model-store churn from new IDs.
        for mode, workers in cases:
            if mode not in ("adaptive", "conformal"):
                continue
            ids = [f"steady-{run}-{mode}-{workers}-{i}" for i in range(workers)]
            for uid in ids:
                query(uid, mode, n)
            for trial in range(repeats):
                yield trial, mode, ids, "steady", [n] * refreshes

    with (out / "grafana.jsonl").open("x") as raw, ThreadPoolExecutor(2) as pool:
        for trial, mode, ids, phase, sizes in batches():
            workers = len(ids)
            before = grafana_counts(g)
            ms = []
            for length in sizes:
                jobs = [pool.submit(query, uid, mode, length) for uid in ids]
                ms.extend(job.result() for job in jobs)
            delta = {k: v - before[k] for k, v in grafana_counts(g).items()}
            memory = {}
            if pid:
                status = Path(f"/proc/{pid}/status").read_text().splitlines()
                memory = {
                    s.split(":")[0]: int(s.split()[1]) for s in status if s.startswith(("VmRSS:", "VmHWM:"))
                }
            row = dict(
                source=source,
                mode=mode,
                phase=phase,
                workers=workers,
                trial=trial,
                ms=ms,
                **delta,
                **memory,
            )
            groups[mode, workers, phase].append(row)
            print(json.dumps(row), file=raw, flush=True)
    summary = []
    for (mode, workers, phase), rows in groups.items():
        times = [v for r in rows for v in r["ms"]]
        counts = {key: int(sum(r[key] for r in rows)) for key in ("trained", "reused", "upstream")}
        summary.append(
            dict(
                source=source,
                mode=mode,
                workers=workers,
                phase=phase,
                **quantiles(times),
                **counts,
                upstream_ms_per_call=round(1000 * sum(r["upstream_s"] for r in rows) / len(times), 3),
                wait_ms_per_call=round(1000 * sum(r["wait_s"] for r in rows) / len(times), 3),
                peak_mib=round(max(r["VmHWM"] for r in rows) / 1024, 2) if pid else None,
            )
        )
    write_csv(out / "grafana.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new result directory")
    parser.add_argument("--nasa", type=Path, help="Optional NASA requests CSV at five-minute resolution")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--refreshes", type=int, default=3, help="Refresh and advancing queries per trial")
    parser.add_argument(
        "--grafana", action="store_true", help="Query a preconfigured HTTP replay test instance"
    )
    parser.add_argument("--plugin-pid", type=int, help="Local plugin PID for optional Grafana process memory")
    parser.add_argument("--compare", type=Path, help="Previous result directory")
    parser.add_argument("--conformal", action="store_true", help="Include Conformal refreshes and appends")
    parser.add_argument("--auto-lags", action="store_true", help="Benchmark automatic lag selection")
    args = parser.parse_args()
    if args.auto_lags:
        PARAMS["autoLags"] = True
    if args.repeats < 1 or not 1 <= args.refreshes < 264:
        parser.error("Use positive repeats and 1 to 263 refreshes")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    data = workloads(args.nasa)
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "-p", "rsod-backend", "--example", "forecast_perf"],
        cwd=ROOT / "rsod",
        check=True,
    )
    metadata(data, out, args.repeats, args.refreshes)
    measure(data, out, args.repeats, args.refreshes, args.conformal)
    signals = summarize(data, out, args.repeats, args.refreshes, args.conformal)
    if args.grafana:
        grafana(data["zanbil"], out, signals, args.repeats, args.refreshes, args.plugin_pid, args.conformal)
    if args.compare:
        compare(out, args.compare)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
