"""Compare two preconfigured model stores on an isolated HTTP replay Grafana."""
import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/mock-metrics"))
import grafana_replay as g  # noqa: E402

STEP = 300_000
CADENCE = 10_800_000
START = 1_548_493_200_000  # Two complete three-hour windows within the Zanbil fixture.
STORES = ("sqlite", "postgres")
PHASES = {"cold": (18, 0), "refresh": (0, 18), "roll": (1, 17)}


def login():
    # Time an authenticated dashboard session, excluding the password check.
    client = build_opener(ProxyHandler({}), HTTPCookieProcessor())
    data = {"user": os.getenv("GRAFANA_ADMIN_USER", "admin"),
            "password": os.environ["GRAFANA_ADMIN_PASSWORD"]}
    req = Request(g.GRAFANA + "/login", json.dumps(data).encode(),
                  {"Content-Type": "application/json"})
    with client.open(req, timeout=10) as response:
        response.read()
    return client


def counters(client):
    url = g.GRAFANA + "/api/plugins/" + g.ML["type"] + "/metrics"
    with client.open(url, timeout=10) as response:
        metrics = dict(line.split()[:2] for line in response.read().decode().splitlines()
                       if line.startswith("alert4ml_models_total"))
    return tuple(int(metrics[f'alert4ml_models_total{{algorithm="kmeans_window",event="{e}"}}'])
                 for e in ("trained", "reused"))


def query(client, store, uid, phase, probe):
    q = g.detector("zanbil", STEP, 1, "alert_signal")
    q["datasource"] = dict(g.ML, uid="kmeans-" + store)
    q["uniqueKeys"]["dashboardUid"] = uid
    q["historyTimeRange"] = {"durationMs": 60 * 3600000}
    q["hyperParams"] = dict(seed=42, persistModel=True, v2=dict(profile="metric", noiseFilter=True))
    start = START + (CADENCE if phase == "roll" else 0)
    body = {"queries": [q], "from": str(start), "to": str(start + CADENCE)}
    req = Request(g.GRAFANA + "/api/ds/query", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    if probe:
        before = counters(client)
    begin = time.perf_counter_ns()
    with client.open(req, timeout=30) as response:
        result = json.load(response)["results"]["A"]
    ms = (time.perf_counter_ns() - begin) / 1e6
    if result.get("error"):
        raise ValueError(result["error"])
    (frame,) = result["frames"]
    if probe:
        delta = tuple(b - a for a, b in zip(before, counters(client)))
        if delta != PHASES[phase]:
            raise ValueError(f"{store}/{phase} trained/reused {delta}, expected {PHASES[phase]}")
    times, signal = frame["data"]["values"]
    if (times != list(range(start, start + CADENCE, STEP)) or len(signal) != len(times)
            or not set(signal) <= {0, 1}):
        raise ValueError(f"Missing or invalid {store}/{phase} output")
    return ms, signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--per-query-counters", action="store_true",
                        help="Also poll metrics around every timed query to diagnose cache behavior")
    parser.add_argument("--max-overhead", type=float, default=0.10)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/kmeans-grafana")
    args = parser.parse_args()
    if args.rounds < 1 or not math.isfinite(args.max_overhead) or args.max_overhead < 0:
        parser.error("Expected positive rounds and nonnegative overhead")
    for store in STORES:
        ds = "datasources/uid/kmeans-" + store
        cfg = g.api(ds)
        if (cfg["type"] != g.ML["type"] or cfg["jsonData"].get("trialMode") != (store == "sqlite")
                or g.api(ds + "/health")["status"] != "OK"):
            raise ValueError(f"Check {store} datasource settings")
    args.output.mkdir(parents=True, exist_ok=True)
    run = time.time_ns()
    client = login()
    samples = defaultdict(list)
    expected = {}
    with (args.output / "samples.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", "store", "phase", "ms", "signal"])
        for i in range(args.rounds + 1):
            probe = i == 0 or args.per_query_counters
            if i == 1:
                before = counters(client)
            for phase in PHASES:
                for store in STORES if i % 2 == 0 else STORES[::-1]:
                    ms, signal = query(client, store, f"km-{run}-{i}", phase, probe)
                    window = "roll" if phase == "roll" else "cold"
                    if signal != expected.setdefault(window, signal):
                        raise ValueError(f"Signal changed for {store}/{phase} in round {i}")
                    if i:
                        samples[store, phase].append(ms)
                        writer.writerow([i, store, phase, ms, "".join(map(str, signal))])
    # Scraping around every short request can change scheduling and introduce
    # a two-mode latency distribution. Audit individual phases on warmup and
    # verify the total amount of model work across the timed run.
    delta = tuple(b - a for a, b in zip(before, counters(client)))
    expected_counts = tuple(sum(ns) * len(STORES) * args.rounds for ns in zip(*PHASES.values()))
    if delta != expected_counts:
        raise ValueError(f"Unexpected window counts {delta}, expected {expected_counts}")
    write_report(args.output, samples, args.rounds, args.max_overhead)


def write_report(output, samples, rounds, max_overhead):
    failed = []
    with (output / "grafana.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["phase", "samples", "quantile", "sqlite_ms", "postgres_ms", "overhead_pct"])
        for phase in PHASES:
            for name, quantile in [("p50", statistics.median),
                                   ("p95", lambda x: sorted(x)[math.ceil(len(x) * .95) - 1])]:
                a, b = (quantile(samples[store, phase]) for store in STORES)
                writer.writerow([phase, rounds, name, f"{a:.4f}", f"{b:.4f}", f"{100*(b/a-1):.2f}"])
                print(f"{phase} {name} SQLite {a:.3f} ms PG {b:.3f} ms {b/a-1:+.1%}")
                if b > a * (1 + max_overhead):
                    failed.append(f"{phase}/{name}")
    if failed:
        raise SystemExit("Over budget: " + ", ".join(failed))


if __name__ == "__main__":
    main()
