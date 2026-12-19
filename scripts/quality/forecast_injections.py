"""Compare Forecast settings on paired, five-minute HTTP injections."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

from evaluate import BIN, FIXTURES, ROOT, write_csv
from metrics import ratio

MODES = ("adaptive", "conformal")
FILTERS = ("adaptive", "tuned", "confirmed")


def summarize(trials, sources, modes=MODES):
    """Reject missing, duplicated or misaligned pairs before computing any rates."""
    outcomes = {mode: {} for mode in modes}
    controls = {mode: {} for mode in modes}
    for row in trials:
        params = row["params"]
        mode = params["intervalMode"]
        if mode not in MODES:
            raise ValueError("Unexpected interval mode")
        if modes == FILTERS and mode == "adaptive":
            if params.get("volatilityScaling") and params.get("tolerancePct") == 1:
                mode = {1: "tuned", 2: "confirmed"}.get(params.get("confirmPoints"))
            elif params.get("confirmPoints", 1) != 1 or params.get("tolerancePct") or params.get("volatilityScaling"):
                raise ValueError("Unexpected baseline settings")
        source = row["source"]
        if mode not in modes or row["config"] != f"forecast-{mode}" or source not in sources:
            raise ValueError("Unexpected detector or input")
        start = row["start"]
        original = row["control"]
        if len(original) != 12 or not set(original) <= {0, 1} or start % (12 * BIN):
            raise ValueError("Expected a complete UTC hour of decisions")
        # Both NASA windows refer to the same source file. Different
        # lookback lengths must never count a control hour twice.
        if source in ("nasa", "nasa-late"):
            other = "nasa" if source == "nasa-late" else "nasa-late"
            if (other, start) in controls[mode]:
                raise ValueError("Overlapping NASA windows")
        for i, signal in enumerate(original):
            key = source, start + BIN * i
            if key in controls[mode]:
                raise ValueError("Duplicate control")
            controls[mode][key] = signal
        for event in row["events"]:
            a, b, test = event["start"], event["end"], event["signals"]
            if len(test) != 12 or not set(test) <= {0, 1} or not 0 <= a < b <= 12:
                raise ValueError("Incomplete intervention")
            if test[:a] != original[:a]:
                raise ValueError("Future data changed the control prefix")
            key = source, start + BIN * a, start + BIN * b, event["kind"]
            if key in outcomes[mode]:
                raise ValueError("Duplicate event")
            outcomes[mode][key] = next(
                (5 * (i - a + 1) for i in range(a, b) if original[i] == 0 and test[i] == 1), None
            )
    for entries in (outcomes, controls):
        if any(entries["adaptive"].keys() != entries[m].keys() for m in modes[1:]):
            raise ValueError("The modes evaluated different windows")
        if {key[0] for key in entries["adaptive"]} != set(sources):
            raise ValueError("Missing replay source")
    results = []
    for mode in modes:
        for source in [*sources, "all"]:
            groups = defaultdict(list)
            for (src, _, _, kind), delay in outcomes[mode].items():
                if source in ("all", src):
                    groups[kind].append(delay)
                    groups["all"].append(delay)
            alerts = {(src, t) for (src, t), flag in controls[mode].items()
                      if flag and source in ("all", src)}
            for kind, times in sorted(groups.items()):
                hits = sorted(t for t in times if t is not None)
                results.append(dict(
                    source=source, mode=mode, kind=kind, events=len(times), hits=len(hits),
                    hit_rate=ratio(len(hits), len(times)),
                    p95_minutes=hits[math.ceil(.95 * len(hits)) - 1] if hits else None,
                    control_points=sum(source in ("all", src) for src, _ in controls[mode]),
                    alert_points=len(alerts),
                    episodes=sum((src, t - BIN) not in alerts for src, t in alerts),
                ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nasa", type=Path, help="Optional NASA five-minute request CSV")
    parser.add_argument("--filters", action="store_true",
                        help="Compare original Adaptive, widened bands, and two consecutive detections")
    args = parser.parse_args()
    out = args.output.resolve()
    paths = {"zanbil": FIXTURES / "zanbil.csv"}
    sources = ["zanbil"]
    if args.nasa:
        paths["nasa"] = args.nasa.resolve()
        sources.extend(["nasa", "nasa-late"])
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "rsod-backend",
                    "--example", "http_eval"], cwd=ROOT / "rsod", check=True)
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "trials.jsonl"
    cmd = [ROOT / "rsod/target/release/examples/http_eval", raw,
           "--forecast-filters" if args.filters else "--forecast-pairs"]
    if args.nasa:
        cmd.append(paths["nasa"])
    subprocess.run(cmd, check=True)
    with raw.open() as f:
        results = summarize(map(json.loads, f), sources, FILTERS if args.filters else MODES)
    write_csv(out / "metrics.csv", results)
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
    for row in results:
        if row["kind"] == "all":
            print(row)


if __name__ == "__main__":
    main()
