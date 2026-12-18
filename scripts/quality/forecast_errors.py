"""One-step errors over the same rolling UTC anchors as forecast_quality."""

import csv
import math
from statistics import mean

DAY_MS = 86_400_000


def http_cases(root, nasa=None):
    paths = {name: root / "scripts/mock-metrics/fixtures" / f"{name}.csv"
             for name in ("zanbil", "elastic-apache", "worldcup98")}
    if nasa:
        paths["nasa"] = nasa
    for name, path in paths.items():
        with path.open() as f:
            rows = list(csv.reader(f))[1:]
        times = [int(row[0]) for row in rows]
        values = [float(row[1]) for row in rows]
        warmup = 7 if name == "nasa" else 1
        start = (times[0] // DAY_MS + warmup) * DAY_MS
        first = next(i for i, t in enumerate(times) if t >= start)
        yield "http", name, dict(
            times=times, values=values, first=first, step_ms=300_000, periods="24h,7d"
        ), [None] * (len(times) - first)


def errors(inputs, blocks):
    """Use only adjacent training pairs for the nonseasonal MASE denominator."""
    times, values = inputs["times"], inputs["values"]
    n = scaled_n = 0
    absolute = squares = weight = scaled = 0.
    for block in blocks:
        pos = block["pos"]
        anchor = times[pos] // DAY_MS * DAY_MS
        begin = pos
        while begin and times[begin - 1] >= anchor:
            begin -= 1
        start = begin - block["history"]
        if start < 0 or len(block["pred"]) != len(block["s"]):
            raise ValueError("Misaligned prediction history")
        differences = [
            abs(values[i] - values[i - 1]) for i in range(start + 1, begin)
            if times[i] - times[i - 1] == inputs["step_ms"]
        ]
        scale = mean(differences) if differences else None
        for i, (pred, signal) in enumerate(zip(block["pred"], block["s"]), pos):
            if pred is None or not math.isfinite(pred) or signal is None:
                continue
            diff = abs(values[i] - pred)
            n += 1
            absolute += diff
            squares += diff * diff
            weight += abs(values[i])
            if scale:
                scaled_n += 1
                scaled += diff / scale
    return dict(
        points=len(values) - inputs["first"], scored=n, scaled=scaled_n,
        mae=absolute / n if n else None, rmse=math.sqrt(squares / n) if n else None,
        wape=absolute / weight if weight else None, mase=scaled / scaled_n if scaled_n else None,
    )


def report(out, results):
    rows = []
    for group, name, metrics in results:
        rows.append(dict(group=group, source=name, **metrics["errors"]))
    for group in dict.fromkeys(r["group"] for r in rows):
        series = [r for r in rows if r["group"] == group]
        summary = dict(group=group, source="macro")
        for key in ("points", "scored", "scaled"):
            summary[key] = sum(r[key] for r in series)
        # Different units. Only compare scale-free metrics across series.
        for key in ("wape", "mase"):
            valid = [r[key] for r in series if r[key] is not None]
            summary[key] = mean(valid) if valid else None
        rows.append(summary)
        print(summary)
    with (out / "errors.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def intervals(inputs, blocks, labels):
    """Score visible bands and unfiltered conformal bands on identical timestamps."""
    rows = []
    for block in blocks:
        info = (block.get("diagnostics") or {}).get("conformal")
        radius = info["horizons"][0]["radius"] if info and not info["fallback"] else None
        for j, flag in enumerate(block["s"]):
            if flag is None:
                continue
            pos = block["pos"] + j
            x = inputs["values"][pos]
            lo, hi = block["lo"][j], block["hi"][j]
            if not lo <= hi or (not lo <= x <= hi and not flag):
                raise ValueError("Forecast bounds and alarm disagree")
            y = labels[pos - inputs["first"]]
            rows.append((x, y, lo, hi, block["pred"][j], radius))
    return rows


def interval_report(out, results):
    rows = []
    for group in dict.fromkeys(g for g, _, _ in results):
        cases = [(name, r["intervals"]) for g, name, r in results if g == group]
        for name, points in cases + [("micro", [p for _, case in cases for p in case])]:
            for subset in ("all", "normal"):
                selected = [p for p in points if subset == "all" or p[1] == 0]
                if not selected:
                    continue
                calibrated = [p for p in selected if p[5] is not None]
                for kind, samples in (("display", selected), ("conformal", calibrated)):
                    if not samples:
                        continue
                    # All fixtures use the non-negative default.
                    bands = [(x, lo, hi) if kind == "display" else (x, max(0., p - r), p + r)
                             for x, _, lo, hi, p, r in samples]
                    hits = sum(lo <= x <= hi for x, lo, hi in bands)
                    rows.append(dict(
                        group=group, source=name, subset=subset, band=kind, valid=len(selected),
                        scored=len(bands), inside=hits, interval_coverage=hits / len(bands),
                        mean_width=mean(hi - lo for _, lo, hi in bands) if name != "micro" else None,
                    ))
    if rows:
        with (out / "intervals.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
