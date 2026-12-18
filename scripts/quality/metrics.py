"""Point labels, events and observation coverage use different denominators."""

from itertools import groupby
from statistics import mean


def average(values):
    return round(mean(values), 3) if values else None


def ratio(n, d):
    return round(n / d, 6) if d else None


def runs(bits):
    for active, group in groupby(enumerate(bits), lambda item: item[1]):
        if active:
            indices = [i for i, _ in group]
            yield indices[0], indices[-1] + 1


def labeled(signals, labels, step):
    """None is unreviewed in labels, unavailable in signals. Never impute normal."""
    if len(signals) != len(labels) or not set(labels + signals) <= {0, 1, None}:
        raise ValueError("Expected aligned binary labels and decisions")
    pairs = [(s, y) for s, y in zip(signals, labels) if s is not None and y is not None]
    tp, fp, fn = (pairs.count(key) for key in [(1, 1), (1, 0), (0, 1)])
    # A false alert is a new run starting during a reviewed normal interval.
    starts = sum(labels[a] == 0 for a, _ in runs([s == 1 for s in signals]))
    events = list(runs([y == 1 for y in labels]))
    delays, recoveries = [], []
    for a, b in events:
        first = next((i for i in range(a, b) if signals[i] == 1), None)
        if first is None:
            continue
        delays.append((first - a + 1) * step)
        for i in range(b, len(labels)):
            if labels[i] != 0 or signals[i] is None:
                break
            if signals[i] == 0:
                recoveries.append((i - b + 1) * step)
                break
    known = len(labels) - labels.count(None)
    return {
        "reviewed": known,
        "valid": len(pairs),
        "coverage": ratio(len(pairs), known),
        "tp": tp,
        "fp": fp,
        "false_positive_rate": ratio(fp, pairs.count((0, 0)) + fp),
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_starts": starts,
        "false_alerts_per_day": ratio(starts * 1440, len(pairs) * step),
        "events": len(events),
        "hits": len(delays),
        "event_recall": ratio(len(delays), len(events)),
        "mttd_min": average(delays),
        "recovered": len(recoveries),
        "recovery_min": average(recoveries),
    }


def paired(rows):
    """Compare each intervention with the exact same raw window and model."""
    by_kind = {}
    for row in rows:
        for event in row["events"]:
            kind = event["kind"]
            if kind == "missing":
                continue
            a, b, test = event["start"], event["end"], event["signals"]
            original = row["control"]
            if len(test) != len(original) or not 0 <= a < b <= len(test):
                raise ValueError("Invalid trial alignment")
            stats = by_kind.setdefault(
                kind, {"events": 0, "raw_hits": 0, "delays": [], "recoveries": [], "valid": 0, "points": 0}
            )
            stats["events"] += 1
            stats["raw_hits"] += 1 in test[a:b]
            stats["points"] += b - a
            stats["valid"] += sum(test[i] is not None and original[i] is not None for i in range(a, b))
            first = next((i for i in range(a, b) if test[i] == 1 and original[i] == 0), None)
            if first is None:
                continue
            stats["delays"].append((first - a + 1) * 5)
            for i in range(b, len(test)):
                if test[i] is None:
                    break
                if test[i] == 0:
                    stats["recoveries"].append((i - b + 1) * 5)
                    break
    control = [s for row in rows for s in row["control"]]
    # Keep runs across hour boundaries. Unavailable observations break a run.
    lengths = [b - a for a, b in runs([s == 1 for s in control])]
    for kind, counts in by_kind.items():
        delays = counts["delays"]
        recoveries = counts["recoveries"]
        yield {
            "kind": kind,
            "hours": len(rows),
            "alert_hours": sum(1 in r["control"] for r in rows),
            "alert_points": control.count(1),
            "episodes": len(lengths),
            "two_plus": sum(n >= 2 for n in lengths),
            "three_plus": sum(n >= 3 for n in lengths),
            "raw_hits": counts["raw_hits"],
            "control_coverage": ratio(len(control) - control.count(None), len(control)),
            "event_coverage": ratio(counts["valid"], counts["points"]),
            "events": counts["events"],
            "hits": len(delays),
            "detection_rate": ratio(len(delays), counts["events"]),
            "first_bin": delays.count(5),
            "mttd_min": average(delays),
            "recovered": len(recoveries),
            "recovery_min": average(recoveries),
        }
