"""Offline, label-free timeStack center selection and paired signal evaluation."""

import argparse
import math
import random
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import median

from dynamics_eval import DAY, WORKER, write_csv
from dynamics_incidents import series
from dynamics_kpi import REDUCE, decisions, finals, measure, summarize
from metrics import ratio, runs

SLOW = ("weekly", "trend")
ALL = (*SLOW, "level", "adjusted")
HOUR = DAY // 24


def trend_offset(levels):
    """Project seven completed daily medians one day ahead with a Theil-Sen line."""
    if len(levels) != 7 or None in levels:
        return None
    slope = median((levels[j] - levels[i]) / (j - i) for j in range(7) for i in range(j))
    projected = median(x + (7-i)*slope for i, x in enumerate(levels))
    return projected - median(levels)


def choose(history, candidates):
    """Compare only matched points. Require at least five winning days in the last seven."""
    best, gain = "stack", 0.
    for model in candidates:
        losses = [day[model] for day in history if model in day]
        if sum(a < b for a, b in losses) < 5:
            continue
        ref = sum(b for _, b in losses)
        improvement = (ref - sum(a for a, _ in losses)) / ref
        if improvement >= .10 and improvement > gain:
            best, gain = model, improvement
    return best


def tails(days, model):
    """Empirical 1% and 99% signed residual quantiles, at least two samples per tail."""
    errors = sorted(e for day in days for e in day.get(model, ()))
    if len(errors) < 200:
        return None
    return errors[math.ceil(.01*len(errors))-1], errors[math.ceil(.99*len(errors))-1]


def selection(times, values, centers, step):
    """Emit each row before updating with the last observation in its UTC slot."""
    if step <= 0 or HOUR % step:
        raise ValueError("Expected a detection step dividing one hour")
    if len(times) != len(values) or len(values) != len(centers):
        raise ValueError("Misaligned prediction inputs")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Expected ordered millisecond timestamps")

    n, h = DAY // step, HOUR // step
    recent = deque()
    days, levels, losses, calibration = {}, {}, {}, {}
    i = 0
    while i < len(times):
        day = times[i] // DAY
        prior = [losses.get(d, {}) for d in range(day-7, day)]
        slow, fast = choose(prior, SLOW), choose(prior, ALL)
        band = tails((calibration.get(d, {}) for d in range(day-7, day)), fast)
        offset = trend_offset([levels.get(d) for d in range(day-7, day)])
        week, fortnight = days.get(day-7, {}), days.get(day-14, {})
        actual = {}
        errors = {k: [0., 0., 0] for k in ALL}
        signed = {k: [] for k in ALL}
        while i < len(times) and times[i] // DAY == day:
            slot = times[i] // step
            phase = slot % n
            center = centers[i]
            while recent and recent[0][0] < slot - h:
                recent.popleft()
            predictions = {"stack": center}
            if center is not None:
                if phase in week and phase in fortnight:
                    predictions["weekly"] = (week[phase]+fortnight[phase])/2
                if offset is not None:
                    predictions["trend"] = center + offset
                if len(recent) >= .75*h:
                    predictions["level"] = median(x for _, x, _ in recent)
                    residuals = [e for _, _, e in recent if e is not None]
                    if len(residuals) >= .75*h:
                        predictions["adjusted"] = center + median(residuals)

            # All decisions within a slot see the same prediction, including jittered inputs.
            while i < len(times) and times[i] // step == slot:
                if centers[i] != center:
                    raise ValueError("timeStack must use UTC interval alignment")
                yield day, slow, fast, band, predictions
                i += 1
            x = values[i-1]
            if x is None or not math.isfinite(x):
                continue
            actual[phase] = x
            recent.append((slot, x, None if center is None else x-center))
            if center is not None:
                for k, err in errors.items():
                    if k in predictions:
                        signed[k].append(x-predictions[k])
                        err[0] += abs(x-predictions[k])
                        err[1] += abs(x-center)
                        err[2] += 1

        losses[day] = {k: (a, b) for k, (a, b, size) in errors.items() if size >= .75*n}
        calibration[day] = {k: signed[k] for k in losses[day]}
        levels[day] = median(actual.values()) if len(actual) >= .75*n else None
        days[day] = actual
        for store, keep in ((days, 14), (levels, 7), (losses, 7), (calibration, 7)):
            for old in list(store):
                if old <= day-keep:
                    del store[old]


def widened(flag, x, lo, hi, shift):
    """Take the union envelope. Preserve null decisions and every original normal."""
    if flag != 1:
        return flag
    return int(x < lo + min(0., shift) or x > hi + max(0., shift))


def guarded_shift(times, flags, centers, lo, hi, step):
    """Require an entire clean preceding hour. Do not inspect the current decision."""
    h = HOUR // step
    clean = 0
    i = 0
    while i < len(times):
        slot = times[i] // step
        if i and slot != times[i-1] // step + 1:
            clean = 0
        accepted = True
        while i < len(times) and times[i] // step == slot:
            if clean >= h and None not in (centers[i], lo[i], hi[i]):
                yield (lo[i]-centers[i])*.25, (hi[i]-centers[i])*.25
            else:
                yield 0., 0.
            accepted &= flags[i] == 0
            i += 1
        clean = clean+1 if accepted else 0


def predict(worker, inputs):
    times, values, first = (inputs[k] for k in ("times", "values", "first"))
    # 14 days of weekly lags + 7 days of validation. Align context to UTC,
    # including the entire first visible day's hidden prefix.
    start = bisect_left(times, (times[first] // DAY - 21)*DAY)
    flags, blocks = decisions(worker, dict(inputs, first=start), REDUCE)
    centers, lo, hi = ([x for b in blocks for x in b[k]] for k in ("pred", "lo", "hi"))
    variants = {k: ([], []) for k in ("reduce", "level", "slow", "adaptive", "guarded", "calibrated")}
    schedule = {}
    stream = selection(times[start:], values[start:], centers, inputs["step_ms"])
    limits = guarded_shift(times[start:], flags, centers, lo, hi, inputs["step_ms"])
    for j, ((day, slow, fast, band, predictions), (lower, upper)) in enumerate(zip(stream, limits, strict=True)):
        if start+j < first:
            continue
        schedule[day] = (slow, fast)
        for mode, selected in (("reduce", "stack"), ("level", "level"), ("slow", slow),
                               ("adaptive", fast), ("guarded", fast)):
            base = centers[j]
            center = predictions.get(selected, base)
            delta = center-base if base is not None else 0.
            if mode == "guarded" and base is not None:
                delta = max(lower, min(upper, delta))
                center = base + delta
            signal = widened(flags[j], values[start+j], lo[j], hi[j], delta)
            variants[mode][0].append(signal)
            variants[mode][1].append(center)
        # A guarded suppression also needs support from the candidate's own
        # historical error distribution. Otherwise keep the timeStack alarm.
        signal = flags[j]
        if signal == 1 and band is not None and fast in predictions:
            error = values[start+j] - predictions[fast]
            if band[0] <= error <= band[1]:
                signal = variants["guarded"][0][-1]
        variants["calibrated"][0].append(signal)
        variants["calibrated"][1].append(variants["guarded"][1][-1])
    return variants, schedule


def evaluate(inputs, labels, variants, nab):
    first = inputs["first"]
    times, values = inputs["times"][first:], inputs["values"][first:]
    base, _ = variants["reduce"]
    for mode, (flags, center) in variants.items():
        if any(a != b and (a, b) != (1, 0) for a, b in zip(base, flags, strict=True)):
            raise ValueError(f"New alarm or changed validity for {mode}")
        counts = measure(flags, labels, times, inputs["step_ms"], base,
                         event_ranges=runs(labels) if nab else None)
        error = sum(abs(x-c) for x, c, y, s in zip(values, center, labels, flags, strict=True)
                    if y == 0 and s is not None)
        yield mode, counts, error


def experiment(worker, cases, nab):
    by_mode = defaultdict(list)
    rows, choices, gains = [], [], defaultdict(list)
    for key, inputs, labels in cases:
        print(key, flush=True)
        variants, schedule = predict(worker, inputs)
        for day, (slow, fast) in schedule.items():
            choices.append(dict(source=key, utc_ms=day*DAY, slow=slow, adaptive=fast))
        for mode, counts, error in evaluate(inputs, labels, variants, nab):
            if mode == "reduce":
                reference_error = error
            gain = ratio(reference_error-error, reference_error)
            if gain is not None:
                gains[mode].append(gain)
            by_mode[mode].append(counts)
            rows.append(dict(**summarize(key, mode, [counts]), normal_mae=error/counts["normal"]
                             if counts["normal"] else None, relative_gain=gain))
    summary = []
    for mode, group in by_mode.items():
        improved = sum(g > 0 for g in gains[mode])
        worse = sum(g < 0 for g in gains[mode])
        more_starts = sum(a["false_starts"] > b["false_starts"] for a, b in zip(group, by_mode["reduce"]))
        summary.append(dict(**summarize("micro", mode, group),
                            median_mae_gain=median(gains[mode]) if gains[mode] else None,
                            improved=improved, worse=worse, more_false_starts=more_starts))
    return rows, summary, choices


def stress(worker):
    """A six-hour fault follows 23 days of history. Keep the true underlying center."""
    rows = []
    for minutes in (1, 5):
        n = 1440 // minutes
        step = minutes * 60000
        for shape in ("daily", "weekly", "trend", "correlated"):
            for seed in range(8):
                rng = random.Random(612400+seed)
                truth, values, noise = [], [], 0.
                rho = .99**minutes if shape == "correlated" else 0.
                for i in range(24*n):
                    x = 100 + 10*math.sin(math.tau*i/n)
                    if shape == "weekly":
                        x += 12*math.sin(math.tau*(i//n)/7)
                    if shape == "trend":
                        x += i/n
                    noise = rho*noise + math.sqrt(1-rho*rho)*rng.gauss(0, 1)
                    truth.append(x)
                    values.append(x+noise)
                a, b = n//2, 3*n//4
                for j in range(a, b):
                    values[23*n+j] += 12 if seed % 2 else -12
                inputs = dict(times=[i*step for i in range(24*n)], values=values, first=23*n, step_ms=step)
                variants, schedule = predict(worker, inputs)
                for mode, (flags, centers) in variants.items():
                    if None in flags:
                        raise ValueError("Missing synthetic decision")
                    mae = sum(abs(c-x) for j, (c, x) in enumerate(zip(centers, truth[-n:], strict=True))
                              if not a <= j < b) / (n - b + a)
                    rows.append(dict(shape=shape, minutes=minutes, seed=seed, mode=mode,
                                     selected=schedule[23][1], normal_mae=round(mae, 6),
                                     fp=sum(flags[:a])+sum(flags[b:]), tp=sum(flags[a:b]),
                                     fault_points=b-a, last_hour_tp=sum(flags[b-n//24:b])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--finals", type=Path, required=True)
    parser.add_argument("--nab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "stress.csv", stress(args.worker))
    kpis = ((key, inputs, labels) for key, inputs, labels, _ in finals(args.finals))
    for name, cases in (("kpi", kpis), ("nab", series(args.nab))):
        rows, summary, choices = experiment(args.worker, cases, name == "nab")
        write_csv(args.output / f"{name}-series.csv", rows)
        write_csv(args.output / f"{name}-summary.csv", summary)
        write_csv(args.output / f"{name}-choices.csv", choices)
        print(name, Counter(row["adaptive"] for row in choices))


if __name__ == "__main__":
    main()
