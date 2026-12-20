"""Paired replay for sustained level shifts. Only raw observations enter the model."""

import argparse
import math
import random
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import median

from dynamics_eval import DAY, WORKER, clean_history, real_cases, replay, unpack, write_csv
from dynamics_incidents import series
from dynamics_kpi import REDUCE, decisions, finals, measure, summarize
from dynamics_scale import regression
from metrics import runs


def predictions(worker, inputs, stack, direction, days=49):
    blocks, _ = replay(worker, inputs, ("stack", days, 2), time_stack=dict(stack, protectLevelShift=direction))
    return unpack(inputs, blocks)[0], blocks


def paired(worker, inputs, stack, direction, old=None):
    flags, base = decisions(worker, inputs, stack)
    if old and (flags, base) != decisions(old, inputs, stack):
        raise ValueError("Disabling level protection changed the original model")
    result, fixed = predictions(worker, inputs, stack, direction)
    if any((a is None) != (b is None) for a, b in zip(flags, result, strict=True)):
        raise ValueError("Decision availability changed")
    return flags, base, result, fixed


def benchmark(args, cases, name):
    rows, failures = [], []
    groups = defaultdict(list)
    for key, inputs, labels in cases:
        print(name, key, flush=True)
        ts = inputs["times"][inputs["first"]:]
        for config, stack in (("default", {}), ("reduce", REDUCE)):
            ref, base, high, upper = paired(args.worker, inputs, stack, "high", args.before)
            low, lower = predictions(args.worker, inputs, stack, "low")
            for method, flags, candidate in (("before", ref, base), ("high", high, upper), ("low", low, lower)):
                if any((a is None) != (b is None) for a, b in zip(flags, ref, strict=True)):
                    raise ValueError("Decision availability changed")
                changed = sum(a != b for u, v in zip(base, candidate, strict=True)
                              for a, b in zip(u["pred"], v["pred"], strict=True))
                r = measure(flags, labels, ts, inputs["step_ms"], ref,
                            event_ranges=runs(labels) if name == "nab" else None)
                r["changed_centers"] = changed
                r["changed_flags"] = sum(a != b for a, b in zip(ref, flags))
                groups[config, method].append(r)
                rows.append(dict(config=config, **summarize(key, method, [r])))
                if regression(groups[config, "before"][-1], r):
                    failures.append((key, config, method))
    write_csv(args.output / f"{name}-series.csv", rows)
    write_csv(args.output / f"{name}-summary.csv", [
        dict(config=config, **summarize("micro", method, rows))
        for (config, method), rows in groups.items()])
    return failures


def cases():
    # Match the earlier nine-day shift study and repeat at a non-midnight onset.
    for minutes in (1, 5):
        step = minutes*60000
        n = DAY//step
        for seed in range(4):
            rng = random.Random(283700+seed)
            normal = [100+10*math.sin(math.tau*i/n)+rng.gauss(0, 1) for i in range(35*n)]
            for magnitude in (6, 12):
                shift = magnitude if seed % 2 else -magnitude
                for hour in (0, 11):
                    first = 16*n + hour*n//24
                    stop = first + 17*n
                    values = normal[:stop]
                    for i in range(first, first+9*n):
                        values[i] += shift
                    inputs = dict(times=list(range(0, stop*step, step)), values=values, first=first, step_ms=step)
                    yield minutes, seed, shift, hour, inputs, normal[first:stop]


def stress(args):
    rows, failures = [], []
    for minutes, seed, shift, hour, inputs, normal in cases():
        n = DAY//inputs["step_ms"]
        for config, stack in (("default", {}), ("reduce", REDUCE)):
            direction = "high" if shift > 0 else "low"
            ref, base, fixed, candidate = paired(args.worker, inputs, stack, direction, args.before)
            tag = dict(minutes=minutes, seed=seed, shift=shift, start_hour=hour, config=config)
            truth = [1]*(9*n) + [0]*(8*n)
            def evaluate(flags):
                return measure(flags, truth, inputs["times"][inputs["first"]:], inputs["step_ms"], ref)
            if sum(fixed[:9*n]) <= sum(ref[:9*n]) or regression(evaluate(ref), evaluate(fixed)):
                failures.append(tag)
            for method, flags, blocks in (("before", ref, base), ("after", fixed, candidate)):
                centers = [x for b in blocks for x in b["pred"]]
                for day in range(17):
                    a, b = day*n, (day+1)*n
                    rows.append(dict(**tag, mode=method, day=day+1, phase="shift" if day < 9 else "return",
                                     points=n, alarms=sum(flags[a:b]),
                                     added=sum(flags[i] and not ref[i] for i in range(a, b)),
                                     median_error=round(median(abs(centers[i]-normal[i]) for i in range(a, b)), 6)))
    write_csv(args.output / "stress.csv", rows)
    return failures


def expiry(args):
    rows, failures = [], []
    n = 288
    for days in (.25, 1, 2, 7, 9, 13, 14, 15, 18, 28):
        duration, first = int(days*n), 16*n
        for direction, level in (("high", 22.), ("low", -2.)):
            values = [10.]*first + [level]*duration + [10.]*(20*n)
            inputs = dict(times=list(range(0, len(values)*300000, 300000)), first=first, values=values, step_ms=300000)
            for config, stack in (("default", {}), ("reduce", REDUCE)):
                ref, _, fixed, _ = paired(args.worker, inputs, stack, direction, args.before)
                truth = [1]*duration + [0]*(20*n)
                def evaluate(flags):
                    return measure(flags, truth, inputs["times"][first:], inputs["step_ms"], ref)
                before, after = evaluate(ref), evaluate(fixed)
                row = dict(days=days, direction=direction, config=config, duration=duration,
                           before_hits=sum(ref[:duration]), after_hits=sum(fixed[:duration]),
                           before_fp=sum(ref[duration:]), after_fp=sum(fixed[duration:]),
                           before_starts=before["false_starts"], after_starts=after["false_starts"],
                           added_fp=after["new_fp"])
                rows.append(row)
                if regression(before, after) or row["after_hits"] < row["before_hits"] or (days < 1 and ref != fixed):
                    failures.append(row)
    write_csv(args.output / "expiry.csv", rows)
    return failures


def horizon(args):
    """Exercise the same long fault with a short and a sufficient source history."""
    rows, failures = [], []
    step, n = 300000, 288
    for duration, history in ((28, 49), (60, 49), (60, 90)):
        for direction, shift in (("high", 12), ("low", -12)):
            for noisy in (False, True):
                rng = random.Random(912074)
                first = 16*n + 97
                stop = first + duration*n
                values = [100 + (10*math.sin(math.tau*i/n)+rng.gauss(0, 1) if noisy else 0)
                          + (shift if first <= i < stop else 0) for i in range(stop+8*n)]
                data = dict(times=list(range(0, len(values)*step, step)), values=values,
                            step_ms=step, first=first)
                raw = decisions(args.worker, data, REDUCE)[0]
                ref = predictions(args.before, data, REDUCE, direction, history)[0] if args.before else raw
                flags, blocks = predictions(args.worker, data, REDUCE, direction, history)
                # A zoom near recovery must work without any previous query or warm cache.
                cut = stop-3*n
                zoom, partial = predictions(args.worker, dict(data, first=cut), REDUCE, direction, history)
                if zoom != flags[cut-first:]:
                    raise ValueError("Zoom changed alerts across recovery")
                for key in ("pred", "lo", "hi"):
                    if [x for b in partial for x in b[key]] != [x for b in blocks for x in b[key]][cut-first:]:
                        raise ValueError(f"Zoom changed {key} across recovery")
                labels = [1]*(duration*n)+[0]*(8*n)
                before, after = [measure(s, labels, data["times"][first:], step, ref) for s in (ref, flags)]
                row = dict(duration=duration, history=history, direction=direction, noisy=noisy,
                           points=duration*n, before_hits=before["tp"], hits=after["tp"],
                           before_fp=before["fp"], fp=after["fp"], new_fp=after["new_fp"],
                           before_starts=before["false_starts"], starts=after["false_starts"])
                rows.append(row)
                if (regression(before, after) or after["tp"] < before["tp"]
                        or after["tp"] <= raw[:duration*n].count(1)
                        or (not noisy and history >= duration+21 and (after["fp"] or after["tp"] != duration*n))):
                    failures.append(row)
    write_csv(args.output / "horizon.csv", rows)
    return failures


def phases(args):
    """A full day of possible onsets, including the slots adjacent to UTC midnight."""
    rows = []
    for step in (3600000, 300000):
        n = DAY//step
        for i in range(n):
            first = 16*n+i
            stop = first+28*n
            data = dict(times=list(range(0, (stop+8*n)*step, step)),
                        values=[10.]*first+[22.]*(28*n)+[10.]*(8*n), step_ms=step, first=first)
            flags, _ = predictions(args.worker, data, REDUCE, "high")
            rows.append(dict(step_ms=step, phase=i, duration=28*n, misses=28*n-flags[:28*n].count(1),
                             fp=sum(flags[28*n:])))
    write_csv(args.output / "phase.csv", rows)
    return [r for r in rows if r["misses"] or r["fp"]]


def injection(args, direction, days=9, hour=0, amplitude=6):
    """Inject a known change into raw KPI data while keeping gaps and recovery intact."""
    rows, failures = [], []
    for key, data, labels, _ in finals(args.finals, history_days=49):
        step = data["step_ms"]
        t, x = data["times"], data["values"]
        offset = data["first"]
        start = (t[offset]+DAY-1)//DAY*DAY + hour*3600000
        a, b, c = (bisect_left(t, start+d*DAY) for d in (0, days, days+8))
        prior = {ti//step: xi for ti, xi in zip(t[:a], x[:a]) if ti >= start-14*DAY}
        n = DAY//step
        errors = [v-prior[k-n] for k, v in prior.items() if k-n in prior]
        if not errors or b == c or t[-1] < start+(days+8)*DAY-step:
            print("short", key, flush=True)
            continue
        rms = math.sqrt(sum(e*e for e in errors)/len(errors))
        if not rms:
            print("flat", key, flush=True)
            continue
        # Predeclare the fault direction. All eligible series use the same onset rule.
        shift = (amplitude if direction == "high" else -amplitude) * rms
        values = x[:c]
        for i in range(a, b):
            values[i] += shift
        inputs = dict(times=t[:c], values=values, first=a, step_ms=step)
        ref, _, result, _ = paired(args.worker, inputs, REDUCE, direction)
        methods = [("before", ref)]
        if args.before:
            methods.append(("previous", predictions(args.before, inputs, REDUCE, direction, 49)[0]))
        methods.append(("after", result))
        truth = [1]*(b-a)+labels[b-offset:c-offset]
        for baseline, control in methods[:-1]:
            old = measure(control, truth, t[a:c], step, control)
            new = measure(result, truth, t[a:c], step, control)
            recovery = measure(result[b-a:], truth[b-a:], t[b:c], step, control[b-a:])
            if regression(old, new) or recovery["lost"] or recovery["later"] or result[:b-a].count(1) < control[:b-a].count(1):
                failures.append(dict(source=key, direction=direction, days=days, hour=hour,
                                     amplitude=amplitude, baseline=baseline, new_fp=new["new_fp"],
                                     start_delta=new["false_starts"]-old["false_starts"],
                                     run_delta=new["false_runs"]-old["false_runs"],
                                     lost=new["lost"], later=new["later"],
                                     recovery_lost=recovery["lost"], recovery_later=recovery["later"],
                                     hit_delta=result[:b-a].count(1)-control[:b-a].count(1)))
        for mode, flags in methods:
            rec = measure(flags[b-a:], labels[b-offset:c-offset], t[b:c], step, ref[b-a:])
            # Count starts across the injection boundary as well.
            full = measure(flags, [1]*(b-a)+labels[b-offset:c-offset], t[a:c], step, ref)
            rows.append(dict(source=key, mode=mode, step_ms=step, shift=shift, points=b-a,
                             valid=b-a-flags[:b-a].count(None), hits=flags[:b-a].count(1),
                             added_hits=sum(u != 1 and v == 1 for u,v in zip(ref[:b-a], flags[:b-a])),
                             removed_hits=sum(u == 1 and v != 1 for u,v in zip(ref[:b-a], flags[:b-a])),
                             return_normal=rec["normal"], fp=rec["fp"], new_fp=rec["new_fp"],
                             false_starts=full["false_starts"], false_runs=full["false_runs"],
                             events=rec["events"], detected=rec["hits"], lost=rec["lost"], later=rec["later"]))
    suffix = f"-{hour}h-{amplitude}x" if hour or amplitude != 6 else ""
    write_csv(args.output / f"injected-{days}d{suffix}-{direction}.csv", rows)
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, help="Previous release with 49-day sustained shift protection")
    p.add_argument("--extra-injections", action="store_true",
                   help="Also check non-midnight starts at several amplitudes against both controls")
    p.add_argument("--worker", type=Path, default=WORKER)
    p.add_argument("--finals", type=Path, required=True)
    p.add_argument("--nab", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    failures = stress(args)
    failures.extend(expiry(args))
    failures.extend(horizon(args))
    failures.extend(phases(args))
    print("stress failures", failures, flush=True)
    local = ((f"{g}-{k}", v, y) for caseset in (real_cases(), clean_history()) for g, k, v, y in caseset)
    failures.extend(benchmark(args, local, "local"))
    failures.extend(benchmark(args, series(args.nab), "nab"))
    kpis = ((k, v, y) for k, v, y, _ in finals(args.finals, history_days=49))
    failures.extend(benchmark(args, kpis, "kpi"))
    scenarios = [(9, 0, 6), (28, 0, 6)]
    if args.extra_injections:
        scenarios.extend([(14, 11, 4), (14, 11, 8), (21, 5, 6)])
    for days, hour, amplitude in scenarios:
        for direction in ("high", "low"):
            failures.extend(injection(args, direction, days, hour, amplitude))
    if failures:
        raise SystemExit(f"Regression in paired replay: {failures}")


if __name__ == "__main__":
    main()
