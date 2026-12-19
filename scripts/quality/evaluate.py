"""Run real Rust detectors, evaluate paired injections and enforce reviewed baselines."""

import argparse
import csv
import itertools
import json
import math
import operator
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev

from metrics import labeled, paired, ratio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = ROOT / "scripts/mock-metrics/fixtures"
BIN = 300_000


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def features(values):
    """Summarize only the calibration prefix. Unknown periodicity stays blank."""

    def correlation(lag):
        if len(values) < 2 * lag:
            return None
        a, b = values[:-lag], values[lag:]
        x, y = mean(a), mean(b)
        return ratio(sum((v - x) * (w - y) for v, w in zip(a, b)), len(a) * pstdev(a) * pstdev(b))

    center = median(values)
    return {
        "zeros": ratio(values.count(0), len(values)),
        "cv": ratio(pstdev(values), mean(values)),
        "mad": median(abs(x - center) for x in values),
        "daily_acf": correlation(288),
        "weekly_acf": correlation(2016),
        "flat_fraction": ratio(sum(a == b for a, b in itertools.pairwise(values)), len(values) - 1),
    }


def rank(configs, reference):
    # Give each fault type equal weight. Prefer the highest detection rate
    # within the legacy alert-hour budget. Never reward missing predictions.
    budget = configs[reference][0]["alert_hours"]

    def key(name):
        rows = configs[name]
        if any(r["control_coverage"] != 1 or r["event_coverage"] != 1 for r in rows):
            return (math.inf,)
        return (
            max(0, rows[0]["alert_hours"] - budget),
            -mean(r["detection_rate"] for r in rows),
            rows[0]["alert_hours"],
            -sum(r["first_bin"] for r in rows),
            name != reference,
            name.startswith("sparse-"),
            name,
        )

    choice = min(configs, key=key)
    if key(choice)[0] == math.inf:
        raise ValueError("No configuration has full coverage")
    return choice


def feedback(path):
    result = {}
    if path:
        with path.open() as f:
            for r in csv.DictReader(f):
                key = r["source"], r["metric"], int(r["timestamp_ms"])
                if r["is_anomaly"] not in ("0", "1") or key in result or key[2] % BIN:
                    raise ValueError(f"Invalid or duplicate feedback: {key}")
                result[key] = int(r["is_anomaly"])
    return result


def evaluate(trials, reviews):
    groups = defaultdict(lambda: defaultdict(list))
    annotated, summary, choices, profiles = [], [], [], []
    forecast = defaultdict(list)
    for r in trials:
        if "labels" in r:
            annotated.append(
                dict(
                    source=r["source"],
                    metric="count",
                    config=r["config"],
                    **labeled(r["signals"], r["labels"], r["step"]),
                )
            )
        elif r["config"] == "forecast-adaptive":
            # Forecast uses daily anchors. Keep all its hours separate from
            # the common K-means training windows and candidate ranking.
            forecast[r["source"], r["metric"]].append(r)
        else:
            groups[r["source"], r["metric"]][r["config"]].append(r)
    matched = set()
    for (source, metric), rows in forecast.items():
        if any(b["start"] - a["start"] != 12 * BIN for a, b in itertools.pairwise(rows)):
            raise ValueError("Non-contiguous Forecast replay")
        key = dict(source=source, metric=metric, config="forecast-adaptive")
        summary.extend(dict(**key, split="all", **row) for row in paired(rows))
        keys = [(source, metric, r["start"] + i * BIN) for r in rows for i in range(12)]
        matched.update(reviews.keys() & set(keys))
        labels = [reviews.get(k) for k in keys]
        if any(y is not None for y in labels):
            decisions = [s for r in rows for s in r["control"]]
            annotated.append(dict(**key, **labeled(decisions, labels, 5)))
    for (source, metric), runs in groups.items():
        # Compare short and long training windows on exactly the same hours.
        common = set.intersection(*({r["start"] for r in rows} for rows in runs.values()))
        hours = sorted(common)
        cut = len(hours) * 2 // 3
        if not cut or hours[-1] - hours[0] != (len(hours) - 1) * 12 * BIN:
            raise ValueError("Insufficient or non-contiguous evaluation hours")
        with (FIXTURES / (source + ".csv")).open() as f:
            prefix = [int(r[metric]) for r in csv.DictReader(f) if int(r["timestamp_ms"]) < hours[cut]]
        key = {"source": source, "metric": metric}
        profiles.append(dict(**key, holdout_start_ms=hours[cut], **features(prefix)))
        keys = [(source, metric, h + i * BIN) for h in hours for i in range(12)]
        matched.update(reviews.keys() & set(keys))
        labels = [reviews.get(k) for k in keys]
        splits = defaultdict(dict)
        for name, raw in runs.items():
            rows = [r for r in raw if r["start"] in common]
            if [r["start"] for r in rows] != hours:
                raise ValueError(f"Duplicate or unordered trials: {name}")
            if any(y is not None for y in labels):
                decisions = [s for r in rows for s in r["control"]]
                annotated.append(dict(**key, config=name, **labeled(decisions, labels, 5)))
            for part, sample in [("all", rows), ("calibration", rows[:cut]), ("holdout", rows[cut:])]:
                results = list(paired(sample))
                splits[part][name] = results
                summary.extend(dict(**key, config=name, split=part, **row) for row in results)
        reference = "legacy-6h-99" if source == "worldcup98" else "legacy-24h-99"
        selected = rank(splits["calibration"], reference)
        for role, name in [("reference", reference), ("candidate", selected)]:
            test = splits["holdout"][name]
            choices.append(
                dict(
                    **key,
                    role=role,
                    config=name,
                    hours=test[0]["hours"],
                    alert_hours=test[0]["alert_hours"],
                    events=sum(r["events"] for r in test),
                    hits=sum(r["hits"] for r in test),
                    mean_detection=round(mean(r["detection_rate"] for r in test), 4),
                )
            )
    if reviews.keys() - matched:
        raise ValueError(f"Feedback outside evaluated hours: {next(iter(reviews.keys() - matched))}")
    return summary, annotated, choices, profiles


def checks(summary, annotated):
    errors = []
    limits = {
        "events": operator.eq,
        "hits": operator.ge,
        "valid": operator.ge,
        "tp": operator.ge,
        "fp": operator.le,
        "false_starts": operator.le,
        "alert_points": operator.le,
        "alert_hours": operator.le,
        "two_plus": operator.le,
        "three_plus": operator.le,
        "mttd_min": operator.le,
    }
    for row in summary:
        if row["control_coverage"] != 1 or row["event_coverage"] != 1:
            errors.append(f"Lost coverage: {row}")
    with (HERE / "baseline.csv").open() as f:
        for rule in csv.DictReader(f):
            rows = annotated if rule["kind"] == "labeled" else summary
            matches = [
                r
                for r in rows
                if all(r[k] == rule[k] for k in ("source", "metric", "config"))
                and r.get("kind", "labeled") == rule["kind"]
                and r.get("split", "all") == "all"
            ]
            if len(matches) != 1:
                errors.append(f"Missing or duplicate baseline: {rule}")
                continue
            row = matches[0]
            for field, accepts in limits.items():
                if not rule[field]:
                    continue
                limit, value = float(rule[field]), row[field]
                if value is None or not accepts(value, limit):
                    errors.append(
                        f"{rule['source']} {rule['metric']} {rule['config']} {rule['kind']} {field}={value}, limit {limit}"
                    )
    return errors


def report(path, summary, annotated, choices, errors):
    lines = [
        "# Alert4ML 检测质量",
        "",
        "回归检查通过" if not errors else "回归检查失败",
        *errors,
        "",
        "## 按时间留出的最后三分之一",
        "",
        "只用前 2/3 时段选择参数。下表统计故障注入后新增的检出。原始数据有信号的小时数只能反映告警负担。",
        "",
        "| 数据源 | 指标 | 组别 | 配置 | 命中 / 注入 | 各类平均检出率 | 原始告警小时 / 总小时 |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for r in choices:
        lines.append(
            "| {source} | {metric} | {role} | {config} | {hits}/{events} | {mean_detection:.1%} | {alert_hours}/{hours} |".format(
                **r
            )
        )
    lines.extend(
        [
            "",
            "## Forecast 请求量回放",
            "",
            "连续告警段按五分钟采样点计数。各场景共用同一条原始时间序列。",
            "",
            "| 数据 | 场景 | 命中 / 注入 | 原始告警点 | 告警段 | ≥2 点 | ≥3 点 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary:
        if r["config"] == "forecast-adaptive":
            lines.append(
                "| {source} | {kind} | {hits}/{events} | {alert_points} | {episodes} | {two_plus} | {three_plus} |".format(**r)
            )
    lines.extend(
        [
            "",
            "## 已标注数据",
            "",
            "| 数据源 | 指标 | 模型 | 有效 / 已标注 | 精确率 | 召回率 | F1 | 误报点率 | 误报次数/天 | 事件命中 | 首报分钟 | 恢复分钟 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in annotated:
        lines.append(
            "| {source} | {metric} | {config} | {valid}/{reviewed} | {precision} | {recall} | {f1} | {false_positive_rate} | {false_alerts_per_day} | {hits}/{events} | {mttd_min} | {recovery_min} |".format(
                **r
            )
        )
    lines.extend(
        [
            "",
            "## K-means 逐指标对照",
            "",
            "全时段配对注入，单模型、阈值 99、逐点判定。相同原始序列的告警点和告警段只计一次。",
            "",
            "| 数据源 | 指标 | 配置 | 新增命中 / 注入 | 原始告警点 | 原始告警段 |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    comparisons = defaultdict(list)
    for r in summary:
        window = "6h" if r["source"] == "worldcup98" else "24h"
        if r["split"] == "all" and r["config"] in (f"balanced-{window}-99", f"metric-{window}-99"):
            comparisons[r["source"], r["metric"], r["config"]].append(r)
    for (source, metric, config), rows in comparisons.items():
        hits = sum(r["hits"] for r in rows)
        events = sum(r["events"] for r in rows)
        lines.append(
            f"| {source} | {metric} | {config} | {hits}/{events} | {rows[0]['alert_points']} | {rows[0]['episodes']} |"
        )
    lines.extend(
        [
            "",
            "## 稀疏流量对照",
            "",
            "Apache 请求量，每个点增加 100 次请求，持续 30 分钟。下表使用全部可比较窗口。",
            "",
            "| 配置 | 新增命中 | 原始告警小时 | 首报分钟 |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in summary:
        if r["kind"] == "plus100" and r["split"] == "all" and r["config"].endswith("-24h-99"):
            lines.append("| {config} | {hits}/{events} | {alert_hours} | {mttd_min} |".format(**r))
    lines.extend(
        [
            "",
            "## 同一开关在其他流量上的表现",
            "",
            "全时段 5xx 计数每点增加 100，持续 30 分钟。原始流量在同一点已报警时不计新增命中。",
            "",
            "| 数据源 | 配置 | 注入时报警 | 新增命中 | 原始告警点 | 首报分钟 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in summary:
        window = "6h" if r["source"] == "worldcup98" else "24h"
        if (
            r["kind"] == "5xx"
            and r["split"] == "all"
            and r["config"] in (f"two_of_three-{window}-99", f"sparse-{window}-99")
        ):
            lines.append(
                "| {source} | {config} | {raw_hits}/{events} | {hits}/{events} | {alert_points} | {mttd_min} |".format(
                    **r
                )
            )
    lines.extend(
        [
            "",
            "首报和恢复按可观察的采样区间结束计时，不含 Grafana Pending。— 表示无法计算。",
            "时间窗口共享历史，模拟事件的检出率不能直接推算生产准确率。",
        ]
    )
    text = "\n".join(lines).replace(" None |", " — |") + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/http-eval")
    parser.add_argument("--feedback", type=Path, help="Optional reviewed HTTP points in CSV format")
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    raw = destination / "trials.jsonl"
    subprocess.run(
        ["cargo", "run", "--locked", "-p", "rsod-backend", "--example", "http_eval", "--", str(raw)],
        cwd=ROOT / "rsod",
        check=True,
    )
    with raw.open() as f:
        summary, annotated, choices, profiles = evaluate(map(json.loads, f), feedback(args.feedback))
    for name, data in [
        ("injections", summary),
        ("labeled", annotated),
        ("candidates", choices),
        ("features", profiles),
    ]:
        write_csv(destination / (name + ".csv"), data)
    errors = checks(summary, annotated)
    report(destination / "report.md", summary, annotated, choices, errors)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
