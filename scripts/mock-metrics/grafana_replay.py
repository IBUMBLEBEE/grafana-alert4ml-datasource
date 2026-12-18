"""Install editable dashboards in local Grafana and verify the actual plugin HTTP path."""
import argparse
import base64
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, request

OPENER = request.build_opener(request.ProxyHandler({}))
GRAFANA = os.getenv("GRAFANA_URL", "http://127.0.0.1:3003").rstrip("/")
MOCK = os.getenv("MOCK_METRICS_URL", "http://mock-metrics:9108").rstrip("/")
INF = {"type": "yesoreyeram-infinity-datasource", "uid": "http-replay-infinity"}
ML = {"type": "ibumblebee-alert4ml-datasource", "uid": "http-replay-ml"}
SOURCES = {"zanbil": "Zanbil Nginx", "worldcup98": "World Cup 1998", "elastic-apache": "Elastic Apache"}
MODES = {15000: "http-replay-fast", 300000: "http-replay-live"}


def api(path, body=None):
    user = os.getenv("GRAFANA_ADMIN_USER", "admin")
    password = os.environ["GRAFANA_ADMIN_PASSWORD"]
    auth = base64.b64encode(f"{user}:{password}".encode()).decode()
    req = request.Request(GRAFANA + "/api/" + path,
                          None if body is None else json.dumps(body).encode(),
                          {"Authorization": "Basic " + auth, "Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=45) as response:
            return json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"{path}: HTTP {exc.code} {exc.read().decode()[:500]}") from None


def setup():
    existing = {ds["uid"]: ds["type"] for ds in api("datasources")}
    for ds in (INF, ML):
        if ds["uid"] in existing and existing[ds["uid"]] != ds["type"]:
            raise RuntimeError("Conflicting datasource UID: " + ds["uid"])
    if INF["uid"] not in existing:
        api("datasources", dict(**INF, name="HTTP Replay · Infinity", access="proxy",
                                jsonData=dict(auth_method="none", allowedHosts=[MOCK])))
    if ML["uid"] not in existing:
        token = os.getenv("GRAFANA_API_TOKEN")
        if not token:
            account = api("serviceaccounts", dict(name=f"http-replay-{time.time_ns()}", role="Viewer"))
            token = api(f"serviceaccounts/{account['id']}/tokens", dict(name="HTTP replay"))["key"]
        internal = os.getenv("GRAFANA_INTERNAL_URL", "http://127.0.0.1:3000")
        api("datasources", dict(**ML, name="HTTP Replay · Alert4ML", access="proxy",
                                jsonData=dict(url=internal, trialMode=True), secureJsonData=dict(apiToken=token)))


def upstream(source, step, metric="requests", ref="A"):
    url = f"{MOCK}/api/series?scenario={source}&metric={metric}&step={step}"
    return dict(refId=ref, datasource=INF, type="json", source="url", parser="backend",
                url=url + "&format=array&from=${__timeFrom}&to=${__timeTo}",
                format="timeseries", url_options=dict(method="GET"), root_selector="",
                columns=[dict(selector="time", text="time", type="timestamp_epoch"),
                         dict(selector="value", text=f"{source} {metric}", type="number")])


def detector(source, step, panel_id, mode):
    up = upstream(source, step)
    # Identical training and scoring parameters for both output contracts.
    fast = step == 15000
    params = dict(trainWindowSecs=3600 if fast else 86400, retrainEverySecs=3600,
                  minTrainVectors=20, maxTrainVectors=1440, maxModels=1, minModelsForAlert=1,
                  seed=42, persistModel=False)
    return dict(refId="A", datasource=ML, baseDsUid=INF["uid"], rawQuery=up, targets=[up],
                detectType="kmeans", supportDetect="machine_learning", hyperParams=params,
                historyTimeRange=dict(durationMs=(2 if fast else 25) * 3600000),
                outputMode=mode, detectIntervalMs=step, intervalMs=step, maxDataPoints=1500,
                uniqueKeys=dict(dashboardUid=MODES[step], panelId=panel_id, seriesRefId="A"))


def dashboard(step):
    fast = step == 15000
    panels = []

    def add(title, width, x, queries):
        panels.append(dict(id=len(panels)+1, title=title, type="timeseries",
                           gridPos=dict(x=x, y=row*9, w=width, h=9),
                           datasource=queries[0]["datasource"], targets=queries,
                           options=dict(tooltip=dict(mode="multi", sort="none"))))

    for row, (source, label) in enumerate(SOURCES.items()):
        add(label + " · 请求量与异常点", 12, 0, [detector(source, step, len(panels)+1, "visualization")])
        add(label + " · 告警信号", 6, 12, [detector(source, step, len(panels)+1, "alert_signal")])
        add(label + " · HTTP 错误数", 6, 18,
            [upstream(source, step, "4xx"), upstream(source, step, "5xx", "B")])
    other = MODES[300000 if fast else 15000]
    return dict(uid=MODES[step], title="Alert4ML HTTP · " + ("20 倍回放" if fast else "原速回放"),
                schemaVersion=39, timezone="browser", panels=panels, refresh="10s" if fast else "30s",
                time={"from": "now-30m" if fast else "now-24h", "to": "now"},
                links=[dict(type="link", title="原速回放" if fast else "20 倍回放", url=f"/d/{other}/http")])


def frames(query, start, end):
    result = api("ds/query", {"from": str(start), "to": str(end), "queries": [query]})["results"]["A"]
    if result.get("error") or not result.get("frames"):
        raise RuntimeError(result.get("error", "No frames returned"))
    return result["frames"]


def verify(source):
    # Compare every source bucket with Grafana's parsed fields, including large byte counts.
    with (Path(__file__).parent / "fixtures" / (source + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    times = [int(r["timestamp_ms"]) for r in rows]
    for metric in ("requests", "bytes", "4xx", "5xx"):
        frame, = frames(upstream(source, 300000, metric), times[0], times[-1]+300000)
        fields = {field["type"]: values for field, values in
                  zip(frame["schema"]["fields"], frame["data"]["values"])}
        if fields["time"] != times or fields["number"] != [int(r[metric]) for r in rows]:
            raise AssertionError(f"{source}: {metric} differs from fixture")
    for step in MODES:
        end = int(time.time()*1000)//step*step
        start = end - 120*step
        signal = detector(source, step, 2, "alert_signal")
        full, = frames(signal, start, end)
        short, = frames(signal, end-30*step, end)
        t, values = full["data"]["values"]
        if t != list(range(start, end, step)) or short["data"]["values"] != [t[-30:], values[-30:]]:
            raise AssertionError(f"{source}: shift or inconsistent history at {step} ms")
        if not any(v is not None for v in values) or not set(values) <= {0, 1, None}:
            raise AssertionError(f"{source}: missing or invalid decisions at {step} ms")
        view, = frames(detector(source, step, 1, "visualization"), start, end)
        columns = {f["name"]: v for f, v in zip(view["schema"]["fields"], view["data"]["values"])}
        # K-means omits the marker column in windows without any anomalies.
        markers = columns.get("Anomaly", [None] * len(t))
        if columns["Time"] != t or [v is not None for v in markers] != [v == 1 for v in values]:
            raise AssertionError(f"{source}: chart and alert decisions disagree at {step} ms")
        expected = [int(rows[((stamp-times[0])//step) % len(rows)]["requests"]) for stamp in t]
        if columns["value"] != expected:
            raise AssertionError(f"{source}: replay values differ at {step} ms")
        print(f"{source} {step} ms: {len(t)} decisions, {values.count(1)} anomalies, {values.count(None)} null")


def compare(directory):
    """Check four Grafana queries against the first held-out Apache hour."""
    source, step, uid = "elastic-apache", 300000, "http-replay-sparse"
    with (directory / "features.csv").open() as f:
        start = next(int(r["holdout_start_ms"]) for r in csv.DictReader(f)
                     if r["source"] == source and r["metric"] == "requests")
    end = start + 12 * step
    names = ["two_of_three-24h-99", "sparse-24h-99"]
    with (directory / "trials.jsonl").open() as f:
        runs = {r["config"]: r for r in map(json.loads, f) if r["source"] == source
                and r["metric"] == "requests" and r["start"] == start and r["config"] in names}
    panels = []
    for row, scenario in enumerate(["Original", "Burst"]):
        traffic = upstream(source, step)
        if row:
            traffic["url"] += f"&burst_at_ms={start + 2 * step}"
        panels.append(dict(id=len(panels)+1, title=f"{scenario} · Apache requests / 5 min",
                           type="timeseries", datasource=INF, targets=[traffic],
                           gridPos=dict(x=0, y=row*9, w=8, h=9),
                           fieldConfig=dict(defaults=dict(min=0, displayName="Requests",
                                            custom=dict(drawStyle="bars", fillOpacity=75)))))
        for col, name in enumerate(names):
            trial = runs[name]
            panel_id = len(panels) + 1
            q = detector(source, step, panel_id, "alert_signal")
            q["uniqueKeys"]["dashboardUid"] = uid
            q["hyperParams"] = trial["params"]
            q["rawQuery"] = traffic
            q["targets"] = [traffic]
            expected = trial["control"]
            if row:
                event = next(e for e in trial["events"] if e["kind"] == "plus100")
                expected = event["signals"]
            frame, = frames(q, start, end)
            if frame["data"]["values"] != [list(range(start, end, step)), expected]:
                raise AssertionError(f"{scenario} {name} differs from offline replay")
            print(f"{scenario} {name} verified: {expected}")
            label = "2 of 3 + sparse counts" if col else "2 of 3"
            panels.append(dict(id=panel_id, title=f"{scenario} · {label}", type="timeseries",
                               datasource=ML, targets=[q], gridPos=dict(x=8+col*8, y=row*9, w=8, h=9),
                               fieldConfig=dict(defaults=dict(min=-0.05, max=1.05, decimals=0,
                                                displayName="Alert signal", color=dict(mode="fixed",fixedColor="orange"),
                                                custom=dict(lineInterpolation="stepAfter", fillOpacity=20, lineWidth=2)))))

    def iso(ms):
        return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat()

    return dict(uid=uid, title="Alert4ML HTTP · Apache 稀疏流量对照", panels=panels,
                timezone="utc", schemaVersion=39, time={"from": iso(start), "to": iso(end)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Create missing lab datasources and dashboards")
    parser.add_argument("--compare", type=Path, help="Verify sparse decisions against a quality output directory")
    args = parser.parse_args()
    if args.install:
        setup()
        existing = {d["uid"] for d in api("search?type=dash-db")}
        for step, uid in MODES.items():
            if uid not in existing:
                api("dashboards/db", dict(dashboard=dashboard(step), overwrite=False))
            print(f"{GRAFANA}/d/{uid}/http")
    for source in SOURCES:
        verify(source)
    if args.compare:
        comparison = compare(args.compare)
        uid = comparison["uid"]
        if args.install:
            if uid not in existing:
                api("dashboards/db", dict(dashboard=comparison, overwrite=False))
            print(f"{GRAFANA}/d/{uid}/http")
