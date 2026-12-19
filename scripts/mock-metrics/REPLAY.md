# Debug Alert4ML with HTTP log replay

The development mock server embeds three small CSVs. Grafana requests time ranges through Infinity. Alert4ML can fetch training history immediately, including after a restart. No log download, database import or background writer is needed.

## Open the dashboards

Use an isolated local Grafana with a built Alert4ML plugin and [Infinity 3.6.0](README.md#compose-with-grafana-makefilecrosslocal). From the project root, start the development stack or update only the mock service if Grafana is already running.

```bash
docker compose -f docker-compose.yaml -f docker-compose.mock-infinity.yaml up -d --build
# To rebuild the mock service alone, append: --no-deps mock-metrics
curl --noproxy '*' -fsS http://127.0.0.1:9108/api/scenarios
```

Once both plugins have registered, run the installer with the local Grafana admin login.

```bash
export GRAFANA_URL=http://127.0.0.1:3003
export GRAFANA_ADMIN_USER=admin
read -rsp 'Local Grafana admin password: ' GRAFANA_ADMIN_PASSWORD
export GRAFANA_ADMIN_PASSWORD
python3 scripts/mock-metrics/grafana_replay.py --install
```

The installer creates missing **HTTP Replay · Infinity** and **HTTP Replay · Alert4ML** datasources and two editable dashboards. It preserves existing objects with these UIDs. For a new Alert4ML datasource it uses `GRAFANA_API_TOKEN` if supplied, otherwise creates a Viewer service account and stores a token in Grafana's secure datasource configuration. Use a development instance. No rules or contact points are created.

| Dashboard path | Grafana refresh | Detect Interval | History | Time range |
| --- | --- | --- | --- | --- |
| `/d/http-replay-fast/http` | 10s | 15s | 2h | 30m |
| `/d/http-replay-live/http` | 30s | 5m | 25h | 24h |

Each row shows K-means with anomaly markers, the corresponding alert signal, and HTTP 4xx/5xx counts. Open a panel's **Edit** menu to change the detector or URL. The visualization and signal panels are independent saved queries. Apply the same parameter changes to both when comparing them. Recheck Detect Interval after switching algorithms. The editor can reset it to 1m.

`GRAFANA_URL` is the host-side URL. `GRAFANA_INTERNAL_URL` defaults to `http://127.0.0.1:3000` for the Alert4ML callback inside Grafana. `MOCK_METRICS_URL` defaults to `http://mock-metrics:9108` as seen by Infinity. Set these before installation if the services run outside Compose. For cleanup remove the two dashboards and the two HTTP Replay datasources, then the dedicated `http-replay-*` Viewer account if one was created.

## Forecast validation

For interactive looping dashboards use `replayMode=gap`. Both edge buckets of each cycle return null on the original grid, including when injecting a burst. With a 15-second step, use a 72-minute daily period, a 15-second detection interval and five warmup observations after each gap. Looped training windows can still contain the same log records as the chart.

For quality measurements use `replayMode=once`. The first row is anchored to its source timestamp at every speed. Out-of-range buckets are omitted. With the HTTP Replay datasources installed, run the following from the project root.

```bash
python3 scripts/mock-metrics/forecast_replay.py --install
```

This checks all Zanbil rows against the source CSV, verifies a disjoint UTC holdout day, and tests a loop boundary, warmup and zoom. It creates the missing `forecast-zanbil-once` dashboard. Omit `--install` for read-only checks. Use the same environment variables as above. See [measured tradeoffs](../../docs/forecast-filters.md).

## Choose data and speed

For a fixed original-versus-injected comparison, run `python3 scripts/quality/evaluate.py` from the repository root. With the updated mock service, plugin and local login configured, run `python3 scripts/mock-metrics/grafana_replay.py --install --compare artifacts/http-eval`. The extra dashboard at `/d/http-replay-sparse/http` compares the two detector settings with the first held-out Apache hour. Omit `--install` to verify without saving a dashboard. See [evaluation details](../../docs/http-detection-quality.md).

Append `&burst_at_ms=1432084200000` to an Apache requests URL to inject the same burst on a five-minute grid. The mock adds 100 to the chosen requests or 5xx metric for six intervals starting at the specified epoch millisecond. The time must be a multiple of the step. The intervention has a fixed start even when zooming or refreshing. It does not repeat on subsequent cycles.

Infinity uses JSON with the backend parser (JSONata in the editor), URL, GET and Time Series. Set column `time` to Unix milliseconds and `value` to Number. Keep the [Infinity backend time macros](https://grafana.com/docs/plugins/yesoreyeram-infinity-datasource/latest/query/macros/) so the detector can request its own history.

```text
http://mock-metrics:9108/api/series?scenario=zanbil&metric=requests&step=15000&format=array&from=${__timeFrom}&to=${__timeTo}
```

| Parameter | Choices |
| --- | --- |
| `replayMode` | `loop` (default), `gap`, or `once` |
| `scenario` | `zanbil`, `worldcup98`, `elastic-apache` |
| `metric` | `requests` (default), `bytes`, `4xx`, `5xx` |
| `step` | `300000` (default, 1×), `60000` (5×), `15000` (20×) |

Every sample is a five-minute count or byte sum, including during acceleration. Divide requests by 300 for source requests per second. Intervals are epoch aligned, timestamped at the start, and returned only when fully within the query and complete at server time. Queries exceeding 50,000 replay points fail instead of changing the step. By default, each source loops independently with the first fixture timestamp as its anchor. Queries at the original dates and 1× return the fixture values.

The last-to-first join can create a spike. Repeated windows reinject the same data into training. Accelerating changes seasonality and model timing. Use the samples to reproduce behavior, not to estimate production precision or recall. No fault labels are provided. A zero means no matching record in that bin. It cannot distinguish a quiet period from a gap in collection. For a separate missing-data test use the synthetic `sparse` scenario.

## Run checks after a change

```bash
(cd scripts/mock-metrics && cargo test --locked)
python3 scripts/mock-metrics/grafana_replay.py
```

CI runs the Rust fixture and HTTP tests. The Python check uses a running Grafana with the installed datasources and the same environment variables. It compares every timestamp and all four metrics to the CSVs through Infinity, then compares Alert4ML's recent 120 decisions with a shorter query and the chart markers at both dashboard speeds. It generates fresh query models and leaves saved panel edits untouched. The number of anomalies may change with wall time. It checks data and signal consistency, not notification delivery.

## Data provenance and regeneration

Only per-bin statistics are included. Use a temporary directory outside the repository for raw logs. The optional Python 3 script reads the originals without extracting client data into the project. All times in the CSVs are Unix milliseconds. Text logs use their logged offsets, with partial bins at file edges retained. Missing response size contributes zero bytes.

| Fixture | Coverage | Requests | Attribution |
| --- | --- | ---: | --- |
| `zanbil` | 2019-01-22 to 2019-01-26 UTC, 1,351 bins | 10,365,152 | Farzin Zaker, [Online Shopping Store – Web Server Logs](https://doi.org/10.7910/DVN/3QBYB5), via [Elias Dabbas on Kaggle](https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs), CC0 |
| `worldcup98` | June 10, 1998, Paris time, day 46, 288 bins | 50,395,084 | M. Arlitt and T. Jin, [1998 World Cup Web Site Access Logs](https://ita.ee.lbl.gov/html/contrib/WorldCup.html), August 1998. See [HP notice and disclaimer](fixtures/WorldCup98-NOTICE.txt). Development/test use only. |
| `elastic-apache` | 2015-05-17 to 2015-05-20 UTC, 997 bins, 913 empty | 10,000 | Aggregated from [Elastic Apache combined logs](https://github.com/elastic/examples/tree/master/Common%20Data%20Formats/apache_logs), [Apache 2.0](https://github.com/elastic/examples/blob/master/LICENSE) |

The World Cup fixture covers all eight shards of the opening day. Records are 20-byte big-endian tuples. The low six status bits encode a lookup index. The day runs from 00:00:01 through 00:00:00 the next day, so this source uses right-closed bins labelled by their start. The [ITA validation files](https://ita.ee.lbl.gov/software/WorldCup_tools.tar.gz) report 191,817,045,351 bytes for the eight shards combined.

```bash
cd scripts/mock-metrics
export LC_ALL=C
raw=$(mktemp -d)
curl -fL https://api.kaggle.com/v1/datasets/download/eliasdabbas/web-server-access-logs -o "$raw/zanbil.zip"
curl -fL https://raw.githubusercontent.com/elastic/examples/master/Common%20Data%20Formats/apache_logs/apache_logs -o "$raw/apache.log"
for part in {1..8}; do
  curl -fL "https://ita.ee.lbl.gov/traces/WorldCup/wc_day46_${part}.gz" -o "$raw/wc_day46_${part}.gz"
done
python3 aggregate.py zanbil "$raw/zanbil.zip"
python3 aggregate.py elastic-apache "$raw/apache.log"
python3 aggregate.py worldcup98 "$raw"
cargo test --locked
```
