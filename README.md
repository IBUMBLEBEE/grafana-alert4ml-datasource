# Anomaly detection based on machine learning

Grafana supports a wide range of data sources, including Prometheus, MySQL, and even Datadog. There’s a good chance you can already visualize metrics from the systems you have set up. **Alert4ML** serves as the observability layer for SRE teams, automatically detects anomalies in time-series data based on collected data, thereby reducing the effort required by fixed-threshold methods and manual identification of abnormal system behavior.

![Alert4ML detects anomalies on top of existing monitoring data](assets/alert4ml-illustrations/01-monitoring-anomaly-gate.png)

## Architecture

![Architecture](docs/alert4ml-architecture.drawio.svg)

![Alert4ML relays upstream data through ML judgement back to the dashboard](assets/alert4ml-illustrations/02-data-relay-layer.png)

## Technology Stack

- Frontend: [TS](https://www.typescriptlang.org/) / [React](https://react.dev/)
- Backend: [Rust](https://www.rust-lang.org/) / [grafana-plugin-sdk-rust](https://github.com/grafana/grafana-plugin-sdk-rust)
- Data Transform: [Arrow](https://arrow.apache.org/docs/index.html)

## Algorithm

1. [Dynamics baseline (Alpha)](docs/dynamics/time-stack.md) uses the median of the previous seven days at the same UTC time for new Baseline selections. Saved queries keep their hourly buckets until you switch methods. Replay each metric at its intended detection interval before enabling alerts. Sustained shift protection defaults to off and can [increase false alarm counts](docs/dynamics/evidence/README.md).
2. [perpetual](https://github.com/perpetual-ml/perpetual)
3. [Netdata-style K-means ensemble](docs/kmeans_algorithm.md)

K-means rollout guidance: [migration and rollback](docs/kmeans-migration-guide.md) ·
[replay and capacity validation](docs/kmeans-validation-and-capacity.md) ·
[optional V2 strategies and measured trade-offs](docs/kmeans-v2.md)

[Detector readiness, null signals and optional interval calibration](docs/detector-readiness.md)

## Getting started

**Searching in the Grafana plugin catalog is not supported due to the following limitations:**

- Grafana plugins in general should not access any file system. [github issues](https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/issues/1)

~~You can download and install this grafana plugin using various options~~

- ~~From [Grafana plugin catalog](https://grafana.com/grafana/plugins/ibumblebee-alerts4ml-datasource/)~~
- ~~From [Github release page](https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/releases)~~
- ~~Using grafana cli~~

  ```shell
  grafana-cli plugins install ibumblebee-alert4ml-datasource
  ```

### Installation

1. [Download from release](https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/releases)
2. Unzip file. `unzip ibumblebee-alert4ml-datasource-<RELEASE_VERSION>-linux-amd64.zip`
3. Move to `/<GRAFANA_DATA_DIR>/plugins/ibumblebee-alert4ml-datasource`

## Configuration

1. Request a service account token. Home --> Administration --> Users and access --> Service accounts
2. Enter the address and token to access the Grafana API. Home --> Connections --> Data sources --> ibumblebee-alert4ml-datasource

### Development building and running

The default Compose image is `grafana/grafana-enterprise:13.4.0-ubuntu`. CI runs the browser suite against Grafana OSS 13.4.0. The plugin uses Grafana's shared React runtime. Its frontend dependencies target [Grafana 13 and React 19](https://grafana.com/developers/plugin-tools/migration-guides/update-from-grafana-versions/migrate-12_x-to-13_x).

Before starting a newer Grafana with existing local data, stop the stack and back up `.config/data/grafana`. Startup can migrate the database. Restore the backup before rolling back the image. Use `GRAFANA_VERSION` to override the Compose tag.

Install rustup and Zig 0.15.2 before building the backend. Run Cargo commands from `rsod/` so rustup selects the [pinned stable toolchain](rsod/rust-toolchain.toml) used by CI.

```shell
git clone https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource.git
cd grafana-alert4ml-datasource
(cd rsod && rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl)
(cd rsod && cargo install cargo-zigbuild --locked)
make
```

See the [optimization tracker](docs/optimization-tracker.md) for known issues and verification steps. The [Rust error handling guide](docs/rust-error-handling.md) covers error types, Grafana status codes and migration examples.

### Debug with website traffic

[Replay public HTTP traffic in Grafana](scripts/mock-metrics/REPLAY.md) from Zanbil Nginx, the 1998 World Cup site and Elastic Apache. The local fixtures support original speed, accelerated playback and checks against the Alert4ML visualization and alert outputs.

Run `python3 scripts/quality/evaluate.py` to [compare detectors and check for regressions](docs/http-detection-quality.md). The report includes paired fault injections, labeled event metrics and a time-based holdout. An optional Grafana dashboard compares the sparse count setting on the same Apache traffic.

## Demo

![forcast](https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/blob/main/src/img/forcast.png)

## Reference

- [https://grafana.com/docs/grafana-cloud/machine-learning/dynamic-alerting/forecasting/](https://grafana.com/docs/grafana-cloud/machine-learning/dynamic-alerting/forecasting/)
- [https://docs.victoriametrics.com/anomaly-detection/](https://docs.victoriametrics.com/anomaly-detection/)
