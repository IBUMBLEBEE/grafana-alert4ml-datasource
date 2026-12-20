# Changelog
# 0.7.0-alpha.2 (2026-12-20)

### Features and enhancements
- Test(baseline): verify timeStack against an explicit one-minute grid

Grafana 13.4 can reduce a wide panel to 721 rows. Compare both widths and a zoomed view against all 1440 minutes of an independent query.
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.7.0-alpha.1...v0.7.0-alpha.2
# 0.7.0-alpha.1 (2026-12-20)

### Features and enhancements
- Ci(release): support alpha versions and mark prereleases on GitHub
- Feat(baseline): add Graphite timeStack as an alpha detection method

Use seven prior daily samples by default and retain saved hourly queries. Keep detection independent of Grafana display resolution. Include replay tools, benchmark results and opt-in safeguards for prolonged incidents.
- Chore(rsod): remove unused augurs and stlrs dependencies
- Perf(rsod): optimize K-means training on Rust 1.100.0 stable

Pin the same toolchain for local development, CI and musl builds. Switch query memory reservations to try_update and derive both cluster counts from a single accumulator. Cover unequal clusters and document the migration benchmarks.
- Feat(kmeans): add per-metric detection and optimize model reuse

Select causal features by metric, filter short-window noise, and validate detection quality against labeled replays.

Reuse PostgreSQL statements, enable TCP_NODELAY on plugin sockets, and expose counters before the first query. Record V1 and V2 engine baselines and compare Grafana latency with SQLite and PostgreSQL.
- Test(forecast): benchmark alert filters on paired HTTP injections

Validate matching control windows, reject overlapping NASA samples and document the tradeoff between fewer alerts and missed spikes.
- Feat(replay): isolate log boundaries and verify a single-pass Zanbil holdout

Keep looping as the default. Support null edges for demos and finite histories for evaluation, with Grafana checks for gap recovery, zoom and confirmed signals.
- Feat(forecast): add adaptive band controls and consecutive alert confirmation

Use past errors to adjust dense-count intervals, support warmup after gaps and report unsupported periods using the actual training subset. Keep existing queries unchanged by default.
- Test(forecast): add reproducible HTTP injections and quality benchmarks

Compare Adaptive and Conformal on paired Zanbil and optional NASA replays. Track labeled error rates, alert runs, cold queries and Grafana refreshes.
- Feat(forecast): add conformal intervals and multi-scale online learning

Confirm level shifts on noise-free series before updating bias and keep signed bounds during short histories. Rebuild online state from immutable daily snapshots.
- Feat(forecast): select causal lags and stabilize adaptive alerts

Reuse compact numeric tree snapshots and holdout residuals across refreshes. Keep legacy lag settings and expose independent shift and freeze controls.
- Perf(storage): evict trial snapshots incrementally under SQLite pressure
- Feat(forecast): calibrate count intervals and detect sustained shifts and freezes

Keep standard intervals as the default. Gate short-history predictions on recent stability, use dynamic bounds for sparse series, and expose diagnostics and pattern controls in Grafana.
- Feat(detectors): expose readiness, preserve unavailable signals and evaluate sparse K-means counts
- Feat(replay): add HTTP traffic fixtures and Grafana playback for detector testing
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.6.1...v0.7.0-alpha.1
# 0.6.1 (2026-12-15)

### Bug fixes
- Fix(render): preserve millisecond timestamps across detector outputs

Align observed and fitted frames, including sparse anomaly markers. Round epoch seconds consistently with detection windows and cover all three detectors in Grafana zoom tests.
- Fix(render): align K-means line values with downsampled anomaly markers

### Features and enhancements
- Chore(deps): upgrade perpetual to 2.6.2 and anofox-forecast to 0.23.0
- Docs(perf): record Grafana forecast memory and latency comparisons
- Perf(forecast): reuse hourly calendar features and avoid temporary result buffers
- Perf(forecast): reuse intermediate block results without evicting the latest model
- Perf(forecast): bound booster memory and restore seven-day panel coverage
- Test(grafana): catch K-means marker drift on 30-day auto-interval panels
- Ci(release): run Chromium on Ubuntu 24.04 and retry releases from an existing tag
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.6.0...v0.6.1
# 0.6.0 (2026-12-15)

### Bug fixes
- Fix(editor): use Grafana 13 banners while retaining legacy query notices
- Fix(query): allow a coarse display bucket to span bounded upstream requests
- Fix(query): preserve detector worker isolation and bound resolution planning and metadata requests
- Fix(editor): clear scrape overrides when changing the upstream datasource
- Fix(render): preserve sparse anomaly fields across empty display blocks
- Fix(intervals): pin every detector grid and resolve rate windows for panels and alerts
- Fix: shut down mock-metrics and the Grafana backend plugin gracefully
- Fix(history): preserve the original TTL when extending a cached window
- Fix(kmeans): plan the minimum lookback from actual training parameters
- Fix(baseline): detect sustained departures and correct seasonal drift causally
- Fix(forecast): prevent target leakage and replay all detectors on fixed windows
- Fix(baseline): preserve dates and half-open intervals in seasonal evaluation

### Features and enhancements
- Docs(grafana): record 13.4 validation, upgrade precautions and offline plugin setup
- Feat(grafana): align SDK and React 19 with 13.4 and use version-aware dashboard tests
- Chore(grafana): pin development and verified OSS integration runs to 13.4.0
- Docs(detection): document fixed steps, replay, resource limits and zoom test results
- Test(grafana): verify baseline and forecast zooms across midnight
- Test(grafana): compare exact alert grids and anomaly buckets across real panel zooms
- Perf(query): stream long evaluations in bounded blocks aligned to display buckets
- Feat(detection): replay fixed model anchors and reuse verified historical results across zooms
- Docs(test): record regression limits, isolated setup and measured results
- Ci: run isolated Grafana and Chromium checks for pull requests and releases
- Test(grafana): verify datasource isolation in PostgreSQL and gate concurrent query performance
- Test(storage): exercise PostgreSQL worker deadlines and recovery through a 30s outage
- Test(kmeans): measure resident memory across 16384 sliding detections
- Test(kmeans): gate recall, coverage and first detection delay per labelled event
- Docs(kmeans): record false positive rates, detection delays and rollout guidance
- Feat(editor): expose false positive filtering for new K-means V2 queries
- Feat(kmeans): filter recurring patterns and stale baseline alerts in V2
- Docs(kmeans): document safe rollout, bounded archives and V2 replay tradeoffs
- Perf(kmeans): hash input columns directly and retain seasonal dependencies
- Test(kmeans): verify PostgreSQL restart recovery and measured incremental retraining
- Test(kmeans): compare five profiles on four labelled datasets and verify gaps
- Feat(editor): expose optional K-means V2 controls and effective lookback
- Feat(kmeans): add opt-in causal features, calibrated scoring, voting and staged readiness
- Feat(kmeans): validate training inputs, reuse unchanged windows and bound deduplicated snapshots
- Perf(kmeans): index training windows and copy only sampled vectors
- Perf(kmeans): refresh model slots in constant time and preserve pinned entries
- Perf(backend): bound concurrent query buffers with process-wide memory admission
- Perf(history): coalesce concurrent identical loads and hand off on cancellation
- Test(grafana): verify live plugin counters and record concurrent query timings
- Test(kmeans): compare rolling ensemble updates with full retraining and backfills
- Test(backend): verify upstream capacity under concurrent HTTP traffic
- Test(http): verify keep-alive reuse and authentication over a real socket
- Perf(cache): share immutable Arrow buffers for full-frame copies
- Refactor(editor): split query controls and preserve settings across detector switches
- Ci: gate pull requests and release builds on frontend and Rust checks
- Feat(backend): expose query, cache and detector metrics to Grafana
- Refactor(rsod): unify errors, isolate datasource storage and bound cache usage

Scope model and history access to datasource revisions. Move synchronous database work off Tokio and enforce queue, timeout and memory budgets. Document migration and validation results.
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.5.1...v0.6.0
# 0.5.1 (2026-09-27)

### Features and enhancements
- Feat(kmeans): replace legacy anomaly detectors
- Feat(alerting): add Grafana alert signal integration
- Feat(docs): update README.md
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.5.0...v0.5.1
# 0.5.0 (2026-08-16)

### Bug fixes
- Fix(query-editor): restore model params when switching detect types

Cache hyperParams and history per detectType in the editor session so
Support Detect / Detect Type changes no longer reset to defaults.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features and enhancements
- Feat(funnel): soft-blend L1 baseline across season buckets

Smooth hour-boundary stair-steps by blending adjacent bucket baseline
and scale over transitionMinutes (default 15; 0 disables).

Co-authored-by: Cursor <cursoragent@cursor.com>
- Feat(backend): add upstream history cache with sliding windows

Cache raw datasource frames in-process (LRU+TTL) with left/right/both
gap fetches, and durable Postgres write-through off the query path.
Trial SQLite skips persist to avoid sync I/O with no restart benefit.

Co-authored-by: Cursor <cursoragent@cursor.com>
- Refactor(mock-metrics): rewrite Python server in Rust

Keep the same Infinity API and deterministic scenarios while switching
to an axum service with a multi-stage musl Docker build.

Co-authored-by: Cursor <cursoragent@cursor.com>
- Feat: outlier lite path, Dynamics hour soft-blend, and mock Infinity harness

Add MAD/IQR/EVT lite detection as the Outlier default, soften Dynamics
bounds across adjacent hour buckets to cut boundary false positives, and
harden Infinity/history proxying with a reproducible mock-metrics stack.

Co-authored-by: Cursor <cursoragent@cursor.com>
- Feat(rust): pluggable detection engines and unify on RsodError

Extract outlier/dynamics/forecast/funnel behind an inventory-registered Detector API; backend dispatches by detectType and passes hyperParams JSON through. Converge workspace errors onto rsod-core::RsodError.

Co-authored-by: Cursor <cursoragent@cursor.com>
- Feat(rust): unify result display names and support {{label}} seriesLabel

All detect types now render result field display names as
{refId}-{seriesName}-{column}:

- dynamics/funnel: frame named after the series instead of the hardcoded
  "Baseline", so multi-series panels keep distinct names and bounds
  (fillBelowTo) reference the same series-qualified name
- outlier: display name now {refId}-{seriesName}-Anomaly (was
  "{source.name} {refId}-Anomaly")
- seriesLabel override supports Prometheus-legend-style {{label}}
  placeholders (e.g. {{__name__}}) resolved per-frame against the upstream
  value-field labels; unknown labels render empty
- QueryEditorv2 Series Label tooltip and docs/interfaces/README.md updated
  with the display-name convention

Co-Authored-By: Claude <noreply@anthropic.com>
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.4.0...v0.5.0
# 0.4.0 (2026-08-10)

### Bug fixes
- Fix(en): translate

### Features and enhancements
- Docs: update documents for architecture
- Merge pull request #18 from IBUMBLEBEE/feat/grafana-plugin-sdk-rust

chore(rust): bump rsod-outlier/forecaster/utils to 0.1.3
- Chore(rust): bump rsod-outlier/forecaster/utils to 0.1.3

Patch bump for the Go->Rust migration commit changes:
- rsod-outlier: constant-series guard + epoch-millis result timestamps
- rsod-forecaster: epoch-millis result timestamps
- rsod-utils: new read_testdata_pairs test fixture helper

rsod-funnel and rsod-backend versions unchanged.

Co-Authored-By: Claude <noreply@anthropic.com>
- Merge pull request #17 from IBUMBLEBEE/feat/grafana-plugin-sdk-rust

fix(en): translate
- Merge pull request #16 from IBUMBLEBEE/feat/grafana-plugin-sdk-rust

feat(rust): migrate backend from Go to Rust with vendored SDK
- Feat(rust): migrate backend from Go to Rust with vendored SDK

Complete the Go→Rust migration on this branch:

- Remove the Go backend entirely (pkg/, go.mod, go.sum, Magefile,
  go-builder action, rsod-ffi CGO layer)
- Add rsod-backend crate on grafana-plugin-sdk-rust (grpc plugin
  protocol, /api/ds/query proxying, per-query detect orchestration)
- Vendor grafana-plugin-sdk 0.5.0 with extensions for Grafana graph
  styles: Frame.meta.type (timeseries-wide) and FieldConfig.color
- Fix DetectionResult timestamps to epoch millis — forecaster and
  outlier emitted seconds, collapsing the panel axis into 1970 and
  hiding the bounds band entirely
- Add Series Label query option (frontend configurable display names)
  with auto fallback to frame name / field labels
- Accept integer logIterations in forecast hyper params (fixes real
  query parse failure)
- Re-render Go's field configs (fillBelowTo, dash/points styles,
  fixed colors) and move unit tests to dataset/testdata fixtures
- Update docs, CI workflow, Makefile and skills for the Rust-only
  toolchain
- Merge pull request #15 from IBUMBLEBEE/feat/docs-drawio

docs: add Alert4ML architecture diagram
- Docs: add Alert4ML architecture diagram

Add layered architecture diagram showing Grafana → Frontend → Go Backend
→ FFI Bridge → Rust ML Engine → Data Layer. Replace outdated architecture
image in README with the new editable SVG.

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.3.1...v0.4.0
# 0.3.1 (2026-07-13)

### Bug fixes
- Fix(go): use Grafana __interval variable
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.3.0...v0.3.1
# 0.3.0 (2026-07-08)

### Features and enhancements
- Merge pull request #14 from IBUMBLEBEE/feat/algo-funnel

Feat/algo funnel
- Feat(rust): add funnel algo
- Feat: add docs
- Feat(funnel): sub-hour buckets, profile scrubbing, and clearer threshold UI

Add configurable bucket slots for finer baselines, Hampel-based profile
cleaning (robust stats, sample purge, skip persisted anomalies), and
Sensitivity/Std Dev Multiplier controls aligned with Dynamics.

Co-authored-by: Cursor <cursoragent@cursor.com>
- Feat(funnel): add L1 seasonal funnel for Grafana panel and alerting

Introduce rsod-funnel with median/MAD bucket stats, profile persistence,
panel-safe anomaly sync, and Go/FFI/UI wiring so funnel can run in production
as L1-only while L2 remains deferred.

Co-authored-by: Cursor <cursoragent@cursor.com>
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.2.8...v0.3.0
# 0.2.8 (2026-04-24)

### Features and enhancements
- Merge pull request #12 from IBUMBLEBEE/ci

ci pipeline
- Ci(changelog): align cliff.toml format with Grafana CHANGELOG style

Update cliff.toml body template:
- Version header: `# X.Y.Z (YYYY-MM-DD)` (single #, parenthesised date)
- Section names: `### Features and enhancements` / `### Bug fixes` /
  `### Breaking changes` (plain English, no emoji)
- Commit entry: `- **Scope:** description` when scope is present
- Breaking changes detected by trailing ! or BREAKING CHANGE in body
- Ci: add commit-msg hook for conventional commits validation

Add .githooks/commit-msg shell script to enforce Conventional Commits
format on every git commit. Allowed types: feat | fix | perf | refactor |
docs | style | test | ci | chore.

Add prepare script in package.json so that npm install automatically
activates the hook via `git config core.hooksPath .githooks`.
- Ci(release): add git-cliff powered release workflow

- Rewrite scripts/release-pre.sh to use `npm version` for syncing
  package.json and package-lock.json, then call git-cliff to regenerate
  the full CHANGELOG.md before tagging

- Add cliff.toml with emoji-labelled commit groups (Features, Bug Fixes,
  Performance, Refactoring, Documentation, CI/CD, etc.), breaking-change
  annotation, and a Full Changelog compare link appended to each release

- Update .github/workflows/release.yml:
  - Add validate job that gates the build on tag == package.json version
  - Make build-frontend depend on validate
  - In release job: full git clone (fetch-depth: 0) + install git-cliff
    via taiki-e/install-action, generate per-release notes with
    `git cliff --latest --strip all` and feed them to softprops/action-gh-release
    so GitHub Release page shows structured changelog content
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.2.7...v0.2.8
# 0.2.7 (2026-04-23)

### Features and enhancements
- Chore: bump version to 0.2.7
- Improve UI display issues in the History TimeRange component
- Bug fixes: forecast training data leakage
- Add evaluation metrics
- Add test dataset
- Merge pull request #11 from IBUMBLEBEE/feat/skills

add skills
- Add skills
- Merge pull request #10 from IBUMBLEBEE/feat/ffi_interface

Optimize FFI interface
- Optimize FFI interface
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.2.6...v0.2.7
# 0.2.6 (2026-04-18)

### Bug fixes
- Fix WARNING

### Features and enhancements
- Chore: bump version to 0.2.6
- Merge pull request #9 from IBUMBLEBEE/feat/pipeline-optimization

update dynamics baseline algo
- Optimized some UI layouts
- Update dynamics baseline algo
- Update README.md
- Update README.md
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.2.5...v0.2.6
# 0.2.5 (2026-04-06)

### Features and enhancements
- Add arm64 arch
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.2.4...v0.2.5
# 0.2.4 (2026-04-06)

### Bug fixes
- Fix ci
- Fix ci: only amd64 build
- Fix ci error for ziglang download

### Features and enhancements
- Chore: bump version to 0.2.4
- Chore: bump version to 2.0.3
- Chore: bump version to 2.0.1
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v2.0.0...v0.2.4
# 2.0.0 (2026-04-06)

### Features and enhancements
- Chore: bump version to 2.0.0
- Merge pull request #8 from IBUMBLEBEE/feat/no-cgo

Static compilation
- Use zig cc and cargo zigbuild
- Static compilation using musl
- Static compilation
- Update README.md
- Update image files
- Merge pull request #6 from IBUMBLEBEE/feat/classifier

Add Time Series Classifier
- Add some algorithms
- Merge branch 'feat/classifier' of https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource into feat/classifier
- Add Time Series Classifier
- Add Time Series Classifier
- Merge pull request #5 from IBUMBLEBEE/feat/algo-select

Add selection features corresponding to the data and algorithms
- Add selection features corresponding to the data and algorithms
- Merge pull request #4 from IBUMBLEBEE/feat/external-storage

Feat/external storage
- UI Optimization and Adjustments
- Render the selected datasource UI using dynamic nesting techniques
- Optimize the code structure of the FFI section
- Remove README.dm
- Remove README.dm
- Move the common and core parts of multiple projects to the core project in advance
- Add Postgresql
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.24...v2.0.0
# 0.1.24 (2026-03-07)

### Features and enhancements
- Chore: bump version to 0.1.24
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.23...v0.1.24
# 0.1.23 (2026-03-06)

### Features and enhancements
- Update release.yml
- Update README.md
- Remove src/README.md
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.22...v0.1.23
# 0.1.22 (2026-03-05)

### Bug fixes
- Fix bug

### Features and enhancements
- Delete build.bat
- Update release.yml
- Update README.md
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.21...v0.1.22
# 0.1.21 (2026-03-05)

### Bug fixes
- Fix ci
- Fix ci
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.20...v0.1.21
# 0.1.20 (2026-03-05)

### Bug fixes
- Fix ci
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.19...v0.1.20
# 0.1.19 (2026-03-04)

### Features and enhancements
- Merge pull request #3 from IBUMBLEBEE/ffi

ffi
- Arrow ffi
- Ffi init
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.18...v0.1.19
# 0.1.18 (2026-02-27)

### Features and enhancements
- Update README.md
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.17...v0.1.18
# 0.1.17 (2026-01-29)

### Bug fixes
- Fix: github ci testing
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.16...v0.1.17
# 0.1.16 (2026-01-29)

### Bug fixes
- Fix: build plugin for go build
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.15...v0.1.16
# 0.1.15 (2026-01-29)

### Bug fixes
- Fix: go test failed
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.14...v0.1.15
# 0.1.14 (2026-01-29)

### Bug fixes
- Fix: github ci - go version 1.25
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.13...v0.1.14
# 0.1.13 (2026-01-29)

### Bug fixes
- Fix: go version use 1.21
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.12...v0.1.13
# 0.1.12 (2026-01-29)

### Bug fixes
- Fix: github ci for grafana build package
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.11...v0.1.12
# 0.1.11 (2026-01-29)

### Bug fixes
- Fix: using PAT token
- Fix: github ci failed - grpc proto deps
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.9...v0.1.11
# 0.1.9 (2026-01-29)

### Bug fixes
- Fix: github ci testing - rename rust builder name
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.8...v0.1.9
# 0.1.8 (2026-01-29)

### Bug fixes
- Fix: remove grafana builder
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.7...v0.1.8
# 0.1.7 (2026-01-29)

### Bug fixes
- Fix: github ci testing - update Makefile
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.6...v0.1.7
# 0.1.6 (2026-01-29)

### Bug fixes
- Fix: github ci testing for rust builder
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.5...v0.1.6
# 0.1.5 (2026-01-29)

### Bug fixes
- Fix: github ci testing
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.4...v0.1.5
# 0.1.4 (2026-01-25)

### Features and enhancements
- Bug fixes: not permitted to access the file system
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.3...v0.1.4
# 0.1.3 (2026-01-25)

### Features and enhancements
- V0.1.3 release
- Upgrade package.json for CVE
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.2...v0.1.3
# 0.1.2 (2026-01-25)

### Features and enhancements
- Release v0.1.2
- Merge pull request #2 from IBUMBLEBEE/multi-process-arch

Multi process arch
- Update Makefile
- Add baseline and outlier for grpc server
- V0.1.0 for multi process arch
- Add rust grpc server
- Add grpc sever/client
- Add grpc client
- Add grpc server
- Patch for  musl build: missing qsort_r symbol
- Supports static compilation with musl
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.1...v0.1.2
# 0.1.1 (2026-01-21)

### Features and enhancements
- Update CHANGELOG.md
- V0.1.1
- Update README.md
- Update README.md
- Using SQLite in memory mode
- Move rsod
- Upgrade grafana-plugin-sdk-go version to  v0.285.0
- Update README.md
**Full Changelog**: https://github.com/IBUMBLEBEE/grafana-alert4ml-datasource/compare/v0.1.0...v0.1.1
# 0.1.0 (2026-01-20)

### Features and enhancements
- Update README.md
- First commit
- Create README.md

