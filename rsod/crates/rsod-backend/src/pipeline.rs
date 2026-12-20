//! Query pipeline — per-query orchestration, decoupled from the algorithms.
//!
//! Port of the former Go backend (`pkg/plugin/datasource.go`). Detection is
//! dispatched through the `rsod-core`
//! registry (`detector_by_name`), so the backend never references a concrete
//! algorithm's options type — swapping a model means adding/registering a new
//! engine crate without touching this file.
//!
//! Preserve error kinds and causes until the plugin maps each query to Grafana.

use grafana_plugin_sdk::{backend, data::Frame};
use serde_json::Value;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, LazyLock,
};
use tokio::sync::Semaphore;

use crate::client::{GrafanaClient, ProxyQueryBody};
use crate::contract::{constant, Alert4MLQueryJson, HistoryTimeRange, RenderMode};
use crate::detection_query_plan::DetectionQueryPlan;
use crate::detection_query_plan::MAX_RAW_POINTS_PER_QUERY;
use crate::display_aggregation::{aggregate_detection_for_display, sample_time_stack};
use crate::frame_ops::{extract_timeseries, extract_timeseries_preserve_missing};
use crate::history_cache;
use crate::query_memory::Reservation;
use crate::render::render_detection;
use crate::tools::{
    build_targets_with_interval, effective_detect_interval_with_default,
    effective_history_time_range, frame_series_key, get_recalculate_time_range,
    max_data_points_for_range, series_index, split_frames, SeriesMatch,
};
use crate::uuid_util::UniqueKeysUuid;
use crate::windows::Schedule;
use rsod_storage::Storage;

use rsod_core::{
    derive_uuid, detector_by_name, iter_detectors, DetectOutput, DetectRequest, ErrorKind,
    ExternalResultExt, InputKind, QueryKind, ResultExt, RsodError, TimeSeriesInput,
};

// Forecast and baseline can also train models and access synchronous storage.
static REGULAR_WORKERS: LazyLock<Arc<Semaphore>> = LazyLock::new(|| Arc::new(Semaphore::new(2)));
const KMEANS_BLOCKING_WORKERS: usize = 2;
static KMEANS_WORKER_LIMIT: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(KMEANS_BLOCKING_WORKERS)));

struct CancellationGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancellationGuard {
    fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            armed: true,
        }
    }

    fn flag(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancellationGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Relaxed);
        }
    }
}

pub(crate) fn ensure_raw_point_budget(actual_raw_points: usize) -> rsod_core::Result<()> {
    if actual_raw_points > MAX_RAW_POINTS_PER_QUERY as usize {
        return Err(RsodError::BudgetExceeded(format!("upstream returned {actual_raw_points} raw points across all series; limit is {MAX_RAW_POINTS_PER_QUERY}. Shorten the range or explicitly increase detectIntervalMs")));
    }
    Ok(())
}

/// Run a fallible algorithm call with panic isolation.
///
/// The Go-era FFI boundary caught algorithm panics (`catch_unwind`) so a
/// degenerate series could not kill the plugin process; the direct-call path
/// has no such boundary, so a panic would unwind through the SDK's query
/// stream and abort the whole backend. Report it as an ordinary per-query
/// error instead.
fn ml_call<T>(f: impl FnOnce() -> T) -> rsod_core::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        let msg = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        RsodError::Panic(msg)
    })
}

/// Force-link every engine crate so `inventory::submit!` statics survive
/// linking, then log the live registry.
///
/// Adding a new engine: (1) `Cargo.toml` dependency, (2) one `force_link()`
/// call below. Pipeline / contract / render stay untouched. The linker cannot
/// pull in a crate from a dependency alone when nothing references it.
///
/// Called once from `main` before serving queries.
pub fn assert_engines_registered() {
    rsod_baseline::force_link();
    rsod_forecaster::force_link();
    rsod_kmeans::force_link();

    let registered: Vec<&'static str> = iter_detectors().map(|d| d.name()).collect();
    if registered.is_empty() {
        tracing::error!("no detection engines registered — check force_link anchors");
        return;
    }
    tracing::info!(?registered, "detection engines registered");
}

/// Series segment of the result display names, in priority order:
/// 1. the frontend-configured `seriesLabel` override (supports `{{label}}`
///    placeholders resolved per-frame against the upstream labels);
/// 2. the upstream frame name;
/// 3. the value field's labels (Prometheus etc. omit the name).
///
/// Shared by every detect type so all result frames render as
/// `{refID}-{seriesName}-{column}`.
fn series_display_name(frame: &Frame, series_label: &str) -> String {
    if !series_label.trim().is_empty() {
        crate::render::interpolate_series_label(series_label, frame)
    } else if frame.name.trim().is_empty() {
        crate::render::series_label_name(frame)
    } else {
        frame.name.clone()
    }
}

/// Entry point for one backend query. Returns a `DataResponse` whose frames
/// are stamped with the query's `refId` by the SDK.
pub async fn process_query(
    client: &GrafanaClient,
    query: backend::DataQuery<Value>,
) -> rsod_core::Result<backend::DataResponse> {
    let ref_id = query.ref_id.clone();

    let mut query_json: Alert4MLQueryJson = serde_json::from_value(query.query.clone())
        .classify(ErrorKind::InvalidConfig, "Failed to parse query JSON")?;

    if query_json.detect_type == crate::contract::constant::DETECT_TYPE_FUNNEL_LEGACY {
        return Err(RsodError::Validation(
            "Funnel L1 has been removed; migrate this query to K-means",
        ));
    }

    let engine = detector_by_name(&query_json.detect_type)
        .ok_or(RsodError::Validation("Unknown detect type"))?;

    crate::intervals::resolve(client, &mut query_json).await?;
    if engine.query_kind() == QueryKind::HistoryCurrentDual {
        let (new_frames, current_frames) =
            process_history_current_dual_query(client, &query, &query_json).await?;
        let frames = if query_json.render_mode() == RenderMode::Visualization
            && query_json.detect_type != "kmeans"
        {
            let mut all = current_frames;
            all.extend(new_frames);
            all
        } else {
            new_frames
        };
        return checked_response(ref_id, frames);
    }

    process_regular_query(client, &query, &query_json).await
}

fn checked_response(
    ref_id: String,
    frames: Vec<Frame>,
) -> rsod_core::Result<backend::DataResponse> {
    let checked = frames
        .iter()
        .map(|f| f.check())
        .collect::<Result<Vec<_>, _>>()
        .classify(ErrorKind::Internal, "check output frame")?;
    Ok(backend::DataResponse::new(ref_id, checked))
}

/// Single-query path: proxy the targets to the upstream datasource with the
/// recalculated (extended) time range, then run the per-detect-type ML.
/// (Settings/secrets are not needed here — the client is built by the plugin
/// service and all ML options come from the query's hyper-params JSON.)
async fn process_regular_query(
    client: &GrafanaClient,
    query: &backend::DataQuery<Value>,
    query_json: &Alert4MLQueryJson,
) -> rsod_core::Result<backend::DataResponse> {
    let ref_id = query.ref_id.clone();
    let engine = detector_by_name(&query_json.detect_type)
        .ok_or(RsodError::Validation("Unknown detect type"))?;
    let htr = effective_history_time_range(
        query_json.history_time_range,
        engine.default_history_duration_ms(),
    );
    let (from, to) = get_recalculate_time_range(query.time_range.from, query.time_range.to, htr);
    let panel_interval_ms = query.interval.as_millis() as i64;
    let interval_ms = effective_detect_interval_with_default(
        panel_interval_ms,
        query_json.detect_interval_ms,
        engine.default_detect_interval_ms(),
    );
    let max_dp = max_data_points_for_range(from, to, interval_ms, query.max_data_points);
    let targets =
        build_targets_with_interval(&query_json.targets, &ref_id, interval_ms, max_dp, from, to)?;
    let body = ProxyQueryBody {
        queries: targets,
        from,
        to,
        interval_ms,
    };
    // Extended window includes history+current in one upstream call. Sliding
    // cache reuses overlap and fetches only the left/right gaps when the panel
    // window moves.
    let rsp = history_cache::get_or_fetch(client, &body)
        .await
        .context("datasource query")?;
    let memory = Reservation::new(history_cache::response_bytes(&rsp))?;

    let wait = crate::metrics::WORKER_WAIT.start_timer();
    let permit = REGULAR_WORKERS
        .acquire()
        .await
        .classify(ErrorKind::Internal, "acquire detection worker")?;
    wait.observe_duration();
    let storage = client.storage.clone();
    let query_json = query_json.clone();
    let mut guard = CancellationGuard::new();
    let cancelled = guard.flag();
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _memory = memory;
        let mut frames_out: Vec<Frame> = Vec::new();
        for (resp_ref_id, data_response) in rsp.results {
            if data_response.frames.is_empty() {
                continue;
            }
            if resp_ref_id != ref_id {
                // Only our own refId can appear (it was injected into the targets).
                return Err(RsodError::Upstream {
                    status: None,
                    message: "unexpected refId".into(),
                });
            }
            let mut new_frames = Vec::new();
            for frame in &data_response.frames {
                if cancelled.load(Ordering::Relaxed) {
                    return Err(RsodError::Cancelled);
                }
                if frame.fields().is_empty() {
                    continue;
                }
                new_frames.push(process_detect(
                    &query_json,
                    &body,
                    frame,
                    &ref_id,
                    &storage,
                )?);
            }
            if query_json.render_mode() == RenderMode::Visualization {
                frames_out.extend(data_response.frames);
                frames_out.extend(new_frames);
            } else {
                frames_out.extend(new_frames);
            }
        }
        checked_response(ref_id, frames_out)
    })
    .await
    .classify(ErrorKind::Internal, "run detection worker")?;
    guard.disarm();
    result
}

/// Run the engine's detection for one frame and render the result. Mirrors the
/// Go `switch queryJson.DetectType` loop body, but dispatch is registry-driven
/// (`detector_by_name`) and rendering is driven by the result's `method`.
fn process_detect(
    query_json: &Alert4MLQueryJson,
    body: &ProxyQueryBody,
    frame: &Frame,
    ref_id: &str,
    storage: &Storage,
) -> rsod_core::Result<Frame> {
    let engine = detector_by_name(&query_json.detect_type)
        .ok_or(RsodError::Validation("Unknown detect type"))?;

    let series_key = frame_series_key(frame);
    let uk_uuid = UniqueKeysUuid {
        detect_type: &query_json.detect_type,
        support_detect: &query_json.support_detect,
        dashboard_uid: &query_json.unique_keys.dashboard_uid,
        panel_id: query_json.unique_keys.panel_id,
        series_ref_id: &query_json.unique_keys.series_ref_id,
        series_name: &series_key,
    }
    .to_uuid();
    // When a fixed detect interval is configured, fold it into the model key
    // so caches trained at another resolution are not reused.
    let uk_uuid = model_uuid_for_interval(&uk_uuid, body.interval_ms)?;

    // Prepare (current, history) per the engine's declared input contract.
    let cts: Vec<f64>;
    let cvals: Vec<f64>;
    let hts: Vec<f64>;
    let hvals: Vec<f64>;
    match engine.input_kind() {
        InputKind::WholeFrame => {
            let (ts, vals) = extract_timeseries(frame)?;
            cts = ts;
            cvals = vals;
            hts = Vec::new();
            hvals = Vec::new();
        }
        InputKind::HistoryCurrent => {
            // Must match the lookback used to extend `body.from` in
            // `process_regular_query`. Using the raw query value here left
            // history empty whenever the engine default filled in a duration
            // for the fetch (`durationMs == 0` → fetch extended, split at 0).
            let htr = effective_history_time_range(
                query_json.history_time_range,
                engine.default_history_duration_ms(),
            );
            let (current, history) = split_frames(frame, body.from, body.to, htr)?;
            let (a, b) = extract_timeseries(&current)?;
            let (c, d) = extract_timeseries(&history)?;
            cts = a;
            cvals = b;
            hts = c;
            hvals = d;
        }
    }

    let req = DetectRequest {
        storage: Some(storage),
        current: TimeSeriesInput::new(&cts, &cvals),
        history: TimeSeriesInput::new(&hts, &hvals),
        hyper_params: query_json.hyper_params.clone(),
        uuid: uk_uuid,
        interval_ms: body.interval_ms,
        cancelled: None,
    };

    let DetectOutput { result, method } = ml_call(|| engine.detect(&req))??;

    let series_name = series_display_name(frame, &query_json.series_label);
    render_detection(
        frame,
        &result,
        method,
        ref_id,
        &series_name,
        query_json.render_mode(),
    )
}

/// Fixed-resolution dual query: profile history + panel current, then one
/// detection per current frame with the index/key-matched history frame.
async fn process_history_current_dual_query(
    client: &GrafanaClient,
    query: &backend::DataQuery<Value>,
    query_json: &Alert4MLQueryJson,
) -> rsod_core::Result<(Vec<Frame>, Vec<Frame>)> {
    let engine = detector_by_name(&query_json.detect_type)
        .ok_or(RsodError::Validation("Unknown detect type"))?;
    let required = engine.minimum_history_ms(&query_json.hyper_params)?;
    let htr = HistoryTimeRange {
        duration_ms: effective_history_time_range(
            query_json.history_time_range,
            if required > 0 {
                required
            } else {
                engine.default_history_duration_ms()
            },
        )
        .duration_ms
        .max(required),
    };

    let (history_body, current_body, query_plan, schedule) =
        build_history_current_dual_query_bodies(
            query,
            query_json,
            htr,
            engine.default_detect_interval_ms(),
            engine.anchor_interval_ms(&query_json.hyper_params)?,
        )?;

    let time_stack = engine.name() == constant::BASELINE_DETECT_TYPE_DYNAMICS
        && query_json
            .hyper_params
            .get("timeStack")
            .is_some_and(Value::is_object);
    let display_step = if query_json.render_mode() == RenderMode::AlertSignal {
        query_plan.detect_interval_ms
    } else {
        query_plan.display_interval_ms
    };
    let mut hist_rsp = history_cache::get_or_fetch_chunked(client, &history_body)
        .await
        .context("detection history query")?;
    let mut memory = Reservation::new(history_cache::response_bytes(&hist_rsp))?;
    let mut new_frames = crate::blocks::Parts::default();
    let mut observed = crate::blocks::Parts::default();
    let mut cursor = schedule.from;
    while cursor < schedule.to {
        let history_points = history_cache::check_points(&hist_rsp, 0)?;
        let history_bytes = history_cache::response_bytes(&hist_rsp);
        let hist_frames = hist_rsp
            .results
            .get(&query.ref_id)
            .map(|r| r.frames.as_slice())
            .unwrap_or_default();
        let columns = hist_frames
            .iter()
            .map(|f| f.fields().len().saturating_sub(1).max(1))
            .sum();
        let end = crate::blocks::block_end(
            &query_plan,
            cursor,
            columns,
            history_points,
            query_json.render_mode() == RenderMode::AlertSignal,
        )?;
        let schedule = Schedule {
            from: cursor,
            to: end,
            ..schedule
        };
        let block = crate::tools::body_for_time_range(
            &current_body,
            chrono::DateTime::from_timestamp_millis(cursor)
                .ok_or(RsodError::Validation("invalid block start"))?,
            chrono::DateTime::from_timestamp_millis(end)
                .ok_or(RsodError::Validation("invalid block end"))?,
        )?;
        let cur_rsp = history_cache::fetch_uncached(history_points, client, &block)
            .await
            .context("detection current query")?;
        let bytes = history_bytes.saturating_add(history_cache::response_bytes(&cur_rsp));
        memory.resize(bytes)?;
        let cur_frames = cur_rsp
            .results
            .get(&query.ref_id)
            .map(|r| r.frames.as_slice())
            .unwrap_or_default();
        let mut seen = std::collections::HashSet::new();
        let history_index = series_index(hist_frames);
        for f in cur_frames {
            if f.fields().is_empty() {
                continue;
            }
            // Match history/current by full series identity; never silently pair
            // series by response order.
            let series_key = frame_series_key(f);
            if !seen.insert(series_key.clone()) {
                return Err(RsodError::Preprocessing(
                    "ambiguous current series identity".into(),
                ));
            }
            // Missing history for one series is an unavailable/warming detector,
            // not a normal result and not a whole-query failure. Empty training
            // input produces validity=false, rendered as null in AlertSignal.
            let (hts, hvals) = match history_index.get(&series_key) {
                Some(SeriesMatch::Unique(i)) => {
                    extract_timeseries_preserve_missing(&hist_frames[*i])?
                }
                Some(SeriesMatch::Ambiguous) | None => (Vec::new(), Vec::new()),
            };
            let (cts, cvals) = extract_timeseries_preserve_missing(f)?;

            let uk_uuid = UniqueKeysUuid {
                detect_type: &query_json.detect_type,
                support_detect: &query_json.support_detect,
                dashboard_uid: &query_json.unique_keys.dashboard_uid,
                panel_id: query_json.unique_keys.panel_id,
                series_ref_id: &query_json.unique_keys.series_ref_id,
                series_name: &series_key,
            }
            .to_uuid();
            let uk_uuid = model_uuid_for_query(
                engine.name(),
                &uk_uuid,
                current_body.interval_ms,
                &query_json.hyper_params,
                &query_json.targets,
            )?;

            let hyper_params = query_json.hyper_params.clone();
            let interval_ms = current_body.interval_ms;
            let wait = crate::metrics::WORKER_WAIT.start_timer();
            let workers = if query_json.detect_type == "kmeans" {
                &*KMEANS_WORKER_LIMIT
            } else {
                &*REGULAR_WORKERS
            };
            let permit = workers
                .clone()
                .acquire_owned()
                .await
                .classify(ErrorKind::Internal, "acquire detector worker")?;
            wait.observe_duration();
            let mut cancellation_guard = CancellationGuard::new();
            let cancelled = cancellation_guard.flag();
            let storage = client.storage.clone();
            let detected = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let req = DetectRequest {
                    storage: Some(storage.as_ref()),
                    current: TimeSeriesInput::new(&cts, &cvals),
                    history: TimeSeriesInput::new(&hts, &hvals),
                    hyper_params,
                    uuid: uk_uuid,
                    interval_ms,
                    cancelled: Some(cancelled),
                };
                ml_call(|| crate::windows::evaluate(engine, &req, schedule))
            })
            .await;
            cancellation_guard.disarm();
            let detected = detected.map_err(|e| {
                if e.is_cancelled() {
                    RsodError::Cancelled
                } else {
                    RsodError::external(ErrorKind::Internal, "detector worker failed", e)
                }
            })?;
            let Some(DetectOutput { mut result, method }) = detected?? else {
                continue;
            };
            if let Some(diagnostics) = &result.diagnostics {
                crate::metrics::readiness(engine.name(), &diagnostics.readiness);
            }
            let mut status = crate::render::readiness_metadata(engine.name(), &result);
            if let Some(info) = status.as_mut().filter(|_| time_stack) {
                let step = query_plan.detect_interval_ms;
                info["detectIntervalMs"] = step.into();
                info["displayIntervalMs"] = display_step.into();
                // A sparse series can be entirely absent from one or more blocks.
                info["expectedIntervals"] = query_plan.expected_eval_points.into();
                info["observedIntervals"] = crate::render::observed_intervals(&result, step).into();
                info["anomalyPoints"] = result.anomalies.iter().filter(|&&a| a > 0.).count().into();
            }
            if display_step > query_plan.detect_interval_ms {
                result = if time_stack {
                    sample_time_stack(result, display_step)?
                } else {
                    aggregate_detection_for_display(&result, display_step)?
                };
            }
            if let Some(info) = status.as_mut().filter(|_| time_stack) {
                info["displayPoints"] = result.timestamps.len().into();
            }

            if query_json.render_mode() == RenderMode::Visualization
                && method != rsod_core::DetectionMethod::Clustering
            {
                observed.push(
                    series_key.clone(),
                    crate::render::observed_frame(f, &result),
                )?;
            }
            let series_name = series_display_name(f, &query_json.series_label);
            let mut frame = render_detection(
                f,
                &result,
                method,
                &query.ref_id,
                &series_name,
                query_json.render_mode(),
            )?;
            if let Some(status) = status {
                frame
                    .meta
                    .get_or_insert_with(Default::default)
                    .custom
                    .get_or_insert_with(Default::default)
                    .insert("alert4ml".into(), status);
            }
            new_frames.push(series_key, frame)?;
        }
        cursor = end;
        if cursor < query_plan.eval_range.to.timestamp_millis() {
            memory.resize(bytes.saturating_mul(3))?;
            hist_rsp =
                crate::blocks::advance(&hist_rsp, &cur_rsp, schedule, current_body.interval_ms)?;
            memory.resize(history_cache::response_bytes(&hist_rsp))?;
        }
    }
    Ok((new_frames.finish()?, observed.finish()?))
}

/// Build fixed-resolution history/current upstream query bodies.
///
/// ```text
/// current: [panelFrom, panelTo]              @ detectIntervalMs
/// history: [firstAnchor - lookback, panelFrom) @ detectIntervalMs
/// ```
fn build_history_current_dual_query_bodies(
    query: &backend::DataQuery<Value>,
    query_json: &Alert4MLQueryJson,
    htr: HistoryTimeRange,
    default_detect_interval_ms: i64,
    cadence: i64,
) -> rsod_core::Result<(ProxyQueryBody, ProxyQueryBody, DetectionQueryPlan, Schedule)> {
    let requested_from = query.time_range.from;
    let requested_to = query.time_range.to;
    if requested_to < requested_from {
        return Err(RsodError::Validation("detection panel time range is empty"));
    }
    let plan = DetectionQueryPlan::new(
        requested_from,
        requested_to,
        query.interval.as_millis() as i64,
        query_json.detect_interval_ms,
        default_detect_interval_ms,
        htr.duration_ms,
        query.max_data_points,
    )?;
    let panel_interval = plan.detect_interval_ms;
    let history_interval = plan.detect_interval_ms;

    let panel_from = plan.eval_range.from;
    let panel_to = plan.eval_range.to;
    let schedule = Schedule::new(&plan, cadence, query_json.detect_type == "kmeans")?;
    let history_from = schedule.start(panel_interval)?;
    let hist_max_dp = max_data_points_for_range(history_from, panel_from, history_interval, 0);
    let cur_max_dp = max_data_points_for_range(panel_from, panel_to, panel_interval, 0);

    let hist_targets = build_targets_with_interval(
        &query_json.targets,
        &query.ref_id,
        history_interval,
        hist_max_dp,
        history_from,
        panel_from,
    )?;
    let cur_targets = build_targets_with_interval(
        &query_json.targets,
        &query.ref_id,
        panel_interval,
        cur_max_dp,
        panel_from,
        panel_to,
    )?;

    Ok((
        ProxyQueryBody {
            queries: hist_targets,
            from: history_from,
            to: panel_from,
            interval_ms: history_interval,
        },
        ProxyQueryBody {
            queries: cur_targets,
            from: panel_from,
            to: panel_to,
            interval_ms: panel_interval,
        },
        plan,
        schedule,
    ))
}

/// When `detect_interval_ms > 0`, derive a resolution-specific model key so a
/// fixed-interval run does not reuse caches trained under another step.
fn model_uuid_for_interval(base_uuid: &str, detect_interval_ms: i64) -> rsod_core::Result<String> {
    if detect_interval_ms <= 0 {
        return Ok(base_uuid.to_string());
    }
    // Go-JSON object with stable field order (single key).
    let extra = format!("{{\"intervalMs\":{}}}", detect_interval_ms);
    derive_uuid(base_uuid, &extra)
}

/// Return only the K-means hyperparameters that affect trained model artifacts.
///
/// `anomalyThreshold` is applied to the ensemble score at inference time. It
/// must not invalidate otherwise identical persisted models when an operator
/// tunes alert sensitivity.
fn kmeans_training_hyper_params(hyper_params: &serde_json::Value) -> serde_json::Value {
    let mut training_params = hyper_params.clone();
    if let serde_json::Value::Object(params) = &mut training_params {
        params.remove("anomalyThreshold");
        params.remove("minModelsForAlert");
        if let Some(serde_json::Value::Object(v2)) = params.get_mut("v2") {
            v2.retain(|key, _| key == "profile");
        }
    }
    training_params
}

/// Keep inference settings out of persistent model keys. Window results
/// still use the complete query, including bounds, in windows::evaluate.
fn model_uuid_for_query(
    algorithm: &str,
    base_uuid: &str,
    detect_interval_ms: i64,
    hyper_params: &serde_json::Value,
    targets: &[serde_json::Value],
) -> rsod_core::Result<String> {
    let training_hyper_params = if algorithm == crate::contract::constant::DETECT_TYPE_FORECAST {
        let mut training = hyper_params.clone();
        if let Some(params) = training.as_object_mut() {
            for key in [
                "intervalMode",
                "coverage",
                "detectPatterns",
                "detectShifts",
                "detectFreezes",
                "stdDevMultiplier",
                "allowNegativeBounds",
                "calibrateIntervals",
            ] {
                params.remove(key);
            }
            if let Some(legacy) = params.remove("nlags") {
                if params.get("nLags").is_none_or(Value::is_null) {
                    params.insert("nLags".into(), legacy);
                }
            }
        }
        training
    } else {
        kmeans_training_hyper_params(hyper_params)
    };
    let hyper_params = serde_json::to_string(&training_hyper_params).classify(
        ErrorKind::Model,
        "failed to serialize model hyperparameters",
    )?;
    let targets = serde_json::to_string(targets)
        .classify(ErrorKind::Model, "failed to serialize model targets")?;
    let extra = format!(
        "{{\"intervalMs\":{},\"preprocessingVersion\":1,\"hyperParams\":{},\"targets\":{}}}",
        detect_interval_ms, hyper_params, targets
    );
    derive_uuid(base_uuid, &extra)
}

#[cfg(test)]
mod tests {
    use super::{
        ensure_raw_point_budget, ml_call, model_uuid_for_query, series_display_name,
        CancellationGuard,
    };
    use crate::client::ProxyQueryBody;
    use crate::contract::{constant, Alert4MLQueryJson, HistoryTimeRange};
    use chrono::{DateTime, TimeZone, Utc};
    use grafana_plugin_sdk::prelude::*;

    /// The Go-era FFI boundary caught algorithm panics; the direct-call path
    /// must do the same so a degenerate series degrades to a per-query error
    /// instead of aborting the plugin process.
    #[test]
    fn ml_call_reports_panic_as_error() {
        let err = ml_call(|| -> Result<(), String> {
            panic!("Uniform::new called with `low >= high`");
        })
        .unwrap_err();
        assert_eq!(err.kind(), rsod_core::ErrorKind::Panic);
        let err = err.to_string();
        assert!(
            err.contains("algorithm panicked") && err.contains("low >= high"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn ml_call_passes_results_through() {
        let ok: Result<i32, String> = ml_call(|| Ok(42)).unwrap();
        assert_eq!(ok.unwrap(), 42);
        let err: Result<i32, String> = ml_call(|| Err("boom".to_string())).unwrap();
        assert_eq!(err.unwrap_err(), "boom");
    }

    #[test]
    fn actual_budget_is_enforced_across_all_returned_series() {
        assert!(ensure_raw_point_budget(
            crate::detection_query_plan::MAX_RAW_POINTS_PER_QUERY as usize
        )
        .is_ok());
        let err = ensure_raw_point_budget(
            crate::detection_query_plan::MAX_RAW_POINTS_PER_QUERY as usize + 1,
        )
        .unwrap_err();
        assert_eq!(err.kind(), rsod_core::ErrorKind::BudgetExceeded);
        let err = err.to_string();
        assert!(err.contains("BudgetExceeded"));
        assert!(err.contains("across all series"));
    }

    #[test]
    fn dropping_an_active_query_guard_cancels_blocking_work() {
        let flag = {
            let guard = CancellationGuard::new();
            guard.flag()
        };
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn forecast_model_identity_excludes_interval_settings_and_normalizes_lags() {
        let id = |params| {
            model_uuid_for_query(
                "forecast",
                "c138e166-a5c0-5c75-9528-da1950d6a57e",
                300000,
                &params,
                &[],
            )
            .unwrap()
        };
        let original = id(serde_json::json!({"nlags":12,"stdDevMultiplier":3}));
        assert_eq!(
            original,
            id(serde_json::json!({"nLags":12,"nlags":5,"intervalMode":"dynamic"}))
        );
        assert_eq!(
            original,
            id(
                serde_json::json!({"nLags":12,"calibrateIntervals":true,"allowNegativeBounds":true})
            )
        );
        assert_eq!(
            original,
            id(
                serde_json::json!({"nLags":12,"detectFreezes":false,"detectShifts":true,"detectPatterns":false})
            )
        );
        assert_ne!(original, id(serde_json::json!({"nLags":5})));
        assert_ne!(
            original,
            id(serde_json::json!({"nLags":12,"iterationLimit":32}))
        );
    }

    #[test]
    fn kmeans_model_identity_changes_with_step_config_and_query() {
        let base = "c138e166-a5c0-5c75-9528-da1950d6a57e";
        let original = model_uuid_for_query(
            "kmeans",
            base,
            60_000,
            &serde_json::json!({"maxModels": 18}),
            &[serde_json::json!({"expr": "rate(a[5m])"})],
        )
        .unwrap();
        let different_step = model_uuid_for_query(
            "kmeans",
            base,
            300_000,
            &serde_json::json!({"maxModels": 18}),
            &[serde_json::json!({"expr": "rate(a[5m])"})],
        )
        .unwrap();
        let different_config = model_uuid_for_query(
            "kmeans",
            base,
            60_000,
            &serde_json::json!({"maxModels": 2}),
            &[serde_json::json!({"expr": "rate(a[5m])"})],
        )
        .unwrap();
        let different_query = model_uuid_for_query(
            "kmeans",
            base,
            60_000,
            &serde_json::json!({"maxModels": 18}),
            &[serde_json::json!({"expr": "rate(b[5m])"})],
        )
        .unwrap();
        assert_ne!(original, different_step);
        assert_ne!(original, different_config);
        assert_ne!(original, different_query);
    }

    #[test]
    fn kmeans_model_identity_ignores_inference_only_anomaly_threshold() {
        let base = "c138e166-a5c0-5c75-9528-da1950d6a57e";
        let strict = model_uuid_for_query(
            "kmeans",
            base,
            60_000,
            &serde_json::json!({"maxModels": 18, "anomalyThreshold": 99}),
            &[serde_json::json!({"expr": "rate(a[5m])"})],
        )
        .unwrap();
        let sensitive = model_uuid_for_query(
            "kmeans",
            base,
            60_000,
            &serde_json::json!({"maxModels": 18, "anomalyThreshold": 90}),
            &[serde_json::json!({"expr": "rate(a[5m])"})],
        )
        .unwrap();
        let omitted = model_uuid_for_query(
            "kmeans",
            base,
            60_000,
            &serde_json::json!({"maxModels": 18}),
            &[serde_json::json!({"expr": "rate(a[5m])"})],
        )
        .unwrap();

        assert_eq!(strict, sensitive);
        assert_eq!(strict, omitted);
    }

    /// Every expected engine must be self-registered once the engine crates
    /// are linked into the binary (`force_link` / `assert_engines_registered`
    /// guarantee this).
    #[test]
    fn all_engines_are_registered() {
        super::assert_engines_registered();
        for name in [
            constant::BASELINE_DETECT_TYPE_DYNAMICS,
            constant::DETECT_TYPE_FORECAST,
            constant::DETECT_TYPE_KMEANS,
        ] {
            assert!(
                rsod_core::detector_by_name(name).is_some(),
                "engine '{name}' must be registered"
            );
        }
    }

    /// Regression for "bounds chart not shown in the panel": the forecaster
    /// used to emit epoch *seconds* in `DetectionResult.timestamps` while the
    /// contract (Go FFI chain and rsod-core) is epoch
    /// *millis*. `detection_frame` divides by 1000 to build `DateTime`, so a
    /// seconds value collapsed the whole axis into January 1970 and Grafana
    /// drew nothing.
    ///
    /// Full pipeline path: split fixture frame → forecast → detection_frame →
    /// JSON serialization. Data source:
    /// `dataset/testdata/artificialNoAnomaly/p24h_clean_art_daily_no_noise.csv`
    /// (4032 rows, 5-min step, epoch-seconds timestamps).
    #[test]
    fn forecast_pipeline_emits_millis_timestamps_and_real_bounds() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../dataset/testdata/artificialNoAnomaly/p24h_clean_art_daily_no_noise.csv"
        );
        let csv = std::fs::read_to_string(path).expect("fixture must exist");
        let mut times_s: Vec<f64> = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        for line in csv.lines().skip(1) {
            let mut cols = line.split(',');
            let t: f64 = cols.next().unwrap().parse().unwrap();
            let v: f64 = cols.next().unwrap().parse().unwrap();
            times_s.push(t);
            values.push(v);
        }
        assert_eq!(times_s.len(), 4032);

        // Wide frame like the upstream datasource returns: Time + value.
        let times: Vec<DateTime<Utc>> = times_s
            .iter()
            .map(|&t| Utc.timestamp_opt(t as i64, 0).unwrap())
            .collect();
        let frame = grafana_plugin_sdk::data::Frame::new("cpu_usage")
            .with_field(times.clone().into_field("Time"))
            .with_field(values.clone().into_field("value"));

        // Panel window = last 8h (96 rows); upstream fetch extended backwards
        // over the history duration (14d − 8h), so split gives
        // history = first 3936 rows, current = last 96 rows.
        let boundary_s = times_s[3936];
        let from = Utc.timestamp_opt(times_s[0] as i64, 0).unwrap();
        let to = Utc.timestamp_opt(times_s[4031] as i64, 0).unwrap();
        let htr = HistoryTimeRange {
            duration_ms: ((boundary_s - times_s[0]) * 1000.0) as i64,
        };
        let body = ProxyQueryBody {
            queries: Vec::new(),
            from,
            to,
            interval_ms: 300_000,
        };

        let query_json = Alert4MLQueryJson {
            detect_type: constant::DETECT_TYPE_FORECAST.to_string(),
            support_detect: String::new(),
            series_ref_id: String::new(),
            hyper_params: serde_json::json!({
                "periods": "24h,7d",
                "nLags": 5,
                "seed": 0,
                "logIterations": 0,
                "budget": 1.0,
                "numThreads": 1,
            }),
            targets: Vec::new(),
            show_anomaly_points: false,
            output_mode: None,
            series_label: "custom-label".to_string(),
            history_time_range: htr,
            detect_interval_ms: 0,
            scrape_interval_ms: None,
            unique_keys: Default::default(),
        };

        let storage = rsod_storage::Storage::new("forecast-test".into(), None);
        let out = super::process_detect(&query_json, &body, &frame, "A", &storage)
            .expect("forecast pipeline must succeed");

        let value = serde_json::to_value(&out).expect("frame must serialize");

        // The frontend-configured seriesLabel override drives the display
        // names (`A-custom-label-*`, and fillBelowTo stays consistent).
        let fields = value["schema"]["fields"].as_array().expect("schema.fields");
        assert_eq!(fields[1]["config"]["displayName"], "A-custom-label-Pred");
        assert_eq!(
            fields[2]["config"]["displayName"],
            "A-custom-label-lower_bound"
        );
        assert_eq!(
            fields[3]["config"]["displayName"],
            "A-custom-label-upper_bound"
        );
        assert_eq!(
            fields[3]["config"]["custom"]["fillBelowTo"],
            "A-custom-label-lower_bound"
        );
        assert_eq!(fields[4]["config"]["displayName"], "A-custom-label-Anomaly");

        // The rendered frame's time column must be real 2014 dates, not 1970:
        // proof the timestamps reached `detection_frame` as milliseconds.
        let time_col = value["data"]["values"][0].as_array().expect("Time column");
        // split_frame_by_time keeps [boundary, to): the last fixture row (== to)
        // is excluded, so the evaluation window is 95 rows.
        assert_eq!(time_col.len(), 95);
        // The SDK serializes Timestamp fields as epoch millis (numbers).
        let first_ms = time_col[0].as_i64().expect("Time values are epoch millis");
        assert!(
            first_ms > 1_300_000_000_000,
            "time column must be real 2014 timestamps, got {first_ms} (1970 → empty panel)"
        );

        // Bounds columns carry finite numbers with lower ≤ upper.
        let lower = value["data"]["values"][2].as_array().expect("lower_bound");
        let upper = value["data"]["values"][3].as_array().expect("upper_bound");
        assert_eq!(lower.len(), 95);
        assert_eq!(upper.len(), 95);
        for i in 0..95 {
            let l = lower[i].as_f64().expect("lower_bound must not be null");
            let u = upper[i].as_f64().expect("upper_bound must not be null");
            assert!(l.is_finite() && u.is_finite(), "bounds must be finite");
            assert!(l <= u, "lower {l} must not exceed upper {u} at row {i}");
        }
        assert_eq!(value["schema"]["meta"]["type"], "timeseries-wide");
    }

    /// Unit-level counterpart: the DetectionResult fed to the renderer carries
    /// epoch-millis timestamps that equal the input seconds × 1000 exactly.
    #[test]
    fn forecast_detection_result_timestamps_are_millis() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../dataset/testdata/artificialNoAnomaly/p24h_clean_art_daily_no_noise.csv"
        );
        let csv = std::fs::read_to_string(path).expect("fixture must exist");
        let mut times_s: Vec<f64> = Vec::new();
        let mut values: Vec<f64> = Vec::new();
        for line in csv.lines().skip(1) {
            let mut cols = line.split(',');
            times_s.push(cols.next().unwrap().parse().unwrap());
            values.push(cols.next().unwrap().parse().unwrap());
        }
        let (current_ts, current_vs) = (times_s[3936..].to_vec(), values[3936..].to_vec());
        let (history_ts, history_vs) = (times_s[..3936].to_vec(), values[..3936].to_vec());

        let options = rsod_forecaster::ForecasterOptions {
            model_name: "forecast".to_string(),
            periods: vec![288, 2016],
            uuid: "integration-test-uuid".to_string(),
            budget: Some(1.0),
            num_threads: Some(1),
            n_lags: Some(5),
            auto_lags: false,
            std_dev_multiplier: Some(2.0),
            allow_negative_bounds: Some(false),
            max_bin: Some(255),
            iteration_limit: None,
            timeout: None,
            stopping_rounds: None,
            seed: Some(0),
            log_iterations: Some(0),
        };
        let det = rsod_forecaster::forecast(
            rsod_core::TimeSeriesInput::new(&current_ts, &current_vs),
            rsod_core::TimeSeriesInput::new(&history_ts, &history_vs),
            &options,
        )
        .expect("forecast must succeed");
        assert_eq!(det.timestamps.len(), 96);
        for (i, ts) in current_ts.iter().enumerate() {
            assert_eq!(
                det.timestamps[i] as f64,
                (ts * 1000.0).round(),
                "timestamp at {i} must be epoch millis (input seconds × 1000)"
            );
            assert!(
                det.timestamps[i] > 1_300_000_000_000,
                "millis timestamp must be a real 2014 date, got {}",
                det.timestamps[i]
            );
        }
    }

    /// `seriesLabel` with `{{label}}` placeholders resolves per-frame against
    /// the upstream value-field labels, so one query with many Prometheus
    /// series gets distinct display-name segments.
    #[test]
    fn series_display_name_interpolates_label_placeholders() {
        let times: Vec<DateTime<Utc>> = vec![DateTime::from_timestamp(1_700_000_000, 0).unwrap()];
        let mut value_field: grafana_plugin_sdk::data::Field = vec![1.0].into_field("value");
        value_field.labels = [("__name__".to_string(), "node_load1".to_string())]
            .into_iter()
            .collect();
        let frame = grafana_plugin_sdk::data::Frame::new("")
            .with_field(times.into_field("Time"))
            .with_field(value_field);

        assert_eq!(series_display_name(&frame, "{{__name__}}"), "node_load1");
        // Without placeholders the override stays literal (existing behavior).
        assert_eq!(series_display_name(&frame, "custom"), "custom");
    }

    /// Grafana TestData and some JSON datasources return several unnamed,
    /// unlabelled frames whose numeric field names are the only stable series
    /// identity. They must not collapse into duplicate Alerting label sets.
    #[test]
    fn series_display_name_uses_value_field_for_unnamed_unlabelled_frames() {
        let times: Vec<DateTime<Utc>> = vec![DateTime::from_timestamp(1_700_000_000, 0).unwrap()];
        let first = grafana_plugin_sdk::data::Frame::new("")
            .with_field(times.clone().into_field("time"))
            .with_field(vec![1.0].into_field("X-series"));
        let second = grafana_plugin_sdk::data::Frame::new("")
            .with_field(times.into_field("time"))
            .with_field(vec![2.0].into_field("X-series1"));

        assert_eq!(series_display_name(&first, ""), "X-series");
        assert_eq!(series_display_name(&second, ""), "X-series1");
    }
}
