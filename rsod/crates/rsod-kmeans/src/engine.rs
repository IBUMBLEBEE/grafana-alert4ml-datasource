use hashlink::LinkedHashMap;
use rsod_core::{
    DetectOutput, DetectRequest, DetectionDiagnostics, DetectionMethod, DetectionResult, Detector,
    ErrorKind, ExternalResultExt, InputKind, QueryKind, RsodError,
};
use serde_json::Value;
#[cfg(test)]
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::config::{KmeansOptions, FEATURE_CONTEXT_POINTS};
use crate::ensemble::KmeansEnsemble;
use crate::features::{profiled, FeaturePoint, FeatureVector};
use crate::metric::{self, MetricKind};
use crate::model::KmeansModel;
use crate::storage::{Archive, Fingerprint};

const MODEL_VERSION: u32 = 1;
const DEFAULT_DETECT_INTERVAL_MS: i64 = 60_000;
const MIN_TRAIN_COVERAGE: f64 = 0.90;
const PROCESS_MODEL_CACHE_CAPACITY: usize = 1024;
// Count model payloads, calibration boxes and manifests. Bound the total
// retained snapshot payload at 16 MiB without locking other in-flight slots.
const MAX_SNAPSHOT_BYTES: usize = 16 * 1024;

type ModelSlot = Arc<Mutex<Option<Archive>>>;

#[derive(Default)]
struct ProcessModelCache {
    slots: LinkedHashMap<String, ModelSlot>,
}

impl ProcessModelCache {
    fn slot(&mut self, key: String, capacity: usize) -> Option<ModelSlot> {
        if let Some(slot) = self.slots.to_back(&key) {
            return Some(slot.clone());
        }
        if self.slots.len() >= capacity {
            // Keep in-flight training slots pinned, including their recency.
            // Never take a per-slot lock while holding the cache lock.
            let oldest_idle = self
                .slots
                .iter()
                .find(|(_, slot)| Arc::strong_count(slot) == 1)
                .map(|(key, _)| key.clone())?;
            self.slots.remove(&oldest_idle);
        }
        let slot = Arc::new(Mutex::new(None));
        self.slots.insert(key, slot.clone());
        Some(slot)
    }
}

fn model_cache() -> &'static Mutex<ProcessModelCache> {
    static CACHE: OnceLock<Mutex<ProcessModelCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ProcessModelCache::default()))
}

fn model_slot(scope: &str, uuid: &str) -> Option<ModelSlot> {
    if uuid.is_empty() {
        return None;
    }
    let key = format!("{}:{scope}:{uuid}", scope.len());
    let mut cache = model_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.slot(key, PROCESS_MODEL_CACHE_CAPACITY)
}

#[cfg(test)]
fn record_training(uuid: &str, anchor: i64) {
    let mut counts = training_counts().lock().unwrap_or_else(|e| e.into_inner());
    *counts.entry(format!("{uuid}:{anchor}")).or_default() += 1;
}

#[cfg(test)]
fn training_count(uuid: &str, anchor: i64) -> usize {
    training_counts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&format!("{uuid}:{anchor}"))
        .copied()
        .unwrap_or(0)
}

#[cfg(test)]
fn training_counts() -> &'static Mutex<HashMap<String, usize>> {
    static COUNTS: OnceLock<Mutex<HashMap<String, usize>>> = OnceLock::new();
    COUNTS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn parse_kmeans_hyper_params(value: &Value) -> rsod_core::Result<KmeansOptions> {
    let options = if value.is_null() {
        KmeansOptions::default()
    } else {
        serde_json::from_value(value.clone()).classify(
            ErrorKind::InvalidConfig,
            "failed to parse K-means hyper params",
        )?
    };
    options.validate()?;
    Ok(options)
}

fn expected_anchor(current_start: f64, retrain_every_secs: i64) -> i64 {
    let start = current_start.floor() as i64;
    start.div_euclid(retrain_every_secs) * retrain_every_secs
}

fn training_hash(options: &KmeansOptions, interval_ms: i64) -> blake3::Hasher {
    let mut hash = blake3::Hasher::new();
    hash.update(b"rsod-kmeans:features-v2:fit-v2:columnar");
    hash.update(&[options.v2.as_ref().map_or(0, |v| v.profile as u8 + 1)]);
    for number in [
        interval_ms as u64,
        options.train_window_secs as u64,
        options.max_iterations as u64,
        options.seed,
        options.min_train_vectors as u64,
        options.max_train_vectors as u64,
    ] {
        hash.update(&number.to_le_bytes());
    }
    hash
}

// Canonical little-endian bits retain NaNs and signed zeros. Hash contiguous
// columns in one pass without allocating a serialization buffer.
fn hash_column(hash: &mut blake3::Hasher, column: &[f64]) {
    hash.update(&(column.len() as u64).to_le_bytes());
    #[cfg(target_endian = "little")]
    hash.update(bytemuck::cast_slice(column));
    #[cfg(target_endian = "big")]
    for x in column {
        hash.update(&x.to_le_bytes());
    }
}

// A complete local grid has one feature at every index after the context.
// Use a conservative bound so even squared deviations cannot overflow.
// Seasonal features can be missing or depend on values outside the window.
fn complete_local_grid(times: &[f64], values: &[f64], interval_ms: i64) -> bool {
    let step = interval_ms as f64 / 1000.;
    times.len() > FEATURE_CONTEXT_POINTS
        && interval_ms > 0
        && times.windows(2).all(|p| p[1] - p[0] == step)
        && values.iter().all(|x| x.abs() <= 1e100)
}

fn window_hash(
    base: &blake3::Hasher,
    end: i64,
    times: &[f64],
    values: &[f64],
    seasonal: &[&FeaturePoint],
) -> Fingerprint {
    let mut hash = base.clone();
    hash.update(&end.to_le_bytes());
    hash_column(&mut hash, times);
    hash_column(&mut hash, values);
    for point in seasonal {
        hash.update(&point.timestamp.to_le_bytes());
        hash.update(&point.values[5].to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

struct TrainingIndex<'a> {
    points: Vec<&'a FeaturePoint>,
    sorted: bool,
    earliest: i64,
}

impl<'a> TrainingIndex<'a> {
    fn new(features: &'a [Option<FeaturePoint>]) -> Self {
        let points: Vec<_> = features.iter().flatten().collect();
        // A non-finite timestamp can split otherwise ordered runs. Preserve
        // input order for that case rather than changing deterministic samples.
        let sorted = points.is_sorted_by_key(|p| p.timestamp.floor() as i64);
        let earliest = if sorted {
            points.first().map(|p| p.timestamp.floor() as i64)
        } else {
            points.iter().map(|p| p.timestamp.floor() as i64).min()
        }
        .unwrap_or(i64::MAX);
        Self {
            points,
            sorted,
            earliest,
        }
    }

    fn window(&self, start: i64, end: i64) -> std::borrow::Cow<'_, [&'a FeaturePoint]> {
        if self.sorted {
            let lo = self
                .points
                .partition_point(|p| (p.timestamp.floor() as i64) < start);
            let hi = self
                .points
                .partition_point(|p| (p.timestamp.floor() as i64) < end);
            std::borrow::Cow::Borrowed(&self.points[lo..hi])
        } else {
            std::borrow::Cow::Owned(
                self.points
                    .iter()
                    .copied()
                    .filter(|p| (start..end).contains(&(p.timestamp.floor() as i64)))
                    .collect(),
            )
        }
    }
}

fn deterministic_sample(points: &[&FeaturePoint], limit: usize, vectors: &mut Vec<FeatureVector>) {
    vectors.clear();
    if points.len() <= limit {
        vectors.extend(points.iter().map(|p| p.values));
    } else {
        vectors.extend((0..limit).map(|i| points[i * points.len() / limit].values));
    }
}

#[cfg(test)]
fn train_ensemble(
    history_timestamps: &[f64],
    history_values: &[f64],
    interval_ms: i64,
    anchor: i64,
    options: &KmeansOptions,
    cancelled: Option<&std::sync::atomic::AtomicBool>,
) -> rsod_core::Result<KmeansEnsemble> {
    Ok(fit_windows(
        history_timestamps,
        history_values,
        interval_ms,
        anchor,
        options,
        cancelled,
        &Archive::default(),
    )?
    .ensemble)
}

struct Fit {
    metric: Option<MetricKind>,
    ensemble: KmeansEnsemble,
    input: Fingerprint,
    ids: Vec<Fingerprint>,
    trained: usize,
}

fn fit_windows(
    history_timestamps: &[f64],
    history_values: &[f64],
    interval_ms: i64,
    anchor: i64,
    options: &KmeansOptions,
    cancelled: Option<&std::sync::atomic::AtomicBool>,
    archive: &Archive,
) -> rsod_core::Result<Fit> {
    if cancelled.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
        return Err(RsodError::Cancelled);
    }
    if history_timestamps.len() != history_values.len() {
        return Err(RsodError::Validation("K-means history lengths differ"));
    }
    let metric = if options.profile() == crate::Profile::Metric {
        metric::complete_window(
            rsod_core::TimeSeriesInput::new(history_timestamps, history_values),
            anchor,
            options.train_window_secs,
            interval_ms,
        )
        .and_then(MetricKind::select)
    } else {
        None
    };
    let mut base = training_hash(options, interval_ms);
    if options.profile() == crate::Profile::Metric {
        // A new latest window can change the features even for an unchanged
        // older window. Include the resolved transform in both cache keys.
        base.update(&[metric.map_or(0, |kind| kind as u8)]);
    }
    let mut all = base.clone();
    all.update(&options.retrain_every_secs.to_le_bytes());
    all.update(&(options.max_models as u64).to_le_bytes());
    hash_column(&mut all, history_timestamps);
    hash_column(&mut all, history_values);
    let input = *all.finalize().as_bytes();
    if let Some((ids, models)) = archive.exact(anchor, input) {
        return Ok(Fit {
            metric,
            input,
            ids,
            trained: 0,
            ensemble: KmeansEnsemble {
                version: MODEL_VERSION,
                interval_ms,
                models,
            },
        });
    }
    // On a slide, check the original columns against the cached windows
    // before transforming them. Keep the shared index for cold starts,
    // heavily overlapping windows, gaps and seasonal counterparts.
    let profile = options.profile();
    let defer = !archive.is_empty()
        && profile != crate::Profile::Seasonal
        && options.retrain_every_secs >= options.train_window_secs / 2
        && complete_local_grid(history_timestamps, history_values, interval_ms);
    let features = if defer {
        None
    } else {
        Some(profiled(
            history_timestamps,
            history_values,
            interval_ms,
            profile,
            metric,
        )?)
    };
    let index = features.as_deref().map(TrainingIndex::new);
    let earliest = index.as_ref().map_or_else(
        || history_timestamps[FEATURE_CONTEXT_POINTS].floor() as i64,
        |idx| idx.earliest,
    );
    let mut vectors = Vec::new();
    let mut models = Vec::new();
    let mut ids = Vec::new();
    let mut trained = 0;

    let expected_vectors =
        (options.train_window_secs as u64 * 1000).div_ceil(interval_ms as u64) as usize;
    for offset in 0..options.max_models {
        if cancelled.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(RsodError::Cancelled);
        }
        let Some(window_end) = anchor.checked_sub(offset as i64 * options.retrain_every_secs)
        else {
            break;
        };
        if window_end <= earliest {
            break;
        }
        let window_start = window_end.saturating_sub(options.train_window_secs);
        let points = index
            .as_ref()
            .map(|idx| idx.window(window_start, window_end));
        // Include the eight causal observations before the first vector
        // in both the cache key and the input for any deferred transform.
        let (span, count) = if let Some(rows) = &points {
            let Some(first) = rows.first() else { continue };
            let last = rows[rows.len() - 1].source_index;
            (
                first.source_index - FEATURE_CONTEXT_POINTS..last + 1,
                rows.len(),
            )
        } else {
            let times = &history_timestamps[FEATURE_CONTEXT_POINTS..];
            let lo = times.partition_point(|t| (t.floor() as i64) < window_start);
            let hi = times.partition_point(|t| (t.floor() as i64) < window_end);
            (lo..hi + FEATURE_CONTEXT_POINTS, hi - lo)
        };
        let coverage = count as f64 / expected_vectors as f64;
        // `min_train_vectors` is tuned for the default one-minute grid. A
        // complete six-hour window contains only 72 vectors at 5m and 24 at
        // 15m, so requiring the absolute default of 120 would keep every
        // coarse-resolution ensemble warming up forever. Preserve the
        // configured floor when the grid can satisfy it, otherwise cap it at
        // the same 90% coverage requirement already enforced below.
        let coverage_vector_target =
            ((expected_vectors as f64 * MIN_TRAIN_COVERAGE).ceil() as usize).max(2);
        let required_vectors = options.min_train_vectors.min(coverage_vector_target);
        if count < required_vectors || coverage < MIN_TRAIN_COVERAGE {
            continue;
        }
        let times = &history_timestamps[span.clone()];
        let values = &history_values[span];
        let seasonal = if profile == crate::Profile::Seasonal {
            points.as_deref().unwrap()
        } else {
            &[]
        };
        let id = window_hash(&base, window_end, times, values, seasonal);
        ids.push(id);
        if let Some(model) = archive.find(&id) {
            models.push(model.clone());
            continue;
        }
        trained += 1;
        if let Some(rows) = points {
            deterministic_sample(&rows, options.max_train_vectors, &mut vectors);
        } else {
            let rows = profiled(times, values, interval_ms, profile, metric)?;
            let valid: Vec<_> = rows.iter().flatten().collect();
            debug_assert_eq!(valid.len(), count);
            deterministic_sample(&valid, options.max_train_vectors, &mut vectors);
        }
        let calibration = options
            .v2
            .as_ref()
            .map(|v| crate::Calibration::normalize(&mut vectors, coverage, v.profile));
        if vectors.iter().flatten().any(|v| !v.is_finite()) {
            return Err(RsodError::Preprocessing(
                "nonfinite training feature".into(),
            ));
        }
        let mut model = KmeansModel::train_with_cancel(
            &vectors,
            window_start,
            window_end,
            options.seed ^ window_end as u64,
            options.max_iterations,
            cancelled,
        )?;
        if let Some(mut calibration) = calibration {
            calibration.fit(&model, &vectors);
            model.calibration = Some(Box::new(calibration));
        }
        models.push(model);
    }
    Ok(Fit {
        metric,
        input,
        ids,
        trained,
        ensemble: KmeansEnsemble {
            version: MODEL_VERSION,
            interval_ms,
            models,
        },
    })
}

fn detect(req: &DetectRequest<'_>, options: &KmeansOptions) -> rsod_core::Result<DetectionResult> {
    if req.current.is_empty() {
        return Err(RsodError::EmptyData);
    }
    if req.interval_ms <= 0 {
        return Err(RsodError::InvalidConfig(
            "K-means detect interval must be > 0".into(),
        ));
    }
    if req.is_cancelled() {
        return Err(RsodError::Cancelled);
    }
    if options.profile() == crate::Profile::Seasonal && 86_400_000 % req.interval_ms != 0 {
        return Err(RsodError::Validation(
            "Seasonal K-means requires a step dividing one day",
        ));
    }
    let anchor = expected_anchor(req.current.timestamps[0], options.retrain_every_secs);
    let cancelled = req.cancelled.as_deref();
    let storage = req
        .storage
        .filter(|_| options.persist_model && !req.uuid.is_empty());
    let scope = req.storage.map_or("", |db| db.namespace());
    let slot = model_slot(scope, &req.uuid);
    let mut guard = slot
        .as_ref()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
    if req.is_cancelled() {
        return Err(RsodError::Cancelled);
    }
    let mut local = None;
    let state = guard.as_deref_mut().unwrap_or(&mut local);
    let archive = state.get_or_insert_with(|| {
        storage
            .and_then(|db| Archive::load(db, &req.uuid))
            .unwrap_or_default()
    });
    let fit = fit_windows(
        req.history.timestamps,
        req.history.values,
        req.interval_ms,
        anchor,
        options,
        cancelled,
        archive,
    )?;
    if req.is_cancelled() {
        return Err(RsodError::Cancelled);
    }
    let ensemble = fit.ensemble;
    crate::WINDOW_USAGE.record_batch(fit.trained, ensemble.models.len() - fit.trained);
    if fit.trained > 0 {
        #[cfg(test)]
        record_training(&req.uuid, anchor);
        crate::MODEL_USAGE.record_training();
    } else if !ensemble.models.is_empty() {
        crate::MODEL_USAGE.record_reuse();
    }
    if archive.publish(anchor, fit.input, fit.ids, &ensemble.models) {
        if let Some(db) = storage {
            archive.save(db, &req.uuid);
        }
    }
    archive.trim(MAX_SNAPSHOT_BYTES);
    if archive.bytes() > MAX_SNAPSHOT_BYTES {
        *state = None;
    }
    drop(guard);
    let active_models = ensemble.models.len();
    let (readiness, ready) = crate::v2::readiness(active_models, options);
    let reason = (!ready).then(|| {
        format!(
            "trained {active_models}/{} required models",
            options.min_models_for_alert
        )
    });

    // Range-query endpoints are commonly inclusive, so the history response
    // can end with the same aligned sample that starts the current response.
    // Keep the causal contract explicit: scoring context must be strictly
    // earlier than the first current point. This also discards any accidental
    // current/future rows returned by a datasource that ignores the requested
    // half-open history range.
    let current_start = req.current.timestamps[0];
    let history_end = req
        .history
        .timestamps
        .iter()
        .position(|timestamp| *timestamp >= current_start)
        .unwrap_or(req.history.len());
    let mut context_start = history_end.saturating_sub(FEATURE_CONTEXT_POINTS);
    if options.profile() == crate::Profile::Seasonal {
        context_start = context_start.min(
            req.history.timestamps[..history_end].partition_point(|t| *t < current_start - 86400.),
        );
    }
    let filter_enabled = options
        .v2
        .as_ref()
        .is_some_and(|o| o.noise_filter && o.profile != crate::Profile::Legacy)
        // Sparse features use pair counts, not raw levels.
        && fit.metric != Some(MetricKind::Sparse)
        && req.interval_ms <= 3_600_000;
    let short_window = (options.profile() == crate::Profile::Metric)
        .then(|| {
            (options.train_window_secs as u64 * 1000).div_ceil(req.interval_ms as u64) as usize
        })
        .filter(|&points| points < metric::MIN_POINTS);
    let feature_start = context_start;
    if filter_enabled {
        let start = req.history.timestamps[..history_end]
            .partition_point(|t| *t < current_start - crate::noise::LOOKBACK);
        context_start = context_start.min(start.saturating_sub(crate::noise::PRIME + 1));
    }
    let mut timestamps = req.history.timestamps[context_start..history_end].to_vec();
    let mut values = req.history.values[context_start..history_end].to_vec();
    let context_len = timestamps.len();
    timestamps.extend_from_slice(req.current.timestamps);
    values.extend_from_slice(req.current.values);
    let skip = feature_start - context_start;
    let features = profiled(
        &timestamps[skip..],
        &values[skip..],
        req.interval_ms,
        options.profile(),
        fit.metric,
    )?;
    let sparse = if options
        .v2
        .as_ref()
        .is_some_and(|v| v.sparse_counts && v.profile == crate::Profile::Balanced)
    {
        crate::sparse::SparseCounts::fit(
            req.history,
            anchor,
            options.train_window_secs,
            req.interval_ms,
        )
    } else {
        None
    };
    let mut decision = crate::v2::Decision::default();
    let mut noise = if filter_enabled {
        crate::noise::NoiseFilter::new(
            &timestamps,
            &values,
            req.interval_ms,
            &ensemble.models,
            short_window,
        )
    } else {
        None
    };
    if let Some(filter) = &mut noise {
        filter.prime(context_len);
    }
    let mut anomalies = vec![0.0; req.current.len()];
    let mut scores = vec![f64::NAN; req.current.len()];
    let mut validity = vec![false; req.current.len()];
    for (current_index, result_index) in (context_len - skip..features.len()).enumerate() {
        let Some(point) = &features[result_index] else {
            decision = crate::v2::Decision::default();
            if let Some(filter) = &mut noise {
                filter.gap();
            }
            continue;
        };
        let decision_result = if let Some(v2) = &options.v2 {
            decision.evaluate(
                &ensemble.models,
                &point.values,
                v2,
                options.anomaly_threshold,
                noise
                    .as_mut()
                    .is_none_or(|filter| filter.permits(result_index + skip)),
                // A valid feature already guarantees eight contiguous preceding points.
                sparse
                    .as_ref()
                    .map(|s| s.score(values[result_index + skip - 1], values[result_index + skip])),
            )
        } else {
            ensemble
                .score(&point.values, options.anomaly_threshold)
                .map(|s| (s.score, s.anomaly))
        };
        let Some((score, anomaly)) = decision_result else {
            continue;
        };
        scores[current_index] = score;
        validity[current_index] = ready;
        if ready && anomaly {
            anomalies[current_index] = 1.0;
        }
    }

    Ok(DetectionResult {
        timestamps: req
            .current
            .timestamps
            .iter()
            .copied()
            .map(rsod_core::types::epoch_millis)
            .collect(),
        values: req.current.values.to_vec(),
        observed_values: req.current.values.to_vec(),
        anomalies,
        scores: Some(scores),
        validity: Some(validity),
        diagnostics: Some(DetectionDiagnostics {
            readiness,
            active_models,
            required_models: options.min_models_for_alert,
            forecast: None,
            reason,
        }),
        upper_bound: None,
        lower_bound: None,
    })
}

#[derive(Debug)]
pub struct KmeansEngine;

impl Detector for KmeansEngine {
    fn name(&self) -> &'static str {
        "kmeans"
    }

    fn input_kind(&self) -> InputKind {
        InputKind::HistoryCurrent
    }

    fn query_kind(&self) -> QueryKind {
        QueryKind::HistoryCurrentDual
    }

    fn default_history_duration_ms(&self) -> i64 {
        KmeansOptions::default().history_duration_ms(DEFAULT_DETECT_INTERVAL_MS)
    }

    fn minimum_history_ms(&self, params: &Value) -> rsod_core::Result<i64> {
        let options = parse_kmeans_hyper_params(params)?;
        Ok(options.history_duration_ms(DEFAULT_DETECT_INTERVAL_MS))
    }

    fn anchor_interval_ms(&self, params: &Value) -> rsod_core::Result<i64> {
        Ok(parse_kmeans_hyper_params(params)?.retrain_every_secs * 1000)
    }

    fn default_detect_interval_ms(&self) -> i64 {
        DEFAULT_DETECT_INTERVAL_MS
    }

    fn detect(&self, req: &DetectRequest<'_>) -> rsod_core::Result<DetectOutput> {
        let options = parse_kmeans_hyper_params(&req.hyper_params)?;
        Ok(DetectOutput {
            result: detect(req, &options)?,
            method: DetectionMethod::Clustering,
        })
    }
}

static KMEANS_ENGINE: KmeansEngine = KmeansEngine;

inventory::submit! {
    &KMEANS_ENGINE as &'static dyn Detector
}

#[doc(hidden)]
pub fn force_link() {
    std::hint::black_box(&KMEANS_ENGINE as &dyn Detector);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::{DetectionReadiness, Detector, TimeSeriesInput};

    #[test]
    #[ignore = "requires a disposable PostgreSQL database"]
    fn postgres_v2_restarts_reuse_verified_models_and_reject_backfills() {
        use rsod_core::ModelStorage;
        let connect = || {
            rsod_storage::Storage::new(
                "kmeans-pg-replay".into(),
                Some(std::env::var("RSOD_TEST_PG_A").unwrap().parse().unwrap()),
            )
        };
        let db = connect();
        let uuid = "pg-restart";
        let key = format!("kmeans:v3:{uuid}");
        db.delete(&key).unwrap();
        let (ts, mut values) = replay_series(3601);
        let query = |storage: &dyn ModelStorage, values: &[f64]| {
            *model_slot(storage.namespace(), uuid)
                .unwrap()
                .lock()
                .unwrap() = None;
            KmeansEngine
                .detect(&DetectRequest {
                    history: TimeSeriesInput::new(&ts[..3600], &values[..3600]),
                    current: TimeSeriesInput::new(&ts[3600..], &values[3600..]),
                    storage: Some(storage),
                    uuid: uuid.into(),
                    interval_ms: 60000,
                    cancelled: None,
                    hyper_params: serde_json::json!({"v2":{}}),
                })
                .unwrap()
                .result
                .scores
                .unwrap()
        };
        let original = query(&db, &values);
        assert!(db.exists(&key).unwrap());
        drop(db);
        let db = connect();
        assert_eq!(query(&db, &values), original);
        assert_eq!(training_count(uuid, 216000), 1);
        values[3400] += 10.;
        query(&db, &values);
        assert_eq!(training_count(uuid, 216000), 2);
        db.delete(&key).unwrap();
    }

    #[test]
    fn metric_selection_invalidates_unchanged_older_windows_only_when_kind_changes() {
        let options = KmeansOptions {
            max_models: 2,
            v2: Some(crate::V2Options {
                profile: crate::Profile::Metric,
                ..Default::default()
            }),
            ..replay_options()
        };
        let (times, _) = replay_series(240);
        let mut values = vec![0.; 240];
        let mut archive = Archive::default();
        let anchor = 180 * 60;
        for (range, value, kind, trained) in [
            (0..0, 0., MetricKind::Sparse, 2),
            (0..0, 0., MetricKind::Sparse, 0),
            // Returned rows at and after the boundary cannot affect selection.
            (180..240, 99., MetricKind::Sparse, 0),
            (179..180, 11., MetricKind::Sparse, 1),
            // All older observations are identical, but their transform changes.
            (120..180, 5., MetricKind::Dense, 2),
        ] {
            values[range].fill(value);
            let fit =
                fit_windows(&times, &values, 60000, anchor, &options, None, &archive).unwrap();
            assert_eq!(fit.metric, Some(kind));
            assert_eq!(fit.trained, trained);
            assert_eq!(
                fit.ensemble,
                train_ensemble(&times[..180], &values[..180], 60000, anchor, &options, None)
                    .unwrap()
            );
            archive.publish(anchor, fit.input, fit.ids, &fit.ensemble.models);
        }
    }

    #[test]
    fn sparse_metric_ignores_isolated_peaks_and_never_bridges_missing_points() {
        let (times, _) = replay_series(141);
        let mut current = [100.; 21];
        current[..11].copy_from_slice(&[100., 0., 1., 2., 0., 3., 4., 0., 1., 1., 1.]);
        current[11] = f64::NAN;
        let history = [0.; 120];
        let request = DetectRequest {
            history: TimeSeriesInput::new(&times[..120], &history),
            current: TimeSeriesInput::new(&times[120..], &current),
            interval_ms: 60000,
            uuid: "sparse-metric".into(),
            storage: None,
            cancelled: None,
            hyper_params: serde_json::json!({"trainWindowSecs":3600, "retrainEverySecs":3600, "maxModels":1,
                "minModelsForAlert":1, "v2":{"profile":"metric","noiseFilter":true}}),
        };
        let out = KmeansEngine.detect(&request).unwrap().result;
        let valid = out.validity.unwrap();
        assert_eq!(
            &out.anomalies[..11],
            &[0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 1.]
        );
        assert!(valid[..11].iter().all(|v| *v));
        assert!(valid[11..20].iter().all(|v| !*v));
        assert!(valid[20] && out.anomalies[20] == 1.);
    }

    #[test]
    fn seasonal_revision_outside_local_window_invalidates_calibration() {
        let options = KmeansOptions {
            v2: Some(crate::V2Options {
                profile: crate::Profile::Seasonal,
                ..Default::default()
            }),
            ..replay_options()
        };
        assert_eq!(options.history_duration_ms(60000), 26 * 3600000);
        let (ts, mut values) = replay_series(1800);
        let anchor = 1800 * 60;
        let mut archive = Archive::default();
        for (change, trained) in [(false, 1), (false, 0), (true, 1)] {
            if change {
                values[330] += 10.;
            }
            let fit = fit_windows(&ts, &values, 60000, anchor, &options, None, &archive).unwrap();
            assert_eq!(fit.trained, trained);
            assert_eq!(
                fit.ensemble,
                train_ensemble(&ts, &values, 60000, anchor, &options, None).unwrap()
            );
            archive.publish(anchor, fit.input, fit.ids, &fit.ensemble.models);
        }
    }

    #[test]
    fn verified_incremental_matches_full_after_slide_backfill_and_context_change() {
        let options = KmeansOptions::default();
        let (ts, values) = replay_series(4000);
        let mut archive = Archive::default();
        let mut check = |end: usize, values: &[f64], expected: usize| {
            let anchor = end as i64 * 60;
            let start = end - 3600;
            let times = &ts[start..end];
            let vals = &values[start..end];
            let fit = fit_windows(times, vals, 60000, anchor, &options, None, &archive).unwrap();
            let full = train_ensemble(times, vals, 60000, anchor, &options, None).unwrap();
            assert_eq!(fit.ensemble, full);
            assert_eq!(fit.trained, expected);
            archive.publish(anchor, fit.input, fit.ids, &fit.ensemble.models);
        };
        check(3600, &values, 18);
        check(3600, &values, 0);
        check(3780, &values, 1);
        let mut revised = values;
        revised[3780 - 9 * 60 - 1] += 10.;
        check(3780, &revised, 3); // two overlapping windows and one preceding context
        revised[3780 - 57 * 60 - 1] += 30.;
        check(3780, &revised, 1);
        check(3780, &revised, 0);
    }

    #[test]
    fn deferred_windows_match_cold_fingerprints_and_models_on_revisions() {
        let options = KmeansOptions {
            v2: Some(crate::V2Options {
                profile: crate::Profile::Metric,
                ..Default::default()
            }),
            max_train_vectors: 121,
            ..Default::default()
        };
        let mut archive = Archive::default();
        let mut times: Vec<_> = (0..3780).map(|i| i as f64 * 60. + 0.25).collect();
        let mut values: Vec<_> = (0..3780).map(|i| (1 + i % 23) as f64).collect();
        let mut compare = |end: usize, times: &[f64], values: &[f64], expected| {
            let anchor = end as i64 * 60;
            let fit = |cache: &Archive| {
                fit_windows(
                    &times[end - 3600..end],
                    &values[end - 3600..end],
                    60_000,
                    anchor,
                    &options,
                    None,
                    cache,
                )
                .unwrap()
            };
            let full = fit(&Archive::default());
            let incremental = fit(&archive);
            assert_eq!(incremental.ids, full.ids);
            assert_eq!(incremental.ensemble, full.ensemble);
            assert_eq!(incremental.trained, expected);
            archive.publish(
                anchor,
                incremental.input,
                incremental.ids,
                &incremental.ensemble.models,
            );
        };
        compare(3600, &times, &values, 18);
        compare(3780, &times, &values, 1);
        values[3239] += 5.;
        compare(3780, &times, &values, 3);
        values[3239] = f64::NAN;
        compare(3780, &times, &values, 3);
        times[3000] += 2.;
        compare(3780, &times, &values, 2);
        times[3000] = times[2999];
        assert!(!complete_local_grid(&times, &vec![1.; times.len()], 60_000));
        assert!(!complete_local_grid(&times[..20], &[f64::MAX; 20], 60_000));
    }

    #[test]
    fn partial_snapshot_does_not_freeze_readiness_or_survive_changed_training_params() {
        let db = rsod_storage::Storage::new("revision".into(), None);
        let (ts, values) = replay_series(3601);
        let run = |start: usize, seed: u64, threshold: u8| {
            KmeansEngine
                .detect(&DetectRequest {
                    history: TimeSeriesInput::new(&ts[start..3600], &values[start..3600]),
                    current: TimeSeriesInput::new(&ts[3600..], &values[3600..]),
                    storage: Some(&db),
                    uuid: "revision".into(),
                    interval_ms: 60000,
                    cancelled: None,
                    hyper_params: serde_json::json!({"seed":seed,"anomalyThreshold":threshold}),
                })
                .unwrap()
                .result
                .diagnostics
                .unwrap()
                .readiness
        };
        assert_eq!(run(2500, 1, 99), DetectionReadiness::WarmingUp);
        assert_eq!(run(0, 1, 99), DetectionReadiness::Ready);
        let remove = || {
            *model_slot("revision", "revision").unwrap().lock().unwrap() = None;
        };
        remove();
        assert_eq!(run(0, 1, 95), DetectionReadiness::Ready);
        assert_eq!(training_count("revision", 216000), 2);
        run(0, 2, 95);
        assert_eq!(training_count("revision", 216000), 3);
    }

    #[test]
    fn replay_sliding_ensemble_matches_full_retraining_only_for_unchanged_history() {
        use std::time::{Duration, Instant};
        let options = KmeansOptions::default();
        let newest_only = KmeansOptions {
            max_models: 1,
            min_models_for_alert: 1,
            ..options.clone()
        };
        let stride = options.retrain_every_secs;
        for step in [60_i64, 300, 900] {
            let first = options.history_duration_ms(step * 1000) / 1000;
            let times: Vec<_> = (0..first + 9 * stride)
                .step_by(step as usize)
                .map(|t| t as f64)
                .collect();
            let values: Vec<_> = times
                .iter()
                .map(|t| (t / 900.).sin() + (t / 3600.).cos())
                .collect();
            let fit = |end, values: &[f64], config: &KmeansOptions| {
                let until = (end / step) as usize;
                let start = ((end - first) / step) as usize;
                train_ensemble(
                    &times[start..until],
                    &values[start..until],
                    step * 1000,
                    end,
                    config,
                    None,
                )
                .unwrap()
            };
            let mut archive = Archive::default();
            let mut verified = |end: i64, values: &[f64]| {
                let until = (end / step) as usize;
                let start = ((end - first) / step) as usize;
                let output = fit_windows(
                    &times[start..until],
                    &values[start..until],
                    step * 1000,
                    end,
                    &options,
                    None,
                    &archive,
                )
                .unwrap();
                archive.publish(end, output.input, output.ids, &output.ensemble.models);
                archive.trim(MAX_SNAPSHOT_BYTES);
                (output.ensemble, output.trained)
            };
            let mut verified_time = Duration::ZERO;
            let mut rolling = fit(first, &values, &options);
            assert_eq!(verified(first, &values), (rolling.clone(), 18));
            assert_eq!(rolling.models.len(), options.max_models);
            let (mut full_time, mut incremental_time) = (Duration::ZERO, Duration::ZERO);
            for shift in 1..=8 {
                let anchor = first + shift * stride;
                let start = Instant::now();
                let expected = fit(anchor, &values, &options);
                full_time += start.elapsed();
                let start = Instant::now();
                let mut newest = fit(anchor, &values, &newest_only);
                rolling.models.pop();
                newest.models.append(&mut rolling.models);
                rolling = newest;
                incremental_time += start.elapsed();
                let start = Instant::now();
                let (actual, trained) = verified(anchor, &values);
                verified_time += start.elapsed();
                assert_eq!(actual, expected);
                assert_eq!(trained, 1);
                // Equality covers centroids, normalization extrema, window
                // boundaries and the exact set of models used for voting.
                assert_eq!(rolling, expected);
            }
            println!(
                "step={step}s shifts=8 verified_us={} full_us={} incremental_us={}",
                verified_time.as_micros(),
                full_time.as_micros(),
                incremental_time.as_micros()
            );
            // A backfill outside the newest window invalidates older members.
            let end = first + 8 * stride;
            let mut revised = values.clone();
            revised[((end - 3 * stride) / step) as usize] += 100.;
            let refitted = fit(end, &revised, &options);
            assert_eq!(refitted.models[0], rolling.models[0]);
            assert_ne!(refitted, rolling);
            let (corrected, trained) = verified(end, &revised);
            assert_eq!(corrected, refitted);
            assert_eq!(trained, 2);
        }
    }

    #[test]
    fn indexed_windows_match_full_scan_with_gaps_boundaries_and_reordered_runs() {
        let mut features: Vec<_> = (0..50)
            .map(|i| {
                (i % 7 != 0).then_some(FeaturePoint {
                    timestamp: i as f64 - 10.5,
                    source_index: i,
                    values: [i as f64; 6],
                })
            })
            .collect();
        let mut actual = Vec::new();
        for sorted in [true, false] {
            if !sorted {
                features.rotate_left(20);
            }
            let index = TrainingIndex::new(&features);
            assert_eq!(index.sorted, sorted);
            for end in -12..45 {
                let start = end - 15;
                let full: Vec<_> = features
                    .iter()
                    .flatten()
                    .filter(|p| (start..end).contains(&(p.timestamp.floor() as i64)))
                    .map(|p| p.values)
                    .collect();
                for limit in [2, 11, 100] {
                    let expected: Vec<_> = if full.len() <= limit {
                        full.clone()
                    } else {
                        (0..limit).map(|i| full[i * full.len() / limit]).collect()
                    };
                    let points = index.window(start, end);
                    assert_eq!(points.len(), full.len());
                    deterministic_sample(&points, limit, &mut actual);
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn oversized_snapshot_is_not_retained() {
        let model = KmeansModel {
            window_start: 0,
            window_end: 60,
            centers: [[0.; 6]; 2],
            min_distance: 0.,
            max_distance: 1.,
            calibration: None,
        };
        let mut archive = Archive::default();
        assert!(archive.bytes() < MAX_SNAPSHOT_BYTES);
        archive.publish(
            60,
            [0; 32],
            (0..150u8).map(|i| [i; 32]).collect(),
            &vec![model; 150],
        );
        assert!(archive.bytes() > MAX_SNAPSHOT_BYTES);
    }

    #[test]
    fn model_lru_refreshes_hits_and_never_evicts_busy_slots() {
        let mut cache = ProcessModelCache::default();
        let a = cache.slot("a".into(), 2).unwrap();
        let b = cache.slot("b".into(), 2).unwrap();
        assert!(cache.slot("c".into(), 2).is_none());
        assert!(Arc::ptr_eq(&a, &cache.slot("a".into(), 2).unwrap()));
        drop(a);
        drop(b);
        let c = cache.slot("c".into(), 2).unwrap();
        assert!(!cache.slots.contains_key("b"));
        drop(cache.slot("a".into(), 2).unwrap());
        drop(cache.slot("d".into(), 2).unwrap());
        assert!(!cache.slots.contains_key("a"));
        assert!(Arc::ptr_eq(&c, &cache.slot("c".into(), 2).unwrap()));
        assert_eq!(cache.slots.len(), 2);
    }

    #[test]
    fn model_cache_is_scoped_even_when_training_keys_match() {
        let a = super::model_slot("org-a", "cpu").unwrap();
        let b = super::model_slot("org-b", "cpu").unwrap();
        assert!(!std::sync::Arc::ptr_eq(&a, &b));
        assert!(std::sync::Arc::ptr_eq(
            &a,
            &super::model_slot("org-a", "cpu").unwrap()
        ));
    }

    #[test]
    fn required_history_includes_training_windows_and_grid_alignment() {
        assert_eq!(
            KmeansEngine.minimum_history_ms(&Value::Null).unwrap(),
            60 * 3_600_000
        );
        let params =
            serde_json::json!({"maxModels":24, "trainWindowSecs":7200,"retrainEverySecs":14400});
        assert_eq!(
            KmeansEngine.minimum_history_ms(&params).unwrap(),
            98 * 3_600_000
        );
        assert!(KmeansEngine
            .minimum_history_ms(&serde_json::json!({"maxModels":0}))
            .is_err());
    }

    #[test]
    fn defaults_require_a_fixed_detect_interval_and_return_clustering() {
        let options = parse_kmeans_hyper_params(&serde_json::Value::Null).unwrap();
        assert_eq!(options.max_models, 18);
        assert_eq!(KmeansEngine.query_kind(), QueryKind::HistoryCurrentDual);
    }

    #[test]
    fn enough_history_produces_aligned_scores() {
        let step = 60.0;
        let history_count = 60 * 60;
        let history_ts: Vec<f64> = (0..history_count).map(|i| i as f64 * step).collect();
        let history_values: Vec<f64> = (0..history_count)
            .map(|i| ((i as f64) / 15.0).sin())
            .collect();
        let current_ts: Vec<f64> = (history_count..history_count + 20)
            .map(|i| i as f64 * step)
            .collect();
        let current_values: Vec<f64> = (history_count..history_count + 20)
            .map(|i| ((i as f64) / 15.0).sin())
            .collect();
        let params = serde_json::json!({
            "minModelsForAlert": 1,
            "maxModels": 1,
            "minTrainVectors": 20,
            "persistModel": false
        });
        let req = DetectRequest {
            storage: None,
            current: TimeSeriesInput::new(&current_ts, &current_values),
            history: TimeSeriesInput::new(&history_ts, &history_values),
            hyper_params: params,
            uuid: String::new(),
            interval_ms: 60_000,
            cancelled: None,
        };
        let output = KmeansEngine.detect(&req).unwrap();
        assert_eq!(
            output.result.scores.as_ref().unwrap().len(),
            current_ts.len()
        );
        assert!(output.result.validity.as_ref().unwrap().iter().all(|v| *v));
    }

    #[test]
    fn shared_history_current_boundary_is_causal_for_detect_intervals() {
        for interval_secs in [300_i64, 60] {
            let history_count = 400_i64;
            // Inclusive range-query endpoints can return the evaluation start
            // as both the final history point and the first current point.
            let history_ts: Vec<f64> = (0..=history_count)
                .map(|i| (i * interval_secs) as f64)
                .collect();
            let history_values: Vec<f64> = (0..=history_count)
                .map(|i| ((i as f64) / 15.0).sin())
                .collect();
            let current_ts: Vec<f64> = (history_count..history_count + 20)
                .map(|i| (i * interval_secs) as f64)
                .collect();
            let current_values: Vec<f64> = (history_count..history_count + 20)
                .map(|i| 1_000.0 + ((i as f64) / 15.0).sin())
                .collect();
            let req = DetectRequest {
                storage: None,
                current: TimeSeriesInput::new(&current_ts, &current_values),
                history: TimeSeriesInput::new(&history_ts, &history_values),
                hyper_params: serde_json::json!({
                    "minModelsForAlert": 1,
                    "maxModels": 1,
                    "minTrainVectors": 20,
                    "persistModel": false
                }),
                uuid: String::new(),
                interval_ms: interval_secs * 1_000,
                cancelled: None,
            };

            let output = KmeansEngine.detect(&req).unwrap_or_else(|error| {
                panic!("{interval_secs}s detect interval rejected a shared boundary: {error}")
            });
            assert_eq!(output.result.timestamps.len(), current_ts.len());
            assert_eq!(output.result.observed_values, current_values);
        }
    }

    #[test]
    fn coarse_detect_intervals_train_default_models_and_detect_an_obvious_spike() {
        for interval_secs in [300_i64, 900] {
            let history_count = 60 * 60 * 60 / interval_secs;
            let history_ts: Vec<f64> = (0..history_count)
                .map(|i| (i * interval_secs) as f64)
                .collect();
            let history_values: Vec<f64> = (0..history_count)
                .map(|i| ((i as f64) / 15.0).sin() + 0.1 * ((i as f64) / 41.0).cos())
                .collect();
            let current_ts: Vec<f64> = (history_count..history_count + 20)
                .map(|i| (i * interval_secs) as f64)
                .collect();
            let mut current_values: Vec<f64> = (history_count..history_count + 20)
                .map(|i| ((i as f64) / 15.0).sin() + 0.1 * ((i as f64) / 41.0).cos())
                .collect();
            current_values[10] += 1_000.0;
            let req = DetectRequest {
                storage: None,
                current: TimeSeriesInput::new(&current_ts, &current_values),
                history: TimeSeriesInput::new(&history_ts, &history_values),
                hyper_params: serde_json::json!({ "persistModel": false }),
                uuid: String::new(),
                interval_ms: interval_secs * 1_000,
                cancelled: None,
            };

            let output = KmeansEngine.detect(&req).unwrap();
            let diagnostics = output.result.diagnostics.unwrap();
            assert_eq!(
                diagnostics.readiness,
                DetectionReadiness::Ready,
                "{interval_secs}s detect interval stayed warming up: {diagnostics:?}"
            );
            assert_eq!(diagnostics.active_models, 18);
            assert!(
                output.result.anomalies.iter().any(|value| *value > 0.0),
                "{interval_secs}s detect interval suppressed an obvious spike"
            );
        }
    }

    #[test]
    fn incomplete_model_set_is_warming_up_not_normal() {
        let step = 60.0;
        let history_ts: Vec<f64> = (0..400).map(|i| i as f64 * step).collect();
        let history_values: Vec<f64> = (0..400).map(|i| ((i as f64) / 15.0).sin()).collect();
        let current_ts: Vec<f64> = (400..420).map(|i| i as f64 * step).collect();
        let current_values: Vec<f64> = (400..420).map(|i| ((i as f64) / 15.0).sin()).collect();
        let req = DetectRequest {
            storage: None,
            current: TimeSeriesInput::new(&current_ts, &current_values),
            history: TimeSeriesInput::new(&history_ts, &history_values),
            hyper_params: serde_json::json!({
                "minModelsForAlert": 2,
                "maxModels": 2,
                "minTrainVectors": 20,
                "persistModel": false
            }),
            uuid: String::new(),
            interval_ms: 60_000,
            cancelled: None,
        };
        let output = KmeansEngine.detect(&req).unwrap();
        assert_eq!(
            output.result.diagnostics.as_ref().unwrap().readiness,
            DetectionReadiness::WarmingUp
        );
        assert!(output
            .result
            .validity
            .as_ref()
            .unwrap()
            .iter()
            .all(|valid| !valid));
    }

    #[test]
    fn missing_history_is_warming_up_with_only_invalid_points() {
        let current_ts: Vec<f64> = (0..20).map(|i| i as f64 * 60.0).collect();
        let current_values: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let req = DetectRequest {
            storage: None,
            current: TimeSeriesInput::new(&current_ts, &current_values),
            history: TimeSeriesInput::new(&[], &[]),
            hyper_params: serde_json::json!({
                "minModelsForAlert": 1,
                "maxModels": 1,
                "minTrainVectors": 20,
                "persistModel": false
            }),
            uuid: String::new(),
            interval_ms: 60_000,
            cancelled: None,
        };

        let output = KmeansEngine.detect(&req).unwrap();

        assert_eq!(
            output.result.diagnostics.as_ref().unwrap().readiness,
            DetectionReadiness::WarmingUp
        );
        assert_eq!(output.result.validity, Some(vec![false; current_ts.len()]));
        assert_eq!(output.result.anomalies, vec![0.0; current_ts.len()]);
    }

    fn replay_options() -> KmeansOptions {
        KmeansOptions {
            train_window_secs: 60 * 60,
            retrain_every_secs: 60 * 60,
            max_models: 1,
            min_models_for_alert: 1,
            anomaly_threshold: 99.0,
            min_train_vectors: 20,
            max_train_vectors: 1_440,
            max_iterations: 100,
            seed: 0x4b4d_4541_4e53,
            v2: None,
            persist_model: false,
        }
    }

    fn replay_series(count: usize) -> (Vec<f64>, Vec<f64>) {
        let timestamps = (0..count).map(|i| i as f64 * 60.0).collect();
        let values = (0..count)
            .map(|i| {
                let x = i as f64;
                (x / 7.0).sin() + 0.25 * (x / 19.0).cos()
            })
            .collect();
        (timestamps, values)
    }

    #[test]
    fn training_window_does_not_use_points_at_or_after_its_anchor() {
        let options = replay_options();
        let anchor = 2 * 60 * 60;
        let (timestamps_at_anchor, values_at_anchor) = replay_series(120);
        let (timestamps_with_future, mut values_with_future) = replay_series(140);
        for value in &mut values_with_future[120..] {
            *value += 1_000_000.0;
        }

        let at_anchor = train_ensemble(
            &timestamps_at_anchor,
            &values_at_anchor,
            60_000,
            anchor,
            &options,
            None,
        )
        .unwrap();
        let with_future = train_ensemble(
            &timestamps_with_future,
            &values_with_future,
            60_000,
            anchor,
            &options,
            None,
        )
        .unwrap();

        assert_eq!(at_anchor, with_future);
        assert_eq!(at_anchor.models.len(), 1);
        assert_eq!(at_anchor.models[0].window_end, anchor);
    }

    #[test]
    fn historical_replay_is_reproducible_without_database_state() {
        let options = replay_options();
        let (history_ts, history_values) = replay_series(120);
        let (all_ts, all_values) = replay_series(140);
        let current_ts = &all_ts[120..];
        let current_values = &all_values[120..];
        let params = serde_json::to_value(options).unwrap();

        let replay = || {
            KmeansEngine
                .detect(&DetectRequest {
                    storage: None,
                    current: TimeSeriesInput::new(current_ts, current_values),
                    history: TimeSeriesInput::new(&history_ts, &history_values),
                    hyper_params: params.clone(),
                    uuid: String::new(),
                    interval_ms: 60_000,
                    cancelled: None,
                })
                .unwrap()
                .result
        };

        let first = replay();
        let second = replay();
        assert_eq!(first.timestamps, second.timestamps);
        assert_eq!(first.values, second.values);
        assert_eq!(first.observed_values, second.observed_values);
        assert_eq!(first.anomalies, second.anomalies);
        assert_eq!(first.scores, second.scores);
        assert_eq!(first.validity, second.validity);
        let first_diagnostics = first.diagnostics.unwrap();
        let second_diagnostics = second.diagnostics.unwrap();
        assert_eq!(first_diagnostics.readiness, second_diagnostics.readiness);
        assert_eq!(
            first_diagnostics.active_models,
            second_diagnostics.active_models
        );
        assert_eq!(
            first_diagnostics.required_models,
            second_diagnostics.required_models
        );
        assert_eq!(first_diagnostics.reason, second_diagnostics.reason);
    }

    #[test]
    fn concurrent_identical_window_trains_once() {
        use std::sync::{Arc, Barrier};

        let uuid = "kmeans-single-flight-test".to_string();
        let anchor = expected_anchor(400.0 * 60.0, KmeansOptions::default().retrain_every_secs);
        let before = training_count(&uuid, anchor);
        let barrier = Arc::new(Barrier::new(2));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let uuid = uuid.clone();
            let barrier = barrier.clone();
            threads.push(std::thread::spawn(move || {
                let history_ts: Vec<f64> = (0..400).map(|i| i as f64 * 60.0).collect();
                let history_values: Vec<f64> =
                    (0..400).map(|i| ((i as f64) / 15.0).sin()).collect();
                let current_ts: Vec<f64> = (400..420).map(|i| i as f64 * 60.0).collect();
                let current_values: Vec<f64> =
                    (400..420).map(|i| ((i as f64) / 15.0).sin()).collect();
                let req = DetectRequest {
                    storage: None,
                    current: TimeSeriesInput::new(&current_ts, &current_values),
                    history: TimeSeriesInput::new(&history_ts, &history_values),
                    hyper_params: serde_json::json!({
                        "minModelsForAlert": 1,
                        "maxModels": 1,
                        "minTrainVectors": 20,
                        "persistModel": false
                    }),
                    uuid,
                    interval_ms: 60_000,
                    cancelled: None,
                };
                barrier.wait();
                KmeansEngine.detect(&req).unwrap();
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(training_count(&uuid, anchor) - before, 1);
    }
}
