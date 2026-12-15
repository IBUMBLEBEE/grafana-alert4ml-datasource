//! In-process LRU+TTL cache for upstream datasource query responses.
//!
//! Phase 1: exact / subset hits.
//! Phase 2: sliding-window reuse — keep overlapping history and fetch only the
//! missing left and/or right gap, then merge frames.
//! Phase 3: optional durability via `rsod-storage` **Postgres only**.
//! Trial (in-memory SQLite) skips persist — it cannot survive restart and would
//! only add sync serialize/DB cost on every store.
//! When durable: memory miss may hydrate from storage; writes are deferred on a
//! blocking pool so the query path is not stalled.
//!
//! Caches **raw upstream frames**, not ML models.

mod flight;

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use rsod_core::{ErrorKind, ExternalResultExt, ModelStorage};
use rsod_storage::Storage;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tracing::{debug, info, warn};

use crate::client::{GrafanaClient, GrafanaDataResponse, GrafanaQueryDataResponse, ProxyQueryBody};
use crate::tools::{
    body_for_time_range, clone_frame, concat_frames, series_index, split_frame_by_time, SeriesMatch,
};

const DEFAULT_CAPACITY: usize = 64;
const DEFAULT_TTL: Duration = Duration::from_secs(120);
pub const MAX_UPSTREAM_POINTS_PER_CHUNK: i64 = 10_000;
pub const MAX_CONCURRENT_UPSTREAM_REQUESTS: usize = 4;
const PERSIST_PREFIX: &str = "history_cache:";
const PERSIST_VERSION: u32 = 1;

/// Process-wide bound for datasource proxy calls. Chunking bounds the size of
/// each request; this gate separately prevents concurrent panels and alert
/// evaluations from multiplying upstream load without limit.
pub(crate) static UPSTREAM_REQUEST_LIMIT: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_CONCURRENT_UPSTREAM_REQUESTS)));

const MAX_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_ENTRY_BYTES: usize = 16 * 1024 * 1024;
static PERSIST_WORKERS: Semaphore = Semaphore::const_new(2);

/// Estimate retained frame payloads without encoding the time series. The SDK
/// supports fixed-width fields up to 8 bytes and variable-width UTF-8. Charge
/// 8 bytes plus validity per row, plus UTF-8 bytes and serialized metadata.
pub(crate) fn response_bytes(response: &GrafanaQueryDataResponse) -> usize {
    use grafana_plugin_sdk::arrow2::array::Utf8Array;
    use std::mem::size_of_val;
    let mut total = size_of::<CacheEntry>() + size_of_val(response);
    for (id, result) in &response.results {
        total = total.saturating_add(id.len() + size_of_val(result));
        for frame in &result.frames {
            total = total.saturating_add(size_of_val(frame) + frame.name.len());
            if let Some(meta) = &frame.meta {
                total = total.saturating_add(metadata_bytes(meta));
            }
            for field in frame.fields() {
                let values = field.values();
                total = total
                    .saturating_add(size_of_val(field) + size_of_val(values) + field.name.len())
                    .saturating_add(values.len().saturating_mul(9));
                if let Some(strings) = values.as_any().downcast_ref::<Utf8Array<i32>>() {
                    total = total.saturating_add(strings.values().len());
                }
                for (key, value) in &field.labels {
                    total = total.saturating_add(key.len() + value.len() + 2 * size_of::<String>());
                }
                if let Some(config) = &field.config {
                    total = total.saturating_add(metadata_bytes(config));
                }
            }
        }
    }
    total
}

fn metadata_bytes(value: &impl Serialize) -> usize {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(buf.len());
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Counter(0);
    if serde_json::to_writer(&mut count, value).is_err() {
        return usize::MAX;
    }
    count.0
}

struct CacheEntry {
    scope: String,
    stored_at: Instant,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    response: Arc<GrafanaQueryDataResponse>,
    bytes: usize,
}

/// Exact-match + sliding-window upstream response cache (LRU + TTL).
pub struct HistoryCache {
    capacity: usize,
    used_bytes: usize,
    max_bytes: usize,
    ttl: Duration,
    map: HashMap<u64, CacheEntry>,
    order: VecDeque<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlidePlan {
    /// Cached window fully covers the request — trim only.
    Cover,
    /// Request extends past cached `to`; reuse overlap and fetch the right gap.
    ExtendRight,
    /// Request extends before cached `from`; reuse overlap and fetch the left gap.
    ExtendLeft,
    /// Request extends past both edges; reuse the cached middle and fetch both gaps.
    ExtendBoth,
    /// No useful overlap — full fetch.
    Miss,
}

impl HistoryCache {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            capacity: capacity.max(1),
            used_bytes: 0,
            max_bytes: MAX_CACHE_BYTES,
            ttl,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn touch(&mut self, key: u64) {
        if let Some(pos) = self.order.iter().position(|k| *k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
    }

    fn get_entry(&mut self, key: u64, now: Instant) -> Option<&CacheEntry> {
        let expired = match self.map.get(&key) {
            Some(entry) => now.duration_since(entry.stored_at) > self.ttl,
            None => return None,
        };
        if expired {
            self.remove(key);
            return None;
        }
        self.touch(key);
        self.map.get(&key)
    }

    fn put(&mut self, key: u64, entry: CacheEntry) -> bool {
        if entry.bytes > self.max_bytes.min(MAX_ENTRY_BYTES) {
            return false;
        }
        self.remove(key);
        while self.map.len() >= self.capacity || self.used_bytes > self.max_bytes - entry.bytes {
            let Some(&old) = self.order.front() else {
                return false;
            };
            self.remove(old);
        }
        self.used_bytes += entry.bytes;
        self.order.push_back(key);
        self.map.insert(key, entry);
        true
    }

    fn remove(&mut self, key: u64) {
        if let Some(entry) = self.map.remove(&key) {
            self.used_bytes -= entry.bytes;
        }
        if let Some(pos) = self.order.iter().position(|k| *k == key) {
            self.order.remove(pos);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

type LookupHit = (
    SlidePlan,
    DateTime<Utc>,
    DateTime<Utc>,
    Arc<GrafanaQueryDataResponse>,
    Instant,
);

pub(crate) fn resident_bytes() -> usize {
    global()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .used_bytes
}

fn global() -> &'static Mutex<HistoryCache> {
    static CACHE: OnceLock<Mutex<HistoryCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HistoryCache::new(DEFAULT_CAPACITY, DEFAULT_TTL)))
}

/// Durable blob written through `rsod-storage` (models table).
#[derive(Serialize, Deserialize)]
struct PersistBlob<T = GrafanaQueryDataResponse> {
    version: u32,
    from_ms: i64,
    to_ms: i64,
    expires_at_ms: i64,
    response: T,
}

fn persist_storage_key(key: u64) -> String {
    format!("{PERSIST_PREFIX}{key:016x}")
}

fn wall_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn persist_save(
    storage: &Storage,
    key: u64,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    response: &GrafanaQueryDataResponse,
    expires_at_ms: i64,
) {
    let blob = PersistBlob {
        version: PERSIST_VERSION,
        from_ms: from.timestamp_millis(),
        to_ms: to.timestamp_millis(),
        expires_at_ms,
        response,
    };
    // JSON may be larger than the Arrow payload. Stop encoding at the same cap.
    struct Limited(Vec<u8>);
    impl std::io::Write for Limited {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if buf.len() > MAX_ENTRY_BYTES - self.0.len() {
                return Err(std::io::Error::other("history entry too large"));
            }
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut bytes = Limited(Vec::new());
    if serde_json::to_writer(&mut bytes, &blob).is_err() {
        return;
    }
    if let Err(e) = storage.save_owned(&persist_storage_key(key), bytes.0) {
        warn!(kind = ?e.kind(), key, "history cache persist write failed");
    }
}

fn persist_load(
    storage: &Storage,
    key: u64,
) -> Option<(DateTime<Utc>, DateTime<Utc>, GrafanaQueryDataResponse, i64)> {
    let bytes = match storage.load_bounded(&persist_storage_key(key), MAX_ENTRY_BYTES) {
        Ok(Some(b)) if !b.is_empty() => b,
        Ok(_) => return None,
        Err(e) => {
            debug!(kind = ?e.kind(), key, "history cache persist read failed");
            return None;
        }
    };
    let blob: PersistBlob = match serde_json::from_slice(&bytes) {
        Ok(b) => b,
        Err(e) => {
            debug!(error = %e, key, "history cache persist decode failed");
            return None;
        }
    };
    if blob.version != PERSIST_VERSION {
        debug!(
            key,
            version = blob.version,
            "history cache persist version mismatch"
        );
        return None;
    }
    let now_ms = wall_now_ms();
    if blob.expires_at_ms <= now_ms {
        let _ = storage.delete(&persist_storage_key(key));
        return None;
    }
    let from = DateTime::from_timestamp_millis(blob.from_ms)?;
    let to = DateTime::from_timestamp_millis(blob.to_ms)?;
    Some((from, to, blob.response, blob.expires_at_ms))
}

/// Memory miss → try durable store; on hit, hydrate LRU with remaining TTL.
async fn try_hydrate_from_persist(
    storage: &Arc<Storage>,
    key: u64,
    req_from: DateTime<Utc>,
    req_to: DateTime<Utc>,
) -> Option<LookupHit> {
    if !storage.is_durable() {
        return None;
    }
    let permit = PERSIST_WORKERS.try_acquire().ok()?;
    let storage = storage.clone();
    let scope = storage.namespace().to_owned();
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        persist_load(&storage, key)
    });
    // Persistence is an optimization. Do not wait for a slow DB on a cold miss.
    // The permit stays in the blocking job even if we stop waiting.
    let loaded = match tokio::time::timeout(Duration::from_millis(200), task)
        .await
        .ok()?
    {
        Ok(v) => v?,
        Err(e) => {
            debug!(error = %e, key, "history cache persist hydrate join failed");
            return None;
        }
    };
    hydrate_loaded_entry(scope, key, loaded, req_from, req_to)
}

fn hydrate_loaded_entry(
    scope: String,
    key: u64,
    loaded: (DateTime<Utc>, DateTime<Utc>, GrafanaQueryDataResponse, i64),
    req_from: DateTime<Utc>,
    req_to: DateTime<Utc>,
) -> Option<LookupHit> {
    let (from, to, response, expires_at_ms) = loaded;
    let remaining_ms = u64::try_from(expires_at_ms.checked_sub(wall_now_ms())?).ok()?;
    if remaining_ms == 0 {
        return None;
    }
    let remaining = Duration::from_millis(remaining_ms);
    let ttl = {
        match global().lock() {
            Ok(cache) => cache.ttl,
            Err(_) => DEFAULT_TTL,
        }
    };
    // Back-date `stored_at` so in-memory TTL matches remaining wall-clock life.
    let stored_at = Instant::now()
        .checked_sub(ttl.saturating_sub(remaining))
        .unwrap_or_else(Instant::now);

    info!(
        key,
        ?from,
        ?to,
        "upstream history cache persist hit; hydrating memory"
    );
    let bytes = response_bytes(&response);
    let response = Arc::new(response);
    let entry = CacheEntry {
        scope,
        from,
        to,
        stored_at,
        bytes,
        response: response.clone(),
    };
    if !global().lock().ok()?.put(key, entry) {
        return None;
    }
    Some((
        slide_plan(from, to, req_from, req_to),
        from,
        to,
        response,
        stored_at,
    ))
}

/// Series fingerprint: datasource scope + interval + queries with time params
/// normalized so a sliding window still hits the same entry.
fn series_key(scope: &str, body: &ProxyQueryBody, chunked: bool) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    scope.hash(&mut hasher);
    chunked.hash(&mut hasher);
    body.interval_ms.hash(&mut hasher);
    let normalized = normalize_queries_for_key(&body.queries);
    match serde_json::to_string(&normalized) {
        Ok(s) => s.hash(&mut hasher),
        Err(_) => "queries-serialize-error".hash(&mut hasher),
    }
    hasher.finish()
}

fn normalize_queries_for_key(queries: &[serde_json::Value]) -> Vec<serde_json::Value> {
    use crate::tools::rewrite_embedded_time_range;
    let mut out = Vec::with_capacity(queries.len());
    for q in queries {
        let Some(mut obj) = q.as_object().cloned() else {
            out.push(q.clone());
            continue;
        };
        // Pin embedded times so slides don't change the series fingerprint.
        rewrite_embedded_time_range(&mut obj, 0, 0);
        obj.remove("maxDataPoints");
        out.push(serde_json::Value::Object(obj));
    }
    out
}

fn slide_plan(
    cached_from: DateTime<Utc>,
    cached_to: DateTime<Utc>,
    req_from: DateTime<Utc>,
    req_to: DateTime<Utc>,
) -> SlidePlan {
    if req_to <= req_from || cached_to <= cached_from {
        return SlidePlan::Miss;
    }
    // No temporal overlap.
    if req_to <= cached_from || req_from >= cached_to {
        return SlidePlan::Miss;
    }
    // Full cover (exact or subset).
    if req_from >= cached_from && req_to <= cached_to {
        return SlidePlan::Cover;
    }
    let extends_left = req_from < cached_from;
    let extends_right = req_to > cached_to;
    match (extends_left, extends_right) {
        (false, true) => SlidePlan::ExtendRight,
        (true, false) => SlidePlan::ExtendLeft,
        (true, true) => SlidePlan::ExtendBoth,
        (false, false) => SlidePlan::Cover,
    }
}

fn clone_query_response(
    rsp: &GrafanaQueryDataResponse,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let mut results = HashMap::with_capacity(rsp.results.len());
    for (ref_id, data) in &rsp.results {
        let frames = data
            .frames
            .iter()
            .map(clone_frame)
            .collect::<Result<Vec<_>, _>>()?;
        results.insert(ref_id.clone(), GrafanaDataResponse { frames });
    }
    Ok(GrafanaQueryDataResponse { results })
}

pub(crate) fn trim_response(
    rsp: &GrafanaQueryDataResponse,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let mut results = HashMap::with_capacity(rsp.results.len());
    for (ref_id, data) in &rsp.results {
        let mut frames = Vec::with_capacity(data.frames.len());
        for frame in &data.frames {
            if frame.fields().is_empty() {
                frames.push(clone_frame(frame)?);
            } else {
                frames.push(split_frame_by_time(frame, from, to)?);
            }
        }
        results.insert(ref_id.clone(), GrafanaDataResponse { frames });
    }
    Ok(GrafanaQueryDataResponse { results })
}

pub(crate) fn merge_responses(
    left: &GrafanaQueryDataResponse,
    right: &GrafanaQueryDataResponse,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let mut results = HashMap::with_capacity(left.results.len());
    for (ref_id, left_data) in &left.results {
        let right_frames = right
            .results
            .get(ref_id)
            .map(|d| d.frames.as_slice())
            .unwrap_or(&[]);
        if right_frames.is_empty() {
            results.insert(
                ref_id.clone(),
                GrafanaDataResponse {
                    frames: left_data
                        .frames
                        .iter()
                        .map(clone_frame)
                        .collect::<Result<Vec<_>, _>>()?,
                },
            );
            continue;
        }
        let mut frames = Vec::with_capacity(left_data.frames.len().max(right_frames.len()));
        let right_index = series_index(right_frames);
        let mut used_right = vec![false; right_frames.len()];
        for left_frame in &left_data.frames {
            let identity = crate::tools::frame_series_key(left_frame);
            match right_index.get(&identity).copied() {
                Some(SeriesMatch::Ambiguous) => {
                    return Err(rsod_core::RsodError::Preprocessing(format!(
                        "history cache merge: ambiguous series identity {identity:?} for refId {ref_id}"
                    )));
                }
                Some(SeriesMatch::Unique(index)) => {
                    used_right[index] = true;
                    frames.push(concat_frames(left_frame, &right_frames[index])?);
                }
                None => frames.push(clone_frame(left_frame)?),
            }
        }
        for (index, frame) in right_frames.iter().enumerate() {
            if !used_right[index] {
                frames.push(clone_frame(frame)?);
            }
        }
        results.insert(ref_id.clone(), GrafanaDataResponse { frames });
    }
    // Keep any refIds that only appear on the right.
    for (ref_id, right_data) in &right.results {
        if results.contains_key(ref_id) {
            continue;
        }
        results.insert(
            ref_id.clone(),
            GrafanaDataResponse {
                frames: right_data
                    .frames
                    .iter()
                    .map(clone_frame)
                    .collect::<Result<Vec<_>, _>>()?,
            },
        );
    }
    Ok(GrafanaQueryDataResponse { results })
}

fn chunk_ranges(body: &ProxyQueryBody) -> Vec<(DateTime<Utc>, DateTime<Utc>)> {
    if body.interval_ms <= 0 || body.to <= body.from {
        return vec![(body.from, body.to)];
    }
    // Prometheus-style range endpoints are inclusive. A span of N-1 steps
    // therefore yields at most N points; adjacent chunks share one boundary
    // sample, which extraction later de-duplicates by timestamp.
    let span_ms = body
        .interval_ms
        .saturating_mul(MAX_UPSTREAM_POINTS_PER_CHUNK - 1);
    if span_ms <= 0 || (body.to - body.from).num_milliseconds() <= span_ms {
        return vec![(body.from, body.to)];
    }
    let mut ranges = Vec::new();
    let mut from = body.from;
    while from < body.to {
        let candidate = from + chrono::Duration::milliseconds(span_ms);
        let to = candidate.min(body.to);
        ranges.push((from, to));
        if to >= body.to {
            break;
        }
        from = to;
    }
    ranges
}

async fn query_upstream(
    client: &GrafanaClient,
    body: &ProxyQueryBody,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let wait = crate::metrics::UPSTREAM_WAIT.start_timer();
    let _permit = UPSTREAM_REQUEST_LIMIT
        .clone()
        .acquire_owned()
        .await
        .classify(ErrorKind::Internal, "acquire upstream permit")?;
    wait.observe_duration();
    let _timer = crate::metrics::UPSTREAM.start_timer();
    let result = client.data_source_query(body).await;
    if result.is_err() {
        crate::metrics::UPSTREAM_ERRORS.inc();
    }
    result
}

/// Fetch a fixed-resolution range in bounded, sequential chunks. Sequential
/// execution avoids one logical query consuming multiple permits and makes
/// cancellation immediate when the owning async future is dropped. The
/// process-wide gate in `query_upstream` bounds concurrency across queries.
pub async fn fetch_uncached(
    previous: usize,
    client: &GrafanaClient,
    body: &ProxyQueryBody,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let ranges = chunk_ranges(body);
    let mut merged: Option<GrafanaQueryDataResponse> = None;
    let mut memory = crate::query_memory::Reservation::new(0)?;
    let end = ranges.len();
    for (i, (from, to)) in ranges.into_iter().enumerate() {
        let chunk = body_for_time_range(body, from, to)?;
        let response = query_upstream(client, &chunk).await?;
        check_points(&response, 0)?;
        let combined = match merged {
            Some(previous) => merge_responses(&previous, &response)?,
            None => response,
        };
        check_points(&combined, previous)?;
        if i + 1 < end {
            memory.resize(response_bytes(&combined))?;
        }
        merged = Some(combined);
    }
    Ok(merged.unwrap_or(GrafanaQueryDataResponse {
        results: HashMap::new(),
    }))
}

async fn fetch_for_mode(
    client: &GrafanaClient,
    body: &ProxyQueryBody,
    chunked: bool,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    if chunked {
        fetch_uncached(0, client, body).await
    } else {
        query_upstream(client, body).await
    }
}

/// Look up / sliding-merge a cached upstream response, or fetch the full window.
///
/// Lock is not held across network calls. Phase 3: memory miss consults
/// `rsod-storage` before hitting the upstream.
pub async fn get_or_fetch(
    client: &GrafanaClient,
    body: &ProxyQueryBody,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    get_or_fetch_with_mode(client, body, false).await
}

/// K-means history cache path: identical sliding-cache semantics, with every
/// upstream gap fetch split at the fixed-resolution point limit.
pub async fn get_or_fetch_chunked(
    client: &GrafanaClient,
    body: &ProxyQueryBody,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    get_or_fetch_with_mode(client, body, true).await
}

async fn get_or_fetch_with_mode(
    client: &GrafanaClient,
    body: &ProxyQueryBody,
    chunked: bool,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let identity = flight::Key::new(client.cache_scope(), body, chunked)?;
    flight::run(identity, || load_history(client, body, chunked)).await
}

async fn load_history(
    client: &GrafanaClient,
    body: &ProxyQueryBody,
    chunked: bool,
) -> rsod_core::Result<GrafanaQueryDataResponse> {
    let scope = client.cache_scope();
    let key = series_key(scope, body, chunked);
    let req_from = body.from;
    let req_to = body.to;

    let plan_and_cached = {
        match global().lock() {
            Ok(mut cache) => cache
                .get_entry(key, Instant::now())
                .filter(|entry| entry.scope == scope)
                .map(|entry| {
                    let plan = slide_plan(entry.from, entry.to, req_from, req_to);
                    (
                        plan,
                        entry.from,
                        entry.to,
                        entry.response.clone(),
                        entry.stored_at,
                    )
                }),
            Err(e) => {
                debug!(error = %e, "upstream history cache lock poisoned; bypassing");
                None
            }
        }
    };

    let plan_and_cached = match plan_and_cached {
        Some(hit) => Some(hit),
        None => try_hydrate_from_persist(&client.storage, key, req_from, req_to).await,
    };

    crate::metrics::cache_lookup(match plan_and_cached.as_ref().map(|hit| hit.0) {
        Some(SlidePlan::Cover) => "cover",
        Some(SlidePlan::Miss) | None => "miss",
        Some(_) => "partial",
    });
    if let Some((plan, cached_from, cached_to, cached_rsp, stored_at)) = plan_and_cached {
        match plan {
            SlidePlan::Cover => {
                info!(
                    key,
                    ?cached_from,
                    ?cached_to,
                    "upstream history cache cover hit"
                );
                let trimmed = if req_from == cached_from && req_to == cached_to {
                    clone_query_response(&cached_rsp)?
                } else {
                    trim_response(&cached_rsp, req_from, req_to)?
                };
                return Ok(trimmed);
            }
            SlidePlan::ExtendRight => {
                info!(
                    key,
                    ?cached_to,
                    ?req_to,
                    "upstream history cache sliding extend right"
                );
                let reused = trim_response(&cached_rsp, req_from, cached_to)?;
                let _memory = crate::query_memory::Reservation::new(response_bytes(&reused))?;
                let gap_body = body_for_time_range(body, cached_to, req_to)?;
                let gap_rsp = fetch_for_mode(client, &gap_body, chunked).await?;
                let merged = merge_responses(&reused, &gap_rsp)?;
                store(
                    &client.storage,
                    key,
                    req_from,
                    req_to,
                    &merged,
                    chunked,
                    stored_at,
                )?;
                return Ok(merged);
            }
            SlidePlan::ExtendLeft => {
                info!(
                    key,
                    ?req_from,
                    ?cached_from,
                    "upstream history cache sliding extend left"
                );
                let reused = trim_response(&cached_rsp, cached_from, req_to)?;
                let _memory = crate::query_memory::Reservation::new(response_bytes(&reused))?;
                let gap_body = body_for_time_range(body, req_from, cached_from)?;
                let gap_rsp = fetch_for_mode(client, &gap_body, chunked).await?;
                let merged = merge_responses(&gap_rsp, &reused)?;
                store(
                    &client.storage,
                    key,
                    req_from,
                    req_to,
                    &merged,
                    chunked,
                    stored_at,
                )?;
                return Ok(merged);
            }
            SlidePlan::ExtendBoth => {
                info!(
                    key,
                    ?req_from,
                    ?cached_from,
                    ?cached_to,
                    ?req_to,
                    "upstream history cache sliding extend both"
                );
                let reused = trim_response(&cached_rsp, cached_from, cached_to)?;
                let _memory = crate::query_memory::Reservation::new(response_bytes(&reused))?;
                let left_body = body_for_time_range(body, req_from, cached_from)?;
                let right_body = body_for_time_range(body, cached_to, req_to)?;
                let (left_rsp, right_rsp) = tokio::try_join!(
                    fetch_for_mode(client, &left_body, chunked),
                    fetch_for_mode(client, &right_body, chunked),
                )?;
                let merged_left = merge_responses(&left_rsp, &reused)?;
                let merged = merge_responses(&merged_left, &right_rsp)?;
                store(
                    &client.storage,
                    key,
                    req_from,
                    req_to,
                    &merged,
                    chunked,
                    stored_at,
                )?;
                return Ok(merged);
            }
            SlidePlan::Miss => {
                info!(key, "upstream history cache slide miss");
            }
        }
    } else {
        info!(key, "upstream history cache cold miss");
    }

    let rsp = fetch_for_mode(client, body, chunked).await?;
    store(
        &client.storage,
        key,
        req_from,
        req_to,
        &rsp,
        chunked,
        Instant::now(),
    )?;
    Ok(rsp)
}

fn store(
    storage: &Arc<Storage>,
    key: u64,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    rsp: &GrafanaQueryDataResponse,
    chunked: bool,
    stored_at: Instant,
) -> rsod_core::Result<()> {
    if chunked {
        check_points(rsp, 0)?;
    }
    let bytes = response_bytes(rsp);
    if bytes > MAX_ENTRY_BYTES {
        return Ok(());
    }
    let Ok(stored) = clone_query_response(rsp) else {
        return Ok(());
    };
    let response = Arc::new(stored);
    let entry = CacheEntry {
        scope: storage.namespace().to_owned(),
        from,
        to,
        stored_at,
        bytes,
        response: response.clone(),
    };
    let Ok(mut cache) = global().lock() else {
        return Ok(());
    };
    // Sliding a window cannot renew the oldest observations. Otherwise a
    // frequently refreshed panel would never see upstream corrections.
    let remaining = cache.ttl.saturating_sub(stored_at.elapsed());
    if remaining.is_zero() || !cache.put(key, entry) || !storage.is_durable() {
        return Ok(());
    }
    let expires_at_ms = wall_now_ms() + remaining.as_millis() as i64;
    drop(cache);
    // Optional writes must not queue extra copies of frames under saturation.
    if let Ok(permit) = PERSIST_WORKERS.try_acquire() {
        let storage = storage.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            persist_save(&storage, key, from, to, &response, expires_at_ms);
        });
    }
    Ok(())
}

pub fn check_points(
    response: &GrafanaQueryDataResponse,
    previous: usize,
) -> rsod_core::Result<usize> {
    let total = response
        .results
        .values()
        .flat_map(|r| &r.frames)
        .try_fold(previous, |total, frame| {
            let columns = frame.fields().len().saturating_sub(1).max(1);
            crate::frame_ops::frame_row_count(frame)
                .checked_mul(columns)
                .and_then(|n| total.checked_add(n))
        })
        .ok_or_else(|| {
            rsod_core::RsodError::BudgetExceeded("returned point count overflow".into())
        })?;
    crate::pipeline::ensure_raw_point_budget(total)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(super) fn sample_body(from_ms: i64, to_ms: i64) -> ProxyQueryBody {
        ProxyQueryBody {
            queries: vec![json!({"refId": "A", "expr": "up", "maxDataPoints": 1500})],
            from: DateTime::from_timestamp_millis(from_ms).expect("from"),
            to: DateTime::from_timestamp_millis(to_ms).expect("to"),
            interval_ms: 60_000,
        }
    }

    pub(super) fn empty_rsp() -> GrafanaQueryDataResponse {
        GrafanaQueryDataResponse {
            results: HashMap::new(),
        }
    }

    fn ts(ms: i64) -> DateTime<Utc> {
        DateTime::from_timestamp_millis(ms).expect("ts")
    }

    #[test]
    fn series_key_stable_across_rewritten_windows() {
        use crate::tools::body_for_time_range;
        let base = sample_body(1_000, 2_000);
        let slid = body_for_time_range(&base, ts(5_000), ts(6_000)).expect("rewrite");
        assert_eq!(
            series_key("ds", &base, false),
            series_key("ds", &slid, false)
        );
    }

    #[test]
    fn series_key_differs_by_scope_interval_and_fetch_mode() {
        let body = sample_body(1_000, 2_000);
        assert_ne!(
            series_key("ds", &body, false),
            series_key("ds", &body, true)
        );
        assert_ne!(
            series_key("ds-a", &body, false),
            series_key("ds-b", &body, false)
        );
        let mut other = sample_body(1_000, 2_000);
        other.interval_ms = 30_000;
        assert_ne!(
            series_key("ds", &body, false),
            series_key("ds", &other, false)
        );
    }

    #[test]
    fn slide_plan_cover_extend_left_right_both() {
        let c0 = ts(0);
        let c1 = ts(10_000);
        assert_eq!(slide_plan(c0, c1, ts(0), ts(10_000)), SlidePlan::Cover);
        assert_eq!(slide_plan(c0, c1, ts(2_000), ts(8_000)), SlidePlan::Cover);
        assert_eq!(
            slide_plan(c0, c1, ts(2_000), ts(12_000)),
            SlidePlan::ExtendRight
        );
        assert_eq!(
            slide_plan(c0, c1, ts(-5_000), ts(5_000)),
            SlidePlan::ExtendLeft
        );
        assert_eq!(
            slide_plan(c0, c1, ts(-5_000), ts(15_000)),
            SlidePlan::ExtendBoth
        );
        // No overlap.
        assert_eq!(slide_plan(c0, c1, ts(11_000), ts(15_000)), SlidePlan::Miss);
        assert_eq!(slide_plan(c0, c1, ts(-10_000), ts(-1)), SlidePlan::Miss);
        // Touches but does not overlap.
        assert_eq!(slide_plan(c0, c1, ts(-5_000), ts(0)), SlidePlan::Miss);
        assert_eq!(slide_plan(c0, c1, ts(10_000), ts(15_000)), SlidePlan::Miss);
    }

    #[test]
    fn lru_evicts_oldest() {
        let mut cache = HistoryCache::new(2, Duration::from_secs(60));
        let now = Instant::now();
        cache.put(1, test_entry(now, 1));
        cache.put(2, test_entry(now, 1));
        cache.put(3, test_entry(now, 1));
        assert_eq!(cache.len(), 2);
        assert!(cache.get_entry(1, now).is_none());
        assert!(cache.get_entry(2, now).is_some());
        assert!(cache.get_entry(3, now).is_some());
    }

    #[test]
    fn ttl_expires_entries() {
        let mut cache = HistoryCache::new(4, Duration::from_millis(10));
        let now = Instant::now();
        cache.put(7, test_entry(now, 1));
        assert!(cache.get_entry(7, now).is_some());
        let later = now + Duration::from_millis(20);
        assert!(cache.get_entry(7, later).is_none());
        assert_eq!(cache.len(), 0);
    }

    fn test_entry(stored_at: Instant, bytes: usize) -> CacheEntry {
        CacheEntry {
            scope: "test".into(),
            from: ts(0),
            to: ts(1),
            stored_at,
            response: Arc::new(empty_rsp()),
            bytes,
        }
    }

    #[test]
    fn byte_budget_tracks_recency_replacement_expiry_and_oversize() {
        let now = Instant::now();
        let mut cache = HistoryCache::new(8, Duration::from_secs(1));
        cache.max_bytes = 10;
        cache.put(1, test_entry(now, 4));
        cache.put(2, test_entry(now, 5));
        cache.get_entry(1, now).unwrap();
        cache.put(3, test_entry(now, 6));
        assert!(!cache.map.contains_key(&2));
        assert_eq!(cache.used_bytes, 10);
        assert!(!cache.put(1, test_entry(now, 11)));
        assert_eq!(cache.used_bytes, 10);
        cache.put(1, test_entry(now, 2));
        assert_eq!(cache.used_bytes, 8);
        assert!(cache.get_entry(3, now + Duration::from_secs(2)).is_none());
        assert_eq!(cache.used_bytes, 2);
    }

    #[test]
    fn large_label_bypasses_storage_and_hydration() {
        use grafana_plugin_sdk::data::{Frame, IntoField};
        let mut value = vec![1.0_f64].into_field("value");
        value
            .labels
            .insert("payload".into(), "x".repeat(MAX_ENTRY_BYTES));
        let mut rsp = empty_rsp();
        rsp.results.insert(
            "A".into(),
            GrafanaDataResponse {
                frames: vec![Frame::new("large").with_field(value)],
            },
        );
        assert!(response_bytes(&rsp) > MAX_ENTRY_BYTES);
        let db = Arc::new(Storage::new("test".into(), None));
        let key = 0x12a45;
        store(&db, key, ts(0), ts(1), &rsp, false, Instant::now()).unwrap();
        assert!(!global().lock().unwrap().map.contains_key(&key));
        let loaded = (ts(0), ts(1), rsp, wall_now_ms() + 60000);
        assert!(hydrate_loaded_entry("test".into(), key, loaded, ts(0), ts(1)).is_none());
    }

    #[test]
    fn budget_counts_all_frames_before_caching() {
        let response = sample_frame_rsp();
        let max = crate::detection_query_plan::MAX_RAW_POINTS_PER_QUERY as usize;
        assert_eq!(check_points(&response, max - 2).unwrap(), max);
        assert_eq!(
            check_points(&response, max - 1).unwrap_err().kind(),
            ErrorKind::BudgetExceeded
        );
        assert_eq!(
            check_points(&response, usize::MAX).unwrap_err().kind(),
            ErrorKind::BudgetExceeded
        );
    }

    fn clear_memory() {
        if let Ok(mut cache) = global().lock() {
            cache.used_bytes = 0;
            cache.map.clear();
            cache.order.clear();
        }
    }

    #[test]
    fn full_cache_hits_share_buffers_and_preserve_nulls_timestamps_and_labels() {
        use grafana_plugin_sdk::{arrow2::array::Float64Array, prelude::*};
        let mut values = [Some(1.5), None, Some(2.5)].into_opt_field("Value");
        values.labels.insert("host".into(), "node-1".into());
        let frame = grafana_plugin_sdk::data::Frame::new("cpu")
            .with_field([ts(1000), ts(2000), ts(3000)].into_field("Time"))
            .with_field(values);
        let source = GrafanaQueryDataResponse {
            results: HashMap::from([(
                "A".to_owned(),
                GrafanaDataResponse {
                    frames: vec![frame],
                },
            )]),
        };
        let stored = clone_query_response(&source).unwrap();
        let mut hit = clone_query_response(&stored).unwrap();
        let pointer = |response: &GrafanaQueryDataResponse| {
            response.results["A"].frames[0].fields()[1]
                .values()
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .values()
                .as_ptr()
        };
        assert_eq!(pointer(&source), pointer(&stored));
        assert_eq!(pointer(&stored), pointer(&hit));
        drop(source);
        let fields = hit.results.get_mut("A").unwrap().frames[0].fields_mut();
        assert_eq!(
            crate::frame_ops::field_time_ns(&fields[0]),
            vec![
                Some(1_000_000_000),
                Some(2_000_000_000),
                Some(3_000_000_000)
            ]
        );
        assert_eq!(
            crate::frame_ops::field_f64s(&fields[1]).unwrap(),
            vec![Some(1.5), None, Some(2.5)]
        );
        assert_eq!(fields[1].labels["host"], "node-1");
        fields[1].labels.clear();
        assert_eq!(
            stored.results["A"].frames[0].fields()[1].labels["host"],
            "node-1"
        );
    }

    pub(super) fn sample_frame_rsp() -> GrafanaQueryDataResponse {
        use grafana_plugin_sdk::data::IntoField;
        let times = vec![1_700_000_000_000_i64, 1_700_000_060_000];
        let values = vec![1.0_f64, 2.0];
        let frame = grafana_plugin_sdk::data::Frame::new("series")
            .with_field(times.into_field("Time"))
            .with_field(values.into_field("Value"));
        let mut results = HashMap::new();
        results.insert(
            "A".to_string(),
            GrafanaDataResponse {
                frames: vec![frame],
            },
        );
        GrafanaQueryDataResponse { results }
    }

    fn named_frame(name: &str, timestamp_ms: i64, value: f64) -> grafana_plugin_sdk::data::Frame {
        use grafana_plugin_sdk::data::IntoField;
        grafana_plugin_sdk::data::Frame::new(name)
            .with_field(vec![timestamp_ms].into_field("Time"))
            .with_field(vec![value].into_field("Value"))
    }

    #[test]
    fn fixed_resolution_ranges_are_split_at_ten_thousand_points() {
        let body = sample_body(0, 25_000 * 60_000);
        let ranges = chunk_ranges(&body);
        assert_eq!(ranges.first().unwrap().0, body.from);
        assert_eq!(ranges.last().unwrap().1, body.to);
        assert!(ranges.len() > 1);
        for (from, to) in &ranges {
            let inclusive_points = (to.timestamp_millis() - from.timestamp_millis()) / 60_000 + 1;
            assert!(inclusive_points <= MAX_UPSTREAM_POINTS_PER_CHUNK);
            assert_eq!(from.timestamp_millis() % 60_000, 0);
            assert_eq!(to.timestamp_millis() % 60_000, 0);
        }
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
    }

    #[test]
    fn upstream_request_gate_has_the_documented_process_wide_capacity() {
        assert_eq!(MAX_CONCURRENT_UPSTREAM_REQUESTS, 4);
        // Other tests may be sending real HTTP requests. Wait for all four
        // slots and check the limit while holding them, not at an idle instant.
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(async {
                let _all = tokio::time::timeout(
                    Duration::from_secs(5),
                    UPSTREAM_REQUEST_LIMIT.acquire_many(4),
                )
                .await
                .expect("four upstream requests must fit")
                .unwrap();
                assert_eq!(UPSTREAM_REQUEST_LIMIT.available_permits(), 0);
            });
    }

    #[test]
    fn response_merge_rejects_ambiguous_matches() {
        let left = sample_frame_rsp();
        let mut right = sample_frame_rsp();
        right
            .results
            .get_mut("A")
            .unwrap()
            .frames
            .push(named_frame("series", 0, 1.0));
        let error = merge_responses(&left, &right)
            .err()
            .expect("duplicate match");
        assert!(error.to_string().contains("ambiguous series identity"));
    }

    #[test]
    fn response_merge_matches_series_identity_not_frame_order() {
        let left = GrafanaQueryDataResponse {
            results: HashMap::from([(
                "A".to_string(),
                GrafanaDataResponse {
                    frames: vec![named_frame("cpu-a", 0, 1.0), named_frame("cpu-b", 0, 10.0)],
                },
            )]),
        };
        let right = GrafanaQueryDataResponse {
            results: HashMap::from([(
                "A".to_string(),
                GrafanaDataResponse {
                    frames: vec![
                        named_frame("cpu-b", 60_000, 11.0),
                        named_frame("cpu-a", 60_000, 2.0),
                    ],
                },
            )]),
        };
        let merged = merge_responses(&left, &right).unwrap();
        let frames = &merged.results["A"].frames;
        assert_eq!(frames[0].name, "cpu-a");
        assert_eq!(frames[1].name, "cpu-b");
        assert_eq!(crate::frame_ops::frame_row_count(&frames[0]), 2);
        assert_eq!(crate::frame_ops::frame_row_count(&frames[1]), 2);
        let (_, cpu_a) = crate::frame_ops::extract_timeseries(&frames[0]).unwrap();
        let (_, cpu_b) = crate::frame_ops::extract_timeseries(&frames[1]).unwrap();
        assert_eq!(cpu_a, vec![1.0, 2.0]);
        assert_eq!(cpu_b, vec![10.0, 11.0]);
    }

    #[test]
    fn persist_round_trip_and_hydrate() {
        let storage = Storage::new("test".into(), None);
        clear_memory();
        let key = 0xabc123u64;
        let from = ts(1_000);
        let to = ts(10_000);
        let rsp = sample_frame_rsp();
        persist_save(&storage, key, from, to, &rsp, wall_now_ms() + 60000);

        let loaded = persist_load(&storage, key).expect("persist load");
        assert_eq!(loaded.0, from);
        assert_eq!(loaded.1, to);
        assert_eq!(loaded.2.results.len(), 1);
        assert_eq!(loaded.2.results["A"].frames[0].fields().len(), 2);

        clear_memory();
        // Trial mode skips durable hydrate in get_or_fetch; exercise the
        // hydrate helper that production uses after a successful load.
        let hydrated = hydrate_loaded_entry("test".into(), key, loaded, from, to).expect("hydrate");
        assert_eq!(hydrated.0, SlidePlan::Cover);
        // Repeated gap fills after a durable hit must keep the original
        // expiration. Check using a synthetic clock instead of sleeping.
        let original = hydrated.4;
        let storage = Arc::new(storage);
        for end in [11_000, 12_000] {
            store(&storage, key, from, ts(end), &hydrated.3, true, original).unwrap();
            let mut cache = global().lock().unwrap();
            let entry = cache.get_entry(key, Instant::now()).unwrap();
            assert_eq!(entry.stored_at, original);
            assert_eq!(entry.to, ts(end));
        }
        assert!(global()
            .lock()
            .unwrap()
            .get_entry(key, original + DEFAULT_TTL + Duration::from_millis(1))
            .is_none());
    }

    #[test]
    fn durable_persist_disabled_in_trial_mode() {
        let storage = Storage::new("test".into(), None);
        assert!(!storage.is_durable());
    }

    #[test]
    fn persist_expired_is_dropped() {
        let storage = Storage::new("test".into(), None);
        let key = 0xdeadbeefu64;
        let blob = PersistBlob {
            version: PERSIST_VERSION,
            from_ms: 0,
            to_ms: 1_000,
            expires_at_ms: wall_now_ms() - 1,
            response: empty_rsp(),
        };
        storage
            .save(
                &persist_storage_key(key),
                &serde_json::to_vec(&blob).unwrap(),
            )
            .unwrap();
        assert!(persist_load(&storage, key).is_none());
    }
}
