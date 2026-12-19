//! Only fixed operation names and outcomes are exported, never request data.
use prometheus::{
    core::Collector, Encoder, Histogram, HistogramOpts, IntCounter, IntCounterVec, IntGauge, Opts,
    TextEncoder,
};
use std::sync::LazyLock;

fn histogram(name: &str, help: &str) -> Histogram {
    Histogram::with_opts(HistogramOpts::new(name, help).buckets(vec![
        0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1., 2., 5., 10., 30., 60.,
    ]))
    .expect("static histogram definition")
}

pub static QUERY: LazyLock<Histogram> = LazyLock::new(|| {
    histogram(
        "alert4ml_query_duration_seconds",
        "Time spent handling a Grafana query.",
    )
});
pub static UPSTREAM: LazyLock<Histogram> = LazyLock::new(|| {
    histogram(
        "alert4ml_upstream_duration_seconds",
        "Time spent fetching an upstream response after admission.",
    )
});
pub static WORKER_WAIT: LazyLock<Histogram> = LazyLock::new(|| {
    histogram(
        "alert4ml_worker_wait_seconds",
        "Time waiting for a detector worker permit.",
    )
});
pub static UPSTREAM_WAIT: LazyLock<Histogram> = LazyLock::new(|| {
    histogram(
        "alert4ml_upstream_wait_seconds",
        "Time waiting for an upstream permit.",
    )
});

pub static WINDOW_HITS: LazyLock<IntCounter> = LazyLock::new(|| {
    IntCounter::new(
        "alert4ml_detection_window_hits_total",
        "Historical detector windows reused after input verification.",
    )
    .unwrap()
});
pub static MEMORY_BUSY: LazyLock<IntCounter> = LazyLock::new(|| {
    IntCounter::new(
        "alert4ml_query_memory_busy_total",
        "Queries rejected by shared memory admission.",
    )
    .unwrap()
});
pub static QUERY_ERRORS: LazyLock<IntCounter> = LazyLock::new(|| {
    IntCounter::new("alert4ml_query_errors_total", "Failed Grafana queries.").unwrap()
});
pub static UPSTREAM_ERRORS: LazyLock<IntCounter> = LazyLock::new(|| {
    IntCounter::new("alert4ml_upstream_errors_total", "Failed upstream calls.").unwrap()
});
static CACHE: LazyLock<IntCounterVec> = LazyLock::new(|| {
    let counts = IntCounterVec::new(
        Opts::new(
            "alert4ml_history_lookups_total",
            "History lookups by usable window overlap.",
        ),
        &["result"],
    )
    .unwrap();
    for result in ["cover", "partial", "miss", "coalesced"] {
        counts.with_label_values(&[result]);
    }
    counts
});
static READINESS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    let counts = IntCounterVec::new(
        Opts::new(
            "alert4ml_kmeans_series_total",
            "K-means series evaluations by model readiness.",
        ),
        &["state"],
    )
    .unwrap();
    for state in [
        "ready",
        "warming_up",
        "preliminary",
        "partial_ready",
        "unavailable",
    ] {
        counts.with_label_values(&[state]);
    }
    counts
});

pub fn cache_lookup(result: &'static str) {
    CACHE.with_label_values(&[result]).inc();
}

static DETECTOR_READINESS: LazyLock<IntCounterVec> = LazyLock::new(|| {
    IntCounterVec::new(
        Opts::new(
            "alert4ml_detector_series_total",
            "Series evaluations by detector and latest model readiness.",
        ),
        &["algorithm", "state"],
    )
    .unwrap()
});

pub fn readiness(algorithm: &'static str, state: &rsod_core::DetectionReadiness) {
    use rsod_core::DetectionReadiness::*;
    let state = match state {
        Ready => "ready",
        WarmingUp => "warming_up",
        Preliminary => "preliminary",
        PartialReady => "partial_ready",
        Unavailable => "unavailable",
    };
    DETECTOR_READINESS
        .with_label_values(&[algorithm, state])
        .inc();
    if algorithm == "kmeans" {
        READINESS.with_label_values(&[state]).inc();
    }
}

pub fn encode() -> prometheus::Result<Vec<u8>> {
    let bytes = IntGauge::new(
        "alert4ml_history_cache_bytes",
        "Estimated bytes retained by the history LRU.",
    )?;
    bytes.set(crate::history_cache::resident_bytes() as i64);
    let usage = IntCounterVec::new(
        Opts::new(
            "alert4ml_models_total",
            "Training runs and reuse events, including individual K-means windows.",
        ),
        &["algorithm", "event"],
    )?;
    for (name, counts) in [
        ("kmeans", rsod_kmeans::MODEL_USAGE.counts()),
        ("kmeans_window", rsod_kmeans::WINDOW_USAGE.counts()),
        ("forecast", rsod_forecaster::MODEL_USAGE.counts()),
    ] {
        usage.with_label_values(&[name, "trained"]).inc_by(counts.0);
        usage.with_label_values(&[name, "reused"]).inc_by(counts.1);
    }
    let memory = IntGauge::new(
        "alert4ml_query_memory_bytes",
        "Estimated bytes reserved for HTTP buffers and in-flight query inputs.",
    )?;
    memory.set(crate::query_memory::used() as i64);
    let collectors: [&dyn Collector; 14] = [
        &*WINDOW_HITS,
        &*QUERY,
        &*UPSTREAM,
        &*WORKER_WAIT,
        &*UPSTREAM_WAIT,
        &*QUERY_ERRORS,
        &*MEMORY_BUSY,
        &memory,
        &*UPSTREAM_ERRORS,
        &*CACHE,
        &*READINESS,
        &*DETECTOR_READINESS,
        &bytes,
        &usage,
    ];
    let families: Vec<_> = collectors
        .into_iter()
        .flat_map(Collector::collect)
        // Before the first detection there are no algorithm/state pairs.
        // TextEncoder rejects an empty family and would hide all counters.
        .filter(|family| !family.get_metric().is_empty())
        .collect();
    let mut output = Vec::new();
    TextEncoder::new().encode(&families, &mut output)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_cumulative_metrics_with_fixed_labels() {
        assert!(encode().is_ok());
        let before = QUERY.get_sample_count();
        QUERY.observe(0.023);
        cache_lookup("partial");
        readiness("kmeans", &rsod_core::DetectionReadiness::WarmingUp);
        readiness("dynamics", &rsod_core::DetectionReadiness::PartialReady);
        for _ in 0..2 {
            let text = String::from_utf8(encode().unwrap()).unwrap();
            assert!(text.contains("# TYPE alert4ml_query_duration_seconds histogram"));
            assert!(text.contains("alert4ml_history_cache_bytes "));
            assert!(text.contains(
                r#"alert4ml_detector_series_total{algorithm="dynamics",state="partial_ready"}"#
            ));
            assert!(text.contains("alert4ml_query_memory_bytes "));
            assert!(text.contains("alert4ml_query_memory_busy_total "));
            assert!(text.contains("alert4ml_models_total{algorithm=\"forecast\",event=\"reused\"}"));
            assert!(text.contains("alert4ml_kmeans_series_total{state=\"warming_up\"}"));
            assert!(text.contains("alert4ml_history_lookups_total{result=\"partial\"}"));
            assert!(QUERY.get_sample_count() > before);
        }
    }
}
