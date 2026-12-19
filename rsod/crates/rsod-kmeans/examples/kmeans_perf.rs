//! One process measures independent series. See scripts/quality/kmeans_perf.py.
use rsod_core::{DetectRequest, DetectionResult, Detector, ModelStorage, TimeSeriesInput};
use rsod_kmeans::{KmeansEngine, FEATURE_CONTEXT_POINTS, WINDOW_USAGE};
use serde_json::json;
use std::time::Instant;

fn fingerprint(r: &DetectionResult) -> String {
    let mut hash = blake3::Hasher::new();
    for t in &r.timestamps {
        hash.update(&t.to_le_bytes());
    }
    for column in [
        &r.values,
        &r.observed_values,
        &r.anomalies,
        r.scores.as_ref().unwrap(),
    ] {
        for x in column {
            hash.update(&x.to_le_bytes());
        }
    }
    for &valid in r.validity.as_ref().unwrap() {
        hash.update(&[u8::from(valid)]);
    }
    hash.update(&serde_json::to_vec(&r.diagnostics).unwrap());
    hash.finalize().to_hex().to_string()
}

// Changing just the in-process scope forces a real database restore with
// the same durable key. Surface errors normally tolerated by the detector.
#[derive(Debug)]
struct Probe<'a> {
    db: &'a rsod_storage::Storage,
    scope: &'static str,
}

impl ModelStorage for Probe<'_> {
    fn namespace(&self) -> &str {
        self.scope
    }
    fn load(&self, key: &str) -> rsod_core::Result<Option<Vec<u8>>> {
        Ok(self.db.load(key).unwrap())
    }
    fn load_limited(&self, key: &str, limit: usize) -> rsod_core::Result<Option<Vec<u8>>> {
        Ok(self.db.load_limited(key, limit).unwrap())
    }
    fn save(&self, key: &str, bytes: &[u8]) -> rsod_core::Result<()> {
        self.db.save(key, bytes).unwrap();
        Ok(())
    }
    fn delete(&self, key: &str) -> rsod_core::Result<()> {
        self.db.delete(key)
    }
}

fn run(case: &str, step: usize, rounds: usize, db: Option<&rsod_storage::Storage>) {
    let history = 60 * 3600 / step + FEATURE_CONTEXT_POINTS;
    let current = 3 * 3600 / step;
    let n = history + 2 * current;
    let times: Vec<_> = (0..n)
        .map(|i| (i as f64 - FEATURE_CONTEXT_POINTS as f64) * step as f64)
        .collect();
    let mut state = 42_u32;
    let values: Vec<_> = (0..n)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = state >> 8;
            let normal = match case {
                "sparse" => {
                    if x.is_multiple_of(16) {
                        1.
                    } else {
                        0.
                    }
                }
                "variable" => 1.25 + (x % 1200) as f64 / 8.,
                _ => (70 + x % 29 + (i / 30) as u32 % 11) as f64,
            };
            if i >= history && (i - history) % current >= current * 5 / 6 {
                normal + 120.
            } else {
                normal
            }
        })
        .collect();
    let params = match case {
        "legacy" => json!({"seed":42}),
        "balanced" => json!({"seed":42,"v2":{"profile":"balanced","noiseFilter":true}}),
        _ => json!({"seed":42,"v2":{"profile":"metric","noiseFilter":true}}),
    };
    for round in 0..=rounds {
        let uuid = format!("{case}-{step}-{round}");
        for (phase, offset, expected) in [
            ("cold", 0, (18, 0)),
            ("refresh", 0, (0, 18)),
            ("roll", current, (1, 17)),
            ("restore", current, (0, 18)),
        ] {
            if phase == "restore" && db.is_none() {
                continue;
            }
            let probe = db.map(|db| Probe {
                db,
                scope: if phase == "restore" {
                    "restore"
                } else {
                    "normal"
                },
            });
            let mid = offset + history;
            let req = DetectRequest {
                history: TimeSeriesInput::new(&times[offset..mid], &values[offset..mid]),
                current: TimeSeriesInput::new(
                    &times[mid..mid + current],
                    &values[mid..mid + current],
                ),
                uuid: uuid.clone(),
                storage: probe.as_ref().map(|p| p as &dyn ModelStorage),
                cancelled: None,
                interval_ms: step as i64 * 1000,
                hyper_params: params.clone(),
            };
            let before = WINDOW_USAGE.counts();
            let start = Instant::now();
            let r = KmeansEngine.detect(&req).unwrap().result;
            let elapsed = start.elapsed().as_nanos();
            let after = WINDOW_USAGE.counts();
            let usage = (after.0 - before.0, after.1 - before.1);
            assert_eq!(usage, expected, "{case}-{step} {phase}");
            assert!(r.validity.as_ref().unwrap().iter().all(|&v| v));
            assert_eq!(r.anomalies.len(), current);
            if round > 0 {
                println!(
                    "{case}-{step}s,{phase},{history},{current},{},{},{},{},{elapsed}",
                    usage.0,
                    usage.1,
                    r.anomalies.iter().sum::<f64>(),
                    fingerprint(&r)
                );
            }
        }
        if let Some(db) = db {
            db.delete(&format!("kmeans:v3:{uuid}")).unwrap();
        }
    }
}

fn main() {
    let rounds = std::env::args().nth(1).unwrap().parse().unwrap();
    let namespace = format!(
        "kmeans-perf-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let db = match std::env::args().nth(2).as_deref() {
        None => None,
        Some("sqlite") => Some(rsod_storage::Storage::new(namespace, None)),
        Some("postgres") => Some(rsod_storage::Storage::new(
            namespace,
            Some(
                std::env::var("RSOD_TEST_PG_A")
                    .expect("set RSOD_TEST_PG_A")
                    .parse()
                    .unwrap(),
            ),
        )),
        _ => panic!("expected sqlite or postgres"),
    };
    println!("case,phase,history,current,trained,reused,alerts,digest,ns");
    for (case, step) in [
        ("legacy", 60),
        ("balanced", 60),
        ("dense", 60),
        ("dense", 10),
        ("variable", 60),
        ("sparse", 300),
        ("short", 1800),
    ] {
        run(case, step, rounds, db.as_ref());
    }
}
