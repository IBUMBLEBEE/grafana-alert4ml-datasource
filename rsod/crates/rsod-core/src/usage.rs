//! Process-wide counts per detector, independent of the observability exporter.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Debug, Default)]
pub struct ModelUsage {
    trained: AtomicU64,
    reused: AtomicU64,
}

impl ModelUsage {
    pub fn record_training(&self) {
        self.trained.fetch_add(1, Relaxed);
    }

    pub fn record_reuse(&self) {
        self.reused.fetch_add(1, Relaxed);
    }

    pub fn record_batch(&self, trained: usize, reused: usize) {
        self.trained.fetch_add(trained as u64, Relaxed);
        self.reused.fetch_add(reused as u64, Relaxed);
    }

    pub fn counts(&self) -> (u64, u64) {
        (self.trained.load(Relaxed), self.reused.load(Relaxed))
    }
}
