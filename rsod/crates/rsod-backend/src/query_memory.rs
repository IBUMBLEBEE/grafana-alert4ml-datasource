//! Process-wide admission for buffered HTTP bodies and retained query inputs.
//! Never wait for memory while holding another window or an upstream permit.
use rsod_core::{Result, RsodError};
use std::sync::atomic::{AtomicUsize, Ordering};

pub const LIMIT: usize = 128 * 1024 * 1024;
static USED: AtomicUsize = AtomicUsize::new(0);

pub fn used() -> usize {
    USED.load(Ordering::Relaxed)
}

pub struct Reservation<'a> {
    counter: &'a AtomicUsize,
    bytes: usize,
}

impl Reservation<'static> {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut reservation = Self {
            counter: &USED,
            bytes: 0,
        };
        reservation.resize(bytes)?;
        Ok(reservation)
    }
}

impl Reservation<'_> {
    pub fn resize(&mut self, bytes: usize) -> Result<()> {
        if bytes > LIMIT {
            return Err(RsodError::BudgetExceeded(
                "query buffer exceeds memory budget".into(),
            ));
        }
        if bytes > self.bytes {
            let additional = bytes - self.bytes;
            self.counter
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    let total = used + additional;
                    (total <= LIMIT).then_some(total)
                })
                .map_err(|_| RsodError::QueryMemoryBusy)?;
        } else if bytes < self.bytes {
            self.counter
                .fetch_sub(self.bytes - bytes, Ordering::Relaxed);
        }
        self.bytes = bytes;
        Ok(())
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn failed_growth_keeps_old_charge_and_shrink_releases_space() {
        let counter = AtomicUsize::new(0);
        let reserve = || Reservation {
            counter: &counter,
            bytes: 0,
        };
        let mut history = reserve();
        let mut current = reserve();
        history.resize(LIMIT - 1).unwrap();
        current.resize(1).unwrap();
        assert!(matches!(current.resize(2), Err(RsodError::QueryMemoryBusy)));
        assert!(matches!(
            current.resize(usize::MAX),
            Err(RsodError::BudgetExceeded(_))
        ));
        assert_eq!(counter.load(Ordering::Relaxed), LIMIT);
        history.resize(0).unwrap();
        current.resize(LIMIT).unwrap();
        drop(current);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn simultaneous_admission_never_exceeds_capacity() {
        let counter = AtomicUsize::new(0);
        let ready = Barrier::new(8);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let mut lease = Reservation {
                            counter: &counter,
                            bytes: 0,
                        };
                        let ok = lease.resize(LIMIT / 4).is_ok();
                        ready.wait();
                        ok
                    })
                })
                .collect();
            assert_eq!(
                handles
                    .into_iter()
                    .filter_map(|h| h.join().unwrap().then_some(()))
                    .count(),
                4
            );
        });
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn cancelling_an_inflight_request_releases_memory() {
        let counter = AtomicUsize::new(0);
        let mut task = Box::pin(async {
            let mut lease = Reservation {
                counter: &counter,
                bytes: 0,
            };
            lease.resize(LIMIT).unwrap();
            std::future::pending::<()>().await;
        });
        assert!(futures_util::poll!(&mut task).is_pending());
        assert_eq!(counter.load(Ordering::Relaxed), LIMIT);
        drop(task);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }
}
