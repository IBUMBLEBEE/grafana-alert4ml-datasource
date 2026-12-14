//! Only overlapping, identical history requests share work. The normal LRU
//! remains the sole owner of responses between requests.
use super::{clone_query_response, GrafanaQueryDataResponse, ProxyQueryBody};
use rsod_core::{Result, RsodError};
use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use tokio::sync::OnceCell;

#[derive(Hash, PartialEq, Eq)]
pub(super) struct Key {
    scope: String,
    chunked: bool,
    interval_ms: i64,
    // Unlike the sliding cache key this includes exact times and maxDataPoints.
    body: Vec<u8>,
}

impl Key {
    pub(super) fn new(scope: &str, body: &ProxyQueryBody, chunked: bool) -> Result<Self> {
        Ok(Self {
            scope: scope.to_owned(),
            chunked,
            interval_ms: body.interval_ms,
            body: serde_json::to_vec(body)?,
        })
    }
}

type Response = std::result::Result<GrafanaQueryDataResponse, Arc<RsodError>>;
struct Flight {
    key: Arc<Key>,
    result: OnceCell<Response>,
}

static ACTIVE: LazyLock<Mutex<HashMap<Arc<Key>, Weak<Flight>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

impl Flight {
    fn join(key: Key) -> Arc<Self> {
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(flight) = active.get(&key).and_then(Weak::upgrade) {
            return flight;
        }
        let key = Arc::new(key);
        let flight = Arc::new(Self {
            key: key.clone(),
            result: OnceCell::new(),
        });
        active.insert(key, Arc::downgrade(&flight));
        flight
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        // A new request may already have replaced this expired weak reference.
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if active.get(&self.key).is_some_and(|f| f.strong_count() == 0) {
            active.remove(&self.key);
        }
    }
}

pub(super) async fn run<F>(key: Key, load: impl FnOnce() -> F) -> Result<GrafanaQueryDataResponse>
where
    F: Future<Output = Result<GrafanaQueryDataResponse>>,
{
    let flight = Flight::join(key);
    let mut initialized = false;
    // Cancellation drops the initializer. Tokio then allows a waiter to
    // initialize the same cell. Errors are shared only for this flight.
    flight
        .result
        .get_or_init(|| {
            initialized = true;
            async move { load().await.map_err(Arc::new) }
        })
        .await;
    if !initialized {
        crate::metrics::cache_lookup("coalesced");
    }
    match Arc::try_unwrap(flight) {
        Ok(mut last) => last
            .result
            .take()
            .expect("initialized")
            .map_err(|error| Arc::try_unwrap(error).unwrap_or_else(RsodError::Shared)),
        Err(shared) => match shared.result.get().expect("initialized") {
            Ok(response) => clone_query_response(response),
            Err(error) => Err(RsodError::Shared(error.clone())),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history_cache::tests::{empty_rsp, sample_body, sample_frame_rsp};
    use std::cell::Cell;
    use std::task::Poll;

    fn key(scope: &str) -> Key {
        Key::new(scope, &sample_body(0, 60000), false).unwrap()
    }

    fn registered(scope: &str) -> bool {
        ACTIVE.lock().unwrap().contains_key(&key(scope))
    }

    #[test]
    fn exact_identity_includes_scope_times_resolution_mode_and_targets() {
        let body = sample_body(0, 60000);
        assert!(key("a") != key("b"));
        assert!(key("a") != Key::new("a", &body, true).unwrap());
        let mut different_interval = sample_body(0, 60000);
        different_interval.interval_ms += 1;
        let mut different_target = sample_body(0, 60000);
        different_target.queries[0]["maxDataPoints"] = 20.into();
        for other in [
            sample_body(1, 60000),
            sample_body(0, 60001),
            different_interval,
            different_target,
        ] {
            assert!(key("a") != Key::new("a", &other, false).unwrap());
        }
    }

    #[tokio::test]
    async fn eight_overlapping_requests_initialize_once() {
        let calls = Cell::new(0);
        let replies = futures_util::future::join_all((0..8).map(|_| {
            run(key("eight"), || async {
                calls.set(calls.get() + 1);
                tokio::task::yield_now().await;
                Ok(sample_frame_rsp())
            })
        }))
        .await;
        assert_eq!(calls.get(), 1);
        assert!(replies.into_iter().all(|r| !r.unwrap().results.is_empty()));
        assert!(!registered("eight"));
    }

    #[tokio::test]
    async fn failed_flight_preserves_status_then_allows_retry() {
        let first = run(key("failure"), || async {
            tokio::task::yield_now().await;
            Err(RsodError::Upstream {
                status: Some(429),
                message: "busy".into(),
            })
        });
        let second = run(key("failure"), || async { panic!("duplicate fetch") });
        let (a, b) = tokio::join!(biased;first,second);
        for result in [a, b] {
            let err = result.err().unwrap();
            assert!(matches!(
                err.root(),
                RsodError::Upstream {
                    status: Some(429),
                    ..
                }
            ));
            assert_eq!(
                err.kind(),
                rsod_core::ErrorKind::Upstream { status: Some(429) }
            );
        }
        assert!(!registered("failure"));
        run(key("failure"), || async { Ok(empty_rsp()) })
            .await
            .unwrap();
        assert!(!registered("failure"));
    }

    #[tokio::test]
    async fn cancellation_hands_off_to_waiter_or_cleans_up() {
        let mut first = Box::pin(run(key("cancel"), std::future::pending));
        assert!(matches!(futures_util::poll!(&mut first), Poll::Pending));
        let mut waiter = Box::pin(run(key("cancel"), || async { Ok(empty_rsp()) }));
        assert!(matches!(futures_util::poll!(&mut waiter), Poll::Pending));
        drop(first);
        waiter.await.unwrap();
        assert!(!registered("cancel"));
        let mut alone = Box::pin(run(key("alone"), std::future::pending));
        assert!(matches!(futures_util::poll!(&mut alone), Poll::Pending));
        drop(alone);
        assert!(!registered("alone"));
    }
}
