use crate::db::{Database, Operation, Output};
use postgres::Config;
use rsod_core::{ErrorKind, ExternalResultExt, ModelStorage, Result, RsodError};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(5);
const QUEUE_DEPTH: usize = 4;

struct Job {
    key: String,
    op: Operation,
    deadline: Instant,
    reply: mpsc::Sender<Result<Output>>,
}

/// Each worker owns a connection for its lifetime. In particular the synchronous
/// PostgreSQL client is also *dropped* outside Tokio, even on eviction.
fn worker(queue: Arc<Mutex<mpsc::Receiver<Job>>>, config: Option<Config>) {
    let mut db = None;
    let mut retry_at = Instant::now();
    loop {
        let job = {
            let Ok(rx) = queue.lock() else { return };
            let Ok(job) = rx.recv() else { return };
            job
        };
        if Instant::now() >= job.deadline {
            let _ = job.reply.send(Err(RsodError::external(
                ErrorKind::Timeout,
                "database queue",
                mpsc::RecvTimeoutError::Timeout,
            )));
            continue;
        }
        if Instant::now() < retry_at && !matches!(job.op, Operation::Check) {
            let _ = job
                .reply
                .send(Err(RsodError::Storage("database reconnect pending".into())));
            continue;
        }
        let result = (|| {
            let connection = match &mut db {
                Some(db) => db,
                None => db.insert(Database::connect(config.as_ref())?),
            };
            retry_at = Instant::now();
            if Instant::now() >= job.deadline {
                return Err(RsodError::external(
                    ErrorKind::Timeout,
                    "database connection",
                    mpsc::RecvTimeoutError::Timeout,
                ));
            }
            connection.run(&job.key, job.op)
        })();
        // A statement error such as a lock timeout leaves the session usable.
        if result.is_err() && config.is_some() && db.as_ref().is_none_or(Database::is_closed) {
            retry_at = Instant::now() + TIMEOUT;
            db = None;
        }
        let _ = job.reply.send(result);
    }
}

pub struct Storage {
    namespace: String,
    config: Option<Config>,
    pool: Mutex<Option<mpsc::SyncSender<Job>>>,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("durable", &self.is_durable())
            .finish_non_exhaustive()
    }
}

impl Storage {
    /// No network or database access until the first operation.
    pub fn new(namespace: String, config: Option<Config>) -> Self {
        Self {
            namespace,
            config,
            pool: Mutex::new(None),
        }
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }
    pub fn is_durable(&self) -> bool {
        self.config.is_some()
    }

    fn start_pool(&self) -> Result<mpsc::SyncSender<Job>> {
        let (tx, rx) = mpsc::sync_channel(QUEUE_DEPTH);
        let queue = Arc::new(Mutex::new(rx));
        // One private SQLite connection, or two independent PostgreSQL sessions.
        for _ in 0..if self.is_durable() { 2 } else { 1 } {
            let queue = queue.clone();
            let config = self.config.clone();
            std::thread::Builder::new()
                .name("alert4ml-db".into())
                .spawn(move || worker(queue, config))
                .classify(ErrorKind::Storage, "start database worker")?;
        }
        Ok(tx)
    }

    fn execute(&self, key: &str, op: Operation) -> Result<Output> {
        let (reply, result) = mpsc::channel();
        let job = Job {
            key: format!("v2:{}:{}:{key}", self.namespace.len(), self.namespace),
            op,
            deadline: Instant::now() + TIMEOUT,
            reply,
        };
        {
            let mut pool = self
                .pool
                .lock()
                .map_err(|_| RsodError::Storage("database pool unavailable".into()))?;
            let sender = match &mut *pool {
                Some(sender) => sender,
                None => pool.insert(self.start_pool()?),
            };
            match sender.try_send(job) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    return Err(RsodError::Storage("database queue full".into()))
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    *pool = None;
                    return Err(RsodError::Storage("database workers stopped".into()));
                }
            }
        }
        result.recv_timeout(TIMEOUT).map_err(|e| {
            let kind = match e {
                mpsc::RecvTimeoutError::Timeout => ErrorKind::Timeout,
                mpsc::RecvTimeoutError::Disconnected => ErrorKind::Storage,
            };
            RsodError::external(kind, "wait for database worker", e)
        })?
    }

    pub fn check(&self) -> Result<()> {
        self.execute("", Operation::Check).map(drop)
    }

    /// Filter in SQL before bringing a persisted cache entry into memory.
    pub fn load_bounded(&self, key: &str, limit: usize) -> Result<Output> {
        self.execute(key, Operation::Load(limit.min(i64::MAX as usize)))
    }

    pub fn save_owned(&self, key: &str, bytes: Vec<u8>) -> Result<()> {
        self.execute(key, Operation::Save(bytes)).map(drop)
    }
}

impl ModelStorage for Storage {
    fn namespace(&self) -> &str {
        &self.namespace
    }
    fn save(&self, uuid: &str, artifacts: &[u8]) -> Result<()> {
        self.save_owned(uuid, artifacts.to_vec())
    }
    fn load(&self, uuid: &str) -> Result<Output> {
        self.load_bounded(uuid, usize::MAX)
    }
    fn load_limited(&self, uuid: &str, limit: usize) -> Result<Output> {
        self.load_bounded(uuid, limit)
    }
    fn delete(&self, uuid: &str) -> Result<()> {
        self.execute(uuid, Operation::Delete).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_trial_databases_and_bounded_reads() {
        let a = Storage::new("same".into(), None);
        let b = Storage::new("same".into(), None);
        a.save("key", &[1, 2, 3]).unwrap();
        assert_eq!(b.load("key").unwrap(), None);
        b.save("key", &[4]).unwrap();
        assert_eq!(a.load_bounded("key", 2).unwrap(), None);
        assert_eq!(a.load_bounded("key", 3).unwrap(), Some(vec![1, 2, 3]));
        a.delete("key").unwrap();
        assert!(!a.exists("key").unwrap());
        assert_eq!(b.load("key").unwrap(), Some(vec![4]));
    }

    #[test]
    fn trial_database_reclaims_old_records_at_capacity() {
        let db = Storage::new("limited".into(), None);
        for i in 0..10 {
            db.save_owned(&i.to_string(), vec![i; 1024 * 1024]).unwrap();
        }
        assert!(!db.exists("0").unwrap());
        assert_eq!(db.load("9").unwrap().unwrap().len(), 1024 * 1024);
    }

    #[test]
    fn trial_pressure_preserves_both_recent_forecast_pairs() {
        let db = Storage::new("rotating-panels".into(), None);
        // Two panels write their calibration and full models interleaved.
        // Fill the 8 MiB store repeatedly with realistic snapshot sizes.
        for round in 0..6 {
            for (kind, size) in [("calibration", 598_739), ("full", 630_261)] {
                for lane in 0..2 {
                    let key = format!("{round}-{lane}-{kind}");
                    db.save_owned(&key, vec![round; size]).unwrap();
                }
            }
            for lane in 0..2 {
                for kind in ["calibration", "full"] {
                    let key = format!("{round}-{lane}-{kind}");
                    assert!(db.exists(&key).unwrap(), "evicted fresh snapshot {key}");
                }
            }
        }
        assert!(!db.exists("0-0-full").unwrap());
    }

    #[test]
    fn saturated_queue_fails_without_waiting_for_a_connection() {
        let db = Storage::new("test".into(), None);
        let (tx, _rx) = mpsc::sync_channel(0);
        *db.pool.lock().unwrap() = Some(tx);
        assert!(matches!(db.check(), Err(RsodError::Storage(message)) if message.contains("full")));
    }

    #[test]
    #[ignore = "requires a disposable PostgreSQL database"]
    fn postgres_locked_writer_does_not_block_other_reads() {
        let mut config = std::env::var("RSOD_TEST_PG_A")
            .unwrap()
            .parse::<Config>()
            .unwrap();
        let mut admin = config.connect(postgres::NoTls).unwrap();
        let name = format!("alert4ml-lock-test-{}", std::process::id());
        config.application_name(&name);
        let store = Storage::new("locks".into(), Some(config));
        store.save("row", &[1]).unwrap();
        let mut tx = admin.transaction().unwrap();
        tx.query_one(
            "SELECT uuid FROM models WHERE uuid=$1 FOR UPDATE",
            &[&"v2:5:locks:row"],
        )
        .unwrap();
        std::thread::scope(|s| {
            let write = s.spawn(|| store.save("row", &[2]));
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                // pg_stat_activity snapshots are otherwise reused within the transaction.
                tx.simple_query("SELECT pg_stat_clear_snapshot()").unwrap();
                let blocked: bool = tx.query_one(
                    "SELECT EXISTS(SELECT FROM pg_stat_activity WHERE application_name=$1 AND wait_event_type='Lock')",
                    &[&name],
                ).unwrap().get(0);
                if blocked {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "write never waited for the row lock"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(store.load("row").unwrap(), Some(vec![1]));
            assert!(!write.is_finished());
            let err = write.join().unwrap().unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Storage);
        });
        tx.rollback().unwrap();
        store.save("row", &[3]).unwrap();
        assert_eq!(store.load("row").unwrap(), Some(vec![3]));
        store.delete("row").unwrap();
    }

    #[test]
    #[ignore = "requires two disposable PostgreSQL databases"]
    fn postgres_isolation_reconnect_and_concurrent_access() {
        let config = |name| std::env::var(name).unwrap().parse::<Config>().unwrap();
        let a = Storage::new("org1:ds".into(), Some(config("RSOD_TEST_PG_A")));
        let b = Storage::new("org2:ds".into(), Some(config("RSOD_TEST_PG_A")));
        let other = Storage::new("org1:ds".into(), Some(config("RSOD_TEST_PG_B")));
        std::thread::scope(|s| {
            for (store, byte) in [(&a, 1), (&b, 2), (&other, 3)] {
                s.spawn(move || store.save("same", &[byte]).unwrap());
                s.spawn(move || store.check().unwrap());
            }
        });
        drop(a);
        let reopened = Storage::new("org1:ds".into(), Some(config("RSOD_TEST_PG_A")));
        assert_eq!(reopened.load("same").unwrap(), Some(vec![1]));
        assert_eq!(other.load("same").unwrap(), Some(vec![3]));
        assert_eq!(b.load_bounded("same", 0).unwrap(), None);
        reopened.delete("same").unwrap();
        assert_eq!(b.load("same").unwrap(), Some(vec![2]));
        b.delete("same").unwrap();
        other.delete("same").unwrap();
    }
}
