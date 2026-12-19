use postgres::{Client, Config, NoTls, Statement};
use rsod_core::{ErrorKind, ExternalResultExt, Result};
use rusqlite::{Connection, OptionalExtension};
use std::time::Duration;

pub(crate) enum Operation {
    Check,
    Load(usize),
    Save(Vec<u8>),
    Delete,
}

pub(crate) type Output = Option<Vec<u8>>;

// Statements belong to the worker's connection. Reconnects rebuild all
// handles together, so the query path only binds parameters and executes.
pub(crate) struct PgSession {
    client: Client,
    load: Statement,
    save: Statement,
    delete: Statement,
}

pub(crate) enum Database {
    Sqlite(Connection),
    Postgres(PgSession),
}

impl Database {
    pub fn is_closed(&self) -> bool {
        matches!(self, Self::Postgres(session) if session.client.is_closed())
    }

    pub fn connect(config: Option<&Config>) -> Result<Self> {
        let Some(config) = config else {
            let db =
                Connection::open_in_memory().classify(ErrorKind::Storage, "open trial database")?;
            db.execute_batch(
                "PRAGMA page_size=4096;
                 PRAGMA max_page_count=2048;
                 CREATE TABLE models (uuid TEXT PRIMARY KEY, artifacts BLOB NOT NULL);",
            )
            .classify(ErrorKind::Storage, "initialize trial database")?;
            return Ok(Self::Sqlite(db));
        };
        let mut db = config
            .clone()
            .connect_timeout(Duration::from_secs(3))
            .options("-c statement_timeout=4000 -c lock_timeout=2000")
            .connect(NoTls)
            .classify(ErrorKind::Storage, "connect to PostgreSQL")?;
        // Concurrent first connections can otherwise race in pg_type even with
        // CREATE TABLE IF NOT EXISTS. Release the lock at transaction end.
        db.batch_execute(
            "BEGIN;
             SELECT pg_advisory_xact_lock(7321485180701);
             CREATE TABLE IF NOT EXISTS models (
                 uuid TEXT PRIMARY KEY, artifacts BYTEA NOT NULL,
                 created_at BIGINT NOT NULL DEFAULT (EXTRACT(EPOCH FROM NOW())::BIGINT),
                 updated_at BIGINT NOT NULL DEFAULT (EXTRACT(EPOCH FROM NOW())::BIGINT)
             );
             COMMIT;",
        )
        .classify(ErrorKind::Storage, "initialize PostgreSQL models")?;
        let load = db.prepare(
            "SELECT artifacts FROM models WHERE uuid=$1 AND octet_length(artifacts)<=$2::bigint",
        ).classify(ErrorKind::Storage, "prepare PostgreSQL model read")?;
        let save = db
            .prepare(
                "INSERT INTO models (uuid, artifacts) VALUES ($1, $2)
             ON CONFLICT (uuid) DO UPDATE SET artifacts=EXCLUDED.artifacts,
             updated_at=EXTRACT(EPOCH FROM NOW())::BIGINT",
            )
            .classify(ErrorKind::Storage, "prepare PostgreSQL model write")?;
        let delete = db
            .prepare("DELETE FROM models WHERE uuid=$1")
            .classify(ErrorKind::Storage, "prepare PostgreSQL model delete")?;
        Ok(Self::Postgres(PgSession {
            client: db,
            load,
            save,
            delete,
        }))
    }

    pub fn run(&mut self, key: &str, op: Operation) -> Result<Output> {
        match self {
            Self::Sqlite(db) => {
                match op {
                    Operation::Check => {}
                    Operation::Load(limit) => {
                        return db.query_row(
                        "SELECT artifacts FROM models WHERE uuid=?1 AND length(artifacts)<=?2",
                        (key, limit as i64), |row| row.get(0),
                    ).optional().classify(ErrorKind::Storage, "read trial model");
                    }
                    Operation::Save(bytes) => {
                        // A fixed 64-row purge could drop every model, including a
                        // concurrent panel's just-saved fit. Start with the oldest
                        // row, growing the batch only if the write still won't fit.
                        let mut batch = 1;
                        loop {
                            let write = db.execute(
                                "INSERT OR REPLACE INTO models (uuid, artifacts) VALUES (?1, ?2)",
                                (key, &bytes),
                            );
                            if matches!(&write, Err(e) if e.sqlite_error_code() == Some(rusqlite::ErrorCode::DiskFull))
                                && bytes.len() < 8 * 1024 * 1024
                                && db.execute(
                                    "DELETE FROM models WHERE rowid IN (
                                        SELECT rowid FROM models WHERE uuid != ?1 ORDER BY rowid LIMIT ?2
                                    )", (key, batch),
                                ).classify(ErrorKind::Storage, "evict trial snapshots")? > 0 {
                                batch = (batch * 2).min(64);
                                continue;
                            }
                            write.classify(ErrorKind::Storage, "write trial model")?;
                            break;
                        }
                    }
                    Operation::Delete => {
                        db.execute("DELETE FROM models WHERE uuid=?1", [key])
                            .classify(ErrorKind::Storage, "delete trial model")?;
                    }
                }
            }
            Self::Postgres(db) => match op {
                Operation::Check => {
                    db.client
                        .simple_query("SELECT 1")
                        .classify(ErrorKind::Storage, "ping PostgreSQL")?;
                }
                Operation::Load(limit) => {
                    return db
                        .client
                        .query_opt(&db.load, &[&key, &(limit as i64)])
                        .classify(ErrorKind::Storage, "read PostgreSQL model")?
                        .map(|row| row.try_get(0))
                        .transpose()
                        .classify(ErrorKind::Storage, "decode PostgreSQL model");
                }
                Operation::Save(bytes) => {
                    db.client
                        .execute(&db.save, &[&key, &bytes])
                        .classify(ErrorKind::Storage, "write PostgreSQL model")?;
                }
                Operation::Delete => {
                    db.client
                        .execute(&db.delete, &[&key])
                        .classify(ErrorKind::Storage, "delete PostgreSQL model")?;
                }
            },
        }
        Ok(None)
    }
}
