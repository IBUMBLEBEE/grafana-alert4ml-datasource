//! Check the same instance handle that serves queries, including schema setup.
use crate::client::GrafanaClient;
use rsod_core::{ErrorKind, ExternalResultExt};
use std::time::Duration;
use tokio::sync::Semaphore;

static CHECKS: Semaphore = Semaphore::const_new(4);

pub async fn run(client: &GrafanaClient) -> rsod_core::Result<&'static str> {
    client.login_ping().await?;
    let storage = client.storage.clone();
    tokio::time::timeout(Duration::from_secs(5), async move {
        let permit = CHECKS
            .acquire()
            .await
            .classify(ErrorKind::Internal, "acquire health worker")?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            storage.check()
        })
        .await
        .classify(ErrorKind::Storage, "database health worker")?
    })
    .await
    .classify(ErrorKind::Timeout, "check storage")??;
    if client.storage.is_durable() {
        Ok("Data source is working")
    } else {
        Ok("Data source is working (trial mode, using SQLite in-memory storage)")
    }
}
