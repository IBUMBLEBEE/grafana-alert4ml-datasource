//! The plugin service: query data + health check handlers.
//!
//! A bounded registry shares storage only between matching datasource revisions.

use std::convert::Infallible;

use crate::error::QueryError;
use futures_util::stream::FuturesOrdered;
use grafana_plugin_sdk::{backend, prelude::*};
use rsod_core::RsodError;

use crate::config::{PluginSettings, SecretPluginSettings};
use crate::instances::Registry;
use std::sync::Arc;

#[derive(Clone, Debug, GrafanaPlugin)]
#[grafana_plugin(
    plugin_type = "datasource",
    json_data = "PluginSettings",
    secure_json_data = "SecretPluginSettings"
)]
pub struct PluginService {
    instances: Arc<Registry>,
}

impl PluginService {
    pub fn new() -> Self {
        Self {
            instances: Arc::default(),
        }
    }
}

#[backend::async_trait]
impl backend::DataService for PluginService {
    type Query = serde_json::Value;
    type QueryError = QueryError;
    type Stream = backend::BoxDataResponseStream<Self::QueryError>;

    async fn query_data(
        &self,
        request: backend::QueryDataRequest<Self::Query, Self>,
    ) -> Self::Stream {
        let org = request.plugin_context.org_id;
        let instances = self.instances.clone();
        let instance_settings = request.plugin_context.instance_settings;
        Box::pin(
            request
                .queries
                .into_iter()
                .map(move |query: backend::DataQuery<Self::Query>| {
                    let instances = instances.clone();
                    let instance_settings = instance_settings.clone();
                    let ref_id = query.ref_id.clone();
                    async move {
                        let _timer = crate::metrics::QUERY.start_timer();
                        let response = async {
                            let settings = instance_settings.as_ref().ok_or_else(|| {
                                QueryError::new(
                                    ref_id.clone(),
                                    RsodError::Validation("Missing datasource instance settings"),
                                )
                            })?;
                            tracing::debug!(
                                ref_id = %ref_id,
                                trial_mode = settings.json_data.trial_mode,
                                "query received datasource settings"
                            );
                            let client = instances
                                .client(org, settings)
                                .map_err(|e| QueryError::new(ref_id.clone(), e))?;
                            crate::pipeline::process_query(&client, query)
                                .await
                                .map_err(|source| {
                                    if source.kind() == rsod_core::ErrorKind::QueryMemoryBusy {
                                        crate::metrics::MEMORY_BUSY.inc();
                                    }
                                    QueryError::new(ref_id, source)
                                })
                        }
                        .await;
                        if response.is_err() {
                            crate::metrics::QUERY_ERRORS.inc();
                        }
                        response
                    }
                })
                .collect::<FuturesOrdered<_>>(),
        )
    }
}

#[backend::async_trait]
impl backend::DiagnosticsService for PluginService {
    type CheckHealthError = Infallible;

    async fn check_health(
        &self,
        request: backend::CheckHealthRequest<Self>,
    ) -> Result<backend::CheckHealthResponse, Self::CheckHealthError> {
        let response = match request.plugin_context.instance_settings {
            Some(settings) => {
                match self
                    .instances
                    .client(request.plugin_context.org_id, &settings)
                {
                    Ok(client) => crate::health::run(&client).await,
                    Err(e) => Err(e),
                }
            }
            None => Err(RsodError::Validation("Unable to load settings")),
        };
        Ok(match response {
            Ok(message) => backend::CheckHealthResponse::ok(message.to_owned()),
            Err(error) => {
                backend::CheckHealthResponse::error(crate::error::public_error(&error).to_string())
            }
        })
    }

    type CollectMetricsError = prometheus::Error;

    async fn collect_metrics(
        &self,
        _request: backend::CollectMetricsRequest<Self>,
    ) -> Result<backend::CollectMetricsResponse, Self::CollectMetricsError> {
        let payload = backend::MetricsPayload::prometheus(crate::metrics::encode()?);
        Ok(backend::CollectMetricsResponse::new(Some(payload)))
    }
}
