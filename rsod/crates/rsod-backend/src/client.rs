//! Grafana HTTP client for proxied queries and health checks.
//!
//! Port of the former Go backend (`pkg/sdk/client.go`): the plugin forwards
//! the query bodies to the datasource configured in the plugin settings via
//! Grafana's `/api/ds/query` (it proxies another Grafana datasource), and
//! pings `/api/login/ping` for health.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use chrono::{DateTime, SecondsFormat, Utc};
use grafana_plugin_sdk::data::Frame;
use rsod_core::{ErrorKind, ExternalResultExt, RsodError};
use serde::Serialize;
use serde_json::Value;

pub struct GrafanaClient {
    pub storage: Arc<rsod_storage::Storage>,
    base_url: String,
    api_token: String,
}

/// The proxied query body: `{ queries, from, to }`. `intervalMs` is carried
/// per-target (injected by `build_targets_with_interval`), not at body level;
/// `interval_ms` mirrors the Go body field (never serialized, `json:"-"`).
#[derive(Serialize)]
pub struct ProxyQueryBody {
    pub queries: Vec<Value>,
    #[serde(serialize_with = "ser_time_rfc3339")]
    pub from: DateTime<Utc>,
    #[serde(serialize_with = "ser_time_rfc3339")]
    pub to: DateTime<Utc>,
    #[serde(skip)]
    pub interval_ms: i64,
}

fn ser_time_rfc3339<S: serde::Serializer>(t: &DateTime<Utc>, s: S) -> Result<S::Ok, S::Error> {
    // Go time.Time JSON marshal: RFC3339Nano, "Z" suffix for UTC.
    s.serialize_str(&t.to_rfc3339_opts(SecondsFormat::AutoSi, true))
}

/// Only validated results may enter the history cache.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct GrafanaQueryDataResponse {
    pub results: HashMap<String, GrafanaDataResponse>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct GrafanaDataResponse {
    pub frames: Vec<Frame>,
}

/// Grafana can return HTTP 200 with errors on individual targets.
#[derive(serde::Deserialize)]
struct UpstreamResponse {
    results: HashMap<String, UpstreamResult>,
}

#[derive(serde::Deserialize)]
struct UpstreamResult {
    status: Option<u16>,
    error: Option<String>,
    frames: Option<Vec<Frame>>,
}

impl UpstreamResponse {
    fn into_checked(self) -> rsod_core::Result<GrafanaQueryDataResponse> {
        let mut results = HashMap::with_capacity(self.results.len());
        for (ref_id, result) in self.results {
            let status = result.status.filter(|s| *s >= 400);
            if result
                .error
                .as_deref()
                .is_some_and(|e| !e.trim().is_empty())
                || status.is_some()
            {
                return Err(RsodError::Upstream {
                    status,
                    message: format!("query {ref_id} failed"),
                });
            }
            // An explicit empty list is NoData. A malformed response is an error.
            let frames = result.frames.ok_or_else(|| RsodError::Upstream {
                status: None,
                message: format!("query {ref_id} returned no frames field"),
            })?;
            results.insert(ref_id, GrafanaDataResponse { frames });
        }
        Ok(GrafanaQueryDataResponse { results })
    }
}

impl GrafanaClient {
    #[cfg(test)]
    fn new(base_url: String, api_token: String) -> Self {
        let scope = uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_URL, api_token.as_bytes());
        Self::with_storage(
            base_url,
            api_token,
            Arc::new(rsod_storage::Storage::new(scope.to_string(), None)),
        )
    }

    pub fn with_storage(
        base_url: String,
        api_token: String,
        storage: Arc<rsod_storage::Storage>,
    ) -> Self {
        Self {
            base_url,
            api_token,
            storage,
        }
    }

    // Share the transport only. Authorization always comes from the current request.
    fn http(&self) -> rsod_core::Result<&'static reqwest::Client> {
        static HTTP: LazyLock<reqwest::Result<reqwest::Client>> = LazyLock::new(|| {
            let builder = reqwest::Client::builder().timeout(Duration::from_secs(120));
            // Keep loopback test traffic local even on runners with HTTP_PROXY.
            #[cfg(test)]
            let builder = builder.no_proxy();
            builder.build()
        });
        HTTP.as_ref()
            .classify(ErrorKind::Internal, "build HTTP client")
    }

    pub fn cache_scope(&self) -> &str {
        self.storage.namespace()
    }

    // Never include the configured URL (which may contain credentials) in errors.
    fn url(&self, path: &str) -> rsod_core::Result<reqwest::Url> {
        let full = format!("{}/{}", self.base_url.trim_end_matches('/'), path);
        reqwest::Url::parse(&full).classify(ErrorKind::InvalidConfig, "invalid URL for Grafana")
    }

    fn headers(&self) -> rsod_core::Result<reqwest::header::HeaderMap> {
        let mut headers = reqwest::header::HeaderMap::new();
        if !self.api_token.is_empty() {
            headers.insert(
                reqwest::header::AUTHORIZATION,
                reqwest::header::HeaderValue::from_str(&format!("Bearer {}", self.api_token))
                    .classify(ErrorKind::InvalidConfig, "Invalid API token header")?,
            );
        }
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static("application/json"),
        );
        Ok(headers)
    }

    /// POST /api/ds/query — proxy the query bodies to the configured datasource.
    pub async fn data_source_query(
        &self,
        body: &ProxyQueryBody,
    ) -> rsod_core::Result<GrafanaQueryDataResponse> {
        let response = self
            .http()?
            .post(self.url("api/ds/query")?)
            .headers(self.headers()?)
            .json(body)
            .send()
            .await
            .map_err(http_error)?;
        let mut response = checked_response(response)?;
        let mut memory = crate::query_memory::Reservation::new(0)?;
        let mut bytes = Vec::new();
        // Content-Length can be absent or refer to compressed bytes.
        while let Some(chunk) = response.chunk().await.map_err(http_error)? {
            memory.resize(bytes.len().saturating_add(chunk.len()))?;
            bytes.extend_from_slice(&chunk);
        }
        serde_json::from_slice::<UpstreamResponse>(&bytes)
            .classify(
                ErrorKind::Upstream { status: None },
                "decode Grafana response",
            )?
            .into_checked()
    }

    pub async fn scrape_interval(&self, uid: &str) -> rsod_core::Result<Option<String>> {
        let _permit = crate::history_cache::UPSTREAM_REQUEST_LIMIT
            .acquire()
            .await
            .classify(ErrorKind::Internal, "acquire settings request permit")?;
        let mut url = self.url("api/datasources/uid")?;
        url.path_segments_mut()
            .map_err(|_| RsodError::Validation("invalid Grafana base URL"))?
            .push(uid);
        let response = self
            .http()?
            .get(url)
            .headers(self.headers()?)
            .send()
            .await
            .map_err(http_error)?;
        let mut response = checked_response(response)?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(http_error)? {
            if bytes.len() + chunk.len() > 1_048_576 {
                return Err(RsodError::BudgetExceeded(
                    "datasource settings exceed 1 MiB".into(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        let settings: Value = serde_json::from_slice(&bytes).classify(
            ErrorKind::Upstream { status: None },
            "decode datasource settings",
        )?;
        Ok(settings
            .pointer("/jsonData/timeInterval")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned))
    }

    /// GET /api/login/ping — health check against the configured Grafana.
    pub async fn login_ping(&self) -> rsod_core::Result<()> {
        let response = self
            .http()?
            .get(self.url("api/login/ping")?)
            .headers(self.headers()?)
            .send()
            .await
            .map_err(http_error)?;
        checked_response(response)?;
        Ok(())
    }
}

fn http_error(error: reqwest::Error) -> RsodError {
    let kind = if error.is_timeout() {
        ErrorKind::Timeout
    } else {
        ErrorKind::Upstream {
            status: error.status().map(|s| s.as_u16()),
        }
    };
    RsodError::external(kind, "Grafana HTTP request", error.without_url())
}

fn checked_response(response: reqwest::Response) -> rsod_core::Result<reqwest::Response> {
    let status = response.status();
    if !status.is_success() {
        return Err(RsodError::Upstream {
            status: Some(status.as_u16()),
            message: format!("HTTP {status}"),
        });
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_queries_reuse_one_tcp_connection_with_distinct_auth() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            // Accept exactly one connection. A new transport per request
            // cannot satisfy the second exchange.
            let (socket, _) = listener.accept().unwrap();
            drop(listener);
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut stream = BufReader::new(socket);
            for expected in ["first", "second", "first"] {
                let mut line = String::new();
                stream.read_line(&mut line).unwrap();
                assert_eq!(line, "POST /api/ds/query HTTP/1.1\r\n");
                let mut length = None;
                let mut tokens = vec![];
                loop {
                    line.clear();
                    assert!(stream.read_line(&mut line).unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                    let (name, value) = line.split_once(':').unwrap();
                    if name.eq_ignore_ascii_case("content-length") {
                        length = Some(value.trim().parse::<usize>().unwrap());
                    }
                    if name.eq_ignore_ascii_case("authorization") {
                        tokens.push(value.trim().to_owned());
                    }
                }
                assert_eq!(tokens, [format!("Bearer {expected}")]);
                stream.read_exact(&mut vec![0; length.unwrap()]).unwrap();
                let body = r#"{"results":{"A":{"frames":[]}}}"#;
                write!(
                    stream.get_mut(),
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let body = ProxyQueryBody {
                queries: vec![serde_json::json!({"refId":"A"})],
                from: DateTime::UNIX_EPOCH,
                to: DateTime::UNIX_EPOCH + chrono::Duration::minutes(1),
                interval_ms: 60000,
            };
            for token in ["first", "second", "first"] {
                let client = GrafanaClient::new(url.clone(), token.into());
                let response = tokio::time::timeout(
                    Duration::from_secs(5),
                    crate::history_cache::fetch_uncached(0, &client, &body),
                )
                .await
                .unwrap()
                .unwrap();
                assert!(response.results["A"].frames.is_empty());
            }
        });
        server.join().unwrap();
    }

    #[test]
    fn target_failure_reaches_grafana_with_context_and_no_response_body() {
        use crate::error::QueryError;
        use grafana_plugin_sdk::backend::{DataQueryError, DataQueryStatus};
        use rsod_core::ResultExt;

        let response: UpstreamResponse = serde_json::from_str(
            r#"{"results":{"B":{"status":429,"error":"sensitive query text"}}}"#,
        )
        .unwrap();
        let source = response
            .into_checked()
            .context("detection history query")
            .err()
            .expect("upstream rate limit");
        let error = QueryError::new("B".into(), source);
        assert!(matches!(error.status(), DataQueryStatus::TooManyRequests));
        assert!(error.to_string().contains("detection history query"));
        assert!(!error.to_string().contains("sensitive"));
        assert_eq!(error.ref_id(), "B");
    }

    #[test]
    fn malformed_token_is_a_configuration_error() {
        let c = GrafanaClient::new("http://grafana".into(), "bad\nsecret".into());
        let err = c.headers().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidConfig);
        assert!(!err.to_string().contains("secret"));
    }

    #[test]
    fn shares_http_pool_but_keeps_auth_and_cache_scopes_separate() {
        use reqwest::header::AUTHORIZATION;
        let a = GrafanaClient::new("http://grafana".into(), "first".into());
        let b = GrafanaClient::new("http://grafana".into(), "second".into());
        assert!(std::ptr::eq(a.http().unwrap(), b.http().unwrap()));
        assert_eq!(a.headers().unwrap()[AUTHORIZATION], "Bearer first");
        assert_eq!(b.headers().unwrap()[AUTHORIZATION], "Bearer second");
        assert_ne!(a.cache_scope(), b.cache_scope());
    }

    #[test]
    fn rejects_partial_failure_even_with_empty_frames() {
        let response: UpstreamResponse = serde_json::from_str(
            r#"{"results":{"A":{"frames":[]},"B":{"status":200,"error":"timeout","frames":[]}}}"#,
        )
        .unwrap();
        let error = response.into_checked().err().expect("target B failed");
        assert!(error.to_string().contains("B failed"));
        assert!(!error.to_string().contains("timeout"));
        assert_eq!(error.kind(), ErrorKind::Upstream { status: None });
    }

    #[test]
    fn reports_failed_status_before_missing_frames() {
        let response: UpstreamResponse =
            serde_json::from_str(r#"{"results":{"A":{"status":503}}}"#).unwrap();
        let error = response.into_checked().err().expect("target A failed");
        assert_eq!(error.kind(), ErrorKind::Upstream { status: Some(503) });
    }

    #[test]
    fn distinguishes_no_data_from_missing_frames() {
        let response: UpstreamResponse =
            serde_json::from_str(r#"{"results":{"A":{"status":200,"error":"","frames":[]}}}"#)
                .unwrap();
        assert!(response.into_checked().unwrap().results["A"]
            .frames
            .is_empty());

        let missing: UpstreamResponse =
            serde_json::from_str(r#"{"results":{"A":{"status":200}}}"#).unwrap();
        assert!(missing.into_checked().is_err());
    }

    #[test]
    fn url_joins_base_and_path() {
        let c = GrafanaClient::new("http://grafana:3000/".to_string(), String::new());
        assert_eq!(
            c.url("api/ds/query").unwrap().as_str(),
            "http://grafana:3000/api/ds/query"
        );
    }

    #[test]
    fn url_requires_valid_base() {
        let c = GrafanaClient::new("192.168.59.132:3000".to_string(), String::new());
        let err = c.url("api/ds/query").unwrap_err();
        assert!(
            err.to_string().contains("invalid URL")
                && !err.to_string().contains("192.168.59.132:3000"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn url_empty_base_fails_clearly() {
        let c = GrafanaClient::new(String::new(), String::new());
        let err = c.url("api/ds/query").unwrap_err();
        assert!(
            err.to_string().contains("invalid URL"),
            "unexpected error: {}",
            err
        );
    }

    /// Regression test for the vendored SDK fix (rsod/vendor): Grafana's
    /// FrameJSON omits `schema.name` entirely when the frame name is empty
    /// (prometheus/testdata upstreams) — the SDK 0.5.0 deserializer used to
    /// reject that with `missing field 'name'`, breaking every proxied query.
    #[test]
    fn decodes_frame_json_without_schema_name() {
        let json = r#"{
            "results": {
                "A": {
                    "frames": [{
                        "schema": {
                            "refId": "A",
                            "fields": [
                                {"name": "Time", "type": "time", "typeInfo": {"frame": "time.Time"}},
                                {"name": "up", "type": "number", "typeInfo": {"frame": "float64"}}
                            ]
                        },
                        "data": {"values": [[1786147200000], [1.0]]}
                    }]
                }
            }
        }"#;
        let rsp = serde_json::from_str::<UpstreamResponse>(json)
            .unwrap()
            .into_checked()
            .unwrap();
        let frames = &rsp.results["A"].frames;
        assert_eq!(frames.len(), 1);
        assert!(frames[0].name.is_empty());
        assert_eq!(frames[0].fields().len(), 2);
    }
}
