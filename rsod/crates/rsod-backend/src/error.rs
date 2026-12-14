//! Grafana is the presentation boundary. Raw sources can contain URLs, query
//! text, driver diagnostics or panic payloads and must stay out of responses.
use grafana_plugin_sdk::backend::{DataQueryError, DataQueryStatus as Status};
use rsod_core::{ErrorKind, RsodError};
use std::fmt;

#[derive(Debug, thiserror::Error)]
#[error("query {ref_id} failed: {}", public_error(.source))]
pub struct QueryError {
    ref_id: String,
    #[source]
    source: RsodError,
}

impl QueryError {
    pub fn new(ref_id: String, source: RsodError) -> Self {
        let public = public_error(&source);
        tracing::debug!(%ref_id, code = public.code, kind = ?source.kind(), "query failed");
        Self { ref_id, source }
    }
}

impl DataQueryError for QueryError {
    fn ref_id(self) -> String {
        self.ref_id
    }

    fn status(&self) -> Status {
        public_error(&self.source).status
    }
}

pub(crate) struct PublicError {
    code: &'static str,
    message: &'static str,
    status: Status,
    upstream_status: Option<u16>,
    operation: Option<&'static str>,
}

impl fmt::Display for PublicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] ", self.code)?;
        if let Some(operation) = self.operation {
            write!(f, "{operation}: ")?;
        }
        f.write_str(self.message)?;
        if let Some(status) = self.upstream_status {
            write!(f, " (upstream status {status})")?;
        }
        Ok(())
    }
}

pub(crate) fn public_error(error: &RsodError) -> PublicError {
    use ErrorKind::*;
    let kind = error.kind();
    let (code, message, status) = match kind {
        InvalidConfig => {
            let hint = match error.root() {
                RsodError::Validation(hint) => *hint,
                RsodError::External { operation, .. } => operation,
                _ => "Check query parameters and datasource settings",
            };
            ("INVALID_CONFIG", hint, Status::BadRequest)
        }
        InvalidData => (
            "INVALID_DATA",
            "Check the time series fields, range and missing samples",
            Status::ValidationFailed,
        ),
        QueryMemoryBusy => (
            "QUERY_MEMORY_BUSY",
            "Query memory is busy. Retry later or reduce query concurrency",
            Status::TooManyRequests,
        ),
        BudgetExceeded => (
            "BUDGET_EXCEEDED",
            "Shorten the time range or increase detectIntervalMs",
            Status::ValidationFailed,
        ),
        Upstream { status } => {
            let (hint, mapped) = match status {
                Some(400) => ("Upstream rejected the query", Status::BadRequest),
                Some(401) => ("Check the Grafana API token", Status::Unauthorized),
                Some(403) => ("Check datasource permissions", Status::Forbidden),
                Some(404) => (
                    "Check the Grafana URL and upstream datasource",
                    Status::NotFound,
                ),
                Some(429) => ("Upstream rate limit reached", Status::TooManyRequests),
                Some(408 | 504) => ("Upstream request timed out", Status::Timeout),
                _ => (
                    "Upstream request failed or returned an invalid response",
                    Status::BadGateway,
                ),
            };
            ("UPSTREAM", hint, mapped)
        }
        Timeout => ("TIMEOUT", "Request timed out", Status::Timeout),
        Cancelled => (
            "CANCELLED",
            "Query cancelled",
            Status::Custom(reqwest::StatusCode::from_u16(499).expect("valid status code")),
        ),
        Storage => (
            "STORAGE",
            "Check the model storage connection and permissions",
            Status::Internal,
        ),
        Model => (
            "MODEL",
            "Model loading or serialization failed",
            Status::Internal,
        ),
        Detection => (
            "DETECTION",
            "Detection failed. Check the input range and model parameters",
            Status::Internal,
        ),
        Panic => (
            "PANIC",
            "The detector stopped unexpectedly",
            Status::Internal,
        ),
        Internal => ("INTERNAL", "Internal datasource error", Status::Internal),
    };
    PublicError {
        code,
        message,
        status,
        operation: match error {
            RsodError::Context { operation, .. } => Some(operation),
            _ => None,
        },
        upstream_status: match kind {
            Upstream { status } => status,
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::ResultExt;
    use std::error::Error;

    #[test]
    fn nested_upstream_errors_preserve_status_and_ref_id() {
        for status in [400, 401, 403, 404, 429, 503, 504] {
            let cause = RsodError::Upstream {
                status: Some(status),
                message: "private response".into(),
            };
            let err = QueryError::new(
                "A".into(),
                Err::<(), _>(cause).context("fetch history").unwrap_err(),
            );
            assert!(matches!(
                (status, err.status()),
                (400, Status::BadRequest)
                    | (401, Status::Unauthorized)
                    | (403, Status::Forbidden)
                    | (404, Status::NotFound)
                    | (429, Status::TooManyRequests)
                    | (503, Status::BadGateway)
                    | (504, Status::Timeout)
            ));
            assert!(err.source().is_some());
            assert!(err.to_string().contains("[UPSTREAM] fetch history:"));
            assert!(!err.to_string().contains("private response"));
            assert_eq!(err.ref_id(), "A");
        }
    }

    #[test]
    fn public_messages_do_not_echo_dynamic_details() {
        for cause in [
            RsodError::Storage("secret".into()),
            RsodError::Panic("secret".into()),
            RsodError::InvalidConfig("secret".into()),
            RsodError::Other("secret".into()),
        ] {
            assert!(!public_error(&cause).to_string().contains("secret"));
        }
    }

    #[test]
    fn maps_validation_limits_and_cancellation_without_matching_text() {
        let busy = public_error(&RsodError::QueryMemoryBusy);
        assert!(matches!(busy.status, Status::TooManyRequests));
        assert_eq!(busy.code, "QUERY_MEMORY_BUSY");
        assert!(matches!(
            public_error(&RsodError::Validation("bad target")).status,
            Status::BadRequest
        ));
        assert!(matches!(
            public_error(&RsodError::BudgetExceeded("limit".into())).status,
            Status::ValidationFailed
        ));
        assert!(matches!(
            public_error(&RsodError::Other("BudgetExceeded".into())).status,
            Status::Internal
        ));
        assert!(
            matches!(public_error(&RsodError::Cancelled).status, Status::Custom(s) if s.as_u16() == 499)
        );
    }
}
