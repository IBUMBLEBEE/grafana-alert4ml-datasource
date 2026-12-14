//! Domain errors and their causal chains. Transport policy belongs in the backend.
use std::error::Error;

/// Stable classification for callers. Never branch on formatted error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidConfig,
    InvalidData,
    BudgetExceeded,
    QueryMemoryBusy,
    Upstream { status: Option<u16> },
    Timeout,
    Cancelled,
    Storage,
    Model,
    Detection,
    Panic,
    Internal,
}

/// Unified error type for the rsod project.
#[derive(Debug, thiserror::Error)]
pub enum RsodError {
    #[error("missing rate {rate:.1}% exceeds threshold {threshold:.1}%")]
    MissingRateTooHigh { rate: f64, threshold: f64 },

    #[error("insufficient data points: need at least {need}, got {got}")]
    InsufficientData { need: usize, got: usize },

    #[error("data is empty")]
    EmptyData,

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("model serialization failed: {0}")]
    ModelSerialize(String),

    #[error("model deserialization failed: {0}")]
    ModelDeserialize(String),

    #[error("storage error: {0}")]
    Storage(String),

    /// A static, actionable configuration hint suitable for user-facing output.
    #[error("{0}")]
    Validation(&'static str),

    #[error("invalid config: {0}")]
    InvalidConfig(String),

    #[error("detection failed: {0}")]
    Detection(String),

    #[error("detection cancelled")]
    Cancelled,

    #[error("preprocessing failed: {0}")]
    Preprocessing(String),

    #[error("BudgetExceeded: {0}")]
    BudgetExceeded(String),

    #[error("query memory is busy")]
    QueryMemoryBusy,

    #[error("upstream {message}")]
    Upstream {
        status: Option<u16>,
        message: String,
    },

    #[error("algorithm panicked: {0}")]
    Panic(String),

    /// Preserve the original classification and cause for concurrent callers.
    #[error("{0}")]
    Shared(#[source] std::sync::Arc<Self>),

    #[error("{operation}: {source}")]
    Context {
        operation: &'static str,
        #[source]
        source: Box<Self>,
    },

    #[error("{operation}: {source}")]
    External {
        kind: ErrorKind,
        operation: &'static str,
        #[source]
        source: Box<dyn Error + Send + Sync>,
    },

    #[error("{0}")]
    Other(String),
}

impl From<std::io::Error> for RsodError {
    fn from(e: std::io::Error) -> Self {
        Self::external(ErrorKind::Storage, "I/O failed", e)
    }
}

impl From<serde_json::Error> for RsodError {
    fn from(e: serde_json::Error) -> Self {
        Self::external(ErrorKind::InvalidConfig, "invalid JSON", e)
    }
}

impl From<Box<dyn std::error::Error + Send + Sync>> for RsodError {
    fn from(e: Box<dyn std::error::Error + Send + Sync>) -> Self {
        Self::External {
            kind: ErrorKind::Internal,
            operation: "operation failed",
            source: e,
        }
    }
}

impl RsodError {
    pub fn external(
        kind: ErrorKind,
        operation: &'static str,
        source: impl Error + Send + Sync + 'static,
    ) -> Self {
        Self::External {
            kind,
            operation,
            source: Box::new(source),
        }
    }

    /// Innermost domain error. Follow `Error::source` for third-party causes.
    pub fn root(&self) -> &Self {
        match self {
            Self::Context { source, .. } => source.root(),
            Self::Shared(source) => source.root(),
            _ => self,
        }
    }

    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Context { source, .. } => source.kind(),
            Self::Shared(source) => source.kind(),
            Self::External { kind, .. } => *kind,
            Self::InvalidConfig(_) | Self::Validation(_) => ErrorKind::InvalidConfig,
            Self::MissingRateTooHigh { .. }
            | Self::InsufficientData { .. }
            | Self::EmptyData
            | Self::Preprocessing(_) => ErrorKind::InvalidData,
            Self::ModelNotFound(_) | Self::ModelSerialize(_) | Self::ModelDeserialize(_) => {
                ErrorKind::Model
            }
            Self::Storage(_) => ErrorKind::Storage,
            Self::Detection(_) => ErrorKind::Detection,
            Self::Cancelled => ErrorKind::Cancelled,
            Self::QueryMemoryBusy => ErrorKind::QueryMemoryBusy,
            Self::BudgetExceeded(_) => ErrorKind::BudgetExceeded,
            Self::Upstream { status, .. } => ErrorKind::Upstream { status: *status },
            Self::Panic(_) => ErrorKind::Panic,
            Self::Other(_) => ErrorKind::Internal,
        }
    }
}

pub type Result<T> = std::result::Result<T, RsodError>;

/// Adapt a third-party result once, at the call site where its meaning is known.
/// Operation names may be shown to users. Use a static, non-sensitive description.
///
/// ```
/// use rsod_core::{ErrorKind, ExternalResultExt, ResultExt};
/// let parsed = "x".parse::<u64>()
///     .classify(ErrorKind::InvalidConfig, "Invalid interval")
///     .context("Plan query");
/// assert_eq!(parsed.unwrap_err().kind(), ErrorKind::InvalidConfig);
/// ```
pub trait ExternalResultExt<T> {
    fn classify(self, kind: ErrorKind, operation: &'static str) -> Result<T>;
}

impl<T, E: Error + Send + Sync + 'static> ExternalResultExt<T> for std::result::Result<T, E> {
    fn classify(self, kind: ErrorKind, operation: &'static str) -> Result<T> {
        self.map_err(|source| RsodError::external(kind, operation, source))
    }
}

/// Add a static operation name without changing the error classification.
pub trait ResultExt<T> {
    fn context(self, operation: &'static str) -> Result<T>;
}

impl<T> ResultExt<T> for Result<T> {
    fn context(self, operation: &'static str) -> Result<T> {
        self.map_err(|source| RsodError::Context {
            operation,
            source: Box::new(source),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_context_keeps_kind_and_original_cause() {
        let cause = serde_json::from_str::<bool>("[").unwrap_err();
        let err = Err::<(), _>(RsodError::from(cause))
            .context("parse parameters")
            .context("plan query")
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidConfig);
        assert!(err.to_string().starts_with("plan query: parse parameters:"));
        let mut root: &dyn Error = &err;
        while let Some(source) = root.source() {
            root = source;
        }
        assert!(root.is::<serde_json::Error>());
    }
}
