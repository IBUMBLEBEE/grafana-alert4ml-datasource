//! Per-datasource storage. A handle owns its connections and never consults
//! mutable process-wide configuration. All operations are synchronous.
mod db;
mod model;

pub use model::Storage;
