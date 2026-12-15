//! Alert4ML Grafana datasource backend plugin.
//!
//! Entry point for the plugin process. Grafana launches the `gpx_alert4ml`
//! binary, which speaks gRPC via the `grafana-plugin-sdk`.

#[cfg(panic = "abort")]
compile_error!("rsod-backend requires panic=unwind for per-query panic isolation");

mod blocks;
mod client;
mod config;
mod contract;
mod detection_query_plan;
mod display_aggregation;
mod error;
mod frame_ops;
mod health;
mod history_cache;
mod instances;
mod intervals;
mod metrics;
mod pipeline;
mod plugin;
mod query_memory;
mod render;
mod tools;
mod uuid_util;
mod windows;

use plugin::PluginService;

#[grafana_plugin_sdk::main(services(data, diagnostics), init_subscriber = true)]
async fn plugin() -> PluginService {
    pipeline::assert_engines_registered();
    PluginService::new()
}
