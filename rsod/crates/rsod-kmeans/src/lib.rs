mod config;
mod engine;
mod ensemble;
mod features;
mod metric;
mod model;
mod noise;
mod sparse;
mod storage;
mod v2;
pub use v2::{Calibration, Profile, Scoring, V2Options, Vote};

pub use config::{KmeansOptions, FEATURE_CONTEXT_POINTS, FEATURE_WIDTH};
pub use engine::{force_link, parse_kmeans_hyper_params, KmeansEngine};
pub use ensemble::{EnsembleScore, KmeansEnsemble};
pub use features::{build_features, FeaturePoint, FeatureVector};
pub use model::KmeansModel;

/// Completed training runs and successfully reused models.
pub static MODEL_USAGE: std::sync::LazyLock<rsod_core::usage::ModelUsage> =
    std::sync::LazyLock::new(Default::default);

/// Window-level work, including partially reused ensembles.
pub static WINDOW_USAGE: std::sync::LazyLock<rsod_core::usage::ModelUsage> =
    std::sync::LazyLock::new(Default::default);
