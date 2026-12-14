use serde::{Deserialize, Serialize};

pub const FEATURE_WIDTH: usize = 6;
pub const FEATURE_CONTEXT_POINTS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct KmeansOptions {
    pub train_window_secs: i64,
    pub retrain_every_secs: i64,
    pub max_models: usize,
    pub min_models_for_alert: usize,
    pub anomaly_threshold: f64,
    pub min_train_vectors: usize,
    pub max_train_vectors: usize,
    pub max_iterations: usize,
    pub seed: u64,
    pub persist_model: bool,
    pub v2: Option<crate::V2Options>,
}

impl Default for KmeansOptions {
    fn default() -> Self {
        Self {
            train_window_secs: 6 * 60 * 60,
            retrain_every_secs: 3 * 60 * 60,
            max_models: 18,
            min_models_for_alert: 18,
            anomaly_threshold: 99.0,
            min_train_vectors: 120,
            max_train_vectors: 1440,
            max_iterations: 1000,
            seed: 0x4b4d_4541_4e53,
            persist_model: true,
            v2: None,
        }
    }
}

impl KmeansOptions {
    pub fn validate(&self) -> rsod_core::Result<()> {
        if let Some(v2) = &self.v2 {
            v2.validate()?;
        }
        if self.train_window_secs <= 0 || self.retrain_every_secs <= 0 {
            return Err(rsod_core::RsodError::Validation(
                "trainWindowSecs and retrainEverySecs must be > 0",
            ));
        }
        if self.max_models == 0 || self.min_models_for_alert == 0 {
            return Err(rsod_core::RsodError::Validation(
                "maxModels and minModelsForAlert must be > 0",
            ));
        }
        if self.checked_history_duration_ms().is_none() {
            return Err(rsod_core::RsodError::Validation(
                "K-means history duration exceeds millisecond range",
            ));
        }
        if self.min_models_for_alert > self.max_models {
            return Err(rsod_core::RsodError::Validation(
                "minModelsForAlert must be <= maxModels",
            ));
        }
        if !(0.0..=100.0).contains(&self.anomaly_threshold) {
            return Err(rsod_core::RsodError::Validation(
                "anomalyThreshold must be between 0 and 100",
            ));
        }
        if self.min_train_vectors < 2 || self.max_train_vectors < self.min_train_vectors {
            return Err(rsod_core::RsodError::Validation(
                "training vector limits are inconsistent",
            ));
        }
        if self.max_iterations == 0 {
            return Err(rsod_core::RsodError::Validation(
                "maxIterations must be > 0",
            ));
        }
        Ok(())
    }

    pub fn profile(&self) -> crate::Profile {
        self.v2
            .as_ref()
            .map_or(crate::Profile::Legacy, |v| v.profile)
    }

    fn checked_history_duration_ms(&self) -> Option<i64> {
        // Include one extra period for alignment to the retraining grid.
        let periods = i64::try_from(self.max_models).ok()?;
        self.retrain_every_secs
            .checked_mul(periods)?
            .checked_add(self.train_window_secs)?
            .checked_add(if self.profile() == crate::Profile::Seasonal {
                86400
            } else {
                0
            })?
            .checked_mul(1000)
    }

    pub fn history_duration_ms(&self, _interval_ms: i64) -> i64 {
        self.checked_history_duration_ms().unwrap_or(i64::MAX)
    }
}

#[test]
fn rejects_history_duration_overflow_before_training() {
    for options in [
        KmeansOptions {
            max_models: usize::MAX,
            ..Default::default()
        },
        KmeansOptions {
            train_window_secs: i64::MAX,
            ..Default::default()
        },
        KmeansOptions {
            retrain_every_secs: i64::MAX,
            ..Default::default()
        },
    ] {
        assert!(options.validate().is_err());
        assert_eq!(options.history_duration_ms(60000), i64::MAX);
    }
}
