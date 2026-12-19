//! Forecaster engine: adapts [`crate::forecast`] to the pluggable [`Detector`]
//! interface, owning the frontend `hyperParams` and the training-key UUID
//! derivation.

use rsod_core::{
    derive_uuid, go_f32, go_opt_f32, go_opt_i64, parse_periods, DetectOutput, DetectRequest,
    DetectionMethod, Detector, ErrorKind, ExternalResultExt, InputKind,
};
use serde::Deserialize;
use serde_json::Value;

use crate::{forecast_impl, ForecasterOptions, IntervalMode};

/// Forecast hyper-parameters with Go-side defaults (frontend camelCase wire).
#[derive(Clone, Debug)]
pub struct ForecastHyperParams {
    pub model_name: String,
    pub periods: String,
    /// Legacy wire field; never read by the engine (the derived UUID is used).
    pub uuid: String,
    pub budget: f32,
    pub num_threads: usize,
    pub n_lags: usize,
    pub auto_lags: bool,
    pub std_dev_multiplier: f64,
    pub allow_negative_bounds: bool,
    pub coverage: f64,
    pub interval_mode: IntervalMode,
    pub tolerance_pct: f64,
    pub volatility_scaling: bool,
    pub confirm_points: usize,
    pub gap_warmup_points: usize,
    pub detect_shifts: bool,
    pub detect_freezes: bool,
    pub max_bin: u16,
    pub iteration_limit: Option<i64>,
    pub timeout: Option<i64>,
    pub stopping_rounds: Option<i64>,
    pub seed: Option<i64>,
    pub log_iterations: Option<i64>,
}

impl Default for ForecastHyperParams {
    fn default() -> Self {
        Self {
            model_name: "forecast".to_string(),
            periods: "24h,7d".to_string(),
            uuid: String::new(),
            budget: 1.0,
            num_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            n_lags: 5,
            auto_lags: false,
            std_dev_multiplier: 2.0,
            allow_negative_bounds: false,
            coverage: 0.95,
            interval_mode: IntervalMode::Standard,
            tolerance_pct: 0.,
            volatility_scaling: false,
            confirm_points: 1,
            gap_warmup_points: 0,
            detect_shifts: true,
            detect_freezes: true,
            max_bin: 255,
            iteration_limit: None,
            timeout: None,
            stopping_rounds: None,
            seed: None,
            log_iterations: None,
        }
    }
}

/// Parse and default the frontend forecast `hyperParams` object.
pub fn parse_forecast_hyper_params(value: &Value) -> rsod_core::Result<ForecastHyperParams> {
    if value.is_null() {
        return Ok(ForecastHyperParams::default());
    }
    #[derive(Deserialize)]
    struct Raw {
        #[serde(rename = "tolerancePct")]
        tolerance_pct: Option<f64>,
        #[serde(rename = "volatilityScaling")]
        volatility_scaling: Option<bool>,
        #[serde(rename = "confirmPoints")]
        confirm_points: Option<usize>,
        #[serde(rename = "gapWarmupPoints")]
        gap_warmup_points: Option<usize>,
        #[serde(rename = "model_name", default)]
        model_name: Option<String>,
        #[serde(rename = "periods", default)]
        periods: Option<String>,
        #[serde(rename = "uuid", default)]
        uuid: Option<String>,
        #[serde(rename = "budget", default)]
        budget: Option<f32>,
        #[serde(rename = "numThreads", default)]
        num_threads: Option<usize>,
        #[serde(rename = "nLags", default)]
        n_lags: Option<usize>,
        #[serde(rename = "autoLags", default)]
        auto_lags: Option<bool>,
        // Old editors saved lowercase nlags. Both spellings may coexist.
        #[serde(default)]
        nlags: Option<usize>,
        #[serde(default)]
        coverage: Option<f64>,
        #[serde(rename = "intervalMode", default)]
        interval_mode: Option<IntervalMode>,
        #[serde(rename = "detectPatterns", default)]
        detect_patterns: Option<bool>,
        #[serde(rename = "detectShifts", default)]
        detect_shifts: Option<bool>,
        #[serde(rename = "detectFreezes", default)]
        detect_freezes: Option<bool>,
        #[serde(rename = "stdDevMultiplier", default)]
        std_dev_multiplier: Option<f64>,
        #[serde(rename = "allowNegativeBounds", default)]
        allow_negative_bounds: Option<bool>,
        #[serde(rename = "calibrateIntervals", default)]
        calibrate_intervals: bool,
        #[serde(rename = "maxBin", default)]
        max_bin: Option<u16>,
        #[serde(rename = "iterationLimit", default)]
        iteration_limit: Option<i64>,
        #[serde(rename = "timeout", default)]
        timeout: Option<i64>,
        #[serde(rename = "stoppingRounds", default)]
        stopping_rounds: Option<i64>,
        #[serde(rename = "seed", default)]
        seed: Option<i64>,
        #[serde(rename = "logIterations", default)]
        log_iterations: Option<i64>,
    }
    let raw: Raw = serde_json::from_value(value.clone()).classify(
        ErrorKind::InvalidConfig,
        "failed to parse forecast hyper params",
    )?;
    let mut p = ForecastHyperParams::default();
    if let Some(v) = raw.model_name {
        p.model_name = v;
    }
    if let Some(v) = raw.periods {
        p.periods = v;
    }
    if let Some(v) = raw.uuid {
        p.uuid = v;
    }
    if let Some(v) = raw.budget {
        p.budget = v;
    }
    if let Some(v) = raw.num_threads {
        p.num_threads = v;
    }
    if let Some(v) = raw.n_lags.or(raw.nlags) {
        p.n_lags = v;
    }
    if let Some(v) = raw.auto_lags {
        p.auto_lags = v;
    }
    if let Some(v) = raw.std_dev_multiplier {
        p.std_dev_multiplier = v;
    }
    if let Some(v) = raw.allow_negative_bounds {
        p.allow_negative_bounds = v;
    }
    if let Some(v) = raw.max_bin {
        p.max_bin = v;
    }
    // Saved dashboards used one switch. Explicit per-pattern settings take precedence.
    let legacy = raw.detect_patterns.unwrap_or(true);
    p.detect_shifts = raw.detect_shifts.unwrap_or(legacy);
    p.detect_freezes = raw.detect_freezes.unwrap_or(legacy);
    p.interval_mode = raw.interval_mode.unwrap_or(if raw.calibrate_intervals {
        IntervalMode::Calibrated
    } else {
        IntervalMode::Standard
    });
    p.confirm_points = raw.confirm_points.unwrap_or(1);
    p.gap_warmup_points = raw.gap_warmup_points.unwrap_or(0);
    if !(1..=10).contains(&p.confirm_points) || p.gap_warmup_points > 64 {
        return Err(rsod_core::RsodError::Validation(
            "Forecast confirmPoints must be 1–10 and gapWarmupPoints must be 0–64",
        ));
    }
    if p.interval_mode == IntervalMode::Adaptive {
        p.tolerance_pct = raw.tolerance_pct.unwrap_or(0.);
        p.volatility_scaling = raw.volatility_scaling.unwrap_or(false);
        if !(0.0..=5.0).contains(&p.tolerance_pct) {
            return Err(rsod_core::RsodError::Validation(
                "Forecast tolerancePct must be between 0 and 5",
            ));
        }
    }
    if p.interval_mode == IntervalMode::Conformal {
        p.coverage = raw.coverage.unwrap_or(p.coverage);
        if !(0.80..=0.99).contains(&p.coverage) {
            return Err(rsod_core::RsodError::Validation(
                "Forecast coverage must be between 0.80 and 0.99",
            ));
        }
    }
    p.iteration_limit = raw.iteration_limit;
    p.timeout = raw.timeout;
    p.stopping_rounds = raw.stopping_rounds;
    p.seed = raw.seed;
    p.log_iterations = raw.log_iterations;
    Ok(p)
}

/// Mirror of the Go `ForecastTrainingKey` struct — field order and null
/// serialization of the optional fields are part of the byte contract.
#[derive(Debug)]
pub struct ForecastTrainingKey<'a> {
    pub periods: &'a [u64],
    pub budget: f32,
    pub num_threads: usize,
    pub max_bin: u16,
    pub iteration_limit: Option<i64>,
    pub timeout: Option<f32>,
    pub stopping_rounds: Option<i64>,
    pub seed: Option<u64>,
}

impl ForecastTrainingKey<'_> {
    /// Go `json.Marshal`-equivalent JSON string (used as the `DeriveUUID`
    /// extra payload).
    pub fn to_go_json(&self) -> String {
        let periods: Vec<String> = self.periods.iter().map(|p| p.to_string()).collect();
        format!(
            "{{\"periods\":[{}],\"budget\":{},\"num_threads\":{},\"max_bin\":{},\"iteration_limit\":{},\"timeout\":{},\"stopping_rounds\":{},\"seed\":{}}}",
            periods.join(","),
            go_f32(self.budget),
            self.num_threads,
            self.max_bin,
            go_opt_i64(self.iteration_limit),
            go_opt_f32(self.timeout),
            go_opt_i64(self.stopping_rounds),
            match self.seed {
                Some(v) => v.to_string(),
                None => "null".to_string(),
            },
        )
    }
}

#[derive(Debug)]
pub struct ForecastEngine;

impl Detector for ForecastEngine {
    fn name(&self) -> &'static str {
        "forecast"
    }

    fn input_kind(&self) -> InputKind {
        InputKind::HistoryCurrent
    }

    fn default_history_duration_ms(&self) -> i64 {
        604_800_000 // 7 days — same unset-history contract as funnel/dynamics
    }

    fn detect(&self, req: &DetectRequest) -> rsod_core::Result<DetectOutput> {
        let fp = parse_forecast_hyper_params(&req.hyper_params)?;
        let periods = parse_periods(&fp.periods, req.interval_ms)?;

        // Any change in training-affecting params yields a different UUID →
        // model retraining (Go's `DeriveUUID`).
        let training_key = ForecastTrainingKey {
            periods: &periods,
            budget: fp.budget,
            num_threads: fp.num_threads,
            max_bin: fp.max_bin,
            iteration_limit: fp.iteration_limit,
            timeout: fp.timeout.map(|v| v as f32),
            stopping_rounds: fp.stopping_rounds,
            seed: fp.seed.map(|v| v as u64),
        };
        let derived_uuid = derive_uuid(&req.uuid, &training_key.to_go_json())?;

        let options = ForecasterOptions {
            model_name: fp.model_name.clone(),
            periods: periods.iter().map(|&p| p as usize).collect(),
            uuid: derived_uuid,
            budget: Some(fp.budget),
            num_threads: Some(fp.num_threads),
            n_lags: Some(fp.n_lags),
            auto_lags: fp.auto_lags,
            std_dev_multiplier: Some(fp.std_dev_multiplier),
            allow_negative_bounds: if fp.allow_negative_bounds {
                Some(true)
            } else {
                None
            },
            max_bin: Some(fp.max_bin),
            iteration_limit: fp.iteration_limit.map(|v| v as usize),
            timeout: fp.timeout.map(|v| v as f32),
            stopping_rounds: fp.stopping_rounds.map(|v| v as usize),
            seed: fp.seed.map(|v| v as u64),
            log_iterations: fp.log_iterations.map(|v| v as usize),
        };

        let mut result = forecast_impl(
            req.current,
            req.history,
            &options,
            req.storage,
            crate::Policy {
                mode: fp.interval_mode,
                bands: crate::filters::BandOptions {
                    tolerance_pct: fp.tolerance_pct,
                    volatility_scaling: fp.volatility_scaling,
                },
                coverage: fp.coverage,
                patterns: crate::adaptive::PatternOptions {
                    shifts: fp.detect_shifts,
                    freezes: fp.detect_freezes,
                },
                step_ms: Some(req.interval_ms),
            },
        )?;
        crate::filters::confirm(
            &mut result,
            req.history,
            req.interval_ms,
            fp.confirm_points,
            fp.gap_warmup_points,
        );
        Ok(DetectOutput {
            result,
            method: DetectionMethod::Forecast,
        })
    }
}

static FORECAST_ENGINE: ForecastEngine = ForecastEngine;

inventory::submit! {
    &FORECAST_ENGINE as &'static dyn Detector
}

/// Touch this crate's registration so the linker cannot drop `inventory::submit!`.
#[doc(hidden)]
pub fn force_link() {
    std::hint::black_box(&FORECAST_ENGINE as &dyn Detector);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_switch_defaults_each_independent_setting() {
        use serde_json::json;
        for (params, shifts, freezes) in [
            (json!({}), true, true),
            (json!({"detectPatterns": false}), false, false),
            (
                json!({"detectPatterns": false, "detectFreezes": true}),
                false,
                true,
            ),
            (
                json!({"detectShifts": true, "detectFreezes": false}),
                true,
                false,
            ),
        ] {
            let p = parse_forecast_hyper_params(&params).unwrap();
            assert_eq!((p.detect_shifts, p.detect_freezes), (shifts, freezes));
        }
    }

    #[test]
    fn calibration_is_opt_in() {
        let saved = parse_forecast_hyper_params(&serde_json::json!({})).unwrap();
        assert!(!saved.auto_lags);
        assert!(
            parse_forecast_hyper_params(&serde_json::json!({"autoLags":true}))
                .unwrap()
                .auto_lags
        );
        assert_eq!(saved.interval_mode, IntervalMode::Standard);
        let enabled =
            parse_forecast_hyper_params(&serde_json::json!({"calibrateIntervals":true})).unwrap();
        assert_eq!(enabled.interval_mode, IntervalMode::Calibrated);
        let explicit = parse_forecast_hyper_params(
            &serde_json::json!({"intervalMode":"dynamic","calibrateIntervals":true}),
        )
        .unwrap();
        assert_eq!(explicit.interval_mode, IntervalMode::Dynamic);
        assert!(
            parse_forecast_hyper_params(&serde_json::json!({"intervalMode":"invalid"})).is_err()
        );
    }

    #[test]
    fn canonical_lags_override_saved_lowercase_field() {
        use serde_json::json;
        for (params, n) in [
            (json!({}), 5),
            (json!({"nlags":12}), 12),
            (json!({"nLags":0,"nlags":5}), 0),
            (json!({"nLags":12,"nlags":5}), 12),
        ] {
            assert_eq!(parse_forecast_hyper_params(&params).unwrap().n_lags, n);
        }
        assert!(parse_forecast_hyper_params(&json!({"nlags":-1})).is_err());
    }

    #[test]
    fn parse_accepts_integer_log_iterations() {
        let value = serde_json::json!({
            "allowNegativeBounds": false,
            "budget": 1,
            "logIterations": 0,
            "maxBin": 255,
            "model_name": "forecast_model",
            "nLags": 5,
            "numThreads": 1,
            "periods": "24h,7d",
            "seed": 0,
            "stdDevMultiplier": 2,
            "uuid": ""
        });
        let p = parse_forecast_hyper_params(&value).expect("forecast hyper params should parse");
        assert_eq!(p.log_iterations, Some(0));
        assert_eq!(p.seed, Some(0));
        assert_eq!(p.n_lags, 5);
        assert_eq!(p.periods, "24h,7d");
    }

    #[test]
    fn training_key_json_matches_go() {
        let key = ForecastTrainingKey {
            periods: &[24, 168],
            budget: 1.0,
            num_threads: 8,
            max_bin: 255,
            iteration_limit: None,
            timeout: None,
            stopping_rounds: None,
            seed: None,
        };
        assert_eq!(
            key.to_go_json(),
            "{\"periods\":[24,168],\"budget\":1,\"num_threads\":8,\"max_bin\":255,\"iteration_limit\":null,\"timeout\":null,\"stopping_rounds\":null,\"seed\":null}"
        );
    }
}
