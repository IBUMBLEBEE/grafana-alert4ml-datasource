//! Dynamics dispatches explicit timeStack queries and preserves saved hourly models.

use rsod_core::{
    DetectOutput, DetectRequest, DetectionMethod, Detector, ErrorKind, ExternalResultExt,
    InputKind, RsodError,
};
use serde::Deserialize;
use serde_json::Value;

use crate::dynamics::{dynamics_detect, BaselineConfig, Trend};
use crate::time_stack::TimeStack;

/// The absence of timeStack selects the original Dynamics defaults.
#[derive(Clone, Debug)]
pub struct DynamicsHyperParams {
    pub time_stack: Option<TimeStack>,
    pub trend: String,
    pub period_days: i64,
    pub std_dev_multiplier: f64,
    pub transition_minutes: u32,
}

impl Default for DynamicsHyperParams {
    fn default() -> Self {
        Self {
            time_stack: None,
            trend: "weekly".to_string(),
            period_days: 0,
            std_dev_multiplier: 2.0,
            transition_minutes: 15,
        }
    }
}

/// Parse and default the frontend dynamics `hyperParams` object.
pub fn parse_dynamics_hyper_params(value: &Value) -> rsod_core::Result<DynamicsHyperParams> {
    if value.is_null() {
        return Ok(DynamicsHyperParams::default());
    }
    #[derive(Deserialize)]
    struct Raw {
        #[serde(rename = "timeStack", default)]
        time_stack: Option<TimeStack>,
        #[serde(rename = "trend", default)]
        trend: Option<String>,
        #[serde(rename = "periodDays", default)]
        period_days: Option<i64>,
        #[serde(rename = "stdDevMultiplier", default)]
        std_dev_multiplier: Option<f64>,
        #[serde(rename = "transitionMinutes", default)]
        transition_minutes: Option<u32>,
    }
    let raw: Raw = serde_json::from_value(value.clone()).classify(
        ErrorKind::InvalidConfig,
        "failed to parse dynamics hyper params",
    )?;
    let mut p = DynamicsHyperParams {
        time_stack: raw.time_stack,
        ..Default::default()
    };
    if let Some(v) = raw.trend {
        p.trend = v;
    }
    if let Some(v) = raw.period_days {
        p.period_days = v;
    }
    if let Some(v) = raw.std_dev_multiplier {
        p.std_dev_multiplier = v;
    }
    if let Some(v) = raw.transition_minutes {
        p.transition_minutes = v;
    }
    Ok(p)
}

fn trend_from_str(s: &str) -> rsod_core::Result<Trend> {
    match s.to_lowercase().as_str() {
        "daily" => Ok(Trend::Daily),
        "weekly" => Ok(Trend::Weekly),
        "monthly" => Ok(Trend::Monthly),
        "none" => Ok(Trend::None),
        other => Err(RsodError::InvalidConfig(format!(
            "unknown trend: {}",
            other
        ))),
    }
}

#[derive(Debug)]
pub struct DynamicsEngine;

impl Detector for DynamicsEngine {
    fn name(&self) -> &'static str {
        "dynamics"
    }

    fn input_kind(&self) -> InputKind {
        InputKind::HistoryCurrent
    }

    fn default_history_duration_ms(&self) -> i64 {
        // Weekly trend needs ≥1 week of same-weekday samples; 7d matches the
        // funnel / frontend contract when `historyTimeRange` is unset.
        604_800_000
    }

    fn minimum_history_ms(&self, params: &Value) -> rsod_core::Result<i64> {
        parse_dynamics_hyper_params(params)?
            .time_stack
            .map_or(Ok(0), |s| s.lookback_ms())
    }

    fn detect(&self, req: &DetectRequest) -> rsod_core::Result<DetectOutput> {
        let hp = parse_dynamics_hyper_params(&req.hyper_params)?;
        if req.current.is_empty() {
            return Err(RsodError::Detection("frame has no rows".to_string()));
        }
        let result = if let Some(stack) = hp.time_stack {
            stack.detect(req, hp.std_dev_multiplier)?
        } else {
            let trend = trend_from_str(&hp.trend)?;
            let config = BaselineConfig {
                trend,
                period_days: if hp.period_days > 0 {
                    Some(hp.period_days as u32)
                } else {
                    None
                },
                std_dev_multiplier: hp.std_dev_multiplier,
                transition_minutes: hp.transition_minutes,
            };
            dynamics_detect(req.current, req.history, &config)?
        };
        Ok(DetectOutput {
            result,
            method: DetectionMethod::Baseline,
        })
    }
}

static DYNAMICS_ENGINE: DynamicsEngine = DynamicsEngine;

inventory::submit! {
    &DYNAMICS_ENGINE as &'static dyn Detector
}

/// Touch this crate's registration so the linker cannot drop `inventory::submit!`.
#[doc(hidden)]
pub fn force_link() {
    std::hint::black_box(&DYNAMICS_ENGINE as &dyn Detector);
}
