//! Opt-in strategies. Fit normalizers and distance summaries on training rows
//! only. No cross-request mutable alert state is kept here.
use crate::model::center_distances;
use crate::{FeatureVector, KmeansModel, KmeansOptions, FEATURE_WIDTH};
use rsod_core::{DetectionReadiness, RsodError};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Profile {
    Legacy,
    Balanced,
    Seasonal,
    Metric,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Scoring {
    Legacy,
    Percentile,
    Mad,
    Adaptive,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Vote {
    Unanimous,
    Majority,
    Quorum,
    Percentile,
    Weighted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct V2Options {
    pub profile: Profile,
    pub scoring: Scoring,
    pub vote: Vote,
    pub quorum_percent: u8,
    pub partial_ready: bool,
    pub noise_filter: bool,
    pub sparse_counts: bool,
    pub confirm_points: usize,
    pub window_points: usize,
    pub recovery_points: usize,
    pub smoothing: f64,
    pub cusum_limit: f64,
}
impl Default for V2Options {
    fn default() -> Self {
        Self {
            profile: Profile::Balanced,
            scoring: Scoring::Percentile,
            vote: Vote::Quorum,
            quorum_percent: 75,
            partial_ready: false,
            noise_filter: false,
            sparse_counts: false,
            confirm_points: 1,
            window_points: 1,
            recovery_points: 1,
            smoothing: 1.,
            cusum_limit: 0.,
        }
    }
}
impl V2Options {
    pub fn validate(&self) -> rsod_core::Result<()> {
        if !(1..=100).contains(&self.quorum_percent)
            || !(1..=4096).contains(&self.window_points)
            || !(1..=self.window_points).contains(&self.confirm_points)
            || !(1..=4096).contains(&self.recovery_points)
            || !self.cusum_limit.is_finite()
            || self.cusum_limit < 0.
            || (self.cusum_limit > 0. && self.profile == Profile::Legacy)
            || !(0. < self.smoothing && self.smoothing <= 1.)
        {
            return Err(RsodError::Validation(
                "Invalid V2 vote or temporal settings. CUSUM needs level features",
            ));
        }
        Ok(())
    }
}

pub fn readiness(active: usize, options: &KmeansOptions) -> (DetectionReadiness, bool) {
    use DetectionReadiness::*;
    let required = options.min_models_for_alert;
    if active >= required {
        return (Ready, true);
    }
    let Some(v2) = options.v2.as_ref() else {
        return (WarmingUp, false);
    };
    if active == 0 {
        (Unavailable, false)
    } else if active >= (required * 2).div_ceil(3) {
        (PartialReady, v2.partial_ready)
    } else if active >= required.div_ceil(3) {
        (Preliminary, false)
    } else {
        (WarmingUp, false)
    }
}

const RANKS: [f64; 9] = [0., 25., 50., 75., 90., 95., 98., 99., 100.];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    mean: FeatureVector,
    scale: FeatureVector,
    distances: [f64; 9],
    mad: f64,
    count: usize,
    coverage: f64,
}

fn distance(model: &KmeansModel, vector: &FeatureVector) -> f64 {
    let [a, b] = center_distances(vector, &model.centers);
    a.min(b)
}

impl Calibration {
    pub(crate) fn level(&self) -> (f64, f64) {
        (self.mean[0], self.scale[0])
    }

    pub fn normalize(vectors: &mut [FeatureVector], coverage: f64, profile: Profile) -> Self {
        let mut result = Self {
            mean: [0.; FEATURE_WIDTH],
            scale: [1.; FEATURE_WIDTH],
            distances: [0.; 9],
            mad: 0.,
            count: vectors.len(),
            coverage: coverage.min(1.),
        };
        if profile != Profile::Legacy {
            // Match f64::sum's identity even for a column of negative zeros.
            result.mean.fill(-0.);
            let n = vectors.len() as f64;
            for row in vectors.iter() {
                for (sum, x) in result.mean.iter_mut().zip(row) {
                    *sum += x;
                }
            }
            result.mean = result.mean.map(|x| x / n);
            let mut variance = [0.; FEATURE_WIDTH];
            for row in vectors.iter() {
                for j in 0..FEATURE_WIDTH {
                    variance[j] += (row[j] - result.mean[j]).powi(2);
                }
            }
            result.scale = variance.map(|v| (v / n).sqrt().max(1e-9));
            for row in vectors {
                *row = result.transform(row);
            }
        }
        result
    }

    fn transform(&self, v: &FeatureVector) -> FeatureVector {
        std::array::from_fn(|j| (v[j] - self.mean[j]) / self.scale[j])
    }

    pub fn fit(&mut self, model: &KmeansModel, vectors: &[FeatureVector]) {
        let mut d: Vec<_> = vectors.iter().map(|v| distance(model, v)).collect();
        d.sort_unstable_by(f64::total_cmp);
        self.distances = RANKS.map(|p| {
            let i = p * (d.len() - 1) as f64 / 100.;
            d[i.floor() as usize] * (1. - i.fract()) + d[i.ceil() as usize] * i.fract()
        });
        for x in &mut d {
            *x = (*x - self.distances[2]).abs();
        }
        // Only the two middle absolute deviations are needed for MAD.
        let len = d.len();
        let (left, upper, _) = d.select_nth_unstable_by(len / 2, f64::total_cmp);
        let lower = if len.is_multiple_of(2) {
            *left.iter().max_by(|a, b| a.total_cmp(b)).unwrap()
        } else {
            *upper
        };
        self.mad = (*upper + lower) * 0.5;
    }

    fn percentile(&self, d: f64) -> f64 {
        let i = self.distances.partition_point(|&v| v < d);
        if i == 0 {
            return 0.;
        }
        if i == RANKS.len() {
            return 100.;
        }
        let fraction = (d - self.distances[i - 1]) / (self.distances[i] - self.distances[i - 1]);
        RANKS[i - 1] + fraction * (RANKS[i] - RANKS[i - 1])
    }
    fn score(&self, model: &KmeansModel, raw: &FeatureVector, mode: Scoring) -> f64 {
        let x = self.transform(raw);
        if mode == Scoring::Legacy {
            return model.score(&x);
        }
        let d = distance(model, &x);
        // Tail percentiles are poorly resolved with fewer than 100 rows.
        if mode == Scoring::Mad || (mode == Scoring::Adaptive && self.count < 100) {
            let deviation = (d - self.distances[2]).max(0.);
            return (100. * deviation / (4. * 1.4826 * self.mad).max(1e-9)).min(100.);
        }
        self.percentile(d)
    }
}

pub fn aggregate(scores: &mut [(f64, f64)], options: &V2Options) -> f64 {
    scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let n = scores.len();
    let required = (n * options.quorum_percent as usize).div_ceil(100);
    match options.vote {
        Vote::Unanimous => scores[n - 1].0,
        Vote::Majority => scores[n / 2].0,
        Vote::Quorum => scores[required - 1].0,
        Vote::Percentile => {
            let pos = (n - 1) as f64 * f64::from(options.quorum_percent) / 100.;
            scores[pos.floor() as usize].0 * (1. - pos.fract())
                + scores[pos.ceil() as usize].0 * pos.fract()
        }
        Vote::Weighted => {
            let target =
                scores.iter().map(|x| x.1).sum::<f64>() * f64::from(options.quorum_percent) / 100.;
            let mut sum = 0.;
            for &(score, weight) in scores.iter() {
                sum += weight;
                if sum >= target {
                    return score;
                }
            }
            scores[n - 1].0
        }
    }
}

#[derive(Default)]
pub struct Decision {
    votes: Vec<(f64, f64)>,
    recent: VecDeque<bool>,
    hits: usize,
    quiet: usize,
    active: bool,
    smooth: Option<f64>,
    upward: f64,
    downward: f64,
}
impl Decision {
    pub fn evaluate(
        &mut self,
        models: &[KmeansModel],
        point: &FeatureVector,
        options: &V2Options,
        threshold: f64,
        corroborated: bool,
        sparse_score: Option<f64>,
    ) -> Option<(f64, bool)> {
        if models.is_empty() {
            return None;
        }
        self.votes.clear();
        for model in models {
            let c = model.calibration.as_deref()?;
            self.votes
                .push((c.score(model, point, options.scoring), c.coverage));
        }
        let mut raw = aggregate(&mut self.votes, options);
        if let Some(score) = sparse_score {
            raw = raw.max(score);
        }
        let score = self
            .smooth
            .map_or(raw, |prev| prev + (raw - prev) * options.smoothing);
        self.smooth = Some(score);
        let mut score = score;
        let mut supported = corroborated;
        if options.cusum_limit > 0. {
            // Two-sided CUSUM on standardized levels. Bound each contribution
            // so an isolated outlier cannot dominate an entire range.
            let z = models
                .iter()
                .filter_map(|m| m.calibration.as_ref())
                .map(|c| ((point[0] - c.mean[0]) / c.scale[0]).clamp(-3., 3.))
                .sum::<f64>()
                / models.len() as f64;
            self.upward = (self.upward + z - 0.5).clamp(0., options.cusum_limit);
            self.downward = (self.downward - z - 0.5).clamp(0., options.cusum_limit);
            let cumulative = 100. * (self.upward.max(self.downward) / options.cusum_limit);
            supported |= cumulative >= threshold;
            score = score.max(cumulative);
        }
        Some((
            score,
            self.confirm(supported && score >= threshold, options),
        ))
    }

    fn confirm(&mut self, hit: bool, options: &V2Options) -> bool {
        self.recent.push_back(hit);
        self.hits += usize::from(hit);
        if self.recent.len() > options.window_points && self.recent.pop_front() == Some(true) {
            self.hits -= 1;
        }
        if self.hits >= options.confirm_points {
            self.active = true;
            self.quiet = 0;
        } else if self.active {
            self.quiet += 1;
            if self.quiet >= options.recovery_points {
                self.active = false;
            }
        }
        self.active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn votes_preserve_inclusive_quorum_and_strict_majority() {
        let score = |vote, quorum_percent| {
            aggregate(
                &mut [(100., 1.), (99., 1.), (50., 0.9), (10., 0.9)],
                &V2Options {
                    vote,
                    quorum_percent,
                    ..Default::default()
                },
            )
        };
        assert_eq!(score(Vote::Unanimous, 75), 10.);
        assert_eq!(score(Vote::Majority, 50), 50.);
        assert_eq!(score(Vote::Quorum, 50), 99.);
        assert_eq!(score(Vote::Weighted, 51), 99.);
        assert_eq!(score(Vote::Percentile, 50), 74.5);
    }

    #[test]
    fn staged_readiness_requires_explicit_permission_and_never_promotes_empty_input() {
        use DetectionReadiness::*;
        let mut opt = KmeansOptions {
            v2: Some(Default::default()),
            ..Default::default()
        };
        assert_eq!(readiness(0, &opt), (Unavailable, false));
        assert_eq!(readiness(2, &opt), (WarmingUp, false));
        assert_eq!(readiness(6, &opt), (Preliminary, false));
        assert_eq!(readiness(12, &opt), (PartialReady, false));
        opt.v2.as_mut().unwrap().partial_ready = true;
        assert_eq!(readiness(12, &opt), (PartialReady, true));
        assert_eq!(readiness(18, &opt), (Ready, true));
    }

    #[test]
    fn confirmation_and_recovery_are_causal() {
        let opt = V2Options {
            confirm_points: 2,
            window_points: 3,
            recovery_points: 2,
            ..Default::default()
        };
        let mut decision = Decision::default();
        assert_eq!(
            [true, false, true, false, false, false].map(|hit| decision.confirm(hit, &opt)),
            [false, false, true, true, false, false]
        );
        assert!(V2Options {
            confirm_points: 3,
            window_points: 2,
            ..opt
        }
        .validate()
        .is_err());
    }

    #[test]
    fn cumulative_shift_confirms_gradual_departures_and_smoothing_is_causal() {
        let mut samples = vec![[0.; 6]; 10];
        let mut c = Calibration::normalize(&mut samples, 1., Profile::Balanced);
        c.scale = [1.; 6];
        c.distances = [0., 2., 3., 4., 5., 6., 7., 8., 9.];
        let mut model = KmeansModel::train(&samples, 0, 60, 42, 10).unwrap();
        model.calibration = Some(Box::new(c));
        let models = [model];
        let mut decision = Decision::default();
        let opt = V2Options {
            cusum_limit: 2.,
            smoothing: 0.5,
            ..Default::default()
        };
        let point = [1., 0., 0., 0., 0., 0.];
        for expected in [false, false, false, true] {
            assert_eq!(
                decision
                    .evaluate(&models, &point, &opt, 99., true, None)
                    .unwrap()
                    .1,
                expected
            );
        }
        assert!(
            !Decision::default()
                .evaluate(&models, &point, &opt, 99., true, None)
                .unwrap()
                .1
        );
    }

    #[test]
    fn row_wise_calibration_matches_column_sums_and_sorted_mad() {
        for len in [2, 3, 25, 72, 359, 360] {
            let mut rows: Vec<_> = (0..len)
                .map(|i| {
                    let x = (i % 27) as f64 / 3.;
                    [x, -x, x * x, 1., -0., (i % 5) as f64]
                })
                .collect();
            let means: FeatureVector =
                std::array::from_fn(|j| rows.iter().map(|r| r[j]).sum::<f64>() / len as f64);
            let scales: FeatureVector = std::array::from_fn(|j| {
                (rows.iter().map(|r| (r[j] - means[j]).powi(2)).sum::<f64>() / len as f64)
                    .sqrt()
                    .max(1e-9)
            });
            let mut c = Calibration::normalize(&mut rows, 1., Profile::Balanced);
            assert_eq!(c.mean.map(f64::to_bits), means.map(f64::to_bits));
            assert_eq!(c.scale, scales);
            let model = KmeansModel::train(&rows, 0, 60, 42, 10).unwrap();
            c.fit(&model, &rows);
            let mut deviations: Vec<_> = rows
                .iter()
                .map(|x| {
                    let [a, b] = model
                        .centers
                        .map(|center| crate::model::euclidean(x, &center));
                    assert_eq!(center_distances(x, &model.centers), [a, b]);
                    (a.min(b) - c.distances[2]).abs()
                })
                .collect();
            deviations.sort_unstable_by(f64::total_cmp);
            assert_eq!(
                c.mad,
                (deviations[len / 2] + deviations[(len - 1) / 2]) * 0.5
            );
        }
    }

    #[test]
    fn flat_training_is_stable_and_new_levels_score_high() {
        let mut vectors = vec![[3.; 6]; 100];
        let mut c = Calibration::normalize(&mut vectors, 1., Profile::Balanced);
        let model = KmeansModel::train(&vectors, 0, 60, 42, 10).unwrap();
        c.fit(&model, &vectors);
        for mode in [Scoring::Percentile, Scoring::Mad, Scoring::Adaptive] {
            assert_eq!(c.score(&model, &[3.; 6], mode), 0.);
            assert_eq!(c.score(&model, &[5.; 6], mode), 100.);
        }
    }

    #[test]
    fn seasonal_features_use_exact_prior_day_and_no_future_points() {
        let times: Vec<_> = (0..60).map(|i| i as f64 * 3600.).collect();
        let mut values: Vec<_> = (0..60).map(|i| i as f64).collect();
        let build = |v: &[f64]| {
            crate::features::profiled(&times, v, 3600000, Profile::Seasonal, None).unwrap()
        };
        let a = build(&values);
        assert!(a[..24].iter().all(Option::is_none));
        assert_eq!(a[24].as_ref().unwrap().values[5], 24.);
        values[42] += 50.;
        assert_eq!(&a[..42], &build(&values)[..42]);
        values[0] = f64::NAN;
        assert!(build(&values)[24].is_none());
    }
}
