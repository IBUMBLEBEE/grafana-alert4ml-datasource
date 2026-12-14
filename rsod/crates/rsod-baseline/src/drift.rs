//! Estimate level drift from past UTC days with all hours represented.
//! Equal hour and day weights limit bias from sampling density and weekends.
use std::collections::VecDeque;
const HOUR: i64 = 3_600_000;

#[derive(Default, Clone, Copy)]
struct Hour {
    sum: f64,
    normalized: f64,
    count: usize,
}

#[derive(Default, Clone, Copy)]
struct Offset {
    level: f64,
    sigma: f64,
}

impl Offset {
    fn apply(self, sd: f64) -> f64 {
        // A common shift larger than the typical within-hour noise
        // supports an additive correction. For smaller shifts, cap the
        // correction in quiet hours by the standardized residual.
        if self.sigma.abs() >= 1. {
            return self.level;
        }
        let limit = self.sigma.abs() * sd;
        self.level.clamp(-limit, limit)
    }
}

#[derive(Default)]
pub(super) struct Drift {
    day: Option<i64>,
    hours: [Hour; 24],
    recent: VecDeque<[Hour; 24]>,
    previous_week: VecDeque<Offset>,
    offset: Offset,
}

impl Drift {
    pub(super) fn adjust(&mut self, time: i64, observed: f64, baseline: f64, std: f64) -> f64 {
        let hour = time.div_euclid(HOUR);
        let day = hour.div_euclid(24);
        if self.day != Some(day) {
            if self.day == Some(day - 1) && self.hours.iter().all(|h| h.count > 0) {
                self.finish_day();
            } else {
                *self = Self::default();
            }
            self.hours = Default::default();
            self.day = Some(day);
        }
        if !std.is_finite() || std <= 0. {
            return baseline;
        }
        let offset = self.offset.apply(std);
        if observed.is_finite() && baseline.is_finite() {
            let slot = &mut self.hours[hour.rem_euclid(24) as usize];
            let residual = observed - baseline;
            // Extreme observations should not train the profile on an incident.
            let clipped = if (residual - offset).abs() > 3. * std {
                offset
            } else {
                residual
            };
            slot.sum += clipped;
            slot.normalized += clipped / std;
            slot.count += 1;
        }
        baseline + offset
    }

    fn finish_day(&mut self) {
        self.recent.push_back(self.hours);
        if self.recent.len() < 7 {
            return;
        }
        let candidate = Offset {
            level: self.weekly_bias(|h| h.sum),
            sigma: self.weekly_bias(|h| h.normalized),
        };
        self.recent.pop_front();
        self.previous_week.push_back(candidate);
        // Both independent weeks must agree on the direction.
        if self.previous_week.len() > 7 {
            let last = self.previous_week.pop_front().unwrap();
            self.offset = if last.level * candidate.level > 0.
                && last.sigma * candidate.sigma > 0.
                && candidate.sigma * candidate.level > 0.
            {
                candidate
            } else {
                Offset::default()
            };
        }
    }

    fn weekly_bias(&self, select: fn(&Hour) -> f64) -> f64 {
        let mut offsets: [f64; 24] = std::array::from_fn(|hour| {
            self.recent
                .iter()
                .map(|day| select(&day[hour]) / day[hour].count as f64)
                .sum::<f64>()
                / 7.
        });
        // Require agreement across at least three quarters of the day.
        offsets.sort_unstable_by(f64::total_cmp);
        if offsets[6] > 0. || offsets[17] < 0. {
            (offsets[11] + offsets[12]) / 2.
        } else {
            0.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_requires_two_complete_weeks_and_resets_after_a_gap() {
        let mut drift = Drift::default();
        for h in 0..14 * 24 {
            assert_eq!(drift.adjust(h * HOUR, 102., 100., 2.), 100.);
        }
        // The current spike cannot affect its own prediction.
        assert_eq!(drift.adjust(14 * 24 * HOUR, 1e6, 100., 2.), 102.);
        assert_eq!(drift.adjust(15 * 24 * HOUR, 102., 100., 2.), 100.);
    }

    #[test]
    fn isolated_hours_and_extreme_shifts_do_not_recenter_the_profile() {
        let mut drift = Drift::default();
        for h in 0..21 * 24 {
            let value = if h % 24 < 6 { 101. } else { 500. };
            assert_eq!(drift.adjust(h * HOUR, value, 100., 1.), 100.);
        }
    }
}
