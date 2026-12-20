//! Detect a sustained change in 24-hour windows using only completed observations.
//! A snapshot borrows the seven days immediately preceding the change.
use super::{Aggregate, LevelShift, TimeStack};
use rsod_core::{DetectRequest, Result, RsodError};

pub(super) const DAY: i64 = 86_400_000;
const STABLE: usize = 14;
const BASE_HOLD: usize = 14;
const RETURN_DAYS: usize = 3;
// Four weeks of incident history plus a full rolling window for recovery.
// A longer query history can supply additional confirmed days.
pub(super) const HISTORY: i64 = (STABLE + 28 + 7) as i64 * DAY;

impl TimeStack {
    pub(super) fn level_direction(&self, unit: i64) -> Option<LevelShift> {
        self.protect_level_shift.filter(|_| {
            unit == DAY
                && self.time_shift_start == 1
                && self.time_shift_end == 8
                && matches!(self.aggregate, Aggregate::Median)
                && self.history_guard.is_none()
        })
    }
}

pub(super) struct Snapshot {
    start: i64,
    values: Vec<f64>,
    step: i64,
    floor: f64,
    stable_level: bool,
    sign: f64,
    shift: f64,
    votes: std::collections::VecDeque<bool>,
    support: usize,
    renewed: bool,
    continuous: bool,
    two_day: bool,
    last: Option<i64>,
}

impl Snapshot {
    // The current observation can only affect subsequent intervals.
    pub(super) fn select(
        &self,
        t: i64,
        rolling: (f64, f64, f64),
        reference: (f64, f64, f64),
    ) -> Option<(f64, f64, f64)> {
        if self.last.and_then(|prev| prev.checked_add(self.step)) != Some(t)
            || self.votes.len() != self.window()
        {
            return None;
        }
        // The sparse path needs fresh, strong evidence. It cannot widen
        // the recovery band or re-arm after a long gap.
        if self.two_day {
            return (self.continuous
                && self.support * 5 >= self.window() * 4
                && self.votes.iter().rev().take(3).all(|&v| v))
            .then_some(reference);
        }
        // Beyond the original horizon a stale majority is insufficient.
        if self.continuous
            && 2 * self.support > self.window()
            && (!self.renewed || self.votes.iter().rev().take(3).any(|&x| x))
        {
            return Some(reference);
        }
        // On return, the rolling median can still represent the fault.
        // Only widen the return side. Never introduce an alarm during handoff.
        let (center, lo, hi) = rolling;
        let (prior, low, high) = reference;
        if !self.stable_level || self.sign * (center - prior) <= self.shift * 0.5 {
            return None;
        }
        Some(if self.sign > 0. {
            (prior, lo.min(low), hi)
        } else {
            (prior, lo, hi.max(high))
        })
    }

    fn window(&self) -> usize {
        (1 + 3_599_999 / self.step) as usize
    }

    pub(super) fn observe(&mut self, t: i64, x: f64, center: f64) {
        if self.last.and_then(|prev| prev.checked_add(self.step)) != Some(t) {
            if self.two_day
                && self.last.is_some_and(|last| {
                    t.saturating_sub(last).saturating_sub(self.step) >= 3_600_000
                })
            {
                self.continuous = false;
            }
            self.votes.clear();
            self.support = 0;
        }
        if !x.is_finite() {
            self.votes.clear();
            self.support = 0;
            return;
        }
        self.last = Some(t);
        if self.votes.len() == self.window() && self.votes.pop_front() == Some(true) {
            self.support -= 1;
        }
        let threshold = if self.two_day { 0.75 } else { 0.5 };
        let vote = self.sign * (x - center) > self.shift * threshold;
        self.votes.push_back(vote);
        self.support += usize::from(vote);
    }

    pub(super) fn bounds(
        &self,
        stack: &TimeStack,
        t: i64,
        multiplier: f64,
    ) -> Option<(f64, f64, f64)> {
        let phase = t.checked_sub(self.start)?.rem_euclid(DAY);
        if phase % self.step != 0 {
            return None;
        }
        let i = (phase / self.step) as usize;
        let n = (DAY / self.step) as usize;
        let mut samples = [0.; 7];
        let mut count = 0;
        for day in self.values.chunks_exact(n) {
            if day[i].is_finite() {
                samples[count] = day[i];
                count += 1;
            }
        }
        if count < 5 {
            return None;
        }
        let samples = &mut samples[..count];
        let center = stack.center(samples)?;
        // A stale reference needs extra margin for ordinary variation on return.
        let width = stack.width(samples, center, self.floor, multiplier);
        let (lo, hi) = (center - width, center + width);
        (lo.is_finite() && hi.is_finite()).then_some((center, lo, hi))
    }
}

// Gaps never count as supporting evidence or contribute zero-valued errors.
fn mean(xs: impl Iterator<Item = f64>, expected: usize) -> Option<(f64, usize)> {
    let mut count = 0;
    let mut sum = 0.;
    for x in xs.filter(|x| x.is_finite()) {
        sum += x;
        count += 1;
    }
    (count * 10 >= expected * 9 && sum.is_finite()).then(|| (sum / count as f64, count))
}

// The same gap must interrupt the sparse path both during live scoring
// and when rebuilding the snapshot on the next UTC day.
fn has_long_gap(values: &[f64], step: i64) -> bool {
    let mut missing = 0;
    for &x in values {
        if x.is_finite() {
            missing = 0;
        } else {
            missing += step;
            if missing >= 3_600_000 {
                return true;
            }
        }
    }
    false
}

fn sign(direction: LevelShift) -> f64 {
    match direction {
        LevelShift::High => 1.,
        LevelShift::Low => -1.,
    }
}

// Yesterday's largest jump in same-phase differences gives at most one
// additional check today. Never inspect today's samples to schedule it.
pub(super) struct Pending<'a> {
    pub(super) at: i64,
    times: &'a [i64],
    values: &'a [f64],
    direction: LevelShift,
}

impl<'a> Pending<'a> {
    pub(super) fn new(
        anchor: i64,
        times: &'a [i64],
        values: &'a [f64],
        step: i64,
        direction: LevelShift,
    ) -> Option<Self> {
        let n = (DAY / step) as usize;
        let end = times.partition_point(|&t| t < anchor);
        if n < 24 || end < STABLE * n || times[end - 1].checked_add(step)? < anchor {
            return None;
        }
        let start = end - n;
        if times[end - 1].checked_sub(times[start - n])? != 2 * DAY - step {
            return None;
        }
        let delta = |j: usize| sign(direction) * (values[j] - values[j - n]);
        let jump = |j: usize| delta(j) - delta(j - 1);
        let i = (start + 1..end).max_by(|&a, &b| jump(a).total_cmp(&jump(b)))?;
        if !jump(i).is_finite()
            || jump(i) <= 0.
            || (i..end).any(|j| !delta(j).is_finite() || delta(j) <= 0.)
        {
            return None;
        }
        let at = times[i].checked_add(DAY)?;
        let begin = at.checked_sub((STABLE + 1) as i64 * DAY)?;
        let first = times[..end].partition_point(|&t| t < begin);
        Some(Self {
            at,
            times: &times[first..end],
            values: &values[first..end],
            direction,
        })
    }

    pub(super) fn confirm(
        &self,
        stack: &TimeStack,
        multiplier: f64,
        req: &DetectRequest<'_>,
        times: &[i64],
        values: &[f64],
    ) -> Result<Option<Snapshot>> {
        let step = req.interval_ms;
        let n = (DAY / step) as usize;
        // Only fast-track a complete, gap-free day with unanimous direction.
        // The usual 14-day stability and magnitude tests still apply.
        if self.times.len() + times.len() != (STABLE + 1) * n
            || self.times.len() < n
            || times.len() >= n
        {
            return Ok(None);
        }
        let start = self.times.len() - n;
        for (j, &t) in times.iter().enumerate() {
            let d = sign(self.direction) * (values[j] - self.values[start + j]);
            if t.checked_sub(self.times[start + j]) != Some(DAY) || !d.is_finite() || d <= 0. {
                return Ok(None);
            }
        }
        fit(
            stack,
            multiplier,
            req,
            self.at - self.at.rem_euclid(step),
            &[self.times, times].concat(),
            &[self.values, values].concat(),
            self.direction,
        )
    }
}

pub(super) fn fit(
    stack: &TimeStack,
    multiplier: f64,
    req: &DetectRequest<'_>,
    anchor: i64,
    times: &[i64],
    values: &[f64],
    direction: LevelShift,
) -> Result<Option<Snapshot>> {
    let step = req.interval_ms;
    let n = (DAY / step) as usize;
    let end = times.partition_point(|&t| t < anchor);
    if n < 24 || end < (STABLE + 1) * n * 9 / 10 {
        return Ok(None);
    }
    // Preserve missing slots. Reject phase drift on exact timestamps, and
    // let UTC alignment (when requested) handle jitter before this step.
    // Bound even a sparse or malformed grid by the upstream raw point budget.
    let span = anchor.saturating_sub(times[0]);
    let days = (1 + (span - 1) / DAY) as usize;
    let days = days.min(1_000_000 / n);
    if days <= STABLE {
        return Ok(None);
    }
    let Some(begin) = anchor.checked_sub(days as i64 * DAY) else {
        return Ok(None);
    };
    let first_row = times[..end].partition_point(|&t| t < begin);
    let offset = times[end - 1].rem_euclid(step);
    let mut x = vec![f64::NAN; days * n];
    for i in first_row..end {
        if i % 4096 == 0 && req.is_cancelled() {
            return Err(RsodError::Cancelled);
        }
        if times[i].rem_euclid(step) != offset {
            return Ok(None);
        }
        x[((times[i] - begin) / step) as usize] = values[i];
    }
    // Find the strongest 24h step in each day of candidate start times.
    // Sliding over one sample at a time also finds starts away from midnight.
    // A return from a long fault can look like a fresh opposite shift.
    // Never protect the opposite direction, even after the hold expires.
    let sign = sign(direction);
    let delta = |i: usize| sign * (x[i] - x[i - n]);
    let vote = |i| {
        let d: f64 = delta(i);
        if d.is_finite() {
            d
        } else {
            0.
        }
    };
    let first = STABLE * n;
    let mut total: f64 = (first..first + n).map(vote).sum();
    let mut peaks = vec![(0usize, 0.0_f64); days - STABLE];
    for i in first..=x.len() - n {
        if i % 4096 == 0 && req.is_cancelled() {
            return Err(RsodError::Cancelled);
        }
        if i > first {
            total += vote(i + n - 1) - vote(i - 1);
        }
        let peak = &mut peaks[(i - first) / n];
        if total > peak.1 {
            *peak = (i, total);
        }
    }
    // Prefer the original 14-day search in its original order. Older
    // candidates may extend an episode but cannot displace a recent one.
    let split = peaks.len().saturating_sub(BASE_HOLD);
    let (older, recent) = peaks.split_at(split);
    // Evaluate each peak once. Keep the first two-day candidate only
    // as a fallback if no candidate meets the original pair coverage.
    let mut fallback = None;
    'candidates: for &(i, sum) in recent.iter().chain(older.iter().rev()) {
        if i == 0 || !sum.is_finite() {
            continue;
        }
        let Some((shift, mut pairs)) = mean((i..i + n).map(delta), n) else {
            continue;
        };
        if shift <= 0. {
            continue;
        }
        let support = (i..i + n).filter(|&j| vote(j) > 0.5 * shift).count();
        if support * 10 < 9 * n {
            continue;
        }
        // A previous large step disqualifies the snapshot. In particular,
        // returning from a nine-day incident cannot start a reverse hold.
        let mut noise = 0.0_f64;
        for day in 1..STABLE {
            if req.is_cancelled() {
                return Err(RsodError::Cancelled);
            }
            let a = i - day * n;
            let Some((mse, count)) = mean((a..a + n).map(|j| delta(j).powi(2)), n) else {
                continue 'candidates;
            };
            pairs = pairs.min(count);
            noise = noise.max(mse.sqrt());
        }
        if shift > 3.5 * noise {
            let prior = &x[i - STABLE * n..i];
            // At 95% sample coverage per day, non-overlapping holes
            // can leave only 90% usable day-over-day pairs.
            let two_day = pairs * 20 < n * 19;
            if two_day {
                if fallback.is_some() || i + 2 * n > x.len() {
                    continue;
                }
                // Use the last pre-change day for both comparisons.
                // Missing slots count against both 90% votes.
                let confirmed = (i..i + n)
                    .filter(|&j| {
                        let d = sign * (x[j + n] - x[j - n]);
                        d.is_finite() && d > 0.5 * shift
                    })
                    .count();
                if confirmed * 10 < 9 * n {
                    continue;
                }
            }
            let mut observed = 0;
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for day in prior.chunks_exact(n) {
                let Some((avg, count)) = mean(day.iter().copied(), n) else {
                    continue 'candidates;
                };
                observed += count;
                min = min.min(avg);
                max = max.max(avg);
            }
            if observed * 20 < prior.len() * 19 {
                continue;
            }
            // A day without sustained support rules out re-activation.
            // The stable return band may still cover the median's lag.
            let elapsed = (x.len() - i) / n;
            let renewed = x.len() - i > BASE_HOLD * n;
            let stable_level = max - min <= 0.5 * noise;
            // For the recovery and renewal paths, reject a partial peak
            // just across midnight. Preserve the existing short-horizon
            // fit for variable levels that cannot use either extension.
            if (stable_level || renewed || two_day)
                && ((i + n < x.len() && vote(i + n) > vote(i))
                    || (i > first && vote(i - 1) > vote(i + n - 1)))
            {
                continue;
            }
            let mut continuous = true;
            let previous = &x[i - n..i];
            for (index, day) in x[i..].chunks_exact(n).enumerate() {
                if req.is_cancelled() {
                    return Err(RsodError::Cancelled);
                }
                let supported = day
                    .iter()
                    .zip(previous)
                    .filter(|&(a, b)| {
                        a.is_finite() && b.is_finite() && sign * (a - b) > shift * 0.5
                    })
                    .count();
                if supported * 5 < n * 4 {
                    if renewed && index + RETURN_DAYS < elapsed {
                        continue 'candidates;
                    }
                    continuous = false;
                    break;
                }
            }
            if two_day && (!continuous || has_long_gap(&x[i - STABLE * n..], step)) {
                continue;
            }
            let mut snapshot = Snapshot {
                sign,
                shift,
                stable_level,
                votes: Default::default(),
                support: 0,
                renewed,
                continuous,
                two_day,
                last: None,
                start: begin + offset + (i - 7 * n) as i64 * step,
                values: x[i - 7 * n..i].to_vec(),
                step,
                floor: (1.75 * noise).max(0.25 * shift),
            };
            for j in end.saturating_sub(snapshot.window())..end {
                if let Some((center, _, _)) = snapshot.bounds(stack, times[j], multiplier) {
                    snapshot.observe(times[j], values[j], center);
                }
            }
            if !two_day {
                return Ok(Some(snapshot));
            }
            fallback = Some(snapshot);
        }
    }
    Ok(fallback)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(sign: f64) -> Snapshot {
        Snapshot {
            start: 0,
            step: 300_000,
            sign,
            shift: 12.,
            floor: 3.,
            values: vec![],
            stable_level: true,
            renewed: true,
            continuous: true,
            two_day: false,
            votes: Default::default(),
            support: 0,
            last: None,
        }
    }

    #[test]
    fn renewed_snapshot_needs_fresh_votes_after_a_gap() {
        let mut snapshot = snapshot(1.);
        let step = snapshot.step;
        let reference = (10., 4., 16.);
        let raw = (22., 21., 23.);
        snapshot.stable_level = false;
        for i in 0..12 {
            snapshot.observe(i * step, 22., 10.);
        }
        assert_eq!(snapshot.select(12 * step, raw, reference), Some(reference));
        assert_eq!(snapshot.select(13 * step, raw, reference), None);
        for i in 13..25 {
            snapshot.observe(i * step, if i < 22 { 22. } else { 10. }, 10.);
        }
        assert_eq!(snapshot.support, 9);
        assert_eq!(snapshot.select(25 * step, raw, reference), None);
        snapshot.observe(25 * step, 22., 10.);
        assert_eq!(snapshot.select(26 * step, raw, reference), Some(reference));
    }

    #[test]
    fn two_day_confirmation_needs_fresh_strong_votes_and_stops_after_an_hour_gap() {
        let mut model = snapshot(1.);
        model.two_day = true;
        let step = model.step;
        let raw = (22., 21., 23.);
        let prior = (10., 4., 16.);
        for i in 0..12 {
            model.observe(i * step, if i == 11 { 18. } else { 22. }, 10.);
        }
        assert_eq!(model.select(12 * step, raw, prior), None);
        for i in 12..15 {
            model.observe(i * step, 22., 10.);
        }
        assert_eq!(model.select(15 * step, raw, prior), Some(prior));
        for i in 27..39 {
            model.observe(i * step, 22., 10.);
        }
        assert_eq!(model.select(39 * step, raw, prior), None);
        assert!(!has_long_gap(&[f64::NAN; 11], step));
        assert!(has_long_gap(&[f64::NAN; 12], step));
    }

    #[test]
    fn recovery_widens_only_the_opposite_side_while_the_median_is_displaced() {
        for sign in [1., -1.] {
            let mut snapshot = snapshot(sign);
            let step = snapshot.step;
            let reference = (10., 4., 16.);
            let center = 10. + 12. * sign;
            let raw = (center, center - 1., center + 1.);
            for i in 0..12 {
                snapshot.observe(i * step, 10., 10.);
            }
            let expected = if sign > 0. {
                (10., 4., 23.)
            } else {
                (10., -3., 16.)
            };
            assert_eq!(snapshot.select(12 * step, raw, reference), Some(expected));
            assert_eq!(snapshot.select(12 * step, (11., 9., 13.), reference), None);
            snapshot.stable_level = false;
            assert_eq!(snapshot.select(12 * step, raw, reference), None);
        }
    }
}
