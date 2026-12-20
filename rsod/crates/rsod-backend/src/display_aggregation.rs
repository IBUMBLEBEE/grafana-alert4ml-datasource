use rsod_core::DetectionResult;

fn validate(input: &DetectionResult, display_interval_ms: i64) -> rsod_core::Result<()> {
    if display_interval_ms <= 0 {
        return Err(rsod_core::RsodError::Validation(
            "display interval must be > 0",
        ));
    }
    let n = input.timestamps.len();
    if input.values.len() != n
        || input.lower_bound.as_ref().is_some_and(|v| v.len() != n)
        || input.upper_bound.as_ref().is_some_and(|v| v.len() != n)
        || input.anomalies.len() != n
        || input.observed_values.len() != n
        || input.scores.as_ref().is_some_and(|v| v.len() != n)
        || input.validity.as_ref().is_some_and(|v| v.len() != n)
    {
        return Err(rsod_core::RsodError::Detection(
            "detection vectors are not aligned".into(),
        ));
    }
    Ok(())
}

/// Keep one original row per nonempty display bucket. The greatest breach
/// wins, then a valid decision nearest the midpoint, then a finite observation.
/// Ties retain the earlier row. Never synthesize a decision across gaps.
pub fn sample_time_stack(
    mut input: DetectionResult,
    step: i64,
) -> rsod_core::Result<DetectionResult> {
    validate(&input, step)?;
    let rank = |i: usize| {
        let x = input.observed_values[i];
        let valid = input.validity.as_ref().is_none_or(|v| v[i]);
        if valid && input.anomalies[i] > 0.0 {
            let high = input.upper_bound.as_ref().map_or(0., |hi| x - hi[i]);
            let low = input.lower_bound.as_ref().map_or(0., |lo| lo[i] - x);
            return (3, high.max(low));
        }
        let priority = if valid { 2 } else { u8::from(x.is_finite()) };
        let distance = input.timestamps[i].rem_euclid(step).abs_diff(step / 2);
        (priority, -(distance as f64))
    };
    let mut rows = Vec::new();
    let mut start = 0;
    while start < input.timestamps.len() {
        let bucket = input.timestamps[start].div_euclid(step);
        let mut best = start;
        let mut end = start + 1;
        while end < input.timestamps.len() && input.timestamps[end].div_euclid(step) == bucket {
            if rank(end) > rank(best) {
                best = end;
            }
            end += 1;
        }
        rows.push(best);
        start = end;
    }
    fn select<T: Copy>(column: &mut Vec<T>, rows: &[usize]) {
        for (dst, &src) in rows.iter().enumerate() {
            column[dst] = column[src];
        }
        column.truncate(rows.len());
    }
    select(&mut input.timestamps, &rows);
    select(&mut input.observed_values, &rows);
    select(&mut input.values, &rows);
    select(&mut input.anomalies, &rows);
    if let Some(validity) = &mut input.validity {
        select(validity, &rows);
    }
    for column in [
        &mut input.lower_bound,
        &mut input.upper_bound,
        &mut input.scores,
    ]
    .into_iter()
    .flatten()
    {
        select(column, &rows);
    }
    Ok(input)
}

/// Aggregate fixed-resolution detector output for panel display. This function
/// is never used for AlertSignal and its output must never feed training.
pub fn aggregate_detection_for_display(
    input: &DetectionResult,
    display_interval_ms: i64,
) -> rsod_core::Result<DetectionResult> {
    validate(input, display_interval_ms)?;
    let n = input.timestamps.len();
    if n == 0 {
        return Ok(input.clone());
    }

    let validity = input.validity.as_deref();
    let scores = input.scores.as_deref();
    let mut timestamps = Vec::new();
    let mut values = Vec::new();
    let mut observed_values = Vec::new();
    let mut anomalies = Vec::new();
    let mut out_scores = Vec::new();
    let mut out_validity = Vec::new();

    let mut lower = input.lower_bound.as_ref().map(|_| Vec::new());
    let mut upper = input.upper_bound.as_ref().map(|_| Vec::new());
    let mut start = 0usize;
    while start < n {
        let bucket = input.timestamps[start].div_euclid(display_interval_ms);
        let mut end = start + 1;
        while end < n && input.timestamps[end].div_euclid(display_interval_ms) == bucket {
            end += 1;
        }

        let mut valid_count = 0usize;
        let mut sum = 0.0;
        let mut value_count = 0usize;
        let mut any_invalid = false;
        let mut any_anomaly = false;
        let mut max_score = f64::NAN;
        let mut selected = start;
        let mut representative = f64::NAN;
        let mut representative_score = f64::NEG_INFINITY;
        let mut representative_timestamp = bucket * display_interval_ms;
        for index in start..end {
            let observed = input.observed_values[index];
            if observed.is_finite() {
                sum += observed;
                value_count += 1;
            }
            let score = scores.map(|v| v[index]).unwrap_or(f64::NAN);
            if score.is_finite() && (!max_score.is_finite() || score > max_score) {
                max_score = score;
            }
            let valid = validity.map(|v| v[index]).unwrap_or(true);
            if !valid {
                any_invalid = true;
                continue;
            }
            valid_count += 1;
            if input.anomalies[index] > 0.0 {
                any_anomaly = true;
                let comparable_score = if score.is_finite() {
                    score
                } else {
                    f64::NEG_INFINITY
                };
                if !representative.is_finite() || comparable_score > representative_score {
                    selected = index;
                    representative = observed;
                    representative_score = comparable_score;
                    representative_timestamp = input.timestamps[index];
                }
            }
        }
        let bucket_valid = valid_count > 0 && (any_anomaly || !any_invalid);
        timestamps.push(if any_anomaly {
            representative_timestamp
        } else {
            bucket * display_interval_ms
        });
        // The clustering line and its marker share the same observation.
        // Only buckets without anomalies use the mean.
        let displayed_observation = if any_anomaly {
            representative
        } else if value_count > 0 {
            sum / value_count as f64
        } else {
            f64::NAN
        };
        // For fitted detectors use the same row for an anomaly and its
        // bounds. In ordinary buckets average each numerical column.
        let summarize = |column: &[f64]| {
            if any_anomaly {
                return column[selected];
            }
            let mut total = 0.;
            let mut count = 0;
            for &v in &column[start..end] {
                if v.is_finite() {
                    total += v;
                    count += 1;
                }
            }
            total / count as f64
        };
        if let (Some(dst), Some(src)) = (&mut lower, &input.lower_bound) {
            dst.push(summarize(src));
        }
        if let (Some(dst), Some(src)) = (&mut upper, &input.upper_bound) {
            dst.push(summarize(src));
        }
        values.push(if lower.is_some() || upper.is_some() {
            summarize(&input.values)
        } else {
            displayed_observation
        });
        observed_values.push(displayed_observation);
        anomalies.push(if bucket_valid && any_anomaly {
            1.0
        } else {
            0.0
        });
        out_scores.push(max_score);
        out_validity.push(bucket_valid);
        start = end;
    }

    Ok(DetectionResult {
        timestamps,
        values,
        observed_values,
        anomalies,
        scores: Some(out_scores),
        validity: Some(out_validity),
        diagnostics: input.diagnostics.clone(),
        upper_bound: upper,
        lower_bound: lower,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_keeps_real_rows_on_partial_edges_and_the_largest_breach_on_either_side() {
        let mut input = DetectionResult::from_bounds(
            vec![371, 491, 510, 701, 802, 1099, 1300, 1400, 1510],
            vec![1., 2., 14., -13., 19., 31., -8., 5., 6.],
            vec![1., 2., 3., 4., 5., 6., 7., 8., 9.],
            vec![-1.; 9],
            vec![20., 20., 10., 10., 7., 10., 10., 10., 10.],
            "",
        )
        .unwrap();
        input.scores = Some((0..9).map(f64::from).collect());
        let out = sample_time_stack(input, 500).unwrap();
        assert_eq!(out.timestamps, [371, 701, 1099, 1510]);
        assert_eq!(out.observed_values, [1., -13., 31., 6.]);
        assert_eq!(out.values, [1., 4., 6., 9.]);
        assert_eq!(out.upper_bound.unwrap(), [20., 10., 10., 10.]);
        assert_eq!(out.anomalies, [0., 1., 1., 0.]);
        assert_eq!(out.scores.unwrap(), [0., 3., 5., 8.]);
    }

    #[test]
    fn stack_never_combines_missing_observations_with_unrelated_bounds() {
        let input = DetectionResult::from_bounds(
            vec![0, 100, 200, 300, 400, 500],
            vec![1., f64::NAN, 3., 4., 5., 6.],
            vec![1., 2., 3., 4., 5., 6.],
            vec![0.; 6],
            vec![10., 10., 10., f64::NAN, 10., f64::NAN],
            "",
        )
        .unwrap();
        let out = sample_time_stack(input, 200).unwrap();
        assert_eq!(out.timestamps, [0, 200, 400]);
        let out = sample_time_stack(
            DetectionResult::from_bounds(
                vec![10, 100],
                vec![1., f64::NAN],
                vec![1., 2.],
                vec![0., 0.],
                vec![f64::NAN, 10.],
                "",
            )
            .unwrap(),
            200,
        )
        .unwrap();
        assert_eq!(out.timestamps, [10]);
        assert_eq!(out.validity.unwrap(), [false]);
        assert!(out.upper_bound.unwrap()[0].is_nan());
    }

    #[test]
    fn five_minute_bucket_preserves_one_minute_anomaly() {
        let input = DetectionResult {
            timestamps: (0..5).map(|i| i * 60_000).collect(),
            values: vec![10.0, 11.0, 12.0, 13.0, 14.0],
            observed_values: vec![10.0, 11.0, 99.0, 13.0, 14.0],
            anomalies: vec![0.0, 0.0, 1.0, 0.0, 0.0],
            scores: Some(vec![1.0, 2.0, 100.0, 3.0, 4.0]),
            validity: Some(vec![true; 5]),
            diagnostics: None,
            upper_bound: None,
            lower_bound: None,
        };
        let output = aggregate_detection_for_display(&input, 300_000).unwrap();
        assert_eq!(output.anomalies, vec![1.0]);
        assert_eq!(output.values, vec![99.0]);
        assert_eq!(output.observed_values, vec![99.0]);
        assert_eq!(output.scores, Some(vec![100.0]));
        assert_eq!(output.validity, Some(vec![true]));
        assert_eq!(output.timestamps, vec![120_000]);
    }

    #[test]
    fn clustering_line_follows_highest_scoring_anomaly_and_averages_normal_buckets() {
        let observations = vec![10., 16., 10., 40., 1., 12.];
        let input = DetectionResult {
            timestamps: (0..6).map(|i| i * 60_000).collect(),
            values: observations.clone(),
            observed_values: observations,
            anomalies: vec![0., 0., 0., 1., 1., 0.],
            scores: Some(vec![2., 5., 2., 91., 98., 3.]),
            validity: Some(vec![true; 6]),
            diagnostics: None,
            lower_bound: None,
            upper_bound: None,
        };
        let output = aggregate_detection_for_display(&input, 180_000).unwrap();
        assert_eq!(output.timestamps, [0, 240_000]);
        assert_eq!(output.anomalies, [0., 1.]);
        assert_eq!(output.values, [12., 1.]);
        assert_eq!(output.values, output.observed_values);
    }

    #[test]
    fn a_partial_invalid_normal_bucket_is_not_reported_normal() {
        let input = DetectionResult {
            timestamps: vec![0, 60_000],
            values: vec![1.0, 1.0],
            observed_values: vec![1.0, 1.0],
            anomalies: vec![0.0, 0.0],
            scores: Some(vec![1.0, f64::NAN]),
            validity: Some(vec![true, false]),
            diagnostics: None,
            upper_bound: None,
            lower_bound: None,
        };
        let output = aggregate_detection_for_display(&input, 300_000).unwrap();
        assert_eq!(output.validity, Some(vec![false]));
        assert_eq!(output.values, vec![1.0]);
        assert_eq!(output.scores, Some(vec![1.0]));
    }

    #[test]
    fn prediction_bounds_follow_anomaly_and_are_averaged_in_normal_buckets() {
        let input = DetectionResult {
            timestamps: vec![0, 60000, 120000, 180000],
            values: vec![3., 5., 8., 9.],
            observed_values: vec![4., 6., 8., 88.],
            anomalies: vec![0., 0., 0., 1.],
            lower_bound: Some(vec![1., 3., 6., 7.]),
            upper_bound: Some(vec![5., 7., 10., 11.]),
            scores: None,
            validity: None,
            diagnostics: None,
        };
        let out = aggregate_detection_for_display(&input, 120000).unwrap();
        assert_eq!(out.values, [4., 9.]);
        assert_eq!(out.observed_values, [5., 88.]);
        assert_eq!(out.lower_bound.unwrap(), [2., 7.]);
        assert_eq!(out.upper_bound.unwrap(), [6., 11.]);
        assert_eq!(out.timestamps, [0, 180000]);
    }
}
