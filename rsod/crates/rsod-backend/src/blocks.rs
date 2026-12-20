//! Stream long evaluation ranges, retaining only the next anchor's lookback.
//! Never split a display bucket. Alert signals always use the detector grid.
use crate::client::GrafanaQueryDataResponse;
use crate::detection_query_plan::{DetectionQueryPlan, MAX_RAW_POINTS_PER_QUERY};
use crate::history_cache::{self, MAX_UPSTREAM_POINTS_PER_CHUNK};
use crate::tools::concat_frames;
use crate::windows::Schedule;
use grafana_plugin_sdk::data::Frame;
use grafana_plugin_sdk::prelude::*;
use hashlink::LinkedHashMap;
use rsod_core::{Result, RsodError};

pub fn block_end(
    plan: &DetectionQueryPlan,
    from: i64,
    columns: usize,
    history_points: usize,
    alert: bool,
) -> Result<i64> {
    let step = plan.detect_interval_ms;
    let grid = if alert {
        step
    } else {
        plan.display_interval_ms
    };
    let free = (MAX_RAW_POINTS_PER_QUERY as usize).saturating_sub(history_points) / columns.max(1);
    // Reserve one additional sample for inclusive upstream endpoints.
    // A coarse display bucket may span several upstream HTTP chunks.
    // fetch_uncached still caps each request at 10,000 points.
    let target = (MAX_UPSTREAM_POINTS_PER_CHUNK - 1).max(grid / step);
    let steps = (free as i64 - 1).min(target);
    let end = plan.eval_range.to.timestamp_millis();
    let limit = from.saturating_add(step.saturating_mul(steps));
    if limit >= end {
        return Ok(end);
    }
    let cut = limit.saturating_sub(limit.rem_euclid(grid));
    if cut <= from {
        return Err(RsodError::BudgetExceeded(
            "history plus one display bucket exceeds block budget".into(),
        ));
    }
    Ok(cut)
}

pub fn advance(
    history: &GrafanaQueryDataResponse,
    current: &GrafanaQueryDataResponse,
    schedule: Schedule,
    step: i64,
) -> Result<GrafanaQueryDataResponse> {
    let boundary = chrono::DateTime::from_timestamp_millis(schedule.to)
        .ok_or(RsodError::Validation("invalid boundary"))?;
    let start = Schedule {
        from: schedule.to,
        ..schedule
    }
    .start(step)?;
    let split = chrono::DateTime::from_timestamp_millis(schedule.from)
        .ok_or(RsodError::Validation("invalid boundary"))?;
    if start >= split {
        return history_cache::trim_response(current, start, boundary);
    }
    let left = history_cache::trim_response(history, start, split)?;
    let right = history_cache::trim_response(current, split, boundary)?;
    history_cache::merge_responses(&left, &right)
}

// Preserve the upstream identity even if a display alias makes multiple
// rendered frames look identical. Pairwise merges avoid quadratic copying.
#[derive(Default)]
pub struct Parts {
    frames: LinkedHashMap<String, Vec<Frame>>,
    rows: usize,
}
impl Parts {
    pub fn push(&mut self, identity: String, frame: Frame) -> Result<()> {
        self.rows = self
            .rows
            .saturating_add(crate::frame_ops::frame_row_count(&frame));
        if self.rows > MAX_RAW_POINTS_PER_QUERY as usize {
            return Err(RsodError::BudgetExceeded(
                "more than one million result rows; reduce display density or time range".into(),
            ));
        }
        self.frames
            .entry(identity)
            .or_insert_with(Vec::new)
            .push(frame);
        Ok(())
    }
    pub fn finish(self) -> Result<Vec<Frame>> {
        fn join(frames: &mut std::vec::IntoIter<Frame>, len: usize) -> Result<Frame> {
            if len == 1 {
                return frames
                    .next()
                    .ok_or(RsodError::Validation("missing output frame"));
            }
            let mut left = join(frames, len / 2)?;
            let mut right = join(frames, len - len / 2)?;
            // K-means omits all-null anomaly fields. Add a nullable field
            // only if another block in the same series contains an anomaly.
            if left.fields().len() != right.fields().len() {
                let (short, long) = if left.fields().len() < right.fields().len() {
                    (&mut left, &right)
                } else {
                    (&mut right, &left)
                };
                let field = long
                    .fields()
                    .last()
                    .filter(|f| {
                        f.name == "Anomaly" && short.fields().len() + 1 == long.fields().len()
                    })
                    .ok_or_else(|| {
                        RsodError::Preprocessing("inconsistent output columns".into())
                    })?;
                let mut empty = vec![None::<f64>; crate::frame_ops::frame_row_count(short)]
                    .into_opt_field("Anomaly");
                empty.config = field.config.clone();
                empty.labels = field.labels.clone();
                short.add_field(empty);
            }
            let mut merged = concat_frames(&left, &right)?;
            // Keep the most recent model state, but count decisions across every block.
            if let (Some(early), Some(late)) = (
                left.meta
                    .as_ref()
                    .and_then(|m| m.custom.as_ref())
                    .and_then(|m| m.get("alert4ml")),
                right
                    .meta
                    .as_mut()
                    .and_then(|m| m.custom.as_mut())
                    .and_then(|m| m.get_mut("alert4ml")),
            ) {
                for key in [
                    "points",
                    "validPoints",
                    "anomalyPoints",
                    "displayPoints",
                    "observedIntervals",
                ] {
                    if early.get(key).is_none() && late.get(key).is_none() {
                        continue;
                    }
                    late[key] = serde_json::json!(
                        early[key].as_u64().unwrap_or_default()
                            + late[key].as_u64().unwrap_or_default()
                    );
                }
                if !early["firstValidMs"].is_null() {
                    late["firstValidMs"] = early["firstValidMs"].clone();
                }
                merged.meta = right.meta;
            }
            Ok(merged)
        }
        self.frames
            .into_iter()
            .map(|(_, parts)| {
                let n = parts.len();
                join(&mut parts.into_iter(), n)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_ranges_fit_history_and_never_split_a_display_bucket() {
        let from = chrono::DateTime::UNIX_EPOCH + chrono::Duration::minutes(7);
        let end = from + chrono::Duration::days(30);
        let plan =
            DetectionQueryPlan::new(from, end, 1800000, 60000, 60000, 60 * 3600000, 1168).unwrap();
        let mut cursor = from.timestamp_millis();
        let mut blocks = 0;
        while cursor < end.timestamp_millis() {
            let to = block_end(&plan, cursor, 100, 380000, false).unwrap();
            assert!(to > cursor);
            assert!(((to - cursor) / 60000 + 1) * 100 + 380000 <= 1_000_000);
            if to < end.timestamp_millis() {
                assert_eq!(to % plan.display_interval_ms, 0);
            }
            cursor = to;
            blocks += 1;
        }
        assert!(blocks > 1);
        assert_eq!(cursor, end.timestamp_millis());
        assert!(block_end(&plan, from.timestamp_millis(), 100, 999990, false).is_err());
    }

    #[test]
    fn coarse_display_buckets_can_span_multiple_upstream_chunks() {
        let from = chrono::DateTime::UNIX_EPOCH;
        let end = from + chrono::Duration::days(30);
        let plan = DetectionQueryPlan::new(from, end, 60000, 60000, 60000, 3600000, 1).unwrap();
        assert_eq!(
            block_end(&plan, 0, 1, 60, false).unwrap(),
            end.timestamp_millis()
        );
        assert_eq!(block_end(&plan, 0, 1, 60, true).unwrap(), 9999 * 60000);
        assert!(block_end(&plan, 0, 100, 6000, false).is_err());
    }

    #[test]
    fn merged_readiness_keeps_latest_state_and_counts_raw_points() {
        let mut parts = Parts::default();
        for i in 0..3 {
            let mut frame = Frame::new("series")
                .with_field(vec![i as i64].into_field("Time"))
                .with_field(vec![5.].into_field("Value"));
            let state = serde_json::json!({
                "points": 10, "validPoints": i, "firstValidMs": (i > 0).then_some(i * 1000),
                "activeModels": i, "detectIntervalMs":60000, "displayIntervalMs":300000,
                "anomalyPoints": i, "displayPoints":2, "expectedIntervals":30, "observedIntervals":9,
            });
            frame
                .meta
                .get_or_insert_with(Default::default)
                .custom
                .get_or_insert_with(Default::default)
                .insert("alert4ml".into(), state);
            parts.push("series".into(), frame).unwrap();
        }
        let frame = parts.finish().unwrap().pop().unwrap();
        let status = &frame.meta.unwrap().custom.unwrap()["alert4ml"];
        assert_eq!(
            status,
            &serde_json::json!({
                "points":30, "validPoints":3, "firstValidMs":1000, "activeModels":2,
                "detectIntervalMs":60000, "displayIntervalMs":300000,
                "anomalyPoints":3, "displayPoints":6, "expectedIntervals":30, "observedIntervals":27
            })
        );
    }

    #[test]
    fn a_single_anomalous_block_preserves_sparse_marker_alignment() {
        let mut parts = Parts::default();
        for i in 0..3 {
            let mut frame = Frame::new("metric")
                .with_field(vec![i as i64].into_field("Time"))
                .with_field(vec![5.].into_field("Value"));
            if i == 1 {
                frame.add_field(vec![Some(5.)].into_opt_field("Anomaly"));
            }
            parts.push("metric".into(), frame).unwrap();
        }
        let frames = parts.finish().unwrap();
        assert_eq!(
            crate::frame_ops::field_f64s(&frames[0].fields()[2]).unwrap(),
            [None, Some(5.), None]
        );
    }
}
