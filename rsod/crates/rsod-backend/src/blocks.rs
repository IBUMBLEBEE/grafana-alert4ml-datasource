//! Stream long evaluation ranges, retaining only the next anchor's lookback.
//! Never split a display bucket. Alert signals always use the detector grid.
use crate::client::GrafanaQueryDataResponse;
use crate::detection_query_plan::{DetectionQueryPlan, MAX_RAW_POINTS_PER_QUERY};
use crate::history_cache::{self, MAX_UPSTREAM_POINTS_PER_CHUNK};
use crate::tools::concat_frames;
use crate::windows::Schedule;
use grafana_plugin_sdk::data::Frame;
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
    let steps = (free as i64 - 1).min(MAX_UPSTREAM_POINTS_PER_CHUNK - 1);
    let end = plan.eval_range.to.timestamp_millis();
    let limit = from.saturating_add(step.saturating_mul(steps));
    if limit >= end {
        return Ok(end);
    }
    let cut = limit - limit.rem_euclid(grid);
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
        crate::pipeline::ensure_raw_point_budget(self.rows)?;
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
            concat_frames(&join(frames, len / 2)?, &join(frames, len - len / 2)?)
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
}
