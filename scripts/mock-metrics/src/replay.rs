//! Replay immutable five-minute access-log counts on an epoch-aligned grid.
//! Each query projects the same data, including training windows and retries.
use crate::series::{Point, MAX_POINTS};
use std::sync::LazyLock;

pub const SOURCE_MS: i64 = 300_000;
pub const STEPS: [i64; 3] = [15_000, 60_000, SOURCE_MS];
pub const METRICS: [&str; 4] = ["requests", "bytes", "4xx", "5xx"];

#[derive(Clone, Copy)]
pub enum Replay {
    Loop,
    Gap,
    Once,
}

pub struct Dataset {
    pub name: &'static str,
    start: i64,
    bins: Vec<[u64; 4]>,
}

impl Dataset {
    fn load(name: &'static str, csv: &str) -> Self {
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some("timestamp_ms,requests,bytes,4xx,5xx"));
        let mut start = 0;
        let mut bins = Vec::new();
        for (i, line) in lines.enumerate() {
            let mut fields = line.split(',');
            let t: i64 = fields.next().unwrap().parse().unwrap();
            if i == 0 {
                start = t;
                assert_eq!(start % SOURCE_MS, 0);
            }
            assert_eq!(t, start + i as i64 * SOURCE_MS);
            let bin = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            assert!(fields.next().is_none());
            bins.push(bin);
        }
        assert!(!bins.is_empty());
        Self { name, start, bins }
    }

    pub fn series(
        &self,
        metric: &str,
        from: i64,
        to: i64,
        step: i64,
        now: i64,
        replay: Replay,
    ) -> Result<Vec<Point>, String> {
        if !STEPS.contains(&step) {
            return Err(format!("replay step must be one of {STEPS:?}"));
        }
        if to < from {
            return Err("to must be >= from".into());
        }
        let column = METRICS
            .iter()
            .position(|m| *m == metric)
            .ok_or_else(|| format!("metric must be one of {METRICS:?}"))?;
        let first = from.div_euclid(step) + i64::from(from.rem_euclid(step) != 0);
        let end = to.min(now).div_euclid(step);
        if end - first > MAX_POINTS {
            return Err("replay exceeds 50000 points; shorten the time range".into());
        }
        let anchor = self.start / step;
        Ok((first..end)
            .filter(|&i| {
                !matches!(replay, Replay::Once)
                    || (anchor..anchor + self.bins.len() as i64).contains(&i)
            })
            .map(|i| {
                let index = (i - anchor).rem_euclid(self.bins.len() as i64) as usize;
                // Preserve the epoch grid. Both edge bins can be incomplete.
                // serde_json encodes non-finite samples as JSON null.
                let edge = index == 0 || index + 1 == self.bins.len();
                Point {
                    time: i * step,
                    value: if edge && matches!(replay, Replay::Gap) {
                        f64::NAN
                    } else {
                        self.bins[index][column] as f64
                    },
                }
            })
            .collect())
    }
}

pub static DATASETS: LazyLock<[Dataset; 3]> = LazyLock::new(|| {
    [
        Dataset::load("zanbil", include_str!("../fixtures/zanbil.csv")),
        Dataset::load("worldcup98", include_str!("../fixtures/worldcup98.csv")),
        Dataset::load(
            "elastic-apache",
            include_str!("../fixtures/elastic-apache.csv"),
        ),
    ]
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_totals_and_contiguous_grid() {
        let expected = [
            (
                "zanbil",
                1351,
                [10_365_152, 128_871_072_806, 162_541, 15_167],
            ),
            (
                "worldcup98",
                288,
                [50_395_084, 191_817_045_351, 392_614, 826],
            ),
            ("elastic-apache", 997, [10_000, 2_747_282_740, 217, 3]),
        ];
        for (name, count, totals) in expected {
            let dataset = DATASETS.iter().find(|d| d.name == name).unwrap();
            assert_eq!(dataset.bins.len(), count);
            for (i, total) in totals.into_iter().enumerate() {
                assert_eq!(dataset.bins.iter().map(|bin| bin[i]).sum::<u64>(), total);
            }
            assert!(dataset.bins.iter().all(|b| b[2] + b[3] <= b[0]));
        }
    }

    #[test]
    fn single_pass_preserves_unique_source_rows_at_every_speed() {
        for d in DATASETS.iter() {
            for step in STEPS {
                let duration = step * d.bins.len() as i64;
                let end = d.start + duration;
                let rows = d
                    .series(
                        "requests",
                        d.start - duration,
                        end + duration,
                        step,
                        end + duration,
                        Replay::Once,
                    )
                    .unwrap();
                assert_eq!(rows.len(), d.bins.len());
                for (i, row) in rows.iter().enumerate() {
                    assert_eq!(row.time, d.start + i as i64 * step);
                    assert_eq!(row.value, d.bins[i][0] as f64);
                }
            }
        }
    }

    #[test]
    fn complete_bins_repeat_across_history_refresh_and_zoom() {
        for d in DATASETS.iter() {
            for step in STEPS {
                let start = d.start;
                let now = start + 3 * step - 1;
                let read = |from, to| {
                    d.series("requests", from, to, step, now, Replay::Loop)
                        .unwrap()
                };
                let all = read(start - 2 * step, start + 4 * step);
                assert_eq!(all.len(), 4);
                assert_eq!(all[1].value, d.bins.last().unwrap()[0] as f64);
                assert_eq!(all[2].value, d.bins[0][0] as f64);
                assert_eq!(read(start - step + 1, now), all[2..]);
                assert_eq!(read(start, start + step), all[2..3]);
                assert!(read(now, now + step).is_empty());
                let period = d.bins.len() as i64 * step;
                let earlier = read(start - period, start - period + 2 * step);
                assert_eq!(earlier[0].value, all[2].value);
                assert_eq!(earlier[1].value, all[3].value);
            }
        }
    }
}
