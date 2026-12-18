//! Forecast only uses numeric regression trees. Store the inference fields in
//! node order, without the trainer's hash tables, split statistics or JSON.
use crate::ForecasterOptions;
use bincode::Options;
use perpetual::{Matrix, PerpetualBooster};
use rsod_core::{ErrorKind, ExternalResultExt, ModelStorage, Result, RsodError, TimeSeriesInput};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

#[derive(Serialize, Deserialize)]
enum Node {
    Leaf(f32),
    Split {
        col: usize,
        threshold: f64,
        left: usize,
        right: usize,
        missing: usize,
    },
}

#[derive(Serialize, Deserialize)]
pub(super) struct Scorer {
    base: f64,
    trees: Vec<Vec<Node>>,
}

impl Scorer {
    pub fn from_model(model: &PerpetualBooster, width: usize) -> Result<Self> {
        let mut trees = Vec::with_capacity(model.trees.len());
        for tree in model.get_prediction_trees() {
            let mut nodes = Vec::with_capacity(tree.nodes.len());
            for i in 0..tree.nodes.len() {
                let node = tree
                    .nodes
                    .get(&i)
                    .ok_or(RsodError::Validation("invalid forecast node index"))?;
                nodes.push(if node.is_leaf {
                    Node::Leaf(node.weight_value)
                } else {
                    if node.left_cats.is_some() || !model.cfg.missing.is_nan() {
                        return Err(RsodError::Validation(
                            "expected numeric forecast splits with NaN missing values",
                        ));
                    }
                    Node::Split {
                        col: node.split_feature,
                        threshold: node.split_value,
                        left: node.left_child,
                        right: node.right_child,
                        missing: node.missing_node,
                    }
                });
            }
            trees.push(nodes);
        }
        let scorer = Self {
            base: model.base_score,
            trees,
        };
        if !scorer.valid(width) {
            return Err(RsodError::Validation("invalid forecast tree"));
        }
        Ok(scorer)
    }

    fn valid(&self, width: usize) -> bool {
        self.base.is_finite()
            && self.trees.iter().all(|tree| {
                !tree.is_empty()
                    && tree.iter().enumerate().all(|(i, node)| match *node {
                        Node::Leaf(weight) => weight.is_finite(),
                        Node::Split {
                            col,
                            threshold,
                            left,
                            right,
                            missing,
                        } => {
                            col < width
                                && !threshold.is_nan()
                                && [left, right, missing]
                                    .iter()
                                    .all(|&child| child > i && child < tree.len())
                        }
                    })
            })
    }

    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn truncate(&mut self, n: usize) {
        self.trees.truncate(n);
    }

    pub fn predict(&self, matrix: &Matrix<f64>) -> Vec<f64> {
        self.predict_n(matrix, self.len())
    }

    pub fn predict_n(&self, matrix: &Matrix<f64>, trees: usize) -> Vec<f64> {
        let mut result = vec![self.base; matrix.rows];
        // Match Perpetual's addition order, strict split and NaN routing. One
        // output buffer for the entire ensemble instead of one per tree.
        for tree in self.trees.iter().take(trees) {
            for (row, value) in result.iter_mut().enumerate() {
                let mut idx = 0;
                loop {
                    match tree[idx] {
                        Node::Leaf(weight) => {
                            *value += f64::from(weight);
                            break;
                        }
                        Node::Split {
                            col,
                            threshold,
                            left,
                            right,
                            missing,
                        } => {
                            let x = *matrix.get(row, col);
                            idx = if x.is_nan() {
                                missing
                            } else if x < threshold {
                                left
                            } else {
                                right
                            };
                        }
                    }
                }
            }
        }
        result
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Calibration {
    pub errors: Vec<f64>,
    pub model_mae: Option<f64>,
    pub previous_mae: Option<f64>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Snapshot {
    pub plan: super::Plan,
    pub scorer: Scorer,
    pub sigma: f64,
    pub pulse_sigma: Option<f64>,
    pub calibration: Option<Calibration>,
}

// Only in-flight requests share a lock. No global cache of customer data.
fn slot(namespace: &str, key: &str) -> Arc<Mutex<()>> {
    type Slots = HashMap<(String, String), Weak<Mutex<()>>>;
    static SLOTS: LazyLock<Mutex<Slots>> = LazyLock::new(Default::default);
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    slots.retain(|_, slot| slot.strong_count() > 0);
    let entry = slots
        .entry((namespace.to_owned(), key.to_owned()))
        .or_default();
    entry.upgrade().unwrap_or_else(|| {
        let lock = Arc::new(Mutex::new(()));
        *entry = Arc::downgrade(&lock);
        lock
    })
}

pub(super) struct Cache<'a> {
    db: &'a dyn ModelStorage,
    key: String,
    history: blake3::Hash,
    pub lock: Arc<Mutex<()>>,
}

// Avoid transferring unbounded rows from persistent storage. Larger fits
// can still be used for the current request.
const MAX_BYTES: usize = 32 * 1024 * 1024;

impl<'a> Cache<'a> {
    pub fn new(
        db: &'a dyn ModelStorage,
        options: &ForecasterOptions,
        periods: &[usize],
        history: TimeSeriesInput<'_>,
        step: Option<i64>,
    ) -> Self {
        let n_lags = options.n_lags.unwrap_or(24);
        // Keep the old primary slot so upgrading replaces the JSON there.
        let key = format!("forecast:v3:{n_lags}:{periods:?}:{}", options.uuid);
        let lock = slot(db.namespace(), &key);
        let mut hash = blake3::Hasher::new();
        hash.update(b"forecast-numeric-v2");
        hash.update(&[u8::from(options.auto_lags)]);
        // Include training options even for standalone callers supplying a
        // fixed UUID. Interval selection and pattern switches are inference-only.
        hash.update(
            format!(
                "{step:?}:{n_lags}:{periods:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}",
                options.budget,
                options.num_threads,
                options.max_bin,
                options.iteration_limit,
                options.stopping_rounds,
                options.seed,
                options.timeout
            )
            .as_bytes(),
        );
        hash.update(bytemuck::cast_slice(history.timestamps));
        hash.update(bytemuck::cast_slice(history.values));
        Self {
            db,
            key,
            history: hash.finalize(),
            lock,
        }
    }

    pub fn read<T: serde::de::DeserializeOwned>(&self) -> Option<T> {
        let bytes = self.db.load_limited(&self.key, MAX_BYTES).ok()??;
        let (checksum, body) = bytes.split_at_checked(32)?;
        if checksum != blake3::keyed_hash(self.history.as_bytes(), body).as_bytes() {
            return None;
        }
        bincode::options()
            .with_limit(MAX_BYTES as u64)
            .deserialize(body)
            .ok()
    }
    pub fn load(&self, width: usize) -> Option<Snapshot> {
        let fit: Snapshot = self.read()?;
        fit.valid(width).then_some(fit)
    }
    pub fn save<T: Serialize>(&self, fit: &T) -> Result<()> {
        let mut bytes = vec![0u8; 32];
        bincode::options()
            .serialize_into(&mut bytes, fit)
            .classify(ErrorKind::Model, "serialize forecast snapshot")?;
        if bytes.len() <= MAX_BYTES {
            let checksum = blake3::keyed_hash(self.history.as_bytes(), &bytes[32..]);
            bytes[..32].copy_from_slice(checksum.as_bytes());
            self.db.save(&self.key, &bytes)?;
        }
        Ok(())
    }
}
impl Snapshot {
    pub fn valid(&self, width: usize) -> bool {
        let fit = self;
        if !fit.plan.valid()
            || fit.pulse_sigma.is_some_and(|s| !s.is_finite() || s < 0.)
            || !fit.scorer.valid(width + fit.plan.extra())
            || !fit.sigma.is_finite()
            || fit.sigma < 0.
        {
            return false;
        }
        if let Some(c) = &fit.calibration {
            if !(super::MIN_CALIBRATION..=2048).contains(&c.errors.len())
                || !c.errors.iter().all(|x| x.is_finite())
            {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_snapshot_matches_perpetual_at_splits_and_missing_values() {
        let x: Vec<_> = (0..300)
            .map(|i| {
                if i % 23 == 0 {
                    f64::NAN
                } else {
                    (i % 35) as f64
                }
            })
            .collect();
        let y: Vec<_> = x.iter().map(|&v| if v < 12. { 2. } else { 10. }).collect();
        let mut model = PerpetualBooster::default()
            .set_objective(perpetual::objective::Objective::SquaredLoss)
            .set_iteration_limit(Some(6))
            .set_memory_limit(Some(0.025))
            .set_num_threads(Some(1));
        model
            .fit(&Matrix::new(&x, x.len(), 1), &y, None, None)
            .unwrap();
        let mut queries: Vec<_> = model
            .trees
            .iter()
            .flat_map(|t| t.nodes.values())
            .filter(|n| !n.is_leaf)
            .map(|n| n.split_value)
            .collect();
        assert!(!queries.is_empty());
        queries.extend(x);
        let data = Matrix::new(&queries, queries.len(), 1);
        let scorer = Scorer::from_model(&model, 1).unwrap();
        assert_eq!(scorer.predict(&data), model.predict(&data, false));
        assert!(!scorer.valid(0));
        assert!(!super::super::may_be_truncated(&model, 0.025));
        model.trees[0].stopper = perpetual::tree::TreeStopper::MaxNodes;
        assert!(super::super::may_be_truncated(&model, 0.025));
    }

    #[test]
    fn invalid_child_cannot_loop_or_escape_a_tree() {
        for child in [0, 2] {
            let scorer = Scorer {
                base: 0.,
                trees: vec![vec![
                    Node::Split {
                        col: 0,
                        threshold: 0.,
                        left: 1,
                        right: 1,
                        missing: child,
                    },
                    Node::Leaf(0.),
                ]],
            };
            assert!(!scorer.valid(1));
        }
    }
}
