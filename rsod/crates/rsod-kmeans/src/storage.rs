use rsod_core::ModelStorage;
use rsod_core::{ErrorKind, ExternalResultExt};

use crate::ensemble::KmeansEnsemble;

fn snapshot_storage_key(uuid: &str, anchor: i64) -> String {
    format!("kmeans:v1:{uuid}:anchor:{anchor}")
}

pub fn load_ensemble(
    storage: &dyn ModelStorage,
    uuid: &str,
    anchor: i64,
) -> Option<KmeansEnsemble> {
    if uuid.is_empty() {
        return None;
    }
    let bytes = storage.load(&snapshot_storage_key(uuid, anchor)).ok()??;
    serde_json::from_slice(&bytes).ok()
}

pub fn save_ensemble(
    storage: &dyn ModelStorage,
    uuid: &str,
    anchor: i64,
    ensemble: &KmeansEnsemble,
) -> rsod_core::Result<()> {
    if uuid.is_empty() {
        return Ok(());
    }
    let artifacts =
        serde_json::to_vec(ensemble).classify(ErrorKind::Model, "serialize K-means model")?;
    // Each window is an immutable snapshot. Publishing a newer anchor never
    // overwrites the previous one, so concurrent readers see complete blobs
    // and a rollback/restart can still load the exact requested window.
    storage.save(&snapshot_storage_key(uuid, anchor), &artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::KmeansModel;

    #[test]
    fn persisted_ensemble_round_trips_under_kmeans_prefix() {
        let storage = rsod_storage::Storage::new("test".into(), None);
        let key = "kmeans-storage-round-trip";
        let ensemble = KmeansEnsemble {
            version: 1,
            interval_ms: 60_000,
            models: vec![KmeansModel {
                window_start: 0,
                window_end: 60,
                centers: [[0.0; 6], [1.0; 6]],
                min_distance: 0.0,
                max_distance: 1.0,
            }],
        };
        save_ensemble(&storage, key, 60, &ensemble).unwrap();
        assert_eq!(load_ensemble(&storage, key, 60), Some(ensemble));
    }

    #[test]
    fn snapshots_for_previous_anchors_are_retained() {
        let storage = rsod_storage::Storage::new("test".into(), None);
        let key = "kmeans-storage-snapshots";
        let mut first = KmeansEnsemble {
            version: 1,
            interval_ms: 60_000,
            models: vec![],
        };
        let mut second = first.clone();
        first.models.push(KmeansModel {
            window_start: 0,
            window_end: 60,
            centers: [[0.0; 6], [1.0; 6]],
            min_distance: 0.0,
            max_distance: 1.0,
        });
        second.models.push(KmeansModel {
            window_start: 60,
            window_end: 120,
            centers: [[2.0; 6], [3.0; 6]],
            min_distance: 0.0,
            max_distance: 1.0,
        });
        save_ensemble(&storage, key, 60, &first).unwrap();
        save_ensemble(&storage, key, 120, &second).unwrap();
        assert_eq!(load_ensemble(&storage, key, 60), Some(first));
        assert_eq!(load_ensemble(&storage, key, 120), Some(second));
    }
}
