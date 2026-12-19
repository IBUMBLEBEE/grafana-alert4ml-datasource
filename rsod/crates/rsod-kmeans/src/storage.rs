//! A single atomic blob per series holds bounded anchor manifests. Windows
//! referenced by multiple manifests are stored once, including after restart.
use crate::model::KmeansModel;
use bincode::Options;
use rsod_core::ModelStorage;
use serde::{Deserialize, Serialize};

pub type Fingerprint = [u8; 32];
const RETAIN: usize = 8;
const DISK_LIMIT: u64 = 512 * 1024;

#[derive(Clone, Serialize, Deserialize)]
struct Manifest {
    anchor: i64,
    input: Fingerprint,
    windows: Vec<Fingerprint>,
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct Archive {
    manifests: Vec<Manifest>,
    models: Vec<(Fingerprint, KmeansModel)>,
}

impl Archive {
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn find(&self, id: &Fingerprint) -> Option<&KmeansModel> {
        self.models
            .iter()
            .find(|(key, _)| key == id)
            .map(|(_, model)| model)
    }

    pub fn exact(
        &self,
        anchor: i64,
        input: Fingerprint,
    ) -> Option<(Vec<Fingerprint>, Vec<KmeansModel>)> {
        let manifest = self
            .manifests
            .iter()
            .find(|m| m.anchor == anchor && m.input == input)?;
        let models = manifest
            .windows
            .iter()
            .map(|id| self.find(id).cloned())
            .collect::<Option<Vec<_>>>()?;
        Some((manifest.windows.clone(), models))
    }

    pub fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.models.capacity() * size_of::<(Fingerprint, KmeansModel)>()
            + self
                .models
                .iter()
                .filter(|(_, m)| m.calibration.is_some())
                .count()
                * size_of::<crate::Calibration>()
            + self.manifests.capacity() * size_of::<Manifest>()
            + self
                .manifests
                .iter()
                .map(|m| m.windows.capacity() * size_of::<Fingerprint>())
                .sum::<usize>()
    }

    pub fn publish(
        &mut self,
        anchor: i64,
        input: Fingerprint,
        windows: Vec<Fingerprint>,
        models: &[KmeansModel],
    ) -> bool {
        if windows.is_empty()
            || self
                .manifests
                .iter()
                .any(|m| m.anchor == anchor && m.windows == windows)
        {
            return false;
        }
        self.manifests.retain(|m| m.anchor != anchor);
        self.manifests.insert(
            0,
            Manifest {
                anchor,
                input,
                windows,
            },
        );
        // Keep recent evaluations and at most one week of overlapping anchors.
        self.manifests
            .retain(|m| m.anchor.abs_diff(anchor) <= 7 * 86400);
        self.manifests.truncate(RETAIN);
        let live: std::collections::HashSet<_> = self
            .manifests
            .iter()
            .flat_map(|m| m.windows.iter())
            .collect();
        self.models.retain(|(id, _)| live.contains(id));
        let existing: std::collections::HashSet<_> =
            self.models.iter().map(|(id, _)| *id).collect();
        for (id, model) in self.manifests[0].windows.iter().zip(models) {
            if !existing.contains(id) {
                self.models.push((*id, model.clone()));
            }
        }
        self.models.shrink_to_fit();
        true
    }

    pub fn trim(&mut self, limit: usize) {
        // Keep the newest anchor warm even if older manifests exceed RAM.
        while self.bytes() > limit && self.manifests.len() > 1 {
            self.manifests.pop();
            self.models
                .retain(|(id, _)| self.manifests.iter().any(|m| m.windows.contains(id)));
            self.models.shrink_to_fit();
        }
    }

    pub fn load(db: &dyn ModelStorage, uuid: &str) -> Option<Self> {
        let data = db
            .load_limited(&format!("kmeans:v3:{uuid}"), DISK_LIMIT as usize)
            .ok()??;
        if data.len() < 32 || blake3::hash(&data[32..]).as_bytes() != &data[..32] {
            return None;
        }
        bincode::DefaultOptions::new()
            .with_limit(DISK_LIMIT)
            .deserialize(&data[32..])
            .ok()
    }

    pub fn save(&self, db: &dyn ModelStorage, uuid: &str) {
        let Ok(bytes) = bincode::DefaultOptions::new()
            .with_limit(DISK_LIMIT - 32)
            .serialize(self)
        else {
            return;
        };
        let mut blob = blake3::hash(&bytes).as_bytes().to_vec();
        blob.extend(bytes);
        // Storage failure must not invalidate a successful detection.
        let _ = db.save(&format!("kmeans:v3:{uuid}"), &blob);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn manifests_deduplicate_prune_and_round_trip_exact_float_bits() {
        let db = rsod_storage::Storage::new("archive".into(), None);
        let model = KmeansModel {
            window_start: 0,
            window_end: 60,
            centers: [[0.1; 6]; 2],
            min_distance: 0.,
            max_distance: 1.,
            calibration: None,
        };
        let mut archive = Archive::default();
        for i in 1..=10u8 {
            archive.publish(
                i.into(),
                [i; 32],
                vec![[i; 32], [i - 1; 32]],
                &[model.clone(), model.clone()],
            );
        }
        archive.save(&db, "series");
        let loaded = Archive::load(&db, "series").unwrap();
        assert_eq!(loaded.models.len(), RETAIN + 1);
        assert!(loaded.find(&[0; 32]).is_none());
        assert_eq!(loaded.find(&[10; 32]), Some(&model));
        assert_eq!(loaded.find(&[9; 32]), Some(&model));
        let mut bytes = db.load("kmeans:v3:series").unwrap().unwrap();
        bytes[33] ^= 1;
        db.save("kmeans:v3:series", &bytes).unwrap();
        assert!(Archive::load(&db, "series").is_none());
    }
}
