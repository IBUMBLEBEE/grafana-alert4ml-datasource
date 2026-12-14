//! One immutable handle per Grafana datasource revision. No DB I/O under the registry lock.
use crate::client::GrafanaClient;
use crate::config::{PluginSettings, SecretPluginSettings};
use grafana_plugin_sdk::backend::DataSourceInstanceSettings;
use rsod_core::{Result, RsodError};
use rsod_storage::Storage;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

const MAX_STORES: usize = 32;
type Settings = DataSourceInstanceSettings<PluginSettings, SecretPluginSettings>;

#[derive(Default, Debug)]
pub struct Registry {
    stores: Mutex<VecDeque<(Uuid, Arc<Storage>)>>,
}

impl Registry {
    pub fn client(&self, org: i64, instance: &Settings) -> Result<GrafanaClient> {
        let settings = &instance.json_data;
        let secrets = &instance.decrypted_secure_json_data;
        if secrets.api_token.is_empty() {
            return Err(RsodError::Validation("API Token is missing"));
        }
        if instance.uid.is_empty() && instance.id <= 0 {
            return Err(RsodError::Validation("Missing datasource identity"));
        }
        let config = settings.pg_config(secrets)?;
        // Include revision and endpoint even when two instances share the same token.
        let scope = Uuid::new_v5(
            &Uuid::NAMESPACE_OID,
            &serde_json::to_vec(&(
                "alert4ml:v2",
                org,
                &instance.uid,
                instance.id,
                instance.updated.timestamp_micros(),
                &settings.url,
                settings.trial_mode,
                &settings.pg_host,
                settings.pg_port,
                &settings.pg_database,
                &settings.pg_user,
                &settings.pg_ssl_mode,
            ))?,
        );
        let scope = Uuid::new_v5(&scope, secrets.api_token.as_bytes());
        // Password rotation must also invalidate live connections. This fingerprint
        // is process-local and is never serialized into a model key.
        let key = Uuid::new_v5(&scope, secrets.pg_password.as_bytes());
        let mut stores = self
            .stores
            .lock()
            .map_err(|_| RsodError::Storage("instance registry unavailable".into()))?;
        let storage = if let Some(i) = stores.iter().position(|(k, _)| *k == key) {
            stores.remove(i).expect("position exists").1
        } else {
            if stores.len() >= MAX_STORES {
                let idle = stores
                    .iter()
                    .position(|(_, s)| Arc::strong_count(s) == 1)
                    .ok_or_else(|| RsodError::Storage("all datasource pools are busy".into()))?;
                stores.remove(idle);
            }
            Arc::new(Storage::new(scope.to_string(), config))
        };
        stores.push_back((key, storage.clone()));
        Ok(GrafanaClient::with_storage(
            settings.url.clone(),
            secrets.api_token.clone(),
            storage,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsod_core::ModelStorage;

    fn instance() -> Settings {
        use grafana_plugin_sdk::{backend::InstanceSettings, pluginv2};
        let raw = pluginv2::DataSourceInstanceSettings {
            id: 1,
            uid: "ds".into(),
            json_data: br#"{"trialMode":true,"url":"http://grafana"}"#.to_vec(),
            decrypted_secure_json_data: [("apiToken".to_owned(), "shared".to_owned())].into(),
            ..Default::default()
        };
        Settings::from_proto(None, Some(raw), "alert4ml".into())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn missing_token_uses_shared_public_error() {
        let mut settings = instance();
        settings.decrypted_secure_json_data.api_token.clear();
        let err = Registry::default().client(1, &settings).err().unwrap();
        assert_eq!(
            crate::error::public_error(&err).to_string(),
            "[INVALID_CONFIG] API Token is missing"
        );
    }

    #[test]
    fn shared_endpoint_and_credentials_do_not_merge_organizations_instances_or_revisions() {
        let registry = Registry::default();
        let mut settings = instance();
        let original = registry.client(1, &settings).unwrap();
        original.storage.save("cpu", &[1]).unwrap();
        let same = registry.client(1, &settings).unwrap();
        assert!(Arc::ptr_eq(&original.storage, &same.storage));
        let other_org = registry.client(2, &settings).unwrap();
        settings.uid = "other".into();
        let other_uid = registry.client(1, &settings).unwrap();
        settings.uid = "ds".into();
        settings.updated += chrono::Duration::seconds(1);
        let revised = registry.client(1, &settings).unwrap();
        for other in [other_org, other_uid, revised] {
            assert_ne!(original.cache_scope(), other.cache_scope());
            assert_eq!(other.storage.load("cpu").unwrap(), None);
        }
        assert_eq!(original.storage.load("cpu").unwrap(), Some(vec![1]));
    }

    #[test]
    fn registry_evicts_idle_instances_and_keeps_live_handles() {
        let registry = Registry::default();
        let settings = instance();
        let live = registry.client(1, &settings).unwrap();
        for org in 2..=MAX_STORES as i64 + 5 {
            registry.client(org, &settings).unwrap();
        }
        assert_eq!(registry.stores.lock().unwrap().len(), MAX_STORES);
        let again = registry.client(1, &settings).unwrap();
        assert!(Arc::ptr_eq(&live.storage, &again.storage));
    }

    #[test]
    fn trial_and_postgres_can_be_created_in_either_order() {
        let mut pg = instance();
        pg.json_data.trial_mode = false;
        pg.json_data.pg_host = "localhost".into();
        pg.json_data.pg_database = "test".into();
        pg.json_data.pg_user = "test".into();
        for inputs in [[instance(), pg.clone()], [pg.clone(), instance()]] {
            let registry = Registry::default();
            for settings in inputs {
                let client = registry.client(1, &settings).unwrap();
                assert_eq!(client.storage.is_durable(), !settings.json_data.trial_mode);
            }
        }
    }
}
