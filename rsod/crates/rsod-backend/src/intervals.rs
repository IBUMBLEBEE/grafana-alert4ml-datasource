//! Resolve macros once, before deriving training/cache identities or making
//! upstream chunks. Server-side alert queries bypass dashboard interpolation.
use crate::{client::GrafanaClient, contract::Alert4MLQueryJson};
use regex::{Captures, Regex};
use rsod_core::{Result, RsodError};
use std::{collections::HashMap, sync::LazyLock};

static MACRO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\$(?:\{__(?:rate_)?interval(?:_ms)?\}|__(?:rate_)?interval(?:_ms)?\b)").unwrap()
});
const INVALID: RsodError = RsodError::Validation("invalid Prometheus scrape interval or Min step");

fn duration_ms(text: &str) -> Result<i64> {
    let total = rsod_core::parse_duration_ms(text.trim().trim_start_matches('>'))?;
    (total > 0).then_some(total).ok_or(INVALID)
}

fn expand(text: &str, step: i64, scrape: i64) -> Result<String> {
    if scrape <= 0 {
        return Err(INVALID);
    }
    let rate = step
        .checked_add(scrape)
        .ok_or(INVALID)?
        .max(scrape.checked_mul(4).ok_or(INVALID)?);
    Ok(MACRO
        .replace_all(text, |m: &Captures<'_>| {
            let value = if m[0].contains("rate_") { rate } else { step };
            if m[0].contains("_ms") {
                value.to_string()
            } else {
                format!("{value}ms")
            }
        })
        .into_owned())
}

pub async fn resolve(client: &GrafanaClient, q: &mut Alert4MLQueryJson) -> Result<()> {
    let mut settings = HashMap::new();
    for target in &mut q.targets {
        let text = target.to_string();
        if !MACRO.is_match(&text) {
            continue;
        }
        let mut scrape = 15_000;
        if text.contains("__rate_interval") {
            let min = target["interval"]
                .as_str()
                .filter(|s| !s.is_empty() && *s != "auto" && !s.contains("__interval"));
            if let Some(step) = min {
                scrape = duration_ms(step)?;
            } else if let Some(ms) = q.scrape_interval_ms {
                scrape = ms;
            } else if let Some(uid) = target
                .pointer("/datasource/uid")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                if !settings.contains_key(uid) {
                    let value = client
                        .scrape_interval(uid)
                        .await?
                        .as_deref()
                        .map(duration_ms)
                        .transpose()?
                        .unwrap_or(15000);
                    settings.insert(uid.to_owned(), value);
                }
                scrape = settings[uid];
            }
        }
        *target = serde_json::from_str(&expand(&text, q.detect_interval_ms, scrape)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interval_is_fixed_and_rate_uses_both_floors() {
        assert_eq!(expand("$__interval ${__interval_ms} ${__rate_interval} $__rate_interval_ms $__interval_extra",60000,15000).unwrap(),"60000ms 60000 75000ms 75000 $__interval_extra");
        assert_eq!(
            expand("$__rate_interval", 15000, 30000).unwrap(),
            "120000ms"
        );
        assert_eq!(duration_ms("1m30s").unwrap(), 90000);
        for s in ["0s", "garbage", "10", "999999999999999999d"] {
            assert!(duration_ms(s).is_err());
        }
        assert!(expand("", 1, i64::MAX).is_err());
    }

    #[test]
    fn server_side_queries_honor_min_step_then_override_then_datasource() {
        use std::io::{BufRead, BufReader, Write};
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = GrafanaClient::with_storage(
            format!("http://{}", server.local_addr().unwrap()),
            String::new(),
            std::sync::Arc::new(rsod_storage::Storage::new("intervals".into(), None)),
        );
        let handle = std::thread::spawn(move || {
            let mut sock = BufReader::new(server.accept().unwrap().0);
            let mut line = String::new();
            sock.read_line(&mut line).unwrap();
            assert_eq!(line, "GET /api/datasources/uid/prom HTTP/1.1\r\n");
            while line != "\r\n" {
                line.clear();
                assert!(sock.read_line(&mut line).unwrap() > 0);
            }
            let body = r#"{"jsonData":{"timeInterval":"30s"}}"#;
            write!(
                sock.get_mut(),
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for (ms, expected) in [(Some(10000), "70000ms"), (None, "120000ms")] {
            let mut q: Alert4MLQueryJson = serde_json::from_value(serde_json::json!({
                "detectType":"dynamics","detectIntervalMs":0,"scrapeIntervalMs":ms,
                "targets":[{"datasource":{"uid":"prom"},"expr":"$__rate_interval"},
                {"interval":"1m","expr":"$__rate_interval_ms"}]
            }))
            .unwrap();
            rt.block_on(resolve(&client, &mut q)).unwrap();
            assert_eq!(q.targets[0]["expr"], expected);
            assert_eq!(q.targets[1]["expr"], "240000");
        }
        handle.join().unwrap();
    }
}
