//! HTTP routes for the mock metrics API.

use crate::replay::{Replay, DATASETS, METRICS, SOURCE_MS, STEPS};
use crate::scenario::{SCENARIOS, SCENARIO_META};
use crate::series::{build_series, now_ms, parse_time_ms};
use axum::extract::Query;
use axum::http::{Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tower_http::cors::{Any, CorsLayer};

#[derive(Debug, Deserialize)]
pub struct SeriesQuery {
    #[serde(default = "default_scenario")]
    pub scenario: String,
    pub from: Option<String>,
    pub to: Option<String>,
    pub step: Option<i64>,
    pub metric: Option<String>,
    #[serde(rename = "replayMode")]
    pub replay: Option<String>,
    pub burst_at_ms: Option<i64>,
    #[serde(default = "default_format")]
    pub format: String,
}

fn default_scenario() -> String {
    "weekly".to_string()
}

fn default_format() -> String {
    "object".to_string()
}

pub fn app() -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::OPTIONS])
        .allow_headers(Any);

    Router::new()
        .route("/", get(health))
        .route("/health", get(health))
        .route("/api/scenarios", get(scenarios))
        .route("/api/series", get(series))
        .fallback(not_found)
        .layer(cors)
}

async fn health() -> Json<Value> {
    Json(json!({
        "ok": true,
        "service": "alert4ml-mock-metrics",
        "scenarios": SCENARIOS.iter().copied().chain(DATASETS.iter().map(|d| d.name)).collect::<Vec<_>>(),
    }))
}

async fn scenarios() -> Json<Value> {
    let mut list: Vec<Value> = SCENARIO_META
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "for": m.for_panel,
                "notes": m.notes,
            })
        })
        .collect();
    list.extend(DATASETS.iter().map(|d| {
        json!({
            "id": d.name,
            "for": "HTTP log replay",
            "metrics": METRICS,
            "stepsMs": STEPS,
            "sourceIntervalMs": SOURCE_MS,
            "replay": ["loop", "gap", "once"],
        })
    }));
    Json(json!({ "scenarios": list }))
}

async fn series(Query(q): Query<SeriesQuery>) -> Response {
    match series_at(q, now_ms()) {
        Ok((status, body)) => (status, Json(body)).into_response(),
        Err(msg) => (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response(),
    }
}

fn series_at(q: SeriesQuery, now: i64) -> Result<(StatusCode, Value), String> {
    let to_ms = parse_time_ms(q.to.as_deref(), now)?;
    let from_ms = parse_time_ms(q.from.as_deref(), to_ms.saturating_sub(3_600_000))?;
    let (step_ms, data) = if let Some(dataset) = DATASETS.iter().find(|d| d.name == q.scenario) {
        let step = q.step.unwrap_or(SOURCE_MS);
        let metric = q.metric.as_deref().unwrap_or("requests");
        let mut points = dataset.series(
            metric,
            from_ms,
            to_ms,
            step,
            now,
            match q.replay.as_deref() {
                None | Some("loop") => Replay::Loop,
                Some("once") => Replay::Once,
                Some("gap") => Replay::Gap,
                _ => return Err("replayMode must be loop, gap or once".into()),
            },
        )?;
        if let Some(start) = q.burst_at_ms {
            if !matches!(metric, "requests" | "5xx") || start.rem_euclid(step) != 0 {
                return Err("burst_at_ms requires a step-aligned time and requests or 5xx".into());
            }
            // Anchor to an absolute time so zoom, training and retries agree.
            for p in &mut points {
                if (start..start.saturating_add(6 * step)).contains(&p.time) {
                    p.value += 100.;
                }
            }
        }
        (step, points)
    } else {
        if q.metric.is_some() || q.burst_at_ms.is_some() || q.replay.is_some() {
            return Err(
                "metric, burst_at_ms and replayMode are only available for HTTP log replay".into(),
            );
        }
        let step = q.step.unwrap_or(60_000);
        (step, build_series(&q.scenario, from_ms, to_ms, step)?)
    };

    let fmt = q.format.to_ascii_lowercase();
    if matches!(fmt.as_str(), "array" | "rows" | "raw") {
        let body = serde_json::to_value(&data).map_err(|e| e.to_string())?;
        return Ok((StatusCode::OK, body));
    }

    Ok((
        StatusCode::OK,
        json!({
            "scenario": q.scenario,
            "from": from_ms,
            "to": to_ms,
            "stepMs": step_ms,
            "count": data.len(),
            "data": data,
        }),
    ))
}

async fn not_found(uri: axum::http::Uri) -> (StatusCode, Json<Value>) {
    let path = uri.path().trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    (
        StatusCode::NOT_FOUND,
        Json(json!({ "error": format!("not found: {path}") })),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::Request,
    };
    use tower::ServiceExt;

    async fn get_json(path: &str, status: StatusCode) -> Value {
        let request = Request::get(path).body(Body::empty()).unwrap();
        let response = app().oneshot(request).await.unwrap();
        assert_eq!(response.status(), status, "{path}");
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn gaps_are_null_on_both_sides_even_with_injection_and_zoom() {
        let path = "/api/series?scenario=zanbil&step=15000&to=1548116730000&replayMode=gap&burst_at_ms=1548116700000&format=array";
        let rows = get_json(&format!("{path}&from=1548116670000"), StatusCode::OK).await;
        assert!(rows[0]["value"].is_number());
        assert_eq!(rows[1], json!({"time":1548116685000_i64,"value":null}));
        assert_eq!(rows[2], json!({"time":1548116700000_i64,"value":null}));
        assert_eq!(rows[3]["value"], 1122.);
        let zoom = get_json(&format!("{path}&from=1548116700000"), StatusCode::OK).await;
        assert_eq!(zoom.as_array().unwrap(), &rows.as_array().unwrap()[2..]);
        get_json(
            "/api/series?scenario=flat&replayMode=once",
            StatusCode::BAD_REQUEST,
        )
        .await;
    }

    #[tokio::test]
    async fn replay_burst_is_identical_when_zooming() {
        let url = "/api/series?scenario=elastic-apache&format=array&to=1432087200000";
        let original = get_json(&format!("{url}&from=1432083600000"), StatusCode::OK).await;
        let burst = format!("{url}&burst_at_ms=1432084200000");
        let full = get_json(&format!("{burst}&from=1432083600000"), StatusCode::OK).await;
        let zoom = get_json(&format!("{burst}&from=1432084800000"), StatusCode::OK).await;
        assert_eq!(zoom.as_array().unwrap(), &full.as_array().unwrap()[4..]);
        for i in 0..12 {
            let extra = if (2..8).contains(&i) { 100. } else { 0. };
            assert_eq!(
                full[i]["value"],
                original[i]["value"].as_f64().unwrap() + extra
            );
        }
    }

    #[tokio::test]
    async fn replay_through_infinity_http_contract() {
        let catalog = get_json("/api/scenarios", StatusCode::OK).await;
        for dataset in DATASETS.iter() {
            assert!(catalog["scenarios"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["id"] == dataset.name));
            for metric in METRICS {
                let path = format!("/api/series?scenario={}&metric={metric}&from=1700000100000&to=1700000400000&step=15000&format=array",dataset.name);
                let rows = get_json(&path, StatusCode::OK).await;
                assert_eq!(rows.as_array().unwrap().len(), 20);
                for (i, row) in rows.as_array().unwrap().iter().enumerate() {
                    assert_eq!(row["time"], 1_700_000_100_000_i64 + i as i64 * 15_000);
                    assert!(row["value"].as_f64().unwrap().is_finite());
                }
            }
        }
        let original = get_json(
            "/api/series?scenario=worldcup98&from=897429600000&to=897429900000",
            StatusCode::OK,
        )
        .await;
        assert_eq!(original["stepMs"], SOURCE_MS);
        assert_eq!(original["data"][0]["value"], 65167.0);
        for bad in [
            "metric=latency",
            "replayMode=bad",
            "burst_at_ms=1",
            "metric=bytes&burst_at_ms=1432084200000",
            "step=1000",
            "from=1700000200&to=1700000100",
            "from=1700000000&to=1720000000",
        ] {
            let path = format!("/api/series?scenario=zanbil&{bad}");
            assert!(get_json(&path, StatusCode::BAD_REQUEST).await["error"].is_string());
        }
        let flat = get_json(
            "/api/series?scenario=flat&from=1700000100&to=1700000400",
            StatusCode::OK,
        )
        .await;
        assert_eq!(flat["count"], 6);
    }
}
