//! 健康检查、媒体资源与内部管理路由注册。

use crate::control::{BehaviorRule, MockControl};
use crate::{ApiError, AppState};
use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::{HeaderValue, header};
use axum::response::Response;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/__mock/healthz", get(health))
        .route(
            "/__mock/requests",
            get(mock_requests).delete(clear_mock_requests),
        )
        .route(
            "/__mock/behavior",
            get(mock_behavior)
                .post(set_mock_behavior)
                .delete(clear_mock_behavior),
        )
        .route("/__assets/mock-image.png", get(mock_image))
        .route("/__assets/mock-video.mp4", get(mock_video))
        .route("/__assets/mock-audio.wav", get(mock_audio))
}

async fn index() -> Json<Value> {
    Json(json!({
        "name": "mock-upstream-rs",
        "status": "ok",
        "endpoints": ["/v1/chat/completions", "/v1/models", "/__mock/healthz"]
    }))
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

#[derive(Debug, Default, serde::Deserialize)]
struct CapturedRequestQuery {
    limit: Option<usize>,
    #[serde(default)]
    path_suffix: String,
}

async fn mock_requests(
    State(control): State<MockControl>,
    Query(query): Query<CapturedRequestQuery>,
) -> Json<crate::control::CapturedRequests> {
    Json(control.list(query.limit.unwrap_or(20), &query.path_suffix))
}

async fn clear_mock_requests(State(control): State<MockControl>) -> Json<Value> {
    control.clear_requests();
    Json(json!({"status": "cleared"}))
}

async fn mock_behavior(State(control): State<MockControl>) -> Json<Value> {
    Json(json!({"rule": control.behavior()}))
}

async fn set_mock_behavior(
    State(control): State<MockControl>,
    Json(rule): Json<BehaviorRule>,
) -> Result<Json<Value>, ApiError> {
    let rule = control
        .set_behavior(rule)
        .map_err(ApiError::InvalidBehavior)?;
    Ok(Json(json!({"status": "set", "rule": rule})))
}

async fn clear_mock_behavior(State(control): State<MockControl>) -> Json<Value> {
    control.clear_behavior();
    Json(json!({"status": "cleared"}))
}

async fn mock_image() -> Response {
    binary_response("image/png", provider::assets::PNG)
}

async fn mock_video() -> Response {
    binary_response("video/mp4", provider::assets::MP4)
}

async fn mock_audio() -> Response {
    binary_response("audio/wav", provider::assets::wav())
}

fn binary_response(content_type: &'static str, bytes: &'static [u8]) -> Response {
    let mut response = Response::new(Body::from(bytes));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
}
