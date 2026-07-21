//! Gemini 与 Vertex AI 路由注册。

use crate::error::error_status;
use crate::transport::stream;
use crate::{ApiError, AppState};
use axum::extract::{OriginalUri, State};
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use provider::gemini::{
    CountTokensRequest, ErrorResponse, GeminiAction, GenerateContentRequest,
    parse_model_action_path, stream_chunks,
};
use serde_json::Value;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/models/{*model_action}", post(gemini))
        .route("/v1alpha/models/{*model_action}", post(gemini))
        .route("/v1beta/models/{*model_action}", post(gemini))
        .route("/v1/projects/{*vertex_path}", post(gemini))
}

/// 分发 Gemini 原生生成、流式生成和 token 计数动作。
async fn gemini(
    State(state): State<AppState>,
    OriginalUri(uri): OriginalUri,
    Json(request): Json<Value>,
) -> Result<Response, ApiError> {
    let Some(parsed) = parse_model_action_path(uri.path()) else {
        return Ok(error_response(ApiError::NotFound));
    };
    match parsed.action {
        GeminiAction::GenerateContent => {
            let mut request: GenerateContentRequest = match serde_json::from_value(request) {
                Ok(request) => request,
                Err(error) => return Ok(error_response(ApiError::InvalidRequest(error))),
            };
            request.set_model_context(parsed.model.clone());
            let mut response = match state.providers.gemini.generate_content(request).await {
                Ok(response) => response,
                Err(error) => return Ok(error_response(ApiError::Provider(error))),
            };
            response.model_version = Some(parsed.model);
            Ok(Json(response).into_response())
        }
        GeminiAction::StreamGenerateContent => {
            let mut request: GenerateContentRequest = match serde_json::from_value(request) {
                Ok(request) => request,
                Err(error) => return Ok(error_response(ApiError::InvalidRequest(error))),
            };
            request.set_model_context(parsed.model.clone());
            let mut response = match state.providers.gemini.generate_content(request).await {
                Ok(response) => response,
                Err(error) => return Ok(error_response(ApiError::Provider(error))),
            };
            response.model_version = Some(parsed.model);
            let chunks = stream_chunks(&response);
            if query_parameter(&uri, "alt") == Some("sse") {
                stream::sse_data(chunks, false)
            } else {
                stream::ndjson(chunks)
            }
        }
        GeminiAction::CountTokens => {
            let request: CountTokensRequest = match serde_json::from_value(request) {
                Ok(request) => request,
                Err(error) => return Ok(error_response(ApiError::InvalidRequest(error))),
            };
            let response = match state.providers.gemini.count_tokens(request).await {
                Ok(response) => response,
                Err(error) => return Ok(error_response(ApiError::Provider(error))),
            };
            Ok(Json(response).into_response())
        }
    }
}

fn query_parameter<'a>(uri: &'a Uri, name: &str) -> Option<&'a str> {
    uri.query()?.split('&').find_map(|pair| {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        (key == name).then_some(value)
    })
}

fn error_response(error: ApiError) -> Response {
    let status = error_status(&error);
    let status_name = match status {
        StatusCode::BAD_REQUEST => "INVALID_ARGUMENT",
        StatusCode::NOT_FOUND => "NOT_FOUND",
        StatusCode::SERVICE_UNAVAILABLE => "UNAVAILABLE",
        _ => "INTERNAL",
    };
    (
        status,
        Json(ErrorResponse::new(
            status.as_u16(),
            status_name,
            error.to_string(),
        )),
    )
        .into_response()
}
