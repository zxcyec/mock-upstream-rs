//! Anthropic 路由注册。

use crate::error::error_status;
use crate::transport::stream;
use crate::{ApiError, AppState};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use provider::anthropic::{ErrorResponse, MessagesRequest, messages_stream_events};
use serde_json::Value;

pub fn router() -> Router<AppState> {
    Router::new().route("/v1/messages", post(messages))
}

/// 处理 Anthropic Messages 请求并按请求参数选择普通或流式响应。
async fn messages(
    State(state): State<AppState>,
    Json(request): Json<Value>,
) -> Result<Response, ApiError> {
    let request: MessagesRequest = match serde_json::from_value(request) {
        Ok(request) => request,
        Err(error) => return Ok(error_response(ApiError::InvalidRequest(error))),
    };
    let wants_stream = request.stream;
    let response = match state.providers.anthropic.messages(request).await {
        Ok(response) => response,
        Err(error) => return Ok(error_response(ApiError::Provider(error))),
    };
    if !wants_stream {
        return Ok(Json(response).into_response());
    }

    stream::sse_events(
        messages_stream_events(&response)
            .into_iter()
            .map(|event| (event.event, event.data)),
    )
}

fn error_response(error: ApiError) -> Response {
    let status = error_status(&error);
    let error_type = match status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::NOT_FOUND => "not_found_error",
        _ => "api_error",
    };
    (
        status,
        Json(ErrorResponse::new(error_type, error.to_string())),
    )
        .into_response()
}
