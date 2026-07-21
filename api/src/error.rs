//! HTTP 层统一错误及 OpenAI 兼容错误响应。

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use provider::ProviderError;
use provider::openai::ErrorResponse;
use task_queue_producer::QueueSendError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ApiError {
    #[error(transparent)]
    Provider(#[from] ProviderError),
    #[error("异步任务队列未启用")]
    QueueUnavailable,
    #[error(transparent)]
    Queue(#[from] QueueSendError),
    #[error("序列化响应失败: {0}")]
    Serialization(serde_json::Error),
    #[error("请求 JSON 不符合平台协议: {0}")]
    InvalidRequest(serde_json::Error),
    #[error("multipart 请求不符合平台协议: {0}")]
    InvalidMultipart(String),
    #[error("错误注入规则无效: {0}")]
    InvalidBehavior(String),
    #[error("路由不存在")]
    NotFound,
    #[error("任务不存在: {0}")]
    TaskNotFound(String),
}

pub(crate) fn error_status(error: &ApiError) -> StatusCode {
    match error {
        ApiError::Provider(ProviderError::EmptyModel | ProviderError::EmptyMessages)
        | ApiError::InvalidRequest(_)
        | ApiError::InvalidMultipart(_)
        | ApiError::InvalidBehavior(_) => StatusCode::BAD_REQUEST,
        ApiError::Provider(ProviderError::UnsupportedModel(_))
        | ApiError::NotFound
        | ApiError::TaskNotFound(_) => StatusCode::NOT_FOUND,
        ApiError::QueueUnavailable | ApiError::Queue(_) => StatusCode::SERVICE_UNAVAILABLE,
        ApiError::Provider(ProviderError::Internal(_)) | ApiError::Serialization(_) => {
            StatusCode::INTERNAL_SERVER_ERROR
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = error_status(&self);
        let error_type = match &self {
            ApiError::Provider(
                ProviderError::EmptyModel
                | ProviderError::EmptyMessages
                | ProviderError::UnsupportedModel(_),
            )
            | ApiError::InvalidRequest(_)
            | ApiError::InvalidMultipart(_)
            | ApiError::InvalidBehavior(_) => "invalid_request_error",
            ApiError::QueueUnavailable => "queue_unavailable",
            ApiError::Queue(_) => "queue_error",
            ApiError::NotFound | ApiError::TaskNotFound(_) => "not_found",
            ApiError::Serialization(_) | ApiError::Provider(ProviderError::Internal(_)) => {
                "server_error"
            }
        };
        let body = ErrorResponse::new(error_type, self.to_string());
        (status, Json(body)).into_response()
    }
}
