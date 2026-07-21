//! DashScope Controller 与路由注册。

use crate::error::error_status;
use crate::{ApiError, AppState, TaskLifecycle, TaskProtocol};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use provider::dashscope::{AsyncTaskResponse, ErrorResponse, TextGenerationRequest};
use serde::Serialize;
use serde_json::Value;
use task_queue_producer::Task;

pub fn router() -> Router<AppState> {
    Router::new()
        .route(
            "/api/v1/services/aigc/text-generation/generation",
            post(generate),
        )
        .route("/api/v1/services/aigc/{*service_action}", post(submit))
        .route("/api/v1/tasks/{id}", get(task_status))
}

#[derive(Debug, Serialize)]
struct GenericTaskStatusResponse {
    id: String,
    status: TaskLifecycle,
}

/// 处理 DashScope 文本生成请求。
async fn generate(
    State(state): State<AppState>,
    Json(request): Json<Value>,
) -> Result<Response, ApiError> {
    let request: TextGenerationRequest = match serde_json::from_value(request) {
        Ok(request) => request,
        Err(error) => return Ok(error_response(ApiError::InvalidRequest(error))),
    };
    match state.providers.dashscope.generate_text(request).await {
        Ok(response) => Ok(Json(response).into_response()),
        Err(error) => Ok(error_response(ApiError::Provider(error))),
    }
}

/// 提交 DashScope 原生异步任务。
async fn submit(
    State(state): State<AppState>,
    Path(service_action): Path<String>,
    Json(request): Json<Value>,
) -> Result<Response, ApiError> {
    let Some((service, action)) = service_action.split_once('/') else {
        return Ok(error_response(ApiError::NotFound));
    };
    if service.trim().is_empty() || action.trim().is_empty() || action.contains('/') {
        return Ok(error_response(ApiError::NotFound));
    }

    let Some(producer) = state.task_producer() else {
        return Ok(error_response(ApiError::QueueUnavailable));
    };
    let task_store = state.task_store();
    let kind = format!("dashscope.{service}.{action}");
    let task = Task::new(kind.clone(), request);
    let task_id = task.id.clone();
    task_store
        .insert_task(task_id.clone(), kind.clone(), TaskProtocol::Dashscope)
        .await;
    if let Err(error) = producer.enqueue(task).await {
        task_store.remove(&task_id).await;
        return Ok(error_response(error.into()));
    }

    let snapshot = provider::dashscope::TaskSnapshot::new(
        task_id,
        provider::dashscope::TaskState::Pending,
        kind,
    );
    Ok((StatusCode::OK, Json(AsyncTaskResponse::from_task(snapshot))).into_response())
}

/// 查询 DashScope 异步任务并映射生命周期状态。
async fn task_status(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let Some(record) = state.task_store.record(&id).await else {
        return Ok(task_not_found(&id));
    };
    if record.protocol == TaskProtocol::Generic {
        return Ok(Json(GenericTaskStatusResponse {
            id,
            status: record.status,
        })
        .into_response());
    }
    if record.protocol != TaskProtocol::Dashscope {
        return Ok(task_not_found(&id));
    }

    let mut snapshot =
        provider::dashscope::TaskSnapshot::new(id, task_state(record.status), record.kind);
    if let Some(result) = record.result {
        snapshot = snapshot.with_result(result);
    }
    if let Some(error) = record.error {
        snapshot = snapshot.with_error(error);
    }
    Ok(Json(AsyncTaskResponse::from_task(snapshot)).into_response())
}

fn task_state(status: TaskLifecycle) -> provider::dashscope::TaskState {
    match status {
        TaskLifecycle::Pending => provider::dashscope::TaskState::Pending,
        TaskLifecycle::Running => provider::dashscope::TaskState::Running,
        TaskLifecycle::Succeeded => provider::dashscope::TaskState::Succeeded,
        TaskLifecycle::Failed => provider::dashscope::TaskState::Failed,
    }
}

fn task_not_found(task_id: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(ErrorResponse::task_not_found(task_id)),
    )
        .into_response()
}

fn error_response(error: ApiError) -> Response {
    let status = error_status(&error);
    let body = if matches!(status, StatusCode::BAD_REQUEST | StatusCode::NOT_FOUND) {
        ErrorResponse::invalid_parameter(error.to_string())
    } else {
        ErrorResponse::internal_error(error.to_string())
    };
    (status, Json(body)).into_response()
}
