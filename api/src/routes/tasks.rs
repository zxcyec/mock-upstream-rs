//! 通用异步任务 Controller 与路由注册。

use crate::{ApiError, AppState, TaskLifecycle};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::Value;
use task_queue_producer::Task;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/tasks", post(create_task))
        .route("/api/v1/tasks", post(create_task))
        .route("/v1/tasks/{id}", get(task_status))
}

#[derive(Debug, serde::Deserialize)]
struct CreateTaskRequest {
    kind: String,
    #[serde(default)]
    payload: Value,
}

#[derive(Debug, Serialize)]
struct CreateTaskResponse {
    id: String,
    status: &'static str,
}

/// 创建异步任务并把初始状态写入共享存储。
async fn create_task(
    State(state): State<AppState>,
    Json(request): Json<CreateTaskRequest>,
) -> Result<(StatusCode, Json<CreateTaskResponse>), ApiError> {
    let producer = state.task_producer().ok_or(ApiError::QueueUnavailable)?;
    let task_store = state.task_store();
    let task = Task::new(request.kind, request.payload);
    let id = task.id.clone();
    task_store.insert(id.clone()).await;
    if let Err(error) = producer.enqueue(task).await {
        task_store.remove(&id).await;
        return Err(error.into());
    }
    Ok((
        StatusCode::ACCEPTED,
        Json(CreateTaskResponse {
            id,
            status: "queued",
        }),
    ))
}

#[derive(Debug, Serialize)]
struct TaskStatusResponse {
    id: String,
    status: TaskLifecycle,
}

/// 查询异步任务状态；状态由 API 创建时写入、由 server 消费者推进。
async fn task_status(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<TaskStatusResponse>, ApiError> {
    let status = state
        .task_store
        .get(&id)
        .await
        .ok_or_else(|| ApiError::TaskNotFound(id.clone()))?;
    Ok(Json(TaskStatusResponse { id, status }))
}
