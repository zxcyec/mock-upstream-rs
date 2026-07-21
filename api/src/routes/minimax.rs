//! MiniMax Controller 与路由注册。

use crate::{ApiError, AppState, TaskLifecycle, TaskProtocol};
use axum::extract::{Query, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use provider::minimax::{
    BaseResponse, FileRetrieveResponse, TaskQueryResponse, VideoGenerationRequest,
    VideoGenerationResponse,
};
use std::collections::HashMap;
use task_queue_producer::Task;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/video_generation", post(video_submit))
        .route("/v1/query/video_generation", get(video_status))
        .route("/v1/files/retrieve", get(file_retrieve))
}

async fn video_submit(
    State(state): State<AppState>,
    Json(request): Json<VideoGenerationRequest>,
) -> Result<Response, ApiError> {
    let Some(producer) = state.task_producer() else {
        return Ok(Json(VideoGenerationResponse {
            task_id: String::new(),
            base_resp: BaseResponse::error(1004, "异步任务队列未启用"),
        })
        .into_response());
    };
    let response = match state.providers.minimax.submit_video(request.clone()).await {
        Ok(response) => response,
        Err(error) => {
            return Ok(Json(VideoGenerationResponse {
                task_id: String::new(),
                base_resp: BaseResponse::error(1004, error.to_string()),
            })
            .into_response());
        }
    };
    let kind = format!("minimax.video:{}", request.model);
    let payload = serde_json::to_value(request).map_err(ApiError::Serialization)?;
    let task = Task::with_id(response.task_id.clone(), kind.clone(), payload);
    state
        .task_store
        .insert_task(response.task_id.clone(), kind, TaskProtocol::MiniMax)
        .await;
    if let Err(error) = producer.enqueue(task).await {
        state.task_store.remove(&response.task_id).await;
        return Ok(Json(VideoGenerationResponse {
            task_id: response.task_id,
            base_resp: BaseResponse::error(1004, error.to_string()),
        })
        .into_response());
    }
    Ok(Json(response).into_response())
}

async fn video_status(
    State(state): State<AppState>,
    Query(query): Query<HashMap<String, String>>,
) -> Json<TaskQueryResponse> {
    let task_id = query.get("task_id").cloned().unwrap_or_default();
    let Some(record) = state.task_store.record(&task_id).await else {
        return Json(TaskQueryResponse::not_found(task_id));
    };
    if record.protocol != TaskProtocol::MiniMax {
        return Json(TaskQueryResponse::not_found(task_id));
    }
    let mut snapshot = provider::minimax::TaskSnapshot::new(task_id, task_state(record.status));
    if let Some(result) = record.result {
        snapshot = snapshot.with_result(result);
    }
    Json(TaskQueryResponse::from_task(snapshot))
}

async fn file_retrieve(
    State(_state): State<AppState>,
    Query(query): Query<HashMap<String, String>>,
) -> Json<FileRetrieveResponse> {
    let file_id = query.get("file_id").cloned().unwrap_or_default();
    Json(FileRetrieveResponse::mock_video(file_id))
}

fn task_state(status: TaskLifecycle) -> provider::minimax::TaskState {
    match status {
        TaskLifecycle::Pending => provider::minimax::TaskState::Pending,
        TaskLifecycle::Running => provider::minimax::TaskState::Running,
        TaskLifecycle::Succeeded => provider::minimax::TaskState::Succeeded,
        TaskLifecycle::Failed => provider::minimax::TaskState::Failed,
    }
}
