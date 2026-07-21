//! 智谱 GLM Controller 与路由注册。

use crate::transport::stream;
use crate::{ApiError, AppState, TaskLifecycle, TaskProtocol};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use provider::zhipu::{
    AsyncResultResponse, ChatRequest, ErrorResponse, ImageGenerationRequest,
    ImageGenerationResponse, VideoGenerationRequest, VideoSubmitResponse,
};
use task_queue_producer::Task;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/api/paas/v4/chat/completions", post(chat))
        .route("/api/paas/v4/images/generations", post(image))
        .route("/api/paas/v4/videos/generations", post(video_submit))
        .route("/api/paas/v4/async-result/{id}", get(video_status))
}

async fn chat(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let should_stream = request.stream;
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let response = state.providers.zhipu.chat_completion(request).await?;
    if should_stream {
        stream::sse_data(
            provider::zhipu::chat_completion_stream_chunks(&response, include_usage),
            true,
        )
    } else {
        Ok(Json(response).into_response())
    }
}

async fn image(
    State(state): State<AppState>,
    Json(request): Json<ImageGenerationRequest>,
) -> Result<Json<ImageGenerationResponse>, ApiError> {
    Ok(Json(state.providers.zhipu.generate_images(request).await?))
}

async fn video_submit(
    State(state): State<AppState>,
    Json(request): Json<VideoGenerationRequest>,
) -> Result<Response, ApiError> {
    let producer = state.task_producer().ok_or(ApiError::QueueUnavailable)?;
    let response: VideoSubmitResponse = state.providers.zhipu.submit_video(request.clone()).await?;
    let kind = format!("zhipu.video:{}", request.model);
    let payload = serde_json::to_value(request).map_err(ApiError::Serialization)?;
    let task = Task::with_id(response.id.clone(), kind.clone(), payload);
    state
        .task_store
        .insert_task(response.id.clone(), kind, TaskProtocol::Zhipu)
        .await;
    if let Err(error) = producer.enqueue(task).await {
        state.task_store.remove(&response.id).await;
        return Err(error.into());
    }
    Ok(Json(response).into_response())
}

async fn video_status(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let Some(record) = state.task_store.record(&id).await else {
        return task_not_found(&id);
    };
    if record.protocol != TaskProtocol::Zhipu {
        return task_not_found(&id);
    }
    let mut snapshot =
        provider::zhipu::TaskSnapshot::new(id, task_state(record.status), record.kind);
    if let Some(result) = record.result {
        snapshot = snapshot.with_result(result);
    }
    Json(AsyncResultResponse::from_task(snapshot)).into_response()
}

fn task_not_found(id: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(ErrorResponse::task_not_found(id)),
    )
        .into_response()
}

fn task_state(status: TaskLifecycle) -> provider::zhipu::TaskState {
    match status {
        TaskLifecycle::Pending => provider::zhipu::TaskState::Pending,
        TaskLifecycle::Running => provider::zhipu::TaskState::Running,
        TaskLifecycle::Succeeded => provider::zhipu::TaskState::Succeeded,
        TaskLifecycle::Failed => provider::zhipu::TaskState::Failed,
    }
}
