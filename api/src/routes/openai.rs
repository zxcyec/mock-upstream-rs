//! OpenAI 兼容路由及 HTTP 处理。

use crate::transport::multipart::{JsonOrMultipart, MultipartForm};
use crate::transport::stream;
use crate::{ApiError, AppState};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use provider::openai::{
    AudioSpeechRequest, AudioTranscriptionRequest, ChatCompletionRequest, ChatCompletionResponse,
    EmbeddingsRequest, ImageEditRequest, ImageGenerationRequest, ImageVariationRequest,
    ModelsResponse, ResponsesRequest, ResponsesResponse, VideoEditRequest, VideoGenerationRequest,
};
use serde_json::Value;
use tracing::instrument;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses))
        .route("/responses", post(responses))
        .route("/v1/embeddings", post(embeddings))
        .route("/embeddings", post(embeddings))
        .route("/v1/images/generations", post(image_generations))
        .route("/images/generations", post(image_generations))
        .route("/v1/images/edits", post(image_edits))
        .route("/images/edits", post(image_edits))
        .route("/v1/images/variations", post(image_variations))
        .route("/images/variations", post(image_variations))
        .route("/v1/videos/generations", post(video_generations))
        .route("/videos/generations", post(video_generations))
        .route("/v1/videos/edits", post(video_edits))
        .route("/videos/edits", post(video_edits))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/audio/speech", post(audio_speech))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/audio/transcriptions", post(audio_transcriptions))
}

async fn image_edit_request(
    request: JsonOrMultipart<ImageEditRequest>,
) -> Result<ImageEditRequest, ApiError> {
    match request {
        JsonOrMultipart::Json(request) => Ok(request),
        JsonOrMultipart::Multipart(multipart) => {
            let mut form = MultipartForm::read(multipart).await?;
            if let Some(image) = form.take_file_value("image") {
                form.insert("image", image);
            }
            if let Some(mask) = form.take_file_value("mask") {
                form.insert("mask", mask);
            }
            serde_json::from_value(Value::Object(form.into_fields()))
                .map_err(ApiError::InvalidRequest)
        }
    }
}

async fn image_variation_request(
    request: JsonOrMultipart<ImageVariationRequest>,
) -> Result<ImageVariationRequest, ApiError> {
    match request {
        JsonOrMultipart::Json(request) => Ok(request),
        JsonOrMultipart::Multipart(multipart) => {
            let mut form = MultipartForm::read(multipart).await?;
            if let Some(image) = form.take_file_value("image") {
                form.insert("image", image);
            }
            serde_json::from_value(Value::Object(form.into_fields()))
                .map_err(ApiError::InvalidRequest)
        }
    }
}

async fn audio_transcription_request(
    request: JsonOrMultipart<AudioTranscriptionRequest>,
) -> Result<AudioTranscriptionRequest, ApiError> {
    match request {
        JsonOrMultipart::Json(request) => Ok(request),
        JsonOrMultipart::Multipart(multipart) => {
            let mut form = MultipartForm::read(multipart).await?;
            if let Some(file) = form.take_file_bytes("file") {
                form.insert(
                    "file",
                    Value::Array(file.into_iter().map(Value::from).collect()),
                );
            }
            serde_json::from_value(Value::Object(form.into_fields()))
                .map_err(ApiError::InvalidRequest)
        }
    }
}

async fn models(State(state): State<AppState>) -> Json<ModelsResponse> {
    Json(state.providers.openai.models())
}

#[instrument(skip(state, request), fields(model = %request.model, stream = request.stream))]
async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let is_stream = request.stream;
    let include_usage = request
        .extra
        .get("stream_options")
        .and_then(|options| options.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let response: ChatCompletionResponse = state.providers.openai.chat_completion(request).await?;
    if !is_stream {
        return Ok(Json(response).into_response());
    }

    stream::sse_data(
        provider::openai::chat_completion_stream_chunks(&response, include_usage),
        true,
    )
}

/// OpenAI Responses API，流式请求使用具名 SSE 事件并以完成事件收尾。
async fn responses(
    State(state): State<AppState>,
    Json(request): Json<ResponsesRequest>,
) -> Result<Response, ApiError> {
    let is_stream = request.stream;
    let response = state.providers.openai.create_response(request).await?;
    if !is_stream {
        return Ok(Json(response).into_response());
    }

    responses_sse_response(response)
}

async fn embeddings(
    State(state): State<AppState>,
    Json(request): Json<EmbeddingsRequest>,
) -> Result<Json<provider::openai::EmbeddingsResponse>, ApiError> {
    Ok(Json(
        state.providers.openai.create_embeddings(request).await?,
    ))
}

async fn image_generations(
    State(state): State<AppState>,
    Json(request): Json<ImageGenerationRequest>,
) -> Result<Json<provider::openai::ImagesResponse>, ApiError> {
    Ok(Json(state.providers.openai.generate_images(request).await?))
}

async fn image_edits(
    State(state): State<AppState>,
    request: JsonOrMultipart<ImageEditRequest>,
) -> Result<Json<provider::openai::ImagesResponse>, ApiError> {
    let request = image_edit_request(request).await?;
    Ok(Json(state.providers.openai.edit_images(request).await?))
}

async fn image_variations(
    State(state): State<AppState>,
    request: JsonOrMultipart<ImageVariationRequest>,
) -> Result<Json<provider::openai::ImagesResponse>, ApiError> {
    let request = image_variation_request(request).await?;
    Ok(Json(state.providers.openai.vary_images(request).await?))
}

async fn video_generations(
    State(state): State<AppState>,
    Json(request): Json<VideoGenerationRequest>,
) -> Result<Json<provider::openai::VideosResponse>, ApiError> {
    Ok(Json(state.providers.openai.generate_videos(request).await?))
}

async fn video_edits(
    State(state): State<AppState>,
    Json(request): Json<VideoEditRequest>,
) -> Result<Json<provider::openai::VideosResponse>, ApiError> {
    Ok(Json(state.providers.openai.edit_videos(request).await?))
}

/// 语音合成直接返回 provider 生成的二进制，不经过 JSON 编码。
async fn audio_speech(
    State(state): State<AppState>,
    Json(request): Json<AudioSpeechRequest>,
) -> Result<Response, ApiError> {
    let speech = state.providers.openai.synthesize_speech(request).await?;
    let content_type = HeaderValue::try_from(speech.content_type)
        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
    let mut response = Response::new(Body::from(speech.data));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    Ok(response)
}

async fn audio_transcriptions(
    State(state): State<AppState>,
    request: JsonOrMultipart<AudioTranscriptionRequest>,
) -> Result<Json<provider::openai::AudioTranscriptionResponse>, ApiError> {
    let request = audio_transcription_request(request).await?;
    Ok(Json(
        state.providers.openai.transcribe_audio(request).await?,
    ))
}

fn responses_sse_response(response: ResponsesResponse) -> Result<Response, ApiError> {
    stream::sse_events(
        provider::openai::responses_stream_events(&response)
            .into_iter()
            .map(|event| (event.event, event.data)),
    )
}
