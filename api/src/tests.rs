use super::*;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use serde_json::{Value, json};
use task_queue_producer::TaskProducer;
use tower::ServiceExt;

fn app() -> Router {
    router(AppState::default())
}

#[tokio::test]
async fn health_endpoint_works() {
    let response = app()
        .oneshot(Request::get("/__mock/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn 可只注册指定_provider_的路由模块() {
    let app = routes::openai::router().with_state(AppState::default());

    let openai = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(openai.status(), StatusCode::OK);

    let anthropic = app
        .oneshot(
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(anthropic.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn chat_endpoint_matches_openai_shape() {
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"mock-chat","messages":[{"role":"user","content":"hello"}]}"#,
        ))
        .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "chat.completion");
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
}

#[tokio::test]
async fn streaming_response_ends_with_done_marker() {
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"mock-chat","stream":true,"messages":[{"role":"user","content":"hello"}]}"#,
        ))
        .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("data: [DONE]"));
}

#[tokio::test]
async fn openai_stream_按需返回_usage_尾帧() {
    let response = app()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"mock-chat","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hello world"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("\"choices\":[],\"usage\":"));
    assert!(text.ends_with("data: [DONE]\n\n"));
}

#[tokio::test]
async fn anthropic_endpoint_matches_messages_shape() {
    let request = Request::post("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"model":"claude-mock","max_tokens":64,"messages":[{"role":"user","content":"hello"}]}"#,
            ))
            .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["type"], "message");
    assert_eq!(json["role"], "assistant");
    assert_eq!(json["content"][0]["type"], "text");
}

#[tokio::test]
async fn anthropic_stream_uses_named_events_without_openai_done_marker() {
    let request = Request::post("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                r#"{"model":"claude-mock","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hello"}]}"#,
            ))
            .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("event: message_start"));
    assert!(text.contains("event: content_block_start"));
    assert!(text.contains("event: message_delta"));
    assert!(text.contains("event: message_stop"));
    assert!(!text.contains("[DONE]"));
}

#[tokio::test]
async fn anthropic_thinking_stream_包含思考和签名事件() {
    let response = app()
            .oneshot(
                Request::post("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"claude-mock","max_tokens":2048,"stream":true,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hello"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("thinking_delta"));
    assert!(text.contains("signature_delta"));
    assert!(text.contains("text_delta"));
}

#[tokio::test]
async fn anthropic_错误使用平台信封() {
    let response = app()
        .oneshot(
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"claude-mock","max_tokens":64,"messages":[]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["type"], "error");
    assert_eq!(json["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn gemini_endpoint_accepts_model_action_path() {
    let request = Request::post("/v1beta/models/gemini-mock:generateContent")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}"#,
        ))
        .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["candidates"][0]["content"]["role"], "model");
    assert_eq!(json["candidates"][0]["finishReason"], "STOP");
}

#[tokio::test]
async fn gemini_endpoint_rejects_unknown_action() {
    let request = Request::post("/v1beta/models/gemini-mock:unknown")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"contents":[]}"#))
        .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn gemini_错误使用平台信封() {
    let response = app()
        .oneshot(
            Request::post("/v1beta/models/gemini-mock:generateContent")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"contents":[]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], 400);
    assert_eq!(json["error"]["status"], "INVALID_ARGUMENT");
}

#[tokio::test]
async fn gemini_各版本和_vertex_路径均可生成() {
    for path in [
        "/v1/models/gemini-mock:generateContent",
        "/v1alpha/models/gemini-mock:generateContent",
        "/v1/projects/p/locations/l/publishers/google/models/gemini-mock:generateContent",
    ] {
        let response = app()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"contents":[{"parts":[{"text":"hello"}]}]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "路径 {path}");
    }
}

#[tokio::test]
async fn gemini_count_tokens_返回平台字段() {
    let response = app()
        .oneshot(
            Request::post("/v1beta/models/gemini-mock:countTokens")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"contents":[{"parts":[{"text":"one two three"}]}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["totalTokens"], 3);
}

#[tokio::test]
async fn gemini_stream_支持_sse_和_ndjson() {
    for (query, content_type) in [
        ("?alt=sse", "text/event-stream"),
        ("", "application/x-ndjson"),
    ] {
        let path = format!("/v1beta/models/gemini-mock:streamGenerateContent{query}");
        let response = app()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"contents":[{"parts":[{"text":"hello"}]}]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], content_type);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(!String::from_utf8_lossy(&body).contains("[DONE]"));
    }
}

#[tokio::test]
async fn dashscope_endpoint_matches_text_generation_shape() {
    let request = Request::post("/api/v1/services/aigc/text-generation/generation")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"qwen-plus","input":{"prompt":"hello"},"parameters":{}}"#,
        ))
        .unwrap();
    let response = app().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["output"]["finish_reason"], "stop");
    assert!(
        json["request_id"]
            .as_str()
            .unwrap()
            .starts_with("dashscope-mock-")
    );
}

#[tokio::test]
async fn task_endpoint_queues_and_exposes_pending_status() {
    let (producer, mut receiver) = TaskProducer::channel(1);
    let state = AppState::default().with_task_producer(producer);
    let response = router(state)
        .oneshot(
            Request::post("/v1/tasks")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"kind":"openai.chat","payload":{"text":"hello"}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let created: Value = serde_json::from_slice(&body).unwrap();
    let task_id = created["id"].as_str().unwrap().to_owned();
    assert_eq!(created["status"], "queued");

    let task = receiver.recv().await.unwrap();
    assert_eq!(task.id, task_id);

    // 状态查询使用同一应用状态，因此单独构建一次带共享状态的路由验证。
    let (producer, _receiver) = TaskProducer::channel(1);
    let state = AppState::default().with_task_producer(producer);
    state.task_store().insert(task_id.clone()).await;
    let response = router(state)
        .oneshot(
            Request::get(format!("/v1/tasks/{task_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let status: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(status["status"], "pending");
}

#[tokio::test]
async fn dashscope_async_submit_returns_pending_envelope() {
    let (producer, mut receiver) = TaskProducer::channel(1);
    let state = AppState::default().with_task_producer(producer);
    let response = router(state)
        .oneshot(
            Request::post("/api/v1/services/aigc/text2image/image-synthesis")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"wanx-v1","input":{"prompt":"cat"}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let created: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(created["output"]["task_status"], "PENDING");
    assert_ne!(created["output"]["task_id"], created["request_id"]);

    let task = receiver.recv().await.unwrap();
    assert_eq!(task.id, created["output"]["task_id"]);
    assert_eq!(task.kind, "dashscope.text2image.image-synthesis");
}

#[tokio::test]
async fn dashscope_status_maps_all_lifecycle_states() {
    let state = AppState::default();
    let store = state.task_store();
    store
        .insert_task("task-state", "dashscope.image", TaskProtocol::Dashscope)
        .await;
    let app = router(state);

    for (lifecycle, expected) in [
        (TaskLifecycle::Pending, "PENDING"),
        (TaskLifecycle::Running, "RUNNING"),
        (TaskLifecycle::Succeeded, "SUCCEEDED"),
        (TaskLifecycle::Failed, "FAILED"),
    ] {
        store.update_existing("task-state", lifecycle).await;
        let response = app
            .clone()
            .oneshot(
                Request::get("/api/v1/tasks/task-state")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let status: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(status["output"]["task_status"], expected);
    }
}

#[tokio::test]
async fn dashscope_成功结果区分图片和视频() {
    let state = AppState::default();
    let store = state.task_store();
    store
        .insert_task("image-task", "dashscope.image", TaskProtocol::Dashscope)
        .await;
    store
        .succeed("image-task", json!([{"url": "/__assets/mock-image.png"}]))
        .await;
    store
        .insert_task("video-task", "dashscope.video", TaskProtocol::Dashscope)
        .await;
    store
        .succeed(
            "video-task",
            json!({"video_url": "/__assets/mock-video.mp4"}),
        )
        .await;
    let app = router(state);

    let image = app
        .clone()
        .oneshot(
            Request::get("/api/v1/tasks/image-task")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(image.into_body(), usize::MAX).await.unwrap();
    let image: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        image["output"]["results"][0]["url"],
        "/__assets/mock-image.png"
    );
    assert_eq!(image["usage"]["image_count"], 1);

    let video = app
        .oneshot(
            Request::get("/api/v1/tasks/video-task")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(video.into_body(), usize::MAX).await.unwrap();
    let video: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(video["output"]["video_url"], "/__assets/mock-video.mp4");
    assert_eq!(video["usage"]["video_count"], 1);
}

#[tokio::test]
async fn 内置媒体资源返回正确类型() {
    for (path, content_type) in [
        ("/__assets/mock-image.png", "image/png"),
        ("/__assets/mock-video.mp4", "video/mp4"),
        ("/__assets/mock-audio.wav", "audio/wav"),
    ] {
        let response = app()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], content_type);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(!body.is_empty());
    }
}

#[tokio::test]
async fn generic_task_alias_keeps_generic_envelope() {
    let (producer, _receiver) = TaskProducer::channel(1);
    let state = AppState::default().with_task_producer(producer);
    let store = state.task_store();
    store.insert("generic-task").await;
    let response = router(state)
        .oneshot(
            Request::get("/api/v1/tasks/generic-task")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let status: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(status["id"], "generic-task");
    assert_eq!(status["status"], "pending");
}

#[tokio::test]
async fn openai_responses_支持_json_和具名_sse() {
    let response = app()
        .oneshot(
            Request::post("/v1/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"gpt-5.5","input":"hello","reasoning":{"effort":"high"}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "response");
    assert_eq!(json["status"], "completed");
    assert_eq!(json["output"][0]["type"], "reasoning");

    let response = app()
        .oneshot(
            Request::post("/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"gpt-5.5","input":"hello","stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("event: response.created"));
    assert!(text.contains("event: response.output_text.delta"));
    assert!(text.contains("event: response.completed"));
    assert!(!text.contains("[DONE]"));
}

#[tokio::test]
async fn openai_embeddings_兼容无_v1_路径() {
    let response = app()
        .oneshot(
            Request::post("/embeddings")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"mock-embedding","input":["one","two"],"dimensions":8}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"].as_array().unwrap().len(), 2);
    assert_eq!(json["data"][0]["embedding"].as_array().unwrap().len(), 8);
}

#[tokio::test]
async fn openai_图像和视频操作均返回媒体信封() {
    for (path, request, suffix) in [
        (
            "/v1/images/generations",
            r#"{"model":"mock-image","prompt":"cat"}"#,
            ".png",
        ),
        (
            "/images/edits",
            r#"{"model":"mock-image","image":"input.png","prompt":"hat"}"#,
            ".png",
        ),
        (
            "/v1/images/variations",
            r#"{"model":"mock-image","image":"input.png"}"#,
            ".png",
        ),
        (
            "/videos/generations",
            r#"{"model":"mock-video","prompt":"ocean"}"#,
            ".mp4",
        ),
        (
            "/v1/videos/edits",
            r#"{"model":"mock-video","video":"input.mp4","prompt":"bright"}"#,
            ".mp4",
        ),
    ] {
        let response = app()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(request))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "路径 {path}");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            json["data"][0]["url"].as_str().unwrap().ends_with(suffix),
            "路径 {path}"
        );
    }
}

#[tokio::test]
async fn openai_speech_返回二进制且_transcription_返回_json() {
    let response = app()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"gpt-4o-mini-tts","input":"hello","voice":"alloy","response_format":"wav"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "audio/wav");
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(body.starts_with(b"RIFF"));

    let response = app()
        .oneshot(
            Request::post("/audio/transcriptions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"file":[1,2,3],"model":"whisper-1","response_format":"json"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["text"], "Mock response:");
}

#[tokio::test]
async fn openai_multipart_图片编辑和音频转写可用() {
    let boundary = "mock-boundary";
    let image_body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nmock-image\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nadd hat\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"input.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--{boundary}--\r\n"
    );
    let response = app()
        .oneshot(
            Request::post("/v1/images/edits")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(image_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let audio_body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"input.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFDATA\r\n--{boundary}--\r\n"
    );
    let response = app()
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(audio_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn openai_推理流和_gpt_image_新信封可用() {
    let response = app()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"deepseek-reasoner","stream":true,"messages":[{"role":"user","content":"hello"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("reasoning_content"));

    let response = app()
        .oneshot(
            Request::post("/v1/images/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"gpt-image-1","prompt":"cat","quality":"high","size":"1024x1024"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["output_format"], "png");
    assert!(json["data"][0]["b64_json"].as_str().is_some());
    assert_eq!(
        json["usage"]["output_tokens_details"]["image_tokens"],
        7_024
    );
}

#[tokio::test]
async fn gemini_图片流保留_inline_data() {
    let response = app()
            .oneshot(
                Request::post(
                    "/v1beta/models/gemini-image:streamGenerateContent?alt=sse",
                )
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"contents":[{"parts":[{"text":"hello image"}]}],"generationConfig":{"responseModalities":["TEXT","IMAGE"]}}"#,
                ))
                .unwrap(),
            )
            .await
            .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("inlineData"));
    assert!(!text.contains("[DONE]"));
}

#[tokio::test]
async fn gemini_tts_路径返回_wav_inline_data() {
    let response = app()
        .oneshot(
            Request::post("/v1beta/models/gemini-3.1-flash-tts-preview:generateContent")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"contents":[{"parts":[{"text":"hello"}]}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        json["candidates"][0]["content"]["parts"][0]["inlineData"]["mimeType"],
        "audio/wav"
    );
    assert!(
        json["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
            .as_str()
            .is_some_and(|data| !data.is_empty())
    );
}

#[tokio::test]
async fn 智谱聊天和异步视频使用原生信封() {
    let (producer, _receiver) = TaskProducer::channel(2);
    let state = AppState::default().with_task_producer(producer);
    let store = state.task_store();
    let app = router(state);

    let chat = app
        .clone()
        .oneshot(
            Request::post("/api/paas/v4/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"glm-5-thinking","messages":[{"role":"user","content":"hello"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(chat.into_body(), usize::MAX).await.unwrap();
    let chat: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(chat["id"], chat["request_id"]);
    assert!(chat["choices"][0]["message"]["reasoning_content"].is_string());

    let submit = app
        .clone()
        .oneshot(
            Request::post("/api/paas/v4/videos/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"model":"cogvideox","prompt":"ocean"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(submit.into_body(), usize::MAX).await.unwrap();
    let submit: Value = serde_json::from_slice(&body).unwrap();
    let task_id = submit["id"].as_str().unwrap();
    store
        .succeed(
            task_id,
            json!({"video_result": [{
                "url": "/__assets/mock-video.mp4",
                "cover_image_url": "/__assets/mock-image.png"
            }]}),
        )
        .await;
    let status = app
        .oneshot(
            Request::get(format!("/api/paas/v4/async-result/{task_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(status.into_body(), usize::MAX).await.unwrap();
    let status: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(status["task_status"], "SUCCESS");
    assert_eq!(status["video_result"][0]["url"], "/__assets/mock-video.mp4");
}

#[tokio::test]
async fn minimax_三段式视频流程使用原生信封() {
    let (producer, _receiver) = TaskProducer::channel(2);
    let state = AppState::default().with_task_producer(producer);
    let store = state.task_store();
    let app = router(state);
    let submit = app
        .clone()
        .oneshot(
            Request::post("/v1/video_generation")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"model":"MiniMax-Hailuo-2.3","prompt":"ocean"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(submit.into_body(), usize::MAX).await.unwrap();
    let submit: Value = serde_json::from_slice(&body).unwrap();
    let task_id = submit["task_id"].as_str().unwrap();
    store
        .succeed(task_id, json!({"file_id": format!("mock-file-{task_id}")}))
        .await;

    let query = app
        .clone()
        .oneshot(
            Request::get(format!("/v1/query/video_generation?task_id={task_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(query.into_body(), usize::MAX).await.unwrap();
    let query: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(query["status"], "Success");
    let file_id = query["file_id"].as_str().unwrap();

    let file = app
        .oneshot(
            Request::get(format!("/v1/files/retrieve?file_id={file_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(file.into_body(), usize::MAX).await.unwrap();
    let file: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(file["file"]["download_url"], "/__assets/mock-video.mp4");
    assert_eq!(file["base_resp"]["status_code"], 0);
}

#[tokio::test]
async fn mock_requests_捕获并筛选业务请求() {
    let app = app();
    let payload = r#"{"model":"mock-chat","messages":[{"role":"user","content":"capture me"}]}"#;
    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions?trace=1")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-test-header", "captured")
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .clone()
        .oneshot(
            Request::get("/__mock/requests?limit=1&path_suffix=/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let captured: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(captured["count"], 1);
    assert_eq!(captured["requests"][0]["body"], payload);
    assert_eq!(captured["requests"][0]["query"], "trace=1");
    assert_eq!(
        captured["requests"][0]["headers"]["x-test-header"][0],
        "captured"
    );
    assert_eq!(
        captured["requests"][0]["body_sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );

    let response = app
        .oneshot(
            Request::delete("/__mock/requests")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn mock_behavior_按次数和路径注入错误() {
    let app = app();
    let response = app
        .clone()
        .oneshot(
            Request::post("/__mock/behavior")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    r#"{"status":503,"message":"forced","times":2,"path_suffix":"/models"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let unrelated = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(unrelated.status(), StatusCode::OK);

    for expected in [
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::OK,
    ] {
        let response = app
            .clone()
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
    }

    let response = app
        .oneshot(
            Request::get("/__mock/behavior")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let behavior: Value = serde_json::from_slice(&body).unwrap();
    assert!(behavior["rule"].is_null());
}
