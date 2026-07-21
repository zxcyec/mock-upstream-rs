//! 流式响应的 SSE 与 NDJSON 编码。

use crate::ApiError;
use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use serde::Serialize;
use std::convert::Infallible;

/// 将数据项编码为 SSE `data` 帧，可按需追加结束标记。
pub(crate) fn sse_data<T>(
    items: impl IntoIterator<Item = T>,
    done: bool,
) -> Result<Response, ApiError>
where
    T: Serialize,
{
    let mut frames = items
        .into_iter()
        .map(|item| {
            serde_json::to_string(&item)
                .map(|data| format!("data: {data}\n\n"))
                .map_err(ApiError::Serialization)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if done {
        frames.push("data: [DONE]\n\n".to_owned());
    }
    Ok(response(frames, "text/event-stream"))
}

/// 将具名事件编码为 SSE 帧。
pub(crate) fn sse_events<T, N>(
    events: impl IntoIterator<Item = (N, T)>,
) -> Result<Response, ApiError>
where
    T: Serialize,
    N: AsRef<str>,
{
    let frames = events
        .into_iter()
        .map(|(name, data)| {
            serde_json::to_string(&data)
                .map(|data| format!("event: {}\ndata: {data}\n\n", name.as_ref()))
                .map_err(ApiError::Serialization)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(response(frames, "text/event-stream"))
}

/// 将数据项逐行编码为 NDJSON。
pub(crate) fn ndjson<T>(items: impl IntoIterator<Item = T>) -> Result<Response, ApiError>
where
    T: Serialize,
{
    let lines = items
        .into_iter()
        .map(|item| {
            serde_json::to_string(&item)
                .map(|data| format!("{data}\n"))
                .map_err(ApiError::Serialization)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(response(lines, "application/x-ndjson"))
}

fn response(frames: Vec<String>, content_type: &'static str) -> Response {
    let stream = futures_util::stream::iter(frames.into_iter().map(Ok::<_, Infallible>));
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}
