//! 阿里 DashScope 协议、DTO 和 mock 实现。

use crate::ProviderError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextGenerationRequest {
    pub model: String,
    pub input: Input,
    #[serde(default)]
    pub parameters: Parameters,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Input {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<Message>,
}

impl Input {
    /// 优先返回 prompt，否则返回最后一条用户消息。
    pub fn text(&self) -> String {
        self.prompt.clone().unwrap_or_else(|| {
            self.messages
                .iter()
                .rev()
                .find(|message| message.role == "user")
                .or_else(|| self.messages.last())
                .map(|message| message.content.clone())
                .unwrap_or_default()
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Parameters {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextGenerationResponse {
    pub output: Output,
    pub usage: Usage,
    pub request_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Output {
    pub text: String,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

/// DashScope 平台错误响应。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub request_id: String,
    pub code: String,
    pub message: String,
}

impl ErrorResponse {
    /// 创建参数或资源不存在错误。
    pub fn invalid_parameter(message: impl Into<String>) -> Self {
        Self::new("InvalidParameter", message)
    }

    /// 创建平台内部错误。
    pub fn internal_error(message: impl Into<String>) -> Self {
        Self::new("InternalError", message)
    }

    /// 创建异步任务不存在错误，并让请求标识与任务标识保持关联。
    pub fn task_not_found(task_id: &str) -> Self {
        Self {
            request_id: format!("mock-req-{task_id}"),
            code: "InvalidParameter".to_owned(),
            message: format!("unknown task_id: {task_id}"),
        }
    }

    fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            request_id: format!(
                "mock-req-{}",
                chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
            ),
            code: code.into(),
            message: message.into(),
        }
    }
}

/// DashScope 异步任务提交响应。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsyncTaskResponse {
    pub output: AsyncTaskOutput,
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Value>,
    /// 尚未显式建模的平台响应字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsyncTaskOutput {
    pub task_id: String,
    pub task_status: TaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub results: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// 尚未显式建模的平台任务字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TaskStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// DashScope 后台任务处理结果。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AsyncTaskResult {
    Image(ImageTaskResult),
    Video(VideoTaskResult),
}

/// DashScope 图片任务的单项结果。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageTaskResult {
    pub url: String,
}

/// DashScope 视频任务的结果。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VideoTaskResult {
    pub video_url: String,
}

impl From<AsyncTaskResult> for Value {
    fn from(result: AsyncTaskResult) -> Self {
        match result {
            AsyncTaskResult::Image(image) => serde_json::json!([image]),
            AsyncTaskResult::Video(video) => serde_json::json!(video),
        }
    }
}

/// DashScope 后台任务无法处理时返回的业务错误。
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum DashscopeTaskError {
    #[error("不支持的 DashScope 异步任务类型: {0}")]
    UnsupportedKind(String),
    #[error("DashScope 异步任务 `{kind}` 的 payload 无效: {reason}")]
    InvalidPayload { kind: String, reason: String },
}

/// 平台无关的任务生命周期，用于把队列快照映射为 DashScope 响应。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// DashScope 任务响应所需的最小快照。
#[derive(Debug, Clone)]
pub struct TaskSnapshot {
    pub task_id: String,
    pub state: TaskState,
    pub kind: String,
    pub result: Option<Value>,
    pub error: Option<String>,
}

impl TaskSnapshot {
    pub fn new(task_id: impl Into<String>, state: TaskState, kind: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            state,
            kind: kind.into(),
            result: None,
            error: None,
        }
    }

    pub fn with_result(mut self, result: Value) -> Self {
        self.result = Some(result);
        self
    }

    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }
}

impl From<TaskState> for TaskStatus {
    fn from(state: TaskState) -> Self {
        match state {
            TaskState::Pending => Self::Pending,
            TaskState::Running => Self::Running,
            TaskState::Succeeded => Self::Succeeded,
            TaskState::Failed => Self::Failed,
        }
    }
}

impl AsyncTaskResponse {
    /// 将任务快照转换为 DashScope 原生任务信封。
    pub fn from_task(snapshot: TaskSnapshot) -> Self {
        let is_video = snapshot.kind.contains("video");
        let video_url = is_video
            .then(|| {
                snapshot
                    .result
                    .as_ref()
                    .and_then(|result| result.get("video_url"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .flatten();
        let results = (!is_video)
            .then(|| {
                snapshot.result.map(|result| match result {
                    Value::Array(results) => results,
                    result => vec![result],
                })
            })
            .flatten();
        let failed = snapshot.state == TaskState::Failed;
        let usage = (snapshot.state == TaskState::Succeeded).then(|| {
            if is_video {
                serde_json::json!({"video_count": 1})
            } else {
                serde_json::json!({"image_count": 1})
            }
        });
        let request_id = format!("mock-req-{}", snapshot.task_id);

        Self {
            output: AsyncTaskOutput {
                task_id: snapshot.task_id,
                task_status: snapshot.state.into(),
                results,
                video_url,
                code: failed.then(|| "InternalError.Timeout".to_owned()),
                message: failed.then_some(snapshot.error).flatten(),
                extra: HashMap::new(),
            },
            request_id,
            usage,
            extra: HashMap::new(),
        }
    }
}

/// 确定性 DashScope 文本生成 mock。
#[derive(Debug)]
pub struct MockDashscopeProvider {
    response_prefix: String,
    sequence: Arc<AtomicU64>,
}

impl Default for MockDashscopeProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for MockDashscopeProvider {
    fn clone(&self) -> Self {
        Self {
            response_prefix: self.response_prefix.clone(),
            sequence: Arc::clone(&self.sequence),
        }
    }
}

impl MockDashscopeProvider {
    pub fn new() -> Self {
        Self {
            response_prefix: "Mock DashScope response: ".to_owned(),
            sequence: Arc::new(AtomicU64::new(1)),
        }
    }

    pub fn with_response_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.response_prefix = prefix.into();
        self
    }

    /// 处理 DashScope 文本生成请求。
    pub async fn generate_text(
        &self,
        request: TextGenerationRequest,
    ) -> Result<TextGenerationResponse, ProviderError> {
        if request.model.trim().is_empty() {
            return Err(ProviderError::EmptyModel);
        }
        let prompt = request.input.text();
        if prompt.trim().is_empty() {
            return Err(ProviderError::EmptyMessages);
        }
        let text = format!("{}{}", self.response_prefix, prompt);
        let input_tokens = prompt.split_whitespace().count() as u32;
        let output_tokens = text.split_whitespace().count() as u32;
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        Ok(TextGenerationResponse {
            output: Output {
                text,
                finish_reason: Some("stop".to_owned()),
            },
            usage: Usage {
                input_tokens,
                output_tokens,
                total_tokens: input_tokens + output_tokens,
            },
            request_id: format!("dashscope-mock-{sequence}"),
        })
    }

    /// 处理一个 DashScope 后台任务并返回强类型平台结果。
    ///
    /// `kind` 使用 API 层写入队列的 `dashscope.{service}.{action}` 格式；
    /// `payload` 必须是包含对象类型 `input` 字段的平台请求。
    pub fn process_task(
        &self,
        kind: &str,
        payload: &Value,
    ) -> Result<AsyncTaskResult, DashscopeTaskError> {
        let task_kind = parse_task_kind(kind)?;
        validate_task_payload(kind, payload)?;

        Ok(match task_kind {
            AsyncTaskKind::Image => AsyncTaskResult::Image(ImageTaskResult {
                url: "/__assets/mock-image.png".to_owned(),
            }),
            AsyncTaskKind::Video => AsyncTaskResult::Video(VideoTaskResult {
                video_url: "/__assets/mock-video.mp4".to_owned(),
            }),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AsyncTaskKind {
    Image,
    Video,
}

fn parse_task_kind(kind: &str) -> Result<AsyncTaskKind, DashscopeTaskError> {
    let Some(platform_kind) = kind.strip_prefix("dashscope.") else {
        return Err(DashscopeTaskError::UnsupportedKind(kind.to_owned()));
    };
    let Some((service, action)) = platform_kind.split_once('.') else {
        return Err(DashscopeTaskError::UnsupportedKind(kind.to_owned()));
    };
    if service.is_empty() || action.is_empty() || action.contains('.') {
        return Err(DashscopeTaskError::UnsupportedKind(kind.to_owned()));
    }

    match (service, action) {
        ("image", "generation") => Ok(AsyncTaskKind::Image),
        ("video", "generation") => Ok(AsyncTaskKind::Video),
        (_, "image-synthesis") => Ok(AsyncTaskKind::Image),
        (_, "video-synthesis") => Ok(AsyncTaskKind::Video),
        _ => Err(DashscopeTaskError::UnsupportedKind(kind.to_owned())),
    }
}

fn validate_task_payload(kind: &str, payload: &Value) -> Result<(), DashscopeTaskError> {
    let Some(payload) = payload.as_object() else {
        return Err(DashscopeTaskError::InvalidPayload {
            kind: kind.to_owned(),
            reason: "payload 必须是 JSON 对象".to_owned(),
        });
    };
    if !payload.get("input").is_some_and(Value::is_object) {
        return Err(DashscopeTaskError::InvalidPayload {
            kind: kind.to_owned(),
            reason: "input 字段必须是 JSON 对象".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_provider_returns_dashscope_dto() {
        let provider = MockDashscopeProvider::new();
        let response = provider
            .generate_text(TextGenerationRequest {
                model: "qwen-plus".to_owned(),
                input: Input {
                    prompt: Some("hello".to_owned()),
                    messages: Vec::new(),
                },
                parameters: Parameters::default(),
            })
            .await
            .expect("响应成功");
        assert_eq!(response.output.text, "Mock DashScope response: hello");
    }

    #[tokio::test]
    async fn 克隆_provider_共享响应编号() {
        let provider = MockDashscopeProvider::new();
        let cloned = provider.clone();
        let request = || TextGenerationRequest {
            model: "qwen-plus".to_owned(),
            input: Input {
                prompt: Some("hello".to_owned()),
                messages: Vec::new(),
            },
            parameters: Parameters::default(),
        };

        let first = provider
            .generate_text(request())
            .await
            .expect("首次响应成功");
        let second = cloned.generate_text(request()).await.expect("克隆响应成功");
        assert_eq!(first.request_id, "dashscope-mock-1");
        assert_eq!(second.request_id, "dashscope-mock-2");
    }

    #[test]
    fn 任务生命周期映射为_dashscope_状态() {
        let cases = [
            (TaskState::Pending, TaskStatus::Pending),
            (TaskState::Running, TaskStatus::Running),
            (TaskState::Succeeded, TaskStatus::Succeeded),
            (TaskState::Failed, TaskStatus::Failed),
        ];

        for (state, expected) in cases {
            let response = AsyncTaskResponse::from_task(TaskSnapshot::new(
                "task-state",
                state,
                "dashscope.image.generation",
            ));
            assert_eq!(response.output.task_status, expected);
        }
    }

    #[test]
    fn 成功任务按图片和视频生成结果及用量() {
        let image = AsyncTaskResponse::from_task(
            TaskSnapshot::new(
                "image-task",
                TaskState::Succeeded,
                "dashscope.image.generation",
            )
            .with_result(serde_json::json!({"url": "/mock.png"})),
        );
        assert_eq!(image.output.results.as_ref().map(Vec::len), Some(1));
        assert_eq!(image.output.video_url, None);
        assert_eq!(image.usage, Some(serde_json::json!({"image_count": 1})));

        let video = AsyncTaskResponse::from_task(
            TaskSnapshot::new(
                "video-task",
                TaskState::Succeeded,
                "dashscope.video.generation",
            )
            .with_result(serde_json::json!({"video_url": "/mock.mp4"})),
        );
        assert_eq!(video.output.results, None);
        assert_eq!(video.output.video_url.as_deref(), Some("/mock.mp4"));
        assert_eq!(video.usage, Some(serde_json::json!({"video_count": 1})));
    }

    #[test]
    fn 失败任务生成平台错误字段() {
        let response = AsyncTaskResponse::from_task(
            TaskSnapshot::new(
                "failed-task",
                TaskState::Failed,
                "dashscope.video.generation",
            )
            .with_error("处理超时"),
        );

        assert_eq!(
            response.output.code.as_deref(),
            Some("InternalError.Timeout")
        );
        assert_eq!(response.output.message.as_deref(), Some("处理超时"));
        assert_eq!(response.usage, None);
    }

    #[test]
    fn 错误响应按_dashscope_字段往返序列化() {
        let response = ErrorResponse::task_not_found("missing-task");
        let value = serde_json::to_value(&response).expect("错误响应应可序列化");

        assert_eq!(value["request_id"], "mock-req-missing-task");
        assert_eq!(value["code"], "InvalidParameter");
        assert_eq!(value["message"], "unknown task_id: missing-task");
        assert_eq!(
            serde_json::from_value::<ErrorResponse>(value).expect("错误响应应可反序列化"),
            response
        );

        let internal = ErrorResponse::internal_error("队列不可用");
        assert_eq!(internal.code, "InternalError");
        assert!(internal.request_id.starts_with("mock-req-"));
    }

    #[test]
    fn 图片和视频任务返回强类型结果() {
        let service = MockDashscopeProvider::new();
        let image_payload = serde_json::json!({
            "model": "wanx-v1",
            "input": {"prompt": "cat"},
        });
        let video_payload = serde_json::json!({
            "model": "wan2.1-i2v",
            "input": {"img_url": "https://example.com/input.png"},
        });

        assert_eq!(
            service
                .process_task("dashscope.text2image.image-synthesis", &image_payload)
                .expect("图片任务应处理成功"),
            AsyncTaskResult::Image(ImageTaskResult {
                url: "/__assets/mock-image.png".to_owned(),
            })
        );
        assert_eq!(
            service
                .process_task("dashscope.image2video.video-synthesis", &video_payload)
                .expect("视频任务应处理成功"),
            AsyncTaskResult::Video(VideoTaskResult {
                video_url: "/__assets/mock-video.mp4".to_owned(),
            })
        );
    }

    #[test]
    fn 强类型任务结果可转换为状态存储_json() {
        let image = AsyncTaskResult::Image(ImageTaskResult {
            url: "/__assets/mock-image.png".to_owned(),
        });
        let video = AsyncTaskResult::Video(VideoTaskResult {
            video_url: "/__assets/mock-video.mp4".to_owned(),
        });

        assert_eq!(
            Value::from(image),
            serde_json::json!([{"url": "/__assets/mock-image.png"}])
        );
        assert_eq!(
            Value::from(video),
            serde_json::json!({"video_url": "/__assets/mock-video.mp4"})
        );
    }

    #[test]
    fn 无效_payload_返回_dashscope_专用错误() {
        let error = MockDashscopeProvider::new()
            .process_task(
                "dashscope.text2image.image-synthesis",
                &serde_json::json!({"model": "wanx-v1"}),
            )
            .expect_err("缺少 input 应失败");

        assert!(matches!(
            error,
            DashscopeTaskError::InvalidPayload { ref kind, .. }
                if kind == "dashscope.text2image.image-synthesis"
        ));
        assert!(error.to_string().contains("input 字段必须是 JSON 对象"));
    }

    #[test]
    fn 未知任务不会因名称包含媒体字样而误识别() {
        let service = MockDashscopeProvider::new();
        let payload = serde_json::json!({"input": {"prompt": "test"}});

        for kind in [
            "dashscope.unknown.image-generation",
            "dashscope.unknown.video-generation",
            "other.text2image.image-synthesis",
        ] {
            assert_eq!(
                service
                    .process_task(kind, &payload)
                    .expect_err("未知任务应失败"),
                DashscopeTaskError::UnsupportedKind(kind.to_owned())
            );
        }
    }
}
