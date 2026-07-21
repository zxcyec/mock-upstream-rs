//! 智谱 GLM 原生协议的 DTO 和 mock 实现。

use crate::ProviderError;
use crate::assets;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Value::String(content.into()),
            reasoning_content: None,
            extra: HashMap::new(),
        }
    }

    pub fn text_content(&self) -> String {
        match &self.content {
            Value::String(text) => text.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
            value => value.to_string(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub r#type: String,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatResponse {
    pub id: String,
    pub request_id: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// 将完整智谱聊天响应拆分为兼容聊天补全协议的数据块。
///
/// 返回值不包含 SSE 编码和结束标记。
pub fn chat_completion_stream_chunks(response: &ChatResponse, include_usage: bool) -> Vec<Value> {
    let message = response.choices.first().map(|choice| &choice.message);
    let reasoning = message
        .and_then(|message| message.reasoning_content.as_deref())
        .unwrap_or_default();
    let content = message.map(ChatMessage::text_content).unwrap_or_default();
    let chunk = |delta: Value, finish_reason: Value| {
        serde_json::json!({
            "id": response.id,
            "object": "chat.completion.chunk",
            "created": response.created,
            "model": response.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
        })
    };
    let mut chunks = vec![chunk(serde_json::json!({"role": "assistant"}), Value::Null)];
    chunks.extend(
        reasoning
            .split_inclusive(char::is_whitespace)
            .filter(|token| !token.is_empty())
            .map(|token| chunk(serde_json::json!({"reasoning_content": token}), Value::Null)),
    );
    chunks.extend(
        content
            .split_inclusive(char::is_whitespace)
            .filter(|token| !token.is_empty())
            .map(|token| chunk(serde_json::json!({"content": token}), Value::Null)),
    );
    chunks.push(chunk(serde_json::json!({}), serde_json::json!("stop")));
    if include_usage {
        chunks.push(serde_json::json!({
            "id": response.id,
            "object": "chat.completion.chunk",
            "created": response.created,
            "model": response.model,
            "choices": [],
            "usage": response.usage,
        }));
    }
    chunks
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenerationRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default = "default_one")]
    pub n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenerationResponse {
    pub created: i64,
    pub data: Vec<ImageData>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideoGenerationRequest {
    #[serde(default = "default_video_model")]
    pub model: String,
    pub prompt: String,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VideoSubmitResponse {
    pub request_id: String,
    pub id: String,
    pub model: String,
    pub task_status: ZhipuTaskStatus,
}

/// 智谱平台错误响应。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorDetail {
    pub code: String,
    pub message: String,
}

impl ErrorResponse {
    /// 创建异步任务不存在错误。
    pub fn task_not_found(id: &str) -> Self {
        Self {
            error: ErrorDetail {
                code: "1211".to_owned(),
                message: format!("unknown task id: {id}"),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ZhipuTaskStatus {
    Processing,
    Success,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AsyncResultResponse {
    pub id: String,
    pub model: String,
    pub request_id: String,
    pub task_status: ZhipuTaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_result: Option<Vec<VideoResult>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VideoResult {
    pub url: String,
    pub cover_image_url: String,
}

/// 平台无关的任务生命周期，用于生成智谱异步结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// 智谱异步结果所需的最小任务快照。
#[derive(Debug, Clone)]
pub struct TaskSnapshot {
    pub id: String,
    pub state: TaskState,
    pub kind: String,
    pub result: Option<Value>,
}

impl TaskSnapshot {
    pub fn new(id: impl Into<String>, state: TaskState, kind: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            state,
            kind: kind.into(),
            result: None,
        }
    }

    pub fn with_result(mut self, result: Value) -> Self {
        self.result = Some(result);
        self
    }
}

impl From<TaskState> for ZhipuTaskStatus {
    fn from(state: TaskState) -> Self {
        match state {
            TaskState::Pending | TaskState::Running => Self::Processing,
            TaskState::Succeeded => Self::Success,
            TaskState::Failed => Self::Fail,
        }
    }
}

impl AsyncResultResponse {
    /// 将任务快照转换为智谱原生异步结果。
    pub fn from_task(snapshot: TaskSnapshot) -> Self {
        let video_result = snapshot.result.and_then(|result| {
            result
                .get("video_result")
                .cloned()
                .and_then(|value| serde_json::from_value(value).ok())
        });
        let model = snapshot
            .kind
            .strip_prefix("zhipu.video:")
            .unwrap_or("cogvideox")
            .to_owned();

        Self {
            request_id: format!("mock-req-{}", snapshot.id),
            id: snapshot.id,
            model,
            task_status: snapshot.state.into(),
            video_result,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MockZhipuProvider {
    response_prefix: String,
    reasoning_text: String,
    sequence: Arc<AtomicU64>,
}

impl Default for MockZhipuProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl MockZhipuProvider {
    pub fn new() -> Self {
        Self {
            response_prefix: "Mock response: ".to_owned(),
            reasoning_text: "Mock reasoning: thinking step by step before answering.".to_owned(),
            sequence: Arc::new(AtomicU64::new(1)),
        }
    }

    fn next_id(&self) -> String {
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("zhipu-mock-{sequence}")
    }

    /// 处理智谱聊天补全请求。
    pub async fn chat_completion(
        &self,
        request: ChatRequest,
    ) -> Result<ChatResponse, ProviderError> {
        validate_model_and_text(&request.model, !request.messages.is_empty())?;
        let prompt = request
            .messages
            .iter()
            .rev()
            .find(|message| message.role == "user")
            .or_else(|| request.messages.last())
            .map(ChatMessage::text_content)
            .unwrap_or_default();
        let content = format!("{}{prompt}", self.response_prefix);
        let reasoning = request.model.contains("thinking")
            || request.model.contains("reasoner")
            || request
                .thinking
                .as_ref()
                .is_some_and(|thinking| thinking.r#type == "enabled");
        let prompt_tokens = request
            .messages
            .iter()
            .map(ChatMessage::text_content)
            .map(|text| token_count(&text))
            .sum();
        let reasoning_tokens = if reasoning {
            token_count(&self.reasoning_text)
        } else {
            0
        };
        let completion_tokens = token_count(&content).saturating_add(reasoning_tokens);
        let id = self.next_id();
        Ok(ChatResponse {
            id: id.clone(),
            request_id: id,
            created: Utc::now().timestamp(),
            model: request.model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_owned(),
                    content: Value::String(content),
                    reasoning_content: reasoning.then(|| self.reasoning_text.clone()),
                    extra: HashMap::new(),
                },
                finish_reason: "stop".to_owned(),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            extra: HashMap::new(),
        })
    }
    /// 处理智谱图像生成请求。
    pub async fn generate_images(
        &self,
        request: ImageGenerationRequest,
    ) -> Result<ImageGenerationResponse, ProviderError> {
        validate_model_and_text(&request.model, !request.prompt.trim().is_empty())?;
        let base64 = request.response_format.as_deref() == Some("b64_json");
        let data = (0..request.n.max(1))
            .map(|_| ImageData {
                url: (!base64).then(|| "/__assets/mock-image.png".to_owned()),
                b64_json: base64.then(assets::png_base64),
            })
            .collect();
        Ok(ImageGenerationResponse {
            created: Utc::now().timestamp(),
            data,
        })
    }
    /// 提交智谱视频生成任务。
    pub async fn submit_video(
        &self,
        request: VideoGenerationRequest,
    ) -> Result<VideoSubmitResponse, ProviderError> {
        validate_model_and_text(&request.model, !request.prompt.trim().is_empty())?;
        let id = self.next_id();
        Ok(VideoSubmitResponse {
            request_id: format!("mock-req-{id}"),
            id,
            model: request.model,
            task_status: ZhipuTaskStatus::Processing,
        })
    }

    /// 生成智谱异步视频任务完成后的平台结果。
    pub fn video_task_result(&self) -> Value {
        serde_json::json!({
            "video_result": [{
                "url": "/__assets/mock-video.mp4",
                "cover_image_url": "/__assets/mock-image.png"
            }]
        })
    }
}

fn validate_model_and_text(model: &str, has_text: bool) -> Result<(), ProviderError> {
    if model.trim().is_empty() {
        return Err(ProviderError::EmptyModel);
    }
    if !has_text {
        return Err(ProviderError::EmptyMessages);
    }
    Ok(())
}

fn token_count(text: &str) -> u32 {
    text.split_whitespace().count().min(u32::MAX as usize) as u32
}

fn default_one() -> u32 {
    1
}

fn default_video_model() -> String {
    "cogvideox".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn chat_返回智谱标识和推理内容() {
        let response = MockZhipuProvider::new()
            .chat_completion(ChatRequest {
                model: "glm-5-thinking".to_owned(),
                messages: vec![ChatMessage::text("user", "hello")],
                stream: false,
                stream_options: None,
                thinking: None,
                extra: HashMap::new(),
            })
            .await
            .expect("生成成功");
        assert_eq!(response.id, response.request_id);
        assert!(response.choices[0].message.reasoning_content.is_some());
    }

    #[tokio::test]
    async fn chat_响应可拆分为兼容流式数据块() {
        let response = MockZhipuProvider::new()
            .chat_completion(ChatRequest {
                model: "glm-5-thinking".to_owned(),
                messages: vec![ChatMessage::text("user", "hello stream")],
                stream: true,
                stream_options: Some(StreamOptions {
                    include_usage: true,
                }),
                thinking: None,
                extra: HashMap::new(),
            })
            .await
            .expect("响应生成成功");
        let chunks = chat_completion_stream_chunks(&response, true);

        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(
            chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
            "stop"
        );
        assert_eq!(
            chunks.last().expect("应有用量块")["choices"],
            serde_json::json!([])
        );
        assert_eq!(
            chunks.last().expect("应有用量块")["usage"],
            serde_json::json!(response.usage)
        );
        let streamed_content = chunks
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(streamed_content, response.choices[0].message.text_content());
        assert!(
            chunks
                .iter()
                .any(|chunk| { chunk["choices"][0]["delta"]["reasoning_content"].is_string() })
        );
    }

    #[tokio::test]
    async fn 图片支持_url_和_base64() {
        let provider = MockZhipuProvider::new();
        for format in [None, Some("b64_json".to_owned())] {
            let response = provider
                .generate_images(ImageGenerationRequest {
                    model: "cogview-4".to_owned(),
                    prompt: "test".to_owned(),
                    n: 1,
                    response_format: format,
                    extra: HashMap::new(),
                })
                .await
                .expect("生成成功");
            assert!(response.data[0].url.is_some() || response.data[0].b64_json.is_some());
        }
    }

    #[test]
    fn 任务生命周期映射为智谱状态() {
        let cases = [
            (TaskState::Pending, ZhipuTaskStatus::Processing),
            (TaskState::Running, ZhipuTaskStatus::Processing),
            (TaskState::Succeeded, ZhipuTaskStatus::Success),
            (TaskState::Failed, ZhipuTaskStatus::Fail),
        ];

        for (state, expected) in cases {
            let response = AsyncResultResponse::from_task(TaskSnapshot::new(
                "zhipu-task",
                state,
                "zhipu.video:cogvideox-3",
            ));
            assert_eq!(response.task_status, expected);
            assert_eq!(response.model, "cogvideox-3");
        }
    }

    #[test]
    fn 成功任务提取视频结果() {
        let response = AsyncResultResponse::from_task(
            TaskSnapshot::new("zhipu-task", TaskState::Succeeded, "zhipu.video:cogvideox")
                .with_result(serde_json::json!({
                    "video_result": [{
                        "url": "/mock.mp4",
                        "cover_image_url": "/mock.png"
                    }]
                })),
        );

        assert_eq!(response.request_id, "mock-req-zhipu-task");
        assert_eq!(response.video_result.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            response
                .video_result
                .as_ref()
                .map(|items| items[0].url.as_str()),
            Some("/mock.mp4")
        );
    }

    #[test]
    fn 非智谱任务类型使用默认模型() {
        let response = AsyncResultResponse::from_task(TaskSnapshot::new(
            "zhipu-task",
            TaskState::Running,
            "unknown",
        ));

        assert_eq!(response.model, "cogvideox");
    }

    #[test]
    fn 任务不存在错误按智谱字段往返序列化() {
        let response = ErrorResponse::task_not_found("missing-task");
        let value = serde_json::to_value(&response).expect("错误响应应可序列化");

        assert_eq!(value["error"]["code"], "1211");
        assert_eq!(value["error"]["message"], "unknown task id: missing-task");
        assert_eq!(
            serde_json::from_value::<ErrorResponse>(value).expect("错误响应应可反序列化"),
            response
        );
    }

    #[test]
    fn 异步视频结果由智谱_service_生成() {
        let result = MockZhipuProvider::new().video_task_result();
        assert_eq!(result["video_result"][0]["url"], "/__assets/mock-video.mp4");
        assert_eq!(
            result["video_result"][0]["cover_image_url"],
            "/__assets/mock-image.png"
        );
    }
}
