//! OpenAI 兼容协议的 DTO 和 mock 实现。

use crate::ProviderError;
use crate::assets;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// OpenAI 兼容错误响应信封。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

impl ErrorResponse {
    /// 使用错误类型和消息创建不带平台错误码的响应。
    pub fn new(error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                code: None,
            },
        }
    }

    /// 为响应补充平台错误码。
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.error.code = Some(code.into());
        self
    }
}

/// OpenAI 兼容错误详情。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: Option<String>,
}

/// OpenAI 聊天补全请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ChatCompletionRequest {
    /// 创建最小聊天请求。
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            ..Self::default()
        }
    }
}

/// OpenAI 聊天消息。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: Value,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ChatMessage {
    /// 创建纯文本消息。
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Value::String(content.into()),
            name: None,
            reasoning_content: None,
            extra: HashMap::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::text("user", content)
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::text("system", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::text("assistant", content)
    }

    /// 提取纯文本或多模态数组中的文本。
    pub fn text_content(&self) -> String {
        match &self.content {
            Value::String(value) => value.clone(),
            Value::Array(items) => items
                .iter()
                .filter_map(|item| item.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
            value => value.to_string(),
        }
    }
}

/// OpenAI 聊天补全响应。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(default)]
    pub usage: Usage,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    #[serde(default)]
    pub finish_reason: String,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    #[serde(default)]
    pub prompt_tokens_details: PromptTokensDetails,
    pub completion_tokens: u32,
    #[serde(default)]
    pub completion_tokens_details: CompletionTokensDetails,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompletionTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
    #[serde(default)]
    pub audio_tokens: u32,
    #[serde(default)]
    pub accepted_prediction_tokens: u32,
    #[serde(default)]
    pub rejected_prediction_tokens: u32,
}

/// OpenAI 流式响应数据块。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatDelta {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// 将完整聊天补全响应拆分为 OpenAI 流式数据块。
///
/// 返回值只描述协议数据，不包含 SSE 编码和结束标记。
pub fn chat_completion_stream_chunks(
    response: &ChatCompletionResponse,
    include_usage: bool,
) -> Vec<ChatCompletionChunk> {
    let content = response
        .choices
        .first()
        .map(|choice| choice.message.text_content())
        .unwrap_or_default();
    let reasoning = response
        .choices
        .first()
        .and_then(|choice| choice.message.reasoning_content.as_deref())
        .unwrap_or_default();
    let chunk = |delta: ChatDelta, finish_reason: Option<String>| ChatCompletionChunk {
        id: response.id.clone(),
        object: "chat.completion.chunk".to_owned(),
        created: response.created,
        model: response.model.clone(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason,
        }],
        usage: None,
    };

    let mut chunks = vec![chunk(
        ChatDelta {
            role: Some("assistant".to_owned()),
            content: None,
            reasoning_content: None,
        },
        None,
    )];
    chunks.extend(
        reasoning
            .split_inclusive(char::is_whitespace)
            .filter(|token| !token.is_empty())
            .map(|token| {
                chunk(
                    ChatDelta {
                        role: None,
                        content: None,
                        reasoning_content: Some(token.to_owned()),
                    },
                    None,
                )
            }),
    );
    chunks.extend(
        content
            .split_inclusive(char::is_whitespace)
            .filter(|token| !token.is_empty())
            .map(|token| {
                chunk(
                    ChatDelta {
                        role: None,
                        content: Some(token.to_owned()),
                        reasoning_content: None,
                    },
                    None,
                )
            }),
    );
    chunks.push(chunk(
        ChatDelta {
            role: None,
            content: None,
            reasoning_content: None,
        },
        Some("stop".to_owned()),
    ));
    if include_usage {
        chunks.push(ChatCompletionChunk {
            id: response.id.clone(),
            object: "chat.completion.chunk".to_owned(),
            created: response.created,
            model: response.model.clone(),
            choices: Vec::new(),
            usage: Some(response.usage.clone()),
        });
    }
    chunks
}

/// OpenAI 模型描述 DTO。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

/// Responses API 请求；`input` 同时支持纯文本和消息数组。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ResponsesRequest {
    pub fn text(model: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            input: Value::String(input.into()),
            stream: false,
            instructions: None,
            reasoning: None,
            temperature: None,
            max_output_tokens: None,
            extra: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReasoningConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: String,
    pub created_at: i64,
    pub status: String,
    pub model: String,
    pub output: Vec<ResponseOutputItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
    pub usage: ResponsesUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ResponseOutputItem {
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        summary: Vec<ReasoningSummary>,
    },
    #[serde(rename = "message")]
    Message {
        id: String,
        status: String,
        role: String,
        content: Vec<ResponseContent>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReasoningSummary {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponseContent {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
    #[serde(default)]
    pub annotations: Vec<Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponsesUsage {
    pub input_tokens: u32,
    #[serde(default)]
    pub input_tokens_details: InputTokensDetails,
    pub output_tokens: u32,
    #[serde(default)]
    pub output_tokens_details: OutputTokensDetails,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct InputTokensDetails {
    #[serde(default)]
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct OutputTokensDetails {
    #[serde(default)]
    pub reasoning_tokens: u32,
}

/// Responses API 的具名流式事件。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResponsesStreamEvent {
    pub event: String,
    pub data: Value,
}

/// 将完整 Responses 响应拆分为具名协议事件。
///
/// 每个事件的数据都包含协议要求的 `type` 和递增序号，但不包含 SSE 文本编码。
pub fn responses_stream_events(response: &ResponsesResponse) -> Vec<ResponsesStreamEvent> {
    let mut in_progress = response.clone();
    in_progress.status = "in_progress".to_owned();
    let mut events = vec![
        (
            "response.created",
            serde_json::json!({"response": in_progress.clone()}),
        ),
        (
            "response.in_progress",
            serde_json::json!({"response": in_progress}),
        ),
    ];

    for (output_index, item) in response.output.iter().enumerate() {
        events.push((
            "response.output_item.added",
            serde_json::json!({"output_index": output_index, "item": item}),
        ));
        match item {
            ResponseOutputItem::Reasoning { id, summary } => {
                for (summary_index, summary) in summary.iter().enumerate() {
                    events.push((
                        "response.reasoning_summary_text.delta",
                        serde_json::json!({
                            "item_id": id,
                            "output_index": output_index,
                            "summary_index": summary_index,
                            "delta": summary.text,
                        }),
                    ));
                }
            }
            ResponseOutputItem::Message { id, content, .. } => {
                for (content_index, content) in content.iter().enumerate() {
                    events.push((
                        "response.output_text.delta",
                        serde_json::json!({
                            "item_id": id,
                            "output_index": output_index,
                            "content_index": content_index,
                            "delta": content.text,
                        }),
                    ));
                    events.push((
                        "response.output_text.done",
                        serde_json::json!({
                            "item_id": id,
                            "output_index": output_index,
                            "content_index": content_index,
                            "text": content.text,
                        }),
                    ));
                }
            }
        }
        events.push((
            "response.output_item.done",
            serde_json::json!({"output_index": output_index, "item": item}),
        ));
    }
    events.push((
        "response.completed",
        serde_json::json!({"response": response}),
    ));

    events
        .into_iter()
        .enumerate()
        .map(|(sequence_number, (event, mut data))| {
            if let Value::Object(object) = &mut data {
                object.insert("type".to_owned(), Value::String(event.to_owned()));
                object.insert(
                    "sequence_number".to_owned(),
                    serde_json::json!(sequence_number),
                );
            }
            ResponsesStreamEvent {
                event: event.to_owned(),
                data,
            }
        })
        .collect()
}

/// Embeddings API 请求和响应。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingsRequest {
    pub model: String,
    pub input: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingsResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingsUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingData {
    pub object: String,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingsUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

/// 图像生成请求。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    #[serde(default = "default_image_model")]
    pub model: String,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// 图像编辑请求；`image` 和 `mask` 代表 multipart 文件内容或调用方定义的引用。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageEditRequest {
    pub image: Value,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<Value>,
    #[serde(default = "default_image_model")]
    pub model: String,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
}

/// 图像变体请求。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageVariationRequest {
    pub image: Value,
    #[serde(default = "default_image_model")]
    pub model: String,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImagesResponse {
    pub created: i64,
    pub data: Vec<ImageData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ImageUsage>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageUsage {
    pub input_tokens: u32,
    pub input_tokens_details: ImageTokenDetails,
    pub output_tokens: u32,
    pub output_tokens_details: ImageTokenDetails,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageTokenDetails {
    pub image_tokens: u32,
    pub text_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

/// 视频生成和编辑 DTO；OpenAI 兼容实现复用同步媒体响应形状。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideoGenerationRequest {
    pub prompt: String,
    #[serde(default = "default_video_model")]
    pub model: String,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideoEditRequest {
    pub video: Value,
    pub prompt: String,
    #[serde(default = "default_video_model")]
    pub model: String,
    #[serde(default = "default_n")]
    pub n: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideosResponse {
    pub created: i64,
    pub data: Vec<VideoData>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideoData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
}

/// 语音合成请求与二进制响应描述。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioSpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioSpeechResponse {
    pub content_type: String,
    pub data: Vec<u8>,
}

/// 音频转写请求；文件内容在 provider 层保持为字节数组。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioTranscriptionRequest {
    pub file: Vec<u8>,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioTranscriptionResponse {
    pub text: String,
}

/// 常见 SDK 命名的兼容别名。
pub type ResponseRequest = ResponsesRequest;
pub type ResponseResponse = ResponsesResponse;
pub type EmbeddingRequest = EmbeddingsRequest;
pub type EmbeddingResponse = EmbeddingsResponse;
pub type ImageGenerationResponse = ImagesResponse;
pub type ImageEditResponse = ImagesResponse;
pub type ImageVariationResponse = ImagesResponse;
pub type VideoGenerationResponse = VideosResponse;
pub type VideoEditResponse = VideosResponse;
pub type SpeechRequest = AudioSpeechRequest;
pub type SpeechResponse = AudioSpeechResponse;
pub type TranscriptionRequest = AudioTranscriptionRequest;
pub type TranscriptionResponse = AudioTranscriptionResponse;

/// 不访问网络的确定性 OpenAI mock。
#[derive(Debug)]
pub struct MockOpenAiProvider {
    models: Arc<Vec<ModelInfo>>,
    response_prefix: String,
    sequence: Arc<AtomicU64>,
    strict_models: bool,
}

impl Default for MockOpenAiProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for MockOpenAiProvider {
    fn clone(&self) -> Self {
        Self {
            models: Arc::clone(&self.models),
            response_prefix: self.response_prefix.clone(),
            sequence: Arc::clone(&self.sequence),
            strict_models: self.strict_models,
        }
    }
}

impl MockOpenAiProvider {
    /// 创建带有常用模型的 mock。
    pub fn new() -> Self {
        Self {
            models: Arc::new(vec![
                model("gpt-5.5"),
                model("gpt-5.4"),
                model("gpt-4o-mini"),
                model("gpt-4o"),
                model("deepseek-v3.1"),
                model("deepseek-reasoner"),
                model("qwen-turbo-thinking"),
                model("claude-fable-5"),
                model("gemini-3.1-pro"),
                model("gemini-3.1-flash-tts-preview"),
                model("glm-5.2"),
                model("MiniMax-Hailuo-2.3"),
                model("gpt-image-1"),
                model("gpt-image-2"),
                model("wan2.6-t2i"),
                model("wan2.7-t2v"),
                model("wan2.7-i2v"),
                model("gpt-4o-mini-tts"),
                model("mock-chat"),
            ]),
            response_prefix: "Mock response: ".to_owned(),
            sequence: Arc::new(AtomicU64::new(1)),
            strict_models: false,
        }
    }

    pub fn with_response_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.response_prefix = prefix.into();
        self
    }

    pub fn with_models(mut self, models: Vec<ModelInfo>) -> Self {
        self.models = Arc::new(models);
        self
    }

    pub fn with_strict_models(mut self, strict: bool) -> Self {
        self.strict_models = strict;
        self
    }

    pub fn model_list(&self) -> &[ModelInfo] {
        self.models.as_slice()
    }

    /// 调用 Responses API mock。
    pub async fn responses(
        &self,
        request: ResponsesRequest,
    ) -> Result<ResponsesResponse, ProviderError> {
        self.create_response(request).await
    }

    /// 调用 Embeddings API mock。
    pub async fn embeddings(
        &self,
        request: EmbeddingsRequest,
    ) -> Result<EmbeddingsResponse, ProviderError> {
        self.create_embeddings(request).await
    }

    pub async fn image_generation(
        &self,
        request: ImageGenerationRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        self.generate_images(request).await
    }

    /// 与 HTTP 路径命名一致的图像生成别名。
    pub async fn images_generations(
        &self,
        request: ImageGenerationRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        self.image_generation(request).await
    }

    pub async fn image_edit(
        &self,
        request: ImageEditRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        self.edit_images(request).await
    }

    /// 与 HTTP 路径命名一致的图像编辑别名。
    pub async fn images_edits(
        &self,
        request: ImageEditRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        self.image_edit(request).await
    }

    pub async fn image_variation(
        &self,
        request: ImageVariationRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        self.vary_images(request).await
    }

    /// 与 HTTP 路径命名一致的图像变体别名。
    pub async fn images_variations(
        &self,
        request: ImageVariationRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        self.image_variation(request).await
    }

    pub async fn video_generation(
        &self,
        request: VideoGenerationRequest,
    ) -> Result<VideosResponse, ProviderError> {
        self.generate_videos(request).await
    }

    /// 与 HTTP 路径命名一致的视频生成别名。
    pub async fn videos_generations(
        &self,
        request: VideoGenerationRequest,
    ) -> Result<VideosResponse, ProviderError> {
        self.video_generation(request).await
    }

    pub async fn video_edit(
        &self,
        request: VideoEditRequest,
    ) -> Result<VideosResponse, ProviderError> {
        self.edit_videos(request).await
    }

    /// 与 HTTP 路径命名一致的视频编辑别名。
    pub async fn videos_edits(
        &self,
        request: VideoEditRequest,
    ) -> Result<VideosResponse, ProviderError> {
        self.video_edit(request).await
    }

    pub async fn audio_speech(
        &self,
        request: AudioSpeechRequest,
    ) -> Result<AudioSpeechResponse, ProviderError> {
        self.synthesize_speech(request).await
    }

    pub async fn audio_transcription(
        &self,
        request: AudioTranscriptionRequest,
    ) -> Result<AudioTranscriptionResponse, ProviderError> {
        self.transcribe_audio(request).await
    }

    /// 与 HTTP 路径命名一致的音频转写别名。
    pub async fn audio_transcriptions(
        &self,
        request: AudioTranscriptionRequest,
    ) -> Result<AudioTranscriptionResponse, ProviderError> {
        self.audio_transcription(request).await
    }

    fn next_id(&self) -> String {
        let number = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("chatcmpl-mock-{number}")
    }

    fn next_resource_id(&self, prefix: &str) -> String {
        let number = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-mock-{number}")
    }
}

fn model(id: &str) -> ModelInfo {
    ModelInfo {
        id: id.to_owned(),
        object: "model".to_owned(),
        created: Utc::now().timestamp(),
        owned_by: "mock-upstream".to_owned(),
    }
}

impl MockOpenAiProvider {
    /// 处理聊天补全请求。
    pub async fn chat_completion(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ProviderError> {
        if request.model.trim().is_empty() {
            return Err(ProviderError::EmptyModel);
        }
        if request.messages.is_empty() {
            return Err(ProviderError::EmptyMessages);
        }
        if self.strict_models && !self.models.iter().any(|item| item.id == request.model) {
            return Err(ProviderError::UnsupportedModel(request.model));
        }

        let prompt = request
            .messages
            .iter()
            .rev()
            .find(|message| message.role == "user")
            .or_else(|| request.messages.last())
            .map(ChatMessage::text_content)
            .unwrap_or_default();
        let content = format!("{}{}", self.response_prefix, prompt);
        let reasoning = wants_reasoning(&request);
        let reasoning_tokens = if reasoning {
            token_count(MOCK_REASONING_TEXT)
        } else {
            0
        };
        let prompt_tokens = request
            .messages
            .iter()
            .map(|message| message.text_content().split_whitespace().count() as u32)
            .sum();
        let completion_tokens = token_count(&content).saturating_add(reasoning_tokens);
        let mut message = ChatMessage::assistant(content);
        message.reasoning_content = reasoning.then(|| MOCK_REASONING_TEXT.to_owned());
        Ok(ChatCompletionResponse {
            id: self.next_id(),
            object: "chat.completion".to_owned(),
            created: Utc::now().timestamp(),
            model: request.model,
            choices: vec![ChatChoice {
                index: 0,
                message,
                finish_reason: "stop".to_owned(),
                extra: HashMap::new(),
            }],
            usage: Usage {
                prompt_tokens,
                prompt_tokens_details: PromptTokensDetails::default(),
                completion_tokens,
                completion_tokens_details: CompletionTokensDetails {
                    reasoning_tokens,
                    ..CompletionTokensDetails::default()
                },
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            extra: HashMap::new(),
        })
    }
}

impl MockOpenAiProvider {
    /// 返回可用模型列表。
    pub fn models(&self) -> ModelsResponse {
        ModelsResponse {
            object: "list".to_owned(),
            data: self.models.as_ref().clone(),
        }
    }
}

impl MockOpenAiProvider {
    /// 处理 Responses API 请求。
    pub async fn create_response(
        &self,
        request: ResponsesRequest,
    ) -> Result<ResponsesResponse, ProviderError> {
        validate_model(self, &request.model)?;
        let prompt = response_input_text(&request.input);
        if prompt.trim().is_empty() {
            return Err(ProviderError::EmptyMessages);
        }

        let id = self.next_resource_id("resp");
        let text = format!("{}{}", self.response_prefix, prompt.trim());
        let input_tokens = token_count(&prompt);
        let mut output_tokens = token_count(&text);
        let reasoning_tokens = request.reasoning.as_ref().map_or(0, |_| 5);
        output_tokens = output_tokens.saturating_add(reasoning_tokens);
        let mut output = Vec::new();
        if request.reasoning.is_some() {
            output.push(ResponseOutputItem::Reasoning {
                id: format!("{id}-rs"),
                summary: vec![ReasoningSummary {
                    kind: "summary_text".to_owned(),
                    text: "Mock reasoning summary.".to_owned(),
                }],
            });
        }
        output.push(ResponseOutputItem::Message {
            id: format!("{id}-msg"),
            status: "completed".to_owned(),
            role: "assistant".to_owned(),
            content: vec![ResponseContent {
                kind: "output_text".to_owned(),
                text,
                annotations: Vec::new(),
            }],
        });
        Ok(ResponsesResponse {
            id,
            object: "response".to_owned(),
            created_at: Utc::now().timestamp(),
            status: "completed".to_owned(),
            model: request.model,
            output,
            error: None,
            usage: ResponsesUsage {
                input_tokens,
                input_tokens_details: InputTokensDetails::default(),
                output_tokens,
                output_tokens_details: OutputTokensDetails { reasoning_tokens },
                total_tokens: input_tokens.saturating_add(output_tokens),
            },
        })
    }
}

impl MockOpenAiProvider {
    /// 生成向量表示。
    pub async fn create_embeddings(
        &self,
        request: EmbeddingsRequest,
    ) -> Result<EmbeddingsResponse, ProviderError> {
        validate_model(self, &request.model)?;
        let inputs = embedding_inputs(&request.input);
        if inputs.is_empty() {
            return Err(ProviderError::EmptyMessages);
        }
        let dimensions = request.dimensions.unwrap_or(8).clamp(1, 3_072);
        let prompt_tokens = inputs.iter().map(|input| token_count(input)).sum();
        Ok(EmbeddingsResponse {
            object: "list".to_owned(),
            data: inputs
                .iter()
                .enumerate()
                .map(|(index, input)| EmbeddingData {
                    object: "embedding".to_owned(),
                    index,
                    embedding: deterministic_embedding(input, dimensions),
                })
                .collect(),
            model: request.model,
            usage: EmbeddingsUsage {
                prompt_tokens,
                total_tokens: prompt_tokens,
            },
        })
    }
}

impl MockOpenAiProvider {
    /// 生成图像。
    pub async fn generate_images(
        &self,
        request: ImageGenerationRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        validate_media(&request.model, &request.prompt)?;
        Ok(mock_images(
            &request.model,
            request.n,
            request.response_format.as_deref(),
            Some(request.prompt),
            request.quality,
            request.size,
        ))
    }
}

impl MockOpenAiProvider {
    /// 编辑图像。
    pub async fn edit_images(
        &self,
        request: ImageEditRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        validate_media(&request.model, &request.prompt)?;
        Ok(mock_images(
            &request.model,
            request.n,
            request.response_format.as_deref(),
            Some(request.prompt),
            None,
            request.size,
        ))
    }
}

impl MockOpenAiProvider {
    /// 生成图像变体。
    pub async fn vary_images(
        &self,
        request: ImageVariationRequest,
    ) -> Result<ImagesResponse, ProviderError> {
        validate_model(self, &request.model)?;
        Ok(mock_images(
            &request.model,
            request.n,
            request.response_format.as_deref(),
            None,
            None,
            request.size,
        ))
    }
}

impl MockOpenAiProvider {
    /// 生成视频。
    pub async fn generate_videos(
        &self,
        request: VideoGenerationRequest,
    ) -> Result<VideosResponse, ProviderError> {
        validate_media(&request.model, &request.prompt)?;
        Ok(mock_videos(request.n, request.response_format.as_deref()))
    }
}

impl MockOpenAiProvider {
    /// 编辑视频。
    pub async fn edit_videos(
        &self,
        request: VideoEditRequest,
    ) -> Result<VideosResponse, ProviderError> {
        validate_media(&request.model, &request.prompt)?;
        Ok(mock_videos(request.n, request.response_format.as_deref()))
    }
}

impl MockOpenAiProvider {
    /// 合成语音。
    pub async fn synthesize_speech(
        &self,
        request: AudioSpeechRequest,
    ) -> Result<AudioSpeechResponse, ProviderError> {
        validate_media(&request.model, &request.input)?;
        if request.voice.trim().is_empty() {
            return Err(ProviderError::Internal("语音角色不能为空".to_owned()));
        }
        Ok(AudioSpeechResponse {
            content_type: "audio/wav".to_owned(),
            data: assets::wav().to_vec(),
        })
    }
}

impl MockOpenAiProvider {
    /// 转写音频。
    pub async fn transcribe_audio(
        &self,
        request: AudioTranscriptionRequest,
    ) -> Result<AudioTranscriptionResponse, ProviderError> {
        validate_model(self, &request.model)?;
        if request.file.is_empty() {
            return Err(ProviderError::EmptyMessages);
        }
        Ok(AudioTranscriptionResponse {
            text: self.response_prefix.trim_end().to_owned(),
        })
    }
}

fn default_n() -> u32 {
    1
}

fn default_image_model() -> String {
    "mock-image".to_owned()
}

fn default_video_model() -> String {
    "mock-video".to_owned()
}

fn validate_model(provider: &MockOpenAiProvider, model: &str) -> Result<(), ProviderError> {
    if model.trim().is_empty() {
        return Err(ProviderError::EmptyModel);
    }
    if provider.strict_models && !provider.models.iter().any(|item| item.id == model) {
        return Err(ProviderError::UnsupportedModel(model.to_owned()));
    }
    Ok(())
}

fn validate_media(model: &str, prompt: &str) -> Result<(), ProviderError> {
    if model.trim().is_empty() {
        return Err(ProviderError::EmptyModel);
    }
    if prompt.trim().is_empty() {
        return Err(ProviderError::EmptyMessages);
    }
    Ok(())
}

fn response_input_text(input: &Value) -> String {
    match input {
        Value::String(text) => text.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| item.get("content"))
            .flat_map(|content| match content {
                Value::String(text) => vec![text.clone()],
                Value::Array(parts) => parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(Value::as_str).map(str::to_owned))
                    .collect(),
                _ => Vec::new(),
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn embedding_inputs(input: &Value) -> Vec<String> {
    match input {
        Value::String(text) => vec![text.clone()],
        Value::Array(values) => values
            .iter()
            .filter_map(|value| value.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn token_count(text: &str) -> u32 {
    text.split_whitespace().count().min(u32::MAX as usize) as u32
}

const MOCK_REASONING_TEXT: &str = "Mock reasoning: thinking step by step before answering.";

fn wants_reasoning(request: &ChatCompletionRequest) -> bool {
    request.model.contains("thinking")
        || request.model.contains("reasoner")
        || request
            .extra
            .get("enable_thinking")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || request
            .extra
            .get("thinking")
            .and_then(|thinking| thinking.get("type"))
            .and_then(Value::as_str)
            == Some("enabled")
}

fn deterministic_embedding(text: &str, dimensions: usize) -> Vec<f32> {
    // FNV-1a 后逐字节取值，保证跨进程和平台稳定。
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    (0..dimensions)
        .map(|index| {
            let shift = (index % 8) * 8;
            let byte = ((hash.rotate_left((index % 64) as u32) >> shift) & 0xff) as f32;
            ((byte / 255.0) * 2.0 - 1.0) * 1000.0
        })
        .map(|value| value.round() / 1000.0)
        .collect()
}

fn mock_images(
    model: &str,
    n: u32,
    response_format: Option<&str>,
    prompt: Option<String>,
    quality: Option<String>,
    size: Option<String>,
) -> ImagesResponse {
    let modern = model.starts_with("gpt-image-");
    let b64 = modern || response_format == Some("b64_json");
    let data = (0..n.max(1))
        .map(|_| ImageData {
            url: (!b64).then(|| "/__assets/mock-image.png".to_owned()),
            b64_json: b64.then(assets::png_base64),
            revised_prompt: prompt.clone(),
        })
        .collect();
    let input_tokens = prompt.as_deref().map(token_count).unwrap_or_default();
    let output_tokens = 7_024;
    ImagesResponse {
        created: 0,
        data,
        background: modern.then(|| "opaque".to_owned()),
        output_format: modern.then(|| "png".to_owned()),
        quality: modern.then(|| quality.unwrap_or_else(|| "auto".to_owned())),
        quota: modern.then_some(189_711),
        size: modern.then(|| size.unwrap_or_else(|| "1024x1024".to_owned())),
        usage: modern.then(|| ImageUsage {
            input_tokens,
            input_tokens_details: ImageTokenDetails {
                image_tokens: 0,
                text_tokens: input_tokens,
            },
            output_tokens,
            output_tokens_details: ImageTokenDetails {
                image_tokens: output_tokens,
                text_tokens: 0,
            },
            total_tokens: input_tokens.saturating_add(output_tokens),
        }),
    }
}

fn mock_videos(n: u32, response_format: Option<&str>) -> VideosResponse {
    let b64 = response_format == Some("b64_json");
    let data = (0..n.max(1))
        .map(|_| VideoData {
            url: (!b64).then(|| "/__assets/mock-video.mp4".to_owned()),
            b64_json: b64.then(assets::mp4_base64),
        })
        .collect();
    VideosResponse { created: 0, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 错误响应按_openai_字段往返序列化() {
        let response = ErrorResponse::new("invalid_request_error", "模型不能为空");
        let value = serde_json::to_value(&response).expect("序列化成功");
        assert_eq!(value["error"]["message"], "模型不能为空");
        assert_eq!(value["error"]["type"], "invalid_request_error");
        assert!(value["error"]["code"].is_null());

        let decoded: ErrorResponse = serde_json::from_value(value).expect("反序列化成功");
        assert_eq!(decoded, response);
    }

    #[test]
    fn 错误响应可携带平台错误码() {
        let response =
            ErrorResponse::new("invalid_request_error", "模型不存在").with_code("model_not_found");
        let value = serde_json::to_value(response).expect("序列化成功");

        assert_eq!(value["error"]["code"], "model_not_found");
    }

    #[tokio::test]
    async fn mock_provider_returns_openai_dto() {
        let provider = MockOpenAiProvider::new();
        let request = ChatCompletionRequest::new("mock-chat", vec![ChatMessage::user("hello")]);
        let response = provider.chat_completion(request).await.expect("响应成功");
        assert_eq!(response.object, "chat.completion");
        assert_eq!(
            response.choices[0].message.text_content(),
            "Mock response: hello"
        );
    }

    #[tokio::test]
    async fn 思考模型返回_reasoning_content_和用量明细() {
        let provider = MockOpenAiProvider::new();
        let response = provider
            .chat_completion(ChatCompletionRequest::new(
                "deepseek-reasoner",
                vec![ChatMessage::user("hello")],
            ))
            .await
            .expect("响应成功");
        assert!(response.choices[0].message.reasoning_content.is_some());
        assert!(response.usage.completion_tokens_details.reasoning_tokens > 0);
        assert_eq!(
            response.usage.total_tokens,
            response
                .usage
                .prompt_tokens
                .saturating_add(response.usage.completion_tokens)
        );
    }

    #[tokio::test]
    async fn 聊天响应可拆分为纯数据流式块() {
        let response = MockOpenAiProvider::new()
            .chat_completion(ChatCompletionRequest::new(
                "deepseek-reasoner",
                vec![ChatMessage::user("hello stream")],
            ))
            .await
            .expect("响应成功");
        let chunks = chat_completion_stream_chunks(&response, true);

        assert_eq!(
            chunks[0].choices[0].delta.role.as_deref(),
            Some("assistant")
        );
        assert_eq!(
            chunks[chunks.len() - 2].choices[0].finish_reason.as_deref(),
            Some("stop")
        );
        assert!(chunks.last().expect("应有用量块").choices.is_empty());
        assert_eq!(
            chunks.last().and_then(|chunk| chunk.usage.as_ref()),
            Some(&response.usage)
        );

        let streamed_content = chunks
            .iter()
            .filter_map(|chunk| chunk.choices.first())
            .filter_map(|choice| choice.delta.content.as_deref())
            .collect::<String>();
        let expected_content = response.choices[0].message.text_content();
        assert_eq!(streamed_content, expected_content);
    }

    #[test]
    fn dto_round_trips_json() {
        let request = ChatCompletionRequest::new("mock-chat", vec![ChatMessage::user("hello")]);
        let value = serde_json::to_value(&request).expect("序列化成功");
        let decoded: ChatCompletionRequest = serde_json::from_value(value).expect("反序列化成功");
        assert_eq!(decoded, request);
    }

    #[tokio::test]
    async fn 克隆_provider_共享响应编号() {
        let provider = MockOpenAiProvider::new();
        let cloned = provider.clone();
        let request = || ChatCompletionRequest::new("mock-chat", vec![ChatMessage::user("hello")]);

        let first = provider
            .chat_completion(request())
            .await
            .expect("首次响应成功");
        let second = cloned
            .chat_completion(request())
            .await
            .expect("克隆响应成功");
        assert_eq!(first.id, "chatcmpl-mock-1");
        assert_eq!(second.id, "chatcmpl-mock-2");
    }

    #[tokio::test]
    async fn responses_返回推理和消息输出() {
        let provider = MockOpenAiProvider::new();
        let mut request = ResponsesRequest::text("gpt-5.5", "hello responses");
        request.reasoning = Some(ReasoningConfig {
            effort: Some("high".to_owned()),
            summary: None,
        });
        let response = provider.responses(request).await.expect("响应成功");

        assert_eq!(response.object, "response");
        assert_eq!(response.status, "completed");
        assert_eq!(response.output.len(), 2);
        assert!(matches!(
            response.output[0],
            ResponseOutputItem::Reasoning { .. }
        ));
        assert!(response.usage.output_tokens_details.reasoning_tokens > 0);
        let value = serde_json::to_value(&response).expect("序列化成功");
        let decoded: ResponsesResponse = serde_json::from_value(value).expect("反序列化成功");
        assert_eq!(decoded, response);
    }

    #[tokio::test]
    async fn responses_响应可拆分为带序号的具名事件() {
        let mut request = ResponsesRequest::text("gpt-5.5", "hello events");
        request.reasoning = Some(ReasoningConfig {
            effort: Some("high".to_owned()),
            summary: None,
        });
        let response = MockOpenAiProvider::new()
            .create_response(request)
            .await
            .expect("响应成功");
        let events = responses_stream_events(&response);

        assert_eq!(events[0].event, "response.created");
        assert_eq!(events[0].data["response"]["status"], "in_progress");
        assert_eq!(
            events.last().expect("应有完成事件").event,
            "response.completed"
        );
        assert_eq!(
            events.last().expect("应有完成事件").data["response"]["status"],
            "completed"
        );
        for (sequence_number, event) in events.iter().enumerate() {
            assert_eq!(event.data["type"], event.event);
            assert_eq!(event.data["sequence_number"], sequence_number);
        }
        assert!(
            events
                .iter()
                .any(|event| { event.event == "response.reasoning_summary_text.delta" })
        );
        assert!(
            events
                .iter()
                .any(|event| event.event == "response.output_text.done")
        );
    }

    #[tokio::test]
    async fn embeddings_对相同文本稳定且支持多输入() {
        let provider = MockOpenAiProvider::new();
        let request = || EmbeddingsRequest {
            model: "mock-embedding".to_owned(),
            input: serde_json::json!(["same text", "other text"]),
            encoding_format: None,
            dimensions: Some(8),
            user: None,
        };
        let first = provider.embeddings(request()).await.expect("嵌入成功");
        let second = provider.embeddings(request()).await.expect("嵌入成功");

        assert_eq!(first, second);
        assert_eq!(first.data.len(), 2);
        assert_eq!(first.data[0].embedding.len(), 8);
        assert_ne!(first.data[0].embedding, first.data[1].embedding);
    }

    #[tokio::test]
    async fn 图片生成编辑和变体返回确定性媒体() {
        let provider = MockOpenAiProvider::new();
        let generated = provider
            .image_generation(ImageGenerationRequest {
                prompt: "cat".to_owned(),
                model: "gpt-image-1".to_owned(),
                n: 2,
                quality: Some("high".to_owned()),
                response_format: Some("b64_json".to_owned()),
                size: Some("1024x1024".to_owned()),
                style: None,
                user: None,
            })
            .await
            .expect("生成成功");
        assert_eq!(generated.data.len(), 2);
        assert!(generated.data.iter().all(|item| item.b64_json.is_some()));
        assert_eq!(generated.output_format.as_deref(), Some("png"));
        assert_eq!(generated.quality.as_deref(), Some("high"));
        assert_eq!(
            generated.usage.as_ref().map(|usage| usage.output_tokens),
            Some(7_024)
        );

        let edited = provider
            .image_edit(ImageEditRequest {
                image: serde_json::json!("input.png"),
                prompt: "add hat".to_owned(),
                mask: None,
                model: "gpt-image-1".to_owned(),
                n: 1,
                response_format: None,
                size: None,
            })
            .await
            .expect("编辑成功");
        assert!(edited.data[0].b64_json.is_some());

        let variation = provider
            .image_variation(ImageVariationRequest {
                image: serde_json::json!("input.png"),
                model: "dall-e-2".to_owned(),
                n: 1,
                response_format: None,
                size: None,
            })
            .await
            .expect("变体成功");
        assert_eq!(variation.data.len(), 1);
    }

    #[tokio::test]
    async fn 视频生成和编辑返回确定性媒体() {
        let provider = MockOpenAiProvider::new();
        let generated = provider
            .video_generation(VideoGenerationRequest {
                prompt: "ocean".to_owned(),
                model: "mock-video".to_owned(),
                n: 1,
                response_format: None,
                size: Some("1280x720".to_owned()),
                duration: Some(5),
            })
            .await
            .expect("生成成功");
        assert!(generated.data[0].url.as_deref().unwrap().ends_with(".mp4"));

        let edited = provider
            .video_edit(VideoEditRequest {
                video: serde_json::json!("input.mp4"),
                prompt: "make brighter".to_owned(),
                model: "mock-video".to_owned(),
                n: 1,
                response_format: Some("b64_json".to_owned()),
            })
            .await
            .expect("编辑成功");
        assert!(edited.data[0].b64_json.is_some());
    }

    #[tokio::test]
    async fn 语音与转写方法返回可序列化结果() {
        let provider = MockOpenAiProvider::new();
        let speech = provider
            .audio_speech(AudioSpeechRequest {
                model: "gpt-4o-mini-tts".to_owned(),
                input: "hello".to_owned(),
                voice: "alloy".to_owned(),
                response_format: Some("wav".to_owned()),
                speed: Some(1.0),
            })
            .await
            .expect("语音合成成功");
        assert_eq!(speech.content_type, "audio/wav");
        assert!(speech.data.starts_with(b"RIFF"));

        let transcript = provider
            .audio_transcription(AudioTranscriptionRequest {
                file: speech.data,
                model: "whisper-1".to_owned(),
                language: Some("en".to_owned()),
                prompt: None,
                response_format: Some("json".to_owned()),
                temperature: None,
            })
            .await
            .expect("音频转写成功");
        assert_eq!(transcript.text, "Mock response:");
        let value = serde_json::to_value(&transcript).expect("序列化成功");
        assert_eq!(value["text"], "Mock response:");
    }
}
