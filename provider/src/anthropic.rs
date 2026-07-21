//! Anthropic Messages 协议的 DTO 和 mock 实现。

use crate::ProviderError;
use serde::de::{DeserializeOwned, Error as DeError};
use serde::ser::Error as SerError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Anthropic Messages 请求。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessagesRequest {
    pub model: String,
    pub max_tokens: u32,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl MessagesRequest {
    /// 创建最小 Messages 请求。
    pub fn new(model: impl Into<String>, max_tokens: u32, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            max_tokens,
            messages,
            system: None,
            stream: false,
            temperature: None,
            top_p: None,
            top_k: None,
            stop_sequences: Vec::new(),
            metadata: None,
            thinking: None,
            extra: HashMap::new(),
        }
    }
}

/// Anthropic 扩展思考配置。
///
/// `type` 使用字符串而不是封闭枚举，保证上游增加 `adaptive` 等新类型时仍可
/// 完整反序列化并往返。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub r#type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ThinkingConfig {
    /// 创建启用扩展思考的配置。
    pub fn enabled(budget_tokens: u32) -> Self {
        Self {
            r#type: "enabled".to_owned(),
            budget_tokens: Some(budget_tokens),
            extra: HashMap::new(),
        }
    }

    /// 创建禁用扩展思考的配置。
    pub fn disabled() -> Self {
        Self {
            r#type: "disabled".to_owned(),
            budget_tokens: None,
            extra: HashMap::new(),
        }
    }

    /// 返回当前配置是否明确启用扩展思考。
    pub fn is_enabled(&self) -> bool {
        self.r#type == "enabled"
    }
}

/// Anthropic 消息。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: MessageContent,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl Message {
    /// 创建纯文本消息。
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: MessageContent::Text(content.into()),
            extra: HashMap::new(),
        }
    }

    /// 创建用户消息。
    pub fn user(content: impl Into<String>) -> Self {
        Self::text("user", content)
    }

    /// 创建助手消息。
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::text("assistant", content)
    }

    /// 提取消息内可以表示为文本的内容。
    pub fn text_content(&self) -> String {
        self.content.text_content()
    }
}

/// Anthropic 同时接受纯文本和内容块数组。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl MessageContent {
    /// 合并所有可提取的文本内容。
    pub fn text_content(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Blocks(blocks) => blocks
                .iter()
                .filter_map(ContentBlock::text_content)
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

impl From<String> for MessageContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for MessageContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

impl From<Vec<ContentBlock>> for MessageContent {
    fn from(value: Vec<ContentBlock>) -> Self {
        Self::Blocks(value)
    }
}

/// Anthropic 内容块。
///
/// 常用块使用强类型字段；尚未建模的块仍会保留其类型和全部数据，避免协议
/// 增加新块类型后反序列化失败。
#[derive(Debug, Clone, PartialEq)]
pub enum ContentBlock {
    Text {
        text: String,
        extra: HashMap<String, Value>,
    },
    Image {
        source: Value,
        extra: HashMap<String, Value>,
    },
    Document {
        source: Value,
        extra: HashMap<String, Value>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        extra: HashMap<String, Value>,
    },
    ToolResult {
        tool_use_id: String,
        content: Value,
        is_error: Option<bool>,
        extra: HashMap<String, Value>,
    },
    Thinking {
        thinking: String,
        signature: Option<String>,
        extra: HashMap<String, Value>,
    },
    RedactedThinking {
        data: String,
        extra: HashMap<String, Value>,
    },
    Other {
        kind: String,
        data: HashMap<String, Value>,
    },
}

impl ContentBlock {
    /// 创建文本内容块。
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            extra: HashMap::new(),
        }
    }

    /// 提取内容块中的文本。
    pub fn text_content(&self) -> Option<String> {
        match self {
            Self::Text { text, .. } => Some(text.clone()),
            Self::Thinking { thinking, .. } => Some(thinking.clone()),
            Self::ToolResult { content, .. } => value_text(content),
            Self::Other { data, .. } => data.get("text").and_then(value_text),
            _ => None,
        }
    }
}

impl Serialize for ContentBlock {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let (kind, mut data) = match self {
            Self::Text { text, extra } => {
                let mut data = map_from_extra(extra);
                data.insert("text".to_owned(), Value::String(text.clone()));
                ("text", data)
            }
            Self::Image { source, extra } => {
                let mut data = map_from_extra(extra);
                data.insert("source".to_owned(), source.clone());
                ("image", data)
            }
            Self::Document { source, extra } => {
                let mut data = map_from_extra(extra);
                data.insert("source".to_owned(), source.clone());
                ("document", data)
            }
            Self::ToolUse {
                id,
                name,
                input,
                extra,
            } => {
                let mut data = map_from_extra(extra);
                data.insert("id".to_owned(), Value::String(id.clone()));
                data.insert("name".to_owned(), Value::String(name.clone()));
                data.insert("input".to_owned(), input.clone());
                ("tool_use", data)
            }
            Self::ToolResult {
                tool_use_id,
                content,
                is_error,
                extra,
            } => {
                let mut data = map_from_extra(extra);
                data.insert("tool_use_id".to_owned(), Value::String(tool_use_id.clone()));
                data.insert("content".to_owned(), content.clone());
                if let Some(is_error) = is_error {
                    data.insert("is_error".to_owned(), Value::Bool(*is_error));
                }
                ("tool_result", data)
            }
            Self::Thinking {
                thinking,
                signature,
                extra,
            } => {
                let mut data = map_from_extra(extra);
                data.insert("thinking".to_owned(), Value::String(thinking.clone()));
                if let Some(signature) = signature {
                    data.insert("signature".to_owned(), Value::String(signature.clone()));
                }
                ("thinking", data)
            }
            Self::RedactedThinking { data, extra } => {
                let mut values = map_from_extra(extra);
                values.insert("data".to_owned(), Value::String(data.clone()));
                ("redacted_thinking", values)
            }
            Self::Other { kind, data } => (kind.as_str(), map_from_extra(data)),
        };
        if kind.trim().is_empty() {
            return Err(S::Error::custom("内容块类型不能为空"));
        }
        data.insert("type".to_owned(), Value::String(kind.to_owned()));
        Value::Object(data).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        let Value::Object(mut data) = value else {
            return Err(D::Error::custom("内容块必须是对象"));
        };
        let kind = take_required::<String, D::Error>(&mut data, "type")?;
        let block = match kind.as_str() {
            "text" => Self::Text {
                text: take_required(&mut data, "text")?,
                extra: extra_from_map(data),
            },
            "image" => Self::Image {
                source: take_required(&mut data, "source")?,
                extra: extra_from_map(data),
            },
            "document" => Self::Document {
                source: take_required(&mut data, "source")?,
                extra: extra_from_map(data),
            },
            "tool_use" => Self::ToolUse {
                id: take_required(&mut data, "id")?,
                name: take_required(&mut data, "name")?,
                input: take_required(&mut data, "input")?,
                extra: extra_from_map(data),
            },
            "tool_result" => Self::ToolResult {
                tool_use_id: take_required(&mut data, "tool_use_id")?,
                content: data
                    .remove("content")
                    .unwrap_or(Value::String(String::new())),
                is_error: take_optional(&mut data, "is_error")?,
                extra: extra_from_map(data),
            },
            "thinking" => Self::Thinking {
                thinking: take_required(&mut data, "thinking")?,
                signature: take_optional(&mut data, "signature")?,
                extra: extra_from_map(data),
            },
            "redacted_thinking" => Self::RedactedThinking {
                data: take_required(&mut data, "data")?,
                extra: extra_from_map(data),
            },
            _ => Self::Other {
                kind,
                data: extra_from_map(data),
            },
        };
        Ok(block)
    }
}

/// Anthropic Messages 响应。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub r#type: String,
    pub role: String,
    pub content: Vec<ContentBlock>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Anthropic API 的错误响应信封。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    #[serde(rename = "type")]
    pub r#type: String,
    pub error: ErrorDetail,
}

/// Anthropic API 的错误明细。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorDetail {
    #[serde(rename = "type")]
    pub r#type: String,
    pub message: String,
}

impl ErrorResponse {
    /// 使用平台错误类型和消息创建标准错误信封。
    pub fn new(error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            r#type: "error".to_owned(),
            error: ErrorDetail {
                r#type: error_type.into(),
                message: message.into(),
            },
        }
    }
}

/// Anthropic Messages 的具名流式事件。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessagesStreamEvent {
    pub event: String,
    pub data: Value,
}

/// 将完整 Messages 响应拆分为 Anthropic 协议事件。
///
/// 返回值不包含 SSE 文本编码，仅描述事件名称和事件数据。
pub fn messages_stream_events(response: &MessagesResponse) -> Vec<MessagesStreamEvent> {
    let mut start_usage = map_from_extra(&response.usage.extra);
    start_usage.insert(
        "input_tokens".to_owned(),
        serde_json::json!(response.usage.input_tokens),
    );
    start_usage.insert(
        "cache_creation_input_tokens".to_owned(),
        serde_json::json!(response.usage.cache_creation_input_tokens),
    );
    start_usage.insert(
        "cache_read_input_tokens".to_owned(),
        serde_json::json!(response.usage.cache_read_input_tokens),
    );
    start_usage.insert(
        "cache_creation".to_owned(),
        serde_json::json!(response.usage.cache_creation),
    );
    start_usage.insert("output_tokens".to_owned(), serde_json::json!(0));
    if let Some(service_tier) = &response.usage.service_tier {
        start_usage.insert(
            "service_tier".to_owned(),
            Value::String(service_tier.clone()),
        );
    }

    let message_start = serde_json::json!({
        "type": "message_start",
        "message": {
            "id": response.id,
            "type": response.r#type,
            "role": response.role,
            "content": [],
            "model": response.model,
            "stop_reason": Value::Null,
            "stop_sequence": Value::Null,
            "usage": Value::Object(start_usage),
        },
    });
    let mut events = vec![MessagesStreamEvent::new("message_start", message_start)];

    for (index, block) in response.content.iter().enumerate() {
        match block {
            ContentBlock::Text { text, .. } => {
                events.push(MessagesStreamEvent::new(
                    "content_block_start",
                    serde_json::json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "text", "text": ""},
                    }),
                ));
                events.extend(
                    text.split_inclusive(char::is_whitespace)
                        .filter(|token| !token.is_empty())
                        .map(|token| {
                            MessagesStreamEvent::new(
                                "content_block_delta",
                                serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": index,
                                    "delta": {"type": "text_delta", "text": token},
                                }),
                            )
                        }),
                );
            }
            ContentBlock::Thinking {
                thinking,
                signature,
                ..
            } => {
                events.push(MessagesStreamEvent::new(
                    "content_block_start",
                    serde_json::json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    }),
                ));
                events.push(MessagesStreamEvent::new(
                    "content_block_delta",
                    serde_json::json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "thinking_delta", "thinking": thinking},
                    }),
                ));
                if let Some(signature) = signature {
                    events.push(MessagesStreamEvent::new(
                        "content_block_delta",
                        serde_json::json!({
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "signature_delta", "signature": signature},
                        }),
                    ));
                }
            }
            _ => events.push(MessagesStreamEvent::new(
                "content_block_start",
                serde_json::json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": block,
                }),
            )),
        }
        events.push(MessagesStreamEvent::new(
            "content_block_stop",
            serde_json::json!({"type": "content_block_stop", "index": index}),
        ));
    }

    events.push(MessagesStreamEvent::new(
        "message_delta",
        serde_json::json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": response.stop_reason.as_deref().unwrap_or("end_turn"),
                "stop_sequence": response.stop_sequence,
            },
            "usage": {"output_tokens": response.usage.output_tokens},
        }),
    ));
    events.push(MessagesStreamEvent::new(
        "message_stop",
        serde_json::json!({"type": "message_stop"}),
    ));
    events
}

impl MessagesStreamEvent {
    fn new(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: event.into(),
            data,
        }
    }
}

/// Anthropic token 使用量。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u32,
    #[serde(default)]
    pub cache_creation_input_tokens: u32,
    #[serde(default)]
    pub cache_read_input_tokens: u32,
    #[serde(default)]
    pub cache_creation: CacheCreation,
    pub output_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Anthropic 缓存写入 token 的 TTL 明细。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheCreation {
    #[serde(default)]
    pub ephemeral_5m_input_tokens: u32,
    #[serde(default)]
    pub ephemeral_1h_input_tokens: u32,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// 不访问网络的确定性 Anthropic mock。
#[derive(Debug, Clone)]
pub struct MockAnthropicProvider {
    response_prefix: String,
    thinking_text: String,
    thinking_signature: String,
    cache_read_input_tokens: u32,
    cache_creation: CacheCreation,
    sequence: Arc<AtomicU64>,
}

impl Default for MockAnthropicProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl MockAnthropicProvider {
    /// 创建 Anthropic mock。
    pub fn new() -> Self {
        Self {
            response_prefix: "Mock response: ".to_owned(),
            thinking_text: "Mock reasoning: thinking step by step before answering.".to_owned(),
            thinking_signature: "mock-signature".to_owned(),
            cache_read_input_tokens: 0,
            cache_creation: CacheCreation::default(),
            sequence: Arc::new(AtomicU64::new(1)),
        }
    }

    /// 替换响应文本前缀。
    pub fn with_response_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.response_prefix = prefix.into();
        self
    }

    /// 替换扩展思考块中的固定文本和签名。
    pub fn with_thinking_response(
        mut self,
        text: impl Into<String>,
        signature: impl Into<String>,
    ) -> Self {
        self.thinking_text = text.into();
        self.thinking_signature = signature.into();
        self
    }

    /// 配置缓存读取量以及 5 分钟、1 小时缓存写入量。
    pub fn with_cache_usage(
        mut self,
        read_tokens: u32,
        creation_5m: u32,
        creation_1h: u32,
    ) -> Self {
        self.cache_read_input_tokens = read_tokens;
        self.cache_creation = CacheCreation {
            ephemeral_5m_input_tokens: creation_5m,
            ephemeral_1h_input_tokens: creation_1h,
            extra: HashMap::new(),
        };
        self
    }

    fn next_id(&self) -> String {
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("msg_mock_{sequence}")
    }
}

impl MockAnthropicProvider {
    /// 处理 Anthropic Messages 请求。
    pub async fn messages(
        &self,
        request: MessagesRequest,
    ) -> Result<MessagesResponse, ProviderError> {
        if request.model.trim().is_empty() {
            return Err(ProviderError::EmptyModel);
        }
        if request.messages.is_empty() {
            return Err(ProviderError::EmptyMessages);
        }

        let input_tokens = request
            .system
            .iter()
            .map(MessageContent::text_content)
            .chain(request.messages.iter().map(Message::text_content))
            .map(|text| token_count(&text))
            .sum();
        let prompt = request
            .messages
            .iter()
            .rev()
            .find(|message| message.role == "user")
            .or_else(|| request.messages.last())
            .map(Message::text_content)
            .unwrap_or_default();
        let output = format!("{}{prompt}", self.response_prefix);
        let output_tokens = token_count(&output);
        let mut content = Vec::with_capacity(2);
        if request
            .thinking
            .as_ref()
            .is_some_and(ThinkingConfig::is_enabled)
        {
            content.push(ContentBlock::Thinking {
                thinking: self.thinking_text.clone(),
                signature: Some(self.thinking_signature.clone()),
                extra: HashMap::new(),
            });
        }
        content.push(ContentBlock::text(output));
        let cache_creation_input_tokens = self
            .cache_creation
            .ephemeral_5m_input_tokens
            .saturating_add(self.cache_creation.ephemeral_1h_input_tokens);

        Ok(MessagesResponse {
            id: self.next_id(),
            r#type: "message".to_owned(),
            role: "assistant".to_owned(),
            content,
            model: request.model,
            stop_reason: Some("end_turn".to_owned()),
            stop_sequence: None,
            usage: Usage {
                input_tokens,
                cache_creation_input_tokens,
                cache_read_input_tokens: self.cache_read_input_tokens,
                cache_creation: self.cache_creation.clone(),
                output_tokens,
                ..Usage::default()
            },
            extra: HashMap::new(),
        })
    }
}

fn token_count(text: &str) -> u32 {
    text.split_whitespace().count() as u32
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn value_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Array(items) => {
            let text = items
                .iter()
                .filter_map(value_text)
                .collect::<Vec<_>>()
                .join("");
            (!text.is_empty()).then_some(text)
        }
        Value::Object(data) => data
            .get("text")
            .and_then(value_text)
            .or_else(|| data.get("content").and_then(value_text)),
        _ => None,
    }
}

fn map_from_extra(extra: &HashMap<String, Value>) -> Map<String, Value> {
    extra
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn extra_from_map(data: Map<String, Value>) -> HashMap<String, Value> {
    data.into_iter().collect()
}

fn take_required<T, E>(data: &mut Map<String, Value>, field: &'static str) -> Result<T, E>
where
    T: DeserializeOwned,
    E: DeError,
{
    let value = data.remove(field).ok_or_else(|| E::missing_field(field))?;
    serde_json::from_value(value).map_err(E::custom)
}

fn take_optional<T, E>(data: &mut Map<String, Value>, field: &'static str) -> Result<Option<T>, E>
where
    T: DeserializeOwned,
    E: DeError,
{
    match data.remove(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => serde_json::from_value(value).map(Some).map_err(E::custom),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 纯文本消息可反序列化并往返() {
        let value = serde_json::json!({
            "role": "user",
            "content": "hello"
        });
        let message: Message = serde_json::from_value(value.clone()).expect("反序列化成功");
        assert_eq!(message.text_content(), "hello");
        assert_eq!(serde_json::to_value(message).expect("序列化成功"), value);
    }

    #[test]
    fn 未知内容块可保留全部字段() {
        let value = serde_json::json!({
            "type": "future_block",
            "text": "future text",
            "nested": {"enabled": true}
        });
        let block: ContentBlock = serde_json::from_value(value.clone()).expect("反序列化成功");
        assert_eq!(block.text_content().as_deref(), Some("future text"));
        assert_eq!(serde_json::to_value(block).expect("序列化成功"), value);
    }

    #[test]
    fn 错误信封按_anthropic_字段往返序列化() {
        let response = ErrorResponse::new("invalid_request_error", "请求内容无效");
        let value = serde_json::to_value(&response).expect("错误信封序列化成功");
        assert_eq!(
            value,
            serde_json::json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "请求内容无效",
                },
            })
        );
        let decoded: ErrorResponse = serde_json::from_value(value).expect("错误信封反序列化成功");
        assert_eq!(decoded, response);
    }

    #[test]
    fn thinking_和未知请求字段可以完整往返() {
        let value = serde_json::json!({
            "model": "claude-mock",
            "max_tokens": 2048,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "hello",
                    "cache_control": {"type": "ephemeral"}
                }],
                "message_extension": true
            }],
            "thinking": {
                "type": "enabled",
                "budget_tokens": 1024,
                "thinking_extension": "future"
            },
            "request_extension": {"enabled": true}
        });

        let request: MessagesRequest =
            serde_json::from_value(value.clone()).expect("请求反序列化成功");
        assert!(
            request
                .thinking
                .as_ref()
                .is_some_and(ThinkingConfig::is_enabled)
        );
        assert_eq!(
            serde_json::to_value(request).expect("请求序列化成功"),
            value
        );
    }

    #[tokio::test]
    async fn mock_返回_anthropic_响应并计算_usage() {
        let provider = MockAnthropicProvider::new();
        let mut request =
            MessagesRequest::new("claude-mock", 128, vec![Message::user("hello world")]);
        request.system = Some(MessageContent::from("be concise"));

        let response = provider.messages(request).await.expect("响应成功");
        assert_eq!(response.id, "msg_mock_1");
        assert_eq!(response.r#type, "message");
        assert_eq!(response.role, "assistant");
        assert_eq!(response.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!(
            response.content[0].text_content().as_deref(),
            Some("Mock response: hello world")
        );
        assert_eq!(response.usage.input_tokens, 4);
        assert_eq!(response.usage.output_tokens, 4);
    }

    #[tokio::test]
    async fn enabled_thinking_返回思考块和缓存用量() {
        let provider = MockAnthropicProvider::new()
            .with_thinking_response("先分析再回答", "signature-test")
            .with_cache_usage(11, 13, 17);
        let mut request = MessagesRequest::new("claude-mock", 2048, vec![Message::user("hello")]);
        request.thinking = Some(ThinkingConfig::enabled(1024));

        let response = provider.messages(request).await.expect("响应成功");
        assert_eq!(response.content.len(), 2);
        assert!(matches!(
            &response.content[0],
            ContentBlock::Thinking {
                thinking,
                signature: Some(signature),
                ..
            } if thinking == "先分析再回答" && signature == "signature-test"
        ));
        assert!(matches!(response.content[1], ContentBlock::Text { .. }));
        assert_eq!(response.usage.cache_read_input_tokens, 11);
        assert_eq!(response.usage.cache_creation_input_tokens, 30);
        assert_eq!(response.usage.cache_creation.ephemeral_5m_input_tokens, 13);
        assert_eq!(response.usage.cache_creation.ephemeral_1h_input_tokens, 17);
    }

    #[tokio::test]
    async fn messages_响应可拆分为具名事件() {
        let provider = MockAnthropicProvider::new()
            .with_thinking_response("先思考", "signature-test")
            .with_cache_usage(2, 3, 5);
        let mut request =
            MessagesRequest::new("claude-mock", 128, vec![Message::user("hello stream")]);
        request.thinking = Some(ThinkingConfig::enabled(64));
        let response = provider.messages(request).await.expect("响应成功");
        let events = messages_stream_events(&response);

        assert_eq!(events[0].event, "message_start");
        assert_eq!(events[0].data["message"]["usage"]["output_tokens"], 0);
        assert_eq!(events.last().expect("应有结束事件").event, "message_stop");
        assert_eq!(
            events[events.len() - 2].data["usage"]["output_tokens"],
            response.usage.output_tokens
        );
        assert!(
            events
                .iter()
                .any(|event| { event.data["delta"]["type"] == "thinking_delta" })
        );
        assert!(
            events
                .iter()
                .any(|event| { event.data["delta"]["type"] == "signature_delta" })
        );
        let streamed_text = events
            .iter()
            .filter(|event| event.data["delta"]["type"] == "text_delta")
            .filter_map(|event| event.data["delta"]["text"].as_str())
            .collect::<String>();
        assert_eq!(streamed_text, "Mock response: hello stream");
    }

    #[test]
    fn usage_和响应未知字段可以完整往返() {
        let value = serde_json::json!({
            "id": "msg_mock_1",
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "thinking",
                "thinking": "reasoning",
                "signature": "signature",
                "block_extension": 1
            }],
            "model": "claude-mock",
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 5,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 2,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 1,
                    "ephemeral_1h_input_tokens": 2,
                    "cache_extension": true
                },
                "output_tokens": 4,
                "usage_extension": {"value": 1}
            },
            "response_extension": "future"
        });

        let response: MessagesResponse =
            serde_json::from_value(value.clone()).expect("响应反序列化成功");
        assert_eq!(
            serde_json::to_value(response).expect("响应序列化成功"),
            value
        );
    }

    #[tokio::test]
    async fn 克隆_provider_共享确定性编号() {
        let provider = MockAnthropicProvider::new();
        let cloned = provider.clone();
        let request = || MessagesRequest::new("claude-mock", 16, vec![Message::user("hello")]);

        let first = provider.messages(request()).await.expect("首次响应成功");
        let second = cloned.messages(request()).await.expect("克隆响应成功");
        assert_eq!(first.id, "msg_mock_1");
        assert_eq!(second.id, "msg_mock_2");
    }

    #[tokio::test]
    async fn 空模型和空消息返回公共错误() {
        let provider = MockAnthropicProvider::new();
        let empty_model = provider
            .messages(MessagesRequest::new(" ", 16, vec![Message::user("hello")]))
            .await
            .expect_err("空模型应失败");
        assert!(matches!(empty_model, ProviderError::EmptyModel));

        let empty_messages = provider
            .messages(MessagesRequest::new("claude-mock", 16, Vec::new()))
            .await
            .expect_err("空消息应失败");
        assert!(matches!(empty_messages, ProviderError::EmptyMessages));
    }
}
