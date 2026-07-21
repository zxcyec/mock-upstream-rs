//! Google Gemini 协议及其 DTO。

use crate::{ProviderError, assets};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt;

/// Gemini 原生接口支持的动作。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeminiAction {
    /// 非流式内容生成。
    GenerateContent,
    /// 流式内容生成。
    StreamGenerateContent,
    /// 计算输入 token 数量。
    CountTokens,
}

impl GeminiAction {
    /// 返回 URL 中使用的动作名称。
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GenerateContent => "generateContent",
            Self::StreamGenerateContent => "streamGenerateContent",
            Self::CountTokens => "countTokens",
        }
    }

    /// 从 URL 动作名称解析动作。
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "generateContent" => Some(Self::GenerateContent),
            "streamGenerateContent" => Some(Self::StreamGenerateContent),
            "countTokens" => Some(Self::CountTokens),
            _ => None,
        }
    }
}

impl fmt::Display for GeminiAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// 从 Gemini 原生路径提取出的模型和动作。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeminiModelAction {
    /// URL 中的模型标识。
    pub model: String,
    /// URL 中的动作。
    pub action: GeminiAction,
}

/// 解析 Gemini API 和 Vertex AI API 的模型动作路径。
///
/// 支持 `/v1/models/{model}:...`、`/v1beta/models/{model}:...`、
/// `/v1alpha/models/{model}:...`，以及 Vertex AI 使用的
/// `/v1/projects/.../publishers/google/models/{model}:...` 形式。查询参数
/// 不参与解析，因此可以直接传入 HTTP 请求的 URI 字符串。
pub fn parse_model_action_path(path: &str) -> Option<GeminiModelAction> {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    let models_start = path.rfind("/models/")?;
    let prefix = &path[..models_start];
    if !is_supported_gemini_prefix(prefix) {
        return None;
    }

    let rest = &path[models_start + "/models/".len()..];
    let (model, action) = rest.rsplit_once(':')?;
    if model.trim().is_empty() {
        return None;
    }
    Some(GeminiModelAction {
        model: model.to_owned(),
        action: GeminiAction::parse(action)?,
    })
}

/// 兼容常见命名的 Gemini 路径解析别名。
pub fn parse_gemini_path(path: &str) -> Option<GeminiModelAction> {
    parse_model_action_path(path)
}

fn is_supported_gemini_prefix(prefix: &str) -> bool {
    let Some(version) = prefix.strip_prefix('/') else {
        return false;
    };
    let version = version.split('/').next().unwrap_or_default();
    matches!(version, "v1" | "v1beta" | "v1alpha")
}

/// Gemini 内容生成请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GenerateContentRequest {
    pub contents: Vec<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GenerationConfig>,
    /// 尚未显式建模的 Gemini 请求字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl GenerateContentRequest {
    /// 使用给定内容创建最小请求。
    pub fn new(contents: Vec<Content>) -> Self {
        Self {
            contents,
            ..Self::default()
        }
    }

    /// 写入 URL 中携带的模型上下文，供 Provider 选择模型专用响应。
    pub fn set_model_context(&mut self, model: impl Into<String>) {
        self.extra
            .insert("__mock_model".to_owned(), Value::String(model.into()));
    }

    fn model_context(&self) -> Option<&str> {
        self.extra.get("__mock_model").and_then(Value::as_str)
    }
}

/// Gemini token 计数请求。
///
/// Gemini 同时接受直接传入 `contents`，以及把完整生成请求放入
/// `generateContentRequest` 的形式。若两者同时存在，按照官方 oneof 语义优先
/// 使用完整生成请求。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CountTokensRequest {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contents: Vec<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generate_content_request: Option<GenerateContentRequest>,
    /// 尚未显式建模的 token 计数请求字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl CountTokensRequest {
    /// 使用内容列表创建 token 计数请求。
    pub fn new(contents: Vec<Content>) -> Self {
        Self {
            contents,
            generate_content_request: None,
            extra: HashMap::new(),
        }
    }

    /// 使用完整内容生成请求创建 token 计数请求。
    pub fn from_generate_content(request: GenerateContentRequest) -> Self {
        Self {
            contents: Vec::new(),
            generate_content_request: Some(request),
            extra: HashMap::new(),
        }
    }

    fn input(&self) -> (Option<&Content>, &[Content]) {
        match self.generate_content_request.as_ref() {
            Some(request) => (request.system_instruction.as_ref(), &request.contents),
            None => (None, &self.contents),
        }
    }
}

/// Gemini token 计数响应。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CountTokensResponse {
    pub total_tokens: u32,
    #[serde(default)]
    pub cached_content_token_count: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_tokens_details: Vec<ModalityTokenCount>,
    /// 尚未显式建模的 token 计数响应字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// Gemini API 的错误响应信封。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

/// Gemini API 的错误明细。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorDetail {
    pub code: u16,
    pub message: String,
    pub status: String,
}

impl ErrorResponse {
    /// 使用状态码、状态名称和消息创建标准错误信封。
    pub fn new(code: u16, status: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                code,
                message: message.into(),
                status: status.into(),
            },
        }
    }
}

/// Gemini 内容块。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Content {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    pub parts: Vec<Part>,
    /// 尚未显式建模的内容字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl Content {
    /// 创建只包含一个文本片段的内容块。
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: Some(role.into()),
            parts: vec![Part::text(text)],
            extra: HashMap::new(),
        }
    }

    fn text_content(&self) -> String {
        self.parts
            .iter()
            .filter_map(|part| part.text.as_deref())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Gemini 内容片段。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Part {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl Part {
    /// 创建文本片段。
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            extra: HashMap::new(),
        }
    }

    /// 创建 Gemini 官方 `inlineData` 媒体片段。
    pub fn inline_data(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        let mime_type: String = mime_type.into();
        let data: String = data.into();
        let mut extra = HashMap::new();
        extra.insert(
            "inlineData".to_owned(),
            json!({
                "mimeType": mime_type,
                "data": data,
            }),
        );
        Self { text: None, extra }
    }
}

/// Gemini 生成参数。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GenerationConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// 请求返回的模态，例如 `TEXT`、`IMAGE` 或 `AUDIO`。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub response_modalities: Vec<String>,
    /// 尚未显式建模的生成参数。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl GenerationConfig {
    /// 判断响应模态列表是否包含指定模态，忽略大小写。
    pub fn has_response_modality(&self, modality: &str) -> bool {
        self.response_modalities
            .iter()
            .any(|value| value.eq_ignore_ascii_case(modality))
    }
}

/// Gemini 内容生成响应。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GenerateContentResponse {
    pub candidates: Vec<Candidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_metadata: Option<UsageMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
    /// 尚未显式建模的生成响应字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// 将完整 Gemini 响应拆分为流式响应数据块。
///
/// 文本内容按空白边界拆分，中间数据块不携带完成原因和用量，最后一个数据块
/// 保留完整的完成信息以及非文本模态。返回值不包含 SSE 或换行 JSON 编码。
pub fn stream_chunks(response: &GenerateContentResponse) -> Vec<GenerateContentResponse> {
    let Some(candidate) = response.candidates.first() else {
        return vec![response.clone()];
    };
    let Some((part_index, text)) = candidate
        .content
        .parts
        .iter()
        .enumerate()
        .find_map(|(index, part)| part.text.as_deref().map(|text| (index, text)))
    else {
        return vec![response.clone()];
    };
    let tokens = text
        .split_inclusive(char::is_whitespace)
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>();
    if tokens.len() <= 1 {
        return vec![response.clone()];
    }

    let last_index = tokens.len() - 1;
    tokens
        .into_iter()
        .enumerate()
        .map(|(index, token)| {
            let mut chunk = response.clone();
            chunk.candidates.truncate(1);
            let candidate = &mut chunk.candidates[0];
            if index == last_index {
                candidate.content.parts[part_index].text = Some(token.to_owned());
            } else {
                let mut part = candidate.content.parts[part_index].clone();
                part.text = Some(token.to_owned());
                candidate.content.parts = vec![part];
                candidate.finish_reason.clear();
                chunk.usage_metadata = None;
            }
            chunk
        })
        .collect()
}

/// Gemini 候选内容。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Candidate {
    pub content: Content,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub finish_reason: String,
    #[serde(default)]
    pub index: u32,
    /// 尚未显式建模的候选字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// 按内容模态划分的 token 数量。
///
/// `modality` 保留为字符串，以便兼容 Gemini 后续新增的模态。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModalityTokenCount {
    pub modality: String,
    pub token_count: u32,
    /// 尚未显式建模的模态用量字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

impl ModalityTokenCount {
    /// 创建一条模态 token 明细。
    pub fn new(modality: impl Into<String>, token_count: u32) -> Self {
        Self {
            modality: modality.into(),
            token_count,
            extra: HashMap::new(),
        }
    }
}

/// Gemini 请求的用量统计。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UsageMetadata {
    #[serde(default)]
    pub prompt_token_count: u32,
    #[serde(default)]
    pub candidates_token_count: u32,
    #[serde(default)]
    pub total_token_count: u32,
    #[serde(default)]
    pub cached_content_token_count: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_tokens_details: Vec<ModalityTokenCount>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates_tokens_details: Vec<ModalityTokenCount>,
    /// 尚未显式建模的用量字段。
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

/// 不访问网络的确定性 Gemini mock。
#[derive(Debug, Clone)]
pub struct MockGeminiProvider {
    response_prefix: String,
    model_version: String,
}

impl Default for MockGeminiProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl MockGeminiProvider {
    /// 创建使用默认响应前缀的 mock。
    pub fn new() -> Self {
        Self {
            response_prefix: "Mock response: ".to_owned(),
            model_version: "gemini-mock".to_owned(),
        }
    }

    /// 替换候选内容的响应前缀。
    pub fn with_response_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.response_prefix = prefix.into();
        self
    }

    /// 替换响应中的模型版本。
    pub fn with_model_version(mut self, model_version: impl Into<String>) -> Self {
        self.model_version = model_version.into();
        self
    }

    /// 生成流式响应的数据内容。
    ///
    /// Provider 只负责平台 DTO；SSE 或换行 JSON 的分帧由 API 层根据查询参数
    /// `alt=sse` 决定。
    pub async fn stream_generate_content(
        &self,
        request: GenerateContentRequest,
    ) -> Result<GenerateContentResponse, ProviderError> {
        self.generate_content(request).await
    }
}

fn token_count(text: &str) -> u32 {
    text.split_whitespace().count().min(u32::MAX as usize) as u32
}

fn prompt_text(contents: &[Content]) -> String {
    contents
        .iter()
        .rev()
        .find(|content| content.role.as_deref() == Some("user"))
        .or_else(|| contents.last())
        .map(Content::text_content)
        .unwrap_or_default()
}

fn count_input_tokens(system_instruction: Option<&Content>, contents: &[Content]) -> u32 {
    system_instruction
        .into_iter()
        .chain(contents.iter())
        .map(Content::text_content)
        .map(|text| token_count(&text))
        .fold(0_u32, u32::saturating_add)
}

const MOCK_MEDIA_TOKEN_COUNT: u32 = 1;

impl MockGeminiProvider {
    /// 生成 Gemini 内容。
    pub async fn generate_content(
        &self,
        request: GenerateContentRequest,
    ) -> Result<GenerateContentResponse, ProviderError> {
        if request.contents.is_empty() {
            return Err(ProviderError::EmptyMessages);
        }

        let prompt_token_count =
            count_input_tokens(request.system_instruction.as_ref(), &request.contents);
        let effective_model = request.model_context().unwrap_or(&self.model_version);
        let wants_audio = effective_model.to_ascii_lowercase().contains("tts")
            || request
                .generation_config
                .as_ref()
                .is_some_and(|config| config.has_response_modality("AUDIO"));
        let wants_image = request
            .generation_config
            .as_ref()
            .is_some_and(|config| config.has_response_modality("IMAGE"));

        let (parts, candidates_token_count, candidates_tokens_details) = if wants_audio {
            (
                vec![Part::inline_data("audio/wav", assets::wav_base64())],
                MOCK_MEDIA_TOKEN_COUNT,
                vec![ModalityTokenCount::new("AUDIO", MOCK_MEDIA_TOKEN_COUNT)],
            )
        } else {
            let response_text =
                format!("{}{}", self.response_prefix, prompt_text(&request.contents));
            let text_token_count = token_count(&response_text);
            let mut parts = vec![Part::text(response_text)];
            let mut details = vec![ModalityTokenCount::new("TEXT", text_token_count)];
            let mut total = text_token_count;
            if wants_image {
                parts.push(Part::inline_data("image/png", assets::png_base64()));
                details.push(ModalityTokenCount::new("IMAGE", MOCK_MEDIA_TOKEN_COUNT));
                total = total.saturating_add(MOCK_MEDIA_TOKEN_COUNT);
            }
            (parts, total, details)
        };

        Ok(GenerateContentResponse {
            candidates: vec![Candidate {
                content: Content {
                    role: Some("model".to_owned()),
                    parts,
                    extra: HashMap::new(),
                },
                finish_reason: "STOP".to_owned(),
                index: 0,
                extra: HashMap::new(),
            }],
            usage_metadata: Some(UsageMetadata {
                prompt_token_count,
                candidates_token_count,
                total_token_count: prompt_token_count.saturating_add(candidates_token_count),
                cached_content_token_count: 0,
                prompt_tokens_details: vec![ModalityTokenCount::new("TEXT", prompt_token_count)],
                candidates_tokens_details,
                extra: HashMap::new(),
            }),
            model_version: Some(self.model_version.clone()),
            extra: HashMap::new(),
        })
    }
}

impl MockGeminiProvider {
    /// 计算 Gemini 请求中的 token 数量。
    pub async fn count_tokens(
        &self,
        request: CountTokensRequest,
    ) -> Result<CountTokensResponse, ProviderError> {
        let (system_instruction, contents) = request.input();
        if contents.is_empty() {
            return Err(ProviderError::EmptyMessages);
        }

        Ok(CountTokensResponse {
            total_tokens: count_input_tokens(system_instruction, contents),
            ..CountTokensResponse::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_生成确定性候选和用量() {
        let provider = MockGeminiProvider::new();
        let request = GenerateContentRequest {
            contents: vec![
                Content::text("user", "first prompt"),
                Content::text("model", "previous answer"),
                Content::text("user", "hello gemini"),
            ],
            system_instruction: Some(Content::text("system", "be concise")),
            generation_config: None,
            extra: HashMap::new(),
        };

        let first = provider
            .generate_content(request.clone())
            .await
            .expect("生成成功");
        let second = provider.generate_content(request).await.expect("生成成功");

        assert_eq!(first, second);
        assert_eq!(first.candidates.len(), 1);
        assert_eq!(first.candidates[0].content.role.as_deref(), Some("model"));
        assert_eq!(
            first.candidates[0].content.parts[0].text.as_deref(),
            Some("Mock response: hello gemini")
        );
        assert_eq!(first.candidates[0].finish_reason, "STOP");
        assert_eq!(
            first.usage_metadata,
            Some(UsageMetadata {
                prompt_token_count: 8,
                candidates_token_count: 4,
                total_token_count: 12,
                cached_content_token_count: 0,
                prompt_tokens_details: vec![ModalityTokenCount::new("TEXT", 8)],
                candidates_tokens_details: vec![ModalityTokenCount::new("TEXT", 4)],
                extra: HashMap::new(),
            })
        );
        assert_eq!(first.candidates[0].index, 0);
        assert_eq!(first.model_version.as_deref(), Some("gemini-mock"));
    }

    #[test]
    fn dto_按_gemini_字段名往返序列化() {
        let request = GenerateContentRequest {
            contents: vec![Content::text("user", "hello")],
            system_instruction: Some(Content::text("system", "answer briefly")),
            generation_config: Some(GenerationConfig {
                temperature: Some(0.5),
                max_output_tokens: Some(32),
                response_modalities: vec!["TEXT".to_owned(), "IMAGE".to_owned()],
                extra: HashMap::new(),
            }),
            extra: HashMap::new(),
        };

        let value = serde_json::to_value(&request).expect("序列化成功");
        assert_eq!(
            value["systemInstruction"]["parts"][0]["text"],
            "answer briefly"
        );
        assert_eq!(value["generationConfig"]["maxOutputTokens"], 32);
        assert_eq!(value["generationConfig"]["responseModalities"][1], "IMAGE");
        assert!(value.get("system_instruction").is_none());

        let decoded: GenerateContentRequest = serde_json::from_value(value).expect("反序列化成功");
        assert_eq!(decoded, request);
    }

    #[test]
    fn 响应用量使用_gemini_字段名() {
        let response = GenerateContentResponse {
            candidates: vec![Candidate {
                content: Content::text("model", "done"),
                finish_reason: "STOP".to_owned(),
                index: 0,
                extra: HashMap::new(),
            }],
            usage_metadata: Some(UsageMetadata {
                prompt_token_count: 1,
                candidates_token_count: 1,
                total_token_count: 2,
                cached_content_token_count: 1,
                prompt_tokens_details: vec![ModalityTokenCount::new("TEXT", 1)],
                candidates_tokens_details: vec![ModalityTokenCount::new("TEXT", 1)],
                extra: HashMap::new(),
            }),
            model_version: Some("gemini-test".to_owned()),
            extra: HashMap::new(),
        };

        let value = serde_json::to_value(response).expect("序列化成功");
        assert_eq!(value["candidates"][0]["finishReason"], "STOP");
        assert_eq!(value["usageMetadata"]["promptTokenCount"], 1);
        assert_eq!(value["usageMetadata"]["candidatesTokenCount"], 1);
        assert_eq!(value["usageMetadata"]["totalTokenCount"], 2);
        assert_eq!(value["usageMetadata"]["cachedContentTokenCount"], 1);
        assert_eq!(
            value["usageMetadata"]["promptTokensDetails"][0]["modality"],
            "TEXT"
        );
        assert_eq!(value["candidates"][0]["index"], 0);
        assert_eq!(value["modelVersion"], "gemini-test");
    }

    #[tokio::test]
    async fn 空内容请求被拒绝() {
        let error = MockGeminiProvider::new()
            .generate_content(GenerateContentRequest::default())
            .await
            .expect_err("应拒绝空内容");

        assert!(matches!(error, ProviderError::EmptyMessages));
    }

    #[tokio::test]
    async fn count_tokens_支持直接内容和完整生成请求() {
        let provider = MockGeminiProvider::new();
        let direct = provider
            .count_tokens(CountTokensRequest::new(vec![
                Content::text("user", "hello gemini"),
                Content::text("model", "previous answer"),
            ]))
            .await
            .expect("计数成功");
        assert_eq!(direct.total_tokens, 4);

        let nested = provider
            .count_tokens(CountTokensRequest::from_generate_content(
                GenerateContentRequest {
                    contents: vec![Content::text("user", "hello gemini")],
                    system_instruction: Some(Content::text("system", "answer very briefly")),
                    generation_config: None,
                    extra: HashMap::new(),
                },
            ))
            .await
            .expect("完整请求计数成功");
        assert_eq!(nested.total_tokens, 5);
    }

    #[tokio::test]
    async fn 流式动作复用生成_dto() {
        let request = GenerateContentRequest::new(vec![Content::text("user", "hello stream")]);
        let response = MockGeminiProvider::new()
            .stream_generate_content(request)
            .await
            .expect("流式数据生成成功");

        assert_eq!(
            response.candidates[0].content.parts[0].text.as_deref(),
            Some("Mock response: hello stream")
        );
    }

    #[tokio::test]
    async fn 响应可拆分为保留完成信息的流式块() {
        let request = GenerateContentRequest {
            contents: vec![Content::text("user", "draw one image")],
            generation_config: Some(GenerationConfig {
                response_modalities: vec!["TEXT".to_owned(), "IMAGE".to_owned()],
                ..GenerationConfig::default()
            }),
            ..GenerateContentRequest::default()
        };
        let response = MockGeminiProvider::new()
            .generate_content(request)
            .await
            .expect("响应生成成功");
        let chunks = stream_chunks(&response);

        assert!(chunks.len() > 1);
        assert!(
            chunks[..chunks.len() - 1]
                .iter()
                .all(|chunk| chunk.usage_metadata.is_none()
                    && chunk.candidates[0].finish_reason.is_empty())
        );
        let last = chunks.last().expect("应有最后一块");
        assert_eq!(last.candidates[0].finish_reason, "STOP");
        assert_eq!(last.usage_metadata, response.usage_metadata);
        assert_eq!(last.candidates[0].content.parts.len(), 2);
        assert!(
            last.candidates[0].content.parts[1]
                .extra
                .contains_key("inlineData")
        );
        let streamed_text = chunks
            .iter()
            .filter_map(|chunk| chunk.candidates[0].content.parts[0].text.as_deref())
            .collect::<String>();
        assert_eq!(streamed_text, "Mock response: draw one image");
    }

    #[tokio::test]
    async fn image_模态返回文本和_png_inline_data() {
        let request = GenerateContentRequest {
            contents: vec![Content::text("user", "draw a test image")],
            generation_config: Some(GenerationConfig {
                response_modalities: vec!["TEXT".to_owned(), "image".to_owned()],
                ..GenerationConfig::default()
            }),
            ..GenerateContentRequest::default()
        };
        let response = MockGeminiProvider::new()
            .stream_generate_content(request)
            .await
            .expect("图片响应生成成功");

        let candidate = &response.candidates[0];
        assert_eq!(candidate.content.parts.len(), 2);
        assert!(candidate.content.parts[0].text.is_some());
        let inline_data = &candidate.content.parts[1].extra["inlineData"];
        assert_eq!(inline_data["mimeType"], "image/png");
        assert_eq!(inline_data["data"], assets::png_base64());

        let usage = response.usage_metadata.as_ref().expect("应返回用量");
        assert!(
            usage
                .candidates_tokens_details
                .iter()
                .any(|detail| detail.modality == "IMAGE" && detail.token_count > 0)
        );
        let value = serde_json::to_value(candidate).expect("候选序列化成功");
        assert!(value["content"]["parts"][1].get("inlineData").is_some());
        assert!(value["content"]["parts"][1].get("inline_data").is_none());
    }

    #[tokio::test]
    async fn tts_模型返回_wav_inline_data() {
        let response = MockGeminiProvider::new()
            .with_model_version("gemini-3.1-flash-tts-preview")
            .generate_content(GenerateContentRequest::new(vec![Content::text(
                "user",
                "read this aloud",
            )]))
            .await
            .expect("音频响应生成成功");

        let candidate = &response.candidates[0];
        assert_eq!(candidate.content.parts.len(), 1);
        assert!(candidate.content.parts[0].text.is_none());
        let inline_data = &candidate.content.parts[0].extra["inlineData"];
        assert_eq!(inline_data["mimeType"], "audio/wav");
        assert_eq!(inline_data["data"], assets::wav_base64());

        let usage = response.usage_metadata.as_ref().expect("应返回用量");
        assert_eq!(usage.candidates_token_count, MOCK_MEDIA_TOKEN_COUNT);
        assert_eq!(
            usage.candidates_tokens_details,
            vec![ModalityTokenCount::new("AUDIO", MOCK_MEDIA_TOKEN_COUNT)]
        );
    }

    #[test]
    fn count_tokens_dto_使用_gemini_字段名() {
        let request = CountTokensRequest::from_generate_content(GenerateContentRequest::new(vec![
            Content::text("user", "hello"),
        ]));
        let value = serde_json::to_value(&request).expect("序列化成功");
        assert_eq!(
            value["generateContentRequest"]["contents"][0]["parts"][0]["text"],
            "hello"
        );

        let response = serde_json::to_value(CountTokensResponse {
            total_tokens: 3,
            ..CountTokensResponse::default()
        })
        .expect("响应序列化成功");
        assert_eq!(response["totalTokens"], 3);
    }

    #[test]
    fn 错误信封按_gemini_字段往返序列化() {
        let response = ErrorResponse::new(400, "INVALID_ARGUMENT", "请求内容无效");
        let value = serde_json::to_value(&response).expect("错误信封序列化成功");
        assert_eq!(
            value,
            serde_json::json!({
                "error": {
                    "code": 400,
                    "message": "请求内容无效",
                    "status": "INVALID_ARGUMENT",
                },
            })
        );
        let decoded: ErrorResponse = serde_json::from_value(value).expect("错误信封反序列化成功");
        assert_eq!(decoded, response);
    }

    #[test]
    fn 未知字段可以完整往返() {
        let input = serde_json::json!({
            "contents": [{
                "role": "user",
                "parts": [{"text": "hello", "thoughtSignature": "signature"}],
                "contentTag": "history"
            }],
            "generationConfig": {
                "temperature": 0.2,
                "responseModalities": ["TEXT", "IMAGE"],
                "thinkingConfig": {"thinkingBudget": 1024}
            },
            "tools": [{"functionDeclarations": []}]
        });
        let request: GenerateContentRequest =
            serde_json::from_value(input.clone()).expect("请求反序列化成功");
        assert_eq!(
            serde_json::to_value(request).expect("请求序列化成功"),
            input
        );

        let output = serde_json::json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "done", "thought": true}],
                    "contentTag": "answer"
                },
                "finishReason": "STOP",
                "index": 0,
                "safetyRatings": []
            }],
            "usageMetadata": {
                "promptTokenCount": 2,
                "candidatesTokenCount": 1,
                "totalTokenCount": 3,
                "cachedContentTokenCount": 1,
                "promptTokensDetails": [{
                    "modality": "TEXT",
                    "tokenCount": 2,
                    "detailTag": "prompt"
                }],
                "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 1}],
                "trafficType": "ON_DEMAND"
            },
            "modelVersion": "gemini-2.5-pro",
            "responseId": "response-1"
        });
        let response: GenerateContentResponse =
            serde_json::from_value(output.clone()).expect("响应反序列化成功");
        assert_eq!(
            serde_json::to_value(response).expect("响应序列化成功"),
            output
        );
    }

    #[test]
    fn 解析各版本和_vertex_模型动作路径() {
        let cases = [
            (
                "/v1/models/gemini-2.5-pro:generateContent",
                "gemini-2.5-pro",
                GeminiAction::GenerateContent,
            ),
            (
                "/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse&key=test",
                "gemini-2.5-flash",
                GeminiAction::StreamGenerateContent,
            ),
            (
                "/v1alpha/models/gemini-exp:countTokens",
                "gemini-exp",
                GeminiAction::CountTokens,
            ),
            (
                "/v1/projects/project/locations/us-central1/publishers/google/models/gemini-pro:generateContent",
                "gemini-pro",
                GeminiAction::GenerateContent,
            ),
        ];

        for (path, expected_model, expected_action) in cases {
            let parsed = parse_model_action_path(path).expect("路径应可解析");
            assert_eq!(parsed.model, expected_model);
            assert_eq!(parsed.action, expected_action);
        }
    }

    #[test]
    fn 拒绝不支持版本和未知动作() {
        for path in [
            "/v2/models/gemini-pro:generateContent",
            "/v1beta/models/gemini-pro:unknown",
            "/v1beta/models/:generateContent",
            "/v1beta/models/gemini-pro",
        ] {
            assert_eq!(parse_model_action_path(path), None);
        }
    }
}
