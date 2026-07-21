//! 上游平台业务与平台模块入口。
//!
//! 公共层只定义平台无关的错误和具体 Provider 集合。每个平台的请求、响应、
//! 业务方法以及流式数据结构都放在自己的模块中，避免不同协议相互污染。

use thiserror::Error;

pub mod anthropic;
pub mod assets;
pub mod dashscope;
pub mod gemini;
pub mod minimax;
pub mod openai;
pub mod zhipu;

/// Provider 执行请求时返回的统一错误。
#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("请求中的模型不能为空")]
    EmptyModel,
    #[error("请求至少需要一条消息")]
    EmptyMessages,
    #[error("不支持的模型: {0}")]
    UnsupportedModel(String),
    #[error("provider 内部错误: {0}")]
    Internal(String),
}

/// OpenAI mock 类型的便捷导出。
pub use openai::MockOpenAiProvider;

/// 兼容旧调用方的 OpenAI mock 类型别名。
pub type OpenAIProvider = MockOpenAiProvider;

/// 兼容常见大小写写法的 OpenAI mock 类型别名。
pub type MockOpenAIProvider = MockOpenAiProvider;

/// 各平台 mock 的根模块导出，具体 DTO 仍保留在对应平台模块中。
pub use anthropic::MockAnthropicProvider;
pub use dashscope::MockDashscopeProvider;
pub use gemini::MockGeminiProvider;
pub use minimax::MockMiniMaxProvider;
pub use zhipu::MockZhipuProvider;

/// 服务默认启用的具体 Provider 集合。
///
/// 使用具体类型保留静态分发，同时避免 HTTP 路由暴露与平台数量相关的泛型参数。
#[derive(Debug, Clone, Default)]
pub struct Providers {
    pub openai: MockOpenAiProvider,
    pub anthropic: MockAnthropicProvider,
    pub gemini: MockGeminiProvider,
    pub dashscope: MockDashscopeProvider,
    pub zhipu: MockZhipuProvider,
    pub minimax: MockMiniMaxProvider,
}

impl Providers {
    /// 创建全部使用默认实现的 Provider 集合。
    pub fn new() -> Self {
        Self::default()
    }
}

/// 兼容 DashScope 官方名称大小写的类型别名。
pub type MockDashScopeProvider = MockDashscopeProvider;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 具体_provider_集合可使用默认实现() {
        let providers = Providers::new();
        assert!(!providers.openai.model_list().is_empty());
    }
}
