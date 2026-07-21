//! 服务配置的定义、合并与校验。

use figment::providers::{Env, Format, Serialized, Toml};
use figment::{Figment, Provider};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const DEFAULT_CONFIG_FILE: &str = "config.toml";
pub const DEFAULT_API_KEY: &str = "sk-mock-secret";

#[derive(Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub queue: QueueConfig,
    pub auth: AuthConfig,
    pub logging: LoggingConfig,
}

impl fmt::Debug for AppConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AppConfig")
            .field("server", &self.server)
            .field("queue", &self.queue)
            .field("auth", &self.auth)
            .field("logging", &self.logging)
            .finish()
    }
}

impl AppConfig {
    /// 从默认值、可选 TOML 文件和环境变量加载配置。
    pub fn load() -> Result<Self, ConfigError> {
        let explicit_path = std::env::var_os("MOCK_CONFIG").map(PathBuf::from);
        if let Some(path) = explicit_path {
            Self::load_from_path(path)
        } else {
            let default_path = Path::new(DEFAULT_CONFIG_FILE);
            if default_path.is_file() {
                Self::load_from_path(default_path)
            } else {
                Self::from_figment(base_figment().merge(environment_provider()))
            }
        }
    }

    /// 从指定 TOML 文件加载配置，环境变量仍拥有最高优先级。
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        if !path.is_file() {
            return Err(ConfigError::FileNotFound(path.to_path_buf()));
        }
        Self::from_figment(
            base_figment()
                .merge(Toml::file_exact(path))
                .merge(environment_provider()),
        )
    }

    /// 从已经组装好的 Figment 提取并校验配置，便于嵌入与测试。
    pub fn from_figment(figment: Figment) -> Result<Self, ConfigError> {
        let mut config: Self = figment
            .extract()
            .map_err(|error| ConfigError::Extract(Box::new(error)))?;
        config.normalize();
        config.validate()?;
        Ok(config)
    }

    pub fn bind_address(&self) -> Result<SocketAddr, ConfigError> {
        self.server
            .bind_addr
            .parse()
            .map_err(|source| ConfigError::InvalidBindAddress {
                value: self.server.bind_addr.clone(),
                source,
            })
    }

    fn normalize(&mut self) {
        self.server.bind_addr = self.server.bind_addr.trim().to_owned();
        self.auth.api_key = self.auth.api_key.trim().to_owned();
        self.logging.filter = self.logging.filter.trim().to_owned();
    }

    fn validate(&self) -> Result<(), ConfigError> {
        self.bind_address()?;
        if self.queue.capacity == 0 {
            return Err(ConfigError::ZeroQueueCapacity);
        }
        if self.auth.api_key.is_empty() {
            return Err(ConfigError::EmptyApiKey);
        }
        if self.logging.filter.is_empty() {
            return Err(ConfigError::EmptyLogFilter);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    pub bind_addr: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:9050".to_owned(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct QueueConfig {
    pub capacity: usize,
    pub image_task_delay_ms: u64,
    pub video_task_delay_ms: u64,
}

impl Default for QueueConfig {
    fn default() -> Self {
        Self {
            capacity: 256,
            image_task_delay_ms: 50,
            video_task_delay_ms: 100,
        }
    }
}

fn default_api_key() -> String {
    DEFAULT_API_KEY.to_owned()
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct AuthConfig {
    #[serde(default = "default_api_key")]
    pub api_key: String,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            api_key: default_api_key(),
        }
    }
}

impl fmt::Debug for AuthConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthConfig")
            .field("api_key", &"<redacted>")
            .finish()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingConfig {
    pub filter: String,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            filter: "info,hyper=warn,tower_http=warn".to_owned(),
        }
    }
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("配置文件不存在: {0}")]
    FileNotFound(PathBuf),
    #[error("无法加载配置: {0}")]
    Extract(Box<figment::Error>),
    #[error("无法解析监听地址 `{value}`: {source}")]
    InvalidBindAddress {
        value: String,
        source: std::net::AddrParseError,
    },
    #[error("队列容量必须大于零")]
    ZeroQueueCapacity,
    #[error("API Key 不能为空")]
    EmptyApiKey,
    #[error("日志过滤器不能为空")]
    EmptyLogFilter,
}

fn base_figment() -> Figment {
    Figment::from(Serialized::defaults(AppConfig::default()))
}

fn environment_provider() -> impl Provider {
    let has_primary_address = std::env::var_os("MOCK_UPSTREAM_ADDR").is_some();
    Env::raw()
        .filter_map(move |key| environment_field(key.as_str(), has_primary_address).map(Into::into))
}

fn environment_field(key: &str, has_primary_address: bool) -> Option<&'static str> {
    match key {
        "mock_upstream_addr" => Some("server.bind_addr"),
        "mock_bind_addr" if !has_primary_address => Some("server.bind_addr"),
        "mock_queue_capacity" => Some("queue.capacity"),
        "mock_image_task_delay_ms" => Some("queue.image_task_delay_ms"),
        "mock_video_task_delay_ms" => Some("queue.video_task_delay_ms"),
        "mock_api_key" => Some("auth.api_key"),
        "rust_log" => Some("logging.filter"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toml(source: &str) -> Figment {
        base_figment().merge(Toml::string(source))
    }

    #[test]
    fn 默认配置可直接使用() {
        let config = AppConfig::from_figment(base_figment()).expect("默认配置应有效");
        assert_eq!(
            config.bind_address().unwrap(),
            "127.0.0.1:9050".parse().unwrap()
        );
        assert_eq!(config.queue.capacity, 256);
        assert_eq!(config.queue.image_task_delay_ms, 50);
        assert_eq!(config.queue.video_task_delay_ms, 100);
        assert_eq!(config.auth.api_key, DEFAULT_API_KEY);
    }

    #[test]
    fn toml_按分组覆盖默认值() {
        let config = AppConfig::from_figment(toml(
            r#"
                [server]
                bind_addr = "0.0.0.0:19050"

                [queue]
                capacity = 32
                image_task_delay_ms = 5

                [auth]
                api_key = "secret"

                [logging]
                filter = "debug"
            "#,
        ))
        .expect("TOML 配置应有效");

        assert_eq!(config.server.bind_addr, "0.0.0.0:19050");
        assert_eq!(config.queue.capacity, 32);
        assert_eq!(config.queue.image_task_delay_ms, 5);
        assert_eq!(config.queue.video_task_delay_ms, 100);
        assert_eq!(config.auth.api_key, "secret");
        assert_eq!(config.logging.filter, "debug");
    }

    #[test]
    fn 未知字段和非法值会拒绝启动() {
        let unknown = AppConfig::from_figment(toml("[queue]\ncapcity = 12"));
        assert!(unknown.is_err());

        let zero = AppConfig::from_figment(toml("[queue]\ncapacity = 0"));
        assert!(matches!(zero, Err(ConfigError::ZeroQueueCapacity)));

        let address = AppConfig::from_figment(toml("[server]\nbind_addr = 'invalid'"));
        assert!(matches!(
            address,
            Err(ConfigError::InvalidBindAddress { .. })
        ));
    }

    #[test]
    fn 缺少密钥使用默认值且空白密钥被拒绝() {
        let config = AppConfig::from_figment(Figment::new().merge(Toml::string("[auth]")))
            .expect("缺少密钥时应使用默认值");
        assert_eq!(config.auth.api_key, DEFAULT_API_KEY);

        let blank = AppConfig::from_figment(toml("[auth]\napi_key = '  '"));
        assert!(matches!(blank, Err(ConfigError::EmptyApiKey)));
    }

    #[test]
    fn 调试输出对密钥脱敏() {
        let config = AppConfig::from_figment(toml("[auth]\napi_key = 'never-print-me'"))
            .expect("密钥配置应有效");
        let debug = format!("{config:?}");
        assert!(!debug.contains("never-print-me"));
        assert!(debug.contains("<redacted>"));
    }

    #[test]
    fn 环境变量映射到分组字段且主地址优先() {
        assert_eq!(
            environment_field("mock_upstream_addr", false),
            Some("server.bind_addr")
        );
        assert_eq!(
            environment_field("mock_bind_addr", false),
            Some("server.bind_addr")
        );
        assert_eq!(environment_field("mock_bind_addr", true), None);
        assert_eq!(
            environment_field("mock_queue_capacity", false),
            Some("queue.capacity")
        );
        assert_eq!(
            environment_field("mock_api_key", false),
            Some("auth.api_key")
        );
        assert_eq!(environment_field("rust_log", false), Some("logging.filter"));
        assert_eq!(environment_field("mock_config", false), None);
    }
}
