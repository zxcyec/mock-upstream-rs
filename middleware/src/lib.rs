//! HTTP 中间件，负责 API Key 鉴权和通用请求追踪。

use axum::http::{Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::fmt;
use std::sync::Arc;
use thiserror::Error;
use tower::Layer;
use tower_http::trace::{MakeSpan, TraceLayer};
use tower_http::validate_request::{
    ValidateRequest, ValidateRequestHeader, ValidateRequestHeaderLayer,
};

/// API Key 的读取位置。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KeySource {
    /// 标准 `Authorization: Bearer <key>`。
    Bearer,
    /// `x-api-key: <key>`。
    XApiKey,
    /// 依次尝试 Bearer、x-api-key 和 Gemini 的 `?key=`。
    #[default]
    Either,
}

/// API Key 鉴权配置。
#[derive(Clone)]
pub struct ApiKeyConfig {
    expected_key: Arc<str>,
    source: KeySource,
    public_paths: Arc<[String]>,
}

impl fmt::Debug for ApiKeyConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ApiKeyConfig")
            .field("expected_key", &"<redacted>")
            .field("source", &self.source)
            .field("public_paths", &self.public_paths)
            .finish()
    }
}

impl ApiKeyConfig {
    /// 使用指定密钥创建鉴权配置。
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            expected_key: Arc::from(key.into()),
            source: KeySource::Either,
            public_paths: Arc::from([
                "/".to_owned(),
                "/health".to_owned(),
                "/__mock/healthz".to_owned(),
                "/__mock/requests".to_owned(),
                "/__mock/behavior".to_owned(),
                "/__assets/mock-image.png".to_owned(),
                "/__assets/mock-video.mp4".to_owned(),
                "/__assets/mock-audio.wav".to_owned(),
            ]),
        }
    }

    /// 创建鉴权配置，并拒绝空密钥。
    pub fn try_new(key: impl Into<String>) -> Result<Self, AuthConfigError> {
        let config = Self::new(key);
        if config.expected_key.trim().is_empty() {
            Err(AuthConfigError::EmptyKey)
        } else {
            Ok(config)
        }
    }

    pub fn with_source(mut self, source: KeySource) -> Self {
        self.source = source;
        self
    }

    /// 替换不需要鉴权的路径列表。
    pub fn with_public_paths<I, S>(mut self, paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.public_paths = paths.into_iter().map(Into::into).collect::<Vec<_>>().into();
        self
    }

    pub fn source(&self) -> KeySource {
        self.source
    }

    pub fn is_public_path(&self, path: &str) -> bool {
        self.public_paths.iter().any(|item| item == path)
    }

    fn verify_request<B>(&self, request: &Request<B>) -> Result<(), AuthError> {
        if self.is_public_path(request.uri().path()) {
            return Ok(());
        }
        let bearer = request
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(bearer_key);
        let x_api_key = request
            .headers()
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .map(str::trim);
        // Gemini 原生接口习惯通过 `?key=` 传递凭据，这里与两种请求头统一校验。
        let query_key = request.uri().query().and_then(|query| {
            form_urlencoded::parse(query.as_bytes())
                .find_map(|(name, value)| (name == "key").then(|| value.into_owned()))
        });
        let valid = match self.source {
            KeySource::Bearer => key_matches(bearer, &self.expected_key),
            KeySource::XApiKey => key_matches(x_api_key, &self.expected_key),
            KeySource::Either => {
                key_matches(bearer, &self.expected_key)
                    || key_matches(x_api_key, &self.expected_key)
                    || key_matches(query_key.as_deref(), &self.expected_key)
            }
        };
        if !self.expected_key.trim().is_empty() && valid {
            Ok(())
        } else {
            Err(AuthError::Unauthorized)
        }
    }
}

fn key_matches(candidate: Option<&str>, expected: &str) -> bool {
    let Some(candidate) = candidate else {
        return false;
    };
    let candidate = candidate.as_bytes();
    let expected = expected.as_bytes();
    let mut difference = candidate.len() ^ expected.len();
    for index in 0..candidate.len().max(expected.len()) {
        let left = candidate.get(index).copied().unwrap_or_default();
        let right = expected.get(index).copied().unwrap_or_default();
        difference |= usize::from(left ^ right);
    }
    difference == 0
}

fn bearer_key(value: &str) -> Option<&str> {
    let value = value.trim();
    let separator = value.find(|character: char| character.is_ascii_whitespace())?;
    let (scheme, credential) = value.split_at(separator);
    let credential = credential.trim();
    (scheme.eq_ignore_ascii_case("bearer") && !credential.is_empty()).then_some(credential)
}

/// 鉴权失败原因。
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum AuthError {
    #[error("缺少或无效的 API Key")]
    Unauthorized,
}

/// 鉴权配置错误。
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum AuthConfigError {
    #[error("API Key 不能为空")]
    EmptyKey,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Debug, Serialize)]
struct ErrorDetail {
    message: &'static str,
    r#type: &'static str,
    code: &'static str,
}

impl IntoResponse for AuthError {
    fn into_response(self) -> Response {
        self.into_response_for(KeySource::Either)
    }
}

impl AuthError {
    fn into_response_for(self, source: KeySource) -> Response {
        let body = ErrorBody {
            error: ErrorDetail {
                message: "缺少或无效的 API Key",
                r#type: "authentication_error",
                code: "invalid_api_key",
            },
        };
        let mut response = (StatusCode::UNAUTHORIZED, axum::Json(body)).into_response();
        if source != KeySource::XApiKey {
            response.headers_mut().insert(
                header::WWW_AUTHENTICATE,
                http::HeaderValue::from_static("Bearer"),
            );
        }
        response
    }
}

/// 使用 tower-http 请求校验层实现的 API Key 鉴权。
#[derive(Clone)]
pub struct ApiKeyLayer {
    validator: ApiKeyValidator,
}

impl fmt::Debug for ApiKeyLayer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ApiKeyLayer")
            .field("validator", &self.validator)
            .finish()
    }
}

impl ApiKeyLayer {
    pub fn new(config: ApiKeyConfig) -> Self {
        Self {
            validator: ApiKeyValidator { config },
        }
    }

    pub fn config(&self) -> &ApiKeyConfig {
        &self.validator.config
    }
}

#[derive(Clone)]
#[doc(hidden)]
pub struct ApiKeyValidator {
    config: ApiKeyConfig,
}

impl fmt::Debug for ApiKeyValidator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ApiKeyValidator")
            .field("config", &self.config)
            .finish()
    }
}

impl<B> ValidateRequest<B> for ApiKeyValidator {
    type ResponseBody = axum::body::Body;

    fn validate(&mut self, request: &mut Request<B>) -> Result<(), Response<Self::ResponseBody>> {
        self.config
            .verify_request(request)
            .map_err(|error| error.into_response_for(self.config.source()))
    }
}

impl<S> Layer<S> for ApiKeyLayer {
    type Service = ValidateRequestHeader<S, ApiKeyValidator>;

    fn layer(&self, inner: S) -> Self::Service {
        ValidateRequestHeaderLayer::custom(self.validator.clone()).layer(inner)
    }
}

/// 为路由增加结构化请求追踪层。
#[derive(Debug, Clone, Copy, Default)]
#[doc(hidden)]
pub struct RequestPathMakeSpan;

impl<B> MakeSpan<B> for RequestPathMakeSpan {
    fn make_span(&mut self, request: &Request<B>) -> tracing::Span {
        tracing::debug_span!(
            "request",
            method = %request.method(),
            path = %request.uri().path(),
            version = ?request.version(),
        )
    }
}

/// 构造不记录查询参数和请求头的追踪层，避免 API Key 进入日志。
pub fn trace_layer() -> TraceLayer<
    tower_http::classify::SharedClassifier<tower_http::classify::ServerErrorsAsFailures>,
    RequestPathMakeSpan,
> {
    TraceLayer::new_for_http().make_span_with(RequestPathMakeSpan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::http::Request;
    use axum::routing::get;
    use tower::ServiceExt;
    use tower_http::sensitive_headers::SetSensitiveRequestHeadersLayer;

    fn service_with_config(
        config: ApiKeyConfig,
    ) -> impl tower::Service<
        Request<axum::body::Body>,
        Response = Response,
        Error = std::convert::Infallible,
    > + Clone {
        ApiKeyLayer::new(config).layer(tower::service_fn(|_| async {
            Ok::<_, std::convert::Infallible>(Response::new(axum::body::Body::from("ok")))
        }))
    }

    fn service() -> impl tower::Service<
        Request<axum::body::Body>,
        Response = Response,
        Error = std::convert::Infallible,
    > + Clone {
        service_with_config(ApiKeyConfig::new("secret"))
    }

    #[tokio::test]
    async fn accepts_bearer_x_api_key_and_gemini_query_key() {
        let response = service()
            .oneshot(
                Request::get("/v1/models")
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let response = service()
            .clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("x-api-key", "secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let response = service()
            .oneshot(
                Request::get("/v1beta/models/gemini-mock:generateContent?key=secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn bearer_方案忽略大小写并支持多个空格() {
        for value in ["bearer secret", "BEARER   secret", "Bearer\tsecret"] {
            let response = service()
                .oneshot(
                    Request::get("/v1/models")
                        .header(header::AUTHORIZATION, value)
                        .body(axum::body::Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "凭据为 {value}");
        }

        let response = service()
            .oneshot(
                Request::get("/v1/models")
                    .header(header::AUTHORIZATION, "Basic secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn gemini_query_key_按照表单规则解码() {
        let response = service_with_config(ApiKeyConfig::new("secret+value & more"))
            .oneshot(
                Request::get(
                    "/v1beta/models/gemini-mock:generateContent?key=secret%2Bvalue+%26+more",
                )
                .body(axum::body::Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn query_key_不能绕过仅_bearer_配置() {
        let config = ApiKeyConfig::new("secret").with_source(KeySource::Bearer);
        let response = service_with_config(config)
            .oneshot(
                Request::get("/v1/models?key=secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn rejects_invalid_key_and_allows_public_path() {
        let response = service()
            .clone()
            .oneshot(
                Request::get("/v1/models")
                    .header("x-api-key", "wrong")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let response = service()
            .oneshot(
                Request::get("/health")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        for path in [
            "/__mock/requests",
            "/__mock/behavior",
            "/__assets/mock-image.png",
            "/__assets/mock-video.mp4",
            "/__assets/mock-audio.wav",
        ] {
            let response = service()
                .oneshot(Request::get(path).body(axum::body::Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "路径为 {path}");
        }
    }

    #[tokio::test]
    async fn 公开路径使用精确匹配() {
        let public = service()
            .oneshot(
                Request::get("/health?key=wrong")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(public.status(), StatusCode::OK);

        for path in ["/health/", "/__mock/healthz/extra", "/%68ealth"] {
            let response = service()
                .oneshot(Request::get(path).body(axum::body::Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "路径为 {path}");
        }
    }

    #[tokio::test]
    async fn route_layer_不会把未知路由改成_401() {
        let app = Router::new()
            .route("/protected", get(|| async { "ok" }))
            .route_layer(ApiKeyLayer::new(ApiKeyConfig::new("secret")));

        let protected = app
            .clone()
            .oneshot(
                Request::get("/protected")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(protected.status(), StatusCode::UNAUTHORIZED);

        let missing = app
            .oneshot(
                Request::get("/missing")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn tower_http_标记两种鉴权头为敏感值() {
        let service = SetSensitiveRequestHeadersLayer::new([
            header::AUTHORIZATION,
            http::HeaderName::from_static("x-api-key"),
        ])
        .layer(tower::service_fn(
            |request: Request<axum::body::Body>| async move {
                assert!(request.headers()[header::AUTHORIZATION].is_sensitive());
                assert!(request.headers()["x-api-key"].is_sensitive());
                Ok::<_, std::convert::Infallible>(Response::new(axum::body::Body::empty()))
            },
        ));

        let response = service
            .oneshot(
                Request::get("/v1/models")
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .header("x-api-key", "secret")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[test]
    fn debug_输出不包含_api_key() {
        let debug = format!("{:?}", ApiKeyConfig::new("never-log-this-secret"));
        assert!(!debug.contains("never-log-this-secret"));
        assert!(debug.contains("<redacted>"));
    }
}
