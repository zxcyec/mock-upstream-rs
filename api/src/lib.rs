//! HTTP 路由和请求分发。

pub mod control;
mod error;
pub mod routes;
mod state;
mod transport;

use axum::Router;
pub use error::ApiError;
pub use state::{AppState, TaskLifecycle, TaskProtocol, TaskRecord, TaskStore};

/// 构建完整 Axum 路由。
pub fn router(state: AppState) -> Router {
    let mock_control = state.mock_control();
    Router::new()
        .merge(routes::management::router())
        .merge(routes::openai::router())
        .merge(routes::anthropic::router())
        .merge(routes::gemini::router())
        .merge(routes::dashscope::router())
        .merge(routes::zhipu::router())
        .merge(routes::minimax::router())
        .merge(routes::tasks::router())
        .fallback(not_found)
        .layer(axum::middleware::from_fn_with_state(
            mock_control,
            control::capture_and_inject,
        ))
        .with_state(state)
}

/// `build_router` 是适合 server crate 使用的语义化别名。
pub fn build_router(state: AppState) -> Router {
    router(state)
}

async fn not_found() -> ApiError {
    ApiError::NotFound
}

#[cfg(test)]
mod tests;
