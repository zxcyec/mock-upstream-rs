use anyhow::{Context, Result};
use api::{AppState, TaskLifecycle, TaskStore, build_router};
use axum::{Router, serve};
use chrono::Local;
use config::{AppConfig, QueueConfig};
use middleware::{ApiKeyConfig, ApiKeyLayer, trace_layer};
use std::time::Duration;
use task_queue_consumer::TaskConsumer;
use task_queue_producer::{Task, TaskQueue, TaskReceiver};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tower_http::sensitive_headers::SetSensitiveRequestHeadersLayer;
use tracing::{info, warn};
use tracing_subscriber::{EnvFilter, fmt, fmt::time::ChronoLocal};

fn init_tracing(filter: &str) -> Result<()> {
    let filter =
        EnvFilter::try_new(filter).with_context(|| format!("无法解析日志过滤器 `{filter}`"))?;
    let _ = fmt()
        .with_env_filter(filter)
        .with_timer(ChronoLocal::new("%Y-%m-%d %H:%M:%S%.3f".to_owned()))
        .with_target(false)
        .try_init();
    Ok(())
}

type ServerState = AppState;

/// 组装业务路由和通用中间件，生产启动与集成测试复用同一条路径。
fn build_app(state: ServerState, api_key: ApiKeyConfig) -> Router {
    info!(source = ?api_key.source(), "已启用 API Key 鉴权");
    build_router(state)
        .layer(trace_layer())
        .layer(SetSensitiveRequestHeadersLayer::new([
            axum::http::header::AUTHORIZATION,
            axum::http::header::HeaderName::from_static("x-api-key"),
        ]))
        .route_layer(ApiKeyLayer::new(api_key))
}

/// 启动任务消费者，并让它与 HTTP API 共享同一个任务状态存储。
fn spawn_task_consumer(
    receiver: TaskReceiver,
    task_store: TaskStore,
    providers: provider::Providers,
    queue_config: QueueConfig,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let result = TaskConsumer::new(receiver)
            .run_with_handler(move |task| {
                let task_store = task_store.clone();
                let providers = providers.clone();
                let queue_config = queue_config.clone();
                async move { process_task(task, task_store, &providers, &queue_config).await }
            })
            .await;
        if let Err(error) = result {
            warn!(%error, "异步任务消费者已停止");
        }
    })
}

/// 执行单个 mock 任务，并保证成功或失败都会落入可查询的终态。
async fn process_task(
    task: Task,
    task_store: TaskStore,
    providers: &provider::Providers,
    queue_config: &QueueConfig,
) -> Result<()> {
    process_task_with_wait(
        task,
        task_store,
        providers,
        queue_config,
        tokio::time::sleep,
    )
    .await
}

/// 执行任务，并允许测试在运行态和终态之间设置确定性的同步点。
async fn process_task_with_wait<W, Fut>(
    task: Task,
    task_store: TaskStore,
    providers: &provider::Providers,
    queue_config: &QueueConfig,
    wait: W,
) -> Result<()>
where
    W: FnOnce(Duration) -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let task_id = task.id.clone();
    task_store
        .update_existing(&task_id, TaskLifecycle::Running)
        .await;
    info!(task_id = %task_id, task_kind = %task.kind, "处理异步任务");

    if task.kind.starts_with("dashscope.")
        || task.kind.starts_with("zhipu.video")
        || task.kind.starts_with("minimax.video")
    {
        wait(task_processing_delay(&task.kind, queue_config)).await;
    }

    if task.kind.starts_with("zhipu.video") {
        let result = providers.zhipu.video_task_result();
        task_store.succeed(&task_id, result).await;
    } else if task.kind.starts_with("minimax.video") {
        let result = providers.minimax.video_task_result(&task_id);
        task_store.succeed(&task_id, result).await;
    } else if task.kind.starts_with("dashscope.") {
        match providers.dashscope.process_task(&task.kind, &task.payload) {
            Ok(result) => {
                task_store.succeed(&task_id, result.into()).await;
            }
            Err(error) => {
                task_store.fail(&task_id, error.to_string()).await;
            }
        }
    } else {
        task_store.succeed(&task_id, task.payload).await;
    }
    Ok(())
}

fn task_processing_delay(kind: &str, queue_config: &QueueConfig) -> Duration {
    let milliseconds = if kind.contains("video") {
        queue_config.video_task_delay_ms
    } else {
        queue_config.image_task_delay_ms
    };
    Duration::from_millis(milliseconds)
}

fn api_key_config(config: &AppConfig) -> Result<ApiKeyConfig> {
    ApiKeyConfig::try_new(config.auth.api_key.clone()).context("API Key 配置无效")
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            warn!(%error, "监听 Ctrl-C 信号失败");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(error) => warn!(%error, "监听 SIGTERM 信号失败"),
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let config = AppConfig::load().context("加载服务配置失败")?;
    init_tracing(&config.logging.filter)?;
    let address = config.bind_address()?;
    let queue = TaskQueue::try_new(config.queue.capacity)?;
    let producer = queue.producer();
    let receiver = queue.receiver();

    // API 与消费者共享同一个状态存储，保证任务状态查询能反映真实处理进度。
    let state = AppState::default().with_task_producer(producer);
    let task_store = state.task_store();
    let providers = state.provider_services();
    let _consumer = spawn_task_consumer(receiver, task_store, providers, config.queue.clone());
    let app = build_app(state, api_key_config(&config)?);
    let listener = TcpListener::bind(address)
        .await
        .with_context(|| format!("无法绑定监听地址 {address}"))?;
    info!(address = %listener.local_addr()?, "mock upstream 已启动");

    serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP 服务运行失败")?;
    info!(time = %Local::now().format("%Y-%m-%d %H:%M:%S"), "mock upstream 已停止");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode, header};
    use axum::response::Response;
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tower::ServiceExt;

    fn state() -> ServerState {
        AppState::default()
    }

    fn queue_config() -> QueueConfig {
        QueueConfig {
            image_task_delay_ms: 0,
            video_task_delay_ms: 0,
            ..QueueConfig::default()
        }
    }

    fn providers() -> provider::Providers {
        provider::Providers::default()
    }

    async fn response_json(response: Response) -> Value {
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("响应体应可读取");
        serde_json::from_slice(&body).expect("响应应为 JSON")
    }

    async fn dashscope_status(app: &Router, task_id: &str) -> Value {
        let response = app
            .clone()
            .oneshot(
                Request::get(format!("/api/v1/tasks/{task_id}"))
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(Body::empty())
                    .expect("状态请求应可构建"),
            )
            .await
            .expect("状态路由应返回响应");
        assert_eq!(response.status(), StatusCode::OK);
        response_json(response).await
    }

    /// 运行一条真实 DashScope 队列链路，并在运行态由测试显式放行。
    async fn run_dashscope_lifecycle(path: &str, payload: Value) -> Value {
        let queue = TaskQueue::new(1);
        let producer = queue.producer();
        let receiver = queue.receiver();
        let state = state().with_task_producer(producer);
        let task_store = state.task_store();
        let providers = state.provider_services();
        let app = build_app(state, ApiKeyConfig::new("secret"));

        let response = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(Body::from(payload.to_string()))
                    .expect("提交请求应可构建"),
            )
            .await
            .expect("提交路由应返回响应");
        assert_eq!(response.status(), StatusCode::OK);
        let submitted = response_json(response).await;
        assert_eq!(submitted["output"]["task_status"], "PENDING");
        let task_id = submitted["output"]["task_id"]
            .as_str()
            .expect("提交响应应包含任务标识")
            .to_owned();

        let pending = dashscope_status(&app, &task_id).await;
        assert_eq!(pending["output"]["task_status"], "PENDING");

        let (running_tx, running_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let gates = Arc::new(Mutex::new(Some((running_tx, release_rx, done_tx))));
        let queue_config = queue_config();
        let consumer = tokio::spawn(async move {
            TaskConsumer::new(receiver)
                .run_with_handler(move |task| {
                    let task_store = task_store.clone();
                    let providers = providers.clone();
                    let queue_config = queue_config.clone();
                    let (running_tx, release_rx, done_tx) = gates
                        .lock()
                        .expect("同步门锁不应中毒")
                        .take()
                        .expect("测试只提交一个任务");
                    async move {
                        let result = process_task_with_wait(
                            task,
                            task_store,
                            &providers,
                            &queue_config,
                            move |_| async move {
                                running_tx.send(()).expect("应通知任务已进入运行态");
                                release_rx.await.expect("测试应放行任务");
                            },
                        )
                        .await;
                        done_tx.send(()).expect("应通知任务已进入终态");
                        result
                    }
                })
                .await
        });

        tokio::time::timeout(Duration::from_secs(1), running_rx)
            .await
            .expect("任务应进入运行态")
            .expect("运行态通知不应取消");
        let running = dashscope_status(&app, &task_id).await;
        assert_eq!(running["output"]["task_status"], "RUNNING");

        release_tx.send(()).expect("应放行任务处理");
        tokio::time::timeout(Duration::from_secs(1), done_rx)
            .await
            .expect("任务应进入终态")
            .expect("终态通知不应取消");
        let terminal = dashscope_status(&app, &task_id).await;

        drop(app);
        let processed = tokio::time::timeout(Duration::from_secs(1), consumer)
            .await
            .expect("消费者应在发送端关闭后退出")
            .expect("消费者任务不应崩溃")
            .expect("消费者处理不应失败");
        assert_eq!(processed, 1);
        terminal
    }

    #[tokio::test]
    async fn 默认_api_key_保护业务路由() {
        let config = AppConfig::default();
        let authorization = format!("Bearer {}", config.auth.api_key);
        let app = build_app(state(), api_key_config(&config).expect("鉴权配置应有效"));
        let unauthorized = app
            .clone()
            .oneshot(
                Request::get("/v1/models")
                    .body(Body::empty())
                    .expect("请求应可构建"),
            )
            .await
            .expect("路由应返回响应");
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        let authorized = app
            .oneshot(
                Request::get("/v1/models")
                    .header(header::AUTHORIZATION, authorization)
                    .body(Body::empty())
                    .expect("请求应可构建"),
            )
            .await
            .expect("路由应返回响应");
        assert_eq!(authorized.status(), StatusCode::OK);
    }

    #[test]
    fn 任务延迟来自队列配置() {
        let config = QueueConfig {
            image_task_delay_ms: 7,
            video_task_delay_ms: 11,
            ..QueueConfig::default()
        };
        assert_eq!(
            task_processing_delay("dashscope.image", &config),
            Duration::from_millis(7)
        );
        assert_eq!(
            task_processing_delay("minimax.video", &config),
            Duration::from_millis(11)
        );
    }

    #[tokio::test]
    async fn 健康检查保持公开() {
        let response = build_app(state(), ApiKeyConfig::new("secret"))
            .oneshot(
                Request::get("/__mock/healthz")
                    .body(Body::empty())
                    .expect("请求应可构建"),
            )
            .await
            .expect("路由应返回响应");
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn 未知路由返回_404() {
        let response = build_app(state(), ApiKeyConfig::new("secret"))
            .oneshot(
                Request::get("/does-not-exist")
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(Body::empty())
                    .expect("请求应可构建"),
            )
            .await
            .expect("路由应返回响应");
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn 消费者推进共享任务状态() {
        let queue = TaskQueue::new(4);
        let producer = queue.producer();
        let receiver = queue.receiver();
        let state = state().with_task_producer(producer);
        let task_store = state.task_store();
        let consumer = spawn_task_consumer(
            receiver,
            task_store.clone(),
            state.provider_services(),
            queue_config(),
        );
        let app = build_app(state, ApiKeyConfig::new("secret"));

        let response = app
            .clone()
            .oneshot(
                Request::post("/v1/tasks")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(Body::from(r#"{"kind":"test","payload":{"value":1}}"#))
                    .expect("请求应可构建"),
            )
            .await
            .expect("路由应返回响应");
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("响应体应可读取");
        let response: Value = serde_json::from_slice(&body).expect("响应应为 JSON");
        let task_id = response["id"].as_str().expect("响应应包含任务标识");

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if task_store.get(task_id).await == Some(TaskLifecycle::Succeeded) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("任务应在超时前处理完成");

        let status = app
            .oneshot(
                Request::get(format!("/v1/tasks/{task_id}"))
                    .header(header::AUTHORIZATION, "Bearer secret")
                    .body(Body::empty())
                    .expect("请求应可构建"),
            )
            .await
            .expect("路由应返回响应");
        assert_eq!(status.status(), StatusCode::OK);
        let body = to_bytes(status.into_body(), usize::MAX)
            .await
            .expect("响应体应可读取");
        let status: Value = serde_json::from_slice(&body).expect("响应应为 JSON");
        assert_eq!(status["status"], "succeeded");

        consumer.abort();
    }

    #[tokio::test]
    async fn dashscope_图片任务保存结果数组() {
        let task_store = TaskStore::default();
        task_store
            .insert_task(
                "image-task",
                "dashscope.text2image.image-synthesis",
                api::TaskProtocol::Dashscope,
            )
            .await;
        let task = Task::with_id(
            "image-task",
            "dashscope.text2image.image-synthesis",
            json!({
                "model": "wanx-v1",
                "input": {"prompt": "cat"}
            }),
        );

        process_task(task, task_store.clone(), &providers(), &queue_config())
            .await
            .expect("图片任务应处理成功");
        let record = task_store.record("image-task").await.expect("任务应存在");
        assert_eq!(record.status, TaskLifecycle::Succeeded);
        assert_eq!(
            record.result,
            Some(json!([{ "url": "/__assets/mock-image.png" }]))
        );
    }

    #[tokio::test]
    async fn dashscope_视频任务保存视频地址() {
        let task_store = TaskStore::default();
        task_store
            .insert_task(
                "video-task",
                "dashscope.image2video.video-synthesis",
                api::TaskProtocol::Dashscope,
            )
            .await;
        let task = Task::with_id(
            "video-task",
            "dashscope.image2video.video-synthesis",
            json!({
                "model": "wan2.1-i2v",
                "input": {"img_url": "https://example.com/input.png"}
            }),
        );

        process_task(task, task_store.clone(), &providers(), &queue_config())
            .await
            .expect("视频任务应处理成功");
        let record = task_store.record("video-task").await.expect("任务应存在");
        assert_eq!(record.status, TaskLifecycle::Succeeded);
        assert_eq!(
            record.result,
            Some(json!({ "video_url": "/__assets/mock-video.mp4" }))
        );
    }

    #[tokio::test]
    async fn 不支持的_dashscope_任务保存失败原因() {
        let task_store = TaskStore::default();
        task_store
            .insert_task(
                "unknown-task",
                "dashscope.unknown.generation",
                api::TaskProtocol::Dashscope,
            )
            .await;
        let task = Task::with_id(
            "unknown-task",
            "dashscope.unknown.generation",
            json!({
                "model": "unknown",
                "input": {"prompt": "test"}
            }),
        );

        process_task(task, task_store.clone(), &providers(), &queue_config())
            .await
            .expect("失败状态写入后消费者应继续运行");
        let record = task_store.record("unknown-task").await.expect("任务应存在");
        assert_eq!(record.status, TaskLifecycle::Failed);
        assert_eq!(
            record.error.as_deref(),
            Some("不支持的 DashScope 异步任务类型: dashscope.unknown.generation")
        );
    }

    #[tokio::test]
    async fn dashscope_真实队列链路稳定经过成功生命周期() {
        let terminal = run_dashscope_lifecycle(
            "/api/v1/services/aigc/text2image/image-synthesis",
            json!({
                "model": "wanx-v1",
                "input": {"prompt": "cat"}
            }),
        )
        .await;

        assert_eq!(terminal["output"]["task_status"], "SUCCEEDED");
        assert_eq!(
            terminal["output"]["results"][0]["url"],
            "/__assets/mock-image.png"
        );
        assert_eq!(terminal["usage"]["image_count"], 1);
    }

    #[tokio::test]
    async fn dashscope_真实队列链路稳定进入失败终态() {
        let terminal = run_dashscope_lifecycle(
            "/api/v1/services/aigc/unknown/generation",
            json!({
                "model": "unknown",
                "input": {"prompt": "test"}
            }),
        )
        .await;

        assert_eq!(terminal["output"]["task_status"], "FAILED");
        assert_eq!(terminal["output"]["code"], "InternalError.Timeout");
        assert_eq!(
            terminal["output"]["message"],
            "不支持的 DashScope 异步任务类型: dashscope.unknown.generation"
        );
    }

    #[tokio::test]
    async fn 智谱视频任务保存原生结果() {
        let task_store = TaskStore::default();
        task_store.insert("zhipu-task").await;
        let task = Task::with_id("zhipu-task", "zhipu.video", Value::Null);

        process_task(task, task_store.clone(), &providers(), &queue_config())
            .await
            .expect("智谱视频任务应处理成功");
        let record = task_store.record("zhipu-task").await.expect("任务应存在");
        assert_eq!(record.status, TaskLifecycle::Succeeded);
        assert_eq!(
            record.result,
            Some(json!({
                "video_result": [{
                    "url": "/__assets/mock-video.mp4",
                    "cover_image_url": "/__assets/mock-image.png"
                }]
            }))
        );
    }

    #[tokio::test]
    async fn minimax_视频任务保存文件标识() {
        let task_store = TaskStore::default();
        task_store.insert("minimax-task").await;
        let task = Task::with_id("minimax-task", "minimax.video", Value::Null);

        process_task(task, task_store.clone(), &providers(), &queue_config())
            .await
            .expect("MiniMax 视频任务应处理成功");
        let record = task_store.record("minimax-task").await.expect("任务应存在");
        assert_eq!(record.status, TaskLifecycle::Succeeded);
        assert_eq!(
            record.result,
            Some(json!({"file_id": "mock-file-minimax-task"}))
        );
    }
}
