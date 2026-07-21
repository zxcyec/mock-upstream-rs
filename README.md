# mock-upstream-rs

使用 Rust 实现的多平台 mock 上游服务。项目以 Axum 提供 HTTP 路由，Tokio
负责异步运行和任务队列，`tower-http` 负责请求追踪与 API Key 鉴权。

## Workspace

| crate | 职责 |
| --- | --- |
| `config` | 使用 Figment 合并默认值、TOML 配置文件和环境变量，并统一校验配置 |
| `provider` | 按平台划分的具体 Service，以及 OpenAI、Anthropic、Gemini、DashScope、智谱、MiniMax 的 DTO 和 mock 业务实现 |
| `middleware` | 基于 `tower-http` 的 API Key 鉴权和请求追踪层 |
| `api` | Controller/HTTP 分发层，负责按平台注册 Axum 路由、解析请求、编写协议响应、请求捕获和任务状态存储 |
| `task-queue-producer` | Tokio 有界任务队列及生产者 |
| `task-queue-consumer` | 异步任务消费者 |
| `server` | 服务组装、日志初始化、消费者启动和优雅停机 |

`provider` 不再提供统一的泛型 Provider trait。OpenAI、Anthropic、Gemini、
DashScope、智谱和 MiniMax 分别在自己的模块中提供具体 Service；请求与响应 DTO
也由对应平台模块定义，并实现 Serde 序列化和反序列化。`provider::Providers`
集中持有服务启用的具体实现，平台业务不会依赖 HTTP 路由类型。

`api` 是 Controller/HTTP 分发层。HTTP 路由位于 `api::routes`，按 `openai`、
`anthropic`、`gemini`、`dashscope`、`zhipu`、`minimax`、`tasks`、
`management` 分模块注册；Controller 调用 `provider::Providers` 中对应的具体
Service，并将平台 DTO 写成 HTTP 或 SSE 响应。`api::AppState` 和
`api::router(AppState)` 均为非泛型入口，完整 Router 通过合并各平台路由构建。

## 运行

```bash
cargo run -p server
```

默认监听 `127.0.0.1:9050`。服务按“内置默认值 < TOML 配置文件 < 环境变量”
的优先级加载配置。默认会读取当前目录下可选的 `config.toml`；也可以通过
`MOCK_CONFIG` 指定配置文件，显式指定的文件不存在或内容无效时会拒绝启动。

```bash
cp config.example.toml config.toml
cargo run -p server
```

TOML 配置按职责分为 `[server]`、`[queue]`、`[auth]` 和 `[logging]`，完整字段
参见 `config.example.toml`。配置字段拼写错误、非法监听地址及零队列容量都会返回
错误，不会静默回退。

以下环境变量可覆盖配置文件中的对应字段：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MOCK_CONFIG` | `./config.toml` | 显式指定 TOML 配置文件路径 |
| `MOCK_UPSTREAM_ADDR` | `127.0.0.1:9050` | HTTP 监听地址 |
| `MOCK_QUEUE_CAPACITY` | `256` | 异步任务队列容量 |
| `MOCK_IMAGE_TASK_DELAY_MS` | `50` | 异步图片任务处理时长 |
| `MOCK_VIDEO_TASK_DELAY_MS` | `100` | 异步视频任务处理时长 |
| `MOCK_API_KEY` | `sk-mock-secret` | 覆盖默认 API Key；空值会被拒绝 |
| `RUST_LOG` | `info,hyper=warn,tower_http=warn` | tracing 日志过滤器 |

`MOCK_BIND_ADDR` 继续作为监听地址的兼容别名；同时设置时
`MOCK_UPSTREAM_ADDR` 优先。

API Key 鉴权默认启用，默认密钥为 `sk-mock-secret`，生产或共享环境应通过 TOML
或 `MOCK_API_KEY` 覆盖。可使用 `Authorization: Bearer <key>`、
`x-api-key: <key>`，或 Gemini 的 `?key=<key>`。根路径、健康检查、内部管理接口
和媒体资源保持公开；显式配置空密钥会拒绝启动。

## 主要接口

- OpenAI：`/v1/chat/completions`、`/v1/responses`、`/v1/embeddings`、图像、视频和音频接口
- Anthropic：`/v1/messages`
- Gemini：`v1`、`v1alpha`、`v1beta` 和 Vertex AI 的 `generateContent`、`streamGenerateContent`、`countTokens`
- DashScope：文本生成、图片/视频异步提交和 `/api/v1/tasks/{id}` 轮询
- 智谱 GLM：聊天、同步图片、异步视频提交和 `/api/paas/v4/async-result/{id}`
- MiniMax：视频提交、状态轮询和文件下载三段式流程
- OpenAI multipart：图片编辑、图片变体和音频转写同时接受 JSON 与 `multipart/form-data`
- 媒体资源：`/__assets/mock-image.png`、`mock-video.mp4`、`mock-audio.wav`
- 验收控制：`/__mock/requests` 捕获请求，`/__mock/behavior` 注入确定性错误
- 健康检查：`/health`、`/__mock/healthz`

流式响应使用真正的 HTTP body stream：OpenAI Chat 以 `[DONE]` 结束；Responses、
Anthropic 和 Gemini 使用各自协议且不混用结束标记。Gemini 支持图片与 TTS
`inlineData`，OpenAI 媒体 URL、base64 和下载资源引用同一组可解码资产。

## 检查

```bash
cargo fmt --all -- --check
cargo test --workspace --offline
cargo clippy --workspace --all-targets --all-features --offline -- -D warnings
```
