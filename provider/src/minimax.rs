//! MiniMax 海螺异步视频协议的 DTO 和 mock 实现。

use crate::{ProviderError, assets};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VideoGenerationRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub prompt: String,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VideoGenerationResponse {
    pub task_id: String,
    pub base_resp: BaseResponse,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BaseResponse {
    pub status_code: i32,
    pub status_msg: String,
}

impl BaseResponse {
    pub fn success() -> Self {
        Self {
            status_code: 0,
            status_msg: "success".to_owned(),
        }
    }

    pub fn error(code: i32, message: impl Into<String>) -> Self {
        Self {
            status_code: code,
            status_msg: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TaskStatus {
    Queueing,
    Processing,
    Success,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskQueryResponse {
    pub task_id: String,
    pub status: TaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_id: Option<String>,
    pub base_resp: BaseResponse,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileRetrieveResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<FileInfo>,
    pub base_resp: BaseResponse,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileInfo {
    pub file_id: String,
    pub bytes: usize,
    pub filename: String,
    pub download_url: String,
}

/// 平台无关的任务生命周期，用于生成 MiniMax 查询结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// MiniMax 任务查询所需的最小快照。
#[derive(Debug, Clone)]
pub struct TaskSnapshot {
    pub task_id: String,
    pub state: TaskState,
    pub result: Option<Value>,
}

impl TaskSnapshot {
    pub fn new(task_id: impl Into<String>, state: TaskState) -> Self {
        Self {
            task_id: task_id.into(),
            state,
            result: None,
        }
    }

    pub fn with_result(mut self, result: Value) -> Self {
        self.result = Some(result);
        self
    }
}

impl From<TaskState> for TaskStatus {
    fn from(state: TaskState) -> Self {
        match state {
            TaskState::Pending => Self::Queueing,
            TaskState::Running => Self::Processing,
            TaskState::Succeeded => Self::Success,
            TaskState::Failed => Self::Fail,
        }
    }
}

impl TaskQueryResponse {
    /// 将任务快照转换为 MiniMax 原生查询信封。
    pub fn from_task(snapshot: TaskSnapshot) -> Self {
        let file_id = snapshot
            .result
            .as_ref()
            .and_then(|result| result.get("file_id"))
            .and_then(Value::as_str)
            .map(str::to_owned);

        Self {
            task_id: snapshot.task_id,
            status: snapshot.state.into(),
            file_id,
            base_resp: BaseResponse::success(),
        }
    }

    /// 生成 MiniMax 查询未知任务时的业务错误信封。
    pub fn not_found(task_id: impl Into<String>) -> Self {
        let task_id = task_id.into();
        Self {
            task_id: task_id.clone(),
            status: TaskStatus::Fail,
            file_id: None,
            base_resp: BaseResponse::error(2013, format!("unknown task_id: {task_id}")),
        }
    }
}

impl FileRetrieveResponse {
    /// 生成 MiniMax mock 视频文件查询结果。
    pub fn mock_video(file_id: impl Into<String>) -> Self {
        let file_id = file_id.into();
        if file_id.is_empty() {
            return Self {
                file: None,
                base_resp: BaseResponse::error(2013, "missing file_id"),
            };
        }

        Self {
            file: Some(FileInfo {
                file_id,
                bytes: assets::MP4.len(),
                filename: "mock-video.mp4".to_owned(),
                download_url: "/__assets/mock-video.mp4".to_owned(),
            }),
            base_resp: BaseResponse::success(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MockMiniMaxProvider {
    sequence: Arc<AtomicU64>,
}

impl Default for MockMiniMaxProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl MockMiniMaxProvider {
    pub fn new() -> Self {
        Self {
            sequence: Arc::new(AtomicU64::new(1)),
        }
    }

    fn next_task_id(&self) -> String {
        let sequence = self.sequence.fetch_add(1, Ordering::Relaxed);
        format!("minimax-task-{sequence}")
    }

    /// 提交 MiniMax 视频生成任务。
    pub async fn submit_video(
        &self,
        request: VideoGenerationRequest,
    ) -> Result<VideoGenerationResponse, ProviderError> {
        if request.model.trim().is_empty() {
            return Err(ProviderError::EmptyModel);
        }
        if request.prompt.trim().is_empty() {
            return Err(ProviderError::EmptyMessages);
        }
        Ok(VideoGenerationResponse {
            task_id: self.next_task_id(),
            base_resp: BaseResponse::success(),
        })
    }

    /// 生成 MiniMax 异步视频任务完成后的平台结果。
    pub fn video_task_result(&self, task_id: &str) -> Value {
        serde_json::json!({
            "file_id": format!("mock-file-{task_id}")
        })
    }
}

fn default_model() -> String {
    "MiniMax-Hailuo-2.3".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn 提交返回_minimax_原生信封() {
        let provider = MockMiniMaxProvider::new();
        let first = provider
            .submit_video(VideoGenerationRequest {
                model: default_model(),
                prompt: "hello".to_owned(),
                extra: HashMap::new(),
            })
            .await
            .expect("提交成功");
        let second = provider
            .submit_video(VideoGenerationRequest {
                model: default_model(),
                prompt: "hello".to_owned(),
                extra: HashMap::new(),
            })
            .await
            .expect("提交成功");
        assert_ne!(first.task_id, second.task_id);
        assert_eq!(first.base_resp.status_code, 0);
    }

    #[test]
    fn 任务生命周期映射为_minimax_状态() {
        let cases = [
            (TaskState::Pending, TaskStatus::Queueing),
            (TaskState::Running, TaskStatus::Processing),
            (TaskState::Succeeded, TaskStatus::Success),
            (TaskState::Failed, TaskStatus::Fail),
        ];

        for (state, expected) in cases {
            let response = TaskQueryResponse::from_task(TaskSnapshot::new("task-id", state));
            assert_eq!(response.status, expected);
            assert_eq!(response.base_resp, BaseResponse::success());
        }
    }

    #[test]
    fn 成功任务提取文件标识() {
        let response = TaskQueryResponse::from_task(
            TaskSnapshot::new("task-id", TaskState::Succeeded)
                .with_result(serde_json::json!({"file_id": "file-id"})),
        );

        assert_eq!(response.file_id.as_deref(), Some("file-id"));
    }

    #[test]
    fn 未知任务生成_minimax_业务错误() {
        let response = TaskQueryResponse::not_found("missing-task");

        assert_eq!(response.status, TaskStatus::Fail);
        assert_eq!(response.base_resp.status_code, 2013);
        assert_eq!(response.file_id, None);
    }

    #[test]
    fn 文件查询覆盖成功和缺失参数() {
        let success = FileRetrieveResponse::mock_video("file-id");
        let file = success.file.expect("应返回文件信息");
        assert_eq!(file.file_id, "file-id");
        assert_eq!(file.bytes, assets::MP4.len());
        assert_eq!(success.base_resp, BaseResponse::success());

        let missing = FileRetrieveResponse::mock_video("");
        assert_eq!(missing.file, None);
        assert_eq!(missing.base_resp.status_code, 2013);
    }

    #[test]
    fn 异步视频结果由_minimax_service_生成() {
        let result = MockMiniMaxProvider::new().video_task_result("task-id");
        assert_eq!(result, serde_json::json!({"file_id": "mock-file-task-id"}));
    }
}
