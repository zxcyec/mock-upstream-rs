//! HTTP Controller 与异步消费者共享的应用状态。

use crate::control::MockControl;
use axum::extract::FromRef;
use provider::Providers;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use task_queue_producer::TaskProducer;
use tokio::sync::RwLock;

/// 后台任务的生命周期状态。
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum TaskLifecycle {
    Pending,
    Running,
    Succeeded,
    Failed,
}

/// 异步任务所属协议，用于选择轮询响应信封。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskProtocol {
    Generic,
    Dashscope,
    Zhipu,
    MiniMax,
}

/// API 与消费者共享的任务记录。
#[derive(Debug, Clone)]
pub struct TaskRecord {
    pub status: TaskLifecycle,
    pub protocol: TaskProtocol,
    pub kind: String,
    pub result: Option<Value>,
    pub error: Option<String>,
}

impl TaskRecord {
    fn pending(kind: impl Into<String>, protocol: TaskProtocol) -> Self {
        Self {
            status: TaskLifecycle::Pending,
            protocol,
            kind: kind.into(),
            result: None,
            error: None,
        }
    }
}

/// 任务状态存储，供 API 和消费者共享。
#[derive(Clone, Default)]
pub struct TaskStore {
    records: Arc<RwLock<HashMap<String, TaskRecord>>>,
}

impl TaskStore {
    pub async fn insert(&self, id: impl Into<String>) {
        self.insert_task(id, "generic", TaskProtocol::Generic).await;
    }

    pub async fn insert_task(
        &self,
        id: impl Into<String>,
        kind: impl Into<String>,
        protocol: TaskProtocol,
    ) {
        self.records
            .write()
            .await
            .insert(id.into(), TaskRecord::pending(kind, protocol));
    }

    pub async fn set(&self, id: impl Into<String>, status: TaskLifecycle) {
        let id = id.into();
        let mut records = self.records.write().await;
        records
            .entry(id)
            .and_modify(|record| record.status = status)
            .or_insert_with(|| TaskRecord {
                status,
                protocol: TaskProtocol::Generic,
                kind: "generic".to_owned(),
                result: None,
                error: None,
            });
    }

    pub async fn get(&self, id: &str) -> Option<TaskLifecycle> {
        self.records
            .read()
            .await
            .get(id)
            .map(|record| record.status)
    }

    pub async fn record(&self, id: &str) -> Option<TaskRecord> {
        self.records.read().await.get(id).cloned()
    }

    pub async fn remove(&self, id: &str) -> Option<TaskRecord> {
        self.records.write().await.remove(id)
    }

    pub async fn update_existing(&self, id: &str, status: TaskLifecycle) -> bool {
        let mut records = self.records.write().await;
        if let Some(record) = records.get_mut(id) {
            record.status = status;
            true
        } else {
            false
        }
    }

    pub async fn succeed(&self, id: &str, result: Value) -> bool {
        let mut records = self.records.write().await;
        if let Some(record) = records.get_mut(id) {
            record.status = TaskLifecycle::Succeeded;
            record.result = Some(result);
            record.error = None;
            true
        } else {
            false
        }
    }

    pub async fn fail(&self, id: &str, error: impl Into<String>) -> bool {
        let mut records = self.records.write().await;
        if let Some(record) = records.get_mut(id) {
            record.status = TaskLifecycle::Failed;
            record.error = Some(error.into());
            true
        } else {
            false
        }
    }
}

/// 所有 Controller 共享的具体应用状态。
#[derive(Clone, Default)]
pub struct AppState {
    pub(crate) providers: Providers,
    mock_control: MockControl,
    task_producer: Option<TaskProducer>,
    pub(crate) task_store: TaskStore,
}

impl AppState {
    pub fn new(providers: Providers) -> Self {
        Self {
            providers,
            mock_control: Default::default(),
            task_producer: None,
            task_store: TaskStore::default(),
        }
    }

    pub fn with_task_producer(mut self, producer: TaskProducer) -> Self {
        self.task_producer = Some(producer);
        self
    }

    pub fn providers(&self) -> &Providers {
        &self.providers
    }

    /// 克隆供后台消费者使用的具体 Service 集合。
    pub fn provider_services(&self) -> Providers {
        self.providers.clone()
    }

    pub fn task_producer(&self) -> Option<TaskProducer> {
        self.task_producer.clone()
    }

    pub fn task_store(&self) -> TaskStore {
        self.task_store.clone()
    }

    pub fn mock_control(&self) -> MockControl {
        self.mock_control.clone()
    }
}

impl FromRef<AppState> for MockControl {
    fn from_ref(state: &AppState) -> Self {
        state.mock_control()
    }
}
