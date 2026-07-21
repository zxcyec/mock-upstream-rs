//! 任务模型与有界异步队列生产者。
//!
//! 本 crate 负责定义任务类型和通道边界。消费者可以依赖它而不会形成循环依赖，
//! HTTP/API 层也可以在不知道具体处理逻辑的情况下提交任务。

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::mpsc;

/// 等待上游平台处理的任务。
///
/// `payload` 在这一层保留为 JSON；平台模块可根据 `kind` 将其反序列化为具体请求。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Task {
    /// 创建任务时分配的唯一标识。
    pub id: String,
    /// 平台或操作类型，例如 `openai.chat`。
    pub kind: String,
    /// 平台专用的 JSON 请求数据。
    pub payload: Value,
    /// 任务进入队列时的 UTC 时间。
    pub created_at: DateTime<Utc>,
}

impl Task {
    /// 使用自动生成的标识和当前 UTC 时间创建任务。
    pub fn new<K>(kind: K, payload: Value) -> Self
    where
        K: Into<String>,
    {
        Self {
            id: next_task_id(),
            kind: kind.into(),
            payload,
            created_at: Utc::now(),
        }
    }

    /// 使用指定标识创建任务。
    pub fn with_id<I, K>(id: I, kind: K, payload: Value) -> Self
    where
        I: Into<String>,
        K: Into<String>,
    {
        Self {
            id: id.into(),
            kind: kind.into(),
            payload,
            created_at: Utc::now(),
        }
    }

    /// 从任意可序列化数据创建任务。
    pub fn from_serializable<K, P>(kind: K, payload: P) -> Result<Self, serde_json::Error>
    where
        K: Into<String>,
        P: Serialize,
    {
        Ok(Self::new(kind, serde_json::to_value(payload)?))
    }

    /// 返回任务相对当前 UTC 时间的存续时长。
    pub fn age(&self) -> chrono::Duration {
        Utc::now().signed_duration_since(self.created_at)
    }
}

/// 任务标识类型别名。
pub type TaskId = String;

// 时间戳加进程内计数器足以保证队列任务标识唯一，同时避免额外引入 UUID 依赖。
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_task_id() -> String {
    let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!(
        "task-{}-{sequence}",
        Utc::now().timestamp_nanos_opt().unwrap_or_default()
    )
}

/// 任务无法发送到队列时返回的错误。
#[derive(Debug, Error)]
pub enum QueueSendError {
    /// 接收端已释放或关闭。
    #[error("任务队列已关闭")]
    Closed(Task),
    /// 非阻塞发送时有界队列已满。
    #[error("任务队列已满")]
    Full(Task),
}

impl QueueSendError {
    /// 队列已没有接收端时返回 `true`。
    pub fn is_closed(&self) -> bool {
        matches!(self, Self::Closed(_))
    }

    /// 非阻塞发送因容量不足被拒绝时返回 `true`。
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }

    /// 借用未被接收的任务。
    pub fn task(&self) -> &Task {
        match self {
            Self::Closed(task) | Self::Full(task) => task,
        }
    }

    /// 取回未被接收任务的所有权。
    pub fn into_task(self) -> Task {
        match self {
            Self::Closed(task) | Self::Full(task) => task,
        }
    }
}

/// 兼容旧队列集成的错误别名。
pub type EnqueueError = QueueSendError;
pub type TaskQueueError = QueueSendError;

/// 可克隆的有界队列生产者句柄。
#[derive(Clone)]
pub struct TaskProducer {
    sender: mpsc::Sender<Task>,
}

/// API 处理器可使用的发送端别名。
pub type TaskSender = TaskProducer;

impl fmt::Debug for TaskProducer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TaskProducer")
            .field("capacity", &self.sender.max_capacity())
            .field("closed", &self.sender.is_closed())
            .finish()
    }
}

impl From<mpsc::Sender<Task>> for TaskProducer {
    fn from(sender: mpsc::Sender<Task>) -> Self {
        Self { sender }
    }
}

impl TaskProducer {
    /// 直接创建一对生产者和接收端。
    pub fn channel(capacity: usize) -> (Self, TaskReceiver) {
        let (sender, receiver) = mpsc::channel(capacity);
        (Self { sender }, TaskReceiver::from(receiver))
    }

    /// 发送任务，容量不足时异步等待。
    pub async fn send(&self, task: Task) -> Result<(), QueueSendError> {
        self.sender
            .send(task)
            .await
            .map_err(|error| QueueSendError::Closed(error.0))
    }

    /// [`TaskProducer::send`] 的队列语义别名。
    pub async fn enqueue(&self, task: Task) -> Result<(), QueueSendError> {
        self.send(task).await
    }

    /// [`TaskProducer::send`] 的别名。
    pub async fn push(&self, task: Task) -> Result<(), QueueSendError> {
        self.send(task).await
    }

    /// 不等待队列容量，立即尝试发送任务。
    pub fn try_send(&self, task: Task) -> Result<(), QueueSendError> {
        self.sender.try_send(task).map_err(|error| match error {
            mpsc::error::TrySendError::Full(task) => QueueSendError::Full(task),
            mpsc::error::TrySendError::Closed(task) => QueueSendError::Closed(task),
        })
    }

    /// [`TaskProducer::try_send`] 的别名。
    pub fn try_enqueue(&self, task: Task) -> Result<(), QueueSendError> {
        self.try_send(task)
    }

    /// 根据任务类型和 JSON 数据创建并发送任务。
    pub async fn submit<K>(&self, kind: K, payload: Value) -> Result<(), QueueSendError>
    where
        K: Into<String>,
    {
        self.send(Task::new(kind, payload)).await
    }

    /// [`TaskProducer::submit`] 的非阻塞版本。
    pub fn try_submit<K>(&self, kind: K, payload: Value) -> Result<(), QueueSendError>
    where
        K: Into<String>,
    {
        self.try_send(Task::new(kind, payload))
    }

    /// 返回底层 Tokio 发送端的副本。
    pub fn sender(&self) -> mpsc::Sender<Task> {
        self.sender.clone()
    }

    /// 返回通道配置的容量。
    pub fn capacity(&self) -> usize {
        self.sender.max_capacity()
    }

    /// 返回接收端是否全部释放或关闭。
    pub fn is_closed(&self) -> bool {
        self.sender.is_closed()
    }
}

/// 供消费者 crate 和直接集成使用的接收端包装。
pub struct TaskReceiver {
    receiver: mpsc::Receiver<Task>,
}

impl fmt::Debug for TaskReceiver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TaskReceiver").finish_non_exhaustive()
    }
}

impl From<mpsc::Receiver<Task>> for TaskReceiver {
    fn from(receiver: mpsc::Receiver<Task>) -> Self {
        Self { receiver }
    }
}

impl TaskReceiver {
    /// 接收下一个任务；通道关闭且缓存清空后返回 `None`。
    pub async fn recv(&mut self) -> Option<Task> {
        self.receiver.recv().await
    }

    /// [`TaskReceiver::recv`] 的别名。
    pub async fn next(&mut self) -> Option<Task> {
        self.recv().await
    }

    /// 不等待，立即尝试接收任务。
    pub fn try_recv(&mut self) -> Result<Task, mpsc::error::TryRecvError> {
        self.receiver.try_recv()
    }

    /// 关闭接收端；仍可继续读取已经缓存的任务。
    pub fn close(&mut self) {
        self.receiver.close();
    }

    /// 返回接收端是否关闭且发送端已全部释放。
    pub fn is_closed(&self) -> bool {
        self.receiver.is_closed()
    }

    /// 取出底层 Tokio 接收端。
    pub fn into_inner(self) -> mpsc::Receiver<Task> {
        self.receiver
    }
}

/// 包含一个生产者和一个接收端的有界任务队列。
pub struct TaskQueue {
    producer: TaskProducer,
    receiver: TaskReceiver,
}

impl fmt::Debug for TaskQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TaskQueue")
            .field("producer", &self.producer)
            .finish_non_exhaustive()
    }
}

impl TaskQueue {
    /// 创建有界队列。Tokio 要求容量大于零；动态配置容量时可使用
    /// [`TaskQueue::try_new`]。
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "任务队列容量必须大于零");
        let (producer, receiver) = TaskProducer::channel(capacity);
        Self { producer, receiver }
    }

    /// 适用于配置驱动场景的可失败构造函数。
    pub fn try_new(capacity: usize) -> Result<Self, QueueConfigError> {
        if capacity == 0 {
            return Err(QueueConfigError::ZeroCapacity);
        }
        Ok(Self::new(capacity))
    }

    /// 使用默认容量创建队列。
    pub fn default_queue() -> Self {
        Self::new(DEFAULT_QUEUE_CAPACITY)
    }

    /// 克隆生产者句柄。
    pub fn producer(&self) -> TaskProducer {
        self.producer.clone()
    }

    /// [`TaskQueue::producer`] 的别名。
    pub fn sender(&self) -> TaskProducer {
        self.producer()
    }

    /// 通过队列发送任务，容量不足时异步等待。
    pub async fn send(&self, task: Task) -> Result<(), QueueSendError> {
        self.producer.send(task).await
    }

    /// [`TaskQueue::send`] 的别名。
    pub async fn enqueue(&self, task: Task) -> Result<(), QueueSendError> {
        self.send(task).await
    }

    /// 不等待容量，立即尝试通过队列发送任务。
    pub fn try_send(&self, task: Task) -> Result<(), QueueSendError> {
        self.producer.try_send(task)
    }

    /// [`TaskQueue::try_send`] 的别名。
    pub fn try_enqueue(&self, task: Task) -> Result<(), QueueSendError> {
        self.try_send(task)
    }

    /// 从队列中取出接收端。
    pub fn receiver(self) -> TaskReceiver {
        self.receiver
    }

    /// [`TaskQueue::receiver`] 的别名。
    pub fn consumer(self) -> TaskReceiver {
        self.receiver()
    }

    /// 将队列拆分为生产者和接收端。
    pub fn into_parts(self) -> (TaskProducer, TaskReceiver) {
        (self.producer, self.receiver)
    }

    /// [`TaskQueue::into_parts`] 的别名。
    pub fn split(self) -> (TaskProducer, TaskReceiver) {
        self.into_parts()
    }

    /// 返回队列容量。
    pub fn capacity(&self) -> usize {
        self.producer.capacity()
    }
}

/// [`TaskQueue::default_queue`] 使用的默认容量。
pub const DEFAULT_QUEUE_CAPACITY: usize = 256;

/// 创建队列时的配置错误。
#[derive(Debug, Clone, Copy, Error, PartialEq, Eq)]
pub enum QueueConfigError {
    #[error("任务队列容量必须大于零")]
    ZeroCapacity,
}

/// 便捷的自由函数构造方式。
pub fn channel(capacity: usize) -> (TaskProducer, TaskReceiver) {
    TaskProducer::channel(capacity)
}

/// 自由函数构造方式的兼容别名。
pub fn bounded(capacity: usize) -> (TaskProducer, TaskReceiver) {
    channel(capacity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sends_and_receives_tasks() {
        let (producer, mut receiver) = channel(1);
        let task = Task::new("chat", serde_json::json!({"prompt": "hello"}));
        let expected = task.clone();

        producer.enqueue(task).await.expect("send succeeds");
        assert_eq!(receiver.recv().await, Some(expected));
    }

    #[test]
    fn try_send_reports_backpressure_and_keeps_task() {
        let (producer, _receiver) = channel(1);
        producer
            .try_send(Task::new("one", Value::Null))
            .expect("first task fits");
        let task = Task::new("two", Value::Null);
        let error = producer.try_send(task.clone()).expect_err("queue is full");
        assert!(error.is_full());
        assert_eq!(error.task(), &task);
    }

    #[tokio::test]
    async fn closed_send_returns_original_task() {
        let (producer, receiver) = channel(1);
        drop(receiver);
        let task = Task::new("closed", Value::Null);
        let error = producer
            .send(task.clone())
            .await
            .expect_err("receiver is gone");
        assert!(error.is_closed());
        assert_eq!(error.into_task(), task);
    }

    #[test]
    fn serializable_payload_is_supported() {
        let task = Task::from_serializable("number", 42_u32).expect("number serializes");
        assert_eq!(task.payload, serde_json::json!(42));
    }
}
