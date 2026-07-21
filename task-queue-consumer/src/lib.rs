//! 异步任务队列消费者。
//!
//! 本 crate 负责队列的接收和分发。任务模型与通道定义在
//! `task-queue-producer` 中，因此应用可以按需独立依赖两端。

use std::future::Future;

use anyhow::Error as AnyhowError;
use task_queue_producer::{Task, TaskReceiver};
use thiserror::Error;

/// 消费任务时产生的错误。
#[derive(Debug, Error)]
pub enum ConsumerError {
    /// 调用方提供的任务处理器执行失败。
    #[error("任务处理器执行失败: {source}")]
    Handler {
        /// 执行失败的任务标识。
        task_id: String,
        #[source]
        source: AnyhowError,
    },
}

impl ConsumerError {
    /// 返回处理失败的任务标识。
    pub fn task_id(&self) -> &str {
        match self {
            Self::Handler { task_id, .. } => task_id,
        }
    }

    /// 借用处理器返回的底层错误。
    pub fn source_error(&self) -> &AnyhowError {
        match self {
            Self::Handler { source, .. } => source,
        }
    }
}

/// 任务处理器允许返回的结果类型。
///
/// 同时支持 `()` 与 `Result<(), E>`，既适合只执行副作用的处理器，也适合
/// 需要向上游传播错误的处理器。
pub trait HandlerResult {
    fn into_handler_result(self) -> Result<(), AnyhowError>;
}

impl HandlerResult for () {
    fn into_handler_result(self) -> Result<(), AnyhowError> {
        Ok(())
    }
}

impl<E> HandlerResult for Result<(), E>
where
    E: Into<AnyhowError>,
{
    fn into_handler_result(self) -> Result<(), AnyhowError> {
        self.map_err(Into::into)
    }
}

/// 持有任务队列接收端的消费者。
#[derive(Debug)]
pub struct TaskConsumer {
    receiver: TaskReceiver,
}

impl TaskConsumer {
    /// 将队列接收端包装为消费者。
    pub fn new(receiver: TaskReceiver) -> Self {
        Self { receiver }
    }

    /// 从 Tokio 原始接收端创建消费者。
    pub fn from_receiver(receiver: tokio::sync::mpsc::Receiver<Task>) -> Self {
        Self::new(TaskReceiver::from(receiver))
    }

    /// 接收下一个任务。返回 `None` 表示所有生产者都已释放且队列已清空。
    pub async fn recv(&mut self) -> Option<Task> {
        self.receiver.recv().await
    }

    /// [`TaskConsumer::recv`] 的别名。
    pub async fn next(&mut self) -> Option<Task> {
        self.recv().await
    }

    /// 不等待，立即尝试接收任务。
    pub fn try_recv(&mut self) -> Result<Task, tokio::sync::mpsc::error::TryRecvError> {
        self.receiver.try_recv()
    }

    /// 关闭接收端；已经缓存的任务仍可读取。
    pub fn close(&mut self) {
        self.receiver.close();
    }

    /// 运行空处理器直到队列关闭，并返回清理的任务数量。适合只需要观察或
    /// 丢弃任务的调用方。
    pub async fn run(mut self) -> Result<usize, ConsumerError> {
        let mut processed = 0;
        while let Some(task) = self.receiver.recv().await {
            tracing::debug!(task_id = %task.id, task_kind = %task.kind, "已消费任务");
            processed += 1;
        }
        Ok(processed)
    }

    /// 为每个任务运行处理器，直到所有生产者都被释放。
    ///
    /// 处理器获得任务所有权。处理器返回错误时立即停止消费，并在错误中保留
    /// 失败任务的标识。
    pub async fn run_with_handler<F, Fut, R>(
        mut self,
        mut handler: F,
    ) -> Result<usize, ConsumerError>
    where
        F: FnMut(Task) -> Fut,
        Fut: Future<Output = R>,
        R: HandlerResult,
    {
        let mut processed = 0;
        while let Some(task) = self.receiver.recv().await {
            let task_id = task.id.clone();
            handler(task)
                .await
                .into_handler_result()
                .map_err(|source| ConsumerError::Handler { task_id, source })?;
            processed += 1;
        }
        Ok(processed)
    }

    /// [`TaskConsumer::run_with_handler`] 的别名。
    pub async fn consume_with<F, Fut, R>(self, handler: F) -> Result<usize, ConsumerError>
    where
        F: FnMut(Task) -> Fut,
        Fut: Future<Output = R>,
        R: HandlerResult,
    {
        self.run_with_handler(handler).await
    }

    /// [`TaskConsumer::run_with_handler`] 的别名。
    pub async fn process<F, Fut, R>(self, handler: F) -> Result<usize, ConsumerError>
    where
        F: FnMut(Task) -> Fut,
        Fut: Future<Output = R>,
        R: HandlerResult,
    {
        self.run_with_handler(handler).await
    }

    /// 取出底层队列接收端。
    pub fn into_inner(self) -> TaskReceiver {
        self.receiver
    }
}

/// 消费者的简短别名。
pub type Consumer = TaskConsumer;

/// 使用处理器消费接收端的便捷函数。
pub async fn run_with_handler<F, Fut, R>(
    receiver: TaskReceiver,
    handler: F,
) -> Result<usize, ConsumerError>
where
    F: FnMut(Task) -> Fut,
    Fut: Future<Output = R>,
    R: HandlerResult,
{
    TaskConsumer::new(receiver).run_with_handler(handler).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use task_queue_producer::channel;

    #[tokio::test]
    async fn run_processes_every_task() {
        let (producer, receiver) = channel(4);
        for index in 0..3 {
            producer
                .submit("test", serde_json::json!({"index": index}))
                .await
                .expect("send succeeds");
        }
        drop(producer);

        let consumer = TaskConsumer::new(receiver);
        assert_eq!(consumer.run().await.expect("consumer succeeds"), 3);
    }

    #[tokio::test]
    async fn handler_can_return_unit() {
        use std::sync::{Arc, Mutex};

        let (producer, receiver) = channel(1);
        producer
            .submit("unit", serde_json::Value::Null)
            .await
            .expect("send succeeds");
        drop(producer);

        let consumer = TaskConsumer::new(receiver);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let handler_seen = Arc::clone(&seen);
        let count = consumer
            .run_with_handler(move |task| {
                let seen = Arc::clone(&handler_seen);
                async move {
                    seen.lock()
                        .expect("seen mutex is not poisoned")
                        .push(task.kind);
                }
            })
            .await
            .expect("handler succeeds");
        assert_eq!(count, 1);
        assert_eq!(*seen.lock().expect("seen mutex is not poisoned"), ["unit"]);
    }

    #[tokio::test]
    async fn handler_error_contains_task_id() {
        let (producer, receiver) = channel(1);
        let task = Task::new("fails", serde_json::Value::Null);
        let task_id = task.id.clone();
        producer.send(task).await.expect("send succeeds");
        drop(producer);

        let error = TaskConsumer::new(receiver)
            .run_with_handler(|_| async { Err::<(), _>(std::io::Error::other("boom")) })
            .await
            .expect_err("handler fails");
        assert_eq!(error.task_id(), task_id);
        assert!(error.to_string().contains("boom"));
    }
}
