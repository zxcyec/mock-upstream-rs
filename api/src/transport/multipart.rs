//! JSON 与 multipart 请求的通用提取工具。

use crate::ApiError;
use axum::Json;
use axum::extract::{FromRequest, Multipart, Request};
use axum::http::header;
use axum::response::{IntoResponse, Response};
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value, json};
use std::collections::HashMap;

/// 同时接受 JSON 与 multipart 请求体。
pub(crate) enum JsonOrMultipart<T> {
    Json(T),
    Multipart(Multipart),
}

impl<S, T> FromRequest<S> for JsonOrMultipart<T>
where
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = Response;

    async fn from_request(request: Request, state: &S) -> Result<Self, Self::Rejection> {
        let is_multipart = request
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| {
                value
                    .split(';')
                    .next()
                    .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("multipart/form-data"))
            });

        if is_multipart {
            Multipart::from_request(request, state)
                .await
                .map(Self::Multipart)
                .map_err(|error| error.into_response())
        } else {
            Json::<T>::from_request(request, state)
                .await
                .map(|Json(value)| Self::Json(value))
                .map_err(|error| error.into_response())
        }
    }
}

struct MultipartFile {
    filename: Option<String>,
    content_type: Option<String>,
    bytes: Vec<u8>,
}

/// 已解析的 multipart 文本字段和文件字段。
#[derive(Default)]
pub(crate) struct MultipartForm {
    fields: Map<String, Value>,
    files: HashMap<String, Vec<MultipartFile>>,
}

impl MultipartForm {
    /// 读取全部 multipart 字段，并保留平台 DTO 转换所需的文件信息。
    pub(crate) async fn read(mut multipart: Multipart) -> Result<Self, ApiError> {
        let mut form = Self::default();
        while let Some(field) = multipart
            .next_field()
            .await
            .map_err(|error| ApiError::InvalidMultipart(error.to_string()))?
        {
            let Some(raw_name) = field.name().map(str::to_owned) else {
                continue;
            };
            let name = raw_name.strip_suffix("[]").unwrap_or(&raw_name).to_owned();
            let filename = field.file_name().map(str::to_owned);
            let content_type = field.content_type().map(str::to_owned);
            let is_file = filename.is_some() || matches!(name.as_str(), "image" | "mask" | "file");

            if is_file {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|error| ApiError::InvalidMultipart(error.to_string()))?
                    .to_vec();
                form.files.entry(name).or_default().push(MultipartFile {
                    filename,
                    content_type,
                    bytes,
                });
            } else {
                let text = field
                    .text()
                    .await
                    .map_err(|error| ApiError::InvalidMultipart(error.to_string()))?;
                form.fields
                    .insert(name.clone(), multipart_text_value(&name, text)?);
            }
        }
        Ok(form)
    }

    /// 将文件字段转换成平台 DTO 可反序列化的 JSON 值。
    pub(crate) fn take_file_value(&mut self, name: &str) -> Option<Value> {
        let files = self.files.remove(name)?;
        let mut values = files
            .into_iter()
            .map(MultipartFile::into_json)
            .collect::<Vec<_>>();
        if values.len() == 1 {
            values.pop()
        } else {
            Some(Value::Array(values))
        }
    }

    /// 取出第一个文件字段的原始字节。
    pub(crate) fn take_file_bytes(&mut self, name: &str) -> Option<Vec<u8>> {
        self.files
            .remove(name)
            .and_then(|mut files| (!files.is_empty()).then(|| files.remove(0).bytes))
    }

    /// 写入供平台 DTO 反序列化的字段。
    pub(crate) fn insert(&mut self, name: impl Into<String>, value: Value) {
        self.fields.insert(name.into(), value);
    }

    /// 取出所有文本字段和已转换的文件字段。
    pub(crate) fn into_fields(self) -> Map<String, Value> {
        self.fields
    }
}

impl MultipartFile {
    fn into_json(self) -> Value {
        json!({
            "filename": self.filename,
            "content_type": self.content_type,
            "size": self.bytes.len(),
            "data": self.bytes,
        })
    }
}

fn multipart_text_value(name: &str, value: String) -> Result<Value, ApiError> {
    match name {
        "n" => value
            .parse::<u64>()
            .map(Number::from)
            .map(Value::Number)
            .map_err(|error| ApiError::InvalidMultipart(format!("字段 n 不是有效整数: {error}"))),
        "temperature" => value
            .parse::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .map(Value::Number)
            .ok_or_else(|| ApiError::InvalidMultipart("字段 temperature 不是有效数字".to_owned())),
        _ => Ok(Value::String(value)),
    }
}
