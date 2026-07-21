//! mock 请求捕获与运行时错误注入。

use axum::Json;
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const CAPTURE_CAPACITY: usize = 256;
const CAPTURE_BODY_MAX: usize = 1 << 20;
const REQUEST_BODY_MAX: usize = 32 << 20;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CapturedRequest {
    pub seq: u64,
    pub time: String,
    pub method: String,
    pub path: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub query: String,
    pub headers: BTreeMap<String, Vec<String>>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub body: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub body_base64: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub body_sha256: String,
    pub body_bytes: usize,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub body_truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CapturedRequests {
    pub count: usize,
    pub requests: Vec<CapturedRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BehaviorRule {
    #[serde(default = "default_status")]
    pub status: u16,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub times: usize,
    #[serde(default)]
    pub path_suffix: String,
    #[serde(default)]
    pub error_type: String,
    #[serde(default)]
    pub error_code: String,
    #[serde(default)]
    pub raw_body: String,
    #[serde(default)]
    pub content_type: String,
    #[serde(default)]
    pub hits: usize,
}

impl BehaviorRule {
    pub fn validate(&mut self) -> Result<(), String> {
        if StatusCode::from_u16(self.status).is_err() {
            return Err("status 必须是 100 到 599 之间的 HTTP 状态码".to_owned());
        }
        if self.message.is_empty() && self.raw_body.is_empty() {
            self.message = "mock forced failure".to_owned();
        }
        self.hits = 0;
        Ok(())
    }
}

fn default_status() -> u16 {
    500
}

#[derive(Debug, Default)]
struct ControlInner {
    sequence: AtomicU64,
    requests: Mutex<VecDeque<CapturedRequest>>,
    behavior: Mutex<Option<BehaviorRule>>,
}

#[derive(Debug, Clone, Default)]
pub struct MockControl {
    inner: Arc<ControlInner>,
}

impl MockControl {
    pub fn list(&self, limit: usize, path_suffix: &str) -> CapturedRequests {
        let requests = self
            .inner
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let requests = requests
            .iter()
            .rev()
            .filter(|request| path_suffix.is_empty() || request.path.ends_with(path_suffix))
            .take(limit.clamp(1, CAPTURE_CAPACITY))
            .cloned()
            .collect::<Vec<_>>();
        CapturedRequests {
            count: requests.len(),
            requests,
        }
    }

    pub fn clear_requests(&self) {
        self.inner
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    pub fn set_behavior(&self, mut rule: BehaviorRule) -> Result<BehaviorRule, String> {
        rule.validate()?;
        *self
            .inner
            .behavior
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(rule.clone());
        Ok(rule)
    }

    pub fn behavior(&self) -> Option<BehaviorRule> {
        self.inner
            .behavior
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub fn clear_behavior(&self) {
        *self
            .inner
            .behavior
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn record(&self, request: &Request, body: &[u8]) {
        let seq = self.inner.sequence.fetch_add(1, Ordering::Relaxed) + 1;
        let headers = request
            .headers()
            .keys()
            .map(|name| {
                let values = request
                    .headers()
                    .get_all(name)
                    .iter()
                    .map(|value| {
                        value
                            .to_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|_| "<binary>".to_owned())
                    })
                    .collect();
                (name.as_str().to_owned(), values)
            })
            .collect();
        let stored = &body[..body.len().min(CAPTURE_BODY_MAX)];
        let is_text = std::str::from_utf8(stored)
            .ok()
            .is_some_and(|text| !text.contains('\0'));
        let entry = CapturedRequest {
            seq,
            time: Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true),
            method: request.method().to_string(),
            path: request.uri().path().to_owned(),
            query: request.uri().query().unwrap_or_default().to_owned(),
            headers,
            body: if is_text {
                String::from_utf8_lossy(stored).into_owned()
            } else {
                String::new()
            },
            body_base64: if is_text {
                String::new()
            } else {
                STANDARD.encode(stored)
            },
            body_sha256: if body.is_empty() {
                String::new()
            } else {
                sha256_hex(body)
            },
            body_bytes: body.len(),
            body_truncated: body.len() > CAPTURE_BODY_MAX,
        };
        let mut requests = self
            .inner
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        requests.push_back(entry);
        while requests.len() > CAPTURE_CAPACITY {
            requests.pop_front();
        }
    }

    fn matching_behavior(&self, path: &str) -> Option<BehaviorRule> {
        let mut behavior = self
            .inner
            .behavior
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rule = behavior.as_mut()?;
        if !rule.path_suffix.is_empty() && !path.ends_with(&rule.path_suffix) {
            return None;
        }
        rule.hits += 1;
        let counted = rule.times > 0;
        if counted {
            rule.times -= 1;
        }
        let matched = rule.clone();
        if counted && rule.times == 0 {
            *behavior = None;
        }
        Some(matched)
    }
}

pub async fn capture_and_inject(
    State(control): State<MockControl>,
    request: Request,
    next: Next,
) -> Response {
    if is_internal_path(request.uri().path()) {
        return next.run(request).await;
    }
    let (parts, body) = request.into_parts();
    let body = match to_bytes(body, REQUEST_BODY_MAX).await {
        Ok(body) => body,
        Err(error) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({"error": {"message": error.to_string()}})),
            )
                .into_response();
        }
    };
    let request = Request::from_parts(parts, Body::from(body.clone()));
    control.record(&request, &body);
    if let Some(rule) = control.matching_behavior(request.uri().path()) {
        return behavior_response(rule);
    }
    next.run(request).await
}

fn is_internal_path(path: &str) -> bool {
    path.starts_with("/__mock/") || path.starts_with("/__assets/")
}

fn behavior_response(rule: BehaviorRule) -> Response {
    let status = StatusCode::from_u16(rule.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    if !rule.raw_body.is_empty() {
        let content_type = HeaderValue::from_str(if rule.content_type.is_empty() {
            "application/json"
        } else {
            &rule.content_type
        })
        .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
        let mut response = Response::new(Body::from(rule.raw_body));
        *response.status_mut() = status;
        response
            .headers_mut()
            .insert(header::CONTENT_TYPE, content_type);
        return response;
    }
    let error_type = if rule.error_type.is_empty() {
        "server_error"
    } else {
        &rule.error_type
    };
    let error_code = if rule.error_code.is_empty() {
        "mock_forced_failure"
    } else {
        &rule.error_code
    };
    (
        status,
        Json(json!({
            "error": {
                "message": rule.message,
                "type": error_type,
                "code": error_code,
            },
        })),
    )
        .into_response()
}

fn sha256_hex(input: &[u8]) -> String {
    const INITIAL: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut state = INITIAL;
    for block in padded.chunks_exact(64) {
        let mut words = [0_u32; 64];
        for (index, bytes) in block.chunks_exact(4).enumerate() {
            words[index] = u32::from_be_bytes(bytes.try_into().expect("块长度固定"));
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let sum1 = (e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(h)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(sum1);
            d = c;
            c = b;
            b = a;
            a = sum1.wrapping_add(sum0).wrapping_add(majority);
        }
        for (value, addition) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *value = value.wrapping_add(addition);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_实现匹配标准向量() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
