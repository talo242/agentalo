//! A minimal streaming client for OpenAI-compatible `/chat/completions` APIs
//! (Ollama, OpenRouter, llama.cpp, LM Studio, vLLM, ...).

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use crate::agent::UiEvent;
use crate::config::{NotSignedIn, Profile};

/// Returned (inside `anyhow::Error`) when the user cancels a turn.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// The error and its causes on one line. For reqwest the cause (refused, DNS,
/// TLS) is in `source()`, not in the top message.
pub(crate) fn error_chain(e: &dyn std::error::Error) -> String {
    let mut text = e.to_string();
    let mut source = e.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

/// Returned (inside `anyhow::Error`) when the server can't be reached at all,
/// so nothing was streamed and the request can safely go elsewhere.
#[derive(Debug)]
pub struct Unreachable {
    pub url: String,
    pub reason: String,
}

impl std::fmt::Display for Unreachable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "could not reach {}: {}", self.url, self.reason)
    }
}

impl std::error::Error for Unreachable {}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        // Always a string (possibly empty): some servers reject `null` content.
        content: String,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: String,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments, exactly as the API expects them.
    pub arguments: String,
}

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Reported by OpenRouter (in credits, i.e. USD); local servers leave it out.
    pub cost: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AssistantTurn {
    pub content: String,
    /// The model's reasoning text, if it streamed any.
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<Usage>,
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    pub profile: Profile,
    api_key: Option<String>,
    /// Set when the profile has no key yet but `/login` can get one.
    not_signed_in: Option<NotSignedIn>,
}

impl Client {
    /// Blocking: reads the key. A profile that is only missing a sign-in still
    /// gets a client, so the TUI can start and offer `/login`.
    pub fn new(profile: Profile) -> Result<Self> {
        let key = profile.api_key();
        Self::from_key(profile, key)
    }

    fn from_key(profile: Profile, key: Result<Option<String>>) -> Result<Self> {
        let (api_key, not_signed_in) = match key {
            Ok(key) => (key, None),
            Err(e) => (None, Some(e.downcast::<NotSignedIn>()?)),
        };
        Ok(Self {
            http: reqwest::Client::new(),
            profile,
            api_key,
            not_signed_in,
        })
    }

    pub fn signed_in(&self) -> bool {
        self.not_signed_in.is_none()
    }

    /// The JSON that `stream_chat` sends.
    pub fn request_body(&self, messages: &[Message], tools: &Value) -> Value {
        json!({
            "model": self.profile.model,
            "messages": messages,
            "tools": tools,
            "stream": true,
            // Ask for token counts in the final chunk.
            "stream_options": { "include_usage": true },
            // OpenRouter: include the cost in that usage. Other servers ignore it.
            "usage": { "include": true },
        })
    }

    /// Sends the conversation and streams the reply. Text and reasoning deltas are
    /// forwarded to the UI as they arrive; the full turn is returned at the end.
    pub async fn stream_chat(
        &self,
        messages: &[Message],
        tools: &Value,
        events: &UnboundedSender<UiEvent>,
        cancel: &CancellationToken,
    ) -> Result<AssistantTurn> {
        if let Some(e) = &self.not_signed_in {
            bail!("{e} (or type /login)");
        }
        let url = format!(
            "{}/chat/completions",
            self.profile.base_url.trim_end_matches('/')
        );
        let body = self.request_body(messages, tools);

        let mut request = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            r = request.send() => r.map_err(|e| Unreachable {
                url: url.clone(),
                reason: error_chain(&e),
            })?,
        };
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            bail!("{url} returned {status}: {}", text.trim());
        }

        // Server-sent events: lines of `data: {json}`, ending with `data: [DONE]`.
        // Lines starting with `:` are keep-alive comments.
        let mut acc = Accumulator::default();
        let mut stream = response.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        'read: loop {
            let chunk = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(Cancelled.into()),
                c = stream.next() => c,
            };
            let Some(chunk) = chunk else { break };
            buf.extend_from_slice(&chunk.context("the response stream was interrupted")?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'read;
                }
                let value: Value = serde_json::from_str(data)
                    .with_context(|| format!("unexpected chunk in response stream: {data}"))?;
                acc.apply(&value, events)?;
            }
        }
        Ok(acc.finish())
    }
}

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

/// Puts a streamed reply back together. Tool calls arrive in pieces: the id and
/// name usually come first, then the JSON arguments in fragments, keyed by `index`.
#[derive(Default)]
struct Accumulator {
    content: String,
    reasoning: String,
    calls: Vec<PartialCall>,
    usage: Option<Usage>,
}

impl Accumulator {
    fn apply(&mut self, chunk: &Value, events: &UnboundedSender<UiEvent>) -> Result<()> {
        if let Some(err) = chunk.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| err.to_string());
            bail!("provider error: {msg}");
        }

        if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(Usage {
                prompt_tokens: u["prompt_tokens"].as_u64().unwrap_or(0),
                completion_tokens: u["completion_tokens"].as_u64().unwrap_or(0),
                cost: u["cost"].as_f64(),
            });
        }

        let Some(delta) = chunk.pointer("/choices/0/delta") else {
            return Ok(());
        };

        // Thinking models stream their reasoning separately (the field name varies).
        let reasoning = delta
            .get("reasoning")
            .and_then(Value::as_str)
            .or_else(|| delta.get("reasoning_content").and_then(Value::as_str));
        if let Some(text) = reasoning.filter(|t| !t.is_empty()) {
            self.reasoning.push_str(text);
            let _ = events.send(UiEvent::ReasoningDelta(text.to_owned()));
        }

        if let Some(text) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            self.content.push_str(text);
            let _ = events.send(UiEvent::AssistantDelta(text.to_owned()));
        }

        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let id = call.get("id").and_then(Value::as_str).unwrap_or("");
                let slot = match call.get("index").and_then(Value::as_u64) {
                    Some(i) => i as usize,
                    // No index (some servers): a new id starts a new call,
                    // otherwise the fragment belongs to the last one.
                    None => {
                        let starts_new = !id.is_empty()
                            && self
                                .calls
                                .last()
                                .is_none_or(|c| !c.id.is_empty() && c.id != id);
                        if starts_new || self.calls.is_empty() {
                            self.calls.len()
                        } else {
                            self.calls.len() - 1
                        }
                    }
                };
                if self.calls.len() <= slot {
                    self.calls.resize_with(slot + 1, PartialCall::default);
                }
                let partial = &mut self.calls[slot];
                if !id.is_empty() {
                    partial.id = id.to_owned();
                }
                if let Some(function) = call.get("function") {
                    if let Some(name) = function.get("name").and_then(Value::as_str)
                        && partial.name.is_empty()
                    {
                        partial.name = name.to_owned();
                    }
                    match function.get("arguments") {
                        Some(Value::String(s)) => partial.arguments.push_str(s),
                        // A few servers send the arguments as an object, not a string.
                        Some(v) if v.is_object() => partial.arguments = v.to_string(),
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> AssistantTurn {
        let tool_calls = self
            .calls
            .into_iter()
            .filter(|c| !c.name.is_empty())
            .map(|c| ToolCall {
                id: if c.id.is_empty() {
                    next_call_id()
                } else {
                    c.id
                },
                kind: "function",
                function: FunctionCall {
                    name: c.name,
                    arguments: if c.arguments.trim().is_empty() {
                        "{}".into()
                    } else {
                        c.arguments
                    },
                },
            })
            .collect();
        AssistantTurn {
            content: self.content,
            reasoning: self.reasoning,
            tool_calls,
            usage: self.usage,
        }
    }
}

fn next_call_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    format!("call_local_{}", COUNTER.fetch_add(1, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn signed_out_client_starts_and_refuses_to_chat() {
        let profile: crate::config::Profile =
            toml::from_str("base_url = \"u\"\nmodel = \"m\"").unwrap();
        let signed_out = crate::config::NotSignedIn {
            profile: "openrouter".into(),
            env: None,
        };
        let client = super::Client::from_key(profile, Err(signed_out.into())).unwrap();
        assert!(!client.signed_in());
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let cancel = tokio_util::sync::CancellationToken::new();
        let Err(err) = client
            .stream_chat(&[], &serde_json::json!([]), &tx, &cancel)
            .await
        else {
            panic!("a signed-out client must not chat");
        };
        assert!(format!("{err:#}").contains("/login"));

        let profile: crate::config::Profile =
            toml::from_str("base_url = \"u\"\nmodel = \"m\"").unwrap();
        assert!(super::Client::from_key(profile, Err(anyhow::anyhow!("cmd failed"))).is_err());
    }

    use super::*;
    use tokio::sync::mpsc::unbounded_channel;

    #[tokio::test]
    async fn unreachable_server_is_typed() {
        let profile: crate::config::Profile =
            toml::from_str("base_url = \"http://127.0.0.1:1\"\nmodel = \"m\"").unwrap();
        let client = Client::from_key(profile, Ok(None)).unwrap();
        let (tx, _rx) = unbounded_channel();
        let cancel = CancellationToken::new();
        let err = client
            .stream_chat(&[], &json!([]), &tx, &cancel)
            .await
            .unwrap_err();
        assert!(err.is::<Unreachable>());
        let full = format!("{err:#}").to_lowercase();
        assert!(
            full.contains("refused") || full.contains("connect"),
            "{full}"
        );
        assert!(
            err.to_string()
                .starts_with("could not reach http://127.0.0.1:1")
        );
    }

    fn run(chunks: &[Value]) -> Result<AssistantTurn> {
        let (tx, _rx) = unbounded_channel();
        let mut acc = Accumulator::default();
        for chunk in chunks {
            acc.apply(chunk, &tx)?;
        }
        Ok(acc.finish())
    }

    #[test]
    fn joins_streamed_tool_call_fragments() {
        let turn = run(&[
            json!({"choices":[{"delta":{"content":"Let me look."}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":""}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Cargo.toml\"}"}}]}}]}),
            json!({"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":30,"cost":0.0004}}),
        ])
        .unwrap();
        assert_eq!(turn.content, "Let me look.");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].id, "call_1");
        assert_eq!(
            turn.tool_calls[0].function.arguments,
            r#"{"path":"Cargo.toml"}"#
        );
        let usage = turn.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (120, 30));
        assert_eq!(usage.cost, Some(0.0004));
    }

    #[test]
    fn request_body_matches_what_is_sent() {
        let profile: crate::config::Profile =
            toml::from_str("base_url = \"u\"\nmodel = \"m\"").unwrap();
        let client = Client::new(profile).unwrap();
        let tools = json!([{"type": "function"}]);
        let messages = [Message::System {
            content: "be brief".into(),
        }];
        let body = client.request_body(&messages, &tools);
        assert_eq!(body["model"], "m");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["tools"], tools);
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn reasoning_is_accumulated() {
        let turn = run(&[
            json!({"choices":[{"delta":{"reasoning":"a"}}]}),
            json!({"choices":[{"delta":{"reasoning_content":"b"}}]}),
        ])
        .unwrap();
        assert_eq!(turn.reasoning, "ab");
    }

    #[test]
    fn separates_calls_without_index() {
        let turn = run(&[
            json!({"choices":[{"delta":{"tool_calls":[{"id":"a","function":{"name":"bash","arguments":"{\"command\":\"ls\"}"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"id":"b","function":{"name":"read_file","arguments":"{\"path\":\"x\"}"}}]}}]}),
        ])
        .unwrap();
        let names: Vec<&str> = turn
            .tool_calls
            .iter()
            .map(|c| c.function.name.as_str())
            .collect();
        assert_eq!(names, ["bash", "read_file"]);
    }

    #[test]
    fn fills_in_missing_ids_and_arguments() {
        let turn = run(&[
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"bash"}}]}}]}),
        ])
        .unwrap();
        assert!(!turn.tool_calls[0].id.is_empty());
        assert_eq!(turn.tool_calls[0].function.arguments, "{}");
    }

    #[test]
    fn reports_provider_errors() {
        let err = run(&[json!({"error":{"message":"rate limited"}})])
            .err()
            .unwrap();
        assert!(err.to_string().contains("rate limited"));
    }

    #[test]
    fn serializes_messages_in_openai_format() {
        let msg = Message::Assistant {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                kind: "function",
                function: FunctionCall {
                    name: "bash".into(),
                    arguments: "{}".into(),
                },
            }],
        };
        assert_eq!(
            serde_json::to_value(&msg).unwrap(),
            json!({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{}"}}]})
        );
    }
}
