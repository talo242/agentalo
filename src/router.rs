//! Asks Jev, through the decisions API, where each turn should go: builds the
//! request from the recent conversation, sends it, and reads the answer.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::config::{RouteMode, RouterConfig};
use crate::llm::{Cancelled, Message, error_chain};

/// Longest state we send, in chars.
pub const STATE_CAP: usize = 8000;
/// Longest new message we send, in chars.
pub const NEW_MESSAGE_CAP: usize = 4000;
/// Longest excerpt of a tool call or tool result, in chars.
pub const EXCERPT: usize = 300;
/// Longest excerpt of a user or assistant message, in chars.
const MESSAGE_EXCERPT: usize = 1000;
/// Longest reason shown when Jev can't decide, in chars.
pub const REASON_EXCERPT: usize = 150;

/// The chosen target and the probabilities to show, most likely first.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub target: String,
    pub probabilities: Vec<(String, f64)>,
}

/// Cuts `text` to `max` chars and marks the cut with "…".
pub(crate) fn excerpt(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// One line per thing said or done. System messages give none.
fn message_lines(message: &Message) -> Vec<String> {
    match message {
        Message::System { .. } => Vec::new(),
        Message::User { content } => vec![format!("user: {}", excerpt(content, MESSAGE_EXCERPT))],
        Message::Assistant {
            content,
            tool_calls,
        } => {
            let mut lines = Vec::new();
            if !content.is_empty() {
                lines.push(format!("assistant: {}", excerpt(content, MESSAGE_EXCERPT)));
            }
            for call in tool_calls {
                lines.push(format!(
                    "tool call: {} {}",
                    call.function.name,
                    excerpt(&call.function.arguments, EXCERPT)
                ));
            }
            lines
        }
        Message::Tool { content, .. } => {
            vec![format!("tool result: {}", excerpt(content, EXCERPT))]
        }
    }
}

/// The text Jev reads: the targets, the recent turns and the new request.
pub fn build_state(cfg: &RouterConfig, history: &[Message], new_message: &str) -> String {
    let mut head = String::from(
        "A terminal coding agent with read_file and bash tools is about to handle a user request.\n\nModels:\n",
    );
    for (name, target) in &cfg.targets {
        head.push_str(&format!("- {name}: {}\n", target.description));
    }
    let tail = format!("\nNew request:\n{}", excerpt(new_message, NEW_MESSAGE_CAP));

    let recent: Vec<&Message> = history
        .iter()
        .filter(|m| !matches!(m, Message::System { .. }))
        .collect();
    let recent = &recent[recent.len().saturating_sub(cfg.recent_messages)..];
    let blocks: Vec<Vec<String>> = recent.iter().map(|m| message_lines(m)).collect();

    // Drop the oldest messages until the whole state fits.
    let mut start = 0;
    loop {
        let lines: Vec<&str> = blocks[start..]
            .iter()
            .flatten()
            .map(String::as_str)
            .collect();
        let mut state = head.clone();
        if !lines.is_empty() {
            state.push_str("\nRecent conversation:\n");
            state.push_str(&lines.join("\n"));
            state.push('\n');
        }
        state.push_str(&tail);
        if state.chars().count() <= STATE_CAP || start >= blocks.len() {
            return state;
        }
        start += 1;
    }
}

/// The body for `POST /decisions`.
pub fn request_body(cfg: &RouterConfig, state: String) -> Value {
    let questions = match cfg.mode {
        RouteMode::YesNo => json!({
            "local_ok": {
                "type": "noul",
                "instructions": "Can the local model handle this request well on its own?",
                "criteria": {
                    "true": "the local model would likely complete it correctly",
                    "false": "it needs a more capable cloud model"
                }
            }
        }),
        RouteMode::Choice => {
            let criteria: serde_json::Map<String, Value> = cfg
                .targets
                .iter()
                .map(|(name, t)| (name.clone(), Value::String(t.description.clone())))
                .collect();
            json!({
                "model": {
                    "type": "choice",
                    "instructions": "Which model is the best fit for this request, balancing quality and cost?",
                    "criteria": criteria
                }
            })
        }
    };
    json!({ "model": cfg.model, "state": state, "questions": questions })
}

/// Reads Jev's answer. An error means there is no decision.
pub fn interpret(cfg: &RouterConfig, response: &Value) -> Result<Verdict, String> {
    let id = match cfg.mode {
        RouteMode::YesNo => "local_ok",
        RouteMode::Choice => "model",
    };
    let answer = response
        .get("answers")
        .and_then(|a| a.get(id))
        .filter(|a| !a.is_null())
        .ok_or("no answer")?;
    let kind = answer.get("type").and_then(Value::as_str);
    if kind == Some("refusal") {
        return Err("refused".into());
    }
    let unexpected = || "unexpected answer".to_string();
    match cfg.mode {
        RouteMode::YesNo => {
            if kind != Some("noul") {
                return Err(unexpected());
            }
            let p = answer
                .get("noul")
                .and_then(Value::as_f64)
                .ok_or_else(unexpected)?;
            let target = if p >= cfg.threshold { "local" } else { "cloud" };
            Ok(Verdict {
                target: target.into(),
                probabilities: vec![("local".into(), p)],
            })
        }
        RouteMode::Choice => {
            if kind != Some("choice") {
                return Err(unexpected());
            }
            let mut probabilities: Vec<(String, f64)> = answer
                .get("probabilities")
                .and_then(Value::as_object)
                .map(|map| {
                    map.iter()
                        .filter(|(name, _)| cfg.targets.contains_key(*name))
                        .filter_map(|(name, p)| p.as_f64().map(|p| (name.clone(), p)))
                        .collect()
                })
                .unwrap_or_default();
            probabilities.sort_by(|a, b| b.1.total_cmp(&a.1));
            let chosen = answer
                .get("choice")
                .and_then(Value::as_str)
                .filter(|name| cfg.targets.contains_key(*name));
            let target = match chosen {
                Some(name) => name.to_string(),
                None => probabilities.first().ok_or_else(unexpected)?.0.clone(),
            };
            Ok(Verdict {
                target,
                probabilities,
            })
        }
    }
}

/// Calls `POST /decisions`.
pub struct Decider {
    http: reqwest::Client,
    url: String,
    api_key: Option<String>,
}

impl Decider {
    pub fn new(base_url: &str, api_key: Option<String>) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_default();
        Self {
            http,
            url: format!("{}/decisions", base_url.trim_end_matches('/')),
            api_key,
        }
    }

    pub async fn decide(&self, body: &Value, cancel: &CancellationToken) -> Result<Value> {
        let Some(key) = &self.api_key else {
            bail!("no key for router profile");
        };
        let request = self.http.post(&self.url).bearer_auth(key).json(body);
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            r = request.send() => r.map_err(|e| {
                if e.is_timeout() {
                    anyhow::anyhow!("timeout after 5 s")
                } else {
                    let reason = format!("could not reach the decisions API: {}", error_chain(&e));
                    anyhow::anyhow!(excerpt(&reason, REASON_EXCERPT))
                }
            })?,
        };
        let status = response.status();
        let text = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Cancelled.into()),
            t = response.text() => match t {
                Err(e) if e.is_timeout() => bail!("timeout after 5 s"),
                t => t.unwrap_or_default(),
            },
        };
        if !status.is_success() {
            bail!(
                "decisions API returned {status}: {}",
                excerpt(text.trim(), REASON_EXCERPT)
            );
        }
        serde_json::from_str(&text).context("decisions API sent invalid JSON")
    }
}

/// Where a turn goes, and why.
#[derive(Debug, Clone)]
pub struct Route {
    pub target: String,
    pub model: String,
    pub probabilities: Vec<(String, f64)>,
    pub fallback_reason: Option<String>,
    /// `usage.cost` from the response.
    pub cost: Option<f64>,
    /// The body sent, for tracing.
    pub request: Value,
    /// The raw response, for tracing.
    pub response: Option<Value>,
}

impl Route {
    /// One line for the transcript.
    pub fn describe(&self) -> String {
        let detail = match &self.fallback_reason {
            Some(reason) => format!("router failed: {reason}"),
            None => self
                .probabilities
                .iter()
                .map(|(name, p)| format!("{name} {p:.2}"))
                .collect::<Vec<_>>()
                .join(" · "),
        };
        format!("→ {} · {}   ({detail})", self.target, self.model)
    }
}

/// Asks Jev where to send this turn. Only `Cancelled` is an error;
/// any other failure sends the turn to the fallback target. Without a
/// decider, `decider` holds the reason.
pub async fn route(
    cfg: &RouterConfig,
    decider: Result<&Decider, String>,
    history: &[Message],
    new_message: &str,
    cancel: &CancellationToken,
) -> Result<Route> {
    let request = request_body(cfg, build_state(cfg, history, new_message));
    let outcome = match decider {
        Err(reason) => Err(anyhow::anyhow!(reason)),
        Ok(decider) => decider.decide(&request, cancel).await,
    };
    let (target, probabilities, fallback_reason, cost, response) = match outcome {
        Err(e) if e.is::<Cancelled>() => return Err(e),
        Err(e) => (
            cfg.fallback.clone(),
            Vec::new(),
            Some(e.to_string()),
            None,
            None,
        ),
        Ok(response) => {
            let cost = response.pointer("/usage/cost").and_then(Value::as_f64);
            match interpret(cfg, &response) {
                Ok(v) => (v.target, v.probabilities, None, cost, Some(response)),
                Err(reason) => (
                    cfg.fallback.clone(),
                    Vec::new(),
                    Some(reason),
                    cost,
                    Some(response),
                ),
            }
        }
    };
    let model = cfg
        .targets
        .get(&target)
        .map(|t| t.model.clone())
        .unwrap_or_default();
    Ok(Route {
        target,
        model,
        probabilities,
        fallback_reason,
        cost,
        request,
        response,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RouteTarget;
    use crate::llm::{FunctionCall, ToolCall};
    use std::collections::BTreeMap;

    fn cfg(mode: RouteMode) -> RouterConfig {
        let target = |description: &str| RouteTarget {
            profile: "p".into(),
            model: if description == "small and fast" {
                "qwen3-4b"
            } else {
                "qwen/qwen3-coder"
            }
            .into(),
            description: description.into(),
        };
        let mut targets = BTreeMap::new();
        targets.insert("local".to_string(), target("small and fast"));
        targets.insert("cloud".to_string(), target("big and slow"));
        RouterConfig {
            model: "typesafe/jev-1.14".into(),
            profile: "openrouter".into(),
            mode,
            threshold: 0.5,
            recent_messages: 6,
            fallback: "cloud".into(),
            targets,
        }
    }

    fn user(text: &str) -> Message {
        Message::User {
            content: text.into(),
        }
    }

    fn assistant(text: &str) -> Message {
        Message::Assistant {
            content: text.into(),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn yes_no_body_has_one_noul_question() {
        let body = request_body(&cfg(RouteMode::YesNo), "s".into());
        assert_eq!(body["model"], "typesafe/jev-1.14");
        assert_eq!(body["state"], "s");
        let questions = body["questions"].as_object().unwrap();
        assert_eq!(questions.len(), 1);
        assert_eq!(questions["local_ok"]["type"], "noul");
        assert!(questions["local_ok"]["criteria"]["true"].is_string());
        assert!(questions["local_ok"]["criteria"]["false"].is_string());
    }

    #[test]
    fn choice_body_lists_targets_as_criteria() {
        let body = request_body(&cfg(RouteMode::Choice), "s".into());
        let q = &body["questions"]["model"];
        assert_eq!(q["type"], "choice");
        assert_eq!(
            q["criteria"],
            json!({"local": "small and fast", "cloud": "big and slow"})
        );
    }

    #[test]
    fn state_lists_targets_and_marks_new_message() {
        let state = build_state(&cfg(RouteMode::YesNo), &[], "fix the bug");
        assert!(state.contains("- local: small and fast"));
        assert!(state.contains("- cloud: big and slow"));
        assert!(!state.contains("Recent conversation"));
        assert!(state.ends_with("New request:\nfix the bug"));
    }

    #[test]
    fn state_skips_system_and_limits_recent() {
        let mut c = cfg(RouteMode::YesNo);
        c.recent_messages = 2;
        let history = vec![
            Message::System {
                content: "SECRET PROMPT".into(),
            },
            user("first"),
            assistant("second"),
            user("third"),
        ];
        let state = build_state(&c, &history, "now");
        assert!(!state.contains("SECRET PROMPT"));
        assert!(!state.contains("first"));
        assert!(state.contains("assistant: second"));
        assert!(state.contains("user: third"));
    }

    #[test]
    fn state_excerpts_tool_results() {
        let history = vec![
            Message::Assistant {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "1".into(),
                    kind: "function",
                    function: FunctionCall {
                        name: "bash".into(),
                        arguments: "{\"command\":\"ls\"}".into(),
                    },
                }],
            },
            Message::Tool {
                tool_call_id: "1".into(),
                content: "x".repeat(5000),
            },
        ];
        let state = build_state(&cfg(RouteMode::YesNo), &history, "now");
        assert!(state.contains("tool call: bash {\"command\":\"ls\"}"));
        let line = state
            .lines()
            .find(|l| l.starts_with("tool result: "))
            .unwrap();
        let text = line.strip_prefix("tool result: ").unwrap();
        assert_eq!(text.chars().count(), EXCERPT + 1);
        assert!(text.ends_with('…'));
    }

    #[test]
    fn state_is_capped_dropping_oldest() {
        let mut c = cfg(RouteMode::YesNo);
        c.recent_messages = 20;
        let mut history: Vec<Message> = (0..19)
            .map(|i| user(&format!("{i:02}{}", "a".repeat(2000))))
            .collect();
        history.push(user("NEWEST"));
        let state = build_state(&c, &history, "now");
        assert!(state.chars().count() <= STATE_CAP);
        assert!(state.contains("NEWEST"));
        assert!(!state.contains("user: 00"));
    }

    #[test]
    fn state_keeps_truncated_new_message() {
        let state = build_state(&cfg(RouteMode::YesNo), &[], &"z".repeat(20_000));
        assert!(state.chars().count() <= STATE_CAP + 200);
        assert!(state.contains("New request:"));
        assert!(state.ends_with('…'));
    }

    fn noul(p: f64) -> Value {
        json!({"answers": {"local_ok": {"type": "noul", "noul": p}}})
    }

    #[test]
    fn noul_above_threshold_is_local() {
        let v = interpret(&cfg(RouteMode::YesNo), &noul(0.9)).unwrap();
        assert_eq!(v.target, "local");
        assert_eq!(v.probabilities, vec![("local".to_string(), 0.9)]);
    }

    #[test]
    fn noul_below_threshold_is_cloud() {
        let v = interpret(&cfg(RouteMode::YesNo), &noul(0.2)).unwrap();
        assert_eq!(v.target, "cloud");
    }

    #[test]
    fn noul_at_threshold_is_local() {
        let v = interpret(&cfg(RouteMode::YesNo), &noul(0.5)).unwrap();
        assert_eq!(v.target, "local");
    }

    fn choice(winner: &str) -> Value {
        json!({"answers": {"model": {
            "type": "choice", "choice": winner, "confidence": 0.9,
            "probabilities": {"cloud": 0.3, "local": 0.6, "other": 0.1}
        }}})
    }

    #[test]
    fn choice_picks_winner_and_sorts() {
        let v = interpret(&cfg(RouteMode::Choice), &choice("cloud")).unwrap();
        assert_eq!(v.target, "cloud");
        assert_eq!(
            v.probabilities,
            vec![("local".to_string(), 0.6), ("cloud".to_string(), 0.3)]
        );
    }

    #[test]
    fn choice_unknown_winner_uses_argmax() {
        let v = interpret(&cfg(RouteMode::Choice), &choice("other")).unwrap();
        assert_eq!(v.target, "local");
    }

    #[test]
    fn refusal_is_no_decision() {
        let r = json!({"answers": {"local_ok": {"type": "refusal"}}});
        assert_eq!(interpret(&cfg(RouteMode::YesNo), &r), Err("refused".into()));
    }

    #[test]
    fn missing_answer_is_no_decision() {
        let r = json!({"answers": {}});
        assert_eq!(
            interpret(&cfg(RouteMode::YesNo), &r),
            Err("no answer".into())
        );
        assert_eq!(
            interpret(&cfg(RouteMode::YesNo), &json!({})),
            Err("no answer".into())
        );
    }

    #[test]
    fn wrong_type_is_no_decision() {
        let r = json!({"answers": {"local_ok": {"type": "choice", "choice": "local"}}});
        assert_eq!(
            interpret(&cfg(RouteMode::YesNo), &r),
            Err("unexpected answer".into())
        );
        let r = json!({"answers": {"local_ok": {"type": "noul"}}});
        assert_eq!(
            interpret(&cfg(RouteMode::YesNo), &r),
            Err("unexpected answer".into())
        );
    }

    use crate::llm::Cancelled;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Answers one request with `status` and `body`; returns the base URL and the request text.
    async fn mock(status: u16, body: &str) -> (String, tokio::sync::oneshot::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/v1", listener.local_addr().unwrap());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let body = body.to_string();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut data = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                data.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&data).to_string();
                if let Some(at) = text.find("\r\n\r\n") {
                    let length = text[..at]
                        .lines()
                        .find_map(|l| {
                            l.to_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if data.len() >= at + 4 + length || n == 0 {
                        break;
                    }
                } else if n == 0 {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            let _ = tx.send(String::from_utf8_lossy(&data).to_string());
        });
        (url, rx)
    }

    fn live() -> CancellationToken {
        CancellationToken::new()
    }

    #[tokio::test]
    async fn decide_posts_to_decisions_with_bearer() {
        let (url, rx) = mock(200, "{}").await;
        let decider = Decider::new(&url, Some("k".into()));
        let body = request_body(&cfg(RouteMode::YesNo), "s".into());
        decider.decide(&body, &live()).await.unwrap();
        let request = rx.await.unwrap();
        assert!(request.starts_with("POST /api/v1/decisions "));
        assert!(request.to_lowercase().contains("authorization: bearer k"));
        assert!(request.contains("\"model\":\"typesafe/jev-1.14\""));
    }

    #[tokio::test]
    async fn decide_http_error_includes_status() {
        let (url, _rx) = mock(500, "boom").await;
        let decider = Decider::new(&url, Some("k".into()));
        let err = decider.decide(&json!({}), &live()).await.unwrap_err();
        assert!(err.to_string().contains("500"), "{err}");
    }

    #[tokio::test]
    async fn decide_http_error_body_is_excerpted() {
        let (url, _rx) = mock(500, &"x".repeat(2000)).await;
        let decider = Decider::new(&url, Some("k".into()));
        let err = decider.decide(&json!({}), &live()).await.unwrap_err();
        let text = err.to_string();
        assert!(text.ends_with('…'), "{text}");
        assert!(text.chars().count() < REASON_EXCERPT + 60, "{text}");
    }

    #[tokio::test]
    async fn route_uses_verdict() {
        let reply =
            r#"{"answers":{"local_ok":{"type":"noul","noul":0.9}},"usage":{"cost":2.36e-05}}"#;
        let (url, _rx) = mock(200, reply).await;
        let decider = Decider::new(&url, Some("k".into()));
        let route = route(&cfg(RouteMode::YesNo), Ok(&decider), &[], "hi", &live())
            .await
            .unwrap();
        assert_eq!(route.target, "local");
        assert_eq!(route.model, "qwen3-4b");
        assert_eq!(route.cost, Some(2.36e-05));
        assert_eq!(route.fallback_reason, None);
        assert!(route.response.is_some());
    }

    #[tokio::test]
    async fn route_without_key_falls_back() {
        let route = route(
            &cfg(RouteMode::YesNo),
            Err("no key for router profile".into()),
            &[],
            "hi",
            &live(),
        )
        .await
        .unwrap();
        assert_eq!(route.target, "cloud");
        assert_eq!(route.model, "qwen/qwen3-coder");
        assert_eq!(
            route.fallback_reason.as_deref(),
            Some("no key for router profile")
        );
    }

    #[tokio::test]
    async fn route_unreachable_falls_back() {
        let decider = Decider::new("http://127.0.0.1:1", Some("k".into()));
        let route = route(&cfg(RouteMode::YesNo), Ok(&decider), &[], "hi", &live())
            .await
            .unwrap();
        assert_eq!(route.target, "cloud");
        let reason = route.fallback_reason.unwrap();
        assert!(
            reason.starts_with("could not reach the decisions API: "),
            "{reason}"
        );
        // The cause is kept, not just the top message.
        assert!(reason.len() > "could not reach the decisions API: ".len() + 20);
        assert!(reason.chars().count() <= REASON_EXCERPT + 1, "{reason}");
    }

    #[tokio::test]
    async fn route_without_decider_gives_the_reason() {
        let route = route(
            &cfg(RouteMode::YesNo),
            Err("api_key_cmd failed".into()),
            &[],
            "hi",
            &live(),
        )
        .await
        .unwrap();
        assert_eq!(route.target, "cloud");
        assert_eq!(route.fallback_reason.as_deref(), Some("api_key_cmd failed"));
    }

    #[tokio::test]
    async fn route_refusal_falls_back() {
        let reply = r#"{"answers":{"local_ok":{"type":"refusal"}}}"#;
        let (url, _rx) = mock(200, reply).await;
        let decider = Decider::new(&url, Some("k".into()));
        let route = route(&cfg(RouteMode::YesNo), Ok(&decider), &[], "hi", &live())
            .await
            .unwrap();
        assert_eq!(route.target, "cloud");
        assert_eq!(route.fallback_reason.as_deref(), Some("refused"));
    }

    #[tokio::test]
    async fn route_cancelled_returns_cancelled() {
        let reply = r#"{"answers":{"local_ok":{"type":"noul","noul":0.9}}}"#;
        let (url, _rx) = mock(200, reply).await;
        let decider = Decider::new(&url, Some("k".into()));
        let cancel = live();
        cancel.cancel();
        let err = route(&cfg(RouteMode::YesNo), Ok(&decider), &[], "hi", &cancel)
            .await
            .unwrap_err();
        assert!(err.is::<Cancelled>());
    }

    #[test]
    fn describe_formats() {
        let mut r = Route {
            target: "local".into(),
            model: "qwen3-4b".into(),
            probabilities: vec![("local".into(), 0.9)],
            fallback_reason: None,
            cost: None,
            request: json!({}),
            response: None,
        };
        assert_eq!(r.describe(), "→ local · qwen3-4b   (local 0.90)");
        r.target = "cloud".into();
        r.model = "qwen/qwen3-coder".into();
        r.probabilities = vec![("cloud".into(), 0.79), ("local".into(), 0.21)];
        assert_eq!(
            r.describe(),
            "→ cloud · qwen/qwen3-coder   (cloud 0.79 · local 0.21)"
        );
        r.fallback_reason = Some("timeout".into());
        assert_eq!(
            r.describe(),
            "→ cloud · qwen/qwen3-coder   (router failed: timeout)"
        );
    }
}
