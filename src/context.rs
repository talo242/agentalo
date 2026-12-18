//! Context-window discovery: profile setting, then a server probe, else unknown.
//!
//! A model's trained maximum (LM Studio `max_context_length`, Ollama
//! `model_info.*.context_length`) is never the window: only what the server
//! actually runs with counts. A failed probe is never an error, just no number.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::Mutex;
use url::Url;

use crate::config::Profile;
use crate::llm::Message;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowSource {
    Profile,
    OpenRouter,
    LmStudio,
    Ollama,
    Unknown,
}

impl WindowSource {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Profile => "profile setting",
            Self::OpenRouter => "OpenRouter",
            Self::LmStudio => "LM Studio (loaded)",
            Self::Ollama => "Ollama (running)",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub tokens: Option<u64>,
    pub source: WindowSource,
}

/// Scheme, host and port of a base URL, without the path.
pub fn origin(base_url: &str) -> Option<String> {
    let url = Url::parse(base_url).ok()?;
    url.host_str()?;
    Some(url.origin().ascii_serialization())
}

#[cfg(test)]
pub fn parse_openrouter(body: &Value, model: &str) -> Option<u64> {
    openrouter_windows(body).remove(model)
}

fn openrouter_windows(body: &Value) -> HashMap<String, u64> {
    body["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| Some((m["id"].as_str()?.to_owned(), m["context_length"].as_u64()?)))
        .collect()
}

/// The context the model is loaded with, never `max_context_length`.
pub fn parse_lmstudio(body: &Value) -> Option<u64> {
    body["loaded_context_length"].as_u64()
}

pub fn parse_ollama_ps(body: &Value, model: &str) -> Option<u64> {
    body["models"].as_array()?.iter().find(|m| {
        ["name", "model"]
            .iter()
            .filter_map(|k| m[*k].as_str())
            .any(|n| same_model(n, model))
    })?["context_length"]
        .as_u64()
}

/// Ollama treats a bare name as `name:latest`.
fn same_model(a: &str, b: &str) -> bool {
    let full = |s: &str| {
        if s.contains(':') {
            s.to_owned()
        } else {
            format!("{s}:latest")
        }
    };
    full(a) == full(b)
}

#[derive(Clone)]
pub struct WindowFinder {
    client: reqwest::Client,
    /// OpenRouter model list per base URL: model id to context length.
    openrouter: Arc<Mutex<HashMap<String, HashMap<String, u64>>>>,
}

impl WindowFinder {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()
                .unwrap_or_default(),
            openrouter: Arc::default(),
        }
    }

    pub async fn find(&self, profile: &Profile) -> Window {
        let found = |tokens, source| Window {
            tokens: Some(tokens),
            source,
        };
        if let Some(tokens) = profile.context_window.filter(|t| *t > 0) {
            return found(tokens, WindowSource::Profile);
        }
        let unknown = Window {
            tokens: None,
            source: WindowSource::Unknown,
        };
        let Ok(url) = Url::parse(&profile.base_url) else {
            return unknown;
        };
        if url.host_str() == Some("openrouter.ai") {
            return match self.openrouter_window(profile).await {
                Some(t) => found(t, WindowSource::OpenRouter),
                None => unknown,
            };
        }
        let Some(origin) = origin(&profile.base_url) else {
            return unknown;
        };
        if let Some(t) = self.lmstudio_window(&origin, &profile.model).await {
            return found(t, WindowSource::LmStudio);
        }
        if let Some(t) = self.ollama_window(&origin, &profile.model).await {
            return found(t, WindowSource::Ollama);
        }
        unknown
    }

    async fn get_json(&self, url: Url) -> Option<Value> {
        let resp = self.client.get(url).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.json().await.ok()
    }

    async fn openrouter_window(&self, profile: &Profile) -> Option<u64> {
        let mut cache = self.openrouter.lock().await;
        if let Some(models) = cache.get(&profile.base_url) {
            return models.get(&profile.model).copied();
        }
        let url = Url::parse(&format!(
            "{}/models",
            profile.base_url.trim_end_matches('/')
        ))
        .ok()?;
        let models = openrouter_windows(&self.get_json(url).await?);
        let window = models.get(&profile.model).copied();
        cache.insert(profile.base_url.clone(), models);
        window
    }

    async fn lmstudio_window(&self, origin: &str, model: &str) -> Option<u64> {
        let mut url = Url::parse(origin).ok()?;
        // `push` percent-encodes, so a model id like `a/b` stays one segment.
        url.path_segments_mut()
            .ok()?
            .extend(["api", "v0", "models", model]);
        parse_lmstudio(&self.get_json(url).await?)
    }

    async fn ollama_window(&self, origin: &str, model: &str) -> Option<u64> {
        let url = Url::parse(&format!("{origin}/api/ps")).ok()?;
        parse_ollama_ps(&self.get_json(url).await?, model)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Breakdown {
    pub system: u64,
    pub tools: u64,
    pub user: u64,
    pub assistant: u64,
    pub tool_results: u64,
}

/// Rough token count of a text.
pub fn tokens(s: &str) -> u64 {
    (s.chars().count() as u64).div_ceil(4)
}

/// Rough token estimate (ceil(chars / 4)) sorted by role.
pub fn estimate(messages: &[Message], tool_defs: &Value) -> Breakdown {
    let mut b = Breakdown {
        tools: tokens(&serde_json::to_string(tool_defs).unwrap_or_default()),
        ..Breakdown::default()
    };
    for m in messages {
        match m {
            Message::System { content } => b.system += tokens(content),
            Message::User { content } => b.user += tokens(content),
            Message::Assistant {
                content,
                tool_calls,
            } => {
                b.assistant += tokens(content);
                if !tool_calls.is_empty() {
                    b.assistant += tokens(&serde_json::to_string(tool_calls).unwrap_or_default());
                }
            }
            Message::Tool { content, .. } => b.tool_results += tokens(content),
        }
    }
    b
}

impl Breakdown {
    pub fn total(&self) -> u64 {
        self.system + self.tools + self.user + self.assistant + self.tool_results
    }

    /// Rescale the parts so they sum to `total` exactly: each share is floored
    /// and the leftover goes to the largest part.
    pub fn scaled_to(&self, total: u64) -> Breakdown {
        let sum = self.total();
        if sum == 0 {
            return Breakdown::default();
        }
        let share = |p: u64| (p as u128 * total as u128 / sum as u128) as u64;
        let mut s = Breakdown {
            system: share(self.system),
            tools: share(self.tools),
            user: share(self.user),
            assistant: share(self.assistant),
            tool_results: share(self.tool_results),
        };
        let leftover = total - s.total();
        let largest = [
            self.system,
            self.tools,
            self.user,
            self.assistant,
            self.tool_results,
        ]
        .iter()
        .enumerate()
        .rev()
        .max_by_key(|(_, v)| **v)
        .map(|(i, _)| i)
        .unwrap_or(0);
        match largest {
            0 => s.system += leftover,
            1 => s.tools += leftover,
            2 => s.user += leftover,
            3 => s.assistant += leftover,
            _ => s.tool_results += leftover,
        }
        s
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Level {
    Normal,
    Warn,
    Critical,
}

/// Round-to-nearest `num / den` in integers.
pub fn div_round(num: u128, den: u128) -> u128 {
    (num * 2 + den) / (den * 2)
}

/// Status-bar gauge text and its severity.
pub fn gauge(used: u64, estimated: bool, window: Option<u64>) -> (String, Level) {
    let count = format!("{}{}", if estimated { "~" } else { "" }, format_count(used));
    let Some(w) = window.filter(|w| *w > 0) else {
        return (format!("ctx {count}/?"), Level::Normal);
    };
    let (u, wd) = (used as u128, w as u128);
    let cells = div_round(u * 10, wd).min(10) as usize;
    let pct = div_round(u * 100, wd);
    let level = if u * 10 >= wd * 9 {
        Level::Critical
    } else if u * 10 >= wd * 7 {
        Level::Warn
    } else {
        Level::Normal
    };
    let bar = format!("{}{}", "█".repeat(cells), "░".repeat(10 - cells));
    (
        format!("ctx {bar} {pct}% {count}/{}", format_count(w)),
        level,
    )
}

/// `131072` as `131,072`.
pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn format_count(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}k", n as f64 / 1_000.0),
        _ => format!("{:.2}M", n as f64 / 1_000_000.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Profile;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn profile(base: &str, model: &str, window: Option<u64>) -> Profile {
        Profile {
            name: "t".into(),
            base_url: base.into(),
            model: model.into(),
            api_key_cmd: None,
            api_key_env: None,
            api_key_keychain: None,
            context_window: window,
        }
    }

    /// Answers each GET by path (query ignored) with 200 + JSON, 404 otherwise.
    async fn serve(routes: &[(&str, &str)]) -> String {
        let routes: Vec<(String, String)> = routes
            .iter()
            .map(|(p, b)| (p.to_string(), b.to_string()))
            .collect();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    return;
                };
                let routes = routes.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let target = req.split_whitespace().nth(1).unwrap_or("");
                    let path = target.split('?').next().unwrap_or("");
                    let resp = match routes.iter().find(|(p, _)| p == path) {
                        Some((_, body)) => format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        ),
                        None => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into(),
                    };
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn thousands_separates_groups() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1000), "1,000");
        assert_eq!(thousands(131_072), "131,072");
        assert_eq!(thousands(1_234_567), "1,234,567");
    }

    #[test]
    fn origin_strips_path() {
        assert_eq!(
            origin("http://localhost:11434/v1").as_deref(),
            Some("http://localhost:11434")
        );
        assert_eq!(
            origin("https://openrouter.ai/api/v1").as_deref(),
            Some("https://openrouter.ai")
        );
        assert_eq!(origin("not a url"), None);
    }

    #[test]
    fn openrouter_finds_model() {
        let body = json!({"data":[{"id":"a/b","context_length":131072},{"id":"c/d","context_length":8192}]});
        assert_eq!(parse_openrouter(&body, "a/b"), Some(131072));
        assert_eq!(parse_openrouter(&body, "x/y"), None);
    }

    #[test]
    fn lmstudio_uses_loaded_not_max() {
        assert_eq!(
            parse_lmstudio(
                &json!({"state":"loaded","loaded_context_length":8192,"max_context_length":131072})
            ),
            Some(8192)
        );
        assert_eq!(
            parse_lmstudio(&json!({"state":"not-loaded","max_context_length":131072})),
            None
        );
    }

    #[test]
    fn ollama_reads_running_context() {
        let body = json!({"models":[{"name":"qwen3:4b","model":"qwen3:4b","context_length":4096}]});
        assert_eq!(parse_ollama_ps(&body, "qwen3:4b"), Some(4096));
        assert_eq!(parse_ollama_ps(&body, "gemma4:e2b"), None);
        assert_eq!(
            parse_ollama_ps(&json!({"models":[{"name":"qwen3:4b"}]}), "qwen3:4b"),
            None
        );
    }

    #[test]
    fn ollama_matches_implicit_latest_tag() {
        let body = json!({"models":[{"name":"qwen3:latest","context_length":4096}]});
        assert_eq!(parse_ollama_ps(&body, "qwen3"), Some(4096));
    }

    #[tokio::test]
    async fn profile_setting_wins_without_probing() {
        let p = profile("http://127.0.0.1:9/v1", "m", Some(32768));
        assert_eq!(
            WindowFinder::new().find(&p).await,
            Window {
                tokens: Some(32768),
                source: WindowSource::Profile
            }
        );
    }

    #[tokio::test]
    async fn zero_context_window_counts_as_unset() {
        let p = profile("http://127.0.0.1:9/v1", "m", Some(0));
        assert_eq!(WindowFinder::new().find(&p).await.tokens, None);
    }

    #[tokio::test]
    async fn unreachable_server_is_unknown() {
        let p = profile("http://127.0.0.1:9/v1", "m", None);
        assert_eq!(
            WindowFinder::new().find(&p).await.source,
            WindowSource::Unknown
        );
    }

    #[tokio::test]
    async fn probes_lmstudio_then_ollama() {
        let base = serve(&[(
            "/api/ps",
            r#"{"models":[{"name":"m","context_length":4096}]}"#,
        )])
        .await;
        let w = WindowFinder::new()
            .find(&profile(&format!("{base}/v1"), "m", None))
            .await;
        assert_eq!(
            w,
            Window {
                tokens: Some(4096),
                source: WindowSource::Ollama
            }
        );
        let base = serve(&[("/api/v0/models/m", r#"{"loaded_context_length":8192}"#)]).await;
        let w = WindowFinder::new()
            .find(&profile(&format!("{base}/v1"), "m", None))
            .await;
        assert_eq!(
            w,
            Window {
                tokens: Some(8192),
                source: WindowSource::LmStudio
            }
        );
    }

    #[tokio::test]
    async fn lmstudio_model_id_with_slash_is_encoded() {
        let base = serve(&[("/api/v0/models/a%2Fb", r#"{"loaded_context_length":2048}"#)]).await;
        let w = WindowFinder::new()
            .find(&profile(&format!("{base}/v1"), "a/b", None))
            .await;
        assert_eq!(
            w,
            Window {
                tokens: Some(2048),
                source: WindowSource::LmStudio
            }
        );
    }

    #[test]
    fn labels_match_the_spec() {
        assert_eq!(WindowSource::Profile.label(), "profile setting");
        assert_eq!(WindowSource::OpenRouter.label(), "OpenRouter");
        assert_eq!(WindowSource::LmStudio.label(), "LM Studio (loaded)");
        assert_eq!(WindowSource::Ollama.label(), "Ollama (running)");
        assert_eq!(WindowSource::Unknown.label(), "unknown");
    }

    #[test]
    fn estimate_sorts_by_role() {
        let msgs = vec![
            Message::System {
                content: "x".repeat(40),
            },
            Message::User {
                content: "x".repeat(8),
            },
            Message::Assistant {
                content: "x".repeat(4),
                tool_calls: vec![],
            },
            Message::Tool {
                tool_call_id: "1".into(),
                content: "x".repeat(400),
            },
        ];
        let b = estimate(&msgs, &json!([]));
        assert_eq!(
            b,
            Breakdown {
                system: 10,
                tools: 1,
                user: 2,
                assistant: 1,
                tool_results: 100
            }
        );
    }

    #[test]
    fn estimate_counts_tool_calls() {
        let call = crate::llm::ToolCall {
            id: "1".into(),
            kind: "function",
            function: crate::llm::FunctionCall {
                name: "bash".into(),
                arguments: "{\"command\":\"ls\"}".into(),
            },
        };
        let with = |tool_calls| {
            estimate(
                &[Message::Assistant {
                    content: String::new(),
                    tool_calls,
                }],
                &json!([]),
            )
            .assistant
        };
        assert_eq!(with(vec![]), 0);
        assert!(with(vec![call]) > 0);
    }

    #[test]
    fn scaled_parts_sum_to_total() {
        let b = Breakdown {
            system: 10,
            tools: 1,
            user: 2,
            assistant: 1,
            tool_results: 100,
        };
        let s = b.scaled_to(1000);
        assert_eq!(s.total(), 1000);
        assert!(s.tool_results > s.system);
        assert_eq!(Breakdown::default().scaled_to(500), Breakdown::default());
    }

    #[test]
    fn gauge_levels() {
        assert_eq!(
            gauge(76_000, false, Some(131_072)),
            ("ctx ██████░░░░ 58% 76.0k/131.1k".into(), Level::Normal)
        );
        assert_eq!(gauge(92_000, false, Some(131_072)).1, Level::Warn);
        assert_eq!(gauge(118_000, false, Some(131_072)).1, Level::Critical);
    }

    #[test]
    fn gauge_estimated_and_unknown() {
        assert_eq!(
            gauge(1_200, true, None),
            ("ctx ~1.2k/?".into(), Level::Normal)
        );
        assert!(gauge(1_200, true, Some(4096)).0.contains("~1.2k/4.1k"));
    }

    #[test]
    fn gauge_over_full() {
        let (text, level) = gauge(4_260, false, Some(4096));
        assert!(text.contains("██████████ 104%"));
        assert_eq!(level, Level::Critical);
    }
}
