//! Builds the request for Jev and reads its answer. No network here.

// Used from the agent in a later change.
#![allow(dead_code)]

use serde_json::{Value, json};

use crate::config::{RouteMode, RouterConfig};
use crate::llm::Message;

/// Longest state we send, in chars.
pub const STATE_CAP: usize = 8000;
/// Longest new message we send, in chars.
pub const NEW_MESSAGE_CAP: usize = 4000;
/// Longest excerpt of a tool call or tool result, in chars.
pub const EXCERPT: usize = 300;
/// Longest excerpt of a user or assistant message, in chars.
const MESSAGE_EXCERPT: usize = 1000;

/// The chosen target and the probabilities to show, most likely first.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub target: String,
    pub probabilities: Vec<(String, f64)>,
}

/// Cuts `text` to `max` chars and marks the cut with "…".
fn excerpt(text: &str, max: usize) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RouteTarget;
    use crate::llm::{FunctionCall, ToolCall};
    use std::collections::BTreeMap;

    fn cfg(mode: RouteMode) -> RouterConfig {
        let target = |description: &str| RouteTarget {
            profile: "p".into(),
            model: "m".into(),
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
}
