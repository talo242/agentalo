//! The tools the model can call. Each tool is a JSON schema in `definitions()`
//! plus a branch in `execute()`.

use std::fmt::Write as _;
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime};

use anyhow::Result;
use serde_json::{Value, json};
use tokio::process::Command;
use tokio::sync::{mpsc::UnboundedSender, oneshot};
use tokio_util::sync::CancellationToken;

use crate::agent::UiEvent;
use crate::llm::Cancelled;
use crate::policy::{Decision, Policy, one_line};

/// The most output one tool result can send back to the model.
const MAX_OUTPUT_BYTES: usize = 30_000;
const BASH_TIMEOUT: Duration = Duration::from_secs(120);
/// The most of the model's own description to show when asking.
const MAX_PURPOSE_CHARS: usize = 200;
/// Tells the model what to do when nobody answers. Silence is not permission, so
/// it must not look for a way around the question.
const UNANSWERED: &str = "The command was not run: the user did not answer the approval request \
     in time and may be away. Until their next message, do not run anything that needs approval, \
     including variations of this command, unless the task itself can't be done without it. Skip \
     optional checks, or do them with read_file or a simple read-only command. Do not try to get \
     the same effect another way. If a request the task depends on goes unanswered, stop and tell \
     the user what you need to run and why.";
const READ_DEFAULT_LIMIT: usize = 400;
const READ_MAX_LINE_CHARS: usize = 500;

pub struct ToolOutput {
    pub text: String,
    pub is_error: bool,
    /// Set when the user was asked to approve the call.
    pub approval: Option<Approval>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Answer {
    Approved,
    Declined,
    /// Nobody answered in time.
    TimedOut,
}

/// When the user was asked to approve a tool call, when the wait ended, and how.
#[derive(Clone, Copy, Debug)]
pub struct Approval {
    pub asked: SystemTime,
    pub answered: SystemTime,
    pub answer: Answer,
}

impl ToolOutput {
    fn ok(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            approval: None,
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: true,
            approval: None,
        }
    }
}

pub fn definitions() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 text file in the working directory. Returns numbered lines. Use offset and limit to page through long files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File path, absolute or relative to the working directory." },
                        "offset": { "type": "integer", "description": "First line to read, counted from 1. Default 1." },
                        "limit": { "type": "integer", "description": "Maximum number of lines. Default 400." }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command in the working directory and return its output. A non-zero exit code is reported automatically, so do not add `echo $?`. It already runs in the working directory, so do not start with `cd`. Simple read-only commands run right away; the user must approve the rest. Commands that name paths outside the working directory are refused. Do not run interactive programs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "The command to run with sh -c." },
                        "description": { "type": "string", "description": "What the command does and why you need it, in one short plain sentence for someone who doesn't read shell. Mention anything it changes or deletes." }
                    },
                    "required": ["command", "description"]
                }
            }
        }
    ])
}

/// One-line description of a call, for the transcript.
pub fn summarize(name: &str, args: &Value) -> String {
    match name {
        "bash" => args["command"].as_str().unwrap_or("").to_owned(),
        "read_file" => {
            let path = args["path"].as_str().unwrap_or("");
            match args["offset"].as_u64() {
                Some(offset) => format!("{path} (from line {offset})"),
                None => path.to_owned(),
            }
        }
        _ => args.to_string(),
    }
}

/// Runs a tool. Tool failures come back as `ToolOutput::error` so the model can
/// see them and react; `Err` is only returned when the user cancels.
pub async fn execute(
    name: &str,
    args: &Value,
    policy: &Policy,
    events: &UnboundedSender<UiEvent>,
    cancel: &CancellationToken,
) -> Result<ToolOutput> {
    match name {
        "read_file" => Ok(read_file(args, policy).await),
        "bash" => bash(args, policy, events, cancel).await,
        other => Ok(ToolOutput::error(format!(
            "error: unknown tool '{other}'. Available tools: read_file, bash"
        ))),
    }
}

async fn read_file(args: &Value, policy: &Policy) -> ToolOutput {
    let Some(path) = args["path"].as_str() else {
        return ToolOutput::error("error: missing required string argument 'path'");
    };
    if let Err(reason) = policy.check_path(path) {
        return ToolOutput::error(format!("error: {reason}"));
    }
    let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
    let limit = args["limit"]
        .as_u64()
        .map_or(READ_DEFAULT_LIMIT, |l| l.max(1) as usize);

    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(e) => return ToolOutput::error(format!("error: could not read {path}: {e}")),
    };
    let Ok(text) = String::from_utf8(bytes) else {
        return ToolOutput::error(format!("error: {path} is not UTF-8 text"));
    };

    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return ToolOutput::ok("(empty file)");
    }
    if offset > total {
        return ToolOutput::error(format!(
            "error: offset {offset} is past the end ({total} lines)"
        ));
    }

    let mut out = String::new();
    let end = (offset - 1 + limit).min(total);
    for (i, line) in lines.iter().enumerate().take(end).skip(offset - 1) {
        let line: String = line.chars().take(READ_MAX_LINE_CHARS).collect();
        let _ = writeln!(out, "{:>6}\t{line}", i + 1);
    }
    if end < total {
        let _ = write!(
            out,
            "… showing lines {offset}-{end} of {total}; use offset to read more"
        );
    }
    ToolOutput::ok(truncate(&out, MAX_OUTPUT_BYTES))
}

async fn bash(
    args: &Value,
    policy: &Policy,
    events: &UnboundedSender<UiEvent>,
    cancel: &CancellationToken,
) -> Result<ToolOutput> {
    let Some(command) = args["command"].as_str() else {
        return Ok(ToolOutput::error(
            "error: missing required string argument 'command'",
        ));
    };

    let reason = match policy.check(command) {
        Decision::Allow => return run_command(command, cancel).await,
        Decision::Deny(reason) => {
            return Ok(ToolOutput::error(format!(
                "error: the command was not run: {reason}"
            )));
        }
        Decision::Ask(reason) => reason,
    };

    // Small models may leave it out; the command can still be judged without it.
    let purpose = args["description"]
        .as_str()
        .map(|text| one_line(text.trim(), MAX_PURPOSE_CHARS))
        .filter(|text| !text.is_empty());
    let timeout = policy.ask_timeout();
    let asked = SystemTime::now();
    let (reply_tx, reply_rx) = oneshot::channel();
    let _ = events.send(UiEvent::Approval {
        purpose,
        reason,
        expires: timeout.and_then(|timeout| Instant::now().checked_add(timeout)),
        reply: reply_tx,
    });
    let expired = async {
        match timeout {
            Some(timeout) => tokio::time::sleep(timeout).await,
            None => std::future::pending().await,
        }
    };
    let answer = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(Cancelled.into()),
        reply = reply_rx => match reply {
            Ok(true) => Answer::Approved,
            _ => Answer::Declined,
        },
        _ = expired => Answer::TimedOut,
    };
    let approval = Some(Approval {
        asked,
        answered: SystemTime::now(),
        answer,
    });
    let mut output = match answer {
        Answer::Approved => run_command(command, cancel).await?,
        Answer::Declined => ToolOutput::error("The user declined to run this command."),
        Answer::TimedOut => {
            let _ = events.send(UiEvent::ApprovalExpired);
            ToolOutput::error(UNANSWERED)
        }
    };
    output.approval = approval;
    Ok(output)
}

async fn run_command(command: &str, cancel: &CancellationToken) -> Result<ToolOutput> {
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    // Don't hand secrets to commands the model wrote: it could print them into
    // the conversation, which is sent to the provider.
    for (name, _) in std::env::vars_os() {
        if name.to_str().is_some_and(is_secret_var) {
            cmd.env_remove(&name);
        }
    }
    let child = cmd.spawn();
    let child = match child {
        Ok(child) => child,
        Err(e) => return Ok(ToolOutput::error(format!("error: could not start sh: {e}"))),
    };

    // Dropping the future on cancel or timeout drops the child, which kills it.
    let result = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(Cancelled.into()),
        r = tokio::time::timeout(BASH_TIMEOUT, child.wait_with_output()) => r,
    };
    let output = match result {
        Err(_) => {
            return Ok(ToolOutput::error(format!(
                "error: the command timed out after {}s and was killed",
                BASH_TIMEOUT.as_secs()
            )));
        }
        Ok(Err(e)) => return Ok(ToolOutput::error(format!("error: {e}"))),
        Ok(Ok(output)) => output,
    };

    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stderr.trim().is_empty() {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("[stderr]\n");
        text.push_str(&stderr);
    }
    match output.status.code() {
        Some(0) => {}
        Some(code) => {
            let _ = write!(text, "\n[exit code {code}]");
        }
        None => text.push_str("\n[killed by a signal]"),
    }
    if text.trim().is_empty() {
        text = "(no output)".into();
    }
    Ok(ToolOutput {
        text: truncate(&text, MAX_OUTPUT_BYTES),
        is_error: !output.status.success(),
        approval: None,
    })
}

/// Environment variables that look like credentials, including 1Password CLI
/// sessions (`OP_SESSION_*`, `OP_SERVICE_ACCOUNT_TOKEN`).
fn is_secret_var(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    name.starts_with("OP_")
        || [
            "API_KEY",
            "APIKEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "CREDENTIAL",
        ]
        .iter()
        .any(|part| name.contains(part))
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_owned();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n… [output truncated: {} more bytes]",
        &s[..end],
        s.len() - end
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::Rules;
    use tokio::sync::mpsc::unbounded_channel;

    #[test]
    fn recognizes_secret_variables() {
        for name in [
            "OPENROUTER_API_KEY",
            "GITHUB_TOKEN",
            "OP_SESSION_my",
            "aws_secret_access_key",
        ] {
            assert!(is_secret_var(name), "{name}");
        }
        for name in ["PATH", "HOME", "LANG", "TERM"] {
            assert!(!is_secret_var(name), "{name}");
        }
    }

    fn policy() -> Policy {
        Policy::new(&std::env::current_dir().unwrap(), Rules::default()).unwrap()
    }

    /// Answers every approval request with `answer`.
    fn approver(answer: bool) -> UnboundedSender<UiEvent> {
        let (tx, mut rx) = unbounded_channel();
        tokio::spawn(async move {
            while let Some(event) = rx.recv().await {
                if let UiEvent::Approval { reply, .. } = event {
                    let _ = reply.send(answer);
                }
            }
        });
        tx
    }

    #[tokio::test]
    async fn bash_records_approval() {
        let args = json!({ "command": "true" });
        let before = SystemTime::now();
        let output = bash(&args, &policy(), &approver(true), &CancellationToken::new())
            .await
            .unwrap();
        let approval = output.approval.expect("approval recorded");
        assert_eq!(approval.answer, Answer::Approved);
        assert!(before <= approval.asked);
        assert!(approval.asked <= approval.answered);
        assert!(!output.is_error);
    }

    #[tokio::test]
    async fn bash_records_declined_approval() {
        let args = json!({ "command": "true" });
        let output = bash(
            &args,
            &policy(),
            &approver(false),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(
            output.approval.expect("approval recorded").answer,
            Answer::Declined
        );
        assert!(output.is_error);
    }

    #[tokio::test]
    async fn bash_without_command_asks_nothing() {
        let output = bash(
            &json!({}),
            &policy(),
            &approver(true),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(output.approval.is_none());
    }

    #[tokio::test]
    async fn bash_does_not_see_secrets() {
        // SAFETY: no other test reads or writes this variable.
        unsafe { std::env::set_var("AGENTALO_TEST_API_KEY", "sk-should-not-leak") };
        let (tx, mut rx) = unbounded_channel();
        tokio::spawn(async move {
            while let Some(event) = rx.recv().await {
                if let UiEvent::Approval { reply, .. } = event {
                    let _ = reply.send(true);
                }
            }
        });
        let args = json!({ "command": "env" });
        let output = bash(&args, &policy(), &tx, &CancellationToken::new())
            .await
            .unwrap();
        assert!(output.text.contains("PATH="));
        assert!(!output.text.contains("sk-should-not-leak"));
    }

    #[tokio::test]
    async fn bash_runs_safe_commands_without_asking() {
        let args = json!({ "command": "echo hi" });
        let output = bash(
            &args,
            &policy(),
            &approver(false),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(output.text.trim(), "hi");
        assert!(output.approval.is_none());
    }

    #[tokio::test]
    async fn bash_refuses_paths_outside_without_asking() {
        let args = json!({ "command": "ls .." });
        let output = bash(&args, &policy(), &approver(true), &CancellationToken::new())
            .await
            .unwrap();
        assert!(output.is_error);
        assert!(output.text.contains("outside the working directory"));
        assert!(output.approval.is_none());
    }

    #[tokio::test]
    async fn read_file_stays_in_the_working_directory() {
        let inside = read_file(&json!({ "path": "Cargo.toml" }), &policy()).await;
        assert!(!inside.is_error);
        let outside = read_file(&json!({ "path": "/etc/hosts" }), &policy()).await;
        assert!(outside.is_error);
        assert!(outside.text.contains("outside the working directory"));
    }

    #[tokio::test]
    async fn asking_passes_on_the_description_and_the_reason() {
        for (description, expected) in [
            (json!("Creates\na file"), Some("Creates a file")),
            (json!(" "), None),
            (Value::Null, None),
        ] {
            let (tx, mut rx) = unbounded_channel();
            let args = json!({ "command": "true", "description": description });
            let seen = tokio::spawn(async move {
                let Some(UiEvent::Approval {
                    purpose,
                    reason,
                    expires,
                    reply,
                }) = rx.recv().await
                else {
                    panic!("expected an approval request");
                };
                assert!(expires.is_some());
                let _ = reply.send(false);
                (purpose, reason)
            });
            bash(&args, &policy(), &tx, &CancellationToken::new())
                .await
                .unwrap();
            let (purpose, reason) = seen.await.unwrap();
            assert_eq!(purpose.as_deref(), expected);
            assert_eq!(reason, "`true` is not a known read-only command");
        }
    }

    #[tokio::test]
    async fn unanswered_command_is_not_run_and_the_model_is_told() {
        let rules = Rules {
            ask_timeout: Some(1),
            ..Rules::default()
        };
        let policy = Policy::new(&std::env::current_dir().unwrap(), rules).unwrap();
        let file = format!("target/unanswered-{}", rand::random::<u64>());
        let args = json!({ "command": format!("touch {file}") });
        let (tx, mut rx) = unbounded_channel();
        let output = bash(&args, &policy, &tx, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(output.approval.unwrap().answer, Answer::TimedOut);
        assert!(output.is_error);
        assert!(output.text.contains("including variations of this command"));
        assert!(!std::path::Path::new(&file).exists());
        // A late yes goes nowhere.
        let Some(UiEvent::Approval { reply, .. }) = rx.recv().await else {
            panic!("expected an approval request");
        };
        assert!(reply.send(true).is_err());
        assert!(matches!(rx.recv().await, Some(UiEvent::ApprovalExpired)));
    }
}
