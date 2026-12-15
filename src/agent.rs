//! The agent loop. Runs as its own task: it receives commands from the UI and
//! sends back events. One user message becomes a "turn": call the model, run the
//! tools it asks for, send the results back, and repeat until it stops calling tools.

use std::collections::HashSet;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result};
use serde_json::Value;
use tokio::sync::{
    mpsc::{UnboundedReceiver, UnboundedSender},
    oneshot,
};
use tokio_util::sync::CancellationToken;

use crate::config::Profile;
use crate::context::{Breakdown, Window, WindowFinder, estimate};
use crate::llm::{Cancelled, Client, Message, Usage};
use crate::state::Store;
use crate::telemetry::{Outcome, Telemetry, Turn};
use crate::tools::{self, ToolOutput};
use crate::{keychain, oauth};

/// Stops a turn in which the model keeps calling tools without finishing.
const MAX_STEPS: usize = 25;

/// Returned when a turn hits `MAX_STEPS`, so the caller can tell it from other errors.
#[derive(Debug)]
struct MaxSteps;

impl std::fmt::Display for MaxSteps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stopped after {MAX_STEPS} steps without a final answer")
    }
}

impl std::error::Error for MaxSteps {}

fn outcome_of(result: &Result<()>) -> Outcome {
    match result {
        Ok(()) => Outcome::Done,
        Err(e) if e.is::<Cancelled>() => Outcome::Cancelled,
        Err(e) if e.is::<MaxSteps>() => Outcome::MaxSteps(MAX_STEPS),
        Err(e) => Outcome::Error(format!("{e:#}")),
    }
}

/// What to tell the user at startup: nothing when tracing isn't configured.
fn tracing_notice(telemetry: &Telemetry) -> Option<UiEvent> {
    if let Some(problem) = telemetry.problem() {
        Some(UiEvent::Error(format!("tracing: {problem}")))
    } else {
        telemetry
            .host()
            .map(|host| UiEvent::Info(format!("tracing to {host}")))
    }
}

/// From the UI to the agent.
pub enum Cmd {
    User {
        text: String,
        cancel: CancellationToken,
    },
    SetProfile(Profile),
    Login {
        cancel: CancellationToken,
    },
    SetModel(String),
    Clear,
    /// Print the context report.
    Context,
}

/// From the agent to the UI.
pub enum UiEvent {
    AssistantDelta(String),
    ReasoningDelta(String),
    ToolCall {
        name: String,
        summary: String,
    },
    ToolResult {
        text: String,
        is_error: bool,
    },
    /// A bash command is waiting for the user's yes or no.
    Approval {
        reply: oneshot::Sender<bool>,
    },
    Usage(Usage),
    /// The window found for `model`; stale ones are ignored by the UI.
    ContextWindow {
        model: String,
        window: Window,
    },
    /// How much of the window the conversation takes now.
    ContextUsed {
        tokens: u64,
        estimated: bool,
    },
    /// Answer to `/context`; `breakdown` is already scaled to `used` when not estimated.
    ContextReport {
        breakdown: Breakdown,
        used: u64,
        estimated: bool,
    },
    ProfileChanged {
        name: String,
        model: String,
    },
    Info(String),
    Error(String),
    TurnDone,
}

pub struct Agent {
    client: Client,
    messages: Vec<Message>,
    events: UnboundedSender<UiEvent>,
    telemetry: Telemetry,
    store: Store,
    finder: WindowFinder,
    /// Prompt plus completion tokens of the last step, `None` once the history changed.
    reported: Option<u64>,
    /// Set by a probe that found a window, so a failed one is retried after the next turn.
    window_known: Arc<AtomicBool>,
}

impl Agent {
    pub fn new(
        client: Client,
        events: UnboundedSender<UiEvent>,
        telemetry: Telemetry,
        store: Store,
    ) -> Self {
        Self {
            client,
            messages: vec![Message::System {
                content: system_prompt(),
            }],
            events,
            telemetry,
            store,
            finder: WindowFinder::new(),
            reported: None,
            window_known: Arc::new(AtomicBool::new(false)),
        }
    }

    /// The provider's count when there is one, else an estimate from text size.
    fn used(&self) -> (u64, bool) {
        match self.reported {
            Some(tokens) => (tokens, false),
            None => (
                estimate(&self.messages, &tools::definitions()).total(),
                true,
            ),
        }
    }

    fn send_used(&self) {
        let (tokens, estimated) = self.used();
        self.send(UiEvent::ContextUsed { tokens, estimated });
    }

    /// Look the window up in the background; the UI gets it when it arrives.
    fn spawn_window_probe(&self) {
        let finder = self.finder.clone();
        let profile = self.client.profile.clone();
        let events = self.events.clone();
        let known = self.window_known.clone();
        tokio::spawn(async move {
            let window = finder.find(&profile).await;
            if window.tokens.is_some() {
                known.store(true, Ordering::Relaxed);
            }
            let _ = events.send(UiEvent::ContextWindow {
                model: profile.model,
                window,
            });
        });
    }

    /// The window is about to change: forget the old one and look again.
    fn reprobe_window(&self) {
        self.window_known.store(false, Ordering::Relaxed);
        self.spawn_window_probe();
    }

    pub async fn run(mut self, mut commands: UnboundedReceiver<Cmd>) {
        if let Some(event) = tracing_notice(&self.telemetry) {
            self.send(event);
        }
        self.send_used();
        self.spawn_window_probe();
        while let Some(cmd) = commands.recv().await {
            match cmd {
                Cmd::User { text, cancel } => {
                    let mut turn = self.telemetry.turn(&text);
                    let result = self.run_turn(text, &cancel, &mut turn).await;
                    self.repair_history();
                    turn.finish(outcome_of(&result));
                    match result {
                        Ok(()) => {}
                        Err(e) if e.is::<Cancelled>() => {
                            self.send(UiEvent::Info("cancelled".into()))
                        }
                        Err(e) => self.send(UiEvent::Error(format!("{e:#}"))),
                    }
                    self.send(UiEvent::TurnDone);
                    if !self.window_known.load(Ordering::Relaxed) {
                        self.spawn_window_probe();
                    }
                }
                Cmd::SetProfile(mut profile) => {
                    self.store.apply(&mut profile);
                    // Fetching the key can wait on Touch ID, so keep it off the async threads.
                    match tokio::task::spawn_blocking(move || Client::new(profile)).await {
                        Ok(Ok(client)) => {
                            self.client = client;
                            self.send_profile();
                            self.remember_model();
                            self.reprobe_window();
                        }
                        Ok(Err(e)) => self.send(UiEvent::Error(format!("{e:#}"))),
                        Err(e) => {
                            self.send(UiEvent::Error(format!("switching profile failed: {e}")))
                        }
                    }
                }
                Cmd::Login { cancel } => {
                    tokio::select! {
                        _ = self.login() => {}
                        _ = cancel.cancelled() => {
                            self.send(UiEvent::Info("sign-in cancelled".into()));
                        }
                    }
                    self.send(UiEvent::TurnDone);
                }
                Cmd::SetModel(model) => {
                    self.client.profile.model = model;
                    self.send_profile();
                    self.remember_model();
                    self.reprobe_window();
                }
                Cmd::Clear => {
                    self.messages.truncate(1);
                    self.reported = None;
                    self.send_used();
                }
                Cmd::Context => {
                    let window = self.finder.find(&self.client.profile).await;
                    if window.tokens.is_some() {
                        self.window_known.store(true, Ordering::Relaxed);
                    }
                    self.send(UiEvent::ContextWindow {
                        model: self.client.profile.model.clone(),
                        window,
                    });
                    let (used, estimated) = self.used();
                    let breakdown = estimate(&self.messages, &tools::definitions());
                    let breakdown = if estimated {
                        breakdown
                    } else {
                        breakdown.scaled_to(used)
                    };
                    self.send(UiEvent::ContextReport {
                        breakdown,
                        used,
                        estimated,
                    });
                }
            }
        }
    }

    async fn run_turn(
        &mut self,
        text: String,
        cancel: &CancellationToken,
        trace: &mut Turn,
    ) -> Result<()> {
        self.messages.push(Message::User { content: text });
        let tool_defs = tools::definitions();

        for step in 1..=MAX_STEPS {
            let generation = trace.generation(step, &self.client.profile.model, || {
                self.client.request_body(&self.messages, &tool_defs)
            });
            let turn = match self
                .client
                .stream_chat(&self.messages, &tool_defs, &self.events, cancel)
                .await
            {
                Ok(turn) => turn,
                Err(e) => {
                    // A cancelled step is dropped; the turn already says so.
                    if !e.is::<Cancelled>() {
                        generation.fail(&format!("{e:#}"));
                    }
                    return Err(e);
                }
            };
            generation.finish(&turn);
            // A count from the provider is exact; without one, the old count is stale.
            self.reported = turn
                .usage
                .as_ref()
                .map(|u| u.prompt_tokens + u.completion_tokens);
            if let Some(usage) = turn.usage {
                self.send(UiEvent::Usage(usage));
            }

            // Small models often produce broken JSON. Tell the model so it can try
            // again, and keep `{}` in the history: some servers reject the whole
            // conversation if a past call has invalid arguments.
            let parsed: Vec<Result<Value, String>> = turn
                .tool_calls
                .iter()
                .map(|call| {
                    serde_json::from_str(&call.function.arguments).map_err(|e| {
                        format!(
                            "error: the arguments are not valid JSON ({e}): {}",
                            call.function.arguments
                        )
                    })
                })
                .collect();
            let mut calls = turn.tool_calls;
            // The tool spans get the arguments as the model sent them.
            let raw_args: Vec<String> =
                calls.iter().map(|c| c.function.arguments.clone()).collect();
            for (call, args) in calls.iter_mut().zip(&parsed) {
                if args.is_err() {
                    call.function.arguments = "{}".into();
                }
            }

            if calls.is_empty() {
                trace.set_output(&turn.content);
            }
            self.messages.push(Message::Assistant {
                content: turn.content,
                tool_calls: calls.clone(),
            });
            self.send_used();
            if calls.is_empty() {
                return Ok(());
            }

            for ((call, args), raw) in calls.iter().zip(parsed).zip(&raw_args) {
                let summary = match &args {
                    Ok(args) => tools::summarize(&call.function.name, args),
                    Err(_) => "(invalid arguments)".into(),
                };
                self.send(UiEvent::ToolCall {
                    name: call.function.name.clone(),
                    summary,
                });

                let span = trace.tool(&call.function.name, raw);
                let output = match args {
                    Ok(args) => {
                        tools::execute(&call.function.name, &args, &self.events, cancel).await?
                    }
                    Err(msg) => ToolOutput::error(msg),
                };
                span.finish(&output);
                self.send(UiEvent::ToolResult {
                    text: output.text.clone(),
                    is_error: output.is_error,
                });
                self.messages.push(Message::Tool {
                    tool_call_id: call.id.clone(),
                    content: output.text,
                });
            }
        }
        Err(MaxSteps.into())
    }

    /// After a cancel or an error, every tool call in the history still needs a
    /// result, or the next request is rejected.
    fn repair_history(&mut self) {
        let Some(pos) = self.messages.iter().rposition(
            |m| matches!(m, Message::Assistant { tool_calls, .. } if !tool_calls.is_empty()),
        ) else {
            return;
        };
        let missing: Vec<String> = {
            let Message::Assistant { tool_calls, .. } = &self.messages[pos] else {
                return;
            };
            let answered: HashSet<&str> = self.messages[pos + 1..]
                .iter()
                .filter_map(|m| match m {
                    Message::Tool { tool_call_id, .. } => Some(tool_call_id.as_str()),
                    _ => None,
                })
                .collect();
            tool_calls
                .iter()
                .filter(|c| !answered.contains(c.id.as_str()))
                .map(|c| c.id.clone())
                .collect()
        };
        for id in missing {
            self.messages.push(Message::Tool {
                tool_call_id: id,
                content: "error: interrupted before this tool call finished".into(),
            });
        }
    }

    fn send(&self, event: UiEvent) {
        let _ = self.events.send(event);
    }

    /// Browser sign-in, then save the key and rebuild the client so it takes effect now.
    async fn login(&mut self) {
        let events = self.events.clone();
        let key = match oauth::login(move |s| {
            let _ = events.send(UiEvent::Info(s));
        })
        .await
        {
            Ok(key) => key,
            Err(e) => return self.send(UiEvent::Error(format!("{e:#}"))),
        };
        // Both of these shell out to `security`, so keep them off the async threads.
        let profile = self.client.profile.clone();
        let result = tokio::task::spawn_blocking(move || {
            keychain::set("openrouter", &key).context(keychain::NOT_SAVED)?;
            Client::new(profile)
        })
        .await;
        match result {
            Ok(Ok(client)) => {
                self.client = client;
                self.send(UiEvent::Info("signed in; key saved to the Keychain".into()));
                if self.client.profile.name != "openrouter" {
                    self.send(UiEvent::Info(
                        "switch with /profile openrouter to use it".into(),
                    ));
                }
                self.send_profile();
                self.reprobe_window();
            }
            Ok(Err(e)) => self.send(UiEvent::Error(format!("{e:#}"))),
            Err(e) => self.send(UiEvent::Error(format!("sign-in failed: {e}"))),
        }
    }

    /// Save the model in use as this profile's last model.
    fn remember_model(&self) {
        let profile = &self.client.profile;
        if let Err(e) = self.store.remember(&profile.name, &profile.model) {
            self.send(UiEvent::Error(format!("could not save the model: {e:#}")));
        }
    }

    fn send_profile(&self) {
        self.send(UiEvent::ProfileChanged {
            name: self.client.profile.name.clone(),
            model: self.client.profile.model.clone(),
        });
        if !self.client.signed_in() {
            self.send(not_signed_in_notice(&self.client.profile.name));
        }
    }
}

pub fn not_signed_in_notice(profile: &str) -> UiEvent {
    UiEvent::Info(format!(
        "profile {profile} is not signed in: type /login to sign in to OpenRouter"
    ))
}

fn system_prompt() -> String {
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "unknown".into());
    format!(
        "You are agentalo, a coding assistant running in a terminal on {os}.\n\
         The working directory is {cwd}.\n\
         Use the tools to look at files and run commands instead of guessing. \
         Call one tool at a time and read its result before deciding what to do next. \
         When you are done, answer briefly in plain text.",
        os = std::env::consts::OS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_turn_results_to_outcomes() {
        assert!(matches!(outcome_of(&Ok(())), Outcome::Done));
        assert!(matches!(
            outcome_of(&Err(Cancelled.into())),
            Outcome::Cancelled
        ));
        assert!(matches!(
            outcome_of(&Err(MaxSteps.into())),
            Outcome::MaxSteps(MAX_STEPS)
        ));
        assert!(matches!(
            outcome_of(&Err(anyhow::anyhow!("boom"))),
            Outcome::Error(m) if m == "boom"
        ));
    }

    #[test]
    fn tracing_notice_by_state() {
        assert!(tracing_notice(&Telemetry::disabled()).is_none());

        let with_host = |host: &'static str| {
            Telemetry::init_from(move |k: &str| match k {
                "LANGFUSE_PUBLIC_KEY" | "LANGFUSE_SECRET_KEY" => Some("x".to_string()),
                "LANGFUSE_HOST" => Some(host.to_string()),
                _ => None,
            })
        };
        assert!(matches!(
            tracing_notice(&with_host("https://h")),
            Some(UiEvent::Info(m)) if m == "tracing to https://h"
        ));
        assert!(matches!(
            tracing_notice(&with_host("ftp://h")),
            Some(UiEvent::Error(m)) if m.starts_with("tracing: LANGFUSE_BASE_URL must start with")
        ));
    }

    fn agent() -> Agent {
        let profile = Profile {
            name: "t".into(),
            base_url: "http://localhost:1/v1".into(),
            model: "m".into(),
            api_key_cmd: None,
            api_key_env: None,
            api_key_keychain: None,
            context_window: None,
        };
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        Agent::new(
            Client::new(profile).unwrap(),
            tx,
            Telemetry::disabled(),
            Store::at(std::env::temp_dir().join("agentalo-agent-test-state.toml")),
        )
    }

    #[test]
    fn used_falls_back_to_estimate_without_usage() {
        let mut a = agent();
        a.messages.push(Message::User {
            content: "hello there".into(),
        });
        let expected = estimate(&a.messages, &tools::definitions()).total();
        assert_eq!(a.used(), (expected, true));
        a.reported = Some(500);
        assert_eq!(a.used(), (500, false));
    }
}
