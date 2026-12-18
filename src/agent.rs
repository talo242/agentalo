//! The agent loop. Runs as its own task: it receives commands from the UI and
//! sends back events. One user message becomes a "turn": call the model, run the
//! tools it asks for, send the results back, and repeat until it stops calling tools.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::Value;
use tokio::sync::{
    mpsc::{UnboundedReceiver, UnboundedSender},
    oneshot,
};
use tokio_util::sync::CancellationToken;

use crate::config::Profile;
use crate::context::{Breakdown, Window, WindowFinder, estimate};
use crate::instructions::{self, Instructions};
use crate::llm::{Cancelled, Client, Message, Usage};
use crate::policy::Policy;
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

/// What a window belongs to: base URL and model.
type ProbeKey = (String, String);

fn probe_key(profile: &Profile) -> ProbeKey {
    (profile.base_url.clone(), profile.model.clone())
}

/// Probe again after a turn unless the window is known for this very profile and model.
fn needs_probe(known: &Option<ProbeKey>, profile: &Profile) -> bool {
    known.as_ref() != Some(&probe_key(profile))
}

/// Tokens the conversation takes, and whether that is only an estimate.
///
/// The provider's prompt count plus an estimate of what was appended since that
/// request, but never less than an estimate of the whole history: servers like
/// Ollama silently truncate an overflowing prompt and report the smaller count.
/// Completion tokens are left out, since reasoning is not sent back.
fn used_tokens(
    reported: Option<(u64, usize)>,
    messages: &[Message],
    tool_defs: &Value,
) -> (u64, bool) {
    let whole = estimate(messages, tool_defs).total();
    let Some((prompt, sent)) = reported else {
        return (whole, true);
    };
    let appended = estimate(&messages[sent.min(messages.len())..], tool_defs);
    // The estimate counts the tool definitions too, which the prompt already has.
    let from_report = prompt + appended.total() - appended.tools;
    if from_report >= whole {
        (from_report, false)
    } else {
        (whole, true)
    }
}

/// The window key to remember after a lookup: only a window that was found.
fn known_after(profile: &Profile, window: &Window) -> Option<ProbeKey> {
    window.tokens.is_some().then(|| probe_key(profile))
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
        /// What the model says it does. A claim, not something agentalo checked.
        purpose: Option<String>,
        /// Why the policy didn't just run it.
        reason: String,
        /// When agentalo stops waiting for the answer, if ever.
        expires: Option<Instant>,
        reply: oneshot::Sender<bool>,
    },
    /// Nobody answered the pending approval in time.
    ApprovalExpired,
    Usage(Usage),
    /// The window found for `model` under `profile`; stale ones are ignored by the UI.
    ContextWindow {
        profile: String,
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
    /// The last step's `prompt_tokens` and how many messages that request carried;
    /// `None` when that step reported no usage or after `/clear`.
    reported: Option<(u64, usize)>,
    /// The (base URL, model) a probe found a window for. A probe records the key it
    /// started with, so a late one never vouches for a model switched to since.
    window_known: Arc<Mutex<Option<ProbeKey>>>,
    /// Where agentalo was started; AGENTS.md files are looked up from here.
    cwd: PathBuf,
    policy: Policy,
    instructions: Instructions,
}

impl Agent {
    pub fn new(
        client: Client,
        events: UnboundedSender<UiEvent>,
        telemetry: Telemetry,
        store: Store,
        cwd: PathBuf,
        policy: Policy,
    ) -> Self {
        let mut agent = Self {
            client,
            messages: Vec::new(),
            events,
            telemetry,
            store,
            finder: WindowFinder::new(),
            reported: None,
            window_known: Arc::default(),
            cwd,
            policy,
            instructions: Instructions::default(),
        };
        agent.reset();
        agent
    }

    /// Start a new conversation, reading the AGENTS.md files again.
    fn reset(&mut self) {
        self.instructions = instructions::load(&self.cwd);
        self.messages = vec![Message::System {
            content: system_prompt(&self.cwd, &self.instructions),
        }];
        self.reported = None;
    }

    /// Tell the user which AGENTS.md files were loaded, and which could not be.
    fn send_instructions(&self) {
        if let Some(notice) = self.instructions.notice() {
            self.send(UiEvent::Info(notice));
        }
        for problem in &self.instructions.problems {
            self.send(UiEvent::Error(problem.clone()));
        }
    }

    fn used(&self) -> (u64, bool) {
        used_tokens(self.reported, &self.messages, &tools::definitions())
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
        let key = probe_key(&profile);
        tokio::spawn(async move {
            let window = finder.find(&profile).await;
            if window.tokens.is_some() {
                *known.lock().unwrap() = Some(key);
            }
            let _ = events.send(UiEvent::ContextWindow {
                profile: profile.name,
                model: profile.model,
                window,
            });
        });
    }

    /// The window is about to change: forget the old one and look again.
    fn reprobe_window(&self) {
        *self.window_known.lock().unwrap() = None;
        self.spawn_window_probe();
    }

    pub async fn run(mut self, mut commands: UnboundedReceiver<Cmd>) {
        if let Some(event) = tracing_notice(&self.telemetry) {
            self.send(event);
        }
        self.send_instructions();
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
                    if needs_probe(&self.window_known.lock().unwrap(), &self.client.profile) {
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
                        Ok(Err(e)) => {
                            self.send(UiEvent::Error(format!("{e:#}")));
                            self.reprobe_window();
                        }
                        Err(e) => {
                            self.send(UiEvent::Error(format!("switching profile failed: {e}")));
                            self.reprobe_window();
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
                    self.reset();
                    self.send_instructions();
                    self.send_used();
                }
                Cmd::Context => {
                    let window = self.finder.find(&self.client.profile).await;
                    *self.window_known.lock().unwrap() = known_after(&self.client.profile, &window);
                    self.send(UiEvent::ContextWindow {
                        profile: self.client.profile.name.clone(),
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
            let sent = self.messages.len();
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
            // Without a count from the provider, the old one is stale.
            self.reported = turn.usage.as_ref().map(|u| (u.prompt_tokens, sent));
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
                        tools::execute(
                            &call.function.name,
                            &args,
                            &self.policy,
                            &self.events,
                            cancel,
                        )
                        .await?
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

fn system_prompt(cwd: &Path, instructions: &Instructions) -> String {
    let mut prompt = format!(
        "You are agentalo, a coding assistant running in a terminal on {os}.\n\
         The working directory is {cwd}.\n\
         Use the tools to look at files and run commands instead of guessing. \
         Call one tool at a time and read its result before deciding what to do next. \
         When you are done, answer briefly in plain text.",
        os = std::env::consts::OS,
        cwd = cwd.display(),
    );
    if let Some(section) = instructions.prompt() {
        prompt += "\n\n";
        prompt += &section;
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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

    fn profile_for(model: &str) -> Profile {
        Profile {
            name: "t".into(),
            base_url: "http://localhost:1/v1".into(),
            model: model.into(),
            api_key_cmd: None,
            api_key_env: None,
            api_key_keychain: None,
            context_window: None,
        }
    }

    #[test]
    fn stale_probe_does_not_stop_the_retry_for_the_new_model() {
        let (a, b) = (profile_for("a"), profile_for("b"));
        assert!(needs_probe(&None, &a));
        // /model b, then a's probe (started earlier) finishes and records its own key.
        let known = Some(probe_key(&a));
        assert!(needs_probe(&known, &b));
        assert!(!needs_probe(&known, &a));
        assert!(!needs_probe(&Some(probe_key(&b)), &b));
    }

    fn agent_in(cwd: &Path) -> (Agent, UnboundedReceiver<UiEvent>) {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let agent = Agent::new(
            Client::new(profile_for("m")).unwrap(),
            tx,
            Telemetry::disabled(),
            Store::at(std::env::temp_dir().join("agentalo-agent-test-state.toml")),
            cwd.to_owned(),
            Policy::new(cwd, Default::default()).unwrap(),
        );
        (agent, rx)
    }

    fn agent() -> Agent {
        agent_in(&repo("plain")).0
    }

    /// A fresh, empty repo.
    fn repo(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agentalo-agent-{test}-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        dir
    }

    /// The only message, which must be the system prompt.
    fn only_system(a: &Agent) -> &str {
        match a.messages.as_slice() {
            [Message::System { content }] => content,
            _ => panic!("expected exactly one system message"),
        }
    }

    #[test]
    fn system_prompt_includes_agents_md() {
        let dir = repo("include");
        std::fs::write(dir.join("AGENTS.md"), "use tabs").unwrap();
        let (a, _rx) = agent_in(&dir);
        assert!(only_system(&a).starts_with("You are agentalo"));
        assert!(only_system(&a).ends_with("use tabs"));
    }

    #[test]
    fn system_prompt_is_unchanged_without_agents_md() {
        assert!(only_system(&agent()).ends_with("answer briefly in plain text."));
    }

    #[test]
    fn reset_reloads_agents_md() {
        let dir = repo("reload");
        let file = dir.join("AGENTS.md");
        std::fs::write(&file, "old-rule").unwrap();
        let (mut a, mut rx) = agent_in(&dir);
        a.messages.push(msg("user", 4));
        a.reported = Some((9999, 2));

        std::fs::write(&file, "new-rule").unwrap();
        a.reset();
        assert!(only_system(&a).contains("new-rule"));
        assert!(!only_system(&a).contains("old-rule"));
        assert!(a.used().1);

        std::fs::remove_file(&file).unwrap();
        a.reset();
        assert!(!only_system(&a).contains("new-rule"));
        a.send_instructions();
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn reports_loaded_files_and_problems() {
        let dir = repo("report");
        std::fs::write(dir.join("AGENTS.md"), "use tabs").unwrap();
        std::fs::create_dir_all(dir.join("a/AGENTS.md")).unwrap();
        let (a, mut rx) = agent_in(&dir.join("a"));
        a.send_instructions();
        assert!(matches!(
            rx.try_recv(),
            Ok(UiEvent::Info(m)) if m.starts_with("loaded AGENTS.md (")
        ));
        assert!(matches!(
            rx.try_recv(),
            Ok(UiEvent::Error(m)) if m.contains("could not read")
        ));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn clear_command_resets_and_reloads_agents_md() {
        let dir = repo("run");
        let file = dir.join("AGENTS.md");
        std::fs::write(&file, "use tabs").unwrap();
        let (mut a, mut rx) = agent_in(&dir);
        a.messages.push(msg("user", 4));
        a.reported = Some((9999, 2));
        std::fs::write(&file, "x".repeat(40)).unwrap();

        let (tx, commands) = tokio::sync::mpsc::unbounded_channel();
        tx.send(Cmd::Clear).unwrap();
        drop(tx);
        a.run(commands).await;

        let (mut loaded, mut used) = (Vec::new(), Vec::new());
        while let Ok(event) = rx.try_recv() {
            match event {
                UiEvent::Info(m) if m.starts_with("loaded ") => loaded.push(m),
                UiEvent::ContextUsed { tokens, estimated } => used.push((tokens, estimated)),
                _ => {}
            }
        }
        assert_eq!(
            loaded,
            [
                "loaded AGENTS.md (~2 tokens)",
                "loaded AGENTS.md (~10 tokens)"
            ]
        );
        assert_eq!(used.len(), 2);
        assert_eq!(used[0], (9999, false));
        assert!(used[1].0 < 9999 && used[1].1);
    }

    fn msg(role: &str, chars: usize) -> Message {
        let content = "x".repeat(chars);
        match role {
            "user" => Message::User { content },
            _ => Message::Assistant {
                content,
                tool_calls: vec![],
            },
        }
    }

    #[test]
    fn used_falls_back_to_estimate_without_usage() {
        let mut a = agent();
        a.messages.push(msg("user", 11));
        let expected = estimate(&a.messages, &tools::definitions()).total();
        assert_eq!(a.used(), (expected, true));
    }

    #[test]
    fn used_ignores_reasoning_tokens() {
        // 364 prompt tokens reported; the 2,020 completion tokens are not kept.
        let defs = json!([]);
        let mut messages = vec![Message::System {
            content: "x".repeat(40),
        }];
        messages.push(msg("user", 40));
        let sent = messages.len();
        messages.push(msg("assistant", 10));
        // The whole-history estimate is far below the report here.
        let (used, estimated) = used_tokens(Some((364, sent)), &messages, &defs);
        assert_eq!((used, estimated), (364 + 3, false));
    }

    #[test]
    fn used_is_the_estimate_when_the_server_truncated() {
        let defs = json!([]);
        let messages = vec![msg("user", 26_800), msg("assistant", 4)];
        let whole = estimate(&messages, &defs).total();
        assert!(whole > 6_000);
        let (used, estimated) = used_tokens(Some((2050, 1)), &messages, &defs);
        assert_eq!((used, estimated), (whole, true));
    }

    #[test]
    fn known_window_key_is_cleared_when_nothing_is_found() {
        let p = profile_for("m");
        let found = Window {
            tokens: Some(4096),
            source: crate::context::WindowSource::Ollama,
        };
        let none = Window {
            tokens: None,
            source: crate::context::WindowSource::Unknown,
        };
        assert!(!needs_probe(&known_after(&p, &found), &p));
        assert!(needs_probe(&known_after(&p, &none), &p));
    }
}
