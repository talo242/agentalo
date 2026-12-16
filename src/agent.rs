//! The agent loop. Runs as its own task: it receives commands from the UI and
//! sends back events. One user message becomes a "turn": call the model, run the
//! tools it asks for, send the results back, and repeat until it stops calling tools.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result};
use serde_json::Value;
use tokio::sync::{
    mpsc::{UnboundedReceiver, UnboundedSender},
    oneshot,
};
use tokio_util::sync::CancellationToken;

use crate::config::{Config, Profile, RouterConfig};
use crate::llm::{Cancelled, Client, Message, Unreachable, Usage};
use crate::router::{self, Decider};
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

/// The target to retry on, if the first step failed because the target was unreachable.
fn retry_target(
    route_target: &str,
    fallback: &str,
    step: usize,
    err: &anyhow::Error,
) -> Option<String> {
    (step == 1 && err.is::<Unreachable>() && route_target != fallback).then(|| fallback.to_string())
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
    SetRouting(bool),
    Clear,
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
    ProfileChanged {
        name: String,
        model: String,
    },
    /// Where Jev sent this turn. `line` is for the transcript.
    Routed {
        target: String,
        model: String,
        line: String,
    },
    RoutingChanged(bool),
    Info(String),
    Error(String),
    TurnDone,
}

/// Everything the agent needs to route turns.
struct RouterState {
    config: RouterConfig,
    /// The profile used to call the decisions API.
    router_profile: Profile,
    /// One per target, with the target's model.
    profiles: BTreeMap<String, Profile>,
    enabled: bool,
    /// `None` until the first routed turn; then the decider, or `None` without a key.
    decider: Option<Option<Decider>>,
    clients: HashMap<String, Arc<Client>>,
}

pub struct Agent {
    client: Arc<Client>,
    router: Option<RouterState>,
    messages: Vec<Message>,
    events: UnboundedSender<UiEvent>,
    telemetry: Telemetry,
    store: Store,
}

impl Agent {
    pub fn new(
        client: Client,
        events: UnboundedSender<UiEvent>,
        telemetry: Telemetry,
        store: Store,
    ) -> Self {
        Self {
            client: Arc::new(client),
            router: None,
            messages: vec![Message::System {
                content: system_prompt(),
            }],
            events,
            telemetry,
            store,
        }
    }

    /// Turn on per-turn routing. Without a usable config, routing stays off.
    pub fn with_router(mut self, config: &Config) -> Self {
        let Some(router) = &config.router else {
            return self;
        };
        let built = (|| -> Result<RouterState> {
            let mut profiles = BTreeMap::new();
            for name in router.targets.keys() {
                profiles.insert(name.clone(), config.target_profile(name)?);
            }
            Ok(RouterState {
                config: router.clone(),
                router_profile: config.profile(&router.profile)?,
                profiles,
                enabled: true,
                decider: None,
                clients: HashMap::new(),
            })
        })();
        self.router = built.ok();
        self
    }

    fn routing_enabled(&self) -> bool {
        self.router.as_ref().is_some_and(|r| r.enabled)
    }

    /// Stop routing because the user picked a model.
    fn pin_routing(&mut self) {
        if let Some(r) = self.router.as_mut().filter(|r| r.enabled) {
            r.enabled = false;
            let model = self.client.profile.model.clone();
            self.send(UiEvent::RoutingChanged(false));
            self.send(UiEvent::Info(format!(
                "routing off (pinned to {model}); /route on to resume"
            )));
        }
    }

    pub async fn run(mut self, mut commands: UnboundedReceiver<Cmd>) {
        if let Some(event) = tracing_notice(&self.telemetry) {
            self.send(event);
        }
        if self.router.is_some() {
            self.send(UiEvent::RoutingChanged(self.routing_enabled()));
        }
        while let Some(cmd) = commands.recv().await {
            match cmd {
                Cmd::User { text, cancel } => self.user_turn(text, cancel).await,
                Cmd::SetProfile(mut profile) => {
                    self.store.apply(&mut profile);
                    // Fetching the key can wait on Touch ID, so keep it off the async threads.
                    match tokio::task::spawn_blocking(move || Client::new(profile)).await {
                        Ok(Ok(client)) => {
                            self.client = Arc::new(client);
                            self.pin_routing();
                            self.send_profile();
                            self.remember_model();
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
                    Arc::make_mut(&mut self.client).profile.model = model;
                    self.pin_routing();
                    self.send_profile();
                    self.remember_model();
                }
                Cmd::SetRouting(on) => match self.router.as_mut() {
                    None => self.send(UiEvent::Error(
                        "no [router] in the config (see README)".into(),
                    )),
                    Some(r) => {
                        r.enabled = on;
                        self.send(UiEvent::RoutingChanged(on));
                    }
                },
                Cmd::Clear => self.messages.truncate(1),
            }
        }
    }

    /// `Cmd::User`: one turn, ending with `TurnDone`.
    async fn user_turn(&mut self, text: String, cancel: CancellationToken) {
        let mut turn = self.telemetry.turn(&text);
        let result = self.handle_user(text, &cancel, &mut turn).await;
        self.repair_history();
        turn.finish(outcome_of(&result));
        match result {
            Ok(()) => {}
            Err(e) if e.is::<Cancelled>() => self.send(UiEvent::Info("cancelled".into())),
            Err(e) => self.send(UiEvent::Error(format!("{e:#}"))),
        }
        self.send(UiEvent::TurnDone);
    }

    /// The client for a target, built on first use.
    async fn target_client(&mut self, target: &str) -> Result<Arc<Client>> {
        let router = self.router.as_mut().context("routing is not set up")?;
        if let Some(client) = router.clients.get(target) {
            return Ok(client.clone());
        }
        let profile = router
            .profiles
            .get(target)
            .with_context(|| format!("unknown router target '{target}'"))?
            .clone();
        // Fetching the key can wait on Touch ID, so keep it off the async threads.
        let client = tokio::task::spawn_blocking(move || Client::new(profile))
            .await
            .context("building the client failed")??;
        let client = Arc::new(client);
        router.clients.insert(target.to_string(), client.clone());
        Ok(client)
    }

    /// Asks Jev where the turn goes. Builds the decider on first use. The new
    /// message is already last in the history, so Jev gets it only once.
    async fn route_turn(
        &mut self,
        text: &str,
        cancel: &CancellationToken,
        trace: &Turn,
    ) -> Result<router::Route> {
        // Why there is no decider this turn, when the key lookup failed.
        let mut lookup_error = None;
        if self.router.as_ref().is_some_and(|r| r.decider.is_none()) {
            let profile = self.router.as_ref().map(|r| r.router_profile.clone());
            let profile = profile.context("routing is not set up")?;
            let base_url = profile.base_url.clone();
            let key = tokio::task::spawn_blocking(move || profile.api_key()).await;
            // A failed lookup is not kept, so the next turn tries again.
            let decider = match key {
                Ok(Ok(Some(key))) => Some(Some(Decider::new(&base_url, Some(key)))),
                Ok(Ok(None)) => Some(None),
                Ok(Err(e)) => {
                    lookup_error = Some(format!("{e:#}"));
                    None
                }
                Err(e) => {
                    lookup_error = Some(format!("reading the router key failed: {e}"));
                    None
                }
            };
            if let Some(r) = self.router.as_mut() {
                r.decider = decider;
            }
        }
        let router = self.router.as_ref().context("routing is not set up")?;
        let decider = match (lookup_error, router.decider.as_ref()) {
            (Some(reason), _) => Err(router::excerpt(&reason, router::REASON_EXCERPT)),
            (None, Some(Some(decider))) => Ok(decider),
            (None, _) => Err("no key for router profile".to_string()),
        };
        let history = self
            .messages
            .get(1..self.messages.len() - 1)
            .unwrap_or_default();
        let span = trace.route();
        let route = router::route(&router.config, decider, history, text, cancel).await?;
        span.finish(&route);
        Ok(route)
    }

    /// One user message: pick the model, then run the turn on it.
    async fn handle_user(
        &mut self,
        text: String,
        cancel: &CancellationToken,
        trace: &mut Turn,
    ) -> Result<()> {
        let mut client = self.client.clone();
        // In the history before routing, so a cancel while Jev decides keeps it.
        self.messages.push(Message::User {
            content: text.clone(),
        });
        // The routed target and the fallback, when routing picked one.
        let mut routed: Option<(String, String)> = None;
        let mut build_error = None;
        if self.routing_enabled() {
            let route = self.route_turn(&text, cancel, trace).await?;
            self.send(UiEvent::Routed {
                target: route.target.clone(),
                model: route.model.clone(),
                line: route.describe(),
            });
            if let Some(cost) = route.cost {
                self.send(UiEvent::Usage(Usage {
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cost: Some(cost),
                }));
            }
            let fallback = self
                .router
                .as_ref()
                .map(|r| r.config.fallback.clone())
                .unwrap_or_default();
            match self.target_client(&route.target).await {
                Ok(c) => client = c,
                Err(e) => build_error = Some(e),
            }
            routed = Some((route.target, fallback));
        }

        let mut tried_fallback = false;
        if let Some(e) = build_error {
            let (target, fallback) = routed.as_ref().context("routing is not set up")?;
            if target == fallback {
                return Err(e);
            }
            self.send(UiEvent::Info(format!(
                "{target} unreachable ({e:#}); retrying on {fallback}"
            )));
            client = self.target_client(fallback).await?;
            self.send_retry_route(target, fallback, &client);
            tried_fallback = true;
        }

        let mut step = 0;
        let result = self.run_steps(&client, cancel, trace, &mut step).await;
        let (Err(e), Some((target, fallback)), false) = (&result, &routed, tried_fallback) else {
            return result;
        };
        let Some(fallback) = retry_target(target, fallback, step, e) else {
            return result;
        };
        self.send(UiEvent::Info(format!(
            "{target} unreachable ({e:#}); retrying on {fallback}"
        )));
        let client = self.target_client(&fallback).await?;
        self.send_retry_route(target, &fallback, &client);
        self.run_steps(&client, cancel, trace, &mut 0).await
    }

    /// Tells the UI the turn moved to the fallback.
    fn send_retry_route(&self, target: &str, fallback: &str, client: &Client) {
        let model = client.profile.model.clone();
        self.send(UiEvent::Routed {
            target: fallback.to_string(),
            line: format!("→ {fallback} · {model}   (retry: {target} unreachable)"),
            model,
        });
    }

    /// Model calls and tool runs until the model answers. `step` is the step in progress.
    async fn run_steps(
        &mut self,
        client: &Arc<Client>,
        cancel: &CancellationToken,
        trace: &mut Turn,
        reached: &mut usize,
    ) -> Result<()> {
        let tool_defs = tools::definitions();

        for step in 1..=MAX_STEPS {
            *reached = step;
            let generation = trace.generation(step, &client.profile.model, || {
                client.request_body(&self.messages, &tool_defs)
            });
            let turn = match client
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
                self.client = Arc::new(client);
                // Cached clients and the decider hold the old key.
                if let Some(r) = self.router.as_mut() {
                    r.clients.clear();
                    r.decider = None;
                }
                self.send(UiEvent::Info("signed in; key saved to the Keychain".into()));
                if self.client.profile.name != "openrouter" {
                    self.send(UiEvent::Info(
                        "switch with /profile openrouter to use it".into(),
                    ));
                }
                self.send_profile();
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
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;

    /// Answers one HTTP request with `response`, once the whole request is read.
    async fn serve_once(response: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut data = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                data.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&data).to_string();
                let Some(at) = text.find("\r\n\r\n") else {
                    if n == 0 {
                        break;
                    }
                    continue;
                };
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
            }
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        });
        url
    }

    fn json_response(body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// An agent routing between `local` and `cloud`, asking Jev at `decisions_url`.
    fn routed_agent(
        local_url: &str,
        cloud_url: &str,
        decisions_url: &str,
        router_key: &str,
    ) -> (Agent, mpsc::UnboundedReceiver<UiEvent>) {
        let config = Config::load_from_str(&format!(
            r#"
[profiles.local]
base_url = "{local_url}"
model = "m"

[profiles.cloud]
base_url = "{cloud_url}"
model = "m"

[profiles.jev]
base_url = "{decisions_url}"
model = "m"
{router_key}

[router]
profile = "jev"

[router.targets.local]
profile = "local"
model = "small"
description = "d"

[router.targets.cloud]
profile = "cloud"
model = "big"
description = "d"
"#
        ))
        .unwrap();
        let (tx, rx) = mpsc::unbounded_channel();
        let client = Client::new(config.profile("cloud").unwrap()).unwrap();
        let agent = Agent::new(
            client,
            tx,
            Telemetry::disabled(),
            Store::at("/nonexistent/agentalo-test-state.json"),
        )
        .with_router(&config);
        assert!(agent.routing_enabled());
        (agent, rx)
    }

    fn user_messages(agent: &Agent, text: &str) -> usize {
        agent
            .messages
            .iter()
            .filter(|m| matches!(m, Message::User { content } if content == text))
            .count()
    }

    fn drain(rx: &mut mpsc::UnboundedReceiver<UiEvent>) -> Vec<UiEvent> {
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        events
    }

    #[tokio::test]
    async fn unreachable_local_retries_on_cloud() {
        let decisions = serve_once(json_response(
            r#"{"answers":{"local_ok":{"type":"noul","noul":0.9}}}"#,
        ))
        .await;
        let chunk = r#"{"choices":[{"delta":{"content":"hi there"}}]}"#;
        let cloud = serve_once(format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {chunk}\n\ndata: [DONE]\n\n"
        ))
        .await;
        let (mut agent, mut rx) = routed_agent(
            "http://127.0.0.1:1/v1",
            &cloud,
            &decisions,
            r#"api_key_env = "PATH""#,
        );

        agent
            .user_turn("hello".into(), CancellationToken::new())
            .await;

        let steps: Vec<String> = drain(&mut rx)
            .into_iter()
            .filter_map(|e| match e {
                UiEvent::Routed { target, line, .. } => Some(format!("routed {target}: {line}")),
                UiEvent::Info(text) => Some(format!("info {text}")),
                UiEvent::Error(text) => Some(format!("error {text}")),
                UiEvent::AssistantDelta(text) => Some(format!("delta {text}")),
                UiEvent::TurnDone => Some("done".into()),
                _ => None,
            })
            .collect();
        assert_eq!(steps.len(), 5, "{steps:#?}");
        assert!(
            steps[0].starts_with("routed local: → local · small"),
            "{steps:#?}"
        );
        assert!(steps[1].starts_with("info local unreachable"), "{steps:#?}");
        assert!(steps[1].ends_with("retrying on cloud"), "{steps:#?}");
        assert_eq!(
            steps[2],
            "routed cloud: → cloud · big   (retry: local unreachable)"
        );
        assert_eq!(steps[3], "delta hi there");
        assert_eq!(steps[4], "done");
        assert_eq!(user_messages(&agent, "hello"), 1);
    }

    #[tokio::test]
    async fn cancel_while_routing_keeps_the_message() {
        let (mut agent, mut rx) = routed_agent(
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
            r#"api_key_env = "PATH""#,
        );
        let cancel = CancellationToken::new();
        cancel.cancel();

        agent.user_turn("hello".into(), cancel).await;

        assert_eq!(user_messages(&agent, "hello"), 1);
        let events = drain(&mut rx);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, UiEvent::Info(t) if t == "cancelled"))
        );
    }

    #[tokio::test]
    async fn failed_key_lookup_is_not_kept() {
        let (mut agent, _rx) = routed_agent(
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
            r#"api_key_cmd = "echo locked >&2; exit 1""#,
        );
        agent.messages.push(Message::User {
            content: "hi".into(),
        });
        let trace = Telemetry::disabled().turn("hi");
        for _ in 0..2 {
            let route = agent
                .route_turn("hi", &CancellationToken::new(), &trace)
                .await
                .unwrap();
            assert_eq!(route.target, "cloud");
            let reason = route.fallback_reason.unwrap();
            assert!(reason.contains("locked"), "{reason}");
            assert!(agent.router.as_ref().unwrap().decider.is_none());
        }
    }

    #[tokio::test]
    async fn router_profile_without_key_is_kept() {
        let (mut agent, _rx) = routed_agent(
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
            "",
        );
        agent.messages.push(Message::User {
            content: "hi".into(),
        });
        let trace = Telemetry::disabled().turn("hi");
        let route = agent
            .route_turn("hi", &CancellationToken::new(), &trace)
            .await
            .unwrap();
        assert_eq!(
            route.fallback_reason.as_deref(),
            Some("no key for router profile")
        );
        assert!(matches!(agent.router.as_ref().unwrap().decider, Some(None)));
    }

    #[test]
    fn retries_only_an_unreachable_first_step_off_the_fallback() {
        let down: anyhow::Error = Unreachable {
            url: "u".into(),
            reason: "r".into(),
        }
        .into();
        assert_eq!(
            retry_target("local", "cloud", 1, &down).as_deref(),
            Some("cloud")
        );
        assert_eq!(retry_target("local", "cloud", 2, &down), None);
        assert_eq!(retry_target("cloud", "cloud", 1, &down), None);
        assert_eq!(
            retry_target("local", "cloud", 1, &anyhow::anyhow!("boom")),
            None
        );
    }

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
}
