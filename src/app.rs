//! The TUI: a scrolling transcript, an input box and a status line.

use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{Event, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use futures::StreamExt;
use ratatui::{
    DefaultTerminal, Frame,
    layout::{Constraint, Layout, Position},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Paragraph, Wrap},
};
use tokio::sync::{
    mpsc::{UnboundedReceiver, UnboundedSender},
    oneshot,
};
use tokio_util::sync::CancellationToken;

use crate::agent::{Cmd, UiEvent};
use crate::config::{Config, Profile};
use crate::context::{Breakdown, Level, Window, div_round, format_count, gauge, thousands};
use crate::state::Store;

const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
/// How many lines of each tool result the transcript shows.
const RESULT_PREVIEW_LINES: usize = 6;

const HELP: &str = "\
/model <name>     switch model in the current profile
/profile <name>   switch profile (no name: list them)
/login            sign in to OpenRouter (saves key to Keychain)
/clear            start a new conversation
/context          show how full the context window is
/quit             exit
Enter send · Esc cancel · PgUp/PgDn/↑/↓ scroll · End jump to bottom · Ctrl-U clear input · Ctrl-C cancel or quit";

enum Entry {
    User(String),
    Assistant(String),
    Reasoning(String),
    ToolCall { name: String, summary: String },
    ToolResult { text: String, is_error: bool },
    Info(String),
    Error(String),
}

/// After a prompt expires, how long the next one ignores `y`: it may have been
/// meant for the one that just went away.
const LATE_ANSWER: Duration = Duration::from_secs(1);

/// A command waiting for the user's yes or no.
struct Pending {
    reply: oneshot::Sender<bool>,
    expires: Option<Instant>,
}

impl Pending {
    fn title(&self) -> String {
        let left = self.expires.map(|at| {
            let secs = at.saturating_duration_since(Instant::now()).as_secs();
            format!("· {}:{:02} left ", secs / 60, secs % 60)
        });
        format!(
            " Run this command? y = yes · n = no {}",
            left.unwrap_or_default()
        )
    }
}

pub struct App {
    config: Config,
    /// Remembered models, shown by `/profile`.
    store: Store,
    commands: UnboundedSender<Cmd>,
    entries: Vec<Entry>,
    input: String,
    busy: bool,
    cancel: Option<CancellationToken>,
    approval: Option<Pending>,
    /// When the last approval expired unanswered.
    expired_at: Option<Instant>,
    profile: String,
    model: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    cost: Option<f64>,
    /// The context window of the current model, once known.
    window: Option<Window>,
    /// Tokens the conversation takes, and whether that is only an estimate.
    context_used: (u64, bool),
    /// The 80% notice shows once per conversation.
    warned: bool,
    /// Lines scrolled up from the bottom of the transcript.
    scroll: usize,
    spinner: usize,
    quit: bool,
}

impl App {
    pub fn new(
        config: Config,
        profile: &Profile,
        commands: UnboundedSender<Cmd>,
        store: Store,
    ) -> Self {
        let mut app = Self {
            config,
            store,
            commands,
            entries: Vec::new(),
            input: String::new(),
            busy: false,
            cancel: None,
            approval: None,
            expired_at: None,
            profile: profile.name.clone(),
            model: profile.model.clone(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cost: None,
            window: None,
            context_used: (0, true),
            warned: false,
            scroll: 0,
            spinner: 0,
            quit: false,
        };
        app.info(format!(
            "agentalo · profile {} · model {} · /help for commands",
            app.profile, app.model
        ));
        app
    }

    fn info(&mut self, text: impl Into<String>) {
        self.entries.push(Entry::Info(text.into()));
    }

    fn error(&mut self, text: impl Into<String>) {
        self.entries.push(Entry::Error(text.into()));
    }

    fn on_key(&mut self, key: KeyEvent) {
        if key.kind != KeyEventKind::Press {
            return;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && key.code == KeyCode::Char('c') {
            if self.busy {
                self.cancel_turn();
            } else {
                self.quit = true;
            }
            return;
        }

        if let Some(pending) = self.approval.take() {
            let late = self.expired_at.is_some_and(|at| at.elapsed() < LATE_ANSWER);
            match key.code {
                KeyCode::Char('y' | 'Y') if !late => {
                    let _ = pending.reply.send(true);
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    let _ = pending.reply.send(false);
                }
                _ => self.approval = Some(pending),
            }
            return;
        }

        match key.code {
            KeyCode::Esc if self.busy => self.cancel_turn(),
            KeyCode::Enter => {
                if !self.busy {
                    self.submit();
                }
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char('d') if ctrl && self.input.is_empty() => self.quit = true,
            KeyCode::Char('u') if ctrl => self.input.clear(),
            KeyCode::Char(c) if !ctrl => self.input.push(c),
            KeyCode::PageUp => self.scroll += 10,
            KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(10),
            KeyCode::Up => self.scroll += 1,
            KeyCode::Down => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::End => self.scroll = 0,
            _ => {}
        }
    }

    fn cancel_turn(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.cancel();
        }
        self.approval = None;
    }

    fn submit(&mut self) {
        let text = std::mem::take(&mut self.input);
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        if let Some(command) = text.strip_prefix('/') {
            self.command(command);
            return;
        }
        self.entries.push(Entry::User(text.to_owned()));
        let cancel = CancellationToken::new();
        self.cancel = Some(cancel.clone());
        self.busy = true;
        self.scroll = 0;
        let _ = self.commands.send(Cmd::User {
            text: text.to_owned(),
            cancel,
        });
    }

    fn command(&mut self, line: &str) {
        let (name, arg) = match line.split_once(char::is_whitespace) {
            Some((name, arg)) => (name, arg.trim()),
            None => (line, ""),
        };
        match name {
            "quit" | "exit" | "q" => self.quit = true,
            "help" => self.info(HELP),
            "login" => {
                let cancel = CancellationToken::new();
                self.cancel = Some(cancel.clone());
                self.busy = true;
                let _ = self.commands.send(Cmd::Login { cancel });
            }
            "clear" => {
                self.entries.clear();
                self.warned = false;
                let _ = self.commands.send(Cmd::Clear);
                self.info("new conversation");
            }
            "model" if arg.is_empty() => self.info(format!("model: {}", self.model)),
            "context" => {
                let _ = self.commands.send(Cmd::Context);
            }
            "model" => {
                self.window = None;
                let _ = self.commands.send(Cmd::SetModel(arg.to_owned()));
            }
            "profile" if arg.is_empty() => {
                let list: Vec<String> = self
                    .config
                    .profiles
                    .values()
                    .map(|p| {
                        let marker = if p.name == self.profile { "*" } else { " " };
                        let model = self.store.last_model(&p.name).unwrap_or(p.model.clone());
                        format!("{marker} {:<12} {model} · {}", p.name, p.base_url)
                    })
                    .collect();
                self.info(list.join("\n"));
            }
            "profile" => match self.config.profile(arg) {
                Ok(profile) => {
                    self.window = None;
                    let _ = self.commands.send(Cmd::SetProfile(profile));
                }
                Err(e) => self.error(format!("{e:#}")),
            },
            other => self.error(format!("unknown command /{other} (try /help)")),
        }
    }

    fn on_agent_event(&mut self, event: UiEvent) {
        match event {
            UiEvent::AssistantDelta(text) => match self.entries.last_mut() {
                Some(Entry::Assistant(t)) => t.push_str(&text),
                _ => self.entries.push(Entry::Assistant(text)),
            },
            UiEvent::ReasoningDelta(text) => match self.entries.last_mut() {
                Some(Entry::Reasoning(t)) => t.push_str(&text),
                _ => self.entries.push(Entry::Reasoning(text)),
            },
            UiEvent::ToolCall { name, summary } => {
                self.entries.push(Entry::ToolCall { name, summary })
            }
            UiEvent::ToolResult { text, is_error } => {
                self.entries.push(Entry::ToolResult { text, is_error })
            }
            UiEvent::Approval {
                purpose,
                reason,
                expires,
                reply,
            } => {
                self.info(match purpose {
                    Some(purpose) => format!("the model says: {purpose}"),
                    None => "the model didn't say what this does".into(),
                });
                self.info(format!("needs your OK because: {reason}"));
                self.approval = Some(Pending { reply, expires });
            }
            UiEvent::ApprovalExpired => {
                self.approval = None;
                self.expired_at = Some(Instant::now());
                self.info(
                    "no answer in time: not run, and the model was told to try something else",
                );
            }
            UiEvent::Usage(usage) => {
                self.prompt_tokens += usage.prompt_tokens;
                self.completion_tokens += usage.completion_tokens;
                if let Some(cost) = usage.cost {
                    self.cost = Some(self.cost.unwrap_or(0.0) + cost);
                }
            }
            UiEvent::ContextWindow {
                profile,
                model,
                window,
            } => {
                if profile == self.profile && model == self.model {
                    self.window = Some(window);
                    self.warn_if_nearly_full();
                }
            }
            UiEvent::ContextUsed { tokens, estimated } => {
                self.context_used = (tokens, estimated);
                self.warn_if_nearly_full();
            }
            UiEvent::ContextReport {
                breakdown,
                used,
                estimated,
            } => {
                let text = self.context_report(&breakdown, used, estimated);
                self.info(text);
            }
            UiEvent::ProfileChanged { name, model } => {
                self.info(format!("now using profile {name} · model {model}"));
                self.profile = name;
                self.model = model;
                self.window = None;
            }
            UiEvent::Info(text) => self.info(text),
            UiEvent::Error(text) => self.error(text),
            UiEvent::TurnDone => {
                self.busy = false;
                self.cancel = None;
                self.approval = None;
            }
        }
    }

    /// Once per conversation, say so when the window is 80% used.
    fn warn_if_nearly_full(&mut self) {
        let Some(window) = self
            .window
            .as_ref()
            .and_then(|w| w.tokens)
            .filter(|w| *w > 0)
        else {
            return;
        };
        let used = self.context_used.0;
        if self.warned || used.saturating_mul(10) < window.saturating_mul(8) {
            return;
        }
        self.warned = true;
        let pct = div_round(used as u128 * 100, window as u128);
        self.info(format!(
            "context {pct}% full ({} of {}): /clear starts fresh",
            format_count(used),
            format_count(window)
        ));
    }

    fn context_report(&self, b: &Breakdown, used: u64, estimated: bool) -> String {
        let window = self.window.as_ref();
        let known = window.and_then(|w| w.tokens).filter(|w| *w > 0);
        let mut out = match (window, known) {
            (Some(w), Some(t)) => format!(
                "{} · window {} (from {})\n",
                self.model,
                thousands(t),
                w.source.label()
            ),
            _ => format!(
                "{} · window unknown: load the model in LM Studio or Ollama, or set context_window in the profile\n",
                self.model
            ),
        };
        let tilde = if estimated { "~" } else { "" };
        match known {
            Some(t) => {
                let pct = div_round(used as u128 * 100, t as u128);
                out += &format!(
                    "used {tilde}{} ({pct}%) · free {}\n",
                    thousands(used),
                    thousands(t.saturating_sub(used))
                );
            }
            None => out += &format!("used {tilde}{}\n", thousands(used)),
        }
        out.push('\n');
        let base = known.unwrap_or(used).max(1);
        let rows = [
            ("system prompt", b.system),
            ("tool definitions", b.tools),
            ("your messages", b.user),
            ("assistant", b.assistant),
            ("tool results", b.tool_results),
        ];
        for (label, tokens) in rows {
            let pct = div_round(tokens as u128 * 100, base as u128) as usize;
            out += &format!(
                "  {label:<18}{:>7} {pct:>3}%",
                format!("~{}", format_count(tokens))
            );
            if pct >= 4 {
                out.push(' ');
                out += &"█".repeat(pct / 4);
            }
            out.push('\n');
        }
        out.push('\n');
        out += &format!(
            "session: {} in · {} out",
            format_count(self.prompt_tokens),
            format_count(self.completion_tokens)
        );
        if let Some(cost) = self.cost {
            out += &format!(" · ${cost:.4}");
        }
        out.push('\n');
        out += if estimated {
            "breakdown estimated from text size"
        } else {
            "breakdown estimated from text size, scaled to the provider's count"
        };
        out
    }

    fn render(&mut self, frame: &mut Frame) {
        let [transcript_area, input_area, status_area] = Layout::vertical([
            Constraint::Min(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(frame.area());

        // Transcript, pinned to the bottom unless the user scrolled up.
        let transcript = Paragraph::new(self.transcript_lines()).wrap(Wrap { trim: false });
        let total = transcript.line_count(transcript_area.width);
        let max_scroll = total.saturating_sub(transcript_area.height as usize);
        self.scroll = self.scroll.min(max_scroll);
        let top = u16::try_from(max_scroll - self.scroll).unwrap_or(u16::MAX);
        frame.render_widget(transcript.scroll((top, 0)), transcript_area);

        // Input box. Its title says what Enter (or y/n) will do.
        let (title, color) = if let Some(pending) = &self.approval {
            (pending.title(), Color::Yellow)
        } else if self.busy {
            (" Working… Esc to cancel ".to_owned(), Color::DarkGray)
        } else {
            (" Message · Enter to send · /help ".to_owned(), Color::Cyan)
        };
        let inner_width = input_area.width.saturating_sub(2) as usize;
        let shown: String = {
            let flat = self.input.replace('\n', " ⏎ ");
            let skip = flat
                .chars()
                .count()
                .saturating_sub(inner_width.saturating_sub(1));
            flat.chars().skip(skip).collect()
        };
        let cursor_x = input_area.x + 1 + shown.chars().count() as u16;
        frame.render_widget(
            Paragraph::new(shown).block(
                Block::bordered()
                    .title(title)
                    .border_style(Style::new().fg(color)),
            ),
            input_area,
        );
        if self.approval.is_none() {
            frame.set_cursor_position(Position::new(cursor_x, input_area.y + 1));
        }

        // Status line.
        let state = if self.approval.is_some() {
            "waiting for approval".to_owned()
        } else if self.busy {
            format!("{} working", SPINNER[self.spinner % SPINNER.len()])
        } else {
            "ready".to_owned()
        };
        let dim = Style::new().fg(Color::DarkGray);
        let (text, level) = gauge(
            self.context_used.0,
            self.context_used.1,
            self.window.as_ref().and_then(|w| w.tokens),
        );
        let gauge_style = match level {
            Level::Normal => dim,
            Level::Warn => Style::new().fg(Color::Yellow),
            Level::Critical => Style::new().fg(Color::Red),
        };
        let cost = self.cost.map(|c| format!(" │ ${c:.4}")).unwrap_or_default();
        let status = Line::from(vec![
            Span::styled(format!(" {} · {} │ ", self.profile, self.model), dim),
            Span::styled(text, gauge_style),
            Span::styled(format!("{cost} │ {state}"), dim),
        ]);
        frame.render_widget(Paragraph::new(status), status_area);
    }

    fn transcript_lines(&self) -> Vec<Line<'static>> {
        let dim = Style::new().fg(Color::DarkGray);
        let mut lines = Vec::new();
        for entry in &self.entries {
            match entry {
                Entry::User(text) => {
                    for (i, line) in text.lines().enumerate() {
                        let prefix = if i == 0 { "› " } else { "  " };
                        lines.push(Line::from(vec![
                            Span::styled(
                                prefix,
                                Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(clean(line), Style::new().add_modifier(Modifier::BOLD)),
                        ]));
                    }
                }
                Entry::Assistant(text) => {
                    lines.extend(text.trim().lines().map(|l| Line::raw(clean(l))));
                }
                Entry::Reasoning(text) => {
                    let style = dim.add_modifier(Modifier::ITALIC);
                    lines.extend(text.trim().lines().map(|l| Line::styled(clean(l), style)));
                }
                Entry::ToolCall { name, summary } => {
                    let yellow = Style::new().fg(Color::Yellow);
                    let summary: String = summary.replace('\n', " ⏎ ").chars().take(300).collect();
                    lines.push(Line::from(vec![
                        Span::styled("⏺ ", yellow),
                        Span::styled(name.clone(), yellow.add_modifier(Modifier::BOLD)),
                        Span::styled(format!(" {summary}"), yellow),
                    ]));
                }
                Entry::ToolResult { text, is_error } => {
                    let style = if *is_error {
                        Style::new().fg(Color::Red)
                    } else {
                        dim
                    };
                    let result_lines: Vec<&str> = text.lines().collect();
                    for (i, line) in result_lines.iter().take(RESULT_PREVIEW_LINES).enumerate() {
                        let prefix = if i == 0 { "  ⎿ " } else { "    " };
                        lines.push(Line::from(vec![
                            Span::styled(prefix, dim),
                            Span::styled(clean(line), style),
                        ]));
                    }
                    if result_lines.len() > RESULT_PREVIEW_LINES {
                        let more = result_lines.len() - RESULT_PREVIEW_LINES;
                        lines.push(Line::styled(format!("    … {more} more lines"), dim));
                    }
                }
                Entry::Info(text) => {
                    lines.extend(text.lines().map(|l| Line::styled(clean(l), dim)))
                }
                Entry::Error(text) => {
                    let red = Style::new().fg(Color::Red);
                    for (i, line) in text.lines().enumerate() {
                        let line = if i == 0 {
                            format!("error: {line}")
                        } else {
                            clean(line)
                        };
                        lines.push(Line::styled(line, red));
                    }
                }
            }
            lines.push(Line::default());
        }
        lines
    }
}

/// Tabs and other control characters break the layout of the terminal grid.
fn clean(line: &str) -> String {
    line.replace('\t', "    ")
        .chars()
        .filter(|c| !c.is_control())
        .collect()
}

pub async fn run(
    terminal: &mut DefaultTerminal,
    app: &mut App,
    agent_events: &mut UnboundedReceiver<UiEvent>,
) -> Result<()> {
    let mut term_events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(100));

    while !app.quit {
        terminal.draw(|frame| app.render(frame))?;
        tokio::select! {
            Some(event) = term_events.next() => match event? {
                Event::Key(key) => app.on_key(key),
                Event::Paste(text) if app.approval.is_none() => app.input.push_str(&text),
                _ => {} // resize etc.: the next draw handles it
            },
            Some(event) = agent_events.recv() => {
                app.on_agent_event(event);
                // Handle everything already queued before redrawing.
                while let Ok(event) = agent_events.try_recv() {
                    app.on_agent_event(event);
                }
            }
            _ = tick.tick(), if app.busy => app.spinner = app.spinner.wrapping_add(1),
            else => break,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{Breakdown, Window, WindowSource};

    fn app() -> (App, UnboundedReceiver<Cmd>) {
        let config = Config::load_from_str(
            "[profiles.t]\nbase_url = \"http://localhost:1/v1\"\nmodel = \"b\"\n",
        )
        .unwrap();
        let profile = config.profile("t").unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let store = Store::at(std::env::temp_dir().join("agentalo-app-test-state.toml"));
        (App::new(config, &profile, tx, store), rx)
    }

    fn window(tokens: Option<u64>, source: WindowSource) -> Window {
        Window { tokens, source }
    }

    fn infos(app: &App) -> Vec<&str> {
        app.entries
            .iter()
            .filter_map(|e| match e {
                Entry::Info(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    fn notices(app: &App) -> usize {
        infos(app).iter().filter(|t| t.contains("% full")).count()
    }

    fn used(tokens: u64) -> UiEvent {
        UiEvent::ContextUsed {
            tokens,
            estimated: false,
        }
    }

    #[test]
    fn approval_shows_the_reason() {
        let (mut app, _rx) = app();
        let (reply, _answer) = oneshot::channel();
        app.on_agent_event(UiEvent::Approval {
            purpose: Some("Deletes a.txt".into()),
            reason: "`rm` is not a known read-only command".into(),
            expires: None,
            reply,
        });
        assert!(app.approval.is_some());
        assert_eq!(
            infos(&app)[1..],
            [
                "the model says: Deletes a.txt",
                "needs your OK because: `rm` is not a known read-only command"
            ]
        );
    }

    fn ask(app: &mut App) -> oneshot::Receiver<bool> {
        let (reply, answer) = oneshot::channel();
        app.on_agent_event(UiEvent::Approval {
            purpose: None,
            reason: "r".into(),
            expires: Some(Instant::now() + Duration::from_secs(90)),
            reply,
        });
        answer
    }

    #[test]
    fn prompt_counts_down() {
        let (mut app, _rx) = app();
        let _answer = ask(&mut app);
        let title = app.approval.as_ref().unwrap().title();
        assert!(title.contains("1:29 left"), "{title}");
    }

    #[test]
    fn late_yes_does_not_approve_the_next_command() {
        let (mut app, _rx) = app();
        let yes = KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE);
        let _first = ask(&mut app);
        app.on_agent_event(UiEvent::ApprovalExpired);
        assert!(app.approval.is_none());

        let mut second = ask(&mut app);
        app.on_key(yes);
        assert!(app.approval.is_some());
        assert!(second.try_recv().is_err());

        app.expired_at = Some(Instant::now() - LATE_ANSWER);
        app.on_key(yes);
        assert_eq!(second.try_recv(), Ok(true));
    }

    #[test]
    fn stale_window_is_ignored() {
        let (mut app, _rx) = app();
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "t".into(),
            model: "a".into(),
            window: window(Some(8192), WindowSource::OpenRouter),
        });
        assert!(app.window.is_none());
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "other".into(),
            model: "b".into(),
            window: window(Some(8192), WindowSource::OpenRouter),
        });
        assert!(app.window.is_none());
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "t".into(),
            model: "b".into(),
            window: window(Some(8192), WindowSource::OpenRouter),
        });
        assert!(app.window.is_some());
    }

    #[test]
    fn notice_once_at_80_percent() {
        let (mut app, _rx) = app();
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "t".into(),
            model: "b".into(),
            window: window(Some(1000), WindowSource::Profile),
        });
        app.on_agent_event(used(790));
        assert_eq!(notices(&app), 0);
        app.on_agent_event(used(800));
        assert_eq!(notices(&app), 1);
        assert!(infos(&app).contains(&"context 80% full (800 of 1.0k): /clear starts fresh"));
        app.on_agent_event(used(900));
        assert_eq!(notices(&app), 1);
    }

    #[test]
    fn notice_when_the_window_arrives_late() {
        let (mut app, _rx) = app();
        app.on_agent_event(used(850));
        assert_eq!(notices(&app), 0);
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "t".into(),
            model: "b".into(),
            window: window(Some(1000), WindowSource::Profile),
        });
        assert_eq!(notices(&app), 1);
    }

    #[test]
    fn clear_resets_used_and_notice() {
        let (mut app, _rx) = app();
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "t".into(),
            model: "b".into(),
            window: window(Some(1000), WindowSource::Profile),
        });
        app.on_agent_event(used(850));
        app.command("clear");
        assert!(!app.warned);
        app.on_agent_event(used(850));
        assert_eq!(notices(&app), 1);
    }

    #[test]
    fn report_lists_parts_and_source() {
        let (mut app, _rx) = app();
        app.on_agent_event(UiEvent::ContextWindow {
            profile: "t".into(),
            model: "b".into(),
            window: window(Some(131_072), WindowSource::OpenRouter),
        });
        app.on_agent_event(UiEvent::ContextReport {
            breakdown: Breakdown {
                system: 1_100,
                tools: 600,
                user: 3_400,
                assistant: 9_800,
                tool_results: 61_310,
            },
            used: 76_210,
            estimated: false,
        });
        let text = infos(&app).last().unwrap().to_string();
        assert!(text.contains("window 131,072 (from OpenRouter)"), "{text}");
        assert!(text.contains("used 76,210 (58%) · free 54,862"), "{text}");
        assert!(text.contains("tool results"), "{text}");
        assert!(text.contains("~61.3k  47% ███████████"), "{text}");
        assert!(
            text.contains("breakdown estimated from text size"),
            "{text}"
        );
    }

    #[test]
    fn report_with_unknown_window() {
        let (mut app, _rx) = app();
        app.on_agent_event(UiEvent::ContextReport {
            breakdown: Breakdown {
                user: 100,
                ..Breakdown::default()
            },
            used: 100,
            estimated: true,
        });
        let text = infos(&app).last().unwrap().to_string();
        assert!(text.contains("window unknown: load the model"), "{text}");
        assert!(text.contains("used ~100"), "{text}");
        assert!(!text.contains("free"), "{text}");
    }
}
