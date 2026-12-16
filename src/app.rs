//! The TUI: a scrolling transcript, an input box and a status line.

use std::time::Duration;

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
use crate::state::Store;

const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
/// How many lines of each tool result the transcript shows.
const RESULT_PREVIEW_LINES: usize = 6;

const HELP: &str = "\
/model <name>     switch model in the current profile
/profile <name>   switch profile (no name: list them)
/login            sign in to OpenRouter (saves key to Keychain)
/clear            start a new conversation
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

pub struct App {
    config: Config,
    /// Remembered models, shown by `/profile`.
    store: Store,
    commands: UnboundedSender<Cmd>,
    entries: Vec<Entry>,
    input: String,
    busy: bool,
    cancel: Option<CancellationToken>,
    approval: Option<oneshot::Sender<bool>>,
    profile: String,
    model: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    cost: Option<f64>,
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
            profile: profile.name.clone(),
            model: profile.model.clone(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cost: None,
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

        if let Some(reply) = self.approval.take() {
            match key.code {
                KeyCode::Char('y' | 'Y') => {
                    let _ = reply.send(true);
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    let _ = reply.send(false);
                }
                _ => self.approval = Some(reply),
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
                let _ = self.commands.send(Cmd::Clear);
                self.info("new conversation");
            }
            "model" if arg.is_empty() => self.info(format!("model: {}", self.model)),
            "model" => {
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
            UiEvent::Approval { reply } => self.approval = Some(reply),
            UiEvent::Usage(usage) => {
                self.prompt_tokens += usage.prompt_tokens;
                self.completion_tokens += usage.completion_tokens;
                if let Some(cost) = usage.cost {
                    self.cost = Some(self.cost.unwrap_or(0.0) + cost);
                }
            }
            UiEvent::ProfileChanged { name, model } => {
                self.info(format!("now using profile {name} · model {model}"));
                self.profile = name;
                self.model = model;
            }
            UiEvent::Routed { line, .. } => self.info(line),
            UiEvent::RoutingChanged(_) => {}
            UiEvent::Info(text) => self.info(text),
            UiEvent::Error(text) => self.error(text),
            UiEvent::TurnDone => {
                self.busy = false;
                self.cancel = None;
                self.approval = None;
            }
        }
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
        let (title, color) = if self.approval.is_some() {
            (
                " Run this command? y = yes · n = no ".to_owned(),
                Color::Yellow,
            )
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
        let cost = self.cost.map(|c| format!(" │ ${c:.4}")).unwrap_or_default();
        let status = format!(
            " {} · {} │ {} in · {} out tokens{cost} │ {state}",
            self.profile,
            self.model,
            format_count(self.prompt_tokens),
            format_count(self.completion_tokens),
        );
        frame.render_widget(
            Paragraph::new(status).style(Style::new().fg(Color::DarkGray)),
            status_area,
        );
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

fn format_count(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}k", n as f64 / 1_000.0),
        _ => format!("{:.2}M", n as f64 / 1_000_000.0),
    }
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
