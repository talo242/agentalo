mod agent;
mod app;
mod config;
mod keychain;
mod llm;
mod oauth;
mod tools;

use anyhow::{Context, Result, bail};
use crossterm::event::{DisableBracketedPaste, EnableBracketedPaste};
use tokio::sync::mpsc::unbounded_channel;

use crate::agent::Agent;
use crate::app::App;
use crate::config::Config;

const USAGE: &str = "\
usage: agentalo [--profile <name>] [--model <name>]

  -p, --profile   ollama, openrouter, or one from ./agentalo.toml or ~/.config/agentalo/config.toml
  -m, --model     override the profile's model
";

#[derive(Default)]
struct Args {
    profile: Option<String>,
    model: Option<String>,
}

fn parse_args() -> Result<Args> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-p" | "--profile" => {
                args.profile = Some(it.next().context("--profile needs a value")?)
            }
            "-m" | "--model" => args.model = Some(it.next().context("--model needs a value")?),
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => bail!("unknown argument '{other}'\n\n{USAGE}"),
        }
    }
    Ok(args)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args()?;
    let config = Config::load()?;
    let profile_name = args.profile.as_deref().unwrap_or(&config.default_profile);
    let mut profile = config.profile(profile_name)?;
    if let Some(model) = args.model {
        profile.model = model;
    }
    // Fails here, before the TUI starts, if the API key is missing.
    let client = llm::Client::new(profile.clone())?;

    let (cmd_tx, cmd_rx) = unbounded_channel();
    let (event_tx, mut event_rx) = unbounded_channel();
    tokio::spawn(Agent::new(client, event_tx).run(cmd_rx));

    let mut app = App::new(config, &profile, cmd_tx);
    let mut terminal = ratatui::init();
    let _ = crossterm::execute!(std::io::stdout(), EnableBracketedPaste);
    let result = app::run(&mut terminal, &mut app, &mut event_rx).await;
    let _ = crossterm::execute!(std::io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    result
}
