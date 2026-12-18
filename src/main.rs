mod agent;
mod app;
mod config;
mod context;
mod instructions;
mod keychain;
mod llm;
mod oauth;
mod policy;
mod state;
mod telemetry;
mod tools;

use anyhow::{Context, Result, bail};
use crossterm::event::{DisableBracketedPaste, EnableBracketedPaste};
use tokio::sync::mpsc::unbounded_channel;

use crate::agent::Agent;
use crate::app::App;
use crate::config::Config;
use crate::policy::Policy;
use crate::state::Store;
use crate::telemetry::Telemetry;

const USAGE: &str = "\
usage: agentalo [--profile <name>] [--model <name>]
       agentalo login     sign in to OpenRouter in the browser; saves the key to the Keychain
       agentalo logout    remove the OpenRouter key from the Keychain

  -p, --profile   openrouter (default), or one from ./agentalo.toml or ~/.config/agentalo/config.toml
  -m, --model     override the profile's model
";

#[derive(Default)]
struct Args {
    command: Option<String>,
    profile: Option<String>,
    model: Option<String>,
}

fn parse_args_from(mut it: impl Iterator<Item = String>) -> Result<Args> {
    let mut args = Args::default();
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
            "login" | "logout" if args.command.is_none() => args.command = Some(arg),
            other => bail!("unknown argument '{other}'\n\n{USAGE}"),
        }
    }
    Ok(args)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args_from(std::env::args().skip(1))?;
    match args.command.as_deref() {
        Some("login") => {
            let key = oauth::login(|s| eprintln!("{s}")).await?;
            keychain::set("openrouter", &key).context(keychain::NOT_SAVED)?;
            println!("Signed in. Key saved to the macOS Keychain.");
            return Ok(());
        }
        Some("logout") => {
            if keychain::delete("openrouter")? {
                println!(
                    "Removed the OpenRouter key from the Keychain. Revoke it at https://openrouter.ai/keys if you no longer need it."
                );
            } else {
                println!("No OpenRouter key was stored.");
            }
            return Ok(());
        }
        _ => {}
    }
    let config = Config::load()?;
    let profile_name = args.profile.as_deref().unwrap_or(&config.default_profile);
    let mut profile = config.profile(profile_name)?;
    let store = Store::default_location();
    match args.model {
        Some(model) => profile.model = model,
        None => store.apply(&mut profile),
    }
    // Fails here, before the TUI starts, if the key can't be read. A profile
    // that only needs a sign-in still starts, so `/login` is reachable.
    let client = llm::Client::new(profile.clone())?;

    let (cmd_tx, cmd_rx) = unbounded_channel();
    let (event_tx, mut event_rx) = unbounded_channel();
    if !client.signed_in() {
        let _ = event_tx.send(agent::not_signed_in_notice(&profile.name));
    }
    if let Err(e) = store.remember(&profile.name, &profile.model) {
        let _ = event_tx.send(agent::UiEvent::Error(format!(
            "could not save the model: {e:#}"
        )));
    }
    let cwd = std::env::current_dir().context("could not read the working directory")?;
    let policy = Policy::new(&cwd, config.policy.clone().unwrap_or_default())?;
    for notice in &config.notices {
        let _ = event_tx.send(agent::UiEvent::Info(notice.clone()));
    }
    let telemetry = Telemetry::init();
    tokio::spawn(
        Agent::new(
            client,
            event_tx,
            telemetry.clone(),
            store.clone(),
            cwd,
            policy,
        )
        .run(cmd_rx),
    );

    let mut app = App::new(config, &profile, cmd_tx, store);
    let mut terminal = ratatui::init();
    let _ = crossterm::execute!(std::io::stdout(), EnableBracketedPaste);
    let result = app::run(&mut terminal, &mut app, &mut event_rx).await;
    let _ = crossterm::execute!(std::io::stdout(), DisableBracketedPaste);
    ratatui::restore();
    telemetry.shutdown();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_login_and_logout() {
        let a = parse_args_from(["login".to_string()].into_iter()).unwrap();
        assert_eq!(a.command.as_deref(), Some("login"));
        let a = parse_args_from(["-p", "openrouter"].map(String::from).into_iter()).unwrap();
        assert_eq!(a.command, None);
        assert!(parse_args_from(["bogus".to_string()].into_iter()).is_err());
    }
}
