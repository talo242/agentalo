//! Profiles: which OpenAI-compatible server to talk to, and with which model.
//!
//! Two profiles are built in (`ollama` and `openrouter`). A config file can add
//! profiles, replace the built-in ones, or change the default. It is the first
//! of `$AGENTALO_CONFIG`, `./agentalo.toml` and `~/.config/agentalo/config.toml`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Profile {
    /// Filled in from the table key when the config is loaded.
    #[serde(skip)]
    pub name: String,
    /// Base URL of an OpenAI-compatible API, e.g. `http://localhost:11434/v1`.
    pub base_url: String,
    pub model: String,
    /// A shell command that prints the API key, e.g.
    /// `op read op://Private/OpenRouter/credential` (1Password) or
    /// `security find-generic-password -s openrouter -w` (macOS Keychain).
    /// The key then stays in agentalo's memory and never enters an environment.
    #[serde(default)]
    pub api_key_cmd: Option<String>,
    /// Name of an environment variable that holds the API key.
    #[serde(default)]
    pub api_key_env: Option<String>,
}

impl Profile {
    /// Blocking: `api_key_cmd` may wait for Touch ID or a password prompt.
    pub fn api_key(&self) -> Result<Option<String>> {
        match (&self.api_key_cmd, &self.api_key_env) {
            (Some(_), Some(_)) => {
                bail!(
                    "profile '{}' sets both api_key_cmd and api_key_env; keep one",
                    self.name
                )
            }
            (Some(cmd), None) => run_key_command(&self.name, cmd).map(Some),
            (None, Some(var)) => std::env::var(var).map(Some).with_context(|| {
                format!(
                    "profile '{}' needs an API key: set the {var} environment variable",
                    self.name
                )
            }),
            (None, None) => Ok(None),
        }
    }
}

fn run_key_command(profile: &str, cmd: &str) -> Result<String> {
    let output = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        // No terminal input: the TUI owns it. 1Password's CLI integration and
        // the Keychain ask through system dialogs (Touch ID) instead.
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("profile '{profile}': could not run api_key_cmd"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "profile '{profile}': api_key_cmd failed ({}): {}",
            output.status,
            stderr.trim()
        );
    }
    let key = String::from_utf8(output.stdout).with_context(|| {
        format!("profile '{profile}': api_key_cmd printed something that is not text")
    })?;
    let key = key.trim();
    if key.is_empty() {
        bail!("profile '{profile}': api_key_cmd printed nothing");
    }
    Ok(key.to_owned())
}

#[derive(Debug, Deserialize)]
pub struct Config {
    #[serde(default = "default_profile")]
    pub default_profile: String,
    #[serde(default)]
    pub profiles: BTreeMap<String, Profile>,
}

fn default_profile() -> String {
    "ollama".into()
}

fn builtin_profiles() -> [(&'static str, Profile); 2] {
    [
        (
            "ollama",
            Profile {
                name: String::new(),
                base_url: "http://localhost:11434/v1".into(),
                model: "qwen3:4b".into(),
                api_key_cmd: None,
                api_key_env: None,
            },
        ),
        (
            "openrouter",
            Profile {
                name: String::new(),
                base_url: "https://openrouter.ai/api/v1".into(),
                model: "qwen/qwen3-coder".into(),
                api_key_cmd: None,
                api_key_env: Some("OPENROUTER_API_KEY".into()),
            },
        ),
    ]
}

impl Config {
    pub fn load() -> Result<Self> {
        let mut config = match config_path() {
            Some(path) if path.exists() => {
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("could not read {}", path.display()))?;
                toml::from_str(&text)
                    .with_context(|| format!("invalid config in {}", path.display()))?
            }
            _ => Config {
                default_profile: default_profile(),
                profiles: BTreeMap::new(),
            },
        };
        for (name, profile) in builtin_profiles() {
            config.profiles.entry(name.to_owned()).or_insert(profile);
        }
        for (name, profile) in &mut config.profiles {
            profile.name = name.clone();
        }
        Ok(config)
    }

    pub fn profile(&self, name: &str) -> Result<Profile> {
        self.profiles.get(name).cloned().with_context(|| {
            let names: Vec<&str> = self.profiles.keys().map(String::as_str).collect();
            format!("unknown profile '{name}' (available: {})", names.join(", "))
        })
    }
}

/// The first of: `$AGENTALO_CONFIG`, `./agentalo.toml`, `~/.config/agentalo/config.toml`.
fn config_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("AGENTALO_CONFIG") {
        return Some(path.into());
    }
    let local = PathBuf::from("agentalo.toml");
    if local.exists() {
        return Some(local);
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config/agentalo/config.toml"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(cmd: Option<&str>, env: Option<&str>) -> Profile {
        Profile {
            name: "test".into(),
            base_url: String::new(),
            model: String::new(),
            api_key_cmd: cmd.map(Into::into),
            api_key_env: env.map(Into::into),
        }
    }

    #[test]
    fn api_key_cmd_output_is_trimmed() {
        assert_eq!(
            profile(Some("printf ' sk-123\\n'"), None)
                .api_key()
                .unwrap()
                .as_deref(),
            Some("sk-123")
        );
    }

    #[test]
    fn api_key_cmd_failure_includes_stderr() {
        let err = profile(Some("echo 'not signed in' >&2; exit 1"), None)
            .api_key()
            .unwrap_err();
        assert!(format!("{err:#}").contains("not signed in"));
    }

    #[test]
    fn api_key_cmd_must_print_something() {
        assert!(profile(Some("true"), None).api_key().is_err());
    }

    #[test]
    fn cmd_and_env_are_exclusive() {
        assert!(profile(Some("echo x"), Some("X")).api_key().is_err());
    }

    #[test]
    fn config_file_api_key_cmd_parses() {
        let config: Config = toml::from_str(
            "[profiles.openrouter]\nbase_url = \"u\"\nmodel = \"m\"\napi_key_cmd = \"op read op://Personal/Open Router API Key/credential\"\n",
        )
        .unwrap();
        assert!(config.profiles["openrouter"].api_key_cmd.is_some());
    }
}
