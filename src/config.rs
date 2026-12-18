//! Profiles: which OpenAI-compatible server to talk to, and with which model.
//!
//! One profile is built in (`openrouter`). A config file can add profiles,
//! replace the built-in one, or change the default. It is the first
//! of `$AGENTALO_CONFIG`, `./agentalo.toml` and `~/.config/agentalo/config.toml`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::policy::Rules;

#[derive(Debug, Clone, Deserialize)]
pub struct Profile {
    /// Filled in from the table key when the config is loaded.
    #[serde(skip)]
    pub name: String,
    /// Base URL of an OpenAI-compatible API, e.g. `https://openrouter.ai/api/v1`.
    pub base_url: String,
    pub model: String,
    /// A shell command that prints the API key, e.g.
    /// `op read op://Private/OpenRouter/credential` (1Password).
    /// The key then stays in agentalo's memory and never enters an environment.
    #[serde(default)]
    pub api_key_cmd: Option<String>,
    /// Name of an environment variable that holds the API key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Account name of a macOS Keychain item (service `agentalo`) holding the
    /// API key, as stored by `agentalo login`. Tried before `api_key_env`.
    #[serde(default)]
    pub api_key_keychain: Option<String>,
    /// The model's context window in tokens. Overrides what the server reports.
    #[serde(default)]
    pub context_window: Option<u64>,
}

impl Profile {
    /// Blocking: `api_key_cmd` may wait for Touch ID or a password prompt.
    pub fn api_key(&self) -> Result<Option<String>> {
        self.api_key_with(crate::keychain::get)
    }

    fn api_key_with(
        &self,
        keychain: impl Fn(&str) -> Result<Option<String>>,
    ) -> Result<Option<String>> {
        if let Some(cmd) = &self.api_key_cmd {
            if self.api_key_env.is_some() || self.api_key_keychain.is_some() {
                bail!(
                    "profile '{}' sets api_key_cmd together with api_key_env or api_key_keychain; keep one",
                    self.name
                );
            }
            return run_key_command(&self.name, cmd).map(Some);
        }
        if let Some(account) = &self.api_key_keychain
            && let Some(key) = keychain(account)?
        {
            return Ok(Some(key));
        }
        if let Some(var) = &self.api_key_env
            && let Ok(key) = std::env::var(var)
        {
            return Ok(Some(key));
        }
        match (&self.api_key_keychain, &self.api_key_env) {
            (None, None) => Ok(None),
            (Some(_), env) => Err(NotSignedIn {
                profile: self.name.clone(),
                env: env.clone(),
            }
            .into()),
            (None, Some(var)) => bail!(
                "profile '{}' needs an API key: set the {var} environment variable",
                self.name
            ),
        }
    }
}

/// A profile that reads its key from the Keychain has none yet. `agentalo login`
/// (or `/login` in the TUI) fixes it, so the TUI can still start.
#[derive(Debug)]
pub struct NotSignedIn {
    pub profile: String,
    pub env: Option<String>,
}

impl std::fmt::Display for NotSignedIn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "profile '{}' is not signed in: run `agentalo login`",
            self.profile
        )?;
        if let Some(var) = &self.env {
            write!(f, " or set ${var}")?;
        }
        Ok(())
    }
}

impl std::error::Error for NotSignedIn {}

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
    /// Which commands run, ask or are refused. Never taken from `./agentalo.toml`.
    #[serde(default)]
    pub policy: Option<Rules>,
    /// Things to tell the user at startup.
    #[serde(skip)]
    pub notices: Vec<String>,
}

fn default_profile() -> String {
    "openrouter".into()
}

fn builtin_profiles() -> [(&'static str, Profile); 1] {
    [(
        "openrouter",
        Profile {
            name: String::new(),
            base_url: "https://openrouter.ai/api/v1".into(),
            model: "qwen/qwen3-coder".into(),
            api_key_cmd: None,
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            api_key_keychain: Some("openrouter".into()),
            context_window: None,
        },
    )]
}

impl Config {
    pub fn load() -> Result<Self> {
        Self::load_from(
            std::env::var_os("AGENTALO_CONFIG").map(PathBuf::from),
            Path::new("agentalo.toml"),
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".config/agentalo/config.toml")),
        )
    }

    /// Uses the first of `explicit`, `local` and `user`. `local` may come with a
    /// cloned repository, so it can't set the policy: that stays the user's.
    fn load_from(explicit: Option<PathBuf>, local: &Path, user: Option<PathBuf>) -> Result<Self> {
        if explicit.is_some() || !local.exists() {
            return Self::load_file(explicit.or(user));
        }
        let mut config = Self::load_file(Some(local.to_owned()))?;
        if config.policy.is_some() {
            config.notices.push(format!(
                "ignored [policy] in {}: set it in ~/.config/agentalo/config.toml",
                local.display()
            ));
        }
        config.policy = Self::load_file(user)?.policy;
        Ok(config)
    }

    /// The defaults if there is no such file.
    fn load_file(path: Option<PathBuf>) -> Result<Self> {
        match path {
            Some(path) if path.exists() => {
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("could not read {}", path.display()))?;
                Self::load_from_str(&text)
                    .with_context(|| format!("invalid config in {}", path.display()))
            }
            _ => Self::load_from_str(""),
        }
    }

    /// Parse config text, add the built-in profiles and set profile names.
    pub fn load_from_str(text: &str) -> Result<Self> {
        let mut config: Config = toml::from_str(text)?;
        if let Some(rules) = &config.policy {
            rules.validate()?;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(cmd: Option<&str>, env: Option<&str>, keychain: Option<&str>) -> Profile {
        Profile {
            name: "test".into(),
            base_url: String::new(),
            model: String::new(),
            api_key_cmd: cmd.map(Into::into),
            api_key_env: env.map(Into::into),
            api_key_keychain: keychain.map(Into::into),
            context_window: None,
        }
    }

    #[test]
    fn config_reads_context_window() {
        let c = Config::load_from_str(
            "[profiles.a]\nbase_url = \"u\"\nmodel = \"m\"\ncontext_window = 32768\n[profiles.b]\nbase_url = \"u\"\nmodel = \"m\"\n",
        )
        .unwrap();
        assert_eq!(c.profiles["a"].context_window, Some(32768));
        assert_eq!(c.profiles["b"].context_window, None);
    }

    #[test]
    fn api_key_cmd_output_is_trimmed() {
        assert_eq!(
            profile(Some("printf ' sk-123\\n'"), None, None)
                .api_key()
                .unwrap()
                .as_deref(),
            Some("sk-123")
        );
    }

    #[test]
    fn api_key_cmd_failure_includes_stderr() {
        let err = profile(Some("echo 'not signed in' >&2; exit 1"), None, None)
            .api_key()
            .unwrap_err();
        assert!(format!("{err:#}").contains("not signed in"));
    }

    #[test]
    fn api_key_cmd_must_print_something() {
        assert!(profile(Some("true"), None, None).api_key().is_err());
    }

    #[test]
    fn cmd_and_env_are_exclusive() {
        assert!(profile(Some("echo x"), Some("X"), None).api_key().is_err());
    }

    #[test]
    fn config_file_api_key_cmd_parses() {
        let config: Config = toml::from_str(
            "[profiles.openrouter]\nbase_url = \"u\"\nmodel = \"m\"\napi_key_cmd = \"op read op://Personal/Open Router API Key/credential\"\n",
        )
        .unwrap();
        assert!(config.profiles["openrouter"].api_key_cmd.is_some());
    }

    fn found(_: &str) -> Result<Option<String>> {
        Ok(Some("sk-kc".into()))
    }
    fn missing(_: &str) -> Result<Option<String>> {
        Ok(None)
    }

    #[test]
    fn keychain_wins_over_env() {
        let p = profile(None, Some("PATH"), Some("openrouter"));
        assert_eq!(p.api_key_with(found).unwrap().as_deref(), Some("sk-kc"));
    }

    #[test]
    fn keychain_missing_falls_back_to_env() {
        let p = profile(None, Some("PATH"), Some("openrouter"));
        assert_eq!(p.api_key_with(missing).unwrap(), std::env::var("PATH").ok());
    }

    #[test]
    fn keychain_missing_and_no_env_says_login() {
        let p = profile(None, Some("AGENTALO_SURELY_UNSET"), Some("openrouter"));
        let err = p.api_key_with(missing).unwrap_err();
        assert!(format!("{err:#}").contains("agentalo login"));
        assert!(err.is::<NotSignedIn>());
    }

    #[test]
    fn missing_env_only_key_is_not_a_sign_in_problem() {
        let p = profile(None, Some("AGENTALO_SURELY_UNSET"), None);
        assert!(!p.api_key_with(missing).unwrap_err().is::<NotSignedIn>());
    }

    #[test]
    fn cmd_and_keychain_are_exclusive() {
        assert!(
            profile(Some("echo x"), None, Some("openrouter"))
                .api_key_with(found)
                .is_err()
        );
    }

    #[test]
    fn builtin_openrouter_uses_keychain_then_env() {
        let c = Config::load_from_str("").unwrap();
        let p = &c.profiles["openrouter"];
        assert_eq!(p.api_key_keychain.as_deref(), Some("openrouter"));
        assert_eq!(p.api_key_env.as_deref(), Some("OPENROUTER_API_KEY"));
    }

    #[test]
    fn openrouter_is_the_only_builtin_and_the_default() {
        let c = Config::load_from_str("").unwrap();
        assert_eq!(c.default_profile, "openrouter");
        assert_eq!(c.profiles.keys().collect::<Vec<_>>(), ["openrouter"]);
    }

    #[test]
    fn policy_is_read_and_checked() {
        let c = Config::load_from_str("[policy]\nallow = [\"cargo test\"]\nask_timeout = 30\n")
            .unwrap();
        let policy = c.policy.unwrap();
        assert_eq!(policy.allow, ["cargo test"]);
        assert_eq!(policy.ask_timeout, Some(30));
        // A typo must not silently drop a rule.
        assert!(Config::load_from_str("[policy]\ndenny = [\"rm\"]\n").is_err());
        assert!(Config::load_from_str("[policy]\ndeny = [\"rm *\"]\n").is_err());
    }

    #[test]
    fn project_config_cannot_set_the_policy() {
        let dir = std::env::temp_dir().join(format!(
            "agentalo-config-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let (local, user) = (dir.join("agentalo.toml"), dir.join("config.toml"));
        std::fs::write(&user, "[policy]\ndeny = [\"git push\"]\n").unwrap();

        // No project file: the user's config, and nothing to report.
        let c = Config::load_from(None, &local, Some(user.clone())).unwrap();
        assert_eq!(c.policy.unwrap().deny, ["git push"]);
        assert!(c.notices.is_empty());

        std::fs::write(
            &local,
            "default_profile = \"x\"\n[policy]\nallow = [\"rm\"]\n",
        )
        .unwrap();
        let c = Config::load_from(None, &local, Some(user)).unwrap();
        assert_eq!(c.default_profile, "x");
        let policy = c.policy.unwrap();
        assert!(policy.allow.is_empty());
        assert_eq!(policy.deny, ["git push"]);
        assert_eq!(c.notices.len(), 1);

        // Without a user config there are no rules at all.
        let c = Config::load_from(None, &local, None).unwrap();
        assert_eq!(c.policy, None);

        // $AGENTALO_CONFIG is the user's choice, so its policy counts.
        let c = Config::load_from(Some(local), Path::new("none"), None).unwrap();
        assert_eq!(c.policy.unwrap().allow, ["rm"]);
        assert!(c.notices.is_empty());
    }
}
