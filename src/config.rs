//! Profiles: which OpenAI-compatible server to talk to, and with which model.
//!
//! One profile is built in (`openrouter`). A config file can add profiles,
//! replace the built-in one, or change the default. It is the first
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
#[derive(Debug, Clone)]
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
    #[serde(default)]
    pub router: Option<RouterConfig>,
}

/// How Jev's answer picks a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteMode {
    /// Ask whether `local` is good enough; otherwise use `cloud`.
    YesNo,
    /// Let Jev choose one of the targets.
    Choice,
}

/// A place a turn can be sent: a profile and the model to use there.
#[derive(Debug, Clone, Deserialize)]
pub struct RouteTarget {
    pub profile: String,
    pub model: String,
    /// What Jev reads to decide. It is the main thing to tune.
    pub description: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RouterConfig {
    #[serde(default = "default_router_model")]
    pub model: String,
    /// Profile whose base URL and key are used to call the decisions API.
    #[serde(default = "default_profile")]
    pub profile: String,
    #[serde(default = "default_route_mode")]
    pub mode: RouteMode,
    /// `yes_no` only: the lowest probability of a yes that still picks `local`.
    #[serde(default = "default_threshold")]
    pub threshold: f64,
    /// Earlier messages Jev sees along with the new one.
    #[serde(default = "default_recent_messages")]
    pub recent_messages: usize,
    /// Target used when Jev gives no decision.
    #[serde(default = "default_fallback")]
    pub fallback: String,
    #[serde(default)]
    pub targets: BTreeMap<String, RouteTarget>,
}

fn default_router_model() -> String {
    "typesafe/jev-1.14".into()
}

fn default_route_mode() -> RouteMode {
    RouteMode::YesNo
}

fn default_threshold() -> f64 {
    0.5
}

fn default_recent_messages() -> usize {
    6
}

fn default_fallback() -> String {
    "cloud".into()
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
        },
    )]
}

impl Config {
    pub fn load() -> Result<Self> {
        match config_path() {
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
        for (name, profile) in builtin_profiles() {
            config.profiles.entry(name.to_owned()).or_insert(profile);
        }
        for (name, profile) in &mut config.profiles {
            profile.name = name.clone();
        }
        config.check_router()?;
        Ok(config)
    }

    fn check_router(&self) -> Result<()> {
        let Some(router) = &self.router else {
            return Ok(());
        };
        if !self.profiles.contains_key(&router.profile) {
            bail!("router uses unknown profile '{}'", router.profile);
        }
        for (name, target) in &router.targets {
            if !self.profiles.contains_key(&target.profile) {
                bail!(
                    "router target '{name}' uses unknown profile '{}'",
                    target.profile
                );
            }
        }
        if !router.targets.contains_key(&router.fallback) {
            bail!(
                "router fallback '{}' is not one of the targets",
                router.fallback
            );
        }
        if !(0.0..=1.0).contains(&router.threshold) {
            bail!(
                "router threshold {} must be between 0 and 1",
                router.threshold
            );
        }
        match router.mode {
            RouteMode::YesNo => {
                if !router.targets.contains_key("local") || !router.targets.contains_key("cloud") {
                    bail!("router mode yes_no needs targets named 'local' and 'cloud'");
                }
            }
            RouteMode::Choice => {
                if router.targets.len() < 2 {
                    bail!("router mode choice needs at least two targets");
                }
            }
        }
        Ok(())
    }

    /// The target's profile, with the target's model instead of the profile's.
    pub fn target_profile(&self, target: &str) -> Result<Profile> {
        let router = self.router.as_ref().context("no [router] in the config")?;
        let t = router
            .targets
            .get(target)
            .with_context(|| format!("unknown router target '{target}'"))?;
        let mut profile = self.profile(&t.profile)?;
        profile.model = t.model.clone();
        Ok(profile)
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

    fn profile(cmd: Option<&str>, env: Option<&str>, keychain: Option<&str>) -> Profile {
        Profile {
            name: "test".into(),
            base_url: String::new(),
            model: String::new(),
            api_key_cmd: cmd.map(Into::into),
            api_key_env: env.map(Into::into),
            api_key_keychain: keychain.map(Into::into),
        }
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

    const TARGETS: &str = "[router.targets.local]\nprofile = \"openrouter\"\nmodel = \"small\"\ndescription = \"d\"\n[router.targets.cloud]\nprofile = \"openrouter\"\nmodel = \"big\"\ndescription = \"d\"\n";

    fn router_err(text: &str) -> String {
        format!("{:#}", Config::load_from_str(text).unwrap_err())
    }

    #[test]
    fn router_absent_is_none() {
        assert!(Config::load_from_str("").unwrap().router.is_none());
    }

    #[test]
    fn router_defaults() {
        let c = Config::load_from_str(&format!("[router]\n{TARGETS}")).unwrap();
        let r = c.router.unwrap();
        assert_eq!(r.model, "typesafe/jev-1.14");
        assert_eq!(r.profile, "openrouter");
        assert_eq!(r.mode, RouteMode::YesNo);
        assert_eq!(r.threshold, 0.5);
        assert_eq!(r.recent_messages, 6);
        assert_eq!(r.fallback, "cloud");
    }

    #[test]
    fn router_rejects_unknown_target_profile() {
        let text = format!(
            "[router]\n{}",
            TARGETS.replacen("profile = \"openrouter\"", "profile = \"nope\"", 1)
        );
        assert!(router_err(&text).contains("nope"));
    }

    #[test]
    fn router_rejects_unknown_fallback() {
        let err = router_err(&format!("[router]\nfallback = \"x\"\n{TARGETS}"));
        assert!(err.contains("fallback") && err.contains("'x'"));
    }

    #[test]
    fn yes_no_needs_local_and_cloud() {
        let text = "[router]\nfallback = \"a\"\n[router.targets.a]\nprofile = \"openrouter\"\nmodel = \"m\"\ndescription = \"d\"\n[router.targets.b]\nprofile = \"openrouter\"\nmodel = \"m\"\ndescription = \"d\"\n";
        let err = router_err(text);
        assert!(err.contains("local") && err.contains("cloud"));
    }

    #[test]
    fn choice_needs_two_targets() {
        let text = "[router]\nmode = \"choice\"\nfallback = \"a\"\n[router.targets.a]\nprofile = \"openrouter\"\nmodel = \"m\"\ndescription = \"d\"\n";
        assert!(router_err(text).contains("two"));
    }

    #[test]
    fn router_rejects_threshold_outside_zero_to_one() {
        for bad in ["1.5", "-0.1", "nan"] {
            let err = router_err(&format!("[router]\nthreshold = {bad}\n{TARGETS}"));
            assert!(err.contains("threshold"), "{err}");
            assert!(err.to_lowercase().contains(bad), "{err}");
        }
        for ok in ["0.0", "1.0"] {
            assert!(
                Config::load_from_str(&format!("[router]\nthreshold = {ok}\n{TARGETS}")).is_ok()
            );
        }
    }

    #[test]
    fn router_rejects_unknown_router_profile() {
        let err = router_err(&format!("[router]\nprofile = \"nope\"\n{TARGETS}"));
        assert!(err.contains("nope"));
    }

    #[test]
    fn target_profile_uses_target_model() {
        let c = Config::load_from_str(&format!("[router]\n{TARGETS}")).unwrap();
        let p = c.target_profile("local").unwrap();
        assert_eq!(p.model, "small");
        assert_eq!(p.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(p.name, "openrouter");
        assert!(c.target_profile("zzz").is_err());
    }
}
