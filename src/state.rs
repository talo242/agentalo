//! What agentalo remembers between sessions: the last model used in each profile.
//!
//! Kept in `$XDG_STATE_HOME/agentalo/state.toml` (default
//! `~/.local/state/agentalo/state.toml`), apart from the hand-written config.
//! A missing or unreadable file just means nothing is remembered.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::Profile;

#[derive(Debug, Default, Serialize, Deserialize)]
struct State {
    #[serde(default)]
    last_model: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct Store {
    /// `None` when there is nowhere to keep state (no `$HOME`): nothing is
    /// remembered and saving does nothing.
    path: Option<PathBuf>,
}

impl Store {
    #[cfg(test)]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self {
            path: Some(path.into()),
        }
    }

    pub fn default_location() -> Self {
        Self {
            path: path_from(std::env::var_os("XDG_STATE_HOME"), std::env::var_os("HOME")),
        }
    }

    pub fn last_model(&self, profile: &str) -> Option<String> {
        self.load().last_model.remove(profile)
    }

    /// Use the remembered model for this profile, if there is one.
    pub fn apply(&self, profile: &mut Profile) {
        if let Some(model) = self.last_model(&profile.name) {
            profile.model = model;
        }
    }

    pub fn remember(&self, profile: &str, model: &str) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let mut state = self.load();
        if state.last_model.get(profile).map(String::as_str) == Some(model) {
            return Ok(());
        }
        state
            .last_model
            .insert(profile.to_owned(), model.to_owned());
        write_atomically(path, &toml::to_string(&state)?)
            .with_context(|| format!("could not write {}", path.display()))
    }

    fn load(&self) -> State {
        self.path
            .as_deref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .and_then(|text| toml::from_str(&text).ok())
            .unwrap_or_default()
    }
}

/// `$XDG_STATE_HOME/agentalo/state.toml`, or `$HOME/.local/state/…` when that
/// is unset or empty (as the XDG spec says).
fn path_from(xdg: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    let base = match xdg.filter(|x| !x.is_empty()) {
        Some(xdg) => PathBuf::from(xdg),
        None => PathBuf::from(home.filter(|h| !h.is_empty())?).join(".local/state"),
    };
    Some(base.join("agentalo/state.toml"))
}

/// Write to a temporary file beside `path`, then rename it over `path`, so a
/// crash never leaves a half-written file.
fn write_atomically(path: &Path, text: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("toml.tmp.{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory for one test; the state file goes in a subfolder
    /// that does not exist yet.
    fn store(test: &str) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "agentalo-state-{test}-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let path = dir.join("agentalo/state.toml");
        (Store::at(&path), path)
    }

    fn profile(name: &str, model: &str) -> Profile {
        let mut p = crate::config::Config::load_from_str("")
            .unwrap()
            .profile("ollama")
            .unwrap();
        p.name = name.into();
        p.model = model.into();
        p
    }

    #[test]
    fn remember_then_last_model() {
        let (store, path) = store("roundtrip");
        store.remember("openrouter", "a/b").unwrap();
        assert!(path.exists());
        assert_eq!(store.last_model("openrouter").as_deref(), Some("a/b"));
        assert_eq!(store.last_model("ollama"), None);
    }

    #[test]
    fn remember_keeps_other_profiles() {
        let (store, _) = store("others");
        store.remember("openrouter", "a/b").unwrap();
        store.remember("ollama", "qwen3:8b").unwrap();
        store.remember("openrouter", "c/d").unwrap();
        assert_eq!(store.last_model("openrouter").as_deref(), Some("c/d"));
        assert_eq!(store.last_model("ollama").as_deref(), Some("qwen3:8b"));
    }

    #[test]
    fn missing_file_means_nothing_remembered() {
        let (store, _) = store("missing");
        assert_eq!(store.last_model("openrouter"), None);
    }

    #[test]
    fn corrupt_file_means_nothing_remembered() {
        let (store, path) = store("corrupt");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "last_model = [not toml").unwrap();
        assert_eq!(store.last_model("openrouter"), None);
        store.remember("openrouter", "a/b").unwrap();
        assert_eq!(store.last_model("openrouter").as_deref(), Some("a/b"));
    }

    #[test]
    fn apply_overrides_configured_model() {
        let (store, _) = store("apply");
        store.remember("ollama", "qwen3:8b").unwrap();
        let mut p = profile("ollama", "qwen3:4b");
        store.apply(&mut p);
        assert_eq!(p.model, "qwen3:8b");
    }

    #[test]
    fn apply_keeps_configured_without_memory() {
        let (store, _) = store("apply-none");
        let mut p = profile("ollama", "qwen3:4b");
        store.apply(&mut p);
        assert_eq!(p.model, "qwen3:4b");
    }

    #[test]
    fn pathless_store_is_inert() {
        let store = Store { path: None };
        store.remember("ollama", "x").unwrap();
        assert_eq!(store.last_model("ollama"), None);
    }

    #[test]
    fn path_from_env() {
        let s = |v: &str| Some(OsString::from(v));
        assert_eq!(
            path_from(s("/x"), s("/h")),
            Some(PathBuf::from("/x/agentalo/state.toml"))
        );
        assert_eq!(
            path_from(s(""), s("/h")),
            Some(PathBuf::from("/h/.local/state/agentalo/state.toml"))
        );
        assert_eq!(path_from(None, None), None);
    }
}
