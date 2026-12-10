//! The OpenRouter key lives in the macOS login Keychain, driven through
//! `/usr/bin/security`. Reads and deletes pass only service and account in
//! argv; writes feed the command line (with the key) to `security -i` on
//! stdin, so the key never shows up in `ps` or an environment.

use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

pub const SERVICE: &str = "agentalo";

/// Context for a failed save right after a successful sign-in.
pub const NOT_SAVED: &str = "a key labelled agentalo was created on OpenRouter but not saved; revoke it at https://openrouter.ai/keys";

const SECURITY: &str = "/usr/bin/security";
/// Exit status of `security` when the item does not exist.
const NOT_FOUND: i32 = 44;

pub fn get(account: &str) -> Result<Option<String>> {
    get_in(SERVICE, account)
}

pub fn set(account: &str, key: &str) -> Result<()> {
    set_in(SERVICE, account, key)
}

pub fn delete(account: &str) -> Result<bool> {
    delete_in(SERVICE, account)
}

fn get_in(service: &str, account: &str) -> Result<Option<String>> {
    let output = match Command::new(SECURITY)
        .args(["find-generic-password", "-s", service, "-a", account, "-w"])
        .stdin(Stdio::null())
        .output()
    {
        Ok(o) => o,
        // No `security` binary (not macOS): there is no Keychain to read.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).context("could not run security"),
    };
    match output.status.code() {
        Some(0) => {
            let key = String::from_utf8(output.stdout).context("Keychain item is not text")?;
            Ok(Some(key.trim().to_owned()))
        }
        Some(NOT_FOUND) => Ok(None),
        _ => bail!(
            "reading the Keychain failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ),
    }
}

fn set_in(service: &str, account: &str, key: &str) -> Result<()> {
    let line = add_command(service, account, key)?;
    let mut child = Command::new(SECURITY)
        .arg("-i")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("could not run security")?;
    let mut stdin = child.stdin.take().context("no stdin for security")?;
    let written = stdin.write_all(line.as_bytes());
    drop(stdin); // EOF ends the interactive session
    let output = child
        .wait_with_output()
        .context("security did not finish")?;
    if !output.status.success() {
        bail!(
            "writing the Keychain failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    written.context("could not send the command to security")?;
    Ok(())
}

fn delete_in(service: &str, account: &str) -> Result<bool> {
    let output = Command::new(SECURITY)
        .args(["delete-generic-password", "-s", service, "-a", account])
        .stdin(Stdio::null())
        .output()
        .context("could not run security")?;
    match output.status.code() {
        Some(0) => Ok(true),
        Some(NOT_FOUND) => Ok(false),
        _ => bail!(
            "deleting from the Keychain failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ),
    }
}

/// One line for `security -i`. Keys are limited to characters that need no
/// quoting, which covers OpenRouter's `sk-or-v1-<hex>` keys.
fn add_command(service: &str, account: &str, key: &str) -> Result<String> {
    if key.is_empty()
        || !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        bail!("refusing to store a key with unexpected characters");
    }
    Ok(format!(
        "add-generic-password -U -s {service} -a {account} -w {key}\n"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_command_builds_security_line() {
        assert_eq!(
            add_command("agentalo", "openrouter", "sk-or-v1-abc123").unwrap(),
            "add-generic-password -U -s agentalo -a openrouter -w sk-or-v1-abc123\n"
        );
    }

    #[test]
    fn add_command_rejects_unsafe_keys() {
        for bad in ["", "has space", "quote\"", "new\nline", "semi;colon"] {
            assert!(
                add_command("agentalo", "openrouter", bad).is_err(),
                "{bad:?}"
            );
        }
    }

    // Touches the real login keychain under a throwaway service; run with --ignored.
    #[test]
    #[ignore]
    fn roundtrip_in_real_keychain() {
        let svc = "agentalo-test";
        let _ = delete_in(svc, "t");
        assert_eq!(get_in(svc, "t").unwrap(), None);
        set_in(svc, "t", "sk-one").unwrap();
        set_in(svc, "t", "sk-two").unwrap(); // -U updates in place
        assert_eq!(get_in(svc, "t").unwrap().as_deref(), Some("sk-two"));
        assert!(delete_in(svc, "t").unwrap());
        assert!(!delete_in(svc, "t").unwrap());
    }
}
