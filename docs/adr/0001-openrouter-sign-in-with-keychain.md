# 1. Sign in to OpenRouter with OAuth and keep the key in the macOS Keychain

- Status: accepted
- Date: 2026-12-10

## Context

The OpenRouter key came from 1Password through `api_key_cmd = "op read …"`.
That made agentalo depend on the `op` CLI and its sign-in on every start.

OpenRouter's OAuth is a PKCE flow that ends in a regular, long-lived API key
(no access/refresh tokens). Localhost callbacks are allowed on any port. So
"signing in" still means storing a key somewhere.

## Decision

- `agentalo login` (and `/login` in the TUI) runs the PKCE flow: random
  verifier and state, a one-shot listener on `127.0.0.1:<random port>`,
  browser opened to `openrouter.ai/auth` with `key_label=agentalo`, code
  exchanged at `POST /api/v1/auth/keys`. 5-minute timeout.
- The key goes in the macOS Keychain as a generic password, service
  `agentalo`, account `openrouter`, written and read by shelling out to
  `/usr/bin/security`. Writes go through `security -i` on stdin so the key
  never appears in argv.
- Profiles gain `api_key_keychain = "<account>"`. The built-in `openrouter`
  profile uses it, falling back to `$OPENROUTER_API_KEY`. `api_key_cmd` and
  `api_key_env` stay for other providers.
- `agentalo logout` deletes the Keychain item; revoking the key itself is
  done on openrouter.ai.

## Alternatives considered

- **`keyring` crate:** cross-platform and native, but the Keychain trusts the
  binary that created the item. An unsigned agentalo changes on every
  `cargo build`, so it would prompt after each rebuild. Apple's signed
  `security` binary never changes, so it never prompts.
- **Key in a file under `~/.config/agentalo`:** no prompts, but plaintext on
  disk.
- **Keep `api_key_cmd` with 1Password:** the dependency we wanted to drop.

## Consequences

- No prompts on normal startup; sign in once.
- macOS only for Keychain storage; other platforms keep using `api_key_env`.
- The key is long-lived until it expires or is revoked; agentalo doesn't
  refresh or rotate it.
- The model's `bash` tool could run `security find-generic-password … -w`.
  Every bash command needs user approval, so this is the same exposure
  `op read` had.
- `/login` occupies the agent loop while waiting for the browser (up to
  5 minutes); Esc cancels it. The key exchange times out after 30 seconds.
