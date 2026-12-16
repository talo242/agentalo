# agentalo

A small agent harness in Rust: a `ratatui` TUI, a streaming client for
OpenAI-compatible APIs, and a tool loop with `read_file` and `bash`. Each
`bash` command needs your approval before it runs.

![preview](docs/preview.png)

## Run it

agentalo talks to OpenRouter.

```sh
cargo run -- login                 # sign in in the browser; saves the key to the Keychain
cargo run
cargo run -- -m qwen/qwen3-coder:free   # free tier, rate-limited
```

Instead of `login`, you can set `OPENROUTER_API_KEY`. `cargo run -- logout`
removes the saved key from the Keychain; to revoke the key itself, go to
https://openrouter.ai/keys.

## Keys and commands

| | |
|---|---|
| Enter | send |
| y / n | approve or decline a bash command |
| Esc, Ctrl-C | cancel the current turn (Ctrl-C when idle quits) |
| PgUp/PgDn, ↑/↓, End | scroll the transcript |
| `/model <name>` | switch model (remembered for the profile) |
| `/profile [name]` | switch profile, or list them |
| `/route [on\|off]` | show routing, or switch it on or off |
| `/login` | sign in to OpenRouter (saves the key to the Keychain) |
| `/clear` | new conversation |

## Config

Optional. agentalo uses the first of `$AGENTALO_CONFIG`, `./agentalo.toml` (in the
directory you start it from) and `~/.config/agentalo/config.toml`. Profiles
defined here replace built-in ones of the same name.

```toml
default_profile = "lmstudio"

[profiles.lmstudio]
base_url = "http://localhost:1234/v1"
model = "qwen3-4b"
api_key_env = "LMSTUDIO_API_KEY"
```

The built-in `openrouter` profile reads its key from the Keychain and falls
back to `OPENROUTER_API_KEY`. A profile in the config file replaces the
built-in one wholesale, so a custom `[profiles.openrouter]` must set
`api_key_keychain = "openrouter"` itself to use the saved key.

Each profile starts with the last model you used in it (`/model` or
`--model`), not its configured `model`. agentalo keeps these in
`~/.local/state/agentalo/state.toml` (or under `$XDG_STATE_HOME`). Delete
the file to go back to the configured models.

### Router

Optional. With a `[router]` section, agentalo asks Jev before each turn
whether it should go to a local or a cloud model. See
[ADR 4](docs/adr/0004-route-each-turn-with-jev.md).

```toml
[router]
model = "typesafe/jev-1.14"
profile = "openrouter"      # base URL and key used to call the decisions API
mode = "yes_no"             # or "choice"
threshold = 0.5             # yes_no only
recent_messages = 6         # earlier messages Jev sees with the new one
fallback = "cloud"          # target used when Jev gives no decision

[router.targets.local]
profile = "lmstudio"
model = "qwen3-4b"
description = "qwen3-4b running locally: fast and free; fine for chit-chat, quick facts and tiny single-file edits; unreliable at multi-step tool use"

[router.targets.cloud]
profile = "openrouter"
model = "qwen/qwen3-coder"
description = "qwen/qwen3-coder on OpenRouter: solid coding model, good at tool use and multi-file changes, cheap"
```

In `yes_no` mode Jev is asked whether `local` is good enough. A yes with a
probability at or above `threshold` goes to `local`, anything else to `cloud`.
In `choice` mode Jev picks one of the targets. If Jev gives no decision, the
`fallback` target is used. The descriptions are what Jev routes on, so tune
them. Each target uses its own `model`, not the profile's remembered one. The
config is checked at load time: every profile must exist, `fallback` must name
a target, `yes_no` needs targets `local` and `cloud`, and `choice` needs at
least two targets. `/route` shows the mode and targets, and `/route on` or
`/route off` switches routing. `/model` and `/profile` turn routing off.

### API keys

A profile gets its key from:

- `api_key_keychain`: the account name of a macOS Keychain item with service
  `agentalo`. `agentalo login` saves the OpenRouter key as account
  `openrouter`. If no key is found, agentalo says the profile is not signed
  in and to run `agentalo login`.
- `api_key_cmd`: a command that prints the key. agentalo runs it at startup,
  before the TUI opens, and again on `/profile`. With routing on, it also runs
  the first time each target (and the router profile) is used, and after
  `/login`, so a Touch ID or 1Password prompt can appear mid-session. The key
  stays in agentalo's memory and is never put in an environment variable. For
  example, from the Keychain: `security find-generic-password -s openrouter -w`.
  Use it on its own, not together with `api_key_keychain` or `api_key_env`.
- `api_key_env`: the name of an environment variable that holds the key.

`api_key_keychain` and `api_key_env` can be combined: the Keychain is tried
first, then the variable.

The `bash` tool removes environment variables that look like credentials
(`*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`, `*CREDENTIAL*`, `OP_*`)
before running a command. This way the model can't print them into the
conversation.

## Layout

- `src/main.rs`: arguments, startup, terminal setup
- `src/config.rs`: profiles and the config file
- `src/state.rs`: the last model used in each profile, kept between sessions
- `src/keychain.rs`: reads, saves and deletes the key in the macOS Keychain
- `src/oauth.rs`: OpenRouter browser sign-in (OAuth with PKCE)
- `src/llm.rs`: OpenAI-compatible streaming client (SSE parsing, putting tool calls back together)
- `src/agent.rs`: the agent loop: model → tools → model, cancellation, history repair
- `src/tools.rs`: tool schemas and implementations
- `src/app.rs`: the TUI

To add a tool, add its schema in `tools::definitions()` and a branch in `tools::execute()`.

[docs/architecture.md](docs/architecture.md) explains, with diagrams, how the
agent loop, the tools and the conversation history work.

## Development

A pre-commit hook checks formatting (`cargo fmt --check`) and lints
(`cargo clippy --all-targets -- -D warnings`). Turn it on once per clone:

```sh
git config core.hooksPath .githooks
```

If it fails on formatting, run `cargo fmt` and stage the result.

CI (`.github/workflows/ci.yml`) runs the same checks plus `cargo test` on
every pull request and every push to `main`, with `--locked` so an outdated
`Cargo.lock` fails the build.
