# agentalo

A small agent harness in Rust: a `ratatui` TUI, a streaming client for
OpenAI-compatible APIs, and a tool loop with `read_file` and `bash`. Each
`bash` command needs your approval before it runs.

## Run it

**Local (Ollama)**

```sh
brew install ollama
OLLAMA_CONTEXT_LENGTH=16384 ollama serve   # the default context is too small for an agent
ollama pull qwen3:4b                       # in another terminal
cargo run
```

**Hosted (OpenRouter)**

```sh
export OPENROUTER_API_KEY=sk-or-...
cargo run -- --profile openrouter
cargo run -- -p openrouter -m qwen/qwen3-coder:free   # free tier, rate-limited
```

## Keys and commands

| | |
|---|---|
| Enter | send |
| y / n | approve or decline a bash command |
| Esc, Ctrl-C | cancel the current turn (Ctrl-C when idle quits) |
| PgUp/PgDn, ↑/↓, End | scroll the transcript |
| `/model <name>` | switch model |
| `/profile [name]` | switch profile, or list them |
| `/clear` | new conversation |

## Config

Optional. agentalo uses the first of `$AGENTALO_CONFIG`, `./agentalo.toml` (in the
directory you start it from) and `~/.config/agentalo/config.toml`. Profiles
defined here replace built-in ones of the same name.

```toml
default_profile = "openrouter"

[profiles.openrouter]
base_url = "https://openrouter.ai/api/v1"
model = "qwen/qwen3-coder"
api_key_cmd = "op read op://Private/OpenRouter/credential"

[profiles.lmstudio]
base_url = "http://localhost:1234/v1"
model = "qwen3-4b"
```

### API keys

A profile gets its key in one of two ways:

- `api_key_cmd` (recommended): a command that prints the key. agentalo runs
  it at startup, before the TUI opens, and again on `/profile`. The key stays
  in agentalo's memory and is never put in an environment variable.
  - 1Password: `op read op://<vault>/<item>/<field>`. Install the CLI
    (`brew install 1password-cli`) and turn on Settings → Developer →
    "Integrate with 1Password CLI" so it unlocks with Touch ID. In the app,
    open the item's field menu and choose "Copy Secret Reference" to get the
    exact reference.
  - macOS Keychain: `security find-generic-password -s openrouter -w`.
- `api_key_env`: the name of an environment variable that holds the key.

The `bash` tool removes environment variables that look like credentials
(`*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`, `*CREDENTIAL*`, `OP_*`)
before running a command. This way the model can't print them into the
conversation.

## Layout

- `src/main.rs`: arguments, startup, terminal setup
- `src/config.rs`: profiles and the config file
- `src/llm.rs`: OpenAI-compatible streaming client (SSE parsing, putting tool calls back together)
- `src/agent.rs`: the agent loop: model → tools → model, cancellation, history repair
- `src/tools.rs`: tool schemas and implementations
- `src/app.rs`: the TUI

To add a tool, add its schema in `tools::definitions()` and a branch in `tools::execute()`.

## Development

A pre-commit hook checks formatting (`cargo fmt --check`) and lints
(`cargo clippy --all-targets -- -D warnings`). Turn it on once per clone:

```sh
git config core.hooksPath .githooks
```

If it fails on formatting, run `cargo fmt` and stage the result.
