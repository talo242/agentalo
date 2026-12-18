# agentalo

A small agent harness in Rust: a `ratatui` TUI, a streaming client for
OpenAI-compatible APIs, and a tool loop with `read_file` and `bash`. Simple
read-only commands run right away; the rest need your approval.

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
| `/login` | sign in to OpenRouter (saves the key to the Keychain) |
| `/context` | show how full the context window is, and what fills it |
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
context_window = 32768 # optional
```

The built-in `openrouter` profile reads its key from the Keychain and falls
back to `OPENROUTER_API_KEY`. A profile in the config file replaces the
built-in one wholesale, so a custom `[profiles.openrouter]` must set
`api_key_keychain = "openrouter"` itself to use the saved key.

Each profile starts with the last model you used in it (`/model` or
`--model`), not its configured `model`. agentalo keeps these in
`~/.local/state/agentalo/state.toml` (or under `$XDG_STATE_HOME`). Delete
the file to go back to the configured models.

### Context window

The status line shows how much of the model's context window the
conversation uses, and `/context` breaks it down. agentalo takes the window
from the first of these that gives a number:

1. `context_window` in the profile, in tokens.
2. OpenRouter's model list, for the OpenRouter profile.
3. For other servers, the context LM Studio has loaded or Ollama is running.

A model's maximum is never used, because local servers usually load a model
with less. An unloaded local model shows `?` until it loads, which is usually
after your first message. Set `context_window` to skip the lookup. See
[ADR 3](docs/adr/0003-context-usage-and-window-discovery.md).

### AGENTS.md

agentalo adds the project's [`AGENTS.md`](https://agents.md) files to the
system prompt. It reads the one at the root of the git repository and any in
the folders from there down to where you started it. Outside a repository, it
reads only the one in the starting directory. If files conflict, the closest
one wins, and your own messages win over all of them.

The transcript shows which files were loaded and roughly how big they are.
They are sent with every request and count as "system prompt" in `/context`.
After editing one, use `/clear` to load it again.

The text goes to the model as instructions, so check `AGENTS.md` before
running agentalo in a repository you don't trust. If Langfuse tracing is on,
the text is also recorded in the traces. See
[ADR 4](docs/adr/0004-agents-md-instructions.md).

### Command policy

Before running a `bash` command, agentalo checks what it does:

- **Runs:** simple read-only commands, such as `ls`, `cat`, `rg`, `find` and
  `git status`, alone or combined with `|`, `&&`, `||` and `;`.
  `2>/dev/null`, `2>&1`, `echo $?` and a `cd` to the folder you started
  agentalo in are fine too.
- **Asks:** everything else, including other redirects and `$`, unquoted
  wildcards and flags it doesn't know.
  You see what the model says the command does, and why agentalo didn't just
  run it. The first is the model's claim, so check it against the command.
- **Refuses:** commands that name a path outside the directory you started
  agentalo in. `read_file` has the same limit. To work elsewhere, start
  agentalo there.

Add your own rules in `~/.config/agentalo/config.toml`. Each one matches the
leading words of a command; `deny` wins over `ask`, and `ask` over `allow`:

```toml
[policy]
allow = ["cargo test", "cargo check"]
ask = ["git show"]
deny = ["git push", "rm -rf"]
ask_timeout = 120 # seconds; 0 waits forever
```

If you don't answer within `ask_timeout` (2 minutes by default), the command is
not run and the model is told to try something that doesn't need approval, or
to stop and say what it needs.

`[policy]` in `./agentalo.toml` is ignored, so a repository can't approve its
own commands.

This is not a sandbox: agentalo only sees the command's text. A script or a
build can still reach outside the directory once you approve or allow it. See
[ADR 5](docs/adr/0005-command-policy.md).

### API keys

A profile gets its key from:

- `api_key_keychain`: the account name of a macOS Keychain item with service
  `agentalo`. `agentalo login` saves the OpenRouter key as account
  `openrouter`. If no key is found, agentalo says the profile is not signed
  in and to run `agentalo login`.
- `api_key_cmd`: a command that prints the key. agentalo runs it at startup,
  before the TUI opens, and again on `/profile`. The key stays in agentalo's
  memory and is never put in an environment variable. For example, from the
  Keychain: `security find-generic-password -s openrouter -w`. Use it on its
  own, not together with `api_key_keychain` or `api_key_env`.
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
- `src/instructions.rs`: finds and reads the project's `AGENTS.md` files
- `src/policy.rs`: decides whether a command runs, asks or is refused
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
