# How agentalo works

agentalo is a small agent harness: a terminal UI, a client for
OpenAI-compatible chat APIs, and a loop that lets the model call tools. This
page explains how those pieces fit together, using the code as it is today.

| File | Role |
|---|---|
| `src/main.rs` | Parses arguments, builds the client, starts the two tasks |
| `src/app.rs` | The TUI: input, transcript, approvals, slash commands |
| `src/agent.rs` | The agent loop and the conversation history |
| `src/llm.rs` | Streaming `/chat/completions` client and the `Message` types |
| `src/policy.rs` | Decides whether a command runs, asks or is refused |
| `src/tools.rs` | Tool schemas and tool execution (`read_file`, `bash`) |
| `src/config.rs` | Profiles (base URL, model, where the API key comes from) |
| `src/oauth.rs`, `src/keychain.rs` | OpenRouter sign-in and key storage ([ADR 1](adr/0001-openrouter-sign-in-with-keychain.md)) |
| `src/context.rs` | Context window lookup, the usage breakdown and the status-line gauge ([ADR 3](adr/0003-context-usage-and-window-discovery.md)) |
| `src/instructions.rs` | Finds the project's `AGENTS.md` files and words them for the system prompt ([ADR 4](adr/0004-agents-md-instructions.md)) |
| `src/state.rs` | The last model used in each profile, kept between sessions |
| `src/telemetry.rs` | Optional tracing to Langfuse over OpenTelemetry ([ADR 2](adr/0002-langfuse-tracing-over-otel.md)) |

## 1. Two tasks, two channels

The UI and the agent run as separate tokio tasks. They never share state. They
talk only through two channels: commands go one way, events come back.

```mermaid
flowchart LR
    subgraph UI["UI task (app.rs)"]
        Keys[keyboard] --> App
        App --> Screen[ratatui render]
    end

    subgraph AG["Agent task (agent.rs)"]
        Agent -->|stream_chat| LLM[llm::Client]
        Agent -->|execute| Tools[tools.rs]
        Agent -.->|spans| Tel[telemetry.rs]
        Agent -.->|last model| Store[state.rs]
    end

    App -- "Cmd: User, SetModel, SetProfile, Login, Clear, Context" --> Agent
    Agent -- "UiEvent: deltas, ToolCall, ToolResult, Approval, Usage, ContextWindow, ContextUsed, ContextReport, TurnDone" --> App
    LLM -- "AssistantDelta / ReasoningDelta" --> App
    Tools -- "Approval { purpose, reason, expires, oneshot reply }, ApprovalExpired" --> App
    LLM <-->|HTTPS + SSE| Provider[(OpenRouter / ...)]
    Tel -.->|OTLP over HTTP, batched| Langfuse[(Langfuse)]
    Store -.-> File[(state.toml)]
```

The dotted parts are side effects: tracing (section 6) and the remembered
model (section 7). Neither can stop a turn or stop agentalo from starting.

- `Cmd` (UI → agent) and `UiEvent` (agent → UI) are both defined in
  `agent.rs`.
- The UI loop (`app::run`) waits on keyboard events, agent events and a
  spinner tick at the same time, and redraws after each one.
- Approval is a request with a reply: when the policy says ask, `bash`
  sends a `UiEvent::Approval` with what the model says the command does, the reason
  for asking and a `oneshot::Sender<bool>`, and waits.
  Pressing `y` or `n` in the UI sends the answer back over that oneshot. With no
  answer in time, `bash` sends `ApprovalExpired` and gives the model an error
  that says to try something else.
- Each user message comes with a `CancellationToken`. Esc or Ctrl-C in the UI
  cancels it, and every await in the turn (HTTP request, stream read,
  approval, running command) watches it.

## 2. One turn

A **turn** starts with one user message and ends when the model replies
without asking for any tools. Inside a turn the harness may call the model
several times; each call is a **step**.

```mermaid
sequenceDiagram
    actor U as You
    participant App as App (UI task)
    participant A as Agent
    participant L as llm::Client
    participant P as Provider
    participant T as tools

    U->>App: type message, Enter
    App->>A: Cmd::User { text, cancel }
    A->>A: messages.push(User)
    loop each step (at most 25)
        A->>L: stream_chat(messages, tool_defs)
        L->>P: POST /chat/completions (the whole history)
        P-->>L: SSE chunks
        L-->>App: AssistantDelta / ReasoningDelta (live)
        L->>A: AssistantTurn { content, tool_calls, usage }
        A->>A: messages.push(Assistant)
        alt no tool calls
            A-->>App: TurnDone
        else tool calls
            loop each call
                A-->>App: ToolCall { name, summary }
                A->>T: execute(name, args)
                opt bash, when the policy says ask
                    T-->>App: Approval { purpose, reason, reply }
                    U->>App: y / n
                    App-->>T: reply.send(bool)
                end
                T->>A: ToolOutput { text, is_error }
                A-->>App: ToolResult
                A->>A: messages.push(Tool { tool_call_id })
            end
        end
    end
```

The same loop as a flowchart, with the edge cases from `Agent::run_turn`:

```mermaid
flowchart TD
    Start(["Cmd::User"]) --> PushUser[push User message]
    PushUser --> Step{"fewer than 25 steps?"}
    Step -- no --> Bail["error: stopped after 25 steps"]
    Step -- yes --> Call[stream_chat with full history]
    Call --> Parse["parse the JSON arguments of each tool call"]
    Parse --> Bad{invalid JSON?}
    Bad -- yes --> Fix["store '{}' as the arguments in history,<br/>tool result says the JSON is invalid"]
    Bad -- no --> PushA
    Fix --> PushA[push Assistant message with tool_calls]
    PushA --> Any{any tool calls?}
    Any -- no --> Done([turn done])
    Any -- yes --> Exec[run each tool, push a Tool message per call]
    Exec --> Step

    Call -. cancelled or error .-> Repair
    Exec -. cancelled .-> Repair
    Bail --> Repair["repair_history: add an error result<br/>for every unanswered tool call"]
    Repair --> Done
```

Things worth noticing:

- **The model decides when the turn ends.** The harness keeps looping while
  the model keeps asking for tools. `MAX_STEPS` is only a safety limit.
- **Tool errors are data, not exceptions.** A failing command, a missing file
  or an unknown tool comes back as a `ToolOutput` with `is_error: true`, and
  the model reads it like any other result. `execute` returns `Err` only when
  you cancel.
- **Every tool call needs a result.** APIs reject a history in which an
  assistant tool call has no matching `tool` message. That's why
  `repair_history` runs after every turn, and why broken arguments are kept as
  `{}` instead of being dropped.

## 3. The "stateless" model

The model keeps no memory between requests. Every step sends **the whole
conversation** again, and the provider handles it as if it had never seen
it. All the state lives in one place: `Agent.messages: Vec<Message>`.

```mermaid
flowchart LR
    subgraph S1["Step 1 request"]
        direction TB
        a1[System] --- a2[User: fix the test]
    end
    subgraph S2["Step 2 request"]
        direction TB
        b1[System] --- b2[User] --- b3["Assistant: tool_calls = bash(cargo test)"] --- b4["Tool: test output"]
    end
    subgraph S3["Step 3 request"]
        direction TB
        c1[System] --- c2[User] --- c3[Assistant] --- c4[Tool] --- c5["Assistant: read_file(src/x.rs)"] --- c6["Tool: file contents"]
    end
    S1 --> S2 --> S3
```

What one request contains (`llm.rs`, `stream_chat`):

```json
{
  "model": "qwen3:4b",
  "messages": [ /* every Message so far, System first */ ],
  "tools": [ /* tools::definitions(): JSON schemas */ ],
  "stream": true,
  "stream_options": { "include_usage": true },
  "usage": { "include": true }
}
```

The message types (`llm::Message`) are the OpenAI chat format:

| Role | Holds | Added by |
|---|---|---|
| `system` | Instructions, OS, working directory, the project's `AGENTS.md` files | `Agent::reset`, at startup and on `/clear` |
| `user` | What you typed | `run_turn` |
| `assistant` | Text and/or `tool_calls` (id, name, JSON arguments) | `run_turn`, after each step |
| `tool` | The result for one `tool_call_id` | `run_turn`, after each tool runs |

Consequences:

- **Cost and latency grow with every step.** Step 10 pays again for the input
  of steps 1–9. The `Usage` event shows `prompt_tokens` growing. Providers
  that cache prompts help with this, but the harness still sends everything.
- **The context window is a hard limit.** Once the history is larger than the
  model's context, the request fails or the server silently cuts off the
  start. Nothing in agentalo manages this: the status-line gauge and
  `/context` show how full the window is, and you decide when to `/clear`
  ([ADR 3](adr/0003-context-usage-and-window-discovery.md)). Tool output is capped at
  30,000 bytes per result, but the total isn't capped.
- **Editing history changes what the model "remembers".** `/clear`
  drops everything and builds the system prompt again, reading the
  `AGENTS.md` files afresh. The model has no other record. `repair_history` adds results the
  model never actually got. Rewriting broken arguments to `{}` changes the
  past.
- **Not everything that streams in is kept.** Reasoning deltas are shown in
  the UI but never added to `messages`, so the model doesn't see its earlier
  reasoning on the next step.
- **There are two copies of the conversation.** The UI keeps its own
  `entries` for display, built from events. The agent's `messages` is what
  the model sees. They can disagree; for example, errors and info lines exist
  only in the UI.
- **The conversation is not saved to disk.** Quitting loses it. The only
  thing kept between sessions is the last model of each profile
  (section 7). The system prompt, including the `AGENTS.md` files, is built
  when the agent starts and on `/clear`, so edits to those files don't reach
  a conversation already under way.

## 4. How tools are plugged in

A tool is three pieces in `tools.rs`, all matched by name:

```mermaid
flowchart LR
    Def["definitions()<br/>JSON schema: name, description, parameters"] -->|sent in every request| Model((model))
    Model -->|"tool_call: name + JSON args"| Agent
    Agent --> Sum["summarize(name, args)<br/>one line for the transcript"]
    Agent --> Exec["execute(name, args, events, cancel)"]
    Exec -->|"'read_file'"| RF[read_file]
    Exec -->|"'bash'"| BA[bash]
    Exec -->|anything else| Unknown["error: unknown tool"]
    RF --> Out[ToolOutput]
    BA --> Out
    Unknown --> Out
    Out -->|"Message::Tool { tool_call_id, content }"| Agent
```

- **The model only sees the schema.** Its idea of a tool comes from the name,
  the description and the parameter descriptions. Changing a description
  changes how the model uses the tool, with no code change.
- **Arguments arrive as a JSON string** and are parsed in `run_turn`. Each
  tool then checks its own fields (`args["path"].as_str()`) and returns an
  error result if one is missing.
- **Adding a tool** means adding a schema to `definitions()`, a match arm in
  `execute()`, optionally a case in `summarize()`, and updating the "Available
  tools" list in the unknown-tool error.

What the two tools do to stay safe and useful:

| | `read_file` | `bash` |
|---|---|---|
| Policy | refuses paths outside the start directory | runs, asks via `UiEvent::Approval`, or refuses ([ADR 5](adr/0005-command-policy.md)) |
| Limits | 400 lines by default, 500 chars per line, `offset` to page | 120 s timeout, killed on cancel |
| Output | numbered lines, with a hint when there is more | stdout, `[stderr]`, `[exit code N]` |
| Cap | 30,000 bytes per result, with a truncation note | same |
| Other | errors for non-UTF-8 files and offsets past the end | stdin closed; env vars that look like secrets are removed |

## 5. Streaming

`stream_chat` reads server-sent events (`data: {json}` lines, ending with
`data: [DONE]`) and feeds each chunk to an `Accumulator`:

- Text deltas are appended to `content` and forwarded to the UI right away.
- Reasoning deltas (`reasoning` or `reasoning_content`) go only to the UI.
- Tool calls arrive in fragments keyed by `index`: first the id and name,
  then the JSON arguments in pieces. The accumulator joins them. Servers
  that leave out `index` are handled by starting a new call whenever a new id
  appears.
- The last chunk carries `usage` (tokens, and cost on OpenRouter).
- `finish()` fills in missing ids and empty arguments (`{}`) so the history
  is always valid.

The UI shows text as it arrives, but the agent loop works only with the
finished `AssistantTurn`. No tool runs until the whole reply is in.

## 6. Tracing

When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, `telemetry.rs`
sends OpenTelemetry spans to Langfuse (`LANGFUSE_BASE_URL`, default
`http://localhost:3000`). Without them every tracing call is a no-op: the
`Telemetry` handle holds `None`, and `Turn`, `Generation` and `ToolSpan` do
nothing. The agent code is the same either way. Why it's built this way is in
[ADR 2](adr/0002-langfuse-tracing-over-otel.md).

The spans follow the turn from section 2:

```mermaid
flowchart TD
    Session["Langfuse session<br/>(one per agentalo run)"] --> T1["trace: turn<br/>input: your message · output: final reply"]
    Session --> T2["trace: turn ..."]
    T1 --> G1["generation: step 1<br/>model, full request, reply, tokens, cost"]
    T1 --> B["tool: bash<br/>arguments, result"]
    B --> AP["approval<br/>approved / declined / timed out, time waited"]
    T1 --> G2["generation: step 2"]
```

| Span | Opened by | Ends |
|---|---|---|
| `turn` (a trace) | `Cmd::User` in `Agent::run`: `telemetry.turn(&text)` | `turn.finish(outcome)` after `repair_history` |
| `step N` (generation) | each loop step in `run_turn`, before `stream_chat` | `finish(&AssistantTurn)`, or `fail` on an error |
| tool name (tool) | each tool call, `trace.tool(name, raw_args)` | `finish(&ToolOutput)` |
| `approval` | `ToolSpan::finish`, from the times in `ToolOutput.approval` | when you answered |

- **The generation input is the whole request** (`Client::request_body`):
  the same messages and tool schemas the provider gets. Section 3's growing
  history is visible step by step.
- **The request body is built only when tracing is on.** `generation` takes
  a closure, so a disabled trace never serializes the history.
- **Outcomes map to levels.** A finished turn is `DEFAULT`, a cancelled turn
  or one stopped after 25 steps is `WARNING`, and an error is `ERROR`. A
  declined or unanswered bash command is `WARNING` on its tool span, since
  that is up to you and not a failure.
- **The approval wait is its own span**, so a `bash` span that took 30
  seconds shows how much of that was you deciding and how much was the
  command.
- **Export happens in the background** in batches. Export failures are never
  printed, so they can't draw over the TUI; a missing trace is the only
  symptom. Quitting waits up to 2 seconds for the last batch.

## 7. Profiles, models and what's remembered

A profile (`config.rs`) is a base URL, a model and a way to get the API key.
`openrouter` is built in and is the default; the config file can add
profiles, replace `openrouter`, and set `default_profile`.

Each profile also has a remembered model: the last one you used in it, kept
in `$XDG_STATE_HOME/agentalo/state.toml` (default
`~/.local/state/agentalo/state.toml`) by `state::Store`:

```toml
[last_model]
openrouter = "anthropic/claude-sonnet-4"
```

Which model a profile starts with:

```mermaid
flowchart TD
    Start(["launch, or /profile name"]) --> Flag{"--model given?<br/>(launch only)"}
    Flag -- yes --> UseFlag[use it]
    Flag -- no --> Mem{"remembered model<br/>for this profile?"}
    Mem -- yes --> UseMem[use it]
    Mem -- no --> UseCfg["use the profile's configured model"]
    UseFlag --> Save["save it as the profile's last model"]
    UseMem --> Save
    UseCfg --> Save
```

- **It is saved as soon as it's in use:** at launch in `main`, and in the
  agent after `/model` and after a successful `/profile`
  (`Agent::remember_model`). A crash doesn't lose it.
- **Only the model is remembered, not the profile.** `--profile` or
  `default_profile` still picks the profile.
- **The remembered model wins over the config.** Changing `model` in the
  config has no effect on a profile that already has a remembered model.
  `/model <name>` or deleting `state.toml` resets it.
- **The state file can never stop agentalo.** A missing or unparseable file
  means nothing is remembered. A failed write shows an error line and the
  session carries on. Writes go to a temporary file that is renamed over
  the old one, so a crash can't leave half a file.
- `/profile` with no name lists every profile with the model it would use,
  remembered or configured.
