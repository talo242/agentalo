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
| `src/tools.rs` | Tool schemas and tool execution (`read_file`, `bash`) |
| `src/config.rs` | Profiles (base URL, model, where the API key comes from) |
| `src/oauth.rs`, `src/keychain.rs` | OpenRouter sign-in and key storage ([ADR 1](adr/0001-openrouter-sign-in-with-keychain.md)) |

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
    end

    App -- "Cmd: User, SetModel, SetProfile, Login, Clear" --> Agent
    Agent -- "UiEvent: deltas, ToolCall, ToolResult, Approval, Usage, TurnDone" --> App
    LLM -- "AssistantDelta / ReasoningDelta" --> App
    Tools -- "Approval { oneshot reply }" --> App
    LLM <-->|HTTPS + SSE| Provider[(Ollama / OpenRouter / ...)]
```

- `Cmd` (UI → agent) and `UiEvent` (agent → UI) are both defined in
  `agent.rs`.
- The UI loop (`app::run`) waits on keyboard events, agent events and a
  spinner tick at the same time, and redraws after each one.
- Approval is a request with a reply: `bash` sends a `UiEvent::Approval`
  carrying a `oneshot::Sender<bool>` and waits. Pressing `y` or `n` in the UI
  sends the answer back over that oneshot.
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
                opt bash
                    T-->>App: Approval { reply }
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
| `system` | Instructions, OS, working directory | `Agent::new`, once |
| `user` | What you typed | `run_turn` |
| `assistant` | Text and/or `tool_calls` (id, name, JSON arguments) | `run_turn`, after each step |
| `tool` | The result for one `tool_call_id` | `run_turn`, after each tool runs |

Consequences:

- **Cost and latency grow with every step.** Step 10 pays again for the input
  of steps 1–9. The `Usage` event shows `prompt_tokens` growing. Providers
  that cache prompts help with this, but the harness still sends everything.
- **The context window is a hard limit.** Once the history is larger than the
  model's context, the request fails or the server silently cuts off the
  start. Nothing in agentalo manages this yet. Tool output is capped at
  30,000 bytes per result, but the total isn't capped.
- **Editing history changes what the model "remembers".** `/clear` is
  `messages.truncate(1)`: it keeps the system prompt and drops everything
  else, and the model has no other record. `repair_history` adds results the
  model never actually got. Rewriting broken arguments to `{}` changes the
  past.
- **Not everything that streams in is kept.** Reasoning deltas are shown in
  the UI but never added to `messages`, so the model doesn't see its earlier
  reasoning on the next step.
- **There are two copies of the conversation.** The UI keeps its own
  `entries` for display, built from events. The agent's `messages` is what
  the model sees. They can disagree; for example, errors and info lines exist
  only in the UI.
- **Nothing is saved to disk.** Quitting loses the conversation. The system
  prompt, including the working directory, is built once when the agent
  starts.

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
| Approval | none | every command, via `UiEvent::Approval` |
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
