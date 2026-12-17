# 3. Show context usage, and discover each model's window from its server

- Status: accepted
- Date: 2026-12-15

## Context

The goal is to know when to `/clear` before the conversation fills the
model's context window. That needs two numbers: how many tokens the
conversation uses now, and how many the model accepts.

The status line today shows `in` and `out` tokens summed over every model
call. Every call resends the whole history, so after a few tool calls `in`
counts the history many times over. It says nothing about context.

agentalo doesn't know any model's window. OpenRouter is the default profile,
and local servers (LM Studio, Ollama) are in regular use for experiments.

What would make this a failure even if it works: a bar that says there is
room when there isn't. A missing number is better than a wrong one.

## Decision

### How much is used

- Used = the larger of two numbers: the last model call's `prompt_tokens`
  plus an estimate of what was added to the history since that request (its
  assistant message and any tool results), and an estimate of the whole
  history and the tool definitions. When the estimate wins, or no call has
  reported usage yet (startup, after `/clear`), the count is shown with a `~`.
- `completion_tokens` is not part of it. It includes reasoning tokens, and
  reasoning is not sent back: a reply of a few words after 2,000 reasoning
  tokens would show the window as filling up when the history is tiny.
- The reported prompt count alone can't be trusted either. Servers like
  Ollama silently truncate a prompt that overflows the window and report the
  smaller count (a ~6.7k-token prompt to a 4096 window came back as 2050), so
  the gauge would say there is room while the model sees half the history.
  The estimate of the full history is a floor under the reported count, and
  the gauge can read over 100%.
- The `in`/`out` session totals and the cost stay, but they move to
  `/context`. The cost stays in the status line too.

### How big the window is

The agent works out the window when it starts, and again on `/profile`,
`/model` and `/context`, and after each turn while the window is still
unknown (a local model is usually loaded by its first message). A failed
`/profile` probes the unchanged profile again. It takes the first of these
that gives a number:

1. `context_window = <tokens>` in the profile (new optional config field;
   0 counts as unset).
2. A probe of the server, chosen by the base URL:
   - **OpenRouter** (host `openrouter.ai`): `GET {base_url}/models`, the
     entry whose `id` is the model, its `context_length`. The list is cached
     for the session, so `/model` switches cost nothing.
   - **Anything else**, tried in this order against the base URL's origin
     (the `/v1` is removed):
     - **LM Studio**: `GET /api/v0/models/{model}`. Use
       `loaded_context_length`. If the model isn't loaded, there is no usable
       number: the server picks the size when it loads the model.
     - **Ollama**: `GET /api/ps`, the running model's `context_length`. If
       the model isn't running, or the Ollama is too old to report it, there
       is no number.
3. Otherwise the window is unknown.

A model's trained maximum (LM Studio's `max_context_length`, Ollama's
`model_info.*.context_length`) is never used as the window. Local servers
usually load models with a much smaller context (Ollama's default is 4096),
so the maximum would overstate the room left.

Each probe request has a 3 second timeout. The probes at startup, on
`/profile` and `/model`, and after a turn run in the background on the agent
task; `/context` waits for its own probe (up to those timeouts) so the report
shows the window it just found. A probe that fails or times out means "no number from that
server" and is never shown as an error. Results are cached per
`(base_url, model)`, except that local servers are probed again on
`/context`, since the loaded size changes when a model is reloaded.

### What you see

The status line gets a context gauge in place of the token totals:

```
 openrouter · qwen/qwen3-coder │ ctx ██████░░░░ 58% 76k/131k │ $0.0123 │ ready
```

- Ten cells, dim below 70%, yellow from 70%, red from 90%.
- Unknown window: `ctx 76k/?` with no bar.
- Once per conversation, when used first reaches 80%, the transcript gets an
  info line: `context 80% full (105k of 131k): /clear starts fresh`.

`/context` prints a report into the transcript:

```
qwen/qwen3-coder · window 131,072 (from OpenRouter)
used 76,210 (58%) · free 54,862

  system prompt      ~1.1k   1%
  tool definitions   ~0.6k   0%
  your messages      ~3.4k   3%
  assistant          ~9.8k   7%
  tool results      ~61.3k  47%  ███████████
  
session: 412k in · 18k out · $0.0123
breakdown estimated from text size, scaled to the provider's count
```

The window's source is one of: `profile setting`, `OpenRouter`,
`LM Studio (loaded)`, `Ollama (running)`, or `unknown`. When it is unknown,
the line says what would fix it, e.g. `load the model in LM Studio, or set
context_window in the profile`.

### Breakdown

Providers only report a total, so the breakdown is an estimate. Each part is
sized by characters (JSON as it would be sent, for tool definitions and tool
call arguments) divided by 4, then all parts are scaled so they add up to the
counted total, but only when that total comes from the provider's report. When
the total is an estimate, the unscaled estimate is shown. Assistant tool-call arguments count as `assistant`.

### Where the code goes

- `src/context.rs` (new): window probes and their response parsing, the
  breakdown estimate, and the gauge's text and color.
- `config.rs`: the `context_window` field.
- `agent.rs`: runs the probes, keeps the last reported prompt count and how
  many messages that request carried, builds the report. New `Cmd::Context`,
  `UiEvent::ContextWindow { profile, model, window }` (the app ignores it
  unless profile and model are both current), `UiEvent::ContextUsed { tokens,
  estimated }` and `UiEvent::ContextReport { breakdown, used, estimated }`.
  `/clear` resets the usage.
- `app.rs`: the gauge, the 80% notice (also checked when a window arrives
  after the usage), `/context`, `/help` text.

## Alternatives considered

- **OpenRouter lookup and a config override only:** less code, but local
  models would need a config line per model, and that line would be wrong as
  soon as the model was reloaded with another size.
- **Config only:** one number per profile, while `/model` can switch to a
  model with a different window. The gauge would be wrong without any sign
  of it.
- **A real tokenizer for the breakdown:** exact only for the models whose
  tokenizer we ship, and a heavy dependency. Scaling a size estimate to the
  provider's count is close enough to see what is filling the context.
- **Automatic compaction or summarising:** out of scope. This feature tells
  you when to `/clear`; it doesn't decide for you.

## Consequences

- One extra request to OpenRouter per session, and up to two small local
  requests on startup, `/profile`, `/model` and `/context` for other
  servers.
- With Ollama or LM Studio, the window is unknown until the model has been
  loaded, which is usually after the first message. The gauge fills in then.
- The probe endpoints are not part of the OpenAI-compatible API and may
  change; when they do, the window goes back to unknown, not wrong.
- The status line no longer shows session token totals; they are in
  `/context`.
