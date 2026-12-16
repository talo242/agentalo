# 4. Route each turn to a local or cloud model with Jev

- Status: accepted
- Date: 2026-12-16

## Context

Two goals: learning how model routing works, and taking on more ambitious
tasks with agentalo. Small local models (LM Studio, Ollama) are fine for quick
questions and tiny edits. Real coding work needs a cloud model. Today one
model handles every turn until you change it by hand with `/model` or
`/profile`.

Jev 1.14 (`typesafe/jev-1.14` on OpenRouter) is a decision model. It is not a
chat model. `POST /api/v1/decisions` takes a `state` (text) and typed
`questions`, and returns probabilities, with no prose:

- `noul`: the probability that a condition is true (a yes/no).
- `choice`: one probability per named option, plus the winner and a
  confidence.

It costs $0.042 per million input tokens and nothing for output. A spike sent
10 sample requests, from "hi" to "review the codebase for security issues",
with both questions. It cost about $0.000024 per decision and took about
240 ms each, with an occasional 1.2–1.6 s. The yes/no step scored every
trivial request at 0.81 or above and every real coding task at 0.39 or below.
The choice step agreed with the yes/no step every time, and picked the
frontier model only for the codebase-wide review. In this test the `noul`
answer had a probability but no confidence. The spike didn't check whether
the local model actually succeeds on the requests Jev sent to it.

What would make this a failure even if it works: routing you can't see, a
router outage that blocks a turn, or an uncertain decision shown as if it
were certain.

## Decision

### When routing happens

At the start of each turn, before the first model call. The chosen model
handles every step of that turn. The next user message is routed again. Jev
sees the recent conversation along with the new message, so a follow-up like
"ok, do it" is judged in context.

### Two modes, one config switch

- `yes_no` (first stage): one `noul` question, "can the small local model
  handle this well on its own?". If the probability is at or above
  `threshold` (default 0.5), the turn goes to the `local` target. Below it,
  the turn goes to `cloud`.
- `choice` (second stage): one `choice` question over every target, with each
  target's `description` as the option text. The most probable target wins.

### Config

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

The descriptions are the main thing to tune: they are what Jev routes on.
They are written into the state in `yes_no` mode too, so Jev knows what
"local" means. The config is checked at load time:

- every target's profile must exist;
- `fallback` must name a target;
- `yes_no` mode needs targets named `local` and `cloud`;
- `choice` mode needs at least two targets.

Each target uses its own `model`, not the profile's remembered model
(`state.rs`).

### Turning it on and off

- Routing is on at startup when `[router]` is configured.
- `/route` shows the mode, the targets and whether routing is on.
  `/route on` and `/route off` switch it.
- `/model` and `/profile` turn routing off, so the model you pick is pinned.
  This makes it easy to run the same prompt both ways.
- With routing off, agentalo behaves exactly as it does today.

### What Jev sees

The `state` is plain text with four parts, in this order:

1. A line describing the harness: a terminal coding agent with `read_file`
   and `bash`.
2. The target descriptions.
3. The last `recent_messages` messages. These are user and assistant text,
   with each tool call shown as one line (its name and summary) and each tool
   result cut to a short excerpt.
4. The new message, clearly marked.

The state is capped at about 8k characters by dropping the oldest messages.
The system prompt is never included.

### When Jev gives no decision

The turn goes to `fallback` in each of these cases:

- a timeout (5 s);
- an HTTP error;
- a `refusal`;
- a missing answer or an answer of an unexpected type;
- no key for the router profile.

The transcript says why. A router failure never fails the turn. Esc cancels
the routing call like any other part of the turn.

### When the chosen target can't be reached

The local server may not be running. If the connection to the target fails
before anything has streamed, the turn retries once on `fallback`, and the
transcript says so. Any other error fails the turn as it does today.

### What you see

Each routed turn starts with an info line in the transcript, showing the
probabilities:

```
→ local · qwen3-4b   (local 0.90)
→ cloud · qwen/qwen3-coder   (cloud_mid 0.58 · frontier 0.41 · local 0.01)
→ cloud · qwen/qwen3-coder   (router failed: timeout)
```

The status line shows `auto → <target> · <model>` while routing is on. The
cost of the decisions is added to the session cost.

### Tracing

When tracing is on, each routed turn gets a `route` span under the turn span,
before the first generation. It records:

- the state and questions sent;
- the answers;
- the chosen target and model;
- the latency;
- the cost;
- a fallback reason, if there was one.

Generation spans already record the model, so a trace shows what was chosen
and how it went.

### Where the code goes

- `src/router.rs` (new):
  - the decisions client (one `POST`, no streaming);
  - building the state from the history;
  - the question for each mode;
  - turning answers into a `Route { target, model, probabilities, fallback_reason }`.
- `config.rs`: `RouterConfig`, its targets and validation.
- `agent.rs`:
  - the route step at the top of `run_turn`;
  - one `Client` per target, created when first used, with key lookup in
    `spawn_blocking`;
  - `Cmd::SetRouting(bool)` and `UiEvent::Routed(..)`;
  - the retry on `fallback` when a connection fails.
- `app.rs`: `/route`, the info line, the status line and `/help`.
- `telemetry.rs`: the `route` span.

## Alternatives considered

- **Route before every model call**, as a pretend `auto` profile: the model
  could change between a tool call and the step that reads its result, which
  makes traces hard to follow, and it would mean one Jev call per step
  instead of per turn.
- **A separate routing proxy** that agentalo treats as just another server:
  reusable, but agentalo would only ever see "auto". Routing would vanish
  from the TUI and the traces, which defeats the point.
- **Jev Router** (`typesafe/jev-router`): it picks among cloud models only,
  forwards the request itself, and has dynamic pricing. It can't route to
  local models. It could later serve as a `choice` target ("let Jev Router
  pick a cloud model").
- **Asking a chat model to classify**: free-text verdicts need parsing and
  are not calibrated. Jev returns probabilities, which is what makes the
  threshold something you can tune.
- **Stick with the conversation's model for follow-ups**: cheaper, but a
  conversation that starts with a trivial question would stay local for the
  hard part.

## Consequences

- One extra round trip, about 250 ms, before every routed turn, and about
  $0.024 per thousand turns.
- What Jev sees (recent messages, including excerpts of file contents and
  command output) goes to OpenRouter and TypeSafe on every routed turn, even
  when the turn itself runs locally.
- One conversation history is shared by different models. A turn on a small
  local model sees whatever the cloud model did before, and its context window
  may be too small for the whole history. The router doesn't know about
  context size yet. Once the window discovery from ADR 3 exists, a target
  whose known window is smaller than the history should be excluded.
- The router doesn't escalate in the middle of a turn. If the local model
  gets stuck, it stays stuck until you send another message (or
  `/route off` and `/model`). Trying the local model first and escalating
  when it fails would build on this later.
- The `/decisions` endpoint and Jev's answer format are TypeSafe and
  OpenRouter specifics, not an open standard. If they change, routing fails
  over to `fallback`. It does not fail turns.
