# 2. Trace to Langfuse with OpenTelemetry spans

- Status: accepted
- Date: 2026-12-10

## Context

The main goal is learning: seeing how an agent loop looks as a trace (turns,
model calls, tool calls) and how OpenTelemetry works underneath. The second
goal is debugging, to see exactly what was sent to the model and what came
back when a turn goes wrong.

Langfuse (hosted Langfuse Cloud, or a self-hosted instance) accepts OTLP over
HTTP at `/api/public/otel`.

## Decision

- Use the OpenTelemetry crates directly (`opentelemetry`, `opentelemetry_sdk`,
  `opentelemetry-otlp`), with no `tracing` layer in between.
- Configuration is by environment variable: `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY` and the host in `LANGFUSE_BASE_URL` (Langfuse's
  current name; `LANGFUSE_HOST` is read as a fallback, default
  `http://localhost:3000`). Without the keys tracing is off and the
  agent behaves as before. When on, the TUI shows `tracing to <host>`. If the
  keys are set but tracing can't be used (see the host rule below), tracing
  stays off and the TUI shows an error with the reason.
- Span layout: one trace per user turn, grouped into a Langfuse session for
  the whole run. Under the turn span, one generation span per model call
  (input: messages and tools; output as an assistant chat message, so
  Langfuse shows it in its chat view; model; token usage) and one tool span
  per tool call, under the turn, after the step that requested it. A tool
  that asks the user first gets an `approval` span under its tool span,
  covering the wait and recording the answer, so the wait is not mistaken
  for the tool's run time. A
  cancelled turn is marked `WARNING`, other failures `ERROR`. A model call
  that fails is marked `ERROR` on its generation span too; a cancelled one is
  left unmarked, since the turn already says so. A tool call the user
  declines is marked `WARNING`, not `ERROR`: it is their choice, not a
  failure.
- Full content is captured: prompts, tool definitions, model output, tool
  arguments (as the model sent them, even when invalid JSON) and tool
  results. This is a single-user setup, and the content is what makes the
  traces useful.
- `http://` and `https://` hosts are supported; the exporter uses rustls for
  TLS, so hosted Langfuse works. A host with any other scheme, or none,
  disables tracing at startup, so nothing is serialized or queued, and the
  TUI shows an error saying why.

## Alternatives considered

- **`tracing` + `tracing-opentelemetry`:** the common route in Rust, but it
  adds a layer of indirection and attribute mapping that hides what the spans
  are. Using OTel directly is the point of the exercise.
- **Langfuse ingestion API:** a proprietary REST format, replaced upstream by
  OTLP, and it teaches nothing portable.
- **OpenRouter broadcast:** OpenRouter can forward traces to Langfuse, but it
  only sees model calls, not turns or tools, can't reach a Langfuse on
  localhost, and only works for the OpenRouter profile.

## Consequences

- If the exporter fails (Langfuse down, bad keys, rejected auth) nothing is
  shown, so the TUI never gets garbage written over it. A missing trace is the
  only symptom.
- Quitting waits at most 2 seconds for the final flush.
- Spans still open when the user quits mid-turn are lost.
- The OTLP exporter also reads `OTEL_EXPORTER_OTLP_HEADERS` and
  `OTEL_EXPORTER_OTLP_TRACES_HEADERS`, which can override the Authorization
  header if they are set globally for other tools.
- TLS adds rustls (with aws-lc-rs) to the build.
- Traces contain everything typed and every file the tools read. With hosted
  Langfuse that content leaves the machine and is stored in the Langfuse
  project; don't point this at a project shared with others.
