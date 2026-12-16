//! OpenTelemetry tracing to Langfuse. Disabled unless both Langfuse keys are
//! set; nothing here ever writes to stdout or stderr.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use opentelemetry::trace::{Span, SpanBuilder, Status, TraceContextExt, Tracer, TracerProvider};
use opentelemetry::{Context, KeyValue};
use opentelemetry_otlp::{WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::Resource;
#[cfg(test)]
use opentelemetry_sdk::trace::SpanExporter as SdkSpanExporter;
use opentelemetry_sdk::trace::{SdkTracer, SdkTracerProvider, Span as SdkSpan};
use rand::RngCore;
use serde_json::{Value, json};

use crate::llm::AssistantTurn;
use crate::router::Route;
use crate::tools::{Approval, ToolOutput};

const DEFAULT_HOST: &str = "http://localhost:3000";
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, PartialEq)]
pub struct ExportConfig {
    pub host: String,
    pub endpoint: String,
    pub authorization: String,
}

pub fn config_from(env: impl Fn(&str) -> Option<String>) -> Option<ExportConfig> {
    let get = |k: &str| env(k).filter(|v| !v.is_empty());
    let public = get("LANGFUSE_PUBLIC_KEY")?;
    let secret = get("LANGFUSE_SECRET_KEY")?;
    // LANGFUSE_BASE_URL is the name Langfuse uses now; LANGFUSE_HOST is the older one.
    let host = get("LANGFUSE_BASE_URL")
        .or_else(|| get("LANGFUSE_HOST"))
        .unwrap_or_else(|| DEFAULT_HOST.to_string());
    let host = host.trim_end_matches('/').to_string();
    Some(ExportConfig {
        endpoint: format!("{host}/api/public/otel/v1/traces"),
        authorization: format!("Basic {}", STANDARD.encode(format!("{public}:{secret}"))),
        host,
    })
}

fn resource() -> Resource {
    Resource::builder().with_service_name("agentalo").build()
}

#[derive(Clone)]
struct Inner {
    provider: SdkTracerProvider,
    tracer: SdkTracer,
    session_id: Arc<str>,
    host: Arc<str>,
}

impl Inner {
    fn new(provider: SdkTracerProvider, host: &str) -> Self {
        let mut bytes = [0u8; 16];
        rand::rng().fill_bytes(&mut bytes);
        let session_id: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        Self {
            tracer: provider.tracer("agentalo"),
            provider,
            session_id: session_id.into(),
            host: host.into(),
        }
    }

    fn builder(&self, name: String, kind: &'static str) -> SpanBuilder {
        self.tracer.span_builder(name).with_attributes([
            KeyValue::new("langfuse.session.id", self.session_id.to_string()),
            KeyValue::new("langfuse.observation.type", kind),
        ])
    }

    fn start(&self, name: String, kind: &'static str, parent: &Context) -> SdkSpan {
        self.builder(name, kind)
            .start_with_context(&self.tracer, parent)
    }
}

#[derive(Clone)]
pub struct Telemetry(Option<Inner>, Option<String>);

impl Telemetry {
    pub fn init() -> Telemetry {
        Self::init_from(|k| std::env::var(k).ok())
    }

    /// Not configured is silent; configured but unusable is disabled with a
    /// problem the caller can show.
    pub(crate) fn init_from(env: impl Fn(&str) -> Option<String>) -> Telemetry {
        match config_from(env) {
            None => Self::disabled(),
            Some(config) => {
                Self::from_config(config).unwrap_or_else(|problem| Telemetry(None, Some(problem)))
            }
        }
    }

    fn from_config(config: ExportConfig) -> Result<Telemetry, String> {
        let scheme_end = config.host.find("://").unwrap_or(0);
        let scheme = config.host[..scheme_end].to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return Err(format!(
                "LANGFUSE_BASE_URL must start with http:// or https:// (got {}); traces will not be sent",
                config.host
            ));
        }
        let exporter = opentelemetry_otlp::SpanExporter::builder()
            .with_http()
            .with_endpoint(config.endpoint)
            .with_headers(HashMap::from([(
                "Authorization".to_string(),
                config.authorization,
            )]))
            .build()
            .map_err(|e| format!("{e}; traces will not be sent"))?;
        let provider = SdkTracerProvider::builder()
            .with_resource(resource())
            .with_batch_exporter(exporter)
            .build();
        Ok(Telemetry(Some(Inner::new(provider, &config.host)), None))
    }

    pub fn disabled() -> Telemetry {
        Telemetry(None, None)
    }

    /// Why tracing is off although it was configured.
    pub fn problem(&self) -> Option<&str> {
        self.1.as_deref()
    }

    /// Synchronous exporter, for tests.
    #[cfg(test)]
    pub fn with_exporter(exporter: impl SdkSpanExporter + 'static) -> Telemetry {
        let provider = SdkTracerProvider::builder()
            .with_resource(resource())
            .with_simple_exporter(exporter)
            .build();
        Telemetry(Some(Inner::new(provider, "test")), None)
    }

    #[cfg(test)]
    pub fn enabled(&self) -> bool {
        self.0.is_some()
    }

    pub fn host(&self) -> Option<&str> {
        self.0.as_ref().map(|i| &*i.host)
    }

    pub fn turn(&self, user_text: &str) -> Turn {
        let Some(inner) = &self.0 else {
            return Turn {
                inner: None,
                cx: Context::new(),
                output: None,
            };
        };
        let mut span = inner.start("turn".into(), "span", &Context::new());
        span.set_attribute(KeyValue::new("langfuse.trace.name", "turn"));
        span.set_attribute(KeyValue::new(
            "langfuse.observation.input",
            user_text.to_string(),
        ));
        Turn {
            inner: Some(inner.clone()),
            cx: Context::new().with_span(span),
            output: None,
        }
    }

    pub fn shutdown(&self) {
        if let Some(inner) = &self.0 {
            let _ = inner.provider.shutdown_with_timeout(SHUTDOWN_TIMEOUT);
        }
    }
}

pub enum Outcome {
    Done,
    Cancelled,
    MaxSteps(usize),
    Error(String),
}

/// The turn span ends when this is dropped, finished or not.
pub struct Turn {
    inner: Option<Inner>,
    cx: Context,
    output: Option<String>,
}

impl Turn {
    pub fn generation(
        &self,
        step: usize,
        model: &str,
        request: impl FnOnce() -> Value,
    ) -> Generation {
        let Some(inner) = &self.inner else {
            return Generation(None);
        };
        let mut span = inner.start(format!("step {step}"), "generation", &self.cx);
        span.set_attribute(KeyValue::new(
            "langfuse.observation.model.name",
            model.to_string(),
        ));
        span.set_attribute(KeyValue::new(
            "langfuse.observation.input",
            request().to_string(),
        ));
        Generation(Some(span))
    }

    pub fn tool(&self, name: &str, arguments: &str) -> ToolSpan {
        let Some(inner) = &self.inner else {
            return ToolSpan(None);
        };
        let mut span = inner.start(name.to_string(), "tool", &self.cx);
        span.set_attribute(KeyValue::new(
            "langfuse.observation.input",
            arguments.to_string(),
        ));
        ToolSpan(Some((inner.clone(), self.cx.with_span(span))))
    }

    // Task 5 wires this into the agent loop and removes the allow.
    #[allow(dead_code)]
    pub fn route(&self) -> RouteSpan {
        let Some(inner) = &self.inner else {
            return RouteSpan(None);
        };
        RouteSpan(Some(inner.start("route".to_string(), "span", &self.cx)))
    }

    pub fn set_output(&mut self, text: &str) {
        if self.inner.is_some() {
            self.output = Some(text.to_string());
        }
    }

    pub fn finish(self, outcome: Outcome) {
        if self.inner.is_none() {
            return;
        }
        let span = self.cx.span();
        if let Some(output) = &self.output {
            span.set_attribute(KeyValue::new("langfuse.observation.output", output.clone()));
        }
        let (level, message) = match &outcome {
            Outcome::Done => ("DEFAULT", None),
            Outcome::Cancelled => ("WARNING", Some("cancelled".to_string())),
            Outcome::MaxSteps(n) => ("WARNING", Some(format!("stopped after {n} steps"))),
            Outcome::Error(m) => ("ERROR", Some(m.clone())),
        };
        span.set_attribute(KeyValue::new("langfuse.observation.level", level));
        if let Some(m) = message {
            span.set_attribute(KeyValue::new(
                "langfuse.observation.status_message",
                m.clone(),
            ));
            if matches!(outcome, Outcome::Error(_)) {
                span.set_status(Status::error(m));
            }
        }
        span.end();
    }
}

pub struct Generation(Option<SdkSpan>);

impl Generation {
    /// The model call failed. Not for cancellation; drop the span instead.
    pub fn fail(self, message: &str) {
        let Some(mut span) = self.0 else { return };
        span.set_attribute(KeyValue::new("langfuse.observation.level", "ERROR"));
        span.set_attribute(KeyValue::new(
            "langfuse.observation.status_message",
            message.to_string(),
        ));
        span.set_status(Status::error(message.to_string()));
        span.end();
    }

    pub fn finish(self, turn: &AssistantTurn) {
        let Some(mut span) = self.0 else { return };
        // Shaped as a chat message so Langfuse shows it in its chat view.
        let mut output = json!({"role": "assistant", "content": turn.content});
        if !turn.tool_calls.is_empty() {
            output["tool_calls"] = json!(turn.tool_calls);
        }
        if !turn.reasoning.is_empty() {
            output["reasoning"] = json!(turn.reasoning);
        }
        span.set_attribute(KeyValue::new(
            "langfuse.observation.output",
            output.to_string(),
        ));
        if let Some(usage) = &turn.usage {
            let details = json!({"input": usage.prompt_tokens, "output": usage.completion_tokens});
            span.set_attribute(KeyValue::new(
                "langfuse.observation.usage_details",
                details.to_string(),
            ));
            if let Some(cost) = usage.cost {
                span.set_attribute(KeyValue::new(
                    "langfuse.observation.cost_details",
                    json!({"total": cost}).to_string(),
                ));
            }
        }
        span.end();
    }
}

/// Ends when dropped, finished or not.
pub struct RouteSpan(Option<SdkSpan>);

#[allow(dead_code)] // Task 5 uses it.
impl RouteSpan {
    pub fn finish(self, route: &Route) {
        let Some(mut span) = self.0 else { return };
        span.set_attribute(KeyValue::new(
            "langfuse.observation.input",
            route.request.to_string(),
        ));
        let probabilities: serde_json::Map<String, Value> = route
            .probabilities
            .iter()
            .map(|(name, p)| (name.clone(), json!(p)))
            .collect();
        let mut output = json!({
            "target": route.target,
            "model": route.model,
            "probabilities": probabilities,
            "fallback_reason": route.fallback_reason,
        });
        if let Some(response) = &route.response {
            output["response"] = response.clone();
        }
        span.set_attribute(KeyValue::new(
            "langfuse.observation.output",
            output.to_string(),
        ));
        if let Some(cost) = route.cost {
            span.set_attribute(KeyValue::new(
                "langfuse.observation.cost_details",
                json!({"total": cost}).to_string(),
            ));
        }
        if let Some(reason) = &route.fallback_reason {
            span.set_attribute(KeyValue::new("langfuse.observation.level", "WARNING"));
            span.set_attribute(KeyValue::new(
                "langfuse.observation.status_message",
                reason.clone(),
            ));
        }
        span.end();
    }
}

/// The tool span ends when this is dropped, finished or not.
pub struct ToolSpan(Option<(Inner, Context)>);

impl ToolSpan {
    pub fn finish(self, output: &ToolOutput) {
        let Some((inner, cx)) = self.0 else { return };
        let span = cx.span();
        span.set_attribute(KeyValue::new(
            "langfuse.observation.output",
            output.text.clone(),
        ));
        if let Some(approval) = &output.approval {
            approval_span(&inner, &cx, approval);
        }
        if output.approval.is_some_and(|a| !a.approved) {
            // The user's choice, not a failure.
            span.set_attribute(KeyValue::new("langfuse.observation.level", "WARNING"));
            span.set_attribute(KeyValue::new(
                "langfuse.observation.status_message",
                "declined by the user",
            ));
        } else if output.is_error {
            span.set_attribute(KeyValue::new("langfuse.observation.level", "ERROR"));
            span.set_status(Status::error(output.text.clone()));
        }
        span.end();
    }
}

/// The time spent waiting for the user, under the tool span, so the tool's
/// own run time is the rest.
fn approval_span(inner: &Inner, parent: &Context, approval: &Approval) {
    let answer = if approval.approved {
        "approved"
    } else {
        "declined"
    };
    let mut span = inner
        .builder("approval".into(), "span")
        .with_start_time(approval.asked)
        .start_with_context(&inner.tracer, parent);
    span.set_attribute(KeyValue::new("langfuse.observation.output", answer));
    span.end_with_timestamp(approval.answered);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Usage;
    use opentelemetry_sdk::trace::InMemorySpanExporter;
    use opentelemetry_sdk::trace::SpanData;
    use std::cell::Cell;
    use std::time::{Instant, SystemTime};

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    fn setup() -> (InMemorySpanExporter, Telemetry) {
        let exporter = InMemorySpanExporter::default();
        let telemetry = Telemetry::with_exporter(exporter.clone());
        (exporter, telemetry)
    }

    fn attr(span: &SpanData, key: &str) -> Option<String> {
        span.attributes
            .iter()
            .find(|kv| kv.key.as_str() == key)
            .map(|kv| kv.value.as_str().to_string())
    }

    fn assistant(usage: Option<Usage>) -> AssistantTurn {
        AssistantTurn {
            content: "hi".into(),
            reasoning: "hmm".into(),
            tool_calls: vec![],
            usage,
        }
    }

    fn ok(text: &str) -> ToolOutput {
        ToolOutput {
            text: text.into(),
            is_error: false,
            approval: None,
        }
    }

    #[test]
    fn config_requires_both_keys() {
        assert_eq!(config_from(env(&[("LANGFUSE_PUBLIC_KEY", "pk")])), None);
        assert_eq!(config_from(env(&[("LANGFUSE_SECRET_KEY", "sk")])), None);
        let empty = env(&[("LANGFUSE_PUBLIC_KEY", "pk"), ("LANGFUSE_SECRET_KEY", "")]);
        assert_eq!(config_from(empty), None);
    }

    #[test]
    fn config_builds_endpoint_and_auth() {
        let keys = [("LANGFUSE_PUBLIC_KEY", "pk"), ("LANGFUSE_SECRET_KEY", "sk")];
        let c = config_from(env(&keys)).unwrap();
        assert_eq!(c.host, "http://localhost:3000");
        assert_eq!(
            c.endpoint,
            "http://localhost:3000/api/public/otel/v1/traces"
        );
        assert_eq!(c.authorization, "Basic cGs6c2s=");

        let c = config_from(env(&[keys[0], keys[1], ("LANGFUSE_HOST", "http://h:1/")])).unwrap();
        assert_eq!(c.host, "http://h:1");
        assert_eq!(c.endpoint, "http://h:1/api/public/otel/v1/traces");
    }

    #[test]
    fn base_url_is_read_and_wins_over_host() {
        let keys = [("LANGFUSE_PUBLIC_KEY", "pk"), ("LANGFUSE_SECRET_KEY", "sk")];
        let base = ("LANGFUSE_BASE_URL", "https://cloud.langfuse.com");
        let c = config_from(env(&[keys[0], keys[1], base])).unwrap();
        assert_eq!(c.host, "https://cloud.langfuse.com");

        let old = ("LANGFUSE_HOST", "http://h:1");
        let c = config_from(env(&[keys[0], keys[1], base, old])).unwrap();
        assert_eq!(c.host, "https://cloud.langfuse.com");
    }

    const KEYS: [(&str, &str); 2] = [("LANGFUSE_PUBLIC_KEY", "pk"), ("LANGFUSE_SECRET_KEY", "sk")];

    fn init_with_host(host: &str) -> Telemetry {
        Telemetry::init_from(env(&[KEYS[0], KEYS[1], ("LANGFUSE_HOST", host)]))
    }

    #[test]
    fn not_configured_is_silent() {
        let t = Telemetry::init_from(env(&[]));
        assert!(!t.enabled());
        assert_eq!(t.problem(), None);
    }

    #[test]
    fn host_without_scheme_is_a_problem() {
        let t = init_with_host("localhost:3000");
        assert!(!t.enabled());
        assert!(!t.problem().unwrap().is_empty());
    }

    #[test]
    fn https_host_is_enabled() {
        for host in ["https://cloud.langfuse.com", "HTTPS://h"] {
            let t = init_with_host(host);
            assert!(t.enabled(), "{host}: {:?}", t.problem());
            assert_eq!(t.problem(), None, "{host}");
        }
    }

    #[test]
    fn generation_fail_marks_error() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        turn.generation(1, "m", || json!({})).fail("boom");
        turn.finish(Outcome::Done);
        let spans = exporter.get_finished_spans().unwrap();
        let g = spans.iter().find(|s| s.name == "step 1").unwrap();
        assert_eq!(attr(g, "langfuse.observation.level").unwrap(), "ERROR");
        assert_eq!(
            attr(g, "langfuse.observation.status_message").unwrap(),
            "boom"
        );
        assert_eq!(g.status, Status::error("boom"));
    }

    #[test]
    fn service_name_is_set() {
        let r = resource();
        let name = r.get(&opentelemetry::Key::new("service.name")).unwrap();
        assert_eq!(name.as_str(), "agentalo");
    }

    #[test]
    fn turn_nests_generation_and_tool() {
        let (exporter, t) = setup();
        let turn = t.turn("hello");
        let g = turn.generation(1, "m", || json!({"messages": []}));
        g.finish(&assistant(Some(Usage {
            prompt_tokens: 120,
            completion_tokens: 30,
            cost: Some(0.0004),
        })));
        turn.tool("bash", "{}").finish(&ok("out"));
        turn.finish(Outcome::Done);

        let spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.len(), 3);
        let by = |kind: &str| {
            spans
                .iter()
                .find(|s| attr(s, "langfuse.observation.type").as_deref() == Some(kind))
                .unwrap()
        };
        let (turn_s, gen_s, tool_s) = (by("span"), by("generation"), by("tool"));
        let trace = turn_s.span_context.trace_id();
        for s in &spans {
            assert_eq!(s.span_context.trace_id(), trace);
        }
        assert_eq!(gen_s.parent_span_id, turn_s.span_context.span_id());
        assert_eq!(tool_s.parent_span_id, turn_s.span_context.span_id());
        assert_eq!(attr(gen_s, "langfuse.observation.model.name").unwrap(), "m");
        let usage: Value =
            serde_json::from_str(&attr(gen_s, "langfuse.observation.usage_details").unwrap())
                .unwrap();
        assert_eq!(usage, json!({"input": 120, "output": 30}));
        let cost: Value =
            serde_json::from_str(&attr(gen_s, "langfuse.observation.cost_details").unwrap())
                .unwrap();
        assert_eq!(cost, json!({"total": 0.0004}));
        let out: Value =
            serde_json::from_str(&attr(gen_s, "langfuse.observation.output").unwrap()).unwrap();
        assert!(out.get("reasoning").is_some());
        assert_eq!(attr(turn_s, "langfuse.trace.name").unwrap(), "turn");
        assert_eq!(attr(turn_s, "langfuse.observation.input").unwrap(), "hello");
    }

    #[test]
    fn session_id_on_every_span() {
        let (exporter, t) = setup();
        for _ in 0..2 {
            let turn = t.turn("x");
            turn.generation(1, "m", || json!({}))
                .finish(&assistant(None));
            turn.tool("bash", "{}").finish(&ok("o"));
            turn.finish(Outcome::Done);
        }
        let spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.len(), 6);
        let first = attr(&spans[0], "langfuse.session.id").unwrap();
        assert!(!first.is_empty());
        for s in &spans {
            assert_eq!(attr(s, "langfuse.session.id").unwrap(), first);
        }
    }

    #[test]
    fn tool_input_is_raw_arguments() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        turn.tool("bash", "{bad").finish(&ok("o"));
        turn.finish(Outcome::Done);
        let spans = exporter.get_finished_spans().unwrap();
        let tool = spans.iter().find(|s| s.name == "bash").unwrap();
        assert_eq!(attr(tool, "langfuse.observation.input").unwrap(), "{bad");
    }

    #[test]
    fn tool_error_sets_level() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        turn.tool("bash", "{}").finish(&ToolOutput::error("boom"));
        turn.finish(Outcome::Done);
        let spans = exporter.get_finished_spans().unwrap();
        let tool = spans.iter().find(|s| s.name == "bash").unwrap();
        assert_eq!(attr(tool, "langfuse.observation.level").unwrap(), "ERROR");
    }

    fn sample_route(fallback: Option<&str>) -> crate::router::Route {
        crate::router::Route {
            target: "local".into(),
            model: "m".into(),
            probabilities: vec![("local".into(), 0.9), ("cloud".into(), 0.1)],
            fallback_reason: fallback.map(str::to_string),
            cost: Some(0.001),
            request: json!({"q": 1}),
            response: Some(json!({"r": 2})),
        }
    }

    #[test]
    fn route_span_is_child_of_turn_with_output() {
        let (exporter, t) = setup();
        let turn = t.turn("hi");
        turn.route().finish(&sample_route(None));
        turn.finish(Outcome::Done);
        let spans = exporter.get_finished_spans().unwrap();
        let route = spans.iter().find(|s| s.name == "route").unwrap();
        let turn_s = spans.iter().find(|s| s.name == "turn").unwrap();
        assert_eq!(route.parent_span_id, turn_s.span_context.span_id());
        assert_eq!(attr(route, "langfuse.observation.type").unwrap(), "span");
        let out = attr(route, "langfuse.observation.output").unwrap();
        assert!(out.contains("\"target\":\"local\""));
        let out: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(out["probabilities"], json!({"local": 0.9, "cloud": 0.1}));
        assert_eq!(out["response"], json!({"r": 2}));
        assert_eq!(
            attr(route, "langfuse.observation.input").unwrap(),
            r#"{"q":1}"#
        );
        assert_eq!(
            attr(route, "langfuse.observation.cost_details").unwrap(),
            r#"{"total":0.001}"#
        );
        assert!(attr(route, "langfuse.observation.level").is_none());
    }

    #[test]
    fn route_fallback_is_a_warning() {
        let (exporter, t) = setup();
        let turn = t.turn("hi");
        turn.route().finish(&sample_route(Some("timeout")));
        turn.finish(Outcome::Done);
        let spans = exporter.get_finished_spans().unwrap();
        let route = spans.iter().find(|s| s.name == "route").unwrap();
        assert_eq!(
            attr(route, "langfuse.observation.level").unwrap(),
            "WARNING"
        );
        assert_eq!(
            attr(route, "langfuse.observation.status_message").unwrap(),
            "timeout"
        );
    }

    #[test]
    fn dropped_route_is_still_exported() {
        let (exporter, t) = setup();
        let turn = t.turn("hi");
        drop(turn.route());
        turn.finish(Outcome::Done);
        let spans = exporter.get_finished_spans().unwrap();
        assert!(spans.iter().any(|s| s.name == "route"));
    }

    fn approved(answer: bool, asked: SystemTime, answered: SystemTime) -> Approval {
        Approval {
            asked,
            answered,
            approved: answer,
        }
    }

    #[test]
    fn approval_is_a_child_span_with_its_own_times() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        let span = turn.tool("bash", "{}");
        let asked = SystemTime::now();
        let answered = asked + Duration::from_secs(40);
        let mut output = ok("o");
        output.approval = Some(approved(true, asked, answered));
        span.finish(&output);
        turn.finish(Outcome::Done);

        let spans = exporter.get_finished_spans().unwrap();
        let tool = spans.iter().find(|s| s.name == "bash").unwrap();
        let approval = spans.iter().find(|s| s.name == "approval").unwrap();
        assert_eq!(approval.parent_span_id, tool.span_context.span_id());
        assert_eq!(
            approval.span_context.trace_id(),
            tool.span_context.trace_id()
        );
        assert_eq!(approval.start_time, asked);
        assert_eq!(approval.end_time, answered);
        assert_eq!(
            attr(approval, "langfuse.observation.output").unwrap(),
            "approved"
        );
        assert_eq!(attr(tool, "langfuse.observation.level"), None);
    }

    #[test]
    fn declined_tool_is_a_warning_not_an_error() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        let span = turn.tool("bash", "{}");
        let now = SystemTime::now();
        let mut output = ToolOutput::error("The user declined to run this command.");
        output.approval = Some(approved(false, now, now));
        span.finish(&output);
        turn.finish(Outcome::Done);

        let spans = exporter.get_finished_spans().unwrap();
        let tool = spans.iter().find(|s| s.name == "bash").unwrap();
        assert_eq!(attr(tool, "langfuse.observation.level").unwrap(), "WARNING");
        assert_eq!(
            attr(tool, "langfuse.observation.status_message").unwrap(),
            "declined by the user"
        );
        assert_eq!(tool.status, Status::Unset);
        let approval = spans.iter().find(|s| s.name == "approval").unwrap();
        assert_eq!(
            attr(approval, "langfuse.observation.output").unwrap(),
            "declined"
        );
    }

    #[test]
    fn generation_output_is_an_assistant_message() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        let mut answer = assistant(None);
        answer.reasoning = String::new();
        turn.generation(1, "m", || json!({})).finish(&answer);
        turn.finish(Outcome::Done);

        let spans = exporter.get_finished_spans().unwrap();
        let g = spans.iter().find(|s| s.name == "step 1").unwrap();
        let out: Value =
            serde_json::from_str(&attr(g, "langfuse.observation.output").unwrap()).unwrap();
        assert_eq!(out, json!({"role": "assistant", "content": "hi"}));
    }

    #[test]
    fn outcome_levels() {
        let (exporter, t) = setup();
        let cases = [
            ("DEFAULT", None),
            ("WARNING", Some("cancelled")),
            ("WARNING", Some("stopped after 25 steps")),
            ("ERROR", Some("bad")),
        ];
        let outcomes = [
            Outcome::Done,
            Outcome::Cancelled,
            Outcome::MaxSteps(25),
            Outcome::Error("bad".into()),
        ];
        for outcome in outcomes {
            let mut turn = t.turn("x");
            turn.set_output("answer");
            turn.finish(outcome);
        }
        let spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.len(), 4);
        for (s, (level, message)) in spans.iter().zip(&cases) {
            assert_eq!(attr(s, "langfuse.observation.level").unwrap(), *level);
            assert_eq!(
                attr(s, "langfuse.observation.status_message").as_deref(),
                *message
            );
            assert_eq!(attr(s, "langfuse.observation.output").unwrap(), "answer");
        }
        assert_eq!(spans[3].status, Status::error("bad"));
        assert_eq!(spans[1].status, Status::Unset);
    }

    #[test]
    fn dropped_generation_is_still_exported() {
        let (exporter, t) = setup();
        let turn = t.turn("x");
        drop(turn.generation(1, "m", || json!({})));
        turn.finish(Outcome::Cancelled);
        let spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn dropped_turn_is_still_exported() {
        let (exporter, t) = setup();
        drop(t.turn("x"));
        assert_eq!(exporter.get_finished_spans().unwrap().len(), 1);
    }

    #[test]
    fn disabled_does_nothing() {
        let t = Telemetry::disabled();
        assert!(!t.enabled());
        assert_eq!(t.host(), None);
        let called = Cell::new(false);
        let mut turn = t.turn("x");
        turn.set_output("o");
        turn.generation(1, "m", || {
            called.set(true);
            json!({})
        })
        .finish(&assistant(None));
        turn.tool("bash", "{}").finish(&ok("o"));
        turn.finish(Outcome::Done);
        assert!(!called.get());
        t.shutdown();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn shutdown_is_bounded_when_collector_is_down() {
        let t = Telemetry::from_config(ExportConfig {
            host: "http://127.0.0.1:9".into(),
            endpoint: "http://127.0.0.1:9/api/public/otel/v1/traces".into(),
            authorization: "Basic x".into(),
        })
        .unwrap();
        assert_eq!(t.host(), Some("http://127.0.0.1:9"));
        t.turn("x").finish(Outcome::Done);
        let start = Instant::now();
        t.shutdown();
        assert!(start.elapsed() < Duration::from_secs(3));
    }
}
