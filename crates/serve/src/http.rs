//! The OpenAI chat API over the scheduler. Fields that are not supported yet
//! are refused. The one approximation: a request not to think gets the least
//! reasoning effort, since the chat template has no setting for none.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{self, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use barekrnl_decode::SamplingParams;
use barekrnl_nemochonk::text::chat_template::{
    Content, ContentPart, Message, RenderOptions, ToolCall, render_chat, tokenize,
};
use barekrnl_nemochonk::text::json;
use barekrnl_nemochonk::text::reply::{Part, Reply};
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::constraint::Constraints;
use crate::schedule::{Event, Finish, Request, Result};
use crate::stop::Stops;

const BODY_BYTES: usize = 32 << 20;

pub struct App {
    pub name: String,
    pub context: usize,
    pub tokenizer: Arc<Tokenizer>,
    pub constraints: Constraints,
    pub requests: Sender<Request>,
}

pub fn router(app: App) -> axum::Router {
    axum::Router::new()
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(BODY_BYTES))
        .with_state(Arc::new(app))
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    let model = json!({ "id": app.name, "object": "model", "context_length": app.context });
    Json(json!({ "object": "list", "data": [model] }))
}

fn error(status: StatusCode, why: &str) -> Response {
    (status, Json(json!({ "error": { "message": why } }))).into_response()
}

/// A chat request, checked.
#[derive(Debug)]
struct Ask {
    messages: Vec<Message>,
    tools: Vec<json::Value>,
    options: RenderOptions,
    sampling: SamplingParams,
    max_tokens: Option<usize>,
    stops: Vec<String>,
    stream: bool,
    usage: bool,
}

/// The template's value of a client's; it keeps the order of its members.
fn template_value(v: &Value) -> Result<json::Value> {
    json::parse(v.to_string().as_bytes())
}

fn string(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

fn message(v: &Value) -> Result<Message> {
    let content = match &v["content"] {
        Value::Null => Content::None,
        Value::String(text) => Content::Text(text.clone()),
        Value::Array(parts) => {
            let part = |part: &Value| match (part["type"].as_str(), part["text"].as_str()) {
                (Some("text"), Some(text)) => Ok(ContentPart::Text(text.to_owned())),
                (kind, _) => Err(format!("content of type {kind:?} is not supported")),
            };
            Content::Parts(parts.iter().map(part).collect::<Result<_>>()?)
        }
        _ => return Err("message content must be text or a list".into()),
    };
    let call = |call: &Value| -> Result<ToolCall> {
        let function = &call["function"];
        let arguments = template_value(&function["arguments"])?;
        Ok(ToolCall { id: string(&call["id"]), name: string(&function["name"]), arguments })
    };
    let role = match v["role"].as_str().ok_or("a message has no role")? {
        "developer" => "system",
        role => role,
    };
    let reasoning =
        if v["reasoning_content"].is_string() { "reasoning_content" } else { "reasoning" };
    Ok(Message {
        role: role.to_owned(),
        content,
        reasoning: string(&v[reasoning]),
        tool_call_id: string(&v["tool_call_id"]),
        tool_calls: v["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .map(call)
            .collect::<Result<_>>()?,
        prefix: false,
    })
}

/// The strings that end an answer: one, a list or none.
fn stops(v: &Value) -> Result<Vec<String>> {
    let list = match v {
        Value::Null => &[][..],
        Value::Array(list) => list,
        one => std::slice::from_ref(one),
    };
    let stop = |v: &Value| v.as_str().filter(|s| !s.is_empty()).map(str::to_owned);
    list.iter().map(stop).collect::<Option<_>>().ok_or_else(|| "stop must be text".into())
}

/// Whether a client's field asks for nothing.
fn unset(v: &Value) -> bool {
    match v {
        Value::Null | Value::Bool(false) => true,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::Array(items) => items.is_empty(),
        Value::Object(members) => members.is_empty(),
        _ => false,
    }
}

fn number(v: &Value, key: &str, or: f64, allowed: std::ops::RangeInclusive<f64>) -> Result<f64> {
    let n = match &v[key] {
        Value::Null => or,
        n => n.as_f64().ok_or_else(|| format!("{key} must be a number"))?,
    };
    if allowed.contains(&n) { Ok(n) } else { Err(format!("{key} is out of range")) }
}

fn ask(v: &Value) -> Result<Ask> {
    for key in ["logprobs", "logit_bias", "frequency_penalty", "presence_penalty"] {
        if !unset(&v[key]) {
            return Err(format!("{key} is not supported"));
        }
    }
    if number(v, "n", 1.0, 1.0..=1.0).is_err() {
        return Err("only one choice is supported".into());
    }
    let kwargs = &v["chat_template_kwargs"];
    let thinking = v["enable_thinking"].as_bool().or(kwargs["enable_thinking"].as_bool());
    let effort = v["reasoning_effort"].as_str().or(kwargs["reasoning_effort"].as_str());
    let effort = match effort {
        _ if thinking == Some(false) => Some("low"),
        Some("none" | "minimal" | "low") => Some("low"),
        Some("medium" | "high") => Some("high"),
        Some("xhigh" | "max") => Some("max"),
        Some(other) => return Err(format!("unknown reasoning_effort {other}")),
        None => None,
    };
    let limit =
        if v["max_completion_tokens"].is_null() { "max_tokens" } else { "max_completion_tokens" };
    let max_tokens = match &v[limit] {
        Value::Null => None,
        n => {
            Some(n.as_u64().filter(|&n| n > 0).ok_or_else(|| format!("{limit} must be positive"))?
                as usize)
        }
    };
    let sampling = SamplingParams {
        temperature: number(v, "temperature", 1.0, 0.0..=2.0)? as f32,
        top_p: number(v, "top_p", 1.0, 0.0..=1.0)? as f32,
        min_p: number(v, "min_p", 0.0, 0.0..=1.0)? as f32,
        top_k: number(v, "top_k", 0.0, 0.0..=262_144.0)? as usize,
        seed: match &v["seed"] {
            Value::Null => {
                SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
            }
            seed => seed.as_i64().ok_or("seed must be an integer")? as u64,
        },
        ..SamplingParams::default()
    };
    let messages =
        v["messages"].as_array().filter(|m| !m.is_empty()).ok_or("messages are missing")?;
    Ok(Ask {
        messages: messages.iter().map(message).collect::<Result<_>>()?,
        tools: v["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .map(template_value)
            .collect::<Result<_>>()?,
        options: RenderOptions {
            reasoning_effort: effort.map(str::to_owned),
            response_format: match &v["response_format"] {
                Value::Null => None,
                format => Some(template_value(format)?),
            },
        },
        sampling,
        max_tokens,
        stops: stops(&v["stop"])?,
        stream: v["stream"].as_bool().unwrap_or(false),
        usage: v["stream_options"]["include_usage"].as_bool().unwrap_or(false),
    })
}

/// A reply on its way out: numbers its calls and counts its tokens.
struct Answer {
    app: Arc<App>,
    reply: Reply,
    stops: Stops,
    id: String,
    created: u64,
    prompt: usize,
    cached: usize,
    wrote: usize,
    calls: usize,
}

impl Answer {
    fn new(app: Arc<App>, prompt: usize, stops: Vec<String>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let id = format!("chatcmpl-{created:x}{:06x}", NEXT.fetch_add(1, Ordering::Relaxed));
        let reply = Reply::new(&app.tokenizer);
        let stops = Stops::new(stops);
        Self { app, reply, stops, id, created, prompt, cached: 0, wrote: 0, calls: 0 }
    }

    fn token(&mut self, token: u32) -> Vec<Part> {
        self.wrote += 1;
        self.stops.filter(self.reply.push(&self.app.tokenizer, token))
    }

    /// The last parts of a reply that ended by itself.
    fn rest(&mut self) -> Vec<Part> {
        let mut parts = self.stops.filter(self.reply.finish());
        parts.extend(self.stops.release());
        parts
    }

    fn delta(&mut self, part: Part) -> Value {
        match part {
            Part::Thinking(text) => json!({ "reasoning_content": text }),
            Part::Text(text) => json!({ "content": text }),
            Part::Call(name) => {
                self.calls += 1;
                json!({ "tool_calls": [{
                    "index": self.calls - 1,
                    "id": format!("{}-{}", self.id, self.calls),
                    "type": "function",
                    "function": { "name": name, "arguments": "" },
                }] })
            }
            Part::Arguments(text) => {
                let index = self.calls.saturating_sub(1);
                json!({ "tool_calls": [{ "index": index, "function": { "arguments": text } }] })
            }
        }
    }

    fn reason(&self, finish: Finish) -> &'static str {
        match finish {
            Finish::Length => "length",
            Finish::Stop if self.calls > 0 => "tool_calls",
            Finish::Stop => "stop",
        }
    }

    fn usage(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.wrote,
            "total_tokens": self.prompt + self.wrote,
            "prompt_tokens_details": { "cached_tokens": self.cached },
        })
    }

    fn body(&self, object: &str, choices: Value) -> Value {
        json!({
            "id": self.id, "object": object, "created": self.created,
            "model": self.app.name, "choices": choices,
        })
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> String {
        let choice = json!({ "index": 0, "delta": delta, "finish_reason": finish });
        self.body("chat.completion.chunk", json!([choice])).to_string()
    }

    /// The stream's data for one event.
    fn stream(&mut self, event: Event, usage: bool) -> Vec<String> {
        match event {
            Event::Started { cached } => {
                self.cached = cached;
                vec![self.chunk(json!({ "role": "assistant" }), None)]
            }
            Event::Token(token) => {
                let parts = self.token(token);
                let mut out = self.chunks(parts);
                if self.stops.found {
                    out.extend(self.ending(Finish::Stop, usage));
                }
                out
            }
            Event::Done(finish) => {
                let parts = self.rest();
                let mut out = self.chunks(parts);
                out.extend(self.ending(finish, usage));
                out
            }
            Event::Failed(why) => vec![json!({ "error": { "message": why } }).to_string()],
        }
    }

    fn ending(&self, finish: Finish, usage: bool) -> Vec<String> {
        let mut out = vec![self.chunk(json!({}), Some(self.reason(finish)))];
        if usage {
            let mut last = self.body("chat.completion.chunk", json!([]));
            last["usage"] = self.usage();
            out.push(last.to_string());
        }
        out.push("[DONE]".to_owned());
        out
    }

    fn chunks(&mut self, parts: Vec<Part>) -> Vec<String> {
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            let delta = self.delta(part);
            out.push(self.chunk(delta, None));
        }
        out
    }

    async fn whole(mut self, mut events: UnboundedReceiver<Event>) -> Response {
        let (mut thinking, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        while let Some(event) = events.recv().await {
            let (parts, finish) = match event {
                Event::Started { cached } => {
                    self.cached = cached;
                    continue;
                }
                Event::Token(token) => {
                    (self.token(token), self.stops.found.then_some(Finish::Stop))
                }
                Event::Done(finish) => (self.rest(), Some(finish)),
                Event::Failed(why) => return error(StatusCode::INTERNAL_SERVER_ERROR, &why),
            };
            for part in parts {
                match part {
                    Part::Thinking(more) => thinking += &more,
                    Part::Text(more) => text += &more,
                    Part::Call(name) => {
                        self.calls += 1;
                        calls.push((format!("{}-{}", self.id, self.calls), name, String::new()));
                    }
                    Part::Arguments(more) => {
                        if let Some((_, _, arguments)) = calls.last_mut() {
                            *arguments += &more;
                        }
                    }
                }
            }
            let Some(finish) = finish else { continue };
            let mut message = json!({ "role": "assistant", "content": text });
            if !thinking.is_empty() {
                message["reasoning_content"] = thinking.into();
            }
            if !calls.is_empty() {
                let call = |(id, name, arguments)| json!({ "id": id, "type": "function", "function": { "name": name, "arguments": arguments } });
                message["tool_calls"] = calls.into_iter().map(call).collect();
            }
            let choice =
                json!({ "index": 0, "message": message, "finish_reason": self.reason(finish) });
            let mut body = self.body("chat.completion", json!([choice]));
            body["usage"] = self.usage();
            return Json(body).into_response();
        }
        error(StatusCode::SERVICE_UNAVAILABLE, "the model stopped")
    }
}

async fn chat(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let prepared = ask(&body).and_then(|ask| {
        let rendered = render_chat(&ask.messages, &ask.tools, &ask.options)?;
        Ok((tokenize(&app.tokenizer, &rendered, &[])?, app.constraints.of(&body)?, ask))
    });
    let (prompt, grammar, ask) = match prepared {
        Ok(prepared) => prepared,
        Err(why) => return error(StatusCode::BAD_REQUEST, &why),
    };
    let (prompt, shared) = (prompt.ids, prompt.shared_prefix_tokens);
    if prompt.len() >= app.context {
        let why = format!("the prompt has {} tokens, the context {}", prompt.len(), app.context);
        return error(StatusCode::BAD_REQUEST, &why);
    }
    let mut answer = Answer::new(Arc::clone(&app), prompt.len(), ask.stops);
    let (events, mut reply) = unbounded_channel();
    let max_tokens = ask.max_tokens.unwrap_or(app.context);
    if app
        .requests
        .send(Request { prompt, shared, max_tokens, sampling: ask.sampling, grammar, events })
        .is_err()
    {
        return error(StatusCode::SERVICE_UNAVAILABLE, "the model stopped");
    }
    if !ask.stream {
        return answer.whole(reply).await;
    }
    let (out, stream) = unbounded_channel();
    tokio::spawn(async move {
        // Ending drops `reply`, which cancels the request.
        while let Some(event) = tokio::select! {
            event = reply.recv() => event,
            () = out.closed() => None,
        } {
            for data in answer.stream(event, ask.usage) {
                let _ = out.send(Ok::<_, Infallible>(sse::Event::default().data(data)));
            }
            if answer.stops.found {
                break;
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(stream)).keep_alive(KeepAlive::default()).into_response()
}
