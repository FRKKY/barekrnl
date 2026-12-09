use crate::engine::GenerationRequest;
use crate::qwen4_cohort::{CohortEvent, CohortRequest, CohortScheduler};
use crate::qwen4_prefill::MultimodalPrefillInput;
use crate::scheduler::{BatchScheduler, StreamEvent};
use barekrnl_amd::qwen4_addons::{
    ActiveAddonPlan, AddonKind, AddonSpec, LoadedOutcome, RequestAddonOverrides, SteeringMode,
};
use barekrnl_amd::qwen4_model::Qwen4GpuModel;
use barekrnl_amd::qwen4_vision::{Qwen4VisionTower, VisualGridRun, build_mrope_positions};
use barekrnl_amd::RooflineArbiter;
use barekrnl_core::traits::KvDTypePolicy;
use barekrnl_decode::template::{PromptSegment, VisualPlaceholder, qwen4_video_timestamps};
use barekrnl_decode::{ChatMessage, ChatTemplateEngine, SamplingParams, StreamDelta, StreamingOutputParser, Tokenizer};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use tokio_stream::Stream;

#[derive(Clone)]
pub struct AppState {
    pub sched: Arc<BatchScheduler>,
    pub api_key: Option<String>,
    pub allow_hotswap: bool,
    pub spec_kind: Option<String>,
}

fn check_auth(headers: &HeaderMap, expected: &Option<String>) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    let Some(exp) = expected else {
        return Ok(());
    };
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));
    let xkey = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    if bearer == Some(exp.as_str()) || xkey == Some(exp.as_str()) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"error": {"message": "invalid api key", "type": "auth_error"}})),
        ))
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/completions", post(handle_openai_completions))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/v1/messages/count_tokens", post(handle_anthropic_count_tokens))
        .route("/admin/load", post(handle_admin_load))
        .with_state(state)
}

async fn handle_health(State(st): State<AppState>) -> impl IntoResponse {
    let m = st.sched.engine.model.current();
    let (gtt_used, gtt_total) = RooflineArbiter::read_gtt_bytes();
    Json(serde_json::json!({
        "status": "ok",
        "model": m.model_id,
        "architecture": m.loaded.plan.config.architecture,
        "context": m.loaded.plan.config.max_position_embeddings,
        "gpu": m.hip.as_ref().map(|h| h.isa.gcn_arch_name.as_str()).unwrap_or("cpu"),
        "active_seqs": st.sched.active_count(),
        "gtt_used_mib": gtt_used / (1024 * 1024),
        "gtt_total_mib": gtt_total / (1024 * 1024),
    }))
}

async fn handle_metrics(State(st): State<AppState>) -> impl IntoResponse {
    let reqs = *st.sched.engine.total_requests.lock().unwrap();
    let toks = *st.sched.engine.total_tokens.lock().unwrap();
    let active = st.sched.active_count();
    let (gtt_used, _) = RooflineArbiter::read_gtt_bytes();
    format!(
        "# TYPE barekrnl_requests_total counter\nbarekrnl_requests_total {reqs}\n\
         # TYPE barekrnl_tokens_total counter\nbarekrnl_tokens_total {toks}\n\
         # TYPE barekrnl_active_seqs gauge\nbarekrnl_active_seqs {active}\n\
         # TYPE barekrnl_gtt_used_bytes gauge\nbarekrnl_gtt_used_bytes {gtt_used}\n"
    )
}

async fn handle_models(State(st): State<AppState>) -> impl IntoResponse {
    let m = st.sched.engine.model.current();
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": m.model_id,
            "object": "model",
            "owned_by": "barekrnl",
            "context_length": m.loaded.plan.config.max_position_embeddings
        }]
    }))
}

#[derive(Debug, Clone, Default, Deserialize)]
struct CoreParametersReq {
    #[serde(default)]
    steering_scale: Option<f32>,
    #[serde(default)]
    loop_passes: Option<usize>,
    #[serde(default)]
    loop_exit_strength: Option<f32>,
}

#[derive(Deserialize)]
struct OpenAiChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    response_format: Option<serde_json::Value>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    core_parameters: Option<CoreParametersReq>,
    #[serde(default)]
    steer: Option<serde_json::Value>,
    #[serde(default)]
    lora: Option<serde_json::Value>,
    #[serde(default)]
    adapter: Option<serde_json::Value>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    loop_adapter: Option<String>,
    #[serde(default)]
    loop_passes: Option<usize>,
    #[serde(default)]
    loop_exit_strength: Option<f32>,
}

/// Completion budget when the request names none: `BAREKRNL_DEFAULT_MAX_TOKENS`, else 16384.
/// Callers clamp it to the context that remains.
fn default_max_tokens() -> usize {
    std::env::var("BAREKRNL_DEFAULT_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(16384)
}

fn resolve_enable_thinking(
    explicit: Option<bool>,
    kwargs: Option<&serde_json::Value>,
    default_val: bool,
) -> bool {
    explicit
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|b| b.as_bool())
        })
        .unwrap_or(default_val)
}

fn prompt_starts_in_thinking(rendered: &str) -> bool {
    rendered.trim_end_matches('\n').ends_with("<think>")
}

fn parse_stops(v: &Option<serde_json::Value>) -> Vec<String> {
    match v {
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

fn extract_json_schema(rf: &Option<serde_json::Value>) -> Option<serde_json::Value> {
    let obj = rf.as_ref()?;
    match obj.get("type").and_then(|s| s.as_str()) {
        Some("json_object") => Some(serde_json::json!({"type": "object"})),
        Some("json_schema") => obj.pointer("/json_schema/schema").cloned(),
        _ => None,
    }
}

async fn handle_openai_chat(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let m = st.sched.engine.model.current();
    let enable_thinking = resolve_enable_thinking(req.enable_thinking, req.chat_template_kwargs.as_ref(), true);
    let start_in_thinking = enable_thinking
        && m.templates
            .render(&req.messages, req.tools.as_deref(), true, enable_thinking)
            .is_ok_and(|s| prompt_starts_in_thinking(&s));
    let prompt_tokens = match st.sched.engine.render_prompt(&req.messages, req.tools.as_deref(), enable_thinking) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response(),
    };
    let ctx_max = m.loaded.plan.config.max_position_embeddings;
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or_else(|| 16384.min(ctx_max.saturating_sub(prompt_tokens.len())));

    let mut logit_bias = HashMap::new();
    if let Some(lb) = &req.logit_bias {
        for (k, &v) in lb {
            if let Ok(id) = k.parse::<u32>() {
                logit_bias.insert(id, v);
            }
        }
    }

    let gen_req = GenerationRequest {
        prompt_tokens,
        max_tokens,
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_k: req.top_k.unwrap_or(0),
            top_p: req.top_p.unwrap_or(1.0),
            min_p: req.min_p.unwrap_or(0.0),
            seed: req.seed.unwrap_or(42),
            logit_bias,
            ..SamplingParams::default()
        },
        stop_sequences: parse_stops(&req.stop),
        enable_thinking,
        json_schema: extract_json_schema(&req.response_format),
        logprobs: req.logprobs.unwrap_or(false),
        top_logprobs: req.top_logprobs.unwrap_or(0),
        dump_layer_stats: false,
        spec_kind: st.spec_kind.clone(),
    };

    let model_name = req.model.unwrap_or_else(|| m.model_id.clone());
    let stream_mode = req.stream.unwrap_or(false);
    let mut sched_stream = match st.sched.submit(gen_req.clone()) {
        Ok(s) => s,
        Err((code, msg)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            return (status, Json(serde_json::json!({"error": {"message": msg}}))).into_response();
        }
    };

    if !stream_mode {
        let mut parser = StreamingOutputParser::new(gen_req.stop_sequences, start_in_thinking);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut final_out = None;
        while let Some(ev) = sched_stream.rx.recv().await {
            match ev {
                StreamEvent::Token(t) => {
                    for d in parser.push_bytes(&t.bytes) {
                        match d {
                            StreamDelta::Text(s) => content.push_str(&s),
                            StreamDelta::Thinking(s) => reasoning.push_str(&s),
                            _ => {}
                        }
                    }
                }
                StreamEvent::Done(out) => {
                    for d in parser.finish() {
                        match d {
                            StreamDelta::Text(s) => content.push_str(&s),
                            StreamDelta::Thinking(s) => reasoning.push_str(&s),
                            _ => {}
                        }
                    }
                    final_out = Some(out);
                    break;
                }
                StreamEvent::Error(e) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response();
                }
            }
        }
        let out = final_out.unwrap();
        let mut msg_obj = serde_json::json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            msg_obj["reasoning_content"] = serde_json::Value::String(reasoning);
        }
        return Json(serde_json::json!({
            "id": "chatcmpl-barekrnl",
            "object": "chat.completion",
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": msg_obj,
                "finish_reason": out.finish_reason
            }],
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "total_tokens": out.prompt_tokens + out.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": out.cached_prefix_tokens}
            },
            "timings": {
                "ttft_ms": out.ttft_ms,
                "total_ms": out.total_ms,
                "decode_tok_s": out.decode_tok_s
            }
        }))
        .into_response();
    }

    let sse_stream = openai_sse_stream(sched_stream, model_name, gen_req.stop_sequences, start_in_thinking);
    Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response()
}

fn openai_sse_stream(
    mut sched_stream: crate::scheduler::ScheduledStream,
    model_name: String,
    stops: Vec<String>,
    start_in_thinking: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream_gen(move |tx| async move {
        let mut parser = StreamingOutputParser::new(stops, start_in_thinking);
        while let Some(ev) = sched_stream.rx.recv().await {
            match ev {
                StreamEvent::Token(t) => {
                    for d in parser.push_bytes(&t.bytes) {
                        if let Some(chunk) = delta_to_openai_json(&d, &model_name) {
                            let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                        }
                    }
                }
                StreamEvent::Done(out) => {
                    for d in parser.finish() {
                        if let Some(chunk) = delta_to_openai_json(&d, &model_name) {
                            let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                        }
                    }
                    let done_chunk = serde_json::json!({
                        "id": "chatcmpl-barekrnl",
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": out.finish_reason}],
                        "usage": {
                            "prompt_tokens": out.prompt_tokens,
                            "completion_tokens": out.completion_tokens,
                            "total_tokens": out.prompt_tokens + out.completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": out.cached_prefix_tokens}
                        }
                    });
                    let _ = tx.send(Ok(Event::default().data(done_chunk.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    break;
                }
                StreamEvent::Error(e) => {
                    let _ = tx.send(Ok(Event::default().data(serde_json::json!({"error": e}).to_string()))).await;
                    break;
                }
            }
        }
    })
}

/// A fresh completion identity. OpenAI clients key a stream on a stable, non-empty `id` and a
/// `created` timestamp that every chunk of one completion repeats.
fn completion_identity() -> (String, u64) {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (format!("chatcmpl-{created:x}{seq:06x}"), created)
}

fn stamp(mut v: serde_json::Value, id: &str, created: u64) -> serde_json::Value {
    v["id"] = id.into();
    v["created"] = created.into();
    v
}

fn delta_to_openai_json(d: &StreamDelta, model: &str) -> Option<serde_json::Value> {
    match d {
        StreamDelta::Text(s) => Some(serde_json::json!({
            "id": "chatcmpl-barekrnl",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {"content": s}}]
        })),
        StreamDelta::Thinking(s) => Some(serde_json::json!({
            "id": "chatcmpl-barekrnl",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {"reasoning_content": s}}]
        })),
        StreamDelta::ToolCallStart { id, name } => {
            let idx = id
                .strip_prefix("call_")
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0);
            Some(serde_json::json!({
                "id": "chatcmpl-barekrnl",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}}]
            }))
        }
        StreamDelta::ToolCallArgsDelta { index, partial_json } => Some(serde_json::json!({
            "id": "chatcmpl-barekrnl",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": index, "function": {"arguments": partial_json}}]}}]
        })),
        _ => None,
    }
}

#[derive(Deserialize)]
struct OpenAiCompReq {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    core_parameters: Option<CoreParametersReq>,
    #[serde(default)]
    steer: Option<serde_json::Value>,
    #[serde(default)]
    lora: Option<serde_json::Value>,
    #[serde(default)]
    adapter: Option<serde_json::Value>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    loop_adapter: Option<String>,
    #[serde(default)]
    loop_passes: Option<usize>,
    #[serde(default)]
    loop_exit_strength: Option<f32>,
}

async fn handle_openai_completions(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiCompReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let m = st.sched.engine.model.current();
    let prompt_tokens = m.tokenizer.encode(&req.prompt, false);
    let gen_req = GenerationRequest {
        prompt_tokens,
        max_tokens: req.max_tokens.unwrap_or_else(default_max_tokens),
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            seed: req.seed.unwrap_or(42),
            ..SamplingParams::default()
        },
        stop_sequences: Vec::new(),
        enable_thinking: false,
        json_schema: None,
        logprobs: false,
        top_logprobs: 0,
        dump_layer_stats: false,
        spec_kind: st.spec_kind.clone(),
    };
    let mut sched_stream = match st.sched.submit(gen_req) {
        Ok(s) => s,
        Err((c, msg)) => return (StatusCode::from_u16(c).unwrap_or(StatusCode::BAD_REQUEST), Json(serde_json::json!({"error": msg}))).into_response(),
    };
    let mut text = String::new();
    let mut finish = "length".to_string();
    while let Some(ev) = sched_stream.rx.recv().await {
        match ev {
            StreamEvent::Token(t) => text.push_str(&String::from_utf8_lossy(&t.bytes)),
            StreamEvent::Done(out) => {
                finish = out.finish_reason;
                break;
            }
            StreamEvent::Error(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
        }
    }
    Json(serde_json::json!({
        "id": "cmpl-barekrnl",
        "object": "text_completion",
        "model": req.model.unwrap_or(m.model_id.clone()),
        "choices": [{"index": 0, "text": text, "finish_reason": finish}]
    }))
    .into_response()
}

#[derive(Deserialize)]
struct AnthropicMsgReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<serde_json::Value>,
    #[serde(default)]
    system: Option<serde_json::Value>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    thinking: Option<serde_json::Value>,
    #[serde(default)]
    core_parameters: Option<CoreParametersReq>,
    #[serde(default)]
    steer: Option<serde_json::Value>,
    #[serde(default)]
    lora: Option<serde_json::Value>,
    #[serde(default)]
    adapter: Option<serde_json::Value>,
    #[serde(default)]
    lora_scale: Option<f32>,
    #[serde(default)]
    loop_adapter: Option<String>,
    #[serde(default)]
    loop_passes: Option<usize>,
    #[serde(default)]
    loop_exit_strength: Option<f32>,
}

fn convert_anthropic_messages(system: &Option<serde_json::Value>, msgs: &[serde_json::Value]) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        let s = match sys {
            serde_json::Value::String(x) => x.clone(),
            serde_json::Value::Array(arr) => arr
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !s.is_empty() {
            out.push(ChatMessage {
                role: "system".into(),
                content: Some(s.into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
    }
    for m in msgs {
        let role = m.get("role").and_then(|s| s.as_str()).unwrap_or("user").to_string();
        let content = match m.get("content") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        out.push(ChatMessage {
            role,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }
    out
}

async fn handle_anthropic_count_tokens(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMsgReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let chat_msgs = convert_anthropic_messages(&req.system, &req.messages);
    let enable_thinking = req.thinking.is_some();
    match st.sched.engine.render_prompt(&chat_msgs, req.tools.as_deref(), enable_thinking) {
        Ok(toks) => Json(serde_json::json!({"input_tokens": toks.len()})).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

async fn handle_anthropic_messages(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMsgReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let _anthropic_ver = headers.get("anthropic-version").and_then(|v| v.to_str().ok());
    let m = st.sched.engine.model.current();
    let enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("type"))
        .and_then(|s| s.as_str())
        .map(|s| s == "enabled")
        .unwrap_or(false);
    let chat_msgs = convert_anthropic_messages(&req.system, &req.messages);
    let prompt_tokens = match st.sched.engine.render_prompt(&chat_msgs, req.tools.as_deref(), enable_thinking) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response(),
    };
    let prompt_len = prompt_tokens.len();
    let stops = req.stop_sequences.clone().unwrap_or_default();
    let gen_req = GenerationRequest {
        prompt_tokens,
        max_tokens: req.max_tokens,
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(0),
            ..SamplingParams::default()
        },
        stop_sequences: stops.clone(),
        enable_thinking,
        json_schema: None,
        logprobs: false,
        top_logprobs: 0,
        dump_layer_stats: false,
        spec_kind: st.spec_kind.clone(),
    };
    let model_name = req.model.unwrap_or_else(|| m.model_id.clone());
    let mut sched_stream = match st.sched.submit(gen_req) {
        Ok(s) => s,
        Err((c, msg)) => return (StatusCode::from_u16(c).unwrap_or(StatusCode::TOO_MANY_REQUESTS), Json(serde_json::json!({"error": {"type": "overloaded_error", "message": msg}}))).into_response(),
    };

    if !req.stream.unwrap_or(false) {
        let mut parser = StreamingOutputParser::new(stops, false);
        let mut blocks = Vec::new();
        let mut thinking_buf = String::new();
        let mut text_buf = String::new();
        let mut out_final = None;
        while let Some(ev) = sched_stream.rx.recv().await {
            match ev {
                StreamEvent::Token(t) => {
                    for d in parser.push_bytes(&t.bytes) {
                        match d {
                            StreamDelta::Thinking(s) => thinking_buf.push_str(&s),
                            StreamDelta::Text(s) => text_buf.push_str(&s),
                            _ => {}
                        }
                    }
                }
                StreamEvent::Done(out) => {
                    for d in parser.finish() {
                        match d {
                            StreamDelta::Thinking(s) => thinking_buf.push_str(&s),
                            StreamDelta::Text(s) => text_buf.push_str(&s),
                            _ => {}
                        }
                    }
                    out_final = Some(out);
                    break;
                }
                StreamEvent::Error(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
            }
        }
        if !thinking_buf.is_empty() {
            blocks.push(serde_json::json!({"type": "thinking", "thinking": thinking_buf}));
        }
        blocks.push(serde_json::json!({"type": "text", "text": text_buf}));
        let out = out_final.unwrap();
        return Json(serde_json::json!({
            "id": "msg_barekrnl",
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": blocks,
            "stop_reason": if out.finish_reason == "stop" { "end_turn" } else { "max_tokens" },
            "usage": {
                "input_tokens": out.prompt_tokens,
                "output_tokens": out.completion_tokens,
                "cache_read_input_tokens": out.cached_prefix_tokens
            }
        }))
        .into_response();
    }

    // Anthropic Messages SSE state machine: message_start -> content_block_start/delta/stop -> message_delta -> message_stop
    let sse_stream = async_stream_gen(move |tx| async move {
        let start = serde_json::json!({
            "type": "message_start",
            "message": {
                "id": "msg_barekrnl",
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [],
                "stop_reason": null,
                "usage": {"input_tokens": prompt_len, "output_tokens": 0, "cache_read_input_tokens": 0}
            }
        });
        let _ = tx.send(Ok(Event::default().event("message_start").data(start.to_string()))).await;

        let mut parser = StreamingOutputParser::new(stops, false);
        let mut block_open: Option<(&'static str, usize)> = None;
        let mut next_idx = 0usize;

        while let Some(ev) = sched_stream.rx.recv().await {
            match ev {
                StreamEvent::Token(t) => {
                    for d in parser.push_bytes(&t.bytes) {
                        emit_anthropic_delta(&d, &mut block_open, &mut next_idx, &tx).await;
                    }
                }
                StreamEvent::Done(out) => {
                    for d in parser.finish() {
                        emit_anthropic_delta(&d, &mut block_open, &mut next_idx, &tx).await;
                    }
                    if let Some((_, idx)) = block_open.take() {
                        let stop = serde_json::json!({"type": "content_block_stop", "index": idx});
                        let _ = tx.send(Ok(Event::default().event("content_block_stop").data(stop.to_string()))).await;
                    }
                    let md = serde_json::json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": if out.finish_reason == "stop" { "end_turn" } else { "max_tokens" }},
                        "usage": {"output_tokens": out.completion_tokens, "cache_read_input_tokens": out.cached_prefix_tokens}
                    });
                    let _ = tx.send(Ok(Event::default().event("message_delta").data(md.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().event("message_stop").data("{\"type\":\"message_stop\"}"))).await;
                    break;
                }
                StreamEvent::Error(e) => {
                    let err = serde_json::json!({"type": "error", "error": {"type": "api_error", "message": e}});
                    let _ = tx.send(Ok(Event::default().event("error").data(err.to_string()))).await;
                    break;
                }
            }
        }
    });
    Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response()
}

async fn switch_anthropic_block(
    kind: &'static str,
    init_obj: serde_json::Value,
    bo: &mut Option<(&'static str, usize)>,
    ni: &mut usize,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
) -> usize {
    if let Some((cur, idx)) = *bo {
        if cur == kind {
            return idx;
        }
        let stop = serde_json::json!({"type": "content_block_stop", "index": idx});
        let _ = tx.send(Ok(Event::default().event("content_block_stop").data(stop.to_string()))).await;
    }
    let idx = *ni;
    *ni += 1;
    *bo = Some((kind, idx));
    let start = serde_json::json!({"type": "content_block_start", "index": idx, "content_block": init_obj});
    let _ = tx.send(Ok(Event::default().event("content_block_start").data(start.to_string()))).await;
    idx
}

async fn emit_anthropic_delta(
    d: &StreamDelta,
    block_open: &mut Option<(&'static str, usize)>,
    next_idx: &mut usize,
    tx: &tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
) {
    match d {
        StreamDelta::Thinking(s) => {
            let idx = switch_anthropic_block("thinking", serde_json::json!({"type": "thinking", "thinking": ""}), block_open, next_idx, tx).await;
            let ev = serde_json::json!({"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": s}});
            let _ = tx.send(Ok(Event::default().event("content_block_delta").data(ev.to_string()))).await;
        }
        StreamDelta::Text(s) => {
            let idx = switch_anthropic_block("text", serde_json::json!({"type": "text", "text": ""}), block_open, next_idx, tx).await;
            let ev = serde_json::json!({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": s}});
            let _ = tx.send(Ok(Event::default().event("content_block_delta").data(ev.to_string()))).await;
        }
        StreamDelta::ToolCallStart { id, name } => {
            let _ = switch_anthropic_block("tool_use", serde_json::json!({"type": "tool_use", "id": id, "name": name, "input": {}}), block_open, next_idx, tx).await;
        }
        StreamDelta::ToolCallArgsDelta { partial_json, .. } => {
            if let Some(("tool_use", idx)) = *block_open {
                let ev = serde_json::json!({"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": partial_json}});
                let _ = tx.send(Ok(Event::default().event("content_block_delta").data(ev.to_string()))).await;
            }
        }
        StreamDelta::ToolCallEnd { .. } => {
            if let Some(("tool_use", idx)) = block_open.take() {
                let stop = serde_json::json!({"type": "content_block_stop", "index": idx});
                let _ = tx.send(Ok(Event::default().event("content_block_stop").data(stop.to_string()))).await;
            }
        }
        StreamDelta::Stopped => {}
    }
}

#[derive(Deserialize)]
struct AdminLoadReq {
    model_path: String,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    use_hip: Option<bool>,
}

#[derive(Serialize)]
struct AdminLoadResp {
    status: &'static str,
    model_id: String,
}

async fn handle_admin_load(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AdminLoadReq>,
) -> Response {
    if !st.allow_hotswap {
        return (StatusCode::FORBIDDEN, Json(serde_json::json!({"error": "hotswap disabled; start with --allow-hotswap"}))).into_response();
    }
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let path = PathBuf::from(&req.model_path);
    match st.sched.engine.hot_swap(&path, req.model_id, req.use_hip.unwrap_or(true)) {
        Ok(id) => Json(AdminLoadResp { status: "ok", model_id: id }).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response(),
    }
}

pub fn default_kv_policy(strict: bool) -> KvDTypePolicy {
    if strict {
        KvDTypePolicy::StrictBF16
    } else {
        KvDTypePolicy::AutoQ8Above16K
    }
}

fn async_stream_gen<F, Fut>(f: F) -> impl Stream<Item = Result<Event, Infallible>>
where
    F: FnOnce(tokio::sync::mpsc::Sender<Result<Event, Infallible>>) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    tokio::spawn(f(tx));
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

#[derive(Clone)]
pub struct Qwen4AppState {
    pub model_id: String,
    pub tokenizer: Arc<Tokenizer>,
    pub templates: Arc<ChatTemplateEngine>,
    pub cohort: Arc<CohortScheduler>,
    pub model: Option<Arc<Qwen4GpuModel>>,
    pub vision: Option<Arc<Qwen4VisionTower>>,
    pub api_key: Option<String>,
    pub max_context: usize,
    pub gpu_arch: String,
    pub gpu_cus: u32,
    pub cpu_threads: usize,
    pub xdna_report: barekrnl_amd::XdnaProbeReport,
    pub ple_ring_stats: Arc<crate::uma_ple_ring::UmaPleRingStats>,
    pub plug_calib: Option<crate::plug_calib::PlugCalibration>,
}

const MAX_VISION_BODY_BYTES: usize = 256 * 1024 * 1024;

pub fn build_qwen4_router(state: Qwen4AppState) -> Router {
    Router::new()
        .route("/health", get(q4_handle_health))
        .route("/metrics", get(q4_handle_metrics))
        .route("/v1/models", get(q4_handle_models))
        .route("/v1/addons", get(q4_handle_addons_list))
        .route("/v1/addons/load", post(q4_handle_addons_load))
        .route("/v1/addons/unload", post(q4_handle_addons_unload))
        .route("/v1/chat/completions", post(q4_handle_openai_chat))
        .route("/v1/completions", post(q4_handle_openai_completions))
        .route("/v1/messages", post(q4_handle_anthropic_messages))
        .route("/v1/messages/count_tokens", post(q4_handle_anthropic_count_tokens))
        .layer(DefaultBodyLimit::max(MAX_VISION_BODY_BYTES))
        .with_state(state)
}

fn bad_req(msg: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({"error": {"message": msg.into(), "type": "invalid_request_error"}})),
    )
        .into_response()
}

fn parse_lora_names_val(v: Option<&serde_json::Value>, out: &mut Vec<String>) -> Result<(), String> {
    let Some(val) = v else { return Ok(()) };
    match val {
        serde_json::Value::Null => Ok(()),
        serde_json::Value::String(s) => {
            if !s.trim().is_empty() {
                out.push(s.trim().to_string());
            }
            Ok(())
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| "`lora`/`adapter` array entries must be strings".to_string())?;
                if !s.trim().is_empty() {
                    out.push(s.trim().to_string());
                }
            }
            Ok(())
        }
        _ => Err("`lora`/`adapter` must be a string or array of strings".to_string()),
    }
}

fn resolve_q4_addons(
    st: &Qwen4AppState,
    req_model: Option<&str>,
    core_parameters: Option<&CoreParametersReq>,
    steer: Option<&serde_json::Value>,
    lora: Option<&serde_json::Value>,
    adapter: Option<&serde_json::Value>,
    lora_scale: Option<f32>,
    loop_adapter: Option<&str>,
    loop_passes: Option<usize>,
    loop_exit_strength: Option<f32>,
) -> Result<(String, ActiveAddonPlan), Response> {
    let model_name = req_model
        .map(|s| s.to_string())
        .unwrap_or_else(|| st.model_id.clone());
    let mut steer_map = BTreeMap::new();
    if let Some(sv) = steer && !sv.is_null() {
        let obj = sv
            .as_object()
            .ok_or_else(|| bad_req("`steer` must be a JSON object mapping addon names to numbers"))?;
        for (k, v) in obj {
            let num = v
                .as_f64()
                .ok_or_else(|| bad_req(format!("`steer.{k}` must be a finite number")))?;
            if !num.is_finite() {
                return Err(bad_req(format!("`steer.{k}` must be a finite number")));
            }
            steer_map.insert(k.clone(), num as f32);
        }
    }
    let mut lora_names = Vec::new();
    parse_lora_names_val(lora, &mut lora_names).map_err(bad_req)?;
    parse_lora_names_val(adapter, &mut lora_names).map_err(bad_req)?;
    if lora_names.is_empty()
        && let Some(rm) = req_model
        && rm != st.model_id
        && let Some((base, suffix)) = rm.rsplit_once(':')
        && !suffix.is_empty()
        && (base == st.model_id || !base.is_empty())
    {
        lora_names.push(suffix.to_string());
    }
    let eff_loop_name = loop_adapter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let eff_loop_passes = loop_passes.or_else(|| core_parameters.and_then(|c| c.loop_passes));
    let eff_loop_exit = loop_exit_strength.or_else(|| core_parameters.and_then(|c| c.loop_exit_strength));
    if let Some(es) = eff_loop_exit
        && !es.is_finite()
    {
        return Err(bad_req("`loop_exit_strength` must be finite"));
    }
    let overrides = RequestAddonOverrides {
        core_steering_scale: core_parameters.and_then(|c| c.steering_scale),
        steer_map,
        lora_names,
        lora_scale,
        loop_name: eff_loop_name,
        loop_passes: eff_loop_passes,
        loop_exit_strength: eff_loop_exit,
    };
    let Some(addons_lock) = st.cohort.addons() else {
        if overrides.core_steering_scale.unwrap_or(0.0) != 0.0
            || !overrides.steer_map.is_empty()
            || !overrides.lora_names.is_empty()
            || overrides.loop_name.is_some()
            || overrides.loop_passes.unwrap_or(1) > 1
        {
            return Err(bad_req("addons are not supported on this backend"));
        }
        return Ok((model_name, ActiveAddonPlan::default()));
    };
    let reg = addons_lock
        .read()
        .map_err(|_| bad_req("addons lock poisoned"))?;
    let plan = reg.resolve_request_plan(&overrides).map_err(bad_req)?;
    Ok((model_name, plan))
}

#[derive(Deserialize)]
struct LoadAddonReq {
    path: String,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    layers: Option<String>,
    #[serde(default)]
    default_scale: Option<f32>,
}

#[derive(Deserialize)]
struct UnloadAddonReq {
    name: String,
    #[serde(default)]
    kind: Option<String>,
}

async fn q4_handle_addons_list(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let Some(addons_lock) = st.cohort.addons() else {
        return bad_req("addons not initialized");
    };
    let snap = match addons_lock.read() {
        Ok(reg) => reg.snapshot(),
        Err(_) => return bad_req("addons lock poisoned"),
    };
    Json(snap).into_response()
}

async fn q4_handle_addons_load(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
    Json(req): Json<LoadAddonReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let Some(addons_lock) = st.cohort.addons() else {
        return bad_req("addons not initialized");
    };
    let kind = match req.kind.as_deref().unwrap_or("auto").to_ascii_lowercase().as_str() {
        "auto" => AddonKind::Auto,
        "steer" | "steering" => AddonKind::Steering,
        "lora" | "adapter" => AddonKind::Lora,
        "ple" => AddonKind::Ple,
        "loop" | "looping" => AddonKind::Loop,
        other => return bad_req(format!("unknown addon kind `{other}`")),
    };
    let mode = match req.mode.as_deref() {
        None => None,
        Some(m) => match m.to_ascii_lowercase().as_str() {
            "add" => Some(SteeringMode::Add),
            "project" | "proj" | "subspace" => Some(SteeringMode::Project),
            other => return bad_req(format!("unknown steering mode `{other}`")),
        },
    };
    let layer_range = match req.layers.as_deref() {
        None => None,
        Some(s) => match s.split_once('-') {
            Some((a, b)) => match (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                (Ok(sa), Ok(sb)) if sb >= sa => Some((sa, sb)),
                _ => return bad_req(format!("invalid layer range `{s}`")),
            },
            None => return bad_req(format!("invalid layer range `{s}` (expected A-B)")),
        },
    };
    let spec = AddonSpec {
        kind,
        name: req.name.filter(|s| !s.trim().is_empty()),
        mode,
        layer_range,
        default_scale: req.default_scale,
        path: PathBuf::from(&req.path),
    };
    let snap = {
        let mut reg = match addons_lock.write() {
            Ok(g) => g,
            Err(_) => return bad_req("addons lock poisoned"),
        };
        match reg.load_spec(&spec) {
            Ok(LoadedOutcome::Ple { table, .. }) => {
                if let Some(ref m) = st.model {
                    m.set_ple_table(Some(table));
                }
            }
            Ok(_) => {}
            Err(e) => return bad_req(e),
        }
        reg.snapshot()
    };
    st.cohort.invalidate_caches();
    Json(snap).into_response()
}

async fn q4_handle_addons_unload(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
    Json(req): Json<UnloadAddonReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let Some(addons_lock) = st.cohort.addons() else {
        return bad_req("addons not initialized");
    };
    let kind = match req.kind.as_deref() {
        None => None,
        Some(k) => match k.to_ascii_lowercase().as_str() {
            "steer" | "steering" => Some(AddonKind::Steering),
            "lora" | "adapter" => Some(AddonKind::Lora),
            "loop" | "looping" => Some(AddonKind::Loop),
            other => return bad_req(format!("cannot unload kind `{other}`")),
        },
    };
    let (removed, snap) = {
        let mut reg = match addons_lock.write() {
            Ok(g) => g,
            Err(_) => return bad_req("addons lock poisoned"),
        };
        match reg.unload(&req.name, kind) {
            Ok(r) => (r, reg.snapshot()),
            Err(e) => return bad_req(e),
        }
    };
    if !removed {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": {"message": format!("addon `{}` not found", req.name)}})),
        )
            .into_response();
    }
    st.cohort.invalidate_caches();
    Json(snap).into_response()
}

async fn q4_handle_health(State(st): State<Qwen4AppState>) -> impl IntoResponse {
    let (gtt_used, gtt_total) = RooflineArbiter::read_gtt_bytes();
    let addons_summary = st.cohort.addons().and_then(|a| a.read().ok()).map(|reg| {
        let snap = reg.snapshot();
        serde_json::json!({
            "steering": snap.steering.len(),
            "loras": snap.loras.len(),
            "loops": snap.loops.len(),
            "ple": snap.ple.is_some(),
            "epoch": snap.epoch,
        })
    });
    let (df_loaded, df_bs, df_tap, df_calls, df_al) = st.cohort.dflash_stats();
    let vis_json = match &st.vision {
        Some(v) => serde_json::json!({
            "loaded": true,
            "depth": v.cfg.depth,
            "hidden_size": v.cfg.hidden_size,
            "out_hidden_size": v.cfg.out_hidden_size,
        }),
        None => serde_json::json!({
            "loaded": false,
            "depth": 0,
            "hidden_size": 0,
            "out_hidden_size": 0,
        }),
    };
    let active_backend = barekrnl_amd::backend_for_kind(barekrnl_core::formats::ModelFormatKind::Exl3);
    let registered_backends: Vec<String> = [
        barekrnl_core::formats::ModelFormatKind::Exl3,
        barekrnl_core::formats::ModelFormatKind::Gguf,
        barekrnl_core::formats::ModelFormatKind::SafeTensors,
        barekrnl_core::formats::ModelFormatKind::Nvfp4,
    ]
    .into_iter()
    .map(|k| barekrnl_amd::backend_for_kind(k).name().to_string())
    .collect();
    Json(serde_json::json!({
        "status": "ok",
        "model": st.model_id,
        "architecture": "Qwen4ExpForConditionalGeneration",
        "context": st.max_context,
        "gpu": st.gpu_arch,
        "active_sessions": st.cohort.active_count(),
        "max_sessions": st.cohort.max_sessions,
        "gtt_used_mib": gtt_used / (1024 * 1024),
        "gtt_total_mib": gtt_total / (1024 * 1024),
        "addons": addons_summary,
        "vision": vis_json,
        "dflash": {
            "loaded": df_loaded,
            "block_size": df_bs,
            "tap_mode": df_tap,
            "calls": df_calls,
            "mean_al": df_al,
        },
        "hardware": {
            "cpu_threads": st.cpu_threads,
            "gpu_cus": st.gpu_cus,
            "dma_copy_stream": true,
            "uma_ple_ring": {
                "enabled": true,
                "double_buffered": true,
                "prefill_overlapped_chunks": st.ple_ring_stats.prefill_overlapped_chunks.load(std::sync::atomic::Ordering::Relaxed),
                "decode_ring_steps": st.ple_ring_stats.decode_ring_steps.load(std::sync::atomic::Ordering::Relaxed),
            },
            "xdna_npu": st.xdna_report,
        },
        "quant_backend": {
            "active": active_backend.name(),
            "registered": registered_backends,
            "supported_formats": [
                "EXL3", "Q4_K", "Q6_K", "Q8_0", "F16", "BF16", "FP8E4M3FN", "FP8E4M3FNUZ", "MXFP4"
            ],
        },
        "calibration": st.plug_calib,
    }))
}

async fn q4_handle_metrics(State(st): State<Qwen4AppState>) -> impl IntoResponse {
    let (gtt_used, _) = RooflineArbiter::read_gtt_bytes();
    format!(
        "# TYPE barekrnl_requests_total counter\nbarekrnl_requests_total {}\n\
         # TYPE barekrnl_tokens_total counter\nbarekrnl_tokens_total {}\n\
         # TYPE barekrnl_active_sessions gauge\nbarekrnl_active_sessions {}\n\
         # TYPE barekrnl_gtt_used_bytes gauge\nbarekrnl_gtt_used_bytes {gtt_used}\n",
        st.cohort.total_requests(),
        st.cohort.total_tokens(),
        st.cohort.active_count()
    )
}

async fn q4_handle_models(State(st): State<Qwen4AppState>) -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "owned_by": "barekrnl",
            "context_length": st.max_context
        }]
    }))
}

async fn q4_handle_openai_chat(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let (model_name, mut addon_plan) = match resolve_q4_addons(
        &st,
        req.model.as_deref(),
        req.core_parameters.as_ref(),
        req.steer.as_ref(),
        req.lora.as_ref(),
        req.adapter.as_ref(),
        req.lora_scale,
        req.loop_adapter.as_deref(),
        req.loop_passes,
        req.loop_exit_strength,
    ) {
        Ok(x) => x,
        Err(resp) => return resp,
    };
    let enable_thinking = resolve_enable_thinking(req.enable_thinking, req.chat_template_kwargs.as_ref(), true);
    let effort = barekrnl_decode::template::qwen4_effort(enable_thinking, req.reasoning_effort.as_deref());
    let enable_thinking = effort != "off";
    let (segs, has_visuals) = match st.templates.render_multimodal_segments_with_effort(
        &req.messages,
        req.tools.as_deref(),
        true,
        effort,
    ) {
        Ok(x) => x,
        Err(e) => return bad_req(e),
    };
    let (prompt_tokens, start_in_thinking, mm_input) = if !has_visuals {
        let rendered = match &segs[0] {
            PromptSegment::Text(t) => t.as_str(),
            _ => "",
        };
        (
            st.tokenizer.encode(rendered, true),
            prompt_starts_in_thinking(rendered),
            None,
        )
    } else {
        let Some(ref vis) = st.vision else {
            return bad_req("vision tower is not loaded on this server");
        };
        let Some(ref q4_model) = st.model else {
            return bad_req("multimodal vision requires Qwen4 model");
        };
        let vis_start_id = q4_model.cfg.vision_start_token_id;
        let vis_end_id = q4_model.cfg.vision_end_token_id;
        let img_tok_id = q4_model.cfg.image_token_id;
        let vid_tok_id = q4_model.cfg.video_token_id;
        let merge = vis.cfg.spatial_merge_size;

        let mut prompt_tokens: Vec<u32> = Vec::new();
        let mut grid_runs: Vec<VisualGridRun> = Vec::new();
        let mut vis_embeds_f32: Vec<f32> = Vec::new();
        let mut vis_digests: Vec<[u8; 32]> = Vec::new();
        let mut last_text_tail = String::new();

        for seg in segs {
            match seg {
                PromptSegment::Text(txt) => {
                    prompt_tokens.extend(st.tokenizer.encode(&txt, true));
                    last_text_tail = txt;
                }
                PromptSegment::Visual(vpart) => match vpart {
                    VisualPlaceholder::ImageUrl(url) => {
                        let enc = match vis.encode_image_url(&url) {
                            Ok(e) => e,
                            Err(e) => return bad_req(e),
                        };
                        let n_tok = enc.merged_tokens(merge);
                        prompt_tokens.push(vis_start_id);
                        prompt_tokens.extend(std::iter::repeat_n(img_tok_id, n_tok));
                        prompt_tokens.push(vis_end_id);
                        grid_runs.push(VisualGridRun {
                            is_video: false,
                            grid_thw: enc.grid_thw,
                        });
                        vis_embeds_f32.extend_from_slice(&enc.embeds_f32);
                        vis_digests.push(enc.digest);
                    }
                    VisualPlaceholder::VideoFrames { urls, fps } => {
                        let enc = match vis.encode_video_urls(&urls) {
                            Ok(e) => e,
                            Err(e) => return bad_req(e),
                        };
                        let (t_grid, gh, gw) = enc.grid_thw;
                        let frame_tok = (gh / merge) * (gw / merge);
                        let timestamps = qwen4_video_timestamps(
                            urls.len(),
                            fps,
                            vis.cfg.temporal_patch_size,
                        );
                        for ts in timestamps.into_iter().take(t_grid) {
                            prompt_tokens.extend(
                                st.tokenizer.encode(&format!("<{ts:.1} seconds>"), true),
                            );
                            prompt_tokens.push(vis_start_id);
                            prompt_tokens.extend(std::iter::repeat_n(vid_tok_id, frame_tok));
                            prompt_tokens.push(vis_end_id);
                        }
                        grid_runs.push(VisualGridRun {
                            is_video: true,
                            grid_thw: enc.grid_thw,
                        });
                        vis_embeds_f32.extend_from_slice(&enc.embeds_f32);
                        vis_digests.push(enc.digest);
                    }
                },
            }
        }
        let (pos3, rope_pos_delta, vis_token_positions) = match build_mrope_positions(
            &prompt_tokens,
            &grid_runs,
            img_tok_id,
            vid_tok_id,
            merge,
        ) {
            Ok(x) => x,
            Err(e) => return bad_req(e),
        };
        let mut h = addon_plan.addon_hash ^ 0x9E37_79B9_7F4A_7C15u64;
        for d in &vis_digests {
            for chunk in d.as_chunks::<8>().0 {
                let v = u64::from_le_bytes(*chunk);
                h = h.rotate_left(7) ^ v;
                h = h.wrapping_mul(0x1000_0000_01B3u64);
            }
        }
        addon_plan.addon_hash = h | (1u64 << 63);
        (
            prompt_tokens,
            prompt_starts_in_thinking(&last_text_tail),
            Some(MultimodalPrefillInput {
                vis_embeds_f32,
                vis_token_positions,
                pos3,
                rope_pos_delta,
            }),
        )
    };
    let prompt_len = prompt_tokens.len();
    if prompt_tokens.is_empty() || prompt_len >= st.max_context {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "invalid prompt length"}))).into_response();
    }
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or_else(default_max_tokens)
        .min(st.max_context.saturating_sub(prompt_len).max(1));
    let mut logit_bias = HashMap::new();
    if let Some(lb) = &req.logit_bias {
        for (k, &v) in lb {
            if let Ok(id) = k.parse::<u32>() {
                logit_bias.insert(id, v);
            }
        }
    }
    let stops = parse_stops(&req.stop);
    let thinking_budget = req.thinking_budget.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.get("thinking_budget"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
    });
    let want_logprobs = req.logprobs.unwrap_or(false);
    let top_logprobs_n = req.top_logprobs.unwrap_or(0);
    let cohort_req = CohortRequest {
        prompt_tokens,
        max_tokens,
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(0),
            min_p: req.min_p.unwrap_or(0.0),
            repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            logit_bias,
            seed: req.seed.unwrap_or(42),
        },
        json_schema: extract_json_schema(&req.response_format),
        stop_sequences: stops.clone(),
        enable_thinking,
        thinking_budget,
        logprobs: want_logprobs,
        top_logprobs: top_logprobs_n,
        addon_plan,
        mm: mm_input,
    };
    let stream_mode = req.stream.unwrap_or(false);
    let mut c_stream = match st.cohort.submit(cohort_req) {
        Ok(s) => s,
        Err((code, msg)) => {
            return (
                StatusCode::from_u16(code).unwrap_or(StatusCode::TOO_MANY_REQUESTS),
                Json(serde_json::json!({"error": {"message": msg}})),
            )
                .into_response();
        }
    };

    if !stream_mode {
        let mut parser = StreamingOutputParser::new(stops, start_in_thinking);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<serde_json::Value> = Vec::new();
        let mut cur_tool: Option<(String, String, String)> = None;
        let mut lp_content: Vec<serde_json::Value> = Vec::new();
        let mut done_info = (0usize, 0usize, "stop", 0.0f64, 0.0f64);
        while let Some(ev) = c_stream.rx.recv().await {
            match ev {
                CohortEvent::Logprob(lp) => {
                    let s = st.tokenizer.decode(&[lp.token_id]);
                    let bytes: Vec<u8> = s.as_bytes().to_vec();
                    let tops: Vec<serde_json::Value> = lp
                        .top_logprobs
                        .iter()
                        .map(|&(tid, lpv)| {
                            let ts = st.tokenizer.decode(&[tid]);
                            let tb: Vec<u8> = ts.as_bytes().to_vec();
                            serde_json::json!({"token": ts, "logprob": lpv, "bytes": tb})
                        })
                        .collect();
                    lp_content.push(serde_json::json!({"token": s, "logprob": lp.logprob, "bytes": bytes, "top_logprobs": tops}));
                }
                CohortEvent::Delta(bytes) => {
                    for d in parser.push_bytes(&bytes) {
                        match d {
                            StreamDelta::Text(s) => content.push_str(&s),
                            StreamDelta::Thinking(s) => reasoning.push_str(&s),
                            StreamDelta::ToolCallStart { id, name } => cur_tool = Some((id, name, String::new())),
                            StreamDelta::ToolCallArgsDelta { partial_json, .. } => {
                                if let Some((_, _, ref mut args)) = cur_tool {
                                    args.push_str(&partial_json);
                                }
                            }
                            StreamDelta::ToolCallEnd { .. } => {
                                if let Some((id, name, args)) = cur_tool.take() {
                                    tool_calls.push(serde_json::json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}));
                                }
                            }
                            StreamDelta::Stopped => {}
                        }
                    }
                }
                CohortEvent::Done { completion_tokens, cached_prefix_tokens, finish_reason, ttft_ms, decode_tok_s, .. } => {
                    for d in parser.finish() {
                        match d {
                            StreamDelta::Text(s) => content.push_str(&s),
                            StreamDelta::Thinking(s) => reasoning.push_str(&s),
                            _ => {}
                        }
                    }
                    done_info = (completion_tokens, cached_prefix_tokens, finish_reason, ttft_ms, decode_tok_s);
                    break;
                }
                CohortEvent::Error(e) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response();
                }
            }
        }
        let (comp_len, cached, finish_reason, ttft_ms, dec_tps) = done_info;
        let final_finish_reason = if !tool_calls.is_empty() && finish_reason == "stop" {
            "tool_calls"
        } else {
            finish_reason
        };
        let mut msg_obj = serde_json::json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            msg_obj["reasoning_content"] = serde_json::Value::String(reasoning);
        }
        if !tool_calls.is_empty() {
            msg_obj["tool_calls"] = serde_json::Value::Array(tool_calls);
        }
        let mut choice_obj = serde_json::json!({
            "index": 0,
            "message": msg_obj,
            "finish_reason": final_finish_reason
        });
        if want_logprobs {
            choice_obj["logprobs"] = serde_json::json!({"content": lp_content});
        }
        let (id, created) = completion_identity();
        return Json(serde_json::json!({
            "id": id,
            "created": created,
            "object": "chat.completion",
            "model": model_name,
            "choices": [choice_obj],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_len,
                "total_tokens": prompt_len + comp_len,
                "prompt_tokens_details": {"cached_tokens": cached}
            },
            "timings": {
                "ttft_ms": ttft_ms,
                "decode_tok_s": dec_tps
            }
        }))
        .into_response();
    }

    let tok_for_sse = st.tokenizer.clone();
    let sse = async_stream_gen(move |tx| async move {
        let (id, created) = completion_identity();
        let role_chunk = serde_json::json!({
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]
        });
        if tx.send(Ok(Event::default().data(stamp(role_chunk, &id, created).to_string()))).await.is_err() {
            return;
        }
        let mut parser = StreamingOutputParser::new(stops, start_in_thinking);
        let mut done_info = (0usize, 0usize, "stop");
        let mut saw_tool_call = false;
        while let Some(ev) = c_stream.rx.recv().await {
            match ev {
                CohortEvent::Logprob(lp) => {
                    if want_logprobs {
                        let s = tok_for_sse.decode(&[lp.token_id]);
                        let bytes: Vec<u8> = s.as_bytes().to_vec();
                        let tops: Vec<serde_json::Value> = lp
                            .top_logprobs
                            .iter()
                            .map(|&(tid, lpv)| {
                                let ts = tok_for_sse.decode(&[tid]);
                                let tb: Vec<u8> = ts.as_bytes().to_vec();
                                serde_json::json!({"token": ts, "logprob": lpv, "bytes": tb})
                            })
                            .collect();
                        let chunk = serde_json::json!({
                            "id": id,
                            "created": created,
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "logprobs": {"content": [{"token": s, "logprob": lp.logprob, "bytes": bytes, "top_logprobs": tops}]}}]
                        });
                        if tx.send(Ok(Event::default().data(chunk.to_string()))).await.is_err() {
                            return;
                        }
                    }
                }
                CohortEvent::Delta(bytes) => {
                    for d in parser.push_bytes(&bytes) {
                        if matches!(d, StreamDelta::ToolCallStart { .. }) {
                            saw_tool_call = true;
                        }
                        if let Some(chunk) = delta_to_openai_json(&d, &model_name) {
                            if tx.send(Ok(Event::default().data(stamp(chunk, &id, created).to_string()))).await.is_err() {
                                return;
                            }
                        }
                    }
                }
                CohortEvent::Done { completion_tokens, cached_prefix_tokens, finish_reason, .. } => {
                    for d in parser.finish() {
                        if matches!(d, StreamDelta::ToolCallStart { .. }) {
                            saw_tool_call = true;
                        }
                        if let Some(chunk) = delta_to_openai_json(&d, &model_name) {
                            let _ = tx.send(Ok(Event::default().data(stamp(chunk, &id, created).to_string()))).await;
                        }
                    }
                    done_info = (completion_tokens, cached_prefix_tokens, finish_reason);
                    break;
                }
                CohortEvent::Error(e) => {
                    // A failed generation must not end like a finished one.
                    let _ = tx.send(Ok(Event::default().data(serde_json::json!({"error": e}).to_string()))).await;
                    return;
                }
            }
        }
        let (comp_len, cached, finish_reason) = done_info;
        let final_finish_reason = if saw_tool_call && finish_reason == "stop" {
            "tool_calls"
        } else {
            finish_reason
        };
        let done_chunk = serde_json::json!({
            "id": id,
            "created": created,
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": final_finish_reason}],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_len,
                "total_tokens": prompt_len + comp_len,
                "prompt_tokens_details": {"cached_tokens": cached}
            }
        });
        let _ = tx.send(Ok(Event::default().data(done_chunk.to_string()))).await;
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });
    Sse::new(sse).keep_alive(KeepAlive::default()).into_response()
}

async fn q4_handle_openai_completions(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiCompReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let (model_name, addon_plan) = match resolve_q4_addons(
        &st,
        req.model.as_deref(),
        req.core_parameters.as_ref(),
        req.steer.as_ref(),
        req.lora.as_ref(),
        req.adapter.as_ref(),
        req.lora_scale,
        req.loop_adapter.as_deref(),
        req.loop_passes,
        req.loop_exit_strength,
    ) {
        Ok(x) => x,
        Err(resp) => return resp,
    };
    let prompt_tokens = st.tokenizer.encode(&req.prompt, true);
    let prompt_len = prompt_tokens.len();
    if prompt_tokens.is_empty() || prompt_len >= st.max_context {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "invalid prompt length"}))).into_response();
    }
    let max_tokens = req.max_tokens.unwrap_or_else(default_max_tokens).min(st.max_context.saturating_sub(prompt_len).max(1));
    let mut c_stream = match st.cohort.submit(CohortRequest {
        prompt_tokens,
        max_tokens,
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            seed: req.seed.unwrap_or(42),
            ..SamplingParams::default()
        },
        json_schema: None,
        stop_sequences: Vec::new(),
        enable_thinking: false,
        thinking_budget: None,
        logprobs: false,
        top_logprobs: 0,
        addon_plan,
        mm: None,
    }) {
        Ok(s) => s,
        Err((c, msg)) => return (StatusCode::from_u16(c).unwrap_or(StatusCode::TOO_MANY_REQUESTS), Json(serde_json::json!({"error": msg}))).into_response(),
    };
    let mut bytes_out = Vec::new();
    let mut info = (0usize, 0usize, "stop", 0.0f64, 0.0f64);
    while let Some(ev) = c_stream.rx.recv().await {
        match ev {
            CohortEvent::Logprob(_) => {}
            CohortEvent::Delta(b) => bytes_out.extend_from_slice(&b),
            CohortEvent::Done { completion_tokens, cached_prefix_tokens, finish_reason, ttft_ms, decode_tok_s, .. } => {
                info = (completion_tokens, cached_prefix_tokens, finish_reason, ttft_ms, decode_tok_s);
                break;
            }
            CohortEvent::Error(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
        }
    }
    Json(serde_json::json!({
        "id": "cmpl-barekrnl-qwen4",
        "object": "text_completion",
        "model": model_name,
        "choices": [{"index": 0, "text": String::from_utf8_lossy(&bytes_out), "finish_reason": info.2}],
        "usage": {"prompt_tokens": prompt_len, "completion_tokens": info.0, "total_tokens": prompt_len + info.0, "prompt_tokens_details": {"cached_tokens": info.1}},
        "timings": {"ttft_ms": info.3, "decode_tok_s": info.4}
    }))
    .into_response()
}

async fn q4_handle_anthropic_count_tokens(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMsgReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let chat_msgs = convert_anthropic_messages(&req.system, &req.messages);
    let enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("type"))
        .and_then(|s| s.as_str())
        .map(|s| s == "enabled")
        .unwrap_or(false);
    let rendered = match st.templates.render(&chat_msgs, req.tools.as_deref(), true, enable_thinking) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response(),
    };
    let toks = st.tokenizer.encode(&rendered, true);
    Json(serde_json::json!({"input_tokens": toks.len()})).into_response()
}

async fn q4_handle_anthropic_messages(
    State(st): State<Qwen4AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMsgReq>,
) -> Response {
    if let Err(e) = check_auth(&headers, &st.api_key) {
        return e.into_response();
    }
    let enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("type"))
        .and_then(|s| s.as_str())
        .map(|s| s == "enabled")
        .unwrap_or(false);
    let chat_msgs = convert_anthropic_messages(&req.system, &req.messages);
    let rendered = match st.templates.render(&chat_msgs, req.tools.as_deref(), true, enable_thinking) {
        Ok(t) => t,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": e}))).into_response(),
    };
    let start_in_thinking = prompt_starts_in_thinking(&rendered);
    let prompt_tokens = st.tokenizer.encode(&rendered, true);
    let prompt_len = prompt_tokens.len();
    if prompt_tokens.is_empty() || prompt_len >= st.max_context {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "invalid prompt length"}))).into_response();
    }
    let max_tokens = req.max_tokens.min(st.max_context.saturating_sub(prompt_len).max(1));
    let (model_name, addon_plan) = match resolve_q4_addons(
        &st,
        req.model.as_deref(),
        req.core_parameters.as_ref(),
        req.steer.as_ref(),
        req.lora.as_ref(),
        req.adapter.as_ref(),
        req.lora_scale,
        req.loop_adapter.as_deref(),
        req.loop_passes,
        req.loop_exit_strength,
    ) {
        Ok(x) => x,
        Err(resp) => return resp,
    };
    let stops = req.stop_sequences.clone().unwrap_or_default();
    let thinking_budget = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("budget_tokens"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let mut c_stream = match st.cohort.submit(CohortRequest {
        prompt_tokens,
        max_tokens,
        sampling: SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(0),
            ..SamplingParams::default()
        },
        json_schema: None,
        stop_sequences: stops.clone(),
        enable_thinking,
        thinking_budget,
        logprobs: false,
        top_logprobs: 0,
        addon_plan,
        mm: None,
    }) {
        Ok(s) => s,
        Err((c, msg)) => {
            return (
                StatusCode::from_u16(c).unwrap_or(StatusCode::TOO_MANY_REQUESTS),
                Json(serde_json::json!({"error": {"type": "overloaded_error", "message": msg}})),
            )
                .into_response();
        }
    };

    if !req.stream.unwrap_or(false) {
        let mut parser = StreamingOutputParser::new(stops, start_in_thinking);
        let mut blocks = Vec::new();
        let mut thinking_buf = String::new();
        let mut text_buf = String::new();
        let mut tool_uses: Vec<serde_json::Value> = Vec::new();
        let mut cur_tool: Option<(String, String, String)> = None;
        let mut done_info = (prompt_len, 0usize, 0usize, "end_turn");
        while let Some(ev) = c_stream.rx.recv().await {
            match ev {
                CohortEvent::Logprob(_) => {}
                CohortEvent::Delta(bytes) => {
                    for d in parser.push_bytes(&bytes) {
                        match d {
                            StreamDelta::Thinking(s) => thinking_buf.push_str(&s),
                            StreamDelta::Text(s) => text_buf.push_str(&s),
                            StreamDelta::ToolCallStart { id, name } => cur_tool = Some((id, name, String::new())),
                            StreamDelta::ToolCallArgsDelta { partial_json, .. } => {
                                if let Some((_, _, ref mut args)) = cur_tool {
                                    args.push_str(&partial_json);
                                }
                            }
                            StreamDelta::ToolCallEnd { .. } => {
                                if let Some((id, name, args)) = cur_tool.take() {
                                    let input = serde_json::from_str::<serde_json::Value>(&args)
                                        .unwrap_or_else(|_| serde_json::json!({}));
                                    tool_uses.push(serde_json::json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                                }
                            }
                            StreamDelta::Stopped => {}
                        }
                    }
                }
                CohortEvent::Done { prompt_tokens, completion_tokens, cached_prefix_tokens, finish_reason, .. } => {
                    for d in parser.finish() {
                        match d {
                            StreamDelta::Thinking(s) => thinking_buf.push_str(&s),
                            StreamDelta::Text(s) => text_buf.push_str(&s),
                            StreamDelta::ToolCallStart { id, name } => cur_tool = Some((id, name, String::new())),
                            StreamDelta::ToolCallArgsDelta { partial_json, .. } => {
                                if let Some((_, _, ref mut args)) = cur_tool {
                                    args.push_str(&partial_json);
                                }
                            }
                            StreamDelta::ToolCallEnd { .. } => {
                                if let Some((id, name, args)) = cur_tool.take() {
                                    let input = serde_json::from_str::<serde_json::Value>(&args)
                                        .unwrap_or_else(|_| serde_json::json!({}));
                                    tool_uses.push(serde_json::json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                                }
                            }
                            StreamDelta::Stopped => {}
                        }
                    }
                    let sr = if finish_reason == "stop" { "end_turn" } else { "max_tokens" };
                    done_info = (prompt_tokens, completion_tokens, cached_prefix_tokens, sr);
                    break;
                }
                CohortEvent::Error(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error": e}))).into_response(),
            }
        }
        if !thinking_buf.is_empty() {
            blocks.push(serde_json::json!({"type": "thinking", "thinking": thinking_buf}));
        }
        if !text_buf.is_empty() || tool_uses.is_empty() {
            blocks.push(serde_json::json!({"type": "text", "text": text_buf}));
        }
        blocks.extend(tool_uses.iter().cloned());
        let final_stop_reason = if !tool_uses.is_empty() && done_info.3 == "end_turn" {
            "tool_use"
        } else {
            done_info.3
        };
        return Json(serde_json::json!({
            "id": "msg_barekrnl_qwen4",
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": blocks,
            "stop_reason": final_stop_reason,
            "usage": {
                "input_tokens": done_info.0,
                "output_tokens": done_info.1,
                "cache_read_input_tokens": done_info.2
            }
        }))
        .into_response();
    }

    let sse_stream = async_stream_gen(move |tx| async move {
        let start = serde_json::json!({
            "type": "message_start",
            "message": {
                "id": "msg_barekrnl_qwen4",
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [],
                "stop_reason": null,
                "usage": {"input_tokens": prompt_len, "output_tokens": 0, "cache_read_input_tokens": 0}
            }
        });
        let _ = tx.send(Ok(Event::default().event("message_start").data(start.to_string()))).await;
        let mut parser = StreamingOutputParser::new(stops, start_in_thinking);
        let mut block_open: Option<(&'static str, usize)> = None;
        let mut next_idx = 0usize;
        let mut saw_tool_call = false;
        while let Some(ev) = c_stream.rx.recv().await {
            match ev {
                CohortEvent::Logprob(_) => {}
                CohortEvent::Delta(bytes) => {
                    for d in parser.push_bytes(&bytes) {
                        if matches!(d, StreamDelta::ToolCallStart { .. }) {
                            saw_tool_call = true;
                        }
                        emit_anthropic_delta(&d, &mut block_open, &mut next_idx, &tx).await;
                    }
                }
                CohortEvent::Done { completion_tokens, cached_prefix_tokens, finish_reason, .. } => {
                    for d in parser.finish() {
                        if matches!(d, StreamDelta::ToolCallStart { .. }) {
                            saw_tool_call = true;
                        }
                        emit_anthropic_delta(&d, &mut block_open, &mut next_idx, &tx).await;
                    }
                    if let Some((_, idx)) = block_open.take() {
                        let stop = serde_json::json!({"type": "content_block_stop", "index": idx});
                        let _ = tx.send(Ok(Event::default().event("content_block_stop").data(stop.to_string()))).await;
                    }
                    let sr = if finish_reason == "stop" {
                        if saw_tool_call { "tool_use" } else { "end_turn" }
                    } else {
                        "max_tokens"
                    };
                    let md = serde_json::json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": sr},
                        "usage": {"output_tokens": completion_tokens, "cache_read_input_tokens": cached_prefix_tokens}
                    });
                    let _ = tx.send(Ok(Event::default().event("message_delta").data(md.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().event("message_stop").data("{\"type\":\"message_stop\"}"))).await;
                    break;
                }
                CohortEvent::Error(e) => {
                    let err = serde_json::json!({"type": "error", "error": {"type": "api_error", "message": e}});
                    let _ = tx.send(Ok(Event::default().event("error").data(err.to_string()))).await;
                    break;
                }
            }
        }
    });
    Sse::new(sse_stream).keep_alive(KeepAlive::default()).into_response()
}
