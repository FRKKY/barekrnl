use minijinja::{Environment, Value};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<serde_json::Value>),
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum VisualPlaceholder {
    ImageUrl(String),
    VideoFrames { urls: Vec<String>, fps: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum PromptSegment {
    Text(String),
    Visual(VisualPlaceholder),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn content_text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => s.clone(),
            Some(MessageContent::Parts(parts)) => {
                let mut out = String::new();
                for p in parts {
                    if let Some(txt) = p.get("text").and_then(|v| v.as_str()) {
                        out.push_str(txt);
                    }
                }
                out
            }
        }
    }

    pub fn has_visual_parts(&self) -> bool {
        let Some(MessageContent::Parts(parts)) = &self.content else {
            return false;
        };
        parts.iter().any(|p| parse_visual_part(p).is_ok_and(|x| x.is_some()))
    }
}

fn parse_visual_part(p: &serde_json::Value) -> Result<Option<VisualPlaceholder>, String> {
    let ty = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match ty {
        "image_url" => {
            let url = match p.get("image_url") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(serde_json::Value::Object(o)) => o
                    .get("url")
                    .and_then(|u| u.as_str())
                    .ok_or("image_url object missing string `url`")?
                    .to_string(),
                _ => return Err("image_url part missing `image_url` field".into()),
            };
            Ok(Some(VisualPlaceholder::ImageUrl(url)))
        }
        "image" => {
            let url = ["image", "url", "base64", "path"]
                .iter()
                .find_map(|k| p.get(*k).and_then(|v| v.as_str()))
                .ok_or("image part missing url/base64 string")?
                .to_string();
            Ok(Some(VisualPlaceholder::ImageUrl(url)))
        }
        "video" | "video_url" => {
            let fps = p.get("fps").and_then(|v| v.as_f64()).unwrap_or(2.0) as f32;
            let raw_v = p
                .get("video")
                .or_else(|| p.get("video_url"))
                .ok_or("video part missing `video`/`video_url` frames")?;
            let urls = match raw_v {
                serde_json::Value::Array(arr) => arr
                    .iter()
                    .map(|item| match item {
                        serde_json::Value::String(s) => Ok(s.clone()),
                        serde_json::Value::Object(o) => o
                            .get("url")
                            .and_then(|u| u.as_str())
                            .map(str::to_string)
                            .ok_or_else(|| "video frame object missing `url`".to_string()),
                        _ => Err("video frame must be string URL or `{url}` object".to_string()),
                    })
                    .collect::<Result<Vec<String>, String>>()?,
                serde_json::Value::String(s) => vec![s.clone()],
                serde_json::Value::Object(o) => {
                    if let Some(arr) = o.get("frames").and_then(|x| x.as_array()) {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    } else if let Some(u) = o.get("url").and_then(|x| x.as_str()) {
                        vec![u.to_string()]
                    } else {
                        return Err("video_url object missing `frames` or `url`".into());
                    }
                }
                _ => return Err("unsupported video payload".into()),
            };
            if urls.is_empty() {
                return Err("video frame list cannot be empty".into());
            }
            Ok(Some(VisualPlaceholder::VideoFrames { urls, fps }))
        }
        "text" | "input_text" | "" => Ok(None),
        _ => Ok(None),
    }
}

#[derive(Serialize)]
struct TextOnlyChatMessage<'a> {
    role: &'a str,
    content: Option<String>,
    tool_calls: &'a Option<Vec<serde_json::Value>>,
    tool_call_id: &'a Option<String>,
    name: &'a Option<String>,
}

/// Qwen4's template effort word for the client's thinking switch and OpenAI effort word.
/// Mirrors `encoding_qwen4.py` (`THINKING_MAPPING`) with Crucible's aliases for the OpenAI words.
pub fn qwen4_effort(enable_thinking: bool, word: Option<&str>) -> &'static str {
    if !enable_thinking {
        return "off";
    }
    match word {
        Some("off" | "none") => "off",
        Some("low" | "minimal") => "low",
        Some("xhigh" | "max") => "xhigh",
        _ => "high",
    }
}

/// `json.dumps(v, ensure_ascii=False)`: the model saw tool schemas with Python's `", "` / `": "`.
fn py_json(v: &serde_json::Value, out: &mut String) {
    match v {
        serde_json::Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::Value::String(k.clone()).to_string());
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
        _ => out.push_str(&v.to_string()),
    }
}

fn py_text(v: &serde_json::Value, out: &mut String) {
    match v {
        serde_json::Value::String(s) => out.push_str(s),
        _ => py_json(v, out),
    }
}

/// The leading system turn of every Qwen4 prompt: the effort line, then the tools block.
fn qwen4_system_prefix(out: &mut String, tools: Option<&[serde_json::Value]>, effort: &str) {
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    let tools = tools.unwrap_or_default();
    if !tools.is_empty() {
        out.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            let is_wrapped = t.get("type").and_then(|x| x.as_str()) == Some("function") && t.get("function").is_some();
            if is_wrapped {
                py_json(t, out);
            } else {
                let function = t.get("function").unwrap_or(t);
                py_json(&serde_json::json!({"type": "function", "function": function}), out);
            }
            out.push('\n');
        }
        out.push_str(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
             <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
             {parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");
}

fn qwen4_tool_call(out: &mut String, call: &serde_json::Value) {
    let function = call.get("function").filter(|f| f.is_object()).unwrap_or(call);
    out.push_str("<tool_call>\n<function=");
    out.push_str(function.get("name").and_then(|x| x.as_str()).unwrap_or(""));
    out.push_str(">\n");
    // OpenAI sends arguments as a JSON string, transformers as an object.
    let parsed;
    let arguments = match function.get("arguments") {
        Some(serde_json::Value::String(s)) => {
            parsed = serde_json::from_str::<serde_json::Value>(s.trim())
                .unwrap_or_else(|_| serde_json::json!({ "": s }));
            Some(&parsed)
        }
        other => other,
    };
    let objects: Vec<&serde_json::Value> = match arguments {
        Some(serde_json::Value::Array(items)) => items.iter().collect(),
        Some(v) => vec![v],
        None => vec![],
    };
    for (k, v) in objects.iter().filter_map(|o| o.as_object()).flatten() {
        out.push_str("<parameter=");
        out.push_str(k);
        out.push_str(">\n");
        py_text(v, out);
        out.push_str("\n</parameter>\n");
    }
    out.push_str("</function>\n</tool_call>");
}

pub struct ChatTemplateEngine {
    env: Environment<'static>,
    has_template: bool,
    is_qwen4: bool,
    pub bos_token: String,
    pub eos_token: String,
}

impl ChatTemplateEngine {
    pub fn from_model_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("tokenizer_config.json");
        let jinja_path = dir.join("chat_template.jinja");
        let is_qwen4 = dir.join("encoding_qwen4.py").is_file()
            || std::fs::read_to_string(dir.join("config.json"))
                .ok()
                .is_some_and(|s| s.contains("\"qwen4"));
        let mut tmpl_src: Option<String> = None;
        let mut bos = String::new();
        let mut eos = "<|im_end|>".to_string();

        if cfg_path.exists() {
            let raw = std::fs::read_to_string(&cfg_path).map_err(|e| e.to_string())?;
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(s) = v.get("chat_template").and_then(|x| x.as_str()) {
                    tmpl_src = Some(s.to_string());
                } else if let Some(arr) = v.get("chat_template").and_then(|x| x.as_array())
                    && let Some(first) = arr.first().and_then(|o| o.get("template")).and_then(|x| x.as_str())
                {
                    tmpl_src = Some(first.to_string());
                }
                if let Some(b) = extract_token_str(v.get("bos_token")) {
                    bos = b;
                }
                if let Some(e) = extract_token_str(v.get("eos_token")) {
                    eos = e;
                }
            }
        }
        if tmpl_src.is_none() && jinja_path.exists() {
            tmpl_src = std::fs::read_to_string(&jinja_path).ok();
        }
        Ok(Self::from_raw(tmpl_src.as_deref(), bos, eos)?.with_qwen4(is_qwen4))
    }

    pub fn with_qwen4(mut self, qwen4: bool) -> Self {
        self.is_qwen4 = qwen4;
        self
    }

    pub fn from_raw(template_src: Option<&str>, bos_token: String, eos_token: String) -> Result<Self, String> {
        let mut env = Environment::new();
        // Add HF Jinja2 helper filter `tojson`, function `raise_exception`, and Python string methods.
        env.add_filter("tojson", |v: Value| -> Result<String, minijinja::Error> {
            serde_json::to_string(&v)
                .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
        });
        env.add_function("raise_exception", |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg))
        });
        env.set_unknown_method_callback(|_state, value, method, args| {
            if let Some(s) = value.as_str() {
                match method {
                    "startswith" => {
                        let (pat,): (String,) = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.starts_with(&pat)));
                    }
                    "endswith" => {
                        let (pat,): (String,) = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.ends_with(&pat)));
                    }
                    "strip" => {
                        let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let res = match chars {
                            Some(c) => s.trim_matches(|ch| c.contains(ch)),
                            None => s.trim(),
                        };
                        return Ok(Value::from(res));
                    }
                    "lstrip" => {
                        let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let res = match chars {
                            Some(c) => s.trim_start_matches(|ch| c.contains(ch)),
                            None => s.trim_start(),
                        };
                        return Ok(Value::from(res));
                    }
                    "rstrip" => {
                        let (chars,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let res = match chars {
                            Some(c) => s.trim_end_matches(|ch| c.contains(ch)),
                            None => s.trim_end(),
                        };
                        return Ok(Value::from(res));
                    }
                    "lower" => {
                        let (): () = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.to_lowercase()));
                    }
                    "upper" => {
                        let (): () = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.to_uppercase()));
                    }
                    "split" => {
                        let (sep,): (Option<String>,) = minijinja::value::from_args(args)?;
                        let parts: Vec<String> = match sep {
                            Some(ref p) => s.split(p.as_str()).map(str::to_string).collect(),
                            None => s.split_whitespace().map(str::to_string).collect(),
                        };
                        return Ok(Value::from(parts));
                    }
                    "replace" => {
                        let (old, new): (String, String) = minijinja::value::from_args(args)?;
                        return Ok(Value::from(s.replace(&old, &new)));
                    }
                    _ => {}
                }
            }
            Err(minijinja::Error::new(
                minijinja::ErrorKind::UnknownMethod,
                format!("unknown method {method}"),
            ))
        });
        let has_template = if let Some(src) = template_src {
            env.add_template_owned("chat".to_string(), src.to_string())
                .map_err(|e| format!("compile chat_template jinja: {e}"))?;
            true
        } else {
            false
        };
        Ok(Self {
            env,
            has_template,
            is_qwen4: false,
            bos_token,
            eos_token,
        })
    }

    /// Text-only port of `Qwen4ChatEncoder.encode` from the model's `encoding_qwen4.py`,
    /// pinned to its output by `qwen4_port_matches_official_encoder`.
    // ponytail: tool results are not reordered to match call ids; add when a client sends them out of order.
    pub fn render_qwen4(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        effort: &str,
    ) -> String {
        let mut out = String::new();
        qwen4_system_prefix(&mut out, tools, effort);
        for m in messages {
            let role = if m.role == "developer" { "system" } else { m.role.as_str() };
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            let body = m.content_text();
            match role {
                "assistant" if body.trim().starts_with("<think>") => {
                    out.push_str(body.trim());
                }
                "assistant" => {
                    out.push_str("<think>");
                    out.push_str(m.reasoning_content.as_deref().unwrap_or("").trim());
                    out.push_str("</think>");
                    out.push_str(body.trim());
                }
                "tool" => {
                    out.push_str(&body);
                    out.push('\n');
                }
                _ => out.push_str(&body),
            }
            if role == "assistant" {
                for call in m.tool_calls.iter().flatten() {
                    qwen4_tool_call(&mut out, call);
                }
            }
            out.push_str("<|im_end|>\n");
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n<think>");
            if effort == "off" {
                out.push_str("</think>");
            }
        }
        out
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, String> {
        if !self.has_template && self.is_qwen4 {
            let effort = qwen4_effort(enable_thinking, None);
            return Ok(self.render_qwen4(messages, tools, add_generation_prompt, effort));
        }
        if !self.has_template {
            // Clean ChatML fallback when no template file exists
            let mut out = String::new();
            for m in messages {
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                if self.is_qwen4 && m.role == "assistant" {
                    let body = m.content_text();
                    let body_trim = body.trim();
                    if body_trim.starts_with("<think>") {
                        out.push_str(body_trim);
                    } else {
                        let rtxt = m.reasoning_content.as_deref().unwrap_or("").trim();
                        out.push_str("<think>");
                        out.push_str(rtxt);
                        out.push_str("</think>");
                        out.push_str(body_trim);
                    }
                } else if m.content.is_some() {
                    out.push_str(&m.content_text());
                }
                out.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                if self.is_qwen4 {
                    out.push_str("<|im_start|>assistant\n<think>");
                    if !enable_thinking {
                        out.push_str("</think>");
                    }
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    if !enable_thinking {
                        out.push_str("<think>\n\n</think>\n\n");
                    }
                }
            }
            return Ok(out);
        }

        let norm_msgs: Vec<TextOnlyChatMessage<'_>> = messages
            .iter()
            .map(|m| TextOnlyChatMessage {
                role: &m.role,
                content: m.content.as_ref().map(|_| m.content_text()),
                tool_calls: &m.tool_calls,
                tool_call_id: &m.tool_call_id,
                name: &m.name,
            })
            .collect();
        let tmpl = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let ctx = minijinja::context! {
            messages => Value::from_serialize(norm_msgs),
            tools => tools.map(Value::from_serialize),
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            bos_token => &self.bos_token,
            eos_token => &self.eos_token,
        };
        tmpl.render(ctx).map_err(|e| format!("render chat template: {e}"))
    }

    pub fn render_multimodal_segments(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<(Vec<PromptSegment>, bool), String> {
        let effort = qwen4_effort(enable_thinking, None);
        self.render_multimodal_segments_with_effort(messages, tools, add_generation_prompt, effort)
    }

    /// `effort` is a Qwen4 template word from [`qwen4_effort`]; `"off"` disables thinking.
    pub fn render_multimodal_segments_with_effort(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        effort: &str,
    ) -> Result<(Vec<PromptSegment>, bool), String> {
        let enable_thinking = effort != "off";
        let has_visual = messages.iter().any(|m| m.has_visual_parts());
        if !has_visual {
            let txt = if !self.has_template && self.is_qwen4 {
                self.render_qwen4(messages, tools, add_generation_prompt, effort)
            } else {
                self.render(messages, tools, add_generation_prompt, enable_thinking)?
            };
            return Ok((vec![PromptSegment::Text(txt)], false));
        }

        let mut segs: Vec<PromptSegment> = Vec::new();
        let mut text_buf = String::new();
        if self.is_qwen4 {
            // ponytail: visual turns get the official system prefix (effort line + tools) but keep
            // the plain per-message rendering below; port tool turns here if vision agents need them.
            qwen4_system_prefix(&mut text_buf, tools, effort);
        }
        for m in messages {
            text_buf.push_str("<|im_start|>");
            text_buf.push_str(&m.role);
            text_buf.push('\n');
            if self.is_qwen4 && m.role == "assistant" {
                let body = m.content_text();
                let body_trim = body.trim();
                if body_trim.starts_with("<think>") {
                    text_buf.push_str(body_trim);
                } else {
                    let rtxt = m.reasoning_content.as_deref().unwrap_or("").trim();
                    text_buf.push_str("<think>");
                    text_buf.push_str(rtxt);
                    text_buf.push_str("</think>");
                    text_buf.push_str(body_trim);
                }
            } else {
                match &m.content {
                    None => {}
                    Some(MessageContent::Text(s)) => text_buf.push_str(s),
                    Some(MessageContent::Parts(parts)) => {
                        for p in parts {
                            if let Some(vis) = parse_visual_part(p)? {
                                if !text_buf.is_empty() {
                                    segs.push(PromptSegment::Text(std::mem::take(&mut text_buf)));
                                }
                                segs.push(PromptSegment::Visual(vis));
                            } else if let Some(txt) = p.get("text").and_then(|v| v.as_str()) {
                                text_buf.push_str(txt);
                            }
                        }
                    }
                }
            }
            text_buf.push_str("<|im_end|>\n");
        }
        if add_generation_prompt {
            if self.is_qwen4 {
                text_buf.push_str("<|im_start|>assistant\n<think>");
                if !enable_thinking {
                    text_buf.push_str("</think>");
                }
            } else {
                text_buf.push_str("<|im_start|>assistant\n");
                if !enable_thinking {
                    text_buf.push_str("<think>\n\n</think>\n\n");
                }
            }
        }
        if !text_buf.is_empty() {
            segs.push(PromptSegment::Text(text_buf));
        }
        Ok((segs, true))
    }
}

/// Compute per-pair midpoint timestamps for video frames matching `processing_qwen4.py`.
pub fn qwen4_video_timestamps(n_frames: usize, fps: f32, temporal_patch_size: usize) -> Vec<f32> {
    if n_frames == 0 || temporal_patch_size == 0 {
        return Vec::new();
    }
    let fps = fps.max(0.01);
    let mut indices: Vec<usize> = (0..n_frames).collect();
    while !indices.len().is_multiple_of(temporal_patch_size) {
        indices.push(*indices.last().unwrap());
    }
    indices
        .chunks(temporal_patch_size)
        .map(|chunk| ((chunk[0] + chunk[temporal_patch_size - 1]) as f32) / (2.0 * fps))
        .collect()
}

fn extract_token_str(v: Option<&serde_json::Value>) -> Option<String> {
    match v {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Object(o)) => o.get("content").and_then(|c| c.as_str()).map(|s| s.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_fallback_matches_encoding_qwen4_no_newlines() {
        let eng = ChatTemplateEngine::from_raw(None, String::new(), "<|im_end|>".into())
            .unwrap()
            .with_qwen4(true);
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some("hi".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let no_think = eng.render(&msgs, None, true, false).unwrap();
        assert!(no_think.ends_with("<|im_start|>assistant\n<think></think>"));
        let think = eng.render(&msgs, None, true, true).unwrap();
        assert!(think.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn qwen4_port_matches_official_encoder() {
        // Golden strings come from the model's own `encoding_qwen4.py` (`render_string`).
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/qwen4_tools_golden.json")).unwrap();
        let eng = ChatTemplateEngine::from_raw(None, String::new(), "<|im_end|>".into())
            .unwrap()
            .with_qwen4(true);
        let cases = golden.as_object().unwrap();
        assert!(cases.len() >= 4);
        for (name, case) in cases {
            let msgs: Vec<ChatMessage> = serde_json::from_value(case["messages"].clone()).unwrap();
            let tools = case["tools"].as_array().map(Vec::as_slice);
            for effort in ["high", "off", "low"] {
                let want = case[effort].as_str().unwrap();
                assert_eq!(eng.render_qwen4(&msgs, tools, true, effort), want, "{name} {effort}");
            }
            assert_eq!(eng.render(&msgs, tools, true, false).unwrap(), case["off"].as_str().unwrap());
        }
        assert_eq!(qwen4_effort(true, Some("medium")), "high");
        assert_eq!(qwen4_effort(true, Some("none")), "off");
        assert_eq!(qwen4_effort(false, Some("xhigh")), "off");
    }

    #[test]
    fn parses_multimodal_parts_and_renders_segments() {
        let json_msg = r#"{
          "role": "user",
          "content": [
            {"type": "text", "text": "Count shapes: "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "video", "video": ["data:image/png;base64,AA==", "data:image/png;base64,AQ=="], "fps": 2.0}
          ]
        }"#;
        let msg: ChatMessage = serde_json::from_str(json_msg).unwrap();
        assert!(msg.has_visual_parts());
        assert_eq!(msg.content_text(), "Count shapes: ");
        let eng = ChatTemplateEngine::from_raw(None, String::new(), "<|im_end|>".into())
            .unwrap()
            .with_qwen4(true);
        let (segs, has_vis) = eng.render_multimodal_segments(&[msg], None, true, false).unwrap();
        assert!(has_vis);
        assert_eq!(segs.len(), 4);
        assert_eq!(
            segs[0],
            PromptSegment::Text(
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nCount shapes: ".into()
            )
        );
        assert!(matches!(segs[1], PromptSegment::Visual(VisualPlaceholder::ImageUrl(_))));
        assert!(matches!(segs[2], PromptSegment::Visual(VisualPlaceholder::VideoFrames { .. })));
        assert_eq!(segs[3], PromptSegment::Text("<|im_end|>\n<|im_start|>assistant\n<think></think>".into()));
        assert_eq!(qwen4_video_timestamps(3, 2.0, 2), vec![0.25, 1.0]);
    }
}
