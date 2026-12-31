//! NemoChonk's prompt and reply format.

use std::sync::Arc;

use barekrnl_nemochonk::text::chat_template::{
    Content, ContentPart, Message, RenderOptions, ToolCall, render_chat, tokenize,
};
use barekrnl_nemochonk::text::json;
use barekrnl_nemochonk::text::reply::Reply;
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use serde_json::Value;

use crate::chat::{Chat, Decode, Part, Prompt};
use crate::constraint::Constraints;
use crate::schedule::Result;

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

struct Decoder {
    tokenizer: Arc<Tokenizer>,
    reply: Reply,
}

impl Decode for Decoder {
    fn push(&mut self, token: u32) -> Vec<Part> {
        self.reply.push(&self.tokenizer, token)
    }

    fn finish(&mut self) -> Vec<Part> {
        self.reply.finish()
    }
}

pub struct NemoChonkChat {
    tokenizer: Arc<Tokenizer>,
    constraints: Constraints,
}

impl NemoChonkChat {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Result<Self> {
        let constraints = Constraints::new(&tokenizer)?;
        Ok(Self { tokenizer, constraints })
    }
}

impl Chat for NemoChonkChat {
    fn prompt(&self, v: &Value) -> Result<Prompt> {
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
        let messages =
            v["messages"].as_array().filter(|m| !m.is_empty()).ok_or("messages are missing")?;
        let messages = messages.iter().map(message).collect::<Result<Vec<_>>>()?;
        let tools = v["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .map(template_value)
            .collect::<Result<Vec<_>>>()?;
        let options = RenderOptions {
            reasoning_effort: effort.map(str::to_owned),
            response_format: match &v["response_format"] {
                Value::Null => None,
                format => Some(template_value(format)?),
            },
        };
        let rendered = render_chat(&messages, &tools, &options)?;
        let prompt = tokenize(&self.tokenizer, &rendered, &[])?;
        Ok(Prompt {
            ids: prompt.ids,
            shared: prompt.shared_prefix_tokens,
            grammar: self.constraints.of(v)?,
            reply: Box::new(Decoder {
                tokenizer: Arc::clone(&self.tokenizer),
                reply: Reply::new(&self.tokenizer),
            }),
        })
    }
}
