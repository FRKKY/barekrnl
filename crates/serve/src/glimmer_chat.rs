//! Glimmer's prompt and reply format. The prompt is the chat template that ships
//! with the model. A reply is `to=<recipient><|message|><text>` sections joined
//! by `<|eom|>`: "self" is thinking, "user" and "commentary" are the answer, and
//! any other recipient is a call of that tool.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;

use minijinja::value::{Kwargs, Value as Item, ValueKind, from_args};
use minijinja::{Environment, Error, ErrorKind, State};
use serde::Serialize;
use serde_json::{Map, Value};
use tokenizers::tokenizer::step_decode_stream;

use crate::chat::{Chat, Decode, Part, Prompt};
use crate::schedule::Result;

const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub struct Tokens {
    tokenizer: tokenizers::Tokenizer,
    eom: u32,
    eot: u32,
    end: u32,
    start: u32,
    message: u32,
}

impl Tokens {
    pub fn load(directory: &Path) -> Result<Self> {
        let tokenizer =
            tokenizers::Tokenizer::from_file(directory.join("tokenizer.json")).map_err(text)?;
        let id = |mark| tokenizer.token_to_id(mark).ok_or(format!("the tokenizer has no {mark}"));
        let (eom, eot, start, message) = (id(EOM)?, id(EOT)?, id(START)?, id(MESSAGE)?);
        let end = id("<|end_of_text|>")?;
        Ok(Self { tokenizer, eom, eot, end, start, message })
    }

    /// Ends the whole reply, not one of its sections.
    pub fn is_stop(&self, token: u32) -> bool {
        token == self.eot || token == self.end
    }

    /// The ids of `text`; marks written in it become their own tokens.
    fn encode(&self, text_: &str) -> Result<Vec<u32>> {
        let encoding = self.tokenizer.encode(text_, false).map_err(text)?;
        Ok(encoding.get_ids().to_vec())
    }
}

pub struct GlimmerChat {
    tokens: Arc<Tokens>,
    template: Environment<'static>,
}

fn refused(why: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::InvalidOperation, why.to_string())
}

/// JSON as Python's `json.dumps` writes it, which the model was trained on.
struct Spaced;

impl serde_json::ser::Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

fn to_json(value: Item, _: Kwargs) -> std::result::Result<String, Error> {
    let mut out = Vec::new();
    let mut to = serde_json::Serializer::with_formatter(&mut out, Spaced);
    value.serialize(&mut to).map_err(refused)?;
    String::from_utf8(out).map_err(refused)
}

/// The two dictionary methods the template calls.
fn method(_: &State, value: &Item, name: &str, args: &[Item]) -> std::result::Result<Item, Error> {
    if value.kind() == ValueKind::Map && name == "get" {
        let (key, or): (Item, Option<Item>) = from_args(args)?;
        let found = value.get_item(&key)?;
        return Ok(if found.is_undefined() { or.unwrap_or(Item::from(())) } else { found });
    }
    if value.kind() == ValueKind::Map && name == "items" {
        let pair = |key: Item| Ok(Item::from(vec![key.clone(), value.get_item(&key)?]));
        return Ok(Item::from(value.try_iter()?.map(pair).collect::<std::result::Result<Vec<_>, Error>>()?));
    }
    Err(Error::new(ErrorKind::UnknownMethod, format!("unknown method {name}")))
}

/// The chat template as Hugging Face runs it. Its `generation` blocks only mark
/// text for training.
fn template(source: &str) -> Result<Environment<'static>> {
    let source = source.replace("endgeneration", "endif").replace("{%- generation", "{%- if true");
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.add_filter("tojson", to_json);
    env.add_function("raise_exception", |why: String| -> std::result::Result<Item, Error> {
        Err(refused(why))
    });
    env.set_unknown_method_callback(method);
    env.add_template_owned("chat", source).map_err(text)?;
    Ok(env)
}

impl GlimmerChat {
    pub fn load(directory: &Path, tokens: Arc<Tokens>) -> Result<Self> {
        let template = std::fs::read_to_string(directory.join("chat_template.jinja"))
            .map_err(|e| format!("chat_template.jinja: {e}"))?;
        Ok(Self { tokens, template: self::template(&template)? })
    }

    fn render(&self, request: &Value) -> Result<String> {
        for key in ["response_format", "tool_choice"] {
            let asked = &request[key];
            if !asked.is_null() && asked != "auto" {
                return Err(format!("{key} is not supported for this model"));
            }
        }
        let messages = request["messages"].as_array().filter(|m| !m.is_empty());
        let messages: Vec<Value> =
            messages.ok_or("messages are missing")?.iter().map(message).collect::<Result<_>>()?;
        let mut context = Map::new();
        context.insert("messages".into(), messages.into());
        context.insert("add_generation_prompt".into(), true.into());
        context.insert("bos_token".into(), "<|begin_of_text|>".into());
        if let Some(tools) = request["tools"].as_array() {
            context.insert("tools".into(), tools.clone().into());
        }
        let kwargs = &request["chat_template_kwargs"];
        for key in ["current_date", "cutoff_date"] {
            if let Some(value) = kwargs[key].as_str() {
                context.insert(key.into(), value.into());
            }
        }
        let effort = request["reasoning_effort"].as_str().or(kwargs["reasoning_effort"].as_str());
        if let Some(effort) = effort {
            let effort = match effort {
                "none" | "minimal" => "low",
                "max" => "xhigh",
                other => other,
            };
            context.insert("reasoning_effort".into(), effort.into());
        }
        let template = self.template.get_template("chat").map_err(text)?;
        template.render(Value::Object(context)).map_err(text)
    }
}

/// The template reads a call's arguments as an object; clients send JSON text.
fn message(v: &Value) -> Result<Value> {
    let mut v = v.clone();
    if let Some(parts) = v["content"].as_array()
        && parts.iter().any(|p| p["type"].as_str() != Some("text"))
    {
        return Err("only text content is supported".into());
    }
    if let Some(calls) = v.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for call in calls {
            let arguments = &mut call["function"]["arguments"];
            if let Some(written) = arguments.as_str() {
                *arguments = serde_json::from_str(written)
                    .map_err(|e| format!("a call's arguments are not JSON: {e}"))?;
            }
        }
    }
    Ok(v)
}

impl Chat for GlimmerChat {
    fn prompt(&self, request: &Value) -> Result<Prompt> {
        let ids = self.tokens.encode(&self.render(request)?)?;
        // The system turn, which holds the tools, ends at the first end mark.
        let shared = ids.iter().position(|&t| t == self.tokens.eot).map_or(0, |at| at + 1);
        let tools = request["tools"].as_array().cloned().unwrap_or_default();
        let tokens = Arc::clone(&self.tokens);
        let reply = Reply { tokens, words: Words::default(), sections: Sections::new(tools) };
        Ok(Prompt { ids, shared, grammar: None, reply: Box::new(reply) })
    }
}

/// The text of tokens as they arrive: what `step_decode_stream` keeps between them.
#[derive(Default)]
struct Words {
    ids: Vec<u32>,
    prefix: String,
    read: usize,
}

impl Words {
    /// The text `token` completes; a token that ends no character yet gives none.
    fn step(&mut self, tokenizer: &tokenizers::Tokenizer, token: u32) -> Option<String> {
        let Self { ids, prefix, read } = self;
        step_decode_stream(&**tokenizer, vec![token], false, ids, prefix, read).ok().flatten()
    }
}

struct Reply {
    tokens: Arc<Tokens>,
    words: Words,
    sections: Sections,
}

impl Decode for Reply {
    fn push(&mut self, token: u32) -> Vec<Part> {
        let marks = &self.tokens;
        if token == marks.message {
            return self.sections.header_end();
        }
        if token == marks.eom || marks.is_stop(token) {
            return self.sections.body_end();
        }
        if token == marks.start {
            self.sections.header.clear();
            return Vec::new();
        }
        match self.words.step(&marks.tokenizer, token) {
            Some(more) => self.sections.text(&more).into_iter().collect(),
            None => Vec::new(),
        }
    }

    fn finish(&mut self) -> Vec<Part> {
        self.sections.body_end()
    }
}

#[derive(Default)]
struct Sections {
    /// The request's tools, for the types of their parameters.
    tools: Vec<Value>,
    header: String,
    /// The recipient of the body being written; `None` in a header.
    to: Option<String>,
    /// The body of a call, which is parsed once it is whole.
    call: String,
}

impl Sections {
    fn new(tools: Vec<Value>) -> Self {
        Self { tools, ..Self::default() }
    }

    fn header_end(&mut self) -> Vec<Part> {
        let header = std::mem::take(&mut self.header);
        let to = header.split_once("to=").map_or("user", |(_, to)| to.trim());
        self.to = Some(to.to_owned());
        Vec::new()
    }

    fn text(&mut self, more: &str) -> Option<Part> {
        match self.to.as_deref() {
            None => {
                self.header.push_str(more);
                None
            }
            Some("self") => Some(Part::Thinking(more.to_owned())),
            Some("user" | "commentary") => Some(Part::Text(more.to_owned())),
            Some(_) => {
                self.call.push_str(more);
                None
            }
        }
    }

    fn body_end(&mut self) -> Vec<Part> {
        let to = self.to.take();
        let written = std::mem::take(&mut self.call);
        if written.is_empty() {
            return Vec::new();
        }
        let calls = calls(&written, &self.tools);
        if calls.is_empty() {
            // Not a call after all: show it rather than lose it.
            return vec![Part::Text(format!("to={}: {written}", to.unwrap_or_default()))];
        }
        let part = |(name, arguments)| [Part::Call(name), Part::Arguments(arguments)];
        calls.into_iter().flat_map(part).collect()
    }
}

fn unescape(text: &str) -> String {
    let marks = [("&quot;", "\""), ("&#39;", "'"), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")];
    marks.iter().fold(text.to_owned(), |text, (from, to)| text.replace(from, to))
}

/// What stands after `<tag name="`, the name, and what stands before `</tag>`.
fn elements<'a>(text: &'a str, tag: &str) -> VecDeque<(String, &'a str)> {
    let (open, close) = (format!("<{tag} name=\""), format!("</{tag}>"));
    let mut found = VecDeque::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once(&open) {
        let Some((name, after)) = after.split_once("\">") else { break };
        let Some((body, after)) = after.split_once(&close) else { break };
        found.push_back((unescape(name), body));
        rest = after;
    }
    found
}

/// The calls of one section: each tool's name and its arguments as JSON.
fn calls(text: &str, tools: &[Value]) -> Vec<(String, String)> {
    let call = |(name, body): (String, &str)| {
        let schema = tools.iter().find_map(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            (function["name"] == name.as_str()).then(|| &function["parameters"]["properties"])
        });
        let mut arguments = Map::new();
        for (key, value) in elements(body, "atem:parameter") {
            // A text parameter keeps what was written; any other is JSON.
            let is_text = schema.is_some_and(|s| s[&key]["type"] == "string");
            let value = match serde_json::from_str::<Value>(value) {
                Ok(json) if !is_text => json,
                _ => Value::String(value.to_owned()),
            };
            arguments.insert(key, value);
        }
        (name, Value::Object(arguments).to_string())
    };
    elements(text, "atem:invoke").into_iter().map(call).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn say(sections: &mut Sections, header: &str, body: &str) -> Vec<Part> {
        sections.header.clear();
        sections.header.push_str(header);
        sections.header_end();
        let mut parts: Vec<Part> = sections.text(body).into_iter().collect();
        parts.extend(sections.body_end());
        parts
    }

    #[test]
    fn a_reply_is_split_into_thinking_text_and_calls() {
        let tool = json!({ "type": "function", "function": { "name": "read", "parameters": {
            "properties": { "path": { "type": "string" }, "limit": { "type": "integer" } } } } });
        let mut s = Sections::new(vec![tool]);
        assert_eq!(say(&mut s, " to=self", "hm"), [Part::Thinking("hm".into())]);
        assert_eq!(say(&mut s, "assistant to=user", "안녕"), [Part::Text("안녕".into())]);
        let body = "<atem:function_calls>\n<atem:invoke name=\"read\">\n\
                    <atem:parameter name=\"path\">12</atem:parameter>\n\
                    <atem:parameter name=\"limit\">3</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        assert_eq!(
            say(&mut s, " to=read", body),
            [Part::Call("read".into()), Part::Arguments(r#"{"path":"12","limit":3}"#.into())]
        );
        assert_eq!(say(&mut s, " to=read", "oops"), [Part::Text("to=read: oops".into())]);
    }

    /// Needs the model's files:
    /// `BAREKRNL_TEST_GLIMMER=<dir> BAREKRNL_TEST_GLIMMER_PROMPTS=<json> cargo test -- --ignored`
    #[test]
    #[ignore = "needs the model's files"]
    fn prompts_match_hugging_face() {
        let dir = std::env::var("BAREKRNL_TEST_GLIMMER").unwrap();
        let cases = std::env::var("BAREKRNL_TEST_GLIMMER_PROMPTS").unwrap();
        let cases: Value = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
        let tokens = Arc::new(Tokens::load(dir.as_ref()).unwrap());
        let chat = GlimmerChat::load(dir.as_ref(), tokens).unwrap();
        for case in cases.as_array().unwrap() {
            let mut request = case["request"].clone();
            request["chat_template_kwargs"] = json!({ "current_date": "2026-12-31" });
            // Clients send a call's arguments as text.
            for message in request["messages"].as_array_mut().unwrap() {
                for call in message["tool_calls"].as_array_mut().into_iter().flatten() {
                    let arguments = &mut call["function"]["arguments"];
                    *arguments = arguments.to_string().into();
                }
            }
            assert_eq!(chat.render(&request).unwrap(), case["text"].as_str().unwrap());
        }
    }

    /// Needs the model's files:
    /// `BAREKRNL_TEST_GLIMMER=<dir> BAREKRNL_TEST_GLIMMER_TOKENS=<json> cargo test -- --ignored`
    #[test]
    #[ignore = "needs the model's files"]
    fn tokens_match_hugging_face() {
        let dir = std::env::var("BAREKRNL_TEST_GLIMMER").unwrap();
        let cases = std::env::var("BAREKRNL_TEST_GLIMMER_TOKENS").unwrap();
        let cases: Value = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
        let tokens = Tokens::load(dir.as_ref()).unwrap();
        for case in cases.as_array().unwrap() {
            let written = case["text"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tokens.encode(written).unwrap(), ids, "{written:?}");
        }
    }

    #[test]
    fn call_arguments_arrive_as_text() {
        let sent = json!({ "role": "assistant", "tool_calls": [
            { "function": { "name": "read", "arguments": "{\"path\":\"a\"}" } }] });
        assert_eq!(message(&sent).unwrap()["tool_calls"][0]["function"]["arguments"]["path"], "a");
    }
}
