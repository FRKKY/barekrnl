//! What a reply must look like: a grammar for `response_format` and a forced
//! `tool_choice`. The model may think first; control tokens are matched by id,
//! so text that spells one stays text.

use barekrnl_decode::{GrammarEngine, GrammarSession};
use barekrnl_nemochonk::text::chat_template::control;
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use serde_json::{Value, json};

use crate::schedule::Result;

/// Marks a token that is not text (`TokTrie::SPECIAL_TOKEN_MARKER`).
const SPECIAL: u8 = 0xFF;

/// Any text.
const TEXT: &str = "TEXT: /(.|\\n)+/\n";

/// The control tokens of a reply.
#[derive(Clone, Copy)]
struct Marks {
    think: u32,
    think_end: u32,
    calls: u32,
    args: u32,
}

pub struct Constraints {
    engine: GrammarEngine,
    marks: Marks,
}

impl Constraints {
    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        let find = |text: &str| {
            tokenizer.find_special(text.as_bytes()).ok_or_else(|| format!("no token {text}"))
        };
        let marks = Marks {
            think: find(control::THINK)?,
            think_end: find(control::THINK_END)?,
            calls: find(control::CALLS)?,
            args: find(control::ARGS)?,
        };
        let word = |id: u32| {
            let bytes = tokenizer.token_bytes(id);
            if tokenizer.is_special(id) { [&[SPECIAL], bytes].concat() } else { bytes.to_vec() }
        };
        let words: Vec<Vec<u8>> = (0..tokenizer.vocab_size() as u32).map(word).collect();
        let eos = tokenizer.eos_id().ok_or("the tokenizer has no end token")?;
        Ok(Self { engine: GrammarEngine::from_words(&words, eos)?, marks })
    }

    /// The grammar a chat request asks for; `None`: any reply will do.
    pub fn of(&self, request: &Value) -> Result<Option<GrammarSession>> {
        grammar(request, self.marks)?.map(|text| self.engine.compile_lark(text)).transpose()
    }
}

fn grammar(request: &Value, marks: Marks) -> Result<Option<String>> {
    let answer = answer_schema(&request["response_format"])?;
    let tools = request["tools"].as_array().map_or(&[][..], Vec::as_slice);
    let none = request["tool_choice"] == "none" && !tools.is_empty();
    let tools = if none { &[][..] } else { tools };
    let (forced, only) = match &request["tool_choice"] {
        Value::Null => (false, None),
        Value::String(choice) if choice == "none" => (false, None),
        Value::String(choice) if choice == "auto" => (false, None),
        Value::String(choice) if choice == "required" => (true, None),
        Value::Object(choice) => {
            let name = choice.get("function").and_then(|f| f["name"].as_str());
            (true, Some(name.ok_or("tool_choice names no function")?))
        }
        other => return Err(format!("tool_choice {other} is not supported")),
    };
    if !forced && answer.is_none() {
        // Text holds no control token, so no call can begin.
        let (open, close) = (marks.think, marks.think_end);
        let text = format!("start: think? TEXT?\nthink: <[{open}]> TEXT? <[{close}]>\n{TEXT}");
        return Ok(none.then_some(text));
    }
    let mut calls = Vec::new();
    for tool in tools {
        let function = &tool["function"];
        let name = function["name"].as_str().ok_or("a tool has no name")?;
        if only.is_some_and(|only| only != name) {
            continue;
        }
        let plain = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
        if name.is_empty() || !name.chars().all(plain) {
            return Err(format!("tool name {name:?} is not supported"));
        }
        let schema = match &function["parameters"] {
            Value::Null => json!({ "type": "object" }),
            schema => schema.clone(),
        };
        calls.push(format!("<[{}]> \"{name}\" <[{}]> %json {schema}", marks.calls, marks.args));
    }
    if forced && calls.is_empty() {
        return Err("tool_choice asks for a tool that is not offered".into());
    }
    let mut replies = Vec::new();
    if !calls.is_empty() {
        replies.push(if only.is_some() { "call" } else { "call+" });
    }
    let mut rules = String::new();
    if let Some(schema) = answer.filter(|_| !forced) {
        replies.push("answer");
        rules += &format!("answer: %json {schema}\n");
    }
    if !calls.is_empty() {
        rules += &format!("call: {}\n", calls.join("\n  | "));
    }
    Ok(Some(format!(
        "start: think? reply\nthink: <[{}]> TEXT? <[{}]>\n{TEXT}reply: {}\n{rules}",
        marks.think,
        marks.think_end,
        replies.join(" | "),
    )))
}

/// The schema of the answer; `None`: free text.
fn answer_schema(format: &Value) -> Result<Option<Value>> {
    match format["type"].as_str() {
        None if format.is_null() => Ok(None),
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({ "type": "object" }))),
        Some("json_schema") => match &format["json_schema"]["schema"] {
            Value::Null => Err("response_format json_schema has no schema".into()),
            schema => Ok(Some(schema.clone())),
        },
        _ => Err("response_format must be text, json_object or json_schema".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: u32 = 255;
    const MARKS: Marks = Marks { think: 256, think_end: 257, calls: 258, args: 259 };

    /// A token per byte, then the end and the control tokens.
    fn constraints() -> Constraints {
        let mut words: Vec<Vec<u8>> = (0..255).map(|byte| vec![byte]).collect();
        for name in ["</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"] {
            words.push([&[SPECIAL], name.as_bytes()].concat());
        }
        Constraints { engine: GrammarEngine::from_words(&words, EOS).unwrap(), marks: MARKS }
    }

    /// Text as bytes, with `<T>`, `</T>`, `<C>` and `<A>` for the marks.
    fn tokens(text: &str) -> Vec<u32> {
        let marks = [("<T>", 256), ("</T>", 257), ("<C>", 258), ("<A>", 259)];
        let (mut out, mut rest) = (Vec::new(), text);
        while !rest.is_empty() {
            match marks.iter().find(|(mark, _)| rest.starts_with(mark)) {
                Some(&(mark, id)) => {
                    out.push(id);
                    rest = &rest[mark.len()..];
                }
                None => {
                    let (byte, _) = rest.split_at(1);
                    out.push(u32::from(byte.as_bytes()[0]));
                    rest = &rest[1..];
                }
            }
        }
        out
    }

    /// Whether the request's grammar allows `reply` as a whole reply.
    fn allows(request: &Value, reply: &str) -> bool {
        let mut session = constraints().of(request).unwrap().unwrap();
        for token in tokens(reply) {
            if !session.next_mask_or_eos().unwrap().is_allowed(token as usize) {
                return false;
            }
            session.commit_token(token).unwrap();
        }
        session.next_mask_or_eos().unwrap().is_allowed(EOS as usize)
    }

    fn tools() -> Value {
        let schema = json!({
            "type": "object", "properties": { "path": { "type": "string" } },
            "required": ["path"], "additionalProperties": false
        });
        json!([
            { "type": "function", "function": { "name": "read", "parameters": schema } },
            { "type": "function", "function": { "name": "done" } }
        ])
    }

    #[test]
    fn json_answers_follow_their_schema_after_any_thinking() {
        let object = json!({ "response_format": { "type": "json_object" } });
        assert!(allows(&object, "<T>so {\n</T>{\"a\": [1, \"[THINK]\"]}"));
        assert!(allows(&object, "{}") && allows(&object, "<T></T>{}"));
        assert!(!allows(&object, "[1]") && !allows(&object, "{\"a\"") && !allows(&object, "ok"));
        assert!(!allows(&object, "<T>never closed"));
        let schema = json!({
            "type": "object", "properties": { "n": { "type": "integer" } },
            "required": ["n"], "additionalProperties": false
        });
        let strict = json!({ "response_format": {
            "type": "json_schema", "json_schema": { "name": "r", "schema": schema }
        } });
        assert!(allows(&strict, "{\"n\": 4}"));
        assert!(!allows(&strict, "{}") && !allows(&strict, "{\"n\": \"4\"}"));
    }

    #[test]
    fn a_forced_call_is_made_with_valid_arguments() {
        let any = json!({ "tools": tools(), "tool_choice": "required" });
        assert!(allows(&any, "<T>x</T><C>read<A>{\"path\": \"a\"}<C>done<A>{}"));
        assert!(!allows(&any, "text") && !allows(&any, "<C>read<A>{}"));
        assert!(!allows(&any, "<C>write<A>{}"));
        let named = json!({ "type": "function", "function": { "name": "done" } });
        let named = json!({ "tools": tools(), "tool_choice": named });
        assert!(allows(&named, "<C>done<A>{}"));
        assert!(!allows(&named, "<C>read<A>{\"path\": \"a\"}"));
        assert!(!allows(&named, "<C>done<A>{}<C>done<A>{}"));
    }

    #[test]
    fn tool_choice_none_allows_no_call() {
        let mut none = json!({ "tools": tools(), "tool_choice": "none" });
        assert!(allows(&none, "<T>x\n</T>any text") && allows(&none, "plain"));
        assert!(!allows(&none, "<C>done<A>{}") && !allows(&none, "so <C>done<A>{}"));
        none["response_format"] = json!({ "type": "json_object" });
        assert!(allows(&none, "{}") && !allows(&none, "<C>done<A>{}"));
    }

    #[test]
    fn a_json_answer_may_be_a_tool_call_instead() {
        let format = json!({ "type": "json_object" });
        let both = json!({ "tools": tools(), "response_format": format });
        assert!(allows(&both, "{}") && allows(&both, "<C>done<A>{}"));
        assert!(!allows(&both, "text"));
    }

    #[test]
    fn plain_requests_have_no_grammar_and_bad_ones_are_refused() {
        let all = constraints();
        for free in [
            json!({}),
            json!({ "tools": tools(), "tool_choice": "auto" }),
            json!({ "tool_choice": "none" }),
            json!({ "response_format": { "type": "text" } }),
        ] {
            assert!(all.of(&free).unwrap().is_none(), "{free}");
        }
        for bad in [
            json!({ "tool_choice": "required" }),
            json!({ "tools": tools(), "tool_choice": "maybe" }),
            json!({ "tools": tools(), "tool_choice": { "function": { "name": "write" } } }),
            json!({ "response_format": { "type": "xml" } }),
            json!({ "response_format": { "type": "json_schema" } }),
            json!({ "response_format": {
                "type": "json_schema", "json_schema": { "schema": { "type": "nonsense" } }
            } }),
        ] {
            assert!(all.of(&bad).is_err(), "{bad}");
        }
    }
}
