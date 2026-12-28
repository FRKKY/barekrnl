//! A streaming chat client that notes when text arrives.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use serde_json::{Map, Value, json};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub fn message(role: &str, content: &str) -> Value {
    json!({ "role": role, "content": content })
}

pub struct Server {
    base: String,
    model: String,
    extra: Map<String, Value>,
}

/// One reply. Times are seconds after the common start.
pub struct Reply {
    pub asked: f64,
    pub first: f64,
    pub last: f64,
    pub prompt: u64,
    pub cached: Option<u64>,
    pub wrote: u64,
}

#[derive(Debug, Default, PartialEq)]
struct Event {
    text: bool,
    prompt: Option<u64>,
    cached: Option<u64>,
    wrote: Option<u64>,
}

/// What one line of the stream says; `None`: nothing.
fn event(line: &str) -> Result<Option<Event>> {
    let Some(data) = line.strip_prefix("data:").map(str::trim) else {
        return Ok(None);
    };
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let v: Value = serde_json::from_str(data)?;
    if let Some(error) = v.get("error").filter(|e| !e.is_null()) {
        return Err(error.to_string().into());
    }
    let delta = &v["choices"][0]["delta"];
    let text = ["content", "reasoning_content", "reasoning"]
        .iter()
        .any(|key| delta[*key].as_str().is_some_and(|s| !s.is_empty()));
    let usage = &v["usage"];
    Ok(Some(Event {
        text,
        prompt: usage["prompt_tokens"].as_u64(),
        cached: usage["prompt_tokens_details"]["cached_tokens"].as_u64(),
        wrote: usage["completion_tokens"].as_u64(),
    }))
}

impl Server {
    /// `extra`: a JSON object merged into every request.
    pub fn new(base: &str, model: &str, extra: &str) -> Result<Self> {
        let extra = serde_json::from_str(extra)?;
        Ok(Self { base: base.to_owned(), model: model.to_owned(), extra })
    }

    /// Sends one chat request and reads its stream to the end.
    pub fn ask(&self, messages: &[Value], tokens: u32, start: Instant) -> Result<Reply> {
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": tokens,
            "temperature": 0,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        for (key, value) in &self.extra {
            body[key] = value.clone();
        }
        let mut curl = Command::new("curl")
            .args(["-sSN", "--fail-with-body", "--max-time", "1800", "--data-binary", "@-"])
            .args(["-H", "Content-Type: application/json"])
            .arg(format!("{}/v1/chat/completions", self.base))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = curl.stdin.take().ok_or("no stdin")?;
        stdin.write_all(body.to_string().as_bytes())?;
        // curl sends the request once its input ends.
        let asked = start.elapsed().as_secs_f64();
        drop(stdin);
        let (mut first, mut last, mut seen) = (None, 0.0, Event::default());
        let mut other = String::new();
        for line in BufReader::new(curl.stdout.take().ok_or("no stdout")?).lines() {
            let line = line?;
            let now = start.elapsed().as_secs_f64();
            let Some(e) = event(&line)? else {
                other.push_str(&line);
                continue;
            };
            if e.text {
                first.get_or_insert(now);
                last = now;
            }
            seen.prompt = e.prompt.or(seen.prompt);
            seen.cached = e.cached.or(seen.cached);
            seen.wrote = e.wrote.or(seen.wrote);
        }
        if !curl.wait()?.success() {
            return Err(format!("request failed: {other}").into());
        }
        let first = first.ok_or("the reply has no text")?;
        let prompt = seen.prompt.ok_or("the server reports no prompt tokens")?;
        let wrote = seen.wrote.ok_or("the server reports no completion tokens")?;
        Ok(Reply { asked, first, last, prompt, cached: seen.cached, wrote })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_text_usage_and_errors() {
        let text = r#"data: {"choices":[{"delta":{"reasoning_content":"a"}}]}"#;
        assert_eq!(event(text).unwrap(), Some(Event { text: true, ..Event::default() }));
        let usage = r#"data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":2}}}"#;
        let want = Event { text: false, prompt: Some(9), cached: Some(2), wrote: Some(4) };
        assert_eq!(event(usage).unwrap(), Some(want));
        assert_eq!(event("data: [DONE]").unwrap(), None);
        assert_eq!(event(": ping").unwrap(), None);
        assert!(event(r#"data: {"error":{"message":"full"}}"#).is_err());
    }
}
