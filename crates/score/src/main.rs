//! Times a running OpenAI-compatible server: each prompt alone, then all of
//! them at once. Every rate comes from when text reaches this client, so all
//! engines are measured alike. Prints JSON lines.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use clap::Parser;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Parser)]
struct Args {
    /// Server address, such as http://127.0.0.1:18088.
    #[arg(long)]
    base: String,
    #[arg(long)]
    model: String,
    #[arg(long, default_value_t = 128)]
    tokens: u32,
    /// JSON object merged into every request.
    #[arg(long, default_value = "{}")]
    extra: String,
    /// Text files, one user message each.
    #[arg(required = true)]
    prompts: Vec<PathBuf>,
}

/// One reply. Times are seconds after the common start.
struct Reply {
    asked: f64,
    first: f64,
    last: f64,
    prompt: u64,
    cached: Option<u64>,
    wrote: u64,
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

fn ask(args: &Args, extra: &Value, text: &str, tokens: u32, start: Instant) -> Result<Reply> {
    let mut body = json!({
        "model": args.model,
        "messages": [{ "role": "user", "content": text }],
        "max_tokens": tokens,
        "temperature": 0,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    for (key, value) in extra.as_object().ok_or("--extra is not a JSON object")? {
        body[key] = value.clone();
    }
    let mut curl = Command::new("curl")
        .args(["-sSN", "--fail-with-body", "--max-time", "1800", "--data-binary", "@-"])
        .args(["-H", "Content-Type: application/json"])
        .arg(format!("{}/v1/chat/completions", args.base))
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

/// The rates of replies that ran together: prompt tokens until the last
/// first text, and the tokens after each first one while any reply was
/// being written.
fn summary(case: &str, replies: &[Reply]) -> Value {
    let least = |f: fn(&Reply) -> f64| replies.iter().map(f).fold(f64::INFINITY, f64::min);
    let most = |f: fn(&Reply) -> f64| replies.iter().map(f).fold(0.0, f64::max);
    let prompt: u64 = replies.iter().map(|r| r.prompt).sum();
    let wrote: u64 = replies.iter().map(|r| r.wrote).sum();
    let cached: Option<u64> = replies.iter().map(|r| r.cached).sum();
    let (reading, writing) =
        (most(|r| r.first) - least(|r| r.asked), most(|r| r.last) - least(|r| r.first));
    json!({
        "case": case,
        "users": replies.len(),
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": wrote,
        "prefill_tps": prompt as f64 / reading,
        "decode_tps": wrote.saturating_sub(replies.len() as u64) as f64 / writing,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let extra: Value = serde_json::from_str(&args.extra)?;
    let mut prompts = Vec::new();
    for path in &args.prompts {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        prompts.push((path.file_stem().unwrap_or_default().to_string_lossy().into_owned(), text));
    }
    ask(&args, &extra, "Count from one to fifty in words.", 16, Instant::now())?;
    for (name, text) in &prompts {
        // The first words differ from every other request's, so that no
        // engine can answer from a cached prompt.
        let text = format!("Run {name} alone.\n\n{text}");
        let reply = ask(&args, &extra, &text, args.tokens, Instant::now())?;
        println!("{}", summary(name, &[reply]));
    }
    if prompts.len() > 1 {
        let start = Instant::now();
        let replies = std::thread::scope(|scope| {
            let (args, extra) = (&args, &extra);
            let running: Vec<_> = prompts
                .iter()
                .map(|(name, text)| {
                    let text = format!("Run {name} together.\n\n{text}");
                    scope.spawn(move || ask(args, extra, &text, args.tokens, start))
                })
                .collect();
            running
                .into_iter()
                .map(|t| t.join().map_err(|_| "a request panicked")?)
                .collect::<Result<Vec<_>>>()
        })?;
        println!("{}", summary("together", &replies));
    }
    Ok(())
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

    #[test]
    fn rates_cover_the_time_any_reply_ran() {
        let reply =
            |first, last, cached| Reply { asked: 0.0, first, last, prompt: 100, cached, wrote: 11 };
        let s = summary("x", &[reply(1.0, 3.0, Some(0)), reply(2.0, 5.0, None)]);
        assert_eq!(s["prefill_tps"], 100.0);
        assert_eq!(s["decode_tps"], 5.0);
        assert!(s["cached_tokens"].is_null(), "one server count is missing");
    }
}
