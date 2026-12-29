//! Times a running OpenAI-compatible server: each prompt alone, then all of
//! them at once. Every rate comes from when text reaches this client, so all
//! engines are measured alike. Prints JSON lines.

use std::path::PathBuf;
use std::time::Instant;

use barekrnl_score::client::{Reply, Result, Server, message};
use clap::Parser;
use serde_json::{Value, json};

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
    let server = Server::new(&args.base, &args.model, &args.extra)?;
    let mut prompts = Vec::new();
    for path in &args.prompts {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        prompts.push((path.file_stem().unwrap_or_default().to_string_lossy().into_owned(), text));
    }
    server.ask(&[message("user", "Count from one to fifty in words.")], 16, Instant::now())?;
    for (name, text) in &prompts {
        // The first words differ from every other request's, so that no
        // engine can answer from a cached prompt.
        let text = format!("Run {name} alone.\n\n{text}");
        let reply = server.ask(&[message("user", &text)], args.tokens, Instant::now())?;
        println!("{}", summary(name, &[reply]));
    }
    if prompts.len() > 1 {
        let start = Instant::now();
        let replies = std::thread::scope(|scope| {
            let (server, tokens) = (&server, args.tokens);
            let running: Vec<_> = prompts
                .iter()
                .map(|(name, text)| {
                    let text = format!("Run {name} together.\n\n{text}");
                    scope.spawn(move || server.ask(&[message("user", &text)], tokens, start))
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
    fn rates_cover_the_time_any_reply_ran() {
        let reply =
            |first, last, cached| Reply { asked: 0.0, first, last, prompt: 100, cached, wrote: 11 };
        let s = summary("x", &[reply(1.0, 3.0, Some(0)), reply(2.0, 5.0, None)]);
        assert_eq!(s["prefill_tps"], 100.0);
        assert_eq!(s["decode_tps"], 5.0);
        assert!(s["cached_tokens"].is_null(), "one server count is missing");
    }
}
