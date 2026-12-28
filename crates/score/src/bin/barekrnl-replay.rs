//! Replays the shape of recorded traffic against an OpenAI-compatible server:
//! the sizes, starts and shared beginnings of its requests, with filler text.
//! A request that continues another starts its `gap` after that one ends, so a
//! faster server gets its next request sooner, as from an agent.

use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use barekrnl_score::client::{Reply, Server, message};
use clap::Parser;
use serde_json::{Value, json};

type Result<T> = barekrnl_score::client::Result<T>;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    base: String,
    #[arg(long)]
    model: String,
    /// JSON object merged into every request.
    #[arg(long, default_value = "{}")]
    extra: String,
    /// Text the prompts are cut from.
    #[arg(long)]
    filler: PathBuf,
    /// JSON lines, a request each: `at` (seconds), `after` (line it continues,
    /// or null), `gap` (seconds after that one ends), and in tokens `shared`,
    /// `new`, `told` (the reply it repeats) and `reply`.
    plan: PathBuf,
}

#[derive(Debug, Clone, PartialEq)]
struct Step {
    at: f64,
    after: Option<usize>,
    gap: f64,
    shared: usize,
    new: usize,
    told: usize,
    reply: u32,
}

fn plan(text: &str) -> Result<Vec<Step>> {
    let mut out: Vec<Step> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let v: Value = serde_json::from_str(line)?;
        let bad = |key: &str| format!("line {i}: no valid {key}");
        let seconds =
            |key: &str| v[key].as_f64().filter(|s| (0.0..1e6).contains(s)).ok_or_else(|| bad(key));
        let tokens = |key: &str| {
            let n = v[key].as_u64().and_then(|n| u32::try_from(n).ok());
            n.ok_or_else(|| bad(key))
        };
        let after = match &v["after"] {
            Value::Null => None,
            n => Some(n.as_u64().filter(|&n| n < i as u64).ok_or_else(|| bad("after"))? as usize),
        };
        out.push(Step {
            at: seconds("at")?,
            after,
            gap: seconds("gap")?,
            shared: tokens("shared")? as usize,
            new: tokens("new")? as usize,
            told: tokens("told")? as usize,
            reply: tokens("reply")?.max(1),
        });
    }
    if out.is_empty() { Err("an empty plan".into()) } else { Ok(out) }
}

/// Filler of about `tokens` tokens that starts at a place of its own.
struct Filler {
    chars: Vec<char>,
    per_token: f64,
}

impl Filler {
    fn cut(&self, place: usize, tokens: usize) -> String {
        let start = place * 7919 % self.chars.len();
        let count = (tokens as f64 * self.per_token) as usize;
        self.chars.iter().cycle().skip(start).take(count).collect()
    }
}

/// The messages of every request.
fn conversations(plan: &[Step], filler: &Filler) -> Vec<Vec<Value>> {
    let mut out: Vec<Vec<Value>> = Vec::new();
    for (i, step) in plan.iter().enumerate() {
        let mut messages = match step.after {
            Some(after) => {
                let mut messages = out[after].clone();
                messages.push(message("assistant", &filler.cut(3 * i + 1, step.told.max(1))));
                messages
            }
            None if step.shared > 0 => vec![message("system", &filler.cut(0, step.shared))],
            None => Vec::new(),
        };
        // The number keeps equal cuts of two requests apart.
        let text = format!("Request {i}. Continue this text at length.\n\n");
        messages.push(message("user", &(text + &filler.cut(3 * i + 2, step.new))));
        out.push(messages);
    }
    out
}

fn percentile(values: &mut [f64], part: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[(part * (values.len() - 1) as f64).round() as usize]
}

/// `asked`: the tokens the plan wants. A model may end a reply sooner, so
/// times compare only between runs that wrote about as many.
fn report(replies: &[Reply], asked: u64) -> Value {
    let mut waits: Vec<f64> = replies.iter().map(|r| r.first - r.asked).collect();
    let mut times: Vec<f64> = replies.iter().map(|r| r.last - r.asked).collect();
    let n = replies.len() as f64;
    let cached: Option<u64> = replies.iter().map(|r| r.cached).sum();
    json!({
        "requests": replies.len(),
        "mean_request_s": times.iter().sum::<f64>() / n,
        "p50_request_s": percentile(&mut times, 0.5),
        "p95_request_s": percentile(&mut times, 0.95),
        "p50_first_text_s": percentile(&mut waits, 0.5),
        "p95_first_text_s": percentile(&mut waits, 0.95),
        "end_s": replies.iter().map(|r| r.last).fold(0.0, f64::max),
        "prompt_tokens": replies.iter().map(|r| r.prompt).sum::<u64>(),
        "cached_tokens": cached,
        "asked_tokens": asked,
        "completion_tokens": replies.iter().map(|r| r.wrote).sum::<u64>(),
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let server = Server::new(&args.base, &args.model, &args.extra)?;
    let read = |path: &PathBuf| {
        std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let plan = plan(&read(&args.plan)?)?;
    let chars: Vec<char> = read(&args.filler)?.chars().collect();
    let sample: String = chars.iter().take(20_000).collect();
    if sample.is_empty() {
        return Err("the filler is empty".into());
    }
    // How long this text's tokens are, and a first request that is not timed.
    let warm = server.ask(&[message("user", &sample)], 16, Instant::now())?;
    let per_token = sample.chars().count() as f64 / warm.prompt.max(1) as f64;
    let conversations = conversations(&plan, &Filler { chars, per_token });

    let (send, ended) = channel::<(usize, Result<Reply>)>();
    let mut replies: Vec<Option<Reply>> = plan.iter().map(|_| None).collect();
    std::thread::scope(|scope| {
        let start = Instant::now();
        let launch = |i: usize, at: f64| {
            let (send, server, messages) = (send.clone(), &server, &conversations[i]);
            let tokens = plan[i].reply;
            scope.spawn(move || {
                let wait = Duration::from_secs_f64(at).saturating_sub(start.elapsed());
                std::thread::sleep(wait);
                let _ = send.send((i, server.ask(messages, tokens, start)));
            });
        };
        for (i, step) in plan.iter().enumerate().filter(|(_, step)| step.after.is_none()) {
            launch(i, step.at);
        }
        for _ in 0..plan.len() {
            let (i, reply) = ended.recv()?;
            let reply = reply.map_err(|e| format!("request {i}: {e}"))?;
            for (next, step) in plan.iter().enumerate().filter(|(_, s)| s.after == Some(i)) {
                launch(next, reply.last + step.gap);
            }
            replies[i] = Some(reply);
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    })?;
    let asked = plan.iter().map(|step| u64::from(step.reply)).sum();
    println!("{}", report(&replies.into_iter().flatten().collect::<Vec<_>>(), asked));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &str = r#"{"at":0,"after":null,"gap":0,"shared":10,"new":5,"told":0,"reply":4}
{"at":1,"after":0,"gap":0.5,"shared":0,"new":6,"told":3,"reply":4}
{"at":2,"after":null,"gap":0,"shared":20,"new":5,"told":0,"reply":4}"#;

    #[test]
    fn continued_and_shared_requests_begin_alike() {
        let filler = Filler { chars: ('a'..='z').collect(), per_token: 4.0 };
        let all = conversations(&plan(PLAN).unwrap(), &filler);
        assert_eq!(all[1][..2], all[0][..]);
        assert_eq!(all[1].len(), 4);
        let system = |i: usize| all[i][0]["content"].as_str().unwrap();
        assert!(system(2).starts_with(system(0)) && system(0).len() == 40);
        assert_ne!(all[2][1], all[0][1]);
    }

    #[test]
    fn refuses_a_damaged_plan() {
        assert!(plan("").is_err());
        assert!(plan(&PLAN.replace("\"after\":0", "\"after\":1")).is_err(), "continues itself");
        assert!(plan(&PLAN.replace("\"gap\":0.5", "\"gap\":-1")).is_err());
    }

    #[test]
    fn reports_waits_and_totals() {
        let reply = |asked, first, last| Reply {
            asked,
            first,
            last,
            prompt: 10,
            cached: Some(5),
            wrote: 2,
        };
        let v = report(&[reply(0.0, 1.0, 2.0), reply(1.0, 4.0, 7.0)], 9);
        assert_eq!((&v["mean_request_s"], &v["end_s"]), (&json!(4.0), &json!(7.0)));
        assert_eq!((&v["asked_tokens"], &v["completion_tokens"]), (&json!(9), &json!(4)));
        assert_eq!((&v["p95_first_text_s"], &v["cached_tokens"]), (&json!(3.0), &json!(10)));
    }
}
