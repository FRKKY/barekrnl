//! Checks and times the Muse Glimmer engine on a gfx1151 device, one session
//! at a time. Prompts are token lists, the `ids` of JSON lines such as
//! `quality-v2.jsonl`. Every prompt is generated greedily twice without
//! drafts and once with them: the tokens must be equal. Rates are JSON lines.

use std::path::PathBuf;
use std::time::Instant;

use barekrnl_glimmer::engine::{Engine, PASS};
use clap::Parser;
use serde_json::Value;

type Result<T> = std::result::Result<T, String>;

#[derive(Parser)]
struct Args {
    /// Directory of the INT4 model.
    #[arg(long)]
    model: PathBuf,
    /// Directory of its drafter.
    #[arg(long)]
    draft: PathBuf,
    #[arg(long, default_value_t = 8192)]
    context: usize,
    /// Tokens to generate; stop tokens do not end a reply.
    #[arg(long, default_value_t = 128)]
    tokens: usize,
    /// Prompts to use, from the first.
    #[arg(long, default_value_t = 4)]
    prompts: usize,
    /// Round activations with one INT8 scale per 32 values, not per token.
    #[arg(long)]
    fine_rounding: bool,
    /// JSON lines with a list of token `ids` each.
    windows: PathBuf,
}

struct Run {
    tokens: Vec<u32>,
    prefill_s: f64,
    decode_s: f64,
    rounds: usize,
    drafted: usize,
    accepted: usize,
}

fn prompt(line: &str) -> Result<Vec<u32>> {
    let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let id = |id: &Value| id.as_u64().and_then(|id| u32::try_from(id).ok());
    let ids: Option<Vec<u32>> = v["ids"].as_array().and_then(|ids| ids.iter().map(id).collect());
    ids.filter(|ids| !ids.is_empty()).ok_or_else(|| "a line without token ids".into())
}

/// How many drafts of `row`, which follow its first token, equal the picks.
fn kept(row: &[u32], picks: &[u32]) -> usize {
    row[1..].iter().zip(picks).take_while(|(draft, pick)| draft == pick).count()
}

fn generate(engine: &mut Engine, prompt: &[u32], count: usize, drafts: bool) -> Result<Run> {
    let mut s = engine.new_session()?;
    let start = Instant::now();
    let mut passes = prompt.chunks(PASS).peekable();
    while let Some(pass) = passes.next() {
        engine.forward(&mut s, pass, usize::from(passes.peek().is_none()))?;
    }
    let mut tokens = engine.argmax()?;
    let prefill_s = start.elapsed().as_secs_f64();
    let (mut rounds, mut drafted, mut accepted) = (0, 0, 0);
    let start = Instant::now();
    while tokens.len() < count {
        let mut row = vec![tokens[tokens.len() - 1]];
        if drafts {
            let most = count - tokens.len() - 1;
            row.extend(engine.draft(&mut s, row[0])?.into_iter().take(most).map(|(t, _)| t));
        }
        engine.forward(&mut s, &row, row.len())?;
        let picks = engine.argmax()?;
        let kept = kept(&row, &picks);
        s.take_back(row.len() - 1 - kept)?;
        tokens.extend_from_slice(&picks[..=kept]);
        rounds += 1;
        drafted += row.len() - 1;
        accepted += kept;
    }
    let decode_s = start.elapsed().as_secs_f64();
    Ok(Run { tokens, prefill_s, decode_s, rounds, drafted, accepted })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.tokens < 2 {
        return Err("--tokens must be at least 2".into());
    }
    let text = std::fs::read_to_string(&args.windows)
        .map_err(|e| format!("{}: {e}", args.windows.display()))?;
    let prompts: Vec<_> = text.lines().take(args.prompts).map(prompt).collect::<Result<_>>()?;
    if prompts.is_empty() {
        return Err("no prompts".into());
    }
    let mut engine = Engine::load(&args.model, Some(&args.draft), args.context)?;
    if args.fine_rounding {
        engine.use_fine_rounding()?;
    }
    // The first launches also load the kernels.
    generate(&mut engine, &prompts[0], 16, true)?;
    let mut same = true;
    let (mut drafted, mut accepted) = (0, 0);
    for (i, prompt) in prompts.iter().enumerate() {
        let mut plain: Option<Vec<u32>> = None;
        for (case, drafts) in [("plain", false), ("repeat", false), ("drafts", true)] {
            let run = generate(&mut engine, prompt, args.tokens, drafts)?;
            let want = plain.get_or_insert_with(|| run.tokens.clone());
            let differs = want.iter().zip(&run.tokens).position(|(a, b)| a != b);
            same &= differs.is_none();
            drafted += run.drafted;
            accepted += run.accepted;
            // The first token comes from the prompt's own forward.
            let line = serde_json::json!({
                "prompt": i, "case": case, "prompt_tokens": prompt.len(),
                "prefill_tps": prompt.len() as f64 / run.prefill_s,
                "decode_tps": (args.tokens - 1) as f64 / run.decode_s,
                "rounds": run.rounds, "drafted": run.drafted, "accepted": run.accepted,
                "differs_at": differs,
            });
            println!("{line}");
        }
    }
    // A drafter that reads the wrong scales keeps the tokens right and guesses nothing.
    if drafted > 0 && accepted == 0 {
        return Err(format!("none of {drafted} drafts was accepted"));
    }
    if same { Ok(()) } else { Err("outputs differ".into()) }
}

#[cfg(test)]
mod tests {
    use super::{kept, prompt};

    #[test]
    fn keeps_drafts_up_to_the_first_miss() {
        assert_eq!(kept(&[5, 6, 7, 8], &[6, 7, 9, 1]), 2);
        assert_eq!(kept(&[5, 6], &[6, 7]), 1);
        assert_eq!(kept(&[5], &[6]), 0);
    }

    #[test]
    fn reads_token_ids() {
        assert_eq!(prompt(r#"{"w":0,"ids":[1,2]}"#), Ok(vec![1, 2]));
        assert!(prompt(r#"{"ids":[]}"#).is_err() && prompt(r#"{"ids":[-1]}"#).is_err());
    }
}
