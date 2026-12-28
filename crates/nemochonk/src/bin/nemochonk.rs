//! Checks and times the NemoChonk engine on a gfx1151 device.
//!
//! `check`: greedy tokens must be equal with and without drafts, alone and in
//! a batch. `bench`: prefill and decode rates as JSON lines.

use std::path::PathBuf;
use std::time::Instant;

use barekrnl_nemochonk::engine::{Engine, MAX_BATCH, Session, Tree};
use barekrnl_nemochonk::gguf_files::GgufFiles;
use barekrnl_nemochonk::text::chat_template::{Message, RenderOptions, render_chat, tokenize};
use barekrnl_nemochonk::text::tokenizer::Tokenizer;
use clap::{Parser, ValueEnum};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Mode {
    Check,
    Bench,
}

#[derive(Parser)]
struct Args {
    mode: Mode,
    /// First shard of the trunk's GGUF.
    #[arg(long)]
    model: PathBuf,
    /// GGUF of the MTP head.
    #[arg(long)]
    mtp: PathBuf,
    #[arg(long, default_value_t = 131_072)]
    context: usize,
    /// Tokens each session generates; stop tokens do not end it.
    #[arg(long, default_value_t = 128)]
    tokens: usize,
    /// Text files, one user message each; together they are one batch.
    #[arg(required = true, num_args = 1..=MAX_BATCH)]
    prompts: Vec<PathBuf>,
}

struct Run {
    tokens: Vec<Vec<i32>>,
    prefill_s: f64,
    decode_s: f64,
    rounds: usize,
    drafted: usize,
    accepted: usize,
}

/// Greedy generation of `count` tokens a prompt, all sessions in one batch.
fn generate(engine: &mut Engine, prompts: &[Vec<i32>], count: usize, drafts: bool) -> Result<Run> {
    let start = Instant::now();
    let (mut sessions, mut next) = (Vec::new(), Vec::new());
    for prompt in prompts {
        let mut s = engine.new_session()?;
        engine.prefill(&mut s, prompt, true)?;
        next.push(engine.argmax(&s)?.0);
        sessions.push(s);
    }
    let prefill_s = start.elapsed().as_secs_f64();
    let mut run = Run {
        tokens: next.iter().map(|&t| vec![t]).collect(),
        prefill_s,
        decode_s: 0.0,
        rounds: 0,
        drafted: 0,
        accepted: 0,
    };
    let start = Instant::now();
    loop {
        let live: Vec<usize> = (0..prompts.len())
            .filter(|&i| run.tokens[i].len() < count)
            .collect();
        if live.is_empty() {
            break;
        }
        let mut rows: Vec<Vec<i32>> = live.iter().map(|&i| vec![next[i]]).collect();
        let mut lanes: Vec<&mut Session> = sessions
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| live.contains(i))
            .map(|(_, s)| s)
            .collect();
        run.rounds += 1;
        if !drafts {
            let tokens: Vec<i32> = rows.iter().map(|row| row[0]).collect();
            engine.decode(&mut lanes, &tokens)?;
            for (lane, &i) in lanes.iter().zip(&live) {
                next[i] = engine.argmax(lane)?.0;
                run.tokens[i].push(next[i]);
            }
            continue;
        }
        let last: Vec<i32> = live.iter().map(|&i| next[i]).collect();
        let most: Vec<usize> = live
            .iter()
            .map(|&i| count - run.tokens[i].len() - 1)
            .collect();
        for (row, drafts) in rows
            .iter_mut()
            .zip(engine.draft_planned(&mut lanes, &last, &most)?)
        {
            row.extend(drafts);
        }
        let slices: Vec<&[i32]> = rows.iter().map(Vec::as_slice).collect();
        engine.verify(&mut lanes, &slices, Some(0.0), Tree::Chain)?;
        let best = engine.step_maxima(slices.iter().map(|row| row.len()).sum())?;
        let mut row0 = 0;
        for ((lane, row), &i) in lanes.iter_mut().zip(&rows).zip(&live) {
            let kept = (1..row.len())
                .take_while(|&j| best[row0 + j - 1].0 == row[j])
                .count();
            engine.accept(lane, kept + 1)?;
            next[i] = best[row0 + kept].0;
            run.tokens[i].extend_from_slice(&row[1..=kept]);
            run.tokens[i].push(next[i]);
            run.drafted += row.len() - 1;
            run.accepted += kept;
            row0 += row.len();
        }
    }
    engine.synchronize()?;
    run.decode_s = start.elapsed().as_secs_f64();
    Ok(run)
}

/// Where two token lists part; `None` when they are equal.
fn first_difference(a: &[i32], b: &[i32]) -> Option<usize> {
    if a == b {
        None
    } else {
        Some(a.iter().zip(b).take_while(|(x, y)| x == y).count())
    }
}

/// A restored session must go on exactly as the one that was saved.
fn restores(engine: &mut Engine, prompt: &[i32]) -> Result<bool> {
    let (start, rest) = prompt.split_at(prompt.len() / 2);
    let (mut a, mut b) = (engine.new_session()?, engine.new_session()?);
    engine.prefill(&mut a, start, false)?;
    let saved = engine.save(&a)?;
    engine.restore(&mut b, &saved)?;
    for s in [&mut a, &mut b] {
        engine.prefill(s, rest, true)?;
    }
    Ok(engine.argmax(&a)? == engine.argmax(&b)?
        && engine.read_state(&a)? == engine.read_state(&b)?)
}

fn check(engine: &mut Engine, prompts: &[Vec<i32>], count: usize) -> Result<bool> {
    let mut alone = Vec::new();
    let mut ok = restores(engine, &prompts[0])?;
    println!("{} restored session", if ok { "ok  " } else { "FAIL" });
    let mut report = |what: &str, i: usize, want: &[i32], got: &[i32]| {
        let at = first_difference(want, got);
        println!(
            "{} {what} prompt {i}{}",
            if at.is_none() { "ok  " } else { "FAIL" },
            at.map_or(String::new(), |at| format!(": differs at token {at}"))
        );
        ok &= at.is_none();
    };
    for (i, prompt) in prompts.iter().enumerate() {
        let one = std::slice::from_ref(prompt);
        let plain = generate(engine, one, count, false)?.tokens.remove(0);
        report(
            "repeat",
            i,
            &plain,
            &generate(engine, one, count, false)?.tokens[0],
        );
        report(
            "drafts",
            i,
            &plain,
            &generate(engine, one, count, true)?.tokens[0],
        );
        alone.push(plain);
    }
    for (what, drafts) in [("batch", false), ("batch with drafts", true)] {
        let run = generate(engine, prompts, count, drafts)?;
        for (i, tokens) in run.tokens.iter().enumerate() {
            report(what, i, &alone[i], tokens);
        }
    }
    Ok(ok)
}

fn bench(engine: &mut Engine, prompts: &[Vec<i32>], count: usize) -> Result<()> {
    let mut line = |name: String, prompts: &[Vec<i32>], drafts: bool| -> Result<()> {
        let run = generate(engine, prompts, count, drafts)?;
        let read: usize = prompts.iter().map(Vec::len).sum();
        // The first token of each session comes from its prefill.
        let wrote = prompts.len() * (count - 1);
        println!(
            "{{\"case\":\"{name}\",\"users\":{},\"drafts\":{drafts},\"prompt_tokens\":{read},\"prefill_tps\":{:.1},\"decode_tps\":{:.2},\"rounds\":{},\"drafted\":{},\"accepted\":{}}}",
            prompts.len(),
            read as f64 / run.prefill_s,
            wrote as f64 / run.decode_s,
            run.rounds,
            run.drafted,
            run.accepted,
        );
        Ok(())
    };
    line("warmup".into(), &prompts[..1], true)?;
    for drafts in [false, true] {
        for (i, prompt) in prompts.iter().enumerate() {
            line(format!("prompt{i}"), std::slice::from_ref(prompt), drafts)?;
        }
        if prompts.len() > 1 {
            line("batch".into(), prompts, drafts)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.tokens < 2 {
        return Err("--tokens must be at least 2".into());
    }
    let tokenizer = Tokenizer::from_gguf_path(&args.model)?;
    let mut prompts = Vec::new();
    for path in &args.prompts {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let rendered = render_chat(
            &[Message::text("user", text)],
            &[],
            &RenderOptions::default(),
        )?;
        let ids = tokenize(&tokenizer, &rendered, &[])?.ids;
        prompts.push(
            ids.into_iter()
                .map(i32::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()?,
        );
    }
    let start = Instant::now();
    let (trunk, mtp) = (GgufFiles::open(&args.model)?, GgufFiles::open(&args.mtp)?);
    let mut engine = Engine::load(&trunk, Some(&mtp), Some(args.context))?;
    eprintln!(
        "loaded in {:.1} s, weights {} MiB, MTP {} MiB",
        start.elapsed().as_secs_f64(),
        engine.weight_bytes() >> 20,
        engine.mtp_bytes() >> 20
    );
    match args.mode {
        Mode::Bench => bench(&mut engine, &prompts, args.tokens),
        Mode::Check if check(&mut engine, &prompts, args.tokens)? => Ok(()),
        Mode::Check => Err("outputs differ".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::first_difference;

    #[test]
    fn finds_where_token_lists_part() {
        assert_eq!(first_difference(&[1, 2], &[1, 2]), None);
        assert_eq!(first_difference(&[1, 2], &[1, 3]), Some(1));
        assert_eq!(first_difference(&[1, 2], &[1]), Some(1));
    }
}
