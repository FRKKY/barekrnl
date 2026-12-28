//! Scores NemoChonk against the original model (`barekrnl_score`).

use std::path::PathBuf;

use barekrnl_nemochonk::engine::Engine;
use barekrnl_nemochonk::gguf_files::GgufFiles;
use barekrnl_score::{score, windows};
use clap::Parser;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const VOCAB: usize = 262_144;
const CONTEXT: usize = 2048;

#[derive(Parser)]
struct Args {
    /// First shard of the trunk's GGUF.
    #[arg(long)]
    model: PathBuf,
    /// `quality-v2.jsonl`.
    #[arg(long)]
    windows: PathBuf,
    /// `native-v2/top200.jsonl`, unpacked.
    #[arg(long)]
    reference: PathBuf,
    /// Only the first windows.
    #[arg(long)]
    limit: Option<usize>,
    /// One token at a time, through the kernels of decoding.
    #[arg(long)]
    decode: bool,
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let windows = windows(&args.windows, &args.reference)?;
    let mut engine = Engine::load(&GgufFiles::open(&args.model)?, None, Some(CONTEXT))?;
    let mut row = vec![0.0; VOCAB];
    let count = args.limit.unwrap_or(windows.len()).min(windows.len());
    score(&windows[..count], |window, give| {
        let tokens: Vec<i32> = window.tokens.iter().map(|&t| t as i32).collect();
        let mut session = engine.new_session().map_err(text)?;
        if args.decode {
            let mut done = 0;
            for position in window.positions() {
                for token in &tokens[done..position] {
                    engine
                        .decode(&mut [&mut session], &[*token])
                        .map_err(text)?;
                }
                done = position;
                engine.read_logits(&session, &mut row).map_err(text)?;
                give(&row)?;
            }
            return Ok(());
        }
        let logits = engine.prefill_rows(&mut session, &tokens).map_err(text)?;
        for position in window.positions() {
            let at = (position - 1) * VOCAB;
            engine
                .stream()
                .download(logits.slice(at..at + VOCAB), &mut row)
                .map_err(text)?;
            give(&row)?;
        }
        Ok(())
    })?;
    Ok(())
}
