//! Scores Muse Glimmer against the original model (`barekrnl_score`). The
//! start of each window runs as a prompt and the rest a few rows at a time,
//! so both ways the engine multiplies are covered.

use std::path::PathBuf;

use barekrnl_glimmer::engine::{Engine, LOGIT_ROWS, PASS};
use barekrnl_score::{score, windows};
use clap::Parser;

const CONTEXT: usize = 2048;

#[derive(Parser)]
struct Args {
    /// Directory of the INT4 model.
    #[arg(long)]
    model: PathBuf,
    /// `quality-v2.jsonl`.
    #[arg(long)]
    windows: PathBuf,
    /// `bf16-v2/top200.jsonl`, unpacked.
    #[arg(long)]
    reference: PathBuf,
    /// Round activations with one INT8 scale per 32 values, not per token.
    #[arg(long)]
    fine_rounding: bool,
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    let windows = windows(&args.windows, &args.reference)?;
    let mut engine = Engine::load(&args.model, None, CONTEXT)?;
    if args.fine_rounding {
        engine.use_fine_rounding()?;
    }
    let mut row = Vec::new();
    score(&windows, |window, give| {
        let mut session = engine.new_session()?;
        let mut positions = window.positions().peekable();
        let first = *positions.peek().ok_or("a window without positions")?;
        // Its last token's row is the first one scored.
        for tokens in window.tokens[..first - 1].chunks(PASS) {
            engine.forward(&mut session, tokens, 0)?;
        }
        for tokens in window.tokens[first - 1..].chunks(LOGIT_ROWS) {
            let start = session.position();
            engine.forward(&mut session, tokens, tokens.len())?;
            while let Some(position) = positions.next_if(|&p| p <= start + tokens.len()) {
                engine.logits(position - 1 - start, &mut row)?;
                give(&row)?;
            }
        }
        Ok(())
    })
}
