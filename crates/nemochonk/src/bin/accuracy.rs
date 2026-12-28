//! How far the engine's next-token distributions are from the original
//! model's, on the public windows and reference rows of
//! JohannesBertens/strix-benchmarks (`data/nemochonk`): the mean KL
//! divergence in nats over the reference's 200 likeliest tokens and one
//! bucket for the rest, its `top200_tail_kl`.

use std::path::PathBuf;

use barekrnl_nemochonk::engine::Engine;
use barekrnl_nemochonk::gguf_files::GgufFiles;
use barekrnl_nemochonk::text::json::{self, Value};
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
}

fn number(v: &Value) -> Result<f64> {
    match v {
        Value::Int(text) => Ok(text.parse()?),
        Value::Double(n) => Ok(*n),
        _ => Err("expected a number".into()),
    }
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.find(key).ok_or_else(|| format!("no field {key}").into())
}

fn numbers(v: &Value, key: &str) -> Result<Vec<f64>> {
    field(v, key)?.items().iter().map(number).collect()
}

fn lines(path: &PathBuf) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(text
        .lines()
        .map(|line| json::parse(line.as_bytes()))
        .collect::<std::result::Result<_, _>>()?)
}

/// The divergence of the softmax of `logits` from the reference, whose tokens
/// `ids` have the log probabilities `lp` and all others together `tail`; and
/// whether both find the same token likeliest.
fn divergence(logits: &[f32], ids: &[usize], lp: &[f64], tail: f64) -> (f64, bool) {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    let max = f64::from(logits[best]);
    let mut weights: Vec<f64> = logits.iter().map(|&x| (f64::from(x) - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    ids.iter().for_each(|&id| weights[id] = 0.0);
    let rest: f64 = weights.iter().sum();
    let log_total = total.ln();
    let listed: f64 = ids
        .iter()
        .zip(lp)
        .map(|(&id, &p)| p.exp() * (p - (f64::from(logits[id]) - max - log_total)))
        .sum();
    (listed + tail.exp() * (tail - (rest.ln() - log_total)), best == ids[0])
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (windows, reference) = (lines(&args.windows)?, lines(&args.reference)?);
    let mut engine = Engine::load(&GgufFiles::open(&args.model)?, None, Some(CONTEXT))?;
    let (mut reference, mut row) = (reference.iter(), vec![0.0; VOCAB]);
    let (mut sum, mut same, mut count) = (0.0, 0, 0);
    for window in &windows {
        let w = number(field(window, "w")?)?;
        let tokens: Vec<i32> = numbers(window, "ids")?.into_iter().map(|id| id as i32).collect();
        let mut session = engine.new_session()?;
        let logits = engine.prefill_rows(&mut session, &tokens)?;
        let (mut window_sum, positions) = (0.0, numbers(window, "positions")?);
        for &position in &positions {
            let want = reference.next().ok_or("the reference ends early")?;
            if number(field(want, "w")?)? != w || number(field(want, "pos")?)? != position {
                return Err("the reference is of other windows".into());
            }
            // The row before a position predicts its token.
            let at = (position as usize - 1) * VOCAB;
            engine.stream().download(logits.slice(at..at + VOCAB), &mut row)?;
            let ids: Vec<usize> = numbers(want, "ids")?.into_iter().map(|id| id as usize).collect();
            let tail = number(field(want, "tail")?)?;
            let (kl, agrees) = divergence(&row, &ids, &numbers(want, "lp")?, tail);
            if !kl.is_finite() {
                return Err(format!("window {w}, position {position}: invalid logits").into());
            }
            window_sum += kl;
            same += usize::from(agrees);
        }
        println!("{{\"window\":{w},\"kl\":{:.6}}}", window_sum / positions.len() as f64);
        sum += window_sum;
        count += positions.len();
    }
    if count == 0 || reference.next().is_some() {
        return Err("the windows do not cover the reference".into());
    }
    let n = count as f64;
    println!("{{\"positions\":{count},\"kl\":{:.6},\"top1\":{:.5}}}", sum / n, same as f64 / n);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::divergence;

    #[test]
    fn is_zero_for_the_same_distribution_and_positive_otherwise() {
        // Softmax 1/2, 1/4, 1/8, 1/8; the last two are the tail.
        let logits = [0.5_f32, 0.25, 0.125, 0.125].map(f32::ln);
        let lp = [0.5_f64.ln(), 0.25_f64.ln()];
        let (kl, same) = divergence(&logits, &[0, 1], &lp, 0.25_f64.ln());
        assert!(kl.abs() < 1e-6 && same);
        let (kl, same) = divergence(&[0.0; 4], &[1, 0], &lp, 0.25_f64.ln());
        // 1/2 ln 2 + 1/4 ln 1 + 1/4 ln (1/2)
        assert!((kl - 0.25 * 2.0_f64.ln()).abs() < 1e-9 && !same);
    }
}
