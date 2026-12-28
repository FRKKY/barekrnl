//! How far an engine's next-token distributions are from the original
//! model's, on the public windows and reference rows of
//! JohannesBertens/strix-benchmarks: the mean KL divergence in nats over the
//! reference's 200 likeliest tokens and one bucket for the rest, its
//! `top200_tail_kl`.

pub mod client;

use std::path::Path;

use serde_json::Value;

pub type Result<T> = std::result::Result<T, String>;

/// The reference distribution of the token at `position`.
struct Row {
    position: usize,
    /// Likeliest first, with their log probabilities.
    ids: Vec<usize>,
    lp: Vec<f64>,
    /// The log probability of all other tokens together.
    tail: f64,
}

pub struct Window {
    pub tokens: Vec<u32>,
    rows: Vec<Row>,
}

impl Window {
    /// The positions to predict, ascending; none is the first.
    pub fn positions(&self) -> impl Iterator<Item = usize> {
        self.rows.iter().map(|row| row.position)
    }
}

fn lines(path: &Path) -> Result<Vec<Value>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let line = |l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", path.display()));
    text.lines().map(line).collect()
}

fn list<T>(v: &Value, key: &str, item: impl Fn(&Value) -> Option<T>) -> Result<Vec<T>> {
    let items = v[key].as_array().and_then(|items| items.iter().map(item).collect());
    items.ok_or_else(|| format!("no valid {key}"))
}

fn index(v: &Value) -> Option<usize> {
    v.as_u64().and_then(|n| usize::try_from(n).ok())
}

fn row(v: &Value) -> Result<Row> {
    let position = index(&v["pos"]).or_else(|| index(&v["position"])).ok_or("no position")?;
    let (ids, mut lp) = (list(v, "ids", index)?, list(v, "lp", Value::as_f64)?);
    // The tail has a field of its own or follows the listed tokens.
    let tail = match v["tail"].as_f64() {
        Some(tail) => Some(tail),
        None if lp.len() == ids.len() + 1 => lp.pop(),
        None => None,
    };
    let tail = tail.ok_or("no tail")?;
    if ids.is_empty() || ids.len() != lp.len() {
        return Err("tokens and log probabilities differ in number".into());
    }
    Ok(Row { position, ids, lp, tail })
}

/// Reads `quality-v2.jsonl` and the unpacked `top200.jsonl`.
pub fn windows(windows: &Path, reference: &Path) -> Result<Vec<Window>> {
    let mut reference = lines(reference)?.into_iter();
    let mut out = Vec::new();
    for v in lines(windows)? {
        let tokens = list(&v, "ids", |id| id.as_u64().and_then(|id| u32::try_from(id).ok()))?;
        let mut rows: Vec<Row> = Vec::new();
        for position in list(&v, "positions", index)? {
            let want = reference.next().ok_or("the reference ends early")?;
            let row = row(&want)?;
            let after = rows.last().map_or(0, |last| last.position);
            if want["w"] != v["w"] || row.position != position {
                return Err("the reference is of other windows".into());
            }
            if position <= after || position >= tokens.len() {
                return Err(format!("position {position} is out of order or range"));
            }
            rows.push(row);
        }
        out.push(Window { tokens, rows });
    }
    if out.is_empty() || reference.next().is_some() {
        return Err("the windows do not cover the reference".into());
    }
    Ok(out)
}

/// The divergence of the softmax of `logits` from the reference, and whether
/// both find the same token likeliest.
fn divergence(logits: &[f32], want: &Row) -> Result<(f64, bool)> {
    if want.ids.iter().any(|&id| id >= logits.len()) {
        return Err("the reference has a token outside the vocabulary".into());
    }
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    let max = f64::from(logits[best]);
    let mut weights: Vec<f64> = logits.iter().map(|&x| (f64::from(x) - max).exp()).collect();
    let log_total = weights.iter().sum::<f64>().ln();
    want.ids.iter().for_each(|&id| weights[id] = 0.0);
    let rest: f64 = weights.iter().sum();
    let listed: f64 = want
        .ids
        .iter()
        .zip(&want.lp)
        .map(|(&id, &p)| p.exp() * (p - (f64::from(logits[id]) - max - log_total)))
        .sum();
    let kl = listed + want.tail.exp() * (want.tail - (rest.ln() - log_total));
    if kl.is_finite() { Ok((kl, best == want.ids[0])) } else { Err("invalid logits".into()) }
}

/// Prints each window's divergence and the mean as JSON lines. `run` gives
/// its second argument the logits that predict each of the window's
/// positions, in order: those after the token before it.
pub fn score(
    windows: &[Window],
    mut run: impl FnMut(&Window, &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()>,
) -> Result<()> {
    let (mut sum, mut same, mut count) = (0.0, 0, 0);
    for (w, window) in windows.iter().enumerate() {
        let (mut rows, mut part) = (window.rows.iter(), 0.0);
        run(window, &mut |logits| {
            let want = rows.next().ok_or("more logits than positions")?;
            let (kl, agrees) = divergence(logits, want)
                .map_err(|e| format!("window {w}, position {}: {e}", want.position))?;
            part += kl;
            same += usize::from(agrees);
            Ok(())
        })?;
        if rows.next().is_some() {
            return Err(format!("window {w}: fewer logits than positions"));
        }
        println!("{{\"window\":{w},\"kl\":{:.6}}}", part / window.rows.len() as f64);
        sum += part;
        count += window.rows.len();
    }
    let n = count as f64;
    println!("{{\"positions\":{count},\"kl\":{:.6},\"top1\":{:.5}}}", sum / n, same as f64 / n);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn is_zero_for_the_same_distribution_and_positive_otherwise() {
        // Softmax 1/2, 1/4, 1/8, 1/8; the last two are the tail.
        let logits = [0.5_f32, 0.25, 0.125, 0.125].map(f32::ln);
        let lp = vec![0.5_f64.ln(), 0.25_f64.ln()];
        let mut want = Row { position: 1, ids: vec![0, 1], lp, tail: 0.25_f64.ln() };
        let (kl, same) = divergence(&logits, &want).unwrap();
        assert!(kl.abs() < 1e-6 && same);
        want.ids = vec![1, 0];
        let (kl, same) = divergence(&[0.0; 4], &want).unwrap();
        // 1/2 ln 2 + 1/4 ln 1 + 1/4 ln (1/2)
        assert!((kl - 0.25 * 2.0_f64.ln()).abs() < 1e-9 && !same);
        assert!(divergence(&[f32::NAN; 4], &want).is_err());
        assert!(divergence(&[0.0], &want).is_err());
    }

    #[test]
    fn reads_both_ways_the_tail_is_written() {
        let a = row(&json!({ "pos": 3, "ids": [5], "lp": [-0.5], "tail": -1.0 })).unwrap();
        let b = row(&json!({ "position": 3, "ids": [5], "lp": [-0.5, -1.0] })).unwrap();
        assert_eq!((a.position, a.tail, a.lp), (b.position, b.tail, b.lp));
        assert!(row(&json!({ "pos": 3, "ids": [5], "lp": [-0.5] })).is_err());
    }

    #[test]
    fn every_position_needs_its_logits() {
        let row = || Row { position: 1, ids: vec![0], lp: vec![0.5_f64.ln()], tail: 0.5_f64.ln() };
        let windows = [Window { tokens: vec![7, 8], rows: vec![row()] }];
        let times =
            |n: usize| score(&windows, |_, give| (0..n).try_for_each(|_| give(&[0.0, 0.0])));
        assert!(times(0).is_err() && times(1).is_ok() && times(2).is_err());
    }
}
