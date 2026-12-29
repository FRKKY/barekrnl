//! The DFlash2 drafter's shape, and the drafts its candidates hold.

use serde_json::Value;

use crate::Result;
use crate::config::{Config, GROUP, count, expect, field, real};

/// Rows of a block: the token that comes next and its drafts.
pub const BLOCK: usize = 16;
pub const DRAFTS: usize = BLOCK - 1;
/// Candidates of each draft.
pub const CANDIDATES: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub struct DraftConfig {
    pub layers: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub window: usize,
    pub rms_eps: f32,
    pub rope_base: f64,
    /// Stands for a token not drafted yet.
    pub mask: u32,
    /// Of the candidate selector.
    pub rank: usize,
    /// Layers of the language model whose outputs it reads, ascending.
    pub taps: Vec<usize>,
}

impl DraftConfig {
    /// Parses the `config.json` of a drafter for `target`.
    pub fn parse(text: &str, target: &Config) -> Result<Self> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        let quant = field(&root, "quantization_config")?;
        expect(quant, "quant_method", "fractional_q4")?;
        expect(quant, "format", "packed")?;
        expect(quant, "bits", 4)?;
        expect(quant, "group_size", GROUP)?;
        expect(&root, "hidden_act", "silu")?;
        expect(&root, "attention_bias", false)?;
        expect(&root, "hidden_size", target.hidden)?;
        expect(&root, "vocab_size", target.vocab)?;
        expect(&root, "head_dim", target.head_dim)?;
        expect(&root, "num_target_layers", target.layers.len())?;
        let d = field(&root, "dflash_config")?;
        expect(d, "block_size", BLOCK)?;
        expect(d, "conv_kernel_size", 2)?;
        expect(d, "conv_group_size", 16)?;
        expect(d, "selector_top_k", CANDIDATES)?;
        let layers = count(&root, "num_hidden_layers")?;
        expect(&root, "layer_types", vec!["sliding_attention"; layers])?;
        let rope = field(&root, "rope_parameters")?;
        expect(rope, "rope_type", "default")?;
        let taps = field(d, "target_layer_ids")?.as_array().and_then(|ids| {
            ids.iter().map(|id| id.as_u64().and_then(|id| usize::try_from(id).ok())).collect()
        });
        let taps: Vec<usize> =
            taps.ok_or("config.json: target_layer_ids is not a list of layers")?;
        let c = Self {
            layers,
            ffn: count(&root, "intermediate_size")?,
            heads: count(&root, "num_attention_heads")?,
            kv_heads: count(&root, "num_key_value_heads")?,
            window: count(&root, "sliding_window")?,
            rms_eps: real(&root, "rms_norm_eps")?,
            rope_base: f64::from(real(rope, "rope_theta")?),
            mask: count(d, "mask_token_id")? as u32,
            rank: count(d, "selector_rank")?,
            taps,
        };
        let ascending = c.taps.windows(2).all(|pair| pair[0] < pair[1]);
        let inside = c.taps.last().is_some_and(|&last| last < target.layers.len());
        if !ascending || !inside || c.mask as usize >= target.vocab {
            return Err("config.json: a tapped layer or the mask token is out of range".into());
        }
        if c.heads != 4 * c.kv_heads || !c.ffn.is_multiple_of(2 * GROUP) {
            return Err("config.json: the kernels do not support this drafter".into());
        }
        Ok(c)
    }
}

/// The greedy drafts of one block and the probability of each: from the best
/// candidate on, always the best one after the last (`WalkLattice`).
/// `candidates` is `[DRAFTS][CANDIDATES]`, `scores` has a row of them for
/// each candidate of the draft before. Ends where the scores are not finite.
pub fn walk(candidates: &[u32], scores: &[f32]) -> Vec<(u32, f32)> {
    let mut out = Vec::with_capacity(DRAFTS);
    let mut last = 0;
    let after = scores.chunks(CANDIDATES * CANDIDATES);
    for (candidates, scores) in candidates.chunks(CANDIDATES).zip(after) {
        let row = &scores[last * CANDIDATES..(last + 1) * CANDIDATES];
        let mut best = 0;
        for (i, &x) in row.iter().enumerate() {
            if x > row[best] {
                best = i;
            }
        }
        let total: f32 = row.iter().map(|x| (x - row[best]).exp()).sum();
        if !total.is_finite() {
            break;
        }
        out.push((candidates[best], 1.0 / total));
        last = best;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn target() -> Config {
        Config::parse(&crate::config::tests::sample().to_string()).unwrap()
    }

    fn sample() -> Value {
        json!({
            "hidden_act": "silu", "attention_bias": false, "hidden_size": 6656,
            "vocab_size": 202048, "head_dim": 128, "num_target_layers": 2,
            "num_hidden_layers": 1, "layer_types": ["sliding_attention"],
            "intermediate_size": 19968, "num_attention_heads": 32, "num_key_value_heads": 8,
            "sliding_window": 2048, "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "dflash_config": {
                "block_size": 16, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_top_k": 16, "selector_rank": 256, "mask_token_id": 201818,
                "target_layer_ids": [0, 1]
            },
            "quantization_config": {
                "quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256
            }
        })
    }

    #[test]
    fn reads_a_drafter_and_refuses_one_for_another_model() {
        let c = DraftConfig::parse(&sample().to_string(), &target()).unwrap();
        assert_eq!((c.taps, c.mask, c.rope_base), (vec![0, 1], 201_818, 500_000.0));
        for taps in [json!([1, 0]), json!([0, 2]), json!([])] {
            let mut v = sample();
            v["dflash_config"]["target_layer_ids"] = taps;
            assert!(DraftConfig::parse(&v.to_string(), &target()).is_err());
        }
        for (key, value) in [("hidden_size", 4096), ("num_target_layers", 3), ("head_dim", 64)] {
            let mut v = sample();
            v[key] = json!(value);
            assert!(DraftConfig::parse(&v.to_string(), &target()).is_err(), "{key}");
        }
    }

    #[test]
    fn each_draft_follows_the_one_before() {
        let candidates: Vec<u32> = (0..(DRAFTS * CANDIDATES) as u32).collect();
        let mut scores = vec![0.0; DRAFTS * CANDIDATES * CANDIDATES];
        // Candidate 3 is best first; after it, candidate 5.
        scores[3] = 50.0;
        scores[(CANDIDATES + 3) * CANDIDATES + 5] = 50.0;
        scores[(CANDIDATES + 4) * CANDIDATES + 6] = 90.0;
        let drafts = walk(&candidates, &scores);
        assert_eq!(drafts.len(), DRAFTS);
        assert_eq!((drafts[0].0, drafts[1].0), (3, 16 + 5));
        assert!(drafts[0].1 > 0.99 && (drafts[2].1 - 1.0 / 16.0).abs() < 1e-6);
        scores[(CANDIDATES + 3) * CANDIDATES] = f32::NAN;
        assert_eq!(walk(&candidates, &scores).len(), 1);
    }

    /// `BAREKRNL_TEST_GLIMMER_DRAFT=<directory>`, with `BAREKRNL_TEST_GLIMMER`.
    #[test]
    #[ignore = "needs BAREKRNL_TEST_GLIMMER and BAREKRNL_TEST_GLIMMER_DRAFT"]
    fn reads_the_released_drafter() {
        let read = |key: &str| {
            let dir = std::path::PathBuf::from(std::env::var_os(key).unwrap());
            std::fs::read_to_string(dir.join("config.json")).unwrap()
        };
        let target = Config::parse(&read("BAREKRNL_TEST_GLIMMER")).unwrap();
        let c = DraftConfig::parse(&read("BAREKRNL_TEST_GLIMMER_DRAFT"), &target).unwrap();
        assert_eq!((c.layers, c.taps), (5, vec![1, 13, 25, 37, 49]));
    }
}
