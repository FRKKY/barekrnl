use crate::spec::philox4x32_10;
use crate::spec::u32_to_uniform01;
use barekrnl_core::cpu_oracle::softmax_f32;
use barekrnl_core::traits::GrammarMask;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub logit_bias: HashMap<u32, f32>,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            logit_bias: HashMap::new(),
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SampleOutput {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

fn prepare_masked_logits(
    raw_logits: &[f32],
    history_tokens: &[u32],
    params: &SamplingParams,
    grammar: Option<&GrammarMask>,
) -> Vec<f32> {
    let vocab = raw_logits.len();
    let mut logits = raw_logits.to_vec();

    // 1. logit_bias
    for (&tok, &bias) in &params.logit_bias {
        if (tok as usize) < vocab {
            logits[tok as usize] += bias;
        }
    }

    // 2. repetition, frequency, presence penalties
    if (params.repetition_penalty - 1.0).abs() > 1e-6
        || params.frequency_penalty.abs() > 1e-6
        || params.presence_penalty.abs() > 1e-6
    {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in history_tokens {
            *counts.entry(t).or_insert(0) += 1;
        }
        for (tok, cnt) in counts {
            let idx = tok as usize;
            if idx < vocab {
                if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                    if logits[idx] > 0.0 {
                        logits[idx] /= params.repetition_penalty;
                    } else {
                        logits[idx] *= params.repetition_penalty;
                    }
                }
                logits[idx] -= params.frequency_penalty * (cnt as f32) + params.presence_penalty;
            }
        }
    }

    // Grammar bitmask pre-filter (applied before final selection; keeps banned tokens at -inf)
    if let Some(g) = grammar {
        for (i, l) in logits.iter_mut().enumerate() {
            if !g.is_allowed(i) {
                *l = f32::NEG_INFINITY;
            }
        }
    }

    logits
}

fn filtered_temperature_probs(logits: &[f32], params: &SamplingParams) -> Vec<(usize, f32)> {
    let inv_t = 1.0f32 / params.temperature.max(1e-6);
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l.is_finite() {
            let scaled = l * inv_t;
            if scaled > max_l {
                max_l = scaled;
            }
        }
    }
    if !max_l.is_finite() {
        return Vec::new();
    }
    // Prune logits > 14 nats below max (~8e-7 relative weight) before partial selection.
    let cutoff = max_l - 14.0;
    let mut cand: Vec<(usize, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(i, l)| {
            if !l.is_finite() {
                return None;
            }
            let scaled = l * inv_t;
            (scaled >= cutoff).then_some((i, scaled))
        })
        .collect();
    if cand.is_empty() {
        return Vec::new();
    }

    // Linear-time top-k partition before sorting so typical top_p/min_p runs never sort 200K+ tail entries.
    if params.top_k > 0 && cand.len() > params.top_k {
        let k = params.top_k;
        cand.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        cand.truncate(k);
    } else if params.top_k == 0 && (params.top_p < 1.0 || params.min_p > 0.0) && cand.len() > 256 {
        cand.select_nth_unstable_by(255, |a, b| b.1.total_cmp(&a.1));
        cand.truncate(256);
    }
    cand.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut probs: Vec<(usize, f32)> = cand
        .iter()
        .map(|&(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum_all: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-30);
    for x in &mut probs {
        x.1 /= sum_all;
    }

    // 5. top_p (nucleus)
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    // 6. min_p
    if params.min_p > 0.0 && !probs.is_empty() {
        let thresh = probs[0].1 * params.min_p;
        probs.retain(|&(_, p)| p >= thresh);
        if probs.is_empty() {
            probs.push((cand[0].0, 1.0));
        }
    }

    let sum_f: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-30);
    for x in &mut probs {
        x.1 /= sum_f;
    }
    probs
}

/// Compute the sparse canonical sampling distribution over surviving candidate tokens (`<= 256`
/// non-zero entries) using the exact same rules as `canonical_probs` without allocating `vocab`.
pub fn canonical_probs_sparse(
    raw_logits: &[f32],
    history_tokens: &[u32],
    params: &SamplingParams,
    grammar: Option<&GrammarMask>,
) -> Vec<(u32, f32)> {
    let vocab = raw_logits.len();
    if vocab == 0 {
        return Vec::new();
    }
    let logits = prepare_masked_logits(raw_logits, history_tokens, params, grammar);
    if params.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return vec![(best_i as u32, 1.0)];
    }
    let probs = filtered_temperature_probs(&logits, params);
    if probs.is_empty() {
        return vec![(0, 1.0)];
    }
    probs.into_iter().map(|(i, p)| (i as u32, p)).collect()
}

/// Draw a token ID from a sparse `[(token_id, prob)]` distribution via counter-based Philox PRNG.
pub fn sample_from_sparse_probs(
    probs: &[(u32, f32)],
    seed: u64,
    step_counter: u64,
    substep: u32,
) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let total: f32 = probs
        .iter()
        .map(|&(_, p)| p)
        .filter(|&p| p > 0.0 && p.is_finite())
        .sum();
    if total <= 0.0 {
        return probs[0].0;
    }
    let rng = philox4x32_10(
        [step_counter as u32, substep, 0x51A7_E001, 0],
        [seed as u32, (seed >> 32) as u32],
    );
    let u = u32_to_uniform01(rng[0]) * total;
    let mut cdf = 0.0f32;
    let mut last_nz = probs[0].0;
    for &(tok, p) in probs {
        if p > 0.0 && p.is_finite() {
            last_nz = tok;
            cdf += p;
            if u <= cdf {
                return tok;
            }
        }
    }
    last_nz
}

/// Compute the full canonical sampling probability vector over `[0..vocab]` using the exact same
/// logit bias, penalty, grammar mask, temperature, `top_k`, `top_p`, and `min_p` rules as `canonical_sample`.
pub fn canonical_probs(
    raw_logits: &[f32],
    history_tokens: &[u32],
    params: &SamplingParams,
    grammar: Option<&GrammarMask>,
) -> Vec<f32> {
    let vocab = raw_logits.len();
    let mut out = vec![0.0f32; vocab];
    if vocab == 0 {
        return out;
    }
    let logits = prepare_masked_logits(raw_logits, history_tokens, params, grammar);
    if params.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        out[best_i] = 1.0;
        return out;
    }
    let probs = filtered_temperature_probs(&logits, params);
    if probs.is_empty() {
        out[0] = 1.0;
        return out;
    }
    for (i, p) in probs {
        out[i] = p;
    }
    out
}

/// Draw a token index from a dense probability vector `[0..vocab]` via counter-based Philox PRNG.
pub fn sample_from_probs(probs: &[f32], seed: u64, step_counter: u64, substep: u32) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let total: f32 = probs.iter().copied().filter(|&p| p > 0.0 && p.is_finite()).sum();
    if total <= 0.0 {
        return 0;
    }
    let rng = philox4x32_10(
        [step_counter as u32, substep, 0x51A7_E001, 0],
        [seed as u32, (seed >> 32) as u32],
    );
    let u = u32_to_uniform01(rng[0]) * total;
    let mut cdf = 0.0f32;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 && p.is_finite() {
            last_nz = i;
            cdf += p;
            if u <= cdf {
                return i as u32;
            }
        }
    }
    last_nz as u32
}

/// Canonical sampler strictly enforcing order:
/// logit_bias -> rep/freq/pres penalties -> temperature -> top_k -> top_p -> min_p -> grammar mask -> Philox sample.
pub fn canonical_sample(
    raw_logits: &[f32],
    history_tokens: &[u32],
    params: &SamplingParams,
    grammar: Option<&GrammarMask>,
    step_counter: u64,
    top_logprobs_n: usize,
) -> SampleOutput {
    let logits = prepare_masked_logits(raw_logits, history_tokens, params, grammar);

    let chosen_tok = if params.temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    } else {
        let probs = filtered_temperature_probs(&logits, params);
        if probs.is_empty() {
            return SampleOutput {
                token_id: 0,
                logprob: -100.0,
                top_logprobs: Vec::new(),
            };
        }

        // Renormalize & sample via counter-based Philox PRNG
        let sum_f: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-30);
        let rng = philox4x32_10(
            [step_counter as u32, history_tokens.len() as u32, 0, 0],
            [params.seed as u32, (params.seed >> 32) as u32],
        );
        let u = u32_to_uniform01(rng[0]) * sum_f;
        let mut cdf = 0.0f32;
        let mut sel = probs.last().unwrap().0 as u32;
        for &(i, p) in &probs {
            cdf += p;
            if u <= cdf {
                sel = i as u32;
                break;
            }
        }
        sel
    };

    let (chosen_lp, top_logprobs) = if top_logprobs_n > 0 {
        let base_probs = softmax_f32(&logits);
        let lp = base_probs
            .get(chosen_tok as usize)
            .copied()
            .unwrap_or(1e-30)
            .max(1e-30)
            .ln();
        let mut top: Vec<(u32, f32)> = base_probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, p.max(1e-30).ln()))
            .collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(top_logprobs_n);
        (lp, top)
    } else {
        let chosen_l = logits
            .get(chosen_tok as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
        let lp = if !chosen_l.is_finite() {
            -100.0
        } else {
            let mut max_l = f32::NEG_INFINITY;
            for &v in &logits {
                if v.is_finite() && v > max_l {
                    max_l = v;
                }
            }
            let cutoff = max_l - 20.0;
            let mut sum_e = 0.0f32;
            for &v in &logits {
                if v.is_finite() && v >= cutoff {
                    sum_e += (v - max_l).exp();
                }
            }
            (chosen_l - max_l - sum_e.max(1e-30).ln()).max(-100.0)
        };
        (lp, Vec::new())
    };

    SampleOutput {
        token_id: chosen_tok,
        logprob: chosen_lp,
        top_logprobs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_probs_respects_grammar_and_leviathan_preserves_target_distribution() {
        let vocab = 64usize;
        let mut target_logits = vec![-6.0f32; vocab];
        target_logits[1] = 2.4;
        target_logits[3] = 1.9;
        target_logits[7] = 1.2;
        target_logits[9] = 0.7;
        target_logits[12] = 0.2;

        let mut draft_logits = vec![-6.0f32; vocab];
        draft_logits[1] = 1.6;
        draft_logits[3] = 2.2;
        draft_logits[7] = 0.8;
        draft_logits[9] = 1.1;
        draft_logits[12] = 0.5;

        let params = SamplingParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            ..Default::default()
        };

        // Test grammar masking (ban token 1 and token 7).
        let mut bitset = vec![0xFFFF_FFFFu32; vocab.div_ceil(32)];
        bitset[0] &= !((1u32 << 1) | (1u32 << 7));
        let mask = GrammarMask {
            allowed_bitset: bitset,
            vocab_size: vocab,
        };
        let masked_p = canonical_probs(&target_logits, &[], &params, Some(&mask));
        let masked_sum: f32 = masked_p.iter().sum();
        assert!((masked_sum - 1.0).abs() < 1e-5, "masked sum={masked_sum}");
        assert_eq!(masked_p[1], 0.0);
        assert_eq!(masked_p[7], 0.0);
        assert!(masked_p[3] > 0.4);

        // Verify unmasked Leviathan rejection sampling preserves exact target distribution.
        let p = canonical_probs(&target_logits, &[], &params, None);
        let q = canonical_probs(&draft_logits, &[], &params, None);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let mut residual: Vec<f32> = p.iter().zip(q.iter()).map(|(&pv, &qv)| (pv - qv).max(0.0)).collect();
        let r_sum: f32 = residual.iter().sum();
        if r_sum > 1e-12 {
            for r in &mut residual {
                *r /= r_sum;
            }
        }

        let n_draws = 20_000usize;
        let mut counts = vec![0usize; vocab];
        for step in 0..n_draws {
            let d = sample_from_probs(&q, 12345, step as u64, 0) as usize;
            let rng = philox4x32_10([step as u32, 0xCAFE_0001, 0, 0], [12345, 0]);
            let u = u32_to_uniform01(rng[0]);
            let tok = if u <= (p[d] / q[d].max(1e-12)).min(1.0) && p[d] > 0.0 {
                d
            } else if r_sum > 1e-12 {
                sample_from_probs(&residual, 12345, step as u64, 1) as usize
            } else {
                sample_from_probs(&p, 12345, step as u64, 1) as usize
            };
            counts[tok] += 1;
        }
        let l1: f32 = (0..vocab)
            .map(|i| ((counts[i] as f32) / (n_draws as f32) - p[i]).abs())
            .sum();
        assert!(l1 < 0.03, "Leviathan L1 divergence too large: {l1}");

        // Verify canonical_probs_sparse matches dense canonical_probs to < 1e-6 and sums to 1.0.
        let sp = canonical_probs_sparse(&target_logits, &[], &params, Some(&mask));
        let sp_sum: f32 = sp.iter().map(|&(_, pr)| pr).sum();
        assert!((sp_sum - 1.0).abs() < 1e-6, "sparse sum={sp_sum}");
        let mut max_diff = 0.0f32;
        for i in 0..vocab {
            let sp_v = sp.iter().find(|&&(t, _)| t as usize == i).map_or(0.0, |&(_, pr)| pr);
            max_diff = max_diff.max((masked_p[i] - sp_v).abs());
        }
        assert!(max_diff < 1e-6, "sparse vs dense max_diff={max_diff}");
    }
}
