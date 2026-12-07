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

    // Compute exact logprobs on post-penalty / post-mask distribution for logprobs reporting
    let base_probs = softmax_f32(&logits);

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
        // 3. temperature
        let inv_t = 1.0f32 / params.temperature;
        for l in &mut logits {
            if l.is_finite() {
                *l *= inv_t;
            }
        }

        // Sort candidates descending for top_k, top_p, min_p
        let mut cand: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, l)| l.is_finite())
            .collect();
        if cand.is_empty() {
            return SampleOutput {
                token_id: 0,
                logprob: -100.0,
                top_logprobs: Vec::new(),
            };
        }
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));

        // 4. top_k
        if params.top_k > 0 && cand.len() > params.top_k {
            cand.truncate(params.top_k);
        }

        let max_l = cand[0].1;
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
        if params.min_p > 0.0 {
            let thresh = probs[0].1 * params.min_p;
            probs.retain(|&(_, p)| p >= thresh);
            if probs.is_empty() {
                probs.push((cand[0].0, 1.0));
            }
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

    let chosen_lp = base_probs
        .get(chosen_tok as usize)
        .copied()
        .unwrap_or(1e-30)
        .max(1e-30)
        .ln();

    let top_logprobs = if top_logprobs_n > 0 {
        let mut top: Vec<(u32, f32)> = base_probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, p.max(1e-30).ln()))
            .collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(top_logprobs_n);
        top
    } else {
        Vec::new()
    };

    SampleOutput {
        token_id: chosen_tok,
        logprob: chosen_lp,
        top_logprobs,
    }
}
