pub mod drafters;
pub mod ssd_l3;

pub use ssd_l3::SsdL3Drafter;

use barekrnl_core::cpu_oracle::softmax_f32;
use barekrnl_core::traits::{AcceptedPath, DraftProposal, GrammarMask, ProposalKind};
use std::collections::HashMap;

/// Counter-based Philox-4x32-10 PRNG matching kernels/hip/verify_sample.hip bit-for-bit.
#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for _ in 0..10 {
        let p0 = M0 * (ctr[0] as u64);
        let p1 = M1 * (ctr[2] as u64);
        ctr = [
            ((p1 >> 32) as u32) ^ ctr[1] ^ key[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

#[inline]
pub fn u32_to_uniform01(x: u32) -> f32 {
    ((x >> 8) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Per-batch-size-tier EMA Adaptive Speculative Controller (harvested from SGLang Spec V2 pattern).
/// Prevents speculation slowdowns on high-entropy generations or compute-bound batch sizes.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecController {
    pub ema_alpha: f32,
    pub min_draft_len: usize,
    pub max_draft_len: usize,
    tier_ema_accept: HashMap<usize, f32>,
}

impl AdaptiveSpecController {
    pub fn new(max_draft_len: usize) -> Self {
        Self {
            ema_alpha: 0.2,
            min_draft_len: 1,
            max_draft_len: max_draft_len.max(1),
            tier_ema_accept: HashMap::new(),
        }
    }

    #[inline]
    fn batch_tier(batch_size: usize) -> usize {
        match batch_size {
            0..=1 => 1,
            2..=4 => 4,
            5..=8 => 8,
            _ => 16,
        }
    }

    pub fn observe(&mut self, batch_size: usize, accepted_drafts: usize, proposed: usize) {
        if proposed == 0 {
            return;
        }
        let rate = (accepted_drafts as f32) / (proposed as f32);
        let tier = Self::batch_tier(batch_size);
        let entry = self.tier_ema_accept.entry(tier).or_insert(0.5);
        *entry = self.ema_alpha * rate + (1.0 - self.ema_alpha) * (*entry);
    }

    /// Returns 0 to bypass speculation when batch is high & acceptance is low.
    pub fn recommended_draft_len(&self, batch_size: usize) -> usize {
        let tier = Self::batch_tier(batch_size);
        let ema = self.tier_ema_accept.get(&tier).copied().unwrap_or(0.6);
        if tier >= 16 && ema < 0.35 {
            return 0;
        }
        if ema < 0.15 {
            return 0;
        }
        let scaled = ((ema * (self.max_draft_len as f32) * 1.4).round() as usize)
            .clamp(self.min_draft_len, self.max_draft_len);
        if tier >= 8 {
            scaled.min(4)
        } else {
            scaled
        }
    }
}

fn sample_from_probs(probs: &[f32], u: f32) -> u32 {
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u <= cdf {
            return i as u32;
        }
    }
    probs.len().saturating_sub(1) as u32
}

fn argmax_masked(logits: &[f32], grammar: Option<&GrammarMask>) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if let Some(g) = grammar
            && !g.is_allowed(i)
        {
            continue;
        }
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn masked_probs(logits: &[f32], temp: f32, grammar: Option<&GrammarMask>) -> Vec<f32> {
    let inv_t = 1.0f32 / temp.max(1e-6);
    let mut scaled = Vec::with_capacity(logits.len());
    for (i, &v) in logits.iter().enumerate() {
        if let Some(g) = grammar
            && !g.is_allowed(i)
        {
            scaled.push(f32::NEG_INFINITY);
            continue;
        }
        scaled.push(v * inv_t);
    }
    softmax_f32(&scaled)
}

/// Lossless Leviathan verification & sampling for BOTH linear blocks AND sparse trees (`temp >= 0`).
pub fn leviathan_verify_proposal(
    proposal: &DraftProposal,
    target_logits_rows: &[Vec<f32>], // for linear: K+1 rows; for tree: nodes + 1 bonus row
    temperature: f32,
    seed: u64,
    step_counter: u64,
    grammar: Option<&GrammarMask>,
) -> Result<AcceptedPath, String> {
    let k = proposal.tokens.len();
    if target_logits_rows.len() <= k {
        return Err(format!(
            "target_logits_rows ({}) must be > draft tokens ({k})",
            target_logits_rows.len()
        ));
    }

    // Build candidate path order: for linear it's 0..k; for SparseTree traverse greedy/best child chains
    let mut path_indices = Vec::new();
    if proposal.kind == ProposalKind::SparseTree && proposal.parent_idx.len() == k {
        let mut cur_parent: i32 = -1;
        loop {
            let mut next_node = None;
            for (i, &p) in proposal.parent_idx.iter().enumerate() {
                if p == cur_parent {
                    next_node = Some(i);
                    break;
                }
            }
            let Some(ni) = next_node else { break };
            path_indices.push(ni);
            cur_parent = ni as i32;
        }
    } else {
        path_indices.extend(0..k);
    }

    let vocab = target_logits_rows[0].len();
    let key = [seed as u32, (seed >> 32) as u32];
    let mut accepted_tokens = Vec::new();
    let mut accepted_nodes = Vec::new();

    for (step_i, &node_idx) in path_indices.iter().enumerate() {
        let d_tok = proposal.tokens[node_idx];
        let row = &target_logits_rows[node_idx];
        if temperature <= 0.0 {
            let t_tok = argmax_masked(row, grammar);
            if t_tok == d_tok {
                accepted_tokens.push(d_tok);
                accepted_nodes.push(node_idx);
            } else {
                return Ok(AcceptedPath {
                    accepted_tokens,
                    accepted_node_indices: accepted_nodes,
                    bonus_token: t_tok,
                    rejected_at: Some(step_i),
                });
            }
        } else {
            let p_probs = masked_probs(row, temperature, grammar);
            let q_slice = if proposal.draft_probs.len() == k * vocab {
                Some(&proposal.draft_probs[node_idx * vocab..(node_idx + 1) * vocab])
            } else {
                None
            };
            let p_d = p_probs[d_tok as usize];
            let q_d = q_slice
                .map(|q| q[d_tok as usize])
                .or_else(|| proposal.draft_probs.get(node_idx).copied())
                .unwrap_or(1.0 / (vocab.max(1) as f32))
                .max(1e-12);

            let rng = philox4x32_10([step_counter as u32, step_i as u32, 0, 0], key);
            let u = u32_to_uniform01(rng[0]);
            if u <= (p_d / q_d).min(1.0) {
                accepted_tokens.push(d_tok);
                accepted_nodes.push(node_idx);
            } else {
                // Exact Leviathan residual resampling: norm(max(0, p - q))
                let bonus = if let Some(q) = q_slice {
                    let mut residual: Vec<f32> = p_probs
                        .iter()
                        .zip(q.iter())
                        .map(|(&p, &qv)| (p - qv).max(0.0))
                        .collect();
                    let sum: f32 = residual.iter().sum();
                    if sum > 1e-12 {
                        let inv = 1.0 / sum;
                        for r in &mut residual {
                            *r *= inv;
                        }
                        sample_from_probs(&residual, u32_to_uniform01(rng[1]))
                    } else {
                        sample_from_probs(&p_probs, u32_to_uniform01(rng[1]))
                    }
                } else {
                    sample_from_probs(&p_probs, u32_to_uniform01(rng[1]))
                };
                return Ok(AcceptedPath {
                    accepted_tokens,
                    accepted_node_indices: accepted_nodes,
                    bonus_token: bonus,
                    rejected_at: Some(step_i),
                });
            }
        }
    }

    // All drafted tokens along the chosen path accepted -> emit bonus token from final target logits
    let bonus_row = &target_logits_rows[path_indices.len().min(target_logits_rows.len() - 1)];
    let bonus = if temperature <= 0.0 {
        argmax_masked(bonus_row, grammar)
    } else {
        let p_probs = masked_probs(bonus_row, temperature, grammar);
        let rng = philox4x32_10([step_counter as u32, k as u32, 0, 0], key);
        sample_from_probs(&p_probs, u32_to_uniform01(rng[0]))
    };
    Ok(AcceptedPath {
        accepted_tokens,
        accepted_node_indices: accepted_nodes,
        bonus_token: bonus,
        rejected_at: None,
    })
}
