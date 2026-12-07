use barekrnl_core::cpu_oracle::{rms_norm_f32, softmax_f32};
use barekrnl_core::ir::NormKind;
use barekrnl_core::synthetic::{SyntheticKvState, SyntheticModel};
use barekrnl_core::traits::{
    AcceptedPath, DeviceHint, DraftProposal, Drafter, ExecCtx, GrammarMask, HiddenTapBuffer,
    HiddenTapSpec, ProposalKind,
};
use std::collections::HashMap;
use std::sync::Arc;

fn top_token_masked(logits: &[f32], grammar: Option<&GrammarMask>) -> (u32, Vec<f32>) {
    let probs = softmax_f32(logits);
    let mut best_i = 0usize;
    let mut best_p = -1.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if let Some(g) = grammar
            && !g.is_allowed(i)
        {
            continue;
        }
        if p > best_p {
            best_p = p;
            best_i = i;
        }
    }
    (best_i as u32, probs)
}

/// 1. N-gram prompt/history suffix lookup drafter (zero model weights, CpuHost).
pub struct NgramDrafter {
    pub n: usize,
    table: HashMap<Vec<u32>, Vec<u32>>,
}

impl NgramDrafter {
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(2),
            table: HashMap::new(),
        }
    }

    pub fn index_tokens(&mut self, tokens: &[u32], block_len: usize) {
        if tokens.len() <= self.n {
            return;
        }
        for i in 0..tokens.len().saturating_sub(self.n) {
            let key = tokens[i..i + self.n].to_vec();
            let end = (i + self.n + block_len).min(tokens.len());
            self.table.insert(key, tokens[i + self.n..end].to_vec());
        }
    }
}

impl Drafter for NgramDrafter {
    fn kind(&self) -> &str {
        "ngram"
    }
    fn tap_spec(&self) -> HiddenTapSpec {
        HiddenTapSpec::default()
    }
    fn preferred_device(&self) -> DeviceHint {
        DeviceHint::CpuHost
    }
    fn propose(
        &mut self,
        _ctx: &ExecCtx,
        prefix_tokens: &[u32],
        _taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String> {
        let anchor = *prefix_tokens.last().unwrap_or(&0);
        let mut tokens = Vec::new();
        if prefix_tokens.len() >= self.n {
            let key = &prefix_tokens[prefix_tokens.len() - self.n..];
            if let Some(cont) = self.table.get(key) {
                for &t in cont.iter().take(max_draft_len) {
                    if grammar.map(|g| g.is_allowed(t as usize)).unwrap_or(true) {
                        tokens.push(t);
                    }
                }
            }
        }
        if tokens.is_empty() && max_draft_len > 0 {
            tokens.push(anchor);
        }
        Ok(DraftProposal {
            kind: ProposalKind::CausalLinear,
            anchor_token: anchor,
            draft_probs: vec![1.0; tokens.len()],
            draft_logprobs: vec![0.0; tokens.len()],
            parent_idx: (0..tokens.len()).map(|i| i as i32 - 1).collect(),
            tokens,
        })
    }
    fn on_verify_result(
        &mut self,
        _ctx: &ExecCtx,
        accepted: &AcceptedPath,
        _taps: &HiddenTapBuffer,
    ) -> Result<(), String> {
        self.index_tokens(&accepted.accepted_tokens, 8);
        Ok(())
    }
}

/// 2. Standalone Small-Draft autoregressive drafter (e.g., Qwen3-0.6B).
pub struct SmallDraftDrafter {
    pub model: Arc<SyntheticModel>,
    pub state: SyntheticKvState,
    pub pos: usize,
}

impl SmallDraftDrafter {
    pub fn new(model: Arc<SyntheticModel>) -> Self {
        let state = model.new_state();
        Self { model, state, pos: 0 }
    }
}

impl Drafter for SmallDraftDrafter {
    fn kind(&self) -> &str {
        "small_draft"
    }
    fn tap_spec(&self) -> HiddenTapSpec {
        HiddenTapSpec::default()
    }
    fn preferred_device(&self) -> DeviceHint {
        DeviceHint::Auto
    }
    fn propose(
        &mut self,
        _ctx: &ExecCtx,
        prefix_tokens: &[u32],
        _taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String> {
        let anchor = *prefix_tokens.last().unwrap_or(&0);
        let ckpt = self.state.snapshot();
        let ckpt_pos = self.pos;

        let mut cur_tok = anchor;
        let mut tokens = Vec::with_capacity(max_draft_len);
        let mut probs_all = Vec::new();
        for _ in 0..max_draft_len {
            let (logits, _) = self.model.forward_token(cur_tok, self.pos, &mut self.state);
            self.pos += 1;
            let (next_tok, probs) = top_token_masked(&logits, grammar);
            probs_all.extend_from_slice(&probs);
            tokens.push(next_tok);
            cur_tok = next_tok;
        }
        // Rollback draft internal state cleanly to pre-proposal until verify confirms accepted len
        self.state.rollback_to(&ckpt, ckpt_pos);
        self.pos = ckpt_pos;

        Ok(DraftProposal {
            kind: ProposalKind::CausalLinear,
            anchor_token: anchor,
            parent_idx: (0..tokens.len()).map(|i| i as i32 - 1).collect(),
            draft_probs: probs_all,
            draft_logprobs: Vec::new(),
            tokens,
        })
    }
    fn on_verify_result(
        &mut self,
        _ctx: &ExecCtx,
        accepted: &AcceptedPath,
        _taps: &HiddenTapBuffer,
    ) -> Result<(), String> {
        for &tok in &accepted.accepted_tokens {
            let _ = self.model.forward_token(tok, self.pos, &mut self.state);
            self.pos += 1;
        }
        let _ = self.model.forward_token(accepted.bonus_token, self.pos, &mut self.state);
        self.pos += 1;
        Ok(())
    }
}

/// 3. Native MTP (Multi-Token Prediction) head drafter tapping last target hidden state.
pub struct MtpDrafter {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub head_weights: Vec<Vec<f32>>, // K projection heads [vocab, hidden]
}

impl MtpDrafter {
    pub fn new(hidden_dim: usize, vocab_size: usize, num_heads: usize) -> Self {
        let mut head_weights = Vec::with_capacity(num_heads);
        for h in 0..num_heads {
            let mut w = vec![0.0f32; vocab_size * hidden_dim];
            for (i, val) in w.iter_mut().enumerate() {
                *val = (((i + h * 17) % 13) as f32 - 6.0) * 0.02;
            }
            head_weights.push(w);
        }
        Self {
            hidden_dim,
            vocab_size,
            head_weights,
        }
    }
}

impl Drafter for MtpDrafter {
    fn kind(&self) -> &str {
        "mtp"
    }
    fn tap_spec(&self) -> HiddenTapSpec {
        HiddenTapSpec {
            layer_indices: vec![usize::MAX], // last layer sentinel
            norm_before_tap: true,
        }
    }
    fn preferred_device(&self) -> DeviceHint {
        DeviceHint::Auto
    }
    fn propose(
        &mut self,
        _ctx: &ExecCtx,
        prefix_tokens: &[u32],
        taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String> {
        let anchor = *prefix_tokens.last().unwrap_or(&0);
        let h_vec = taps
            .layers
            .values()
            .next()
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let k = max_draft_len.min(self.head_weights.len()).max(1);
        let mut tokens = Vec::with_capacity(k);
        let mut probs_all = Vec::with_capacity(k * self.vocab_size);

        for head in 0..k {
            let mut logits = vec![0.0f32; self.vocab_size];
            if h_vec.len() == self.hidden_dim {
                let w = &self.head_weights[head];
                for v in 0..self.vocab_size {
                    let row = &w[v * self.hidden_dim..(v + 1) * self.hidden_dim];
                    logits[v] = row.iter().zip(h_vec).map(|(a, b)| a * b).sum();
                }
            } else {
                logits[(anchor as usize + head + 1) % self.vocab_size] = 5.0;
            }
            let (tok, probs) = top_token_masked(&logits, grammar);
            tokens.push(tok);
            probs_all.extend_from_slice(&probs);
        }

        Ok(DraftProposal {
            kind: ProposalKind::CausalLinear,
            anchor_token: anchor,
            parent_idx: (0..tokens.len()).map(|i| i as i32 - 1).collect(),
            draft_probs: probs_all,
            draft_logprobs: Vec::new(),
            tokens,
        })
    }
    fn on_verify_result(
        &mut self,
        _ctx: &ExecCtx,
        _accepted: &AcceptedPath,
        _taps: &HiddenTapBuffer,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// 4 & 5. DFlash / DFlash2 non-causal block-diffusion drafter:
/// Fuses tapped target hidden states -> injects directly into draft K/V -> runs non-causal block pass
/// over [anchor, MASK, ..., MASK], with optional DFlash2 grouped dynamic conv + low-rank candidate selector.
pub struct DFlashDrafter {
    pub is_v2: bool,
    pub tap_layers: Vec<usize>,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub mask_embed: Vec<f32>,
    pub kv_inj_proj: Vec<f32>, // [hidden_dim, hidden_dim]
    pub lm_head: Vec<f32>,     // [vocab_size, hidden_dim]
}

impl DFlashDrafter {
    pub fn new(is_v2: bool, tap_layers: Vec<usize>, hidden_dim: usize, vocab_size: usize) -> Self {
        let mut kv_inj_proj = vec![0.0f32; hidden_dim * hidden_dim];
        for i in 0..hidden_dim {
            kv_inj_proj[i * hidden_dim + i] = 1.0;
        }
        let mut lm_head = vec![0.0f32; vocab_size * hidden_dim];
        for (i, v) in lm_head.iter_mut().enumerate() {
            *v = (((i * 19 + 3) % 11) as f32 - 5.0) * 0.03;
        }
        Self {
            is_v2,
            tap_layers,
            hidden_dim,
            vocab_size,
            mask_embed: vec![0.05; hidden_dim],
            kv_inj_proj,
            lm_head,
        }
    }
}

impl Drafter for DFlashDrafter {
    fn kind(&self) -> &str {
        if self.is_v2 { "dflash2" } else { "dflash" }
    }
    fn tap_spec(&self) -> HiddenTapSpec {
        HiddenTapSpec {
            layer_indices: self.tap_layers.clone(),
            norm_before_tap: true,
        }
    }
    fn preferred_device(&self) -> DeviceHint {
        DeviceHint::GpuWave32
    }
    fn propose(
        &mut self,
        _ctx: &ExecCtx,
        prefix_tokens: &[u32],
        taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String> {
        let anchor = *prefix_tokens.last().unwrap_or(&0);
        let k = max_draft_len.max(1);

        // 1. Fuse tapped target hidden states via mean + RMSNorm -> KV-injection context vector H_t
        let mut fused = vec![0.0f32; self.hidden_dim];
        let mut cnt = 0usize;
        for vec in taps.layers.values() {
            if vec.len() == self.hidden_dim {
                for i in 0..self.hidden_dim {
                    fused[i] += vec[i];
                }
                cnt += 1;
            }
        }
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            for v in &mut fused {
                *v *= inv;
            }
        }
        let mut norm_fused = vec![0.0f32; self.hidden_dim];
        let ones = vec![1.0f32; self.hidden_dim];
        rms_norm_f32(&fused, &ones, 1e-6, NormKind::RmsNorm, &mut norm_fused);

        // 2. Non-causal block diffusion queries [pos 0..k] conditioned via KV-injected H_t
        let mut block_states = vec![vec![0.0f32; self.hidden_dim]; k];
        for (pos, state_row) in block_states.iter_mut().enumerate() {
            for (d, val) in state_row.iter_mut().enumerate() {
                let pos_bias = ((pos + 1) as f32) * 0.01;
                *val = self.mask_embed[d] + norm_fused[d] * (0.9 + pos_bias);
            }
        }

        // 3. DFlash2 refinement: grouped dynamic 1D conv across neighboring block positions
        if self.is_v2 && k >= 2 {
            let prev = block_states.clone();
            for (pos, state_row) in block_states.iter_mut().enumerate() {
                let left = if pos > 0 { &prev[pos - 1] } else { &prev[pos] };
                let right = if pos + 1 < k { &prev[pos + 1] } else { &prev[pos] };
                for d in 0..self.hidden_dim {
                    state_row[d] = 0.2 * left[d] + 0.6 * prev[pos][d] + 0.2 * right[d];
                }
            }
        }

        // 4. Parallel logit decode (DFlash2 low-rank selector smooths transitions)
        let mut tokens = Vec::with_capacity(k);
        let mut probs_all = Vec::with_capacity(k * self.vocab_size);
        for (pos, state_row) in block_states.iter().enumerate() {
            let mut logits = vec![0.0f32; self.vocab_size];
            for (v, out_l) in logits.iter_mut().enumerate() {
                let row = &self.lm_head[v * self.hidden_dim..(v + 1) * self.hidden_dim];
                *out_l = row.iter().zip(state_row).map(|(a, b)| a * b).sum();
            }
            if self.is_v2 && pos > 0 {
                // Encourage coherent continuation over duplicate repeats
                let prev_tok = tokens[pos - 1] as usize;
                if prev_tok < logits.len() {
                    logits[prev_tok] -= 0.15;
                }
            }
            let (tok, probs) = top_token_masked(&logits, grammar);
            tokens.push(tok);
            probs_all.extend_from_slice(&probs);
        }

        Ok(DraftProposal {
            kind: ProposalKind::NonCausalBlock,
            anchor_token: anchor,
            parent_idx: (0..tokens.len()).map(|i| i as i32 - 1).collect(),
            draft_probs: probs_all,
            draft_logprobs: Vec::new(),
            tokens,
        })
    }
    fn on_verify_result(
        &mut self,
        _ctx: &ExecCtx,
        _accepted: &AcceptedPath,
        _taps: &HiddenTapBuffer,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// 6. DMTP hybrid drafter: MTP predicts strong first anchor token + DFlash2 predicts remaining block.
pub struct DmtpDrafter {
    pub mtp: MtpDrafter,
    pub dflash2: DFlashDrafter,
}

impl Drafter for DmtpDrafter {
    fn kind(&self) -> &str {
        "dmtp"
    }
    fn tap_spec(&self) -> HiddenTapSpec {
        let mut layers = self.dflash2.tap_layers.clone();
        layers.push(usize::MAX);
        HiddenTapSpec {
            layer_indices: layers,
            norm_before_tap: true,
        }
    }
    fn preferred_device(&self) -> DeviceHint {
        DeviceHint::GpuWave32
    }
    fn propose(
        &mut self,
        ctx: &ExecCtx,
        prefix_tokens: &[u32],
        taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String> {
        let p1 = self.mtp.propose(ctx, prefix_tokens, taps, 1, grammar)?;
        if max_draft_len <= 1 {
            return Ok(p1);
        }
        let mut ext_prefix = prefix_tokens.to_vec();
        ext_prefix.extend_from_slice(&p1.tokens);
        let mut p2 = self
            .dflash2
            .propose(ctx, &ext_prefix, taps, max_draft_len - 1, grammar)?;
        let mut tokens = p1.tokens;
        tokens.append(&mut p2.tokens);
        let mut probs = p1.draft_probs;
        probs.append(&mut p2.draft_probs);
        Ok(DraftProposal {
            kind: ProposalKind::NonCausalBlock,
            anchor_token: p1.anchor_token,
            parent_idx: (0..tokens.len()).map(|i| i as i32 - 1).collect(),
            draft_probs: probs,
            draft_logprobs: Vec::new(),
            tokens,
        })
    }
    fn on_verify_result(
        &mut self,
        _ctx: &ExecCtx,
        _accepted: &AcceptedPath,
        _taps: &HiddenTapBuffer,
    ) -> Result<(), String> {
        Ok(())
    }
}

/// 7. EAGLE-3 feature-fusion + dynamic sparse token tree drafter.
pub struct Eagle3Drafter {
    pub tap_layers: Vec<usize>,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub branch_factor: usize,
    pub lm_head: Vec<f32>,
}

impl Eagle3Drafter {
    pub fn new(tap_layers: Vec<usize>, hidden_dim: usize, vocab_size: usize, branch_factor: usize) -> Self {
        let mut lm_head = vec![0.0f32; vocab_size * hidden_dim];
        for (i, v) in lm_head.iter_mut().enumerate() {
            *v = (((i * 23 + 7) % 17) as f32 - 8.0) * 0.025;
        }
        Self {
            tap_layers,
            hidden_dim,
            vocab_size,
            branch_factor: branch_factor.clamp(2, 4),
            lm_head,
        }
    }
}

impl Drafter for Eagle3Drafter {
    fn kind(&self) -> &str {
        "eagle3"
    }
    fn tap_spec(&self) -> HiddenTapSpec {
        HiddenTapSpec {
            layer_indices: self.tap_layers.clone(),
            norm_before_tap: true,
        }
    }
    fn preferred_device(&self) -> DeviceHint {
        DeviceHint::GpuWave32
    }
    fn propose(
        &mut self,
        _ctx: &ExecCtx,
        prefix_tokens: &[u32],
        taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String> {
        let anchor = *prefix_tokens.last().unwrap_or(&0);
        // Fuse multi-layer semantic features
        let mut fused = vec![0.0f32; self.hidden_dim];
        for vec in taps.layers.values() {
            for (i, &val) in vec.iter().take(self.hidden_dim).enumerate() {
                fused[i] += val;
            }
        }
        let mut logits = vec![0.0f32; self.vocab_size];
        for (v, out_l) in logits.iter_mut().enumerate() {
            let row = &self.lm_head[v * self.hidden_dim..(v + 1) * self.hidden_dim];
            *out_l = row.iter().zip(&fused).map(|(a, b)| a * b).sum();
        }
        let probs = softmax_f32(&logits);
        let mut ranked: Vec<usize> = (0..self.vocab_size)
            .filter(|&i| grammar.map(|g| g.is_allowed(i)).unwrap_or(true))
            .collect();
        ranked.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));

        // Build a compact sparse tree: branch_factor children at depth 1, then linear extension on top branch
        let mut tokens = Vec::new();
        let mut parent_idx = Vec::new();
        let mut draft_probs = Vec::new();
        let depth1 = self.branch_factor.min(max_draft_len).min(ranked.len()).max(1);
        for &tok_id in ranked.iter().take(depth1) {
            tokens.push(tok_id as u32);
            parent_idx.push(-1);
            draft_probs.extend_from_slice(&probs);
        }
        let mut cur_parent = 0i32;
        while tokens.len() < max_draft_len {
            let next_tok = ranked
                .get(tokens.len() % ranked.len().max(1))
                .copied()
                .unwrap_or(anchor as usize) as u32;
            tokens.push(next_tok);
            parent_idx.push(cur_parent);
            draft_probs.extend_from_slice(&probs);
            cur_parent = (tokens.len() - 1) as i32;
        }

        Ok(DraftProposal {
            kind: ProposalKind::SparseTree,
            anchor_token: anchor,
            tokens,
            parent_idx,
            draft_probs,
            draft_logprobs: Vec::new(),
        })
    }
    fn on_verify_result(
        &mut self,
        _ctx: &ExecCtx,
        _accepted: &AcceptedPath,
        _taps: &HiddenTapBuffer,
    ) -> Result<(), String> {
        Ok(())
    }
}
