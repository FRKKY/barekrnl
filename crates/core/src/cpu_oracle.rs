use crate::ir::{FfnActivation, MoeRouterKind, NormKind, RopeConfig, RopeMode};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerStats {
    pub layer_idx: usize,
    pub op: String,
    pub mean: f32,
    pub max_abs: f32,
    pub l2: f32,
}

pub fn summarize_layer(layer_idx: usize, op: &str, x: &[f32]) -> LayerStats {
    if x.is_empty() {
        return LayerStats {
            layer_idx,
            op: op.to_string(),
            mean: 0.0,
            max_abs: 0.0,
            l2: 0.0,
        };
    }
    let mut sum = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut sq = 0.0f64;
    for &v in x {
        sum += v as f64;
        sq += (v as f64) * (v as f64);
        max_abs = max_abs.max(v.abs());
    }
    LayerStats {
        layer_idx,
        op: op.to_string(),
        mean: (sum / x.len() as f64) as f32,
        max_abs,
        l2: sq.sqrt() as f32,
    }
}

pub fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = vec![0.0f32; logits.len()];
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let e = ((v - max_v) as f64).exp();
        out[i] = e as f32;
        sum += e;
    }
    let inv = (1.0 / sum.max(1e-30)) as f32;
    for v in &mut out {
        *v *= inv;
    }
    out
}

/// KL(P || Q) where P and Q are raw logits (computed in FP64 for accuracy).
pub fn kl_divergence(p_logits: &[f32], q_logits: &[f32]) -> f32 {
    if p_logits.len() != q_logits.len() || p_logits.is_empty() {
        return f32::INFINITY;
    }
    let p_max = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let q_max = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let p_lse = p_max + p_logits.iter().map(|&x| ((x as f64) - p_max).exp()).sum::<f64>().ln();
    let q_lse = q_max + q_logits.iter().map(|&x| ((x as f64) - q_max).exp()).sum::<f64>().ln();

    let mut kl = 0.0f64;
    for (&pl, &ql) in p_logits.iter().zip(q_logits.iter()) {
        let log_p = (pl as f64) - p_lse;
        let log_q = (ql as f64) - q_lse;
        let p = log_p.exp();
        if p > 1e-30 {
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0) as f32
}

pub fn rms_norm_f32(x: &[f32], weight: &[f32], eps: f32, kind: NormKind, out: &mut [f32]) {
    let n = x.len();
    let mut mean_sq = 0.0f64;
    for &v in x {
        mean_sq += (v as f64) * (v as f64);
    }
    mean_sq /= n as f64;
    let inv_rms = (1.0 / (mean_sq + eps as f64).sqrt()) as f32;
    for i in 0..n {
        let w = match kind {
            NormKind::RmsNormUnitOffset => 1.0 + weight[i],
            _ => weight[i],
        };
        out[i] = x[i] * inv_rms * w;
    }
}

pub fn apply_rope_f32(head: &mut [f32], pos: usize, cfg: &RopeConfig) {
    if cfg.mode == RopeMode::NoPe {
        return;
    }
    let dim = cfg.rotary_dim.min(head.len());
    let half = dim / 2;
    let pos_scaled = (pos as f64) / (cfg.yarn_factor.max(1.0) as f64);
    let mscale = cfg.yarn_mscale;
    for i in 0..half {
        let freq = 1.0f64 / (cfg.theta as f64).powf((2 * i) as f64 / (dim as f64));
        let angle = pos_scaled * freq;
        let cos = angle.cos() as f32 * mscale;
        let sin = angle.sin() as f32 * mscale;
        match cfg.mode {
            RopeMode::NeoX => {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * cos - x1 * sin;
                head[i + half] = x0 * sin + x1 * cos;
            }
            RopeMode::Interleaved => {
                let x0 = head[2 * i];
                let x1 = head[2 * i + 1];
                head[2 * i] = x0 * cos - x1 * sin;
                head[2 * i + 1] = x0 * sin + x1 * cos;
            }
            RopeMode::NoPe => {}
        }
    }
}

pub fn ffn_act_mul_f32(gate: &[f32], up: &[f32], act: FfnActivation, out: &mut [f32]) {
    for i in 0..out.len() {
        let g = gate[i];
        let a = match act {
            FfnActivation::SwiGlu => g / (1.0 + (-g).exp()),
            FfnActivation::GeGlu => {
                // Exact tanh approximation of GELU
                let k = (2.0f32 / std::f32::consts::PI).sqrt();
                0.5 * g * (1.0 + (k * (g + 0.044715 * g * g * g)).tanh())
            }
        };
        out[i] = a * up[i];
    }
}

pub fn moe_route_f32(
    logits: &[f32],
    top_k: usize,
    router: MoeRouterKind,
    correction_bias: Option<&[f32]>,
    norm_topk: bool,
    routed_scaling_factor: f32,
) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = match router {
        MoeRouterKind::Softmax => softmax_f32(logits),
        MoeRouterKind::Sigmoid => logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect(),
    };
    let mut rank_scores = scores.clone();
    if let Some(bias) = correction_bias {
        for (i, b) in bias.iter().enumerate() {
            if i < rank_scores.len() {
                rank_scores[i] += *b;
            }
        }
    }
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| rank_scores[b].total_cmp(&rank_scores[a]).then_with(|| a.cmp(&b)));
    idx.truncate(top_k);
    let mut sum = 0.0f32;
    for &i in &idx {
        sum += scores[i];
    }
    let scale = if norm_topk && sum > 1e-12 {
        routed_scaling_factor / sum
    } else {
        routed_scaling_factor
    };
    idx.into_iter().map(|i| (i, scores[i] * scale)).collect()
}

/// FP32 Gated DeltaNet recurrent step:
/// S <- decay * S + k^T * (v - decay * (S @ k)) * beta
pub fn gdn_step_f32(
    state: &mut [f32], // [head_k_dim * head_v_dim]
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha_decay: f32,
    beta_write: f32,
    out: &mut [f32],
) {
    let dk = k.len();
    let dv = v.len();
    for x in state.iter_mut() {
        *x *= alpha_decay;
    }
    for j in 0..dv {
        let mut pred = 0.0f32;
        for i in 0..dk {
            pred += state[i * dv + j] * k[i];
        }
        let err = (v[j] - pred) * beta_write;
        for i in 0..dk {
            state[i * dv + j] += k[i] * err;
        }
    }
    for j in 0..dv {
        let mut acc = 0.0f32;
        for i in 0..dk {
            acc += state[i * dv + j] * q[i];
        }
        out[j] = acc;
    }
}

/// FP32 Mamba-2 SSM step: h <- a * h + b * x, y <- c @ h + d * x
pub fn mamba2_step_f32(
    state: &mut [f32],
    x: f32,
    a_decay: f32,
    b: &[f32],
    c: &[f32],
    d_skip: f32,
) -> f32 {
    let mut y = d_skip * x;
    for i in 0..state.len() {
        state[i] = state[i] * a_decay + b[i] * x;
        y += c[i] * state[i];
    }
    y
}

/// Reference GQA attention supporting causal, sliding window, attention softcap, sinks, and tree/non-causal masks.
pub fn attention_query_f32(
    q: &[f32],
    keys: &[&[f32]],
    vals: &[&[f32]],
    allowed_mask: &[bool],
    softcap: Option<f32>,
    sink_logit: Option<f32>,
    out: &mut [f32],
) {
    let d = q.len();
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut scores = Vec::with_capacity(keys.len() + 1);
    for (t, k) in keys.iter().enumerate() {
        if !allowed_mask.get(t).copied().unwrap_or(true) {
            scores.push(f32::NEG_INFINITY);
            continue;
        }
        let mut dot = 0.0f32;
        for i in 0..d {
            dot += q[i] * k[i];
        }
        let mut s = dot * scale;
        if let Some(cap) = softcap {
            s = cap * (s / cap).tanh();
        }
        scores.push(s);
    }
    if let Some(sink) = sink_logit {
        scores.push(sink);
    }
    let probs = softmax_f32(&scores);
    out.fill(0.0);
    for (t, v) in vals.iter().enumerate() {
        let p = probs[t];
        if p > 0.0 {
            for i in 0..d {
                out[i] += p * v[i];
            }
        }
    }
}
