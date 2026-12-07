use crate::cpu_oracle::{apply_rope_f32, attention_query_f32, ffn_act_mul_f32, gdn_step_f32, moe_route_f32, rms_norm_f32};
use crate::formats::gguf::{GgmlType, GgufValue, write_gguf_v3};
use crate::formats::safetensors::write_safetensors;
use crate::ir::{CompiledPlan, FfnActivation, FfnKind, LayerMixerKind, ModelConfig};
use crate::recipe::RecipeBook;
use half::bf16;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SyntheticModel {
    pub plan: CompiledPlan,
    pub embed: Vec<f32>,      // [vocab, hidden]
    pub lm_head: Vec<f32>,    // [vocab, hidden]
    pub final_norm: Vec<f32>, // [hidden]
    pub layers: Vec<SyntheticLayerWeights>,
}

#[derive(Debug, Clone)]
pub struct SyntheticLayerWeights {
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub moe_router: Vec<f32>,
    pub expert_gate: Vec<Vec<f32>>,
    pub expert_up: Vec<Vec<f32>>,
    pub expert_down: Vec<Vec<f32>>,
}

pub type LayerKvPair = (Vec<Vec<f32>>, Vec<Vec<f32>>);

#[derive(Debug, Clone)]
pub struct SyntheticKvState {
    pub kv_layers: Vec<LayerKvPair>, // per layer: K[pos][kv_h*hd], V[pos][kv_h*hd]
    pub gdn_states: Vec<Vec<f32>>,
}

impl SyntheticKvState {
    pub fn snapshot(&self) -> Self {
        self.clone()
    }
    pub fn rollback_to(&mut self, ckpt: &Self, keep_tokens: usize) {
        for (l, (k, v)) in self.kv_layers.iter_mut().enumerate() {
            k.truncate(keep_tokens);
            v.truncate(keep_tokens);
            let _ = l;
        }
        self.gdn_states = ckpt.gdn_states.clone();
    }
}

fn det_weight(seed: usize, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    let mut x = (seed as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    for _ in 0..rows * cols {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (((x >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

#[inline]
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

impl SyntheticModel {
    pub fn build(arch: &str, vocab: usize, hidden: usize, layers: usize, moe_experts: Option<usize>) -> Self {
        let mut cfg = ModelConfig {
            architecture: arch.to_string(),
            vocab_size: vocab,
            hidden_size: hidden,
            num_hidden_layers: layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: hidden / 4,
            intermediate_size: hidden * 2,
            max_position_embeddings: 2048,
            qk_norm: true,
            tie_word_embeddings: false,
            ..ModelConfig::default()
        };
        if let Some(ne) = moe_experts {
            cfg.num_experts = Some(ne);
            cfg.num_experts_per_tok = Some(2);
            cfg.moe_intermediate_size = Some(hidden);
        }
        let book = RecipeBook::load_embedded();
        let plan = CompiledPlan::compile(cfg.clone(), &book);
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut layer_weights = Vec::with_capacity(layers);
        for l in 0..layers {
            let ne = moe_experts.unwrap_or(0);
            let exp_inter = cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size);
            let mut eg = Vec::new();
            let mut eu = Vec::new();
            let mut ed = Vec::new();
            for e in 0..ne {
                eg.push(det_weight(1000 + l * 100 + e * 3, exp_inter, hidden, 0.08));
                eu.push(det_weight(1001 + l * 100 + e * 3, exp_inter, hidden, 0.08));
                ed.push(det_weight(1002 + l * 100 + e * 3, hidden, exp_inter, 0.08));
            }
            layer_weights.push(SyntheticLayerWeights {
                norm1: vec![1.0; hidden],
                norm2: vec![1.0; hidden],
                wq: det_weight(10 + l * 10, q_dim, hidden, 0.08),
                wk: det_weight(11 + l * 10, kv_dim, hidden, 0.08),
                wv: det_weight(12 + l * 10, kv_dim, hidden, 0.08),
                wo: det_weight(13 + l * 10, hidden, q_dim, 0.08),
                q_norm: vec![1.0; cfg.head_dim],
                k_norm: vec![1.0; cfg.head_dim],
                gate: det_weight(14 + l * 10, cfg.intermediate_size, hidden, 0.08),
                up: det_weight(15 + l * 10, cfg.intermediate_size, hidden, 0.08),
                down: det_weight(16 + l * 10, hidden, cfg.intermediate_size, 0.08),
                moe_router: det_weight(17 + l * 10, ne.max(1), hidden, 0.12),
                expert_gate: eg,
                expert_up: eu,
                expert_down: ed,
            });
        }

        Self {
            plan,
            embed: det_weight(1, vocab, hidden, 0.1),
            lm_head: det_weight(2, vocab, hidden, 0.1),
            final_norm: vec![1.0; hidden],
            layers: layer_weights,
        }
    }

    pub fn new_state(&self) -> SyntheticKvState {
        let h = self.plan.config.hidden_size;
        SyntheticKvState {
            kv_layers: vec![(Vec::new(), Vec::new()); self.plan.layers.len()],
            gdn_states: vec![vec![0.0; (h / 4) * (h / 4)]; self.plan.layers.len()],
        }
    }

    /// Forward one token cleanly returning `(logits, layer_hidden_taps)`.
    pub fn forward_token(
        &self,
        token: u32,
        pos: usize,
        state: &mut SyntheticKvState,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let cfg = &self.plan.config;
        let h = cfg.hidden_size;
        let tok_idx = (token as usize) % cfg.vocab_size;
        let mut x = self.embed[tok_idx * h..(tok_idx + 1) * h].to_vec();
        let mut taps = Vec::with_capacity(self.plan.layers.len());

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let group_size = (cfg.num_attention_heads / cfg.num_key_value_heads.max(1)).max(1);

        for (l_idx, lplan) in self.plan.layers.iter().enumerate() {
            let lw = &self.layers[l_idx];
            let mut xn = vec![0.0f32; h];
            rms_norm_f32(&x, &lw.norm1, cfg.rms_norm_eps, lplan.norm_kind, &mut xn);

            let mut q = vec![0.0f32; q_dim];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            matvec(&lw.wq, q_dim, h, &xn, &mut q);
            matvec(&lw.wk, kv_dim, h, &xn, &mut k);
            matvec(&lw.wv, kv_dim, h, &xn, &mut v);

            let mut attn_out = vec![0.0f32; q_dim];
            match lplan.mixer {
                LayerMixerKind::GatedDeltaNet { .. } => {
                    let dk = cfg.head_dim;
                    for head in 0..cfg.num_key_value_heads {
                        let qh = &q[head * dk..(head + 1) * dk];
                        let kh = &k[head * dk..(head + 1) * dk];
                        let vh = &v[head * dk..(head + 1) * dk];
                        gdn_step_f32(
                            &mut state.gdn_states[l_idx],
                            qh,
                            kh,
                            vh,
                            0.95,
                            0.2,
                            &mut attn_out[head * dk..(head + 1) * dk],
                        );
                    }
                }
                _ => {
                    for head in 0..cfg.num_attention_heads {
                        let hs = &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        if lplan.qk_norm {
                            let tmp = hs.to_vec();
                            rms_norm_f32(&tmp, &lw.q_norm, cfg.rms_norm_eps, lplan.norm_kind, hs);
                        }
                        apply_rope_f32(hs, pos, &lplan.rope);
                    }
                    for head in 0..cfg.num_key_value_heads {
                        let hs = &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        if lplan.qk_norm {
                            let tmp = hs.to_vec();
                            rms_norm_f32(&tmp, &lw.k_norm, cfg.rms_norm_eps, lplan.norm_kind, hs);
                        }
                        apply_rope_f32(hs, pos, &lplan.rope);
                    }
                    state.kv_layers[l_idx].0.push(k);
                    state.kv_layers[l_idx].1.push(v);

                    let total_len = state.kv_layers[l_idx].0.len();
                    let min_t = match lplan.mixer {
                        LayerMixerKind::SlidingGqa { window } => total_len.saturating_sub(window),
                        _ => 0,
                    };
                    let mask: Vec<bool> = (0..total_len).map(|t| t >= min_t).collect();
                    for head in 0..cfg.num_attention_heads {
                        let kvh = head / group_size;
                        let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let ks: Vec<&[f32]> = state.kv_layers[l_idx]
                            .0
                            .iter()
                            .map(|row| &row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim])
                            .collect();
                        let vs: Vec<&[f32]> = state.kv_layers[l_idx]
                            .1
                            .iter()
                            .map(|row| &row[kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim])
                            .collect();
                        attention_query_f32(
                            qh,
                            &ks,
                            &vs,
                            &mask,
                            lplan.attn_softcap,
                            None,
                            &mut attn_out[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                        );
                    }
                }
            }

            let mut o_proj = vec![0.0f32; h];
            matvec(&lw.wo, h, q_dim, &attn_out, &mut o_proj);
            for i in 0..h {
                x[i] += o_proj[i];
            }

            let mut xn2 = vec![0.0f32; h];
            rms_norm_f32(&x, &lw.norm2, cfg.rms_norm_eps, lplan.norm_kind, &mut xn2);

            let mut ffn_out = vec![0.0f32; h];
            match &lplan.ffn {
                FfnKind::Dense { intermediate_size, act, .. } => {
                    let inter = *intermediate_size;
                    let mut g = vec![0.0f32; inter];
                    let mut u = vec![0.0f32; inter];
                    let mut m = vec![0.0f32; inter];
                    matvec(&lw.gate, inter, h, &xn2, &mut g);
                    matvec(&lw.up, inter, h, &xn2, &mut u);
                    ffn_act_mul_f32(&g, &u, *act, &mut m);
                    matvec(&lw.down, h, inter, &m, &mut ffn_out);
                }
                FfnKind::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    router,
                    routed_scaling_factor,
                    norm_topk_prob,
                    ..
                } => {
                    let mut r_logits = vec![0.0f32; *num_experts];
                    matvec(&lw.moe_router, *num_experts, h, &xn2, &mut r_logits);
                    let chosen = moe_route_f32(
                        &r_logits,
                        *top_k,
                        *router,
                        None,
                        *norm_topk_prob,
                        *routed_scaling_factor,
                    );
                    let inter = *expert_intermediate_size;
                    for (eid, weight) in chosen {
                        let mut g = vec![0.0f32; inter];
                        let mut u = vec![0.0f32; inter];
                        let mut m = vec![0.0f32; inter];
                        let mut e_out = vec![0.0f32; h];
                        matvec(&lw.expert_gate[eid], inter, h, &xn2, &mut g);
                        matvec(&lw.expert_up[eid], inter, h, &xn2, &mut u);
                        ffn_act_mul_f32(&g, &u, FfnActivation::SwiGlu, &mut m);
                        matvec(&lw.expert_down[eid], h, inter, &m, &mut e_out);
                        for i in 0..h {
                            ffn_out[i] += weight * e_out[i];
                        }
                    }
                }
            }
            for i in 0..h {
                x[i] += ffn_out[i];
            }
            taps.push(x.clone());
        }

        let mut x_final = vec![0.0f32; h];
        rms_norm_f32(
            &x,
            &self.final_norm,
            cfg.rms_norm_eps,
            self.plan.layers.first().map(|l| l.norm_kind).unwrap_or(crate::ir::NormKind::RmsNorm),
            &mut x_final,
        );
        let mut logits = vec![0.0f32; cfg.vocab_size];
        matvec(&self.lm_head, cfg.vocab_size, h, &x_final, &mut logits);
        if let Some(cap) = self.plan.final_softcap {
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        (logits, taps)
    }

    pub fn export_tiny_gguf(&self, path: &Path) -> Result<(), String> {
        let cfg = &self.plan.config;
        let toks: Vec<GgufValue> = (0..cfg.vocab_size)
            .map(|i| GgufValue::Str(format!("t{i}")))
            .collect();
        let meta = vec![
            ("general.architecture", GgufValue::Str("qwen3".into())),
            ("qwen3.embedding_length", GgufValue::U32(cfg.hidden_size as u32)),
            ("qwen3.block_count", GgufValue::U32(cfg.num_hidden_layers as u32)),
            ("qwen3.attention.head_count", GgufValue::U32(cfg.num_attention_heads as u32)),
            ("qwen3.attention.head_count_kv", GgufValue::U32(cfg.num_key_value_heads as u32)),
            ("qwen3.attention.key_length", GgufValue::U32(cfg.head_dim as u32)),
            ("qwen3.feed_forward_length", GgufValue::U32(cfg.intermediate_size as u32)),
            ("tokenizer.ggml.tokens", GgufValue::Array(toks)),
        ];
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let emb_b = to_bytes(&self.embed);
        let out_b = to_bytes(&self.lm_head);
        let q0_b = to_bytes(&self.layers[0].wq);
        let dims_emb = [cfg.hidden_size, cfg.vocab_size];
        let dims_q = [cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim];
        let tensors = vec![
            ("token_embd.weight", dims_emb.as_slice(), GgmlType::F32, emb_b.as_slice()),
            ("output.weight", dims_emb.as_slice(), GgmlType::F32, out_b.as_slice()),
            ("blk.0.attn_q.weight", dims_q.as_slice(), GgmlType::F32, q0_b.as_slice()),
        ];
        write_gguf_v3(path, &meta, &tensors)
    }

    pub fn export_tiny_safetensors_dir(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let cfg = &self.plan.config;
        let cfg_json = serde_json::json!({
            "architectures": [cfg.architecture],
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "intermediate_size": cfg.intermediate_size,
            "vocab_size": cfg.vocab_size,
            "max_position_embeddings": cfg.max_position_embeddings,
            "tie_word_embeddings": false
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&cfg_json).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let to_bf16 = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
            }
            b
        };
        let emb = to_bf16(&self.embed);
        let lm = to_bf16(&self.lm_head);
        let d_emb = [cfg.vocab_size, cfg.hidden_size];
        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", "BF16", d_emb.as_slice(), emb.as_slice()),
                ("lm_head.weight", "BF16", d_emb.as_slice(), lm.as_slice()),
            ],
        )
    }
}
