use crate::recipe::RecipeBook;
use crate::traits::{LayerOp, QuantFormat};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormKind {
    RmsNorm,
    RmsNormUnitOffset,
    LayerNorm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RopeMode {
    NeoX,
    Interleaved,
    NoPe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeConfig {
    pub mode: RopeMode,
    pub theta: f32,
    pub rotary_dim: usize,
    pub yarn_factor: f32,
    pub yarn_mscale: f32,
    pub original_max_pos: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerMixerKind {
    FullGqa,
    SlidingGqa { window: usize },
    Mla { kv_lora_rank: usize, q_lora_rank: usize, rope_head_dim: usize },
    GatedDeltaNet { num_k_heads: usize, num_v_heads: usize, head_k_dim: usize, head_v_dim: usize, conv_kernel: usize },
    Mamba2 { d_state: usize, conv_kernel: usize, n_heads: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnActivation {
    SwiGlu,
    GeGlu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoeRouterKind {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FfnKind {
    Dense {
        intermediate_size: usize,
        act: FfnActivation,
        bias: bool,
    },
    Moe {
        num_experts: usize,
        top_k: usize,
        expert_intermediate_size: usize,
        shared_expert_intermediate_size: Option<usize>,
        router: MoeRouterKind,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
        has_correction_bias: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerPlan {
    pub layer_idx: usize,
    pub mixer: LayerMixerKind,
    pub ffn: FfnKind,
    pub norm_kind: NormKind,
    pub sandwich_norm: bool,
    pub qk_norm: bool,
    pub attn_softcap: Option<f32>,
    pub attn_sinks: bool,
    pub use_qkv_bias: bool,
    pub use_o_bias: bool,
    pub rope: RopeConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub yarn_factor: f32,
    pub yarn_mscale: f32,
    pub original_max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub qk_norm: bool,
    pub attention_bias: bool,
    pub sliding_window: Option<usize>,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub attn_sinks: bool,
    pub layer_types: Vec<String>,
    pub num_experts: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    pub shared_expert_intermediate_size: Option<usize>,
    pub routed_scaling_factor: Option<f32>,
    pub norm_topk_prob: bool,
    pub linear_num_key_heads: Option<usize>,
    pub linear_num_value_heads: Option<usize>,
    pub linear_key_head_dim: Option<usize>,
    pub linear_value_head_dim: Option<usize>,
    pub linear_conv_kernel_dim: Option<usize>,
    pub kv_lora_rank: Option<usize>,
    pub q_lora_rank: Option<usize>,
    pub qk_rope_head_dim: Option<usize>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub quant_format: QuantFormat,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            architecture: "Qwen3ForCausalLM".into(),
            hidden_size: 2048,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 6144,
            vocab_size: 151936,
            max_position_embeddings: 32768,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 1.0,
            yarn_factor: 1.0,
            yarn_mscale: 1.0,
            original_max_position_embeddings: 32768,
            tie_word_embeddings: true,
            qk_norm: false,
            attention_bias: false,
            sliding_window: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            attn_sinks: false,
            layer_types: Vec::new(),
            num_experts: None,
            num_experts_per_tok: None,
            moe_intermediate_size: None,
            shared_expert_intermediate_size: None,
            routed_scaling_factor: None,
            norm_topk_prob: true,
            linear_num_key_heads: None,
            linear_num_value_heads: None,
            linear_key_head_dim: None,
            linear_value_head_dim: None,
            linear_conv_kernel_dim: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            qk_rope_head_dim: None,
            bos_token_id: None,
            eos_token_ids: vec![151645],
            quant_format: QuantFormat::BF16,
        }
    }
}

impl ModelConfig {
    pub fn from_hf_json(raw: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("parse config.json: {e}"))?;
        let text_cfg = v.get("text_config").unwrap_or(&v);

        let arch = v
            .get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
            .and_then(|s| s.as_str())
            .or_else(|| text_cfg.get("model_type").and_then(|s| s.as_str()))
            .unwrap_or("LlamaForCausalLM")
            .to_string();

        let hidden_size = u_field(text_cfg, &["hidden_size", "n_embd"]).unwrap_or(2048);
        let num_hidden_layers = u_field(text_cfg, &["num_hidden_layers", "n_layer"]).unwrap_or(24);
        let num_attention_heads =
            u_field(text_cfg, &["num_attention_heads", "n_head"]).unwrap_or(16);
        let num_key_value_heads = u_field(text_cfg, &["num_key_value_heads", "n_head_kv"])
            .unwrap_or(num_attention_heads);
        let head_dim = u_field(text_cfg, &["head_dim"])
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(128));
        let intermediate_size = u_field(text_cfg, &["intermediate_size"]).unwrap_or(hidden_size * 4);
        let vocab_size = u_field(text_cfg, &["vocab_size"]).unwrap_or(32000);
        let max_position_embeddings =
            u_field(text_cfg, &["max_position_embeddings", "n_ctx"]).unwrap_or(32768);
        let rms_norm_eps =
            f_field(text_cfg, &["rms_norm_eps", "layer_norm_epsilon"]).unwrap_or(1e-6);
        let rope_theta = f_field(text_cfg, &["rope_theta"]).unwrap_or(10000.0);
        let partial_rotary_factor = f_field(text_cfg, &["partial_rotary_factor"]).unwrap_or(1.0);

        let (yarn_factor, yarn_mscale, original_max_pos) = if let Some(rs) = text_cfg.get("rope_scaling") {
            let f = f_field(rs, &["factor"]).unwrap_or(1.0);
            let m = f_field(rs, &["mscale", "mscale_all_dim"]).unwrap_or(1.0);
            let o = u_field(rs, &["original_max_position_embeddings"]).unwrap_or(max_position_embeddings);
            (f, m, o)
        } else {
            (1.0, 1.0, max_position_embeddings)
        };

        let eos_token_ids = match text_cfg.get("eos_token_id").or_else(|| v.get("eos_token_id")) {
            Some(serde_json::Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|u| u as u32))
                .collect(),
            _ => vec![2],
        };

        let layer_types = text_cfg
            .get("layer_types")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| s.as_str().map(|x| x.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let qk_norm = text_cfg.get("qk_layernorm").and_then(|b| b.as_bool()).unwrap_or(false)
            || arch.contains("Qwen3");

        Ok(Self {
            architecture: arch,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            rope_theta,
            partial_rotary_factor,
            yarn_factor,
            yarn_mscale,
            original_max_position_embeddings: original_max_pos,
            tie_word_embeddings: text_cfg
                .get("tie_word_embeddings")
                .or_else(|| v.get("tie_word_embeddings"))
                .and_then(|b| b.as_bool())
                .unwrap_or(false),
            qk_norm,
            attention_bias: text_cfg
                .get("attention_bias")
                .and_then(|b| b.as_bool())
                .unwrap_or(false),
            sliding_window: u_field(text_cfg, &["sliding_window"]),
            attn_logit_softcapping: f_field(text_cfg, &["attn_logit_softcapping"]),
            final_logit_softcapping: f_field(text_cfg, &["final_logit_softcapping"]),
            attn_sinks: text_cfg
                .get("attn_sinks")
                .and_then(|b| b.as_bool())
                .unwrap_or(false),
            layer_types,
            num_experts: u_field(text_cfg, &["num_experts", "num_local_experts", "n_routed_experts"]),
            num_experts_per_tok: u_field(text_cfg, &["num_experts_per_tok", "num_selected_experts"]),
            moe_intermediate_size: u_field(text_cfg, &["moe_intermediate_size"]),
            shared_expert_intermediate_size: u_field(text_cfg, &["shared_expert_intermediate_size"]),
            routed_scaling_factor: f_field(text_cfg, &["routed_scaling_factor"]),
            norm_topk_prob: text_cfg
                .get("norm_topk_prob")
                .and_then(|b| b.as_bool())
                .unwrap_or(true),
            linear_num_key_heads: u_field(text_cfg, &["linear_num_key_heads"]),
            linear_num_value_heads: u_field(text_cfg, &["linear_num_value_heads"]),
            linear_key_head_dim: u_field(text_cfg, &["linear_key_head_dim"]),
            linear_value_head_dim: u_field(text_cfg, &["linear_value_head_dim"]),
            linear_conv_kernel_dim: u_field(text_cfg, &["linear_conv_kernel_dim"]),
            kv_lora_rank: u_field(text_cfg, &["kv_lora_rank"]),
            q_lora_rank: u_field(text_cfg, &["q_lora_rank"]),
            qk_rope_head_dim: u_field(text_cfg, &["qk_rope_head_dim"]),
            bos_token_id: u_field(text_cfg, &["bos_token_id"]).map(|x| x as u32),
            eos_token_ids,
            quant_format: QuantFormat::BF16,
        })
    }
}

fn u_field(v: &serde_json::Value, keys: &[&str]) -> Option<usize> {
    for k in keys {
        if let Some(n) = v.get(*k).and_then(|x| x.as_u64()) {
            return Some(n as usize);
        }
    }
    None
}

fn f_field(v: &serde_json::Value, keys: &[&str]) -> Option<f32> {
    for k in keys {
        if let Some(n) = v.get(*k).and_then(|x| x.as_f64()) {
            return Some(n as f32);
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct CompiledPlan {
    pub config: ModelConfig,
    pub recipe_family: String,
    pub layers: Vec<LayerPlan>,
    pub final_softcap: Option<f32>,
    pub host_tables: Vec<String>,
}

impl CompiledPlan {
    pub fn compile(cfg: ModelConfig, book: &RecipeBook) -> Self {
        let recipe = book.match_architecture(&cfg.architecture).cloned();
        let family = recipe
            .as_ref()
            .map(|r| r.model.family.clone())
            .unwrap_or_else(|| "auto_inferred".to_string());
        let norm_kind = match recipe.as_ref().map(|r| r.model.norm.kind.as_str()) {
            Some("rms_norm_unit_offset") => NormKind::RmsNormUnitOffset,
            Some("layer_norm") => NormKind::LayerNorm,
            _ => NormKind::RmsNorm,
        };
        let sandwich_norm = recipe.as_ref().map(|r| r.model.norm.sandwich).unwrap_or(false);
        let rope_mode = match recipe.as_ref().map(|r| r.model.rope.kind.as_str()) {
            Some("interleaved") => RopeMode::Interleaved,
            Some("nope") => RopeMode::NoPe,
            _ => RopeMode::NeoX,
        };
        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as usize;
        let rope = RopeConfig {
            mode: rope_mode,
            theta: cfg.rope_theta,
            rotary_dim: rotary_dim.max(2).min(cfg.head_dim),
            yarn_factor: cfg.yarn_factor,
            yarn_mscale: cfg.yarn_mscale,
            original_max_pos: cfg.original_max_position_embeddings,
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            let layer_tag = cfg
                .layer_types
                .get(idx)
                .map(|s| s.as_str())
                .or_else(|| {
                    recipe.as_ref().and_then(|r| {
                        let p = &r.layers.pattern;
                        if p.is_empty() {
                            None
                        } else {
                            Some(p[idx % p.len()].as_str())
                        }
                    })
                })
                .unwrap_or("full_gqa");

            let mixer = match layer_tag {
                "gdn" | "linear_attention" | "gated_deltanet" => LayerMixerKind::GatedDeltaNet {
                    num_k_heads: cfg.linear_num_key_heads.unwrap_or(cfg.num_key_value_heads),
                    num_v_heads: cfg.linear_num_value_heads.unwrap_or(cfg.num_attention_heads),
                    head_k_dim: cfg.linear_key_head_dim.unwrap_or(cfg.head_dim),
                    head_v_dim: cfg.linear_value_head_dim.unwrap_or(cfg.head_dim),
                    conv_kernel: cfg.linear_conv_kernel_dim.unwrap_or(4),
                },
                "mamba" | "mamba2" => LayerMixerKind::Mamba2 {
                    d_state: 64,
                    conv_kernel: cfg.linear_conv_kernel_dim.unwrap_or(4),
                    n_heads: cfg.num_attention_heads,
                },
                "mla" => LayerMixerKind::Mla {
                    kv_lora_rank: cfg.kv_lora_rank.unwrap_or(512),
                    q_lora_rank: cfg.q_lora_rank.unwrap_or(1536),
                    rope_head_dim: cfg.qk_rope_head_dim.unwrap_or(64),
                },
                "sliding_gqa" | "sliding_attention" => LayerMixerKind::SlidingGqa {
                    window: cfg.sliding_window.unwrap_or(4096),
                },
                _ => LayerMixerKind::FullGqa,
            };

            let ffn = if let Some(n_exp) = cfg.num_experts.filter(|&n| n > 1) {
                let r_kind = match recipe.as_ref().map(|r| r.layers.ffn.router.as_str()) {
                    Some("sigmoid") => MoeRouterKind::Sigmoid,
                    _ => MoeRouterKind::Softmax,
                };
                FfnKind::Moe {
                    num_experts: n_exp,
                    top_k: cfg.num_experts_per_tok.unwrap_or(2),
                    expert_intermediate_size: cfg.moe_intermediate_size.unwrap_or(cfg.intermediate_size),
                    shared_expert_intermediate_size: cfg.shared_expert_intermediate_size,
                    router: r_kind,
                    routed_scaling_factor: cfg.routed_scaling_factor.unwrap_or(1.0),
                    norm_topk_prob: cfg.norm_topk_prob,
                    has_correction_bias: recipe.as_ref().map(|r| r.layers.ffn.correction_bias).unwrap_or(false),
                }
            } else {
                let act = match recipe.as_ref().map(|r| r.layers.ffn.kind.as_str()) {
                    Some("geglu") => FfnActivation::GeGlu,
                    _ => FfnActivation::SwiGlu,
                };
                FfnKind::Dense {
                    intermediate_size: cfg.intermediate_size,
                    act,
                    bias: false,
                }
            };

            layers.push(LayerPlan {
                layer_idx: idx,
                mixer,
                ffn,
                norm_kind,
                sandwich_norm,
                qk_norm: cfg.qk_norm,
                attn_softcap: cfg.attn_logit_softcapping.or_else(|| {
                    recipe.as_ref().and_then(|r| r.model.attn_logit_softcapping)
                }),
                attn_sinks: cfg.attn_sinks,
                use_qkv_bias: cfg.attention_bias,
                use_o_bias: false,
                rope: rope.clone(),
            });
        }

        let final_softcap = cfg
            .final_logit_softcapping
            .or_else(|| recipe.as_ref().and_then(|r| r.model.final_logit_softcapping));
        let host_tables = recipe
            .map(|r| r.model.host_tables)
            .unwrap_or_default();

        Self {
            config: cfg,
            recipe_family: family,
            layers,
            final_softcap,
            host_tables,
        }
    }
}

#[derive(Default)]
pub struct OpRegistry {
    ops: HashMap<String, Arc<dyn LayerOp>>,
}

impl OpRegistry {
    pub fn register(&mut self, op: Arc<dyn LayerOp>) {
        self.ops.insert(op.op_name().to_string(), op);
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn LayerOp>> {
        self.ops.get(name)
    }
}
