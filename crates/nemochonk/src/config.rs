//! The hyper-parameters of NemoChonk Nano 95B-A7B (`nemochonk_config.{hpp,
//! cpp}`), read from the GGUF metadata (`general.architecture` "nemochonk")
//! and checked against the one geometry the model serves. The geometry is
//! constants of [`Config`]; what a file may choose is its fields.

use barekrnl_formats::gguf::{Gguf, Value};

/// The mixer of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaProduct, recurrent.
    Gdp,
    /// Multi-query attention over the rows an indexer selects.
    Mqa,
}

/// The feed-forward of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    None,
    /// Dense squared-ReLU FFN.
    Dense,
    /// Mixture of experts in a latent space.
    Moe,
}

/// What one block consists of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockKind {
    pub mixer: Mixer,
    pub ffn: Ffn,
}

/// The trunk's configuration (`Config`).
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Trunk blocks (40).
    pub n_layers: u32,
    /// One per trunk block.
    pub blocks: Vec<BlockKind>,
    pub context_length: u32,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub expert_weights_scale: f32,
}

impl Config {
    pub const EMBD: u32 = 3072;
    pub const VOCAB: u32 = 262_144;
    /// Hyper-connection streams.
    pub const STREAMS: u32 = 3;

    // Gated DeltaProduct.
    pub const GDP_HEADS: u32 = 24;
    pub const GDP_KEY: u32 = 128;
    pub const GDP_VALUE: u32 = 64;
    /// Householder sub-steps.
    pub const GDP_STEPS: u32 = 3;
    pub const GDP_CONV: u32 = 4;
    /// 3072
    pub const GDP_Q: u32 = Self::GDP_HEADS * Self::GDP_KEY;
    /// 9216
    pub const GDP_K: u32 = Self::GDP_STEPS * Self::GDP_HEADS * Self::GDP_KEY;
    /// 4608
    pub const GDP_V: u32 = Self::GDP_STEPS * Self::GDP_HEADS * Self::GDP_VALUE;
    /// 16896
    pub const GDP_CHANNELS: u32 = Self::GDP_Q + Self::GDP_K + Self::GDP_V;
    /// 1536
    pub const GDP_INNER: u32 = Self::GDP_HEADS * Self::GDP_VALUE;
    /// 72
    pub const GDP_BETA: u32 = Self::GDP_STEPS * Self::GDP_HEADS;

    // Sparse MQA.
    pub const HEADS: u32 = 16;
    pub const HEAD_DIM: u32 = 256;
    /// 4096
    pub const Q: u32 = Self::HEADS * Self::HEAD_DIM;
    pub const IDX_HEADS: u32 = 4;
    pub const IDX_DIM: u32 = 128;
    pub const IDX_TOP_K: u32 = 2048;

    // FFNs.
    pub const DENSE_FF: u32 = 12_288;
    pub const EXPERTS: u32 = 512;
    pub const EXPERTS_USED: u32 = 10;
    pub const EXPERT_FF: u32 = 4096;
    pub const LATENT: u32 = 768;
    pub const RELU_CLAMP: f32 = 16.0;

    /// Trunk blocks with mixer `mixer` (`CountMixer`).
    pub fn count_mixer(&self, mixer: Mixer) -> u32 {
        self.blocks
            .iter()
            .map(|block| u32::from(block.mixer == mixer))
            .sum()
    }

    /// Reads and checks the trunk's metadata (`ReadConfig`). The error is the
    /// first difference from the implemented geometry, worded as in C++.
    pub fn from_gguf(gguf: &Gguf<'_>) -> Result<Self, String> {
        let n_layers = gguf
            .u32("nemochonk.block_count")
            .filter(|blocks| (1..=256).contains(blocks))
            .ok_or("nemochonk: bad block_count")?;
        if gguf.u32("nemochonk.nextn_predict_layers").unwrap_or(0) != 0 {
            return Err(
                "nemochonk: this GGUF carries MTP layers; pass it as --mtp-model".to_owned(),
            );
        }
        let config = Self {
            n_layers,
            blocks: read_blocks(gguf, n_layers)?,
            context_length: gguf.u32("nemochonk.context_length").unwrap_or(0),
            rms_eps: gguf
                .f32("nemochonk.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            ln_eps: gguf
                .f32("nemochonk.attention.layer_norm_epsilon")
                .unwrap_or(1e-6),
            expert_weights_scale: gguf.f32("nemochonk.expert_weights_scale").unwrap_or(0.0),
        };
        if !(config.expert_weights_scale > 0.0 && config.expert_weights_scale.is_finite()) {
            return Err("nemochonk: bad expert_weights_scale".to_owned());
        }
        if config.context_length == 0 {
            return Err("nemochonk: bad context_length".to_owned());
        }
        Ok(config)
    }

    /// Checks the metadata of an MTP sidecar against this trunk
    /// (`CheckMtpConfig`): one block more than the trunk, the same blocks
    /// before it, and an MQA + MoE block of the MTP head.
    pub fn check_mtp(&self, gguf: &Gguf<'_>) -> Result<(), String> {
        let blocks = gguf
            .u32("nemochonk.block_count")
            .filter(|&blocks| blocks == self.n_layers + 1)
            .ok_or("nemochonk MTP: block_count must be the trunk's + 1")?;
        if gguf.u32("nemochonk.nextn_predict_layers").unwrap_or(0) != 1 {
            return Err("nemochonk MTP: nextn_predict_layers must be 1".to_owned());
        }
        let kinds = read_blocks(gguf, blocks)?;
        let (trunk, head) = kinds.split_at(self.n_layers as usize);
        if trunk != self.blocks {
            return Err("nemochonk MTP: block pattern differs from the trunk".to_owned());
        }
        if head
            != [BlockKind {
                mixer: Mixer::Mqa,
                ffn: Ffn::Moe,
            }]
        {
            return Err("nemochonk MTP: the MTP block must be MQA + MoE".to_owned());
        }
        Ok(())
    }
}

/// The metadata integers with one accepted value each.
const FIXED_KEYS: [(&str, u32); 19] = [
    ("nemochonk.embedding_length", Config::EMBD),
    ("nemochonk.vocab_size", Config::VOCAB),
    ("nemochonk.attention.head_count", Config::HEADS),
    ("nemochonk.attention.key_length", Config::HEAD_DIM),
    ("nemochonk.attention.value_length", Config::HEAD_DIM),
    ("nemochonk.expert_count", Config::EXPERTS),
    ("nemochonk.expert_used_count", Config::EXPERTS_USED),
    ("nemochonk.expert_shared_count", 1),
    // Sigmoid.
    ("nemochonk.expert_gating_func", 2),
    ("nemochonk.moe_latent_size", Config::LATENT),
    ("nemochonk.attention.indexer.head_count", Config::IDX_HEADS),
    ("nemochonk.attention.indexer.key_length", Config::IDX_DIM),
    ("nemochonk.attention.indexer.top_k", Config::IDX_TOP_K),
    ("nemochonk.ssm.conv_kernel", Config::GDP_CONV),
    ("nemochonk.ssm.group_count", Config::GDP_HEADS),
    ("nemochonk.ssm.state_size", Config::GDP_KEY),
    ("nemochonk.ssm.time_step_rank", Config::GDP_HEADS),
    ("nemochonk.ssm.inner_size", Config::GDP_INNER),
    ("nemochonk.hyper_connection.count", Config::STREAMS),
];

/// Checks the keys the trunk and the sidecar share and reads what each of
/// `count` blocks consists of (`ReadCommon`).
fn read_blocks(gguf: &Gguf<'_>, count: u32) -> Result<Vec<BlockKind>, String> {
    if gguf.string("general.architecture") != Some(b"nemochonk") {
        return Err("not a nemochonk GGUF".to_owned());
    }
    for (key, expected) in FIXED_KEYS {
        if gguf.u64(key) != Some(u64::from(expected)) {
            return Err(format!("nemochonk: {key} must be {expected}"));
        }
    }
    if gguf.metadata("nemochonk.ssm.decay_min").is_some() {
        return Err("nemochonk: ssm.decay_min is not supported".to_owned());
    }
    if gguf.string("nemochonk.router_bias_space") != Some(b"score") {
        return Err("nemochonk: router_bias_space must be score".to_owned());
    }
    if gguf.bool("nemochonk.expert_weights_norm") != Some(true) {
        return Err("nemochonk: expert_weights_norm must be true".to_owned());
    }
    let array = |key| {
        per_block(gguf, key, count as usize)
            .ok_or("nemochonk: per-block arrays missing or misshapen")
    };
    let kv = array("nemochonk.attention.head_count_kv")?;
    let ff = array("nemochonk.feed_forward_length")?;
    let ff_expert = array("nemochonk.expert_feed_forward_length")?;
    std::iter::zip(kv, std::iter::zip(ff, ff_expert))
        .enumerate()
        .map(|(block, (kv, (ff, ff_expert)))| {
            let refused = |what| format!("nemochonk: block {block} {what}");
            let mixer = match kv {
                0 => Mixer::Gdp,
                1 => Mixer::Mqa,
                _ => return Err(refused("has an unsupported KV head count")),
            };
            let ffn = match (ff, ff_expert) {
                (0, 0) => Ffn::None,
                (DENSE_FF, 0) => Ffn::Dense,
                (0, EXPERT_FF) => Ffn::Moe,
                (0, _) | (_, 0) => return Err(refused("has an unsupported FFN size")),
                _ => return Err(refused("has both a dense FFN and experts")),
            };
            Ok(BlockKind { mixer, ffn })
        })
        .collect()
}

// The FFN sizes as the per-block arrays hold them.
const DENSE_FF: i64 = Config::DENSE_FF as i64;
const EXPERT_FF: i64 = Config::EXPERT_FF as i64;

/// An integer array of `count` entries, or a scalar for every block
/// (`ReadArray`).
fn per_block(gguf: &Gguf<'_>, key: &str, count: usize) -> Option<Vec<i64>> {
    let values = match gguf.metadata(key)? {
        Value::IntArray(values) => values.clone(),
        Value::UIntArray(values) => values.iter().map(|&value| value as i64).collect(),
        Value::UInt(value) => vec![*value as i64; count],
        Value::Int(value) => vec![*value; count],
        _ => return None,
    };
    (values.len() == count).then_some(values)
}
