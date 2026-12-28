//! The tensors of a NemoChonk GGUF, the trunk and the MTP sidecar's block
//! (`nemochonk_weights.{hpp,cpp}`): each is found by name in the file's
//! shards and checked for its storage type and shape. Binding reads headers
//! only, so it is also the probe: a file the probe accepts is a file the
//! loader accepts. Payloads stay in the mapping.
//!
//! What a block does not have is absent from its type, where C++ leaves null
//! pointers.

use barekrnl_formats::GgmlType;
use barekrnl_formats::gguf::{Gguf, Tensor};

use crate::config::{Config, Ffn, Mixer};

/// A checked tensor and where its bytes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorRef {
    pub ty: GgmlType,
    /// GGUF order: `ne[0]` is the contiguous (input) dimension. Unused
    /// dimensions are 1.
    pub ne: [u64; 3],
    /// Which file of the GGUF set holds it.
    pub shard: usize,
    /// Byte offset in that file.
    pub offset: usize,
    pub size_bytes: usize,
}

impl TensorRef {
    pub fn elements(&self) -> u64 {
        self.ne.iter().product()
    }
}

/// Gated DeltaProduct of a recurrent block (`GdpWeights`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdpWeights {
    // Q8_0.
    pub q: TensorRef,
    pub k: TensorRef,
    pub v: TensorRef,
    pub gate: TensorRef,
    pub out: TensorRef,
    pub alpha: TensorRef,
    pub beta: TensorRef,
    // F32.
    /// (4, 16896)
    pub conv: TensorRef,
    pub a: TensorRef,
    pub dt_bias: TensorRef,
    pub norm: TensorRef,
}

/// Sparse multi-query attention and its indexer (`MqaWeights`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MqaWeights {
    // Q8_0.
    pub q: TensorRef,
    pub k: TensorRef,
    pub v: TensorRef,
    pub out: TensorRef,
    pub idx_k: TensorRef,
    pub idx_q_b: TensorRef,
    // F32.
    /// (128)
    pub idx_k_norm: TensorRef,
    pub idx_k_norm_b: TensorRef,
    /// (3072)
    pub idx_q_norm: TensorRef,
    pub idx_q_norm_b: TensorRef,
    /// (3072, 4)
    pub idx_proj: TensorRef,
}

/// Latent mixture of experts with one shared expert (`MoeWeights`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeWeights {
    /// (3072, 512), F32
    pub router: TensorRef,
    /// (512), F32
    pub router_bias: TensorRef,
    /// Q8_0
    pub latent_down: TensorRef,
    /// Q8_0
    pub latent_up: TensorRef,
    /// (768), F32
    pub routed_norm: TensorRef,
    /// (3072), F32
    pub pre_exp_norm: TensorRef,
    /// MXFP4
    pub up_exps: TensorRef,
    /// MXFP4
    pub down_exps: TensorRef,
    /// Q8_0
    pub up_shexp: TensorRef,
    /// Q8_0
    pub down_shexp: TensorRef,
}

/// The hyper-connection mixers of a sub-layer, F32 (`HcWeights`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HcWeights {
    /// (3)
    pub read: TensorRef,
    /// (3)
    pub write: TensorRef,
    /// (3, 3)
    pub mix: TensorRef,
}

/// The mixer of a trunk block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MixerWeights {
    Gdp(GdpWeights),
    Mqa(MqaWeights),
}

/// The layers of a trunk block's feed-forward.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfnLayers {
    /// Q8_0 (`DenseWeights`).
    Dense { up: TensorRef, down: TensorRef },
    Moe {
        /// (3), F32: the stream weights of the routed experts' input.
        hc_read: TensorRef,
        moe: Box<MoeWeights>,
    },
}

/// The feed-forward of a trunk block that has one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfnWeights {
    pub norm: TensorRef,
    pub hc: HcWeights,
    pub layers: FfnLayers,
}

/// One trunk block (`BlockWeights`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockWeights {
    pub attn_norm: TensorRef,
    pub hc_attn: HcWeights,
    pub mixer: MixerWeights,
    pub ffn: Option<FfnWeights>,
}

/// Every trunk tensor (`TrunkWeights`).
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkWeights {
    pub config: Config,
    /// (3072, 262144), Q8_0
    pub token_embd: TensorRef,
    /// (3072, 262144), Q8_0
    pub output: TensorRef,
    pub output_norm: TensorRef,
    /// (3), F32: the stream weights of the output head's input.
    pub hc_head_read: TensorRef,
    /// One per [`Config::blocks`].
    pub blocks: Vec<BlockWeights>,
}

impl TrunkWeights {
    /// Binds the trunk whose headers are `shards` (`TrunkWeights::Bind`). The
    /// error names the first tensor that is missing or of a type or shape the
    /// engine does not implement.
    pub fn bind(shards: &[Gguf<'_>]) -> Result<Self, String> {
        let config = Config::from_gguf(first_shard(shards)?)?;
        let binder = Binder { shards };
        Ok(Self {
            token_embd: binder.q8("token_embd.weight", [Config::EMBD, Config::VOCAB])?,
            output: binder.q8("output.weight", [Config::EMBD, Config::VOCAB])?,
            output_norm: binder.f32("output_norm.weight", &[Config::EMBD])?,
            hc_head_read: binder.f32("hc_head_read.weight", &[Config::STREAMS])?,
            blocks: std::iter::zip(0.., &config.blocks)
                .map(|(index, kind)| {
                    let block = BlockBinder { binder, index };
                    Ok(BlockWeights {
                        attn_norm: block.f32("attn_norm.weight", &[Config::EMBD])?,
                        hc_attn: block.hyper_connection("attn")?,
                        mixer: match kind.mixer {
                            Mixer::Gdp => MixerWeights::Gdp(block.gdp()?),
                            Mixer::Mqa => MixerWeights::Mqa(block.mqa()?),
                        },
                        ffn: block.ffn(kind.ffn)?,
                    })
                })
                .collect::<Result<_, String>>()?,
            config,
        })
    }
}

/// The MTP head of the sidecar (`MtpWeights`): a sparse MQA + MoE block
/// without hyper-connections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpWeights {
    /// (6144, 3072), Q8_0
    pub eh_proj: TensorRef,
    pub enorm: TensorRef,
    pub hnorm: TensorRef,
    pub shared_head_norm: TensorRef,
    pub attn_norm: TensorRef,
    pub mqa: MqaWeights,
    pub ffn_norm: TensorRef,
    pub moe: MoeWeights,
}

impl MtpWeights {
    /// Binds the sidecar's MTP block for the trunk `trunk`
    /// (`MtpWeights::Bind`). The sidecar's `token_embd` and `output`
    /// duplicate the trunk's and are not used.
    pub fn bind(shards: &[Gguf<'_>], trunk: &Config) -> Result<Self, String> {
        trunk.check_mtp(first_shard(shards)?)?;
        let block = BlockBinder {
            binder: Binder { shards },
            index: trunk.n_layers,
        };
        Ok(Self {
            eh_proj: block.q8("nextn.eh_proj.weight", [2 * Config::EMBD, Config::EMBD])?,
            enorm: block.f32("nextn.enorm.weight", &[Config::EMBD])?,
            hnorm: block.f32("nextn.hnorm.weight", &[Config::EMBD])?,
            shared_head_norm: block.f32("nextn.shared_head_norm.weight", &[Config::EMBD])?,
            attn_norm: block.f32("attn_norm.weight", &[Config::EMBD])?,
            mqa: block.mqa()?,
            ffn_norm: block.f32("ffn_norm.weight", &[Config::EMBD])?,
            moe: block.moe()?,
        })
    }
}

/// The shard that holds the metadata of the set.
fn first_shard<'g, 'a>(shards: &'g [Gguf<'a>]) -> Result<&'g Gguf<'a>, String> {
    shards
        .first()
        .ok_or_else(|| "empty GGUF shard set".to_owned())
}

/// Finds and checks tensors by name (`Binder`).
#[derive(Clone, Copy)]
struct Binder<'s, 'a> {
    shards: &'s [Gguf<'a>],
}

impl<'s, 'a> Binder<'s, 'a> {
    fn find(&self, name: &str) -> Option<(usize, &'s Tensor<'a>)> {
        self.shards
            .iter()
            .enumerate()
            .find_map(|(shard, gguf)| Some((shard, gguf.tensor(name)?)))
    }

    /// The tensor `name` of type `ty` and dimensions `dims` (`Get`); trailing
    /// dimensions of 1 in the file are ignored. C++ also refuses a tensor
    /// without data, which its reader keeps for types it cannot size;
    /// [`Gguf`] opens no file that holds one.
    fn get(&self, name: &str, ty: GgmlType, dims: &[u32]) -> Result<TensorRef, String> {
        let (shard, tensor) = self
            .find(name)
            .ok_or_else(|| format!("nemochonk: missing tensor {name}"))?;
        if tensor.ty != ty {
            return Err(format!(
                "nemochonk: {name} is {}, expected {}",
                tensor.ty.name(),
                ty.name()
            ));
        }
        let (kept, trailing) = tensor.dims.split_at(tensor.dims.len().min(dims.len()));
        let same = kept
            .iter()
            .copied()
            .eq(dims.iter().map(|&dim| u64::from(dim)));
        if !same || trailing.iter().any(|&dim| dim != 1) {
            return Err(format!("nemochonk: {name} has an unexpected shape"));
        }
        let mut ne = [1; 3];
        for (ne, &dim) in std::iter::zip(&mut ne, kept) {
            *ne = dim;
        }
        Ok(TensorRef {
            ty,
            ne,
            shard,
            offset: tensor.offset,
            size_bytes: tensor.bytes,
        })
    }

    fn q8(&self, name: &str, dims: [u32; 2]) -> Result<TensorRef, String> {
        self.get(name, GgmlType::Q8_0, &dims)
    }

    fn f32(&self, name: &str, dims: &[u32]) -> Result<TensorRef, String> {
        self.get(name, GgmlType::F32, dims)
    }
}

/// Binds the tensors of block `index`, named `blk.<index>.<leaf>`.
struct BlockBinder<'s, 'a> {
    binder: Binder<'s, 'a>,
    index: u32,
}

impl BlockBinder<'_, '_> {
    fn name(&self, leaf: &str) -> String {
        format!("blk.{}.{leaf}", self.index)
    }

    fn q8(&self, leaf: &str, dims: [u32; 2]) -> Result<TensorRef, String> {
        self.binder.q8(&self.name(leaf), dims)
    }

    fn f32(&self, leaf: &str, dims: &[u32]) -> Result<TensorRef, String> {
        self.binder.f32(&self.name(leaf), dims)
    }

    fn mxfp4(&self, leaf: &str, dims: [u32; 3]) -> Result<TensorRef, String> {
        self.binder.get(&self.name(leaf), GgmlType::Mxfp4, &dims)
    }

    /// `BindHc`.
    fn hyper_connection(&self, stem: &str) -> Result<HcWeights, String> {
        const STREAMS: u32 = Config::STREAMS;
        Ok(HcWeights {
            read: self.f32(&format!("hc_{stem}_read.weight"), &[STREAMS])?,
            write: self.f32(&format!("hc_{stem}_write.weight"), &[STREAMS])?,
            mix: self.f32(&format!("hc_{stem}_mix.weight"), &[STREAMS, STREAMS])?,
        })
    }

    /// `BindMqa`.
    fn mqa(&self) -> Result<MqaWeights, String> {
        const EMBD: u32 = Config::EMBD;
        const IDX_DIM: u32 = Config::IDX_DIM;
        Ok(MqaWeights {
            q: self.q8("attn_q.weight", [EMBD, Config::Q])?,
            k: self.q8("attn_k.weight", [EMBD, Config::HEAD_DIM])?,
            v: self.q8("attn_v.weight", [EMBD, Config::HEAD_DIM])?,
            out: self.q8("attn_output.weight", [Config::Q, EMBD])?,
            idx_k: self.q8("indexer.attn_k.weight", [EMBD, IDX_DIM])?,
            idx_q_b: self.q8(
                "indexer.attn_q_b.weight",
                [EMBD, IDX_DIM * Config::IDX_HEADS],
            )?,
            idx_k_norm: self.f32("indexer.k_norm.weight", &[IDX_DIM])?,
            idx_k_norm_b: self.f32("indexer.k_norm.bias", &[IDX_DIM])?,
            idx_q_norm: self.f32("indexer.q_norm.weight", &[EMBD])?,
            idx_q_norm_b: self.f32("indexer.q_norm.bias", &[EMBD])?,
            idx_proj: self.f32("indexer.proj.weight", &[EMBD, Config::IDX_HEADS])?,
        })
    }

    /// `BindGdp`.
    fn gdp(&self) -> Result<GdpWeights, String> {
        const EMBD: u32 = Config::EMBD;
        const HEADS: u32 = Config::GDP_HEADS;
        const INNER: u32 = Config::GDP_INNER;
        Ok(GdpWeights {
            q: self.q8("attn_q.weight", [EMBD, Config::GDP_Q])?,
            k: self.q8("attn_k.weight", [EMBD, Config::GDP_K])?,
            v: self.q8("attn_v.weight", [EMBD, Config::GDP_V])?,
            gate: self.q8("attn_gate.weight", [EMBD, INNER])?,
            out: self.q8("attn_output.weight", [INNER, EMBD])?,
            alpha: self.q8("ssm_alpha.weight", [EMBD, HEADS])?,
            beta: self.q8("ssm_beta.weight", [EMBD, Config::GDP_BETA])?,
            conv: self.f32(
                "ssm_conv1d.weight",
                &[Config::GDP_CONV, Config::GDP_CHANNELS],
            )?,
            a: self.f32("ssm_a.weight", &[HEADS])?,
            dt_bias: self.f32("ssm_dt.bias", &[HEADS])?,
            norm: self.f32("ssm_norm.weight", &[INNER])?,
        })
    }

    /// The feed-forward of kind `ffn` with its norm and hyper-connections.
    fn ffn(&self, ffn: Ffn) -> Result<Option<FfnWeights>, String> {
        if ffn == Ffn::None {
            return Ok(None);
        }
        const EMBD: u32 = Config::EMBD;
        Ok(Some(FfnWeights {
            norm: self.f32("ffn_norm.weight", &[EMBD])?,
            hc: self.hyper_connection("ffn")?,
            layers: if ffn == Ffn::Dense {
                FfnLayers::Dense {
                    up: self.q8("ffn_up.weight", [EMBD, Config::DENSE_FF])?,
                    down: self.q8("ffn_down.weight", [Config::DENSE_FF, EMBD])?,
                }
            } else {
                FfnLayers::Moe {
                    hc_read: self.f32("hc_moe_read.weight", &[Config::STREAMS])?,
                    moe: Box::new(self.moe()?),
                }
            },
        }))
    }

    /// `BindMoe`.
    fn moe(&self) -> Result<MoeWeights, String> {
        const EMBD: u32 = Config::EMBD;
        const LATENT: u32 = Config::LATENT;
        const EXPERTS: u32 = Config::EXPERTS;
        const EXPERT_FF: u32 = Config::EXPERT_FF;
        Ok(MoeWeights {
            router: self.f32("ffn_gate_inp.weight", &[EMBD, EXPERTS])?,
            router_bias: self.f32("exp_probs_b.bias", &[EXPERTS])?,
            latent_down: self.q8("ffn_latent_down.weight", [EMBD, LATENT])?,
            latent_up: self.q8("ffn_latent_up.weight", [LATENT, EMBD])?,
            routed_norm: self.f32("ffn_routed_norm.weight", &[LATENT])?,
            // The MTP head's routed experts read it too, so the sidecar must
            // hold it as the trunk does.
            pre_exp_norm: self.f32("ffn_pre_exp_norm.weight", &[EMBD])?,
            up_exps: self.mxfp4("ffn_up_exps.weight", [LATENT, EXPERT_FF, EXPERTS])?,
            down_exps: self.mxfp4("ffn_down_exps.weight", [EXPERT_FF, LATENT, EXPERTS])?,
            up_shexp: self.q8("ffn_up_shexp.weight", [EMBD, EXPERT_FF])?,
            down_shexp: self.q8("ffn_down_shexp.weight", [EXPERT_FF, EMBD])?,
        })
    }
}
