use serde::{Deserialize, Serialize};

/// Model- & format-agnostic tensor encoding identifier.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightFormat {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
    Q8_64 = 3,
    Q8_32Packed = 4,
    Exl3Trellis = 5,
    Fp8E4M3Fn = 6,
    Nvfp4E2m1 = 7,
    Nvfp4PlaneH = 8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionQueue {
    /// Primary linear/MoE/HC streaming queue (`stream`).
    PrimaryStream = 0,
    /// High-priority asynchronous state/attention queue (`aux_stream`).
    AuxStateStream = 1,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GraphLayerOp {
    PleInject { target_layer: usize },
    HcRead { layer: usize, has_inject: bool },
    HcWrite { layer: usize, is_moe: bool },
    DenseGroupProj { layer: usize, name: String, num_projs: usize, split_k: usize },
    GdnRecurrence { layer: usize, v_heads: usize, dk: usize, dv: usize, overlap_with_z: bool },
    QsaIndexerAttend { layer: usize, compress_ratio: usize, budget: usize },
    GqaAttend { layer: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize },
    MoeRouteAndCompute { layer: usize, num_experts: usize, top_k: usize, has_shared: bool },
    FinalLmHeadArgmax { vocab_size: usize },
}

/// Flat device-resident task descriptor for persistent multi-architecture work queues.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct TaskDescriptor {
    pub op_kind: u32,
    pub weight_fmt: u32,
    pub layer_idx: u32,
    pub aux_flags: u32,
    pub w_ptr: u64,
    pub x_ptr: u64,
    pub y_ptr: u64,
    pub scale_ptr: u64,
    pub extra_ptr: u64,
    pub in_dim: i32,
    pub out_dim: i32,
    pub param0: i32,
    pub param1: i32,
}

/// Compiled execution graph describing any dense, MoE, GDN+QSA hybrid, or GQA transformer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGraph {
    pub model_family: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub ops: Vec<(ExecutionQueue, GraphLayerOp)>,
}

/// Configuration parameters for constructing a hybrid GDN+QSA execution graph.
pub struct HybridGraphSpec<'a> {
    pub model_family: &'a str,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layer_is_qsa: &'a [bool],
    pub ple_target_layer: Option<usize>,
    pub v_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub compress_ratio: usize,
    pub indexer_budget: usize,
    pub num_experts: usize,
    pub top_k: usize,
}

impl ModelGraph {
    pub fn build_hybrid_qwen4(spec: &HybridGraphSpec<'_>) -> Self {
        let mut ops = Vec::with_capacity(spec.layer_is_qsa.len() * 6 + 2);
        for (l, &is_qsa) in spec.layer_is_qsa.iter().enumerate() {
            if spec.ple_target_layer == Some(l) {
                ops.push((ExecutionQueue::PrimaryStream, GraphLayerOp::PleInject { target_layer: l }));
            }
            ops.push((ExecutionQueue::PrimaryStream, GraphLayerOp::HcRead { layer: l, has_inject: true }));
            if is_qsa {
                ops.push((
                    ExecutionQueue::PrimaryStream,
                    GraphLayerOp::DenseGroupProj { layer: l, name: "qsa_in".into(), num_projs: 4, split_k: 1 },
                ));
                ops.push((
                    ExecutionQueue::AuxStateStream,
                    GraphLayerOp::QsaIndexerAttend {
                        layer: l,
                        compress_ratio: spec.compress_ratio,
                        budget: spec.indexer_budget,
                    },
                ));
                ops.push((
                    ExecutionQueue::PrimaryStream,
                    GraphLayerOp::DenseGroupProj { layer: l, name: "qsa_o".into(), num_projs: 1, split_k: 4 },
                ));
            } else {
                // Break dependency: run `in_proj_ab + in_proj_qkv` -> overlap `GdnRecurrence` on AuxStateStream with `in_proj_z` on PrimaryStream!
                ops.push((
                    ExecutionQueue::PrimaryStream,
                    GraphLayerOp::DenseGroupProj { layer: l, name: "gdn_ab_qkv".into(), num_projs: 2, split_k: 2 },
                ));
                ops.push((
                    ExecutionQueue::AuxStateStream,
                    GraphLayerOp::GdnRecurrence {
                        layer: l,
                        v_heads: spec.v_heads,
                        dk: spec.dk,
                        dv: spec.dv,
                        overlap_with_z: true,
                    },
                ));
                ops.push((
                    ExecutionQueue::PrimaryStream,
                    GraphLayerOp::DenseGroupProj { layer: l, name: "gdn_z_while_rec".into(), num_projs: 1, split_k: 2 },
                ));
                ops.push((
                    ExecutionQueue::PrimaryStream,
                    GraphLayerOp::DenseGroupProj { layer: l, name: "gdn_out".into(), num_projs: 1, split_k: 4 },
                ));
            }
            ops.push((
                ExecutionQueue::PrimaryStream,
                GraphLayerOp::HcRead { layer: l, has_inject: true },
            ));
            ops.push((
                ExecutionQueue::PrimaryStream,
                GraphLayerOp::MoeRouteAndCompute {
                    layer: l,
                    num_experts: spec.num_experts,
                    top_k: spec.top_k,
                    has_shared: true,
                },
            ));
        }
        ops.push((
            ExecutionQueue::PrimaryStream,
            GraphLayerOp::HcRead { layer: spec.layer_is_qsa.len(), has_inject: false },
        ));
        ops.push((
            ExecutionQueue::PrimaryStream,
            GraphLayerOp::FinalLmHeadArgmax { vocab_size: spec.vocab_size },
        ));
        Self {
            model_family: spec.model_family.to_string(),
            hidden_size: spec.hidden_size,
            num_layers: spec.layer_is_qsa.len(),
            vocab_size: spec.vocab_size,
            ops,
        }
    }
}
