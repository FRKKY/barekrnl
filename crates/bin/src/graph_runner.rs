use barekrnl_amd::qwen4_model::Qwen4TextConfig;
use barekrnl_core::graph::{ExecutionQueue, HybridGraphSpec, ModelGraph};

/// Compiles the hardware-neutral `ModelGraph` for any Qwen4-like GDN+QSA+MoE checkpoint.
pub fn build_qwen4_graph(cfg: &Qwen4TextConfig) -> ModelGraph {
    let layer_is_qsa: Vec<bool> = (0..cfg.num_hidden_layers)
        .map(|l| cfg.layer_types.get(l).is_some_and(|t| t == "full_attention"))
        .collect();
    ModelGraph::build_hybrid_qwen4(&HybridGraphSpec {
        model_family: "qwen4-hybrid-moe",
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        layer_is_qsa: &layer_is_qsa,
        ple_target_layer: cfg.ple_layer_ids.first().map(|id| id.saturating_sub(1)),
        v_heads: cfg.linear_num_value_heads,
        dk: cfg.linear_key_head_dim,
        dv: cfg.linear_value_head_dim,
        compress_ratio: cfg.indexer_compress_ratio,
        indexer_budget: cfg.indexer_budget,
        num_experts: cfg.num_experts,
        top_k: cfg.num_experts_per_tok,
    })
}

/// Returns `(total_ops, primary_ops, aux_ops)` scheduled across the dual GPU queues.
pub fn queue_op_counts(graph: &ModelGraph) -> (usize, usize, usize) {
    let primary = graph
        .ops
        .iter()
        .filter(|(q, _)| *q == ExecutionQueue::PrimaryStream)
        .count();
    let aux = graph
        .ops
        .iter()
        .filter(|(q, _)| *q == ExecutionQueue::AuxStateStream)
        .count();
    (graph.ops.len(), primary, aux)
}
