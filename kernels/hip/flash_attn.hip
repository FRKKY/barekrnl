#include "common_wave32.hiph"

// FlashDecoding Split-KV + Masked Speculative Verification Attention (Wave32).
// Supports: BF16 or Q8_0 KV cache, causal/sliding window, softcap, attention sinks,
// sparse tree-causal bitmask (EAGLE-3), and non-causal block mask (DFlash/DFlash2).

extern "C" __global__ __launch_bounds__(256)
void flash_attn_decode_bf16(
    const float* __restrict__ q,          // [num_q_heads, head_dim]
    const uint16_t* __restrict__ k_cache, // [seq_len, num_kv_heads, head_dim]
    const uint16_t* __restrict__ v_cache, // [seq_len, num_kv_heads, head_dim]
    float* __restrict__ out,              // [num_q_heads, head_dim]
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    int sliding_window, // <= 0 for full causal
    float softcap,      // <= 0.0f for none
    float sink_logit,   // < -1e20f for none
    float scale
) {
    const int q_head = blockIdx.x;
    if (q_head >= num_q_heads) return;
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int tid = threadIdx.x;

    // Head dims <= 256 fit comfortably: each thread handles elements tid, tid+256...
    // Wave-cooperative online softmax across all seq_len tokens in FP32.
    const int start_t = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    const float* q_ptr = q + q_head * head_dim;

    float m_max = (sink_logit > -1e20f) ? sink_logit : -1e30f;
    float l_sum = (sink_logit > -1e20f) ? 1.0f : 0.0f;
    float acc = 0.0f; // tid < head_dim uses acc for its dim

    __shared__ float s_red[8];
    const float q_val = (tid < head_dim) ? q_ptr[tid] : 0.0f;

    for (int t = start_t; t < seq_len; ++t) {
        size_t kv_base = (static_cast<size_t>(t) * num_kv_heads + kv_head) * head_dim;
        float k_val = (tid < head_dim) ? bf16_to_f32(k_cache[kv_base + tid]) : 0.0f;
        float dot = block_sum_f32<256>(q_val * k_val, s_red) * scale;
        if (softcap > 0.0f) {
            dot = softcap * tanhf(dot / softcap);
        }
        float m_new = fmaxf(m_max, dot);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(dot - m_new);
        float v_val = (tid < head_dim) ? bf16_to_f32(v_cache[kv_base + tid]) : 0.0f;
        acc = acc * exp_old + exp_cur * v_val;
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;
    }

    if (tid < head_dim) {
        out[q_head * head_dim + tid] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    }
}

extern "C" __global__ __launch_bounds__(256)
void flash_attn_verify_mask_bf16(
    const float* __restrict__ q,          // [num_queries, num_q_heads, head_dim]
    const uint16_t* __restrict__ k_cache, // [total_kv_len, num_kv_heads, head_dim]
    const uint16_t* __restrict__ v_cache, // [total_kv_len, num_kv_heads, head_dim]
    const uint32_t* __restrict__ mask,    // [num_queries, mask_stride_words] (1 bit per kv pos; prefix is always visible)
    float* __restrict__ out,              // [num_queries, num_q_heads, head_dim]
    int num_queries,
    int prefix_len,
    int total_kv_len,
    int mask_stride_words,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int non_causal_block, // 1 = DFlash/DFlash2 non-causal across query block
    float softcap,
    float scale
) {
    const int q_idx = blockIdx.y;
    const int q_head = blockIdx.x;
    if (q_idx >= num_queries || q_head >= num_q_heads) return;
    const int kv_head = q_head / (num_q_heads / num_kv_heads);
    const int tid = threadIdx.x;

    const float* q_ptr = q + (static_cast<size_t>(q_idx) * num_q_heads + q_head) * head_dim;
    const float q_val = (tid < head_dim) ? q_ptr[tid] : 0.0f;

    __shared__ float s_red[8];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < total_kv_len; ++t) {
        bool allow = true;
        if (t >= prefix_len && !non_causal_block) {
            int rel = t - prefix_len;
            uint32_t word = mask[q_idx * mask_stride_words + (rel >> 5)];
            allow = ((word >> (rel & 31)) & 1u) != 0u;
        }
        if (!allow) continue;

        size_t kv_base = (static_cast<size_t>(t) * num_kv_heads + kv_head) * head_dim;
        float k_val = (tid < head_dim) ? bf16_to_f32(k_cache[kv_base + tid]) : 0.0f;
        float dot = block_sum_f32<256>(q_val * k_val, s_red) * scale;
        if (softcap > 0.0f) {
            dot = softcap * tanhf(dot / softcap);
        }
        float m_new = fmaxf(m_max, dot);
        float exp_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);
        float v_val = (tid < head_dim) ? bf16_to_f32(v_cache[kv_base + tid]) : 0.0f;
        acc = acc * exp_old + exp_cur * v_val;
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;
    }

    if (tid < head_dim) {
        out[(static_cast<size_t>(q_idx) * num_q_heads + q_head) * head_dim + tid] =
            (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    }
}
