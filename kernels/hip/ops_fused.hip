#include "common_wave32.hiph"

// Fused RMSNorm (FP32 accum), Residual+RMSNorm, RoPE (FP32 trig), SwiGLU/GeGLU, and MoE Top-K Route.

extern "C" __global__ __launch_bounds__(256)
void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int cols,
    float eps,
    int unit_offset
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* orow = out + static_cast<size_t>(r) * cols;

    __shared__ float s_red[8];
    float sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) {
        float v = xr[c];
        sq = __builtin_fmaf(v, v, sq);
    }
    float mean_sq = block_sum_f32<256>(sq, s_red) / static_cast<float>(cols);
    float inv_rms = rsqrtf(mean_sq + eps);
    for (int c = threadIdx.x; c < cols; c += 256) {
        float wt = unit_offset ? (1.0f + w[c]) : w[c];
        orow[c] = xr[c] * inv_rms * wt;
    }
}

extern "C" __global__ __launch_bounds__(256)
void residual_rmsnorm_f32(
    float* __restrict__ residual,
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ out,
    int rows,
    int cols,
    float eps,
    int unit_offset
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* res_r = residual + static_cast<size_t>(r) * cols;
    const float* del_r = delta + static_cast<size_t>(r) * cols;
    float* out_r = out + static_cast<size_t>(r) * cols;

    __shared__ float s_red[8];
    float sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) {
        float v = res_r[c] + del_r[c];
        res_r[c] = v;
        sq = __builtin_fmaf(v, v, sq);
    }
    float mean_sq = block_sum_f32<256>(sq, s_red) / static_cast<float>(cols);
    float inv_rms = rsqrtf(mean_sq + eps);
    for (int c = threadIdx.x; c < cols; c += 256) {
        float wt = unit_offset ? (1.0f + w[c]) : w[c];
        out_r[c] = res_r[c] * inv_rms * wt;
    }
}

extern "C" __global__ __launch_bounds__(256)
void rope_fp32(
    float* __restrict__ qk, // [num_tokens, num_heads, head_dim]
    const int* __restrict__ positions,
    int num_tokens,
    int num_heads,
    int head_dim,
    int rotary_dim,
    float theta,
    float yarn_factor,
    float yarn_mscale,
    int interleaved
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= num_tokens || h >= num_heads) return;

    const int half = rotary_dim >> 1;
    const int tid = threadIdx.x;
    if (tid >= half) return;

    float* vec = qk + (static_cast<size_t>(t) * num_heads + h) * head_dim;
    float pos_scaled = static_cast<float>(positions[t]) / fmaxf(yarn_factor, 1.0f);
    float freq = powf(theta, -static_cast<float>(2 * tid) / static_cast<float>(rotary_dim));
    float angle = pos_scaled * freq;
    float sin_v, cos_v;
    sincosf(angle, &sin_v, &cos_v);
    cos_v *= yarn_mscale;
    sin_v *= yarn_mscale;

    if (interleaved) {
        float x0 = vec[2 * tid];
        float x1 = vec[2 * tid + 1];
        vec[2 * tid] = x0 * cos_v - x1 * sin_v;
        vec[2 * tid + 1] = x0 * sin_v + x1 * cos_v;
    } else {
        float x0 = vec[tid];
        float x1 = vec[tid + half];
        vec[tid] = x0 * cos_v - x1 * sin_v;
        vec[tid + half] = x0 * sin_v + x1 * cos_v;
    }
}

extern "C" __global__ __launch_bounds__(256)
void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total_elems
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total_elems) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

extern "C" __global__ __launch_bounds__(256)
void geglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total_elems
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total_elems) {
        float g = gate[i];
        const float k = 0.7978845608f; // sqrt(2/pi)
        float gelu = 0.5f * g * (1.0f + tanhf(k * (g + 0.044715f * g * g * g)));
        out[i] = gelu * up[i];
    }
}
