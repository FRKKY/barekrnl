#include "common_wave32.hiph"

// Counter-based Philox-4x32-10 GPU PRNG + lossless Leviathan speculative verification
// (exact residual norm(max(0, p(v) - q(v))) on rejection).

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * ctr.x;
        uint64_t p1 = static_cast<uint64_t>(M1) * ctr.z;
        ctr = make_uint4(
            static_cast<uint32_t>(p1 >> 32) ^ ctr.y ^ key.x,
            static_cast<uint32_t>(p1),
            static_cast<uint32_t>(p0 >> 32) ^ ctr.w ^ key.y,
            static_cast<uint32_t>(p0)
        );
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u32_to_uniform01(uint32_t x) {
    return static_cast<float>(x >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int block_sample_from_probs(
    const float* row,
    const float* q_dist_opt, // null => standard softmax(row/T); non-null => residual norm(max(0, p - q))
    float gmax,
    float inv_t,
    float inv_psum,
    int vocab_size,
    float target_u,
    float* s_red,
    int* s_chosen
) {
    // Prefix-sum scan in chunks of 256 across vocab_size
    float running = 0.0f;
    if (threadIdx.x == 0) *s_chosen = vocab_size - 1;
    __syncthreads();

    for (int base = 0; base < vocab_size; base += 256) {
        int v = base + threadIdx.x;
        float w = 0.0f;
        if (v < vocab_size) {
            float p = expf((row[v] - gmax) * inv_t) * inv_psum;
            w = q_dist_opt ? fmaxf(0.0f, p - q_dist_opt[v]) : p;
        }
        // Inclusive wave scan
        const int lane = threadIdx.x & 31;
        const int wave_id = threadIdx.x >> 5;
        float w_scan = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up(w_scan, off, 32);
            if (lane >= off) w_scan += prev;
        }
        if (lane == 31) s_red[wave_id] = w_scan;
        __syncthreads();
        float wave_offset = 0.0f;
        for (int i = 0; i < wave_id; ++i) wave_offset += s_red[i];
        float chunk_total = 0.0f;
        for (int i = 0; i < 8; ++i) chunk_total += s_red[i];
        __syncthreads();

        float prev_cdf = running + wave_offset + (w_scan - w);
        float cur_cdf = prev_cdf + w;
        if (v < vocab_size && prev_cdf <= target_u && target_u < cur_cdf) {
            *s_chosen = v;
        }
        running += chunk_total;
        __syncthreads();
        if (running >= target_u) break;
    }
    return *s_chosen;
}

extern "C" __global__ __launch_bounds__(256)
void verify_block_greedy_or_stochastic(
    const float* __restrict__ target_logits, // [K + 1, vocab_size]
    const int* __restrict__ draft_tokens,    // [K]
    const float* __restrict__ draft_probs,   // [K, vocab_size] if temp > 0 (or [K] scalar q(d_tok) if full_q_dist == 0)
    int* __restrict__ out_accepted_tokens,   // [K + 1]
    int* __restrict__ out_accept_len,        // scalar [1]
    int k_len,
    int vocab_size,
    int full_q_dist,
    float temperature,
    uint64_t seed,
    uint64_t step_counter
) {
    if (blockIdx.x > 0) return;
    __shared__ float s_red[8];
    __shared__ int s_argmax[8];
    __shared__ float s_maxv[8];
    __shared__ int s_chosen;

    int accepted = 0;
    for (int pos = 0; pos < k_len; ++pos) {
        const float* row = target_logits + static_cast<size_t>(pos) * vocab_size;
        int d_tok = draft_tokens[pos];

        float lmax = -1e30f;
        int larg = 0;
        for (int v = threadIdx.x; v < vocab_size; v += 256) {
            float val = row[v];
            if (val > lmax) {
                lmax = val;
                larg = v;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(lmax, off, 32);
            int oa = __shfl_xor(larg, off, 32);
            if (ov > lmax || (ov == lmax && oa < larg)) {
                lmax = ov;
                larg = oa;
            }
        }
        if ((threadIdx.x & 31) == 0) {
            s_maxv[threadIdx.x >> 5] = lmax;
            s_argmax[threadIdx.x >> 5] = larg;
        }
        __syncthreads();
        float gmax = s_maxv[0];
        int garg = s_argmax[0];
        for (int w = 1; w < 8; ++w) {
            if (s_maxv[w] > gmax || (s_maxv[w] == gmax && s_argmax[w] < garg)) {
                gmax = s_maxv[w];
                garg = s_argmax[w];
            }
        }

        if (temperature <= 0.0f) {
            if (garg == d_tok) {
                if (threadIdx.x == 0) out_accepted_tokens[accepted] = d_tok;
                accepted++;
                continue;
            } else {
                if (threadIdx.x == 0) {
                    out_accepted_tokens[accepted] = garg;
                    *out_accept_len = accepted + 1;
                }
                return;
            }
        } else {
            float inv_t = 1.0f / temperature;
            float lsum = 0.0f;
            for (int v = threadIdx.x; v < vocab_size; v += 256) {
                lsum += expf((row[v] - gmax) * inv_t);
            }
            float inv_psum = 1.0f / fmaxf(block_sum_f32<256>(lsum, s_red), 1e-30f);
            float p_draft = expf((row[d_tok] - gmax) * inv_t) * inv_psum;
            const float* q_row = full_q_dist ? (draft_probs + static_cast<size_t>(pos) * vocab_size) : nullptr;
            float q_draft = fmaxf(full_q_dist ? q_row[d_tok] : draft_probs[pos], 1e-12f);

            uint4 rng = philox4x32_10(
                make_uint4(static_cast<uint32_t>(step_counter), static_cast<uint32_t>(pos), 0u, 0u),
                make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32))
            );
            float u = u32_to_uniform01(rng.x);
            if (u <= fminf(1.0f, p_draft / q_draft)) {
                if (threadIdx.x == 0) out_accepted_tokens[accepted] = d_tok;
                accepted++;
                continue;
            } else {
                // Exact residual resampling: norm(max(0, p(v) - q(v)))
                float res_sum = 0.0f;
                for (int v = threadIdx.x; v < vocab_size; v += 256) {
                    float p = expf((row[v] - gmax) * inv_t) * inv_psum;
                    float q = q_row ? q_row[v] : ((v == d_tok) ? q_draft : 0.0f);
                    res_sum += fmaxf(0.0f, p - q);
                }
                float total_res = block_sum_f32<256>(res_sum, s_red);
                int tok = garg;
                if (total_res > 1e-12f && q_row != nullptr) {
                    float target_u = u32_to_uniform01(rng.y) * total_res;
                    tok = block_sample_from_probs(row, q_row, gmax, inv_t, inv_psum, vocab_size, target_u, s_red, &s_chosen);
                } else {
                    float target_u = u32_to_uniform01(rng.y);
                    tok = block_sample_from_probs(row, nullptr, gmax, inv_t, inv_psum, vocab_size, target_u, s_red, &s_chosen);
                }
                if (threadIdx.x == 0) {
                    out_accepted_tokens[accepted] = tok;
                    *out_accept_len = accepted + 1;
                }
                return;
            }
        }
    }

    // All K tokens accepted -> emit bonus token from row K
    const float* bonus_row = target_logits + static_cast<size_t>(k_len) * vocab_size;
    float lmax = -1e30f;
    int larg = 0;
    for (int v = threadIdx.x; v < vocab_size; v += 256) {
        float val = bonus_row[v];
        if (val > lmax) {
            lmax = val;
            larg = v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(lmax, off, 32);
        int oa = __shfl_xor(larg, off, 32);
        if (ov > lmax || (ov == lmax && oa < larg)) {
            lmax = ov;
            larg = oa;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        s_maxv[threadIdx.x >> 5] = lmax;
        s_argmax[threadIdx.x >> 5] = larg;
    }
    __syncthreads();
    float gmax = s_maxv[0];
    int garg = s_argmax[0];
    for (int w = 1; w < 8; ++w) {
        if (s_maxv[w] > gmax || (s_maxv[w] == gmax && s_argmax[w] < garg)) {
            gmax = s_maxv[w];
            garg = s_argmax[w];
        }
    }

    int bonus_tok = garg;
    if (temperature > 0.0f) {
        float inv_t = 1.0f / temperature;
        float lsum = 0.0f;
        for (int v = threadIdx.x; v < vocab_size; v += 256) {
            lsum += expf((bonus_row[v] - gmax) * inv_t);
        }
        float inv_psum = 1.0f / fmaxf(block_sum_f32<256>(lsum, s_red), 1e-30f);
        uint4 rng = philox4x32_10(
            make_uint4(static_cast<uint32_t>(step_counter), static_cast<uint32_t>(k_len), 0u, 0u),
            make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32))
        );
        float target_u = u32_to_uniform01(rng.x);
        bonus_tok = block_sample_from_probs(bonus_row, nullptr, gmax, inv_t, inv_psum, vocab_size, target_u, s_red, &s_chosen);
    }

    if (threadIdx.x == 0) {
        out_accepted_tokens[accepted] = bonus_tok;
        *out_accept_len = accepted + 1;
    }
}
