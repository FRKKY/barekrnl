#include "common_wave32.hiph"

// FP32-state Gated DeltaNet & Mamba-2 recurrent kernels with O(1) snapshot/rollback support.

extern "C" __global__ __launch_bounds__(256)
void gdn_step_verify_f32(
    float* __restrict__ state_active,   // [num_v_heads, dk, dv]
    float* __restrict__ state_snapshot, // [num_v_heads, dk, dv]
    const float* __restrict__ q,        // [num_v_heads, dk]
    const float* __restrict__ k,        // [num_v_heads, dk]
    const float* __restrict__ v,        // [num_v_heads, dv]
    const float* __restrict__ alpha,    // [num_v_heads]
    const float* __restrict__ beta,     // [num_v_heads]
    float* __restrict__ out,            // [num_v_heads, dv]
    int num_v_heads,
    int dk,
    int dv,
    int mode // 0 = advance (snapshot -> active), 1 = snapshot active, 2 = rollback active <- snapshot
) {
    const int head = blockIdx.x;
    if (head >= num_v_heads) return;

    const size_t head_elems = static_cast<size_t>(dk) * dv;
    float* s_act = state_active + head * head_elems;
    float* s_snp = state_snapshot + head * head_elems;

    if (mode == 1) {
        for (size_t idx = threadIdx.x; idx < head_elems; idx += 256) {
            s_snp[idx] = s_act[idx];
        }
        return;
    }
    if (mode == 2) {
        for (size_t idx = threadIdx.x; idx < head_elems; idx += 256) {
            s_act[idx] = s_snp[idx];
        }
        return;
    }

    const float a = alpha[head];
    const float b = beta[head];
    const float* qh = q + head * dk;
    const float* kh = k + head * dk;
    const float* vh = v + head * dv;
    float* oh = out + head * dv;

    // Each thread handles column j in 0..dv (dv <= 256)
    for (int j = threadIdx.x; j < dv; j += 256) {
        float pred = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float sij = s_act[i * dv + j] * a;
            s_act[i * dv + j] = sij;
            pred = __builtin_fmaf(sij, kh[i], pred);
        }
        float err = (vh[j] - pred) * b;
        float y = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float sij = __builtin_fmaf(kh[i], err, s_act[i * dv + j]);
            s_act[i * dv + j] = sij;
            y = __builtin_fmaf(sij, qh[i], y);
        }
        oh[j] = y;
    }
}
