//! Mistral 5 (NemoChonk Nano 95B-A7B) kernels (Gufo v0.44.0's
//! `crates/nemochonk/hip`). The launchers are generated from
//! `launch.toml`; the generated FFI calls are the crate's only `unsafe`.
//! [`sizes`] holds the kernels' fixed geometry, the matrix layouts and the
//! sizes of the scratch buffers the launch contracts take.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;

/// The kernels' fixed geometry (`hip/nemochonk_kernels.hpp`,
/// `hip/nemochonk_prefill.hpp`), the layouts of the repacked matrices and the
/// scratch sizes of `launch.toml`.
pub mod sizes {
    /// Hidden width and the streams of the hyper-connections.
    pub const EMBD: usize = 3072;
    pub const STREAMS: usize = 3;
    pub const STREAM_FLOATS: usize = STREAMS * EMBD;

    /// Gated delta-product mixer: heads, head and value width, output width.
    pub const GDP_HEADS: usize = 24;
    pub const GDP_OUT: usize = 1536;
    /// Channels of its short convolution (width 4) and the history rows
    /// `[3][16896]`.
    pub const GDP_CHANNELS: usize = 16896;
    pub const GDP_HIST_FLOATS: usize = 3 * GDP_CHANNELS;
    pub const GDP_CONV_W_FLOATS: usize = 4 * GDP_CHANNELS;
    /// The recurrent state `[24][64][128]`.
    pub const GDP_STATE_FLOATS: usize = 196_608;
    /// Betas and decays of one row (`gdp_prep`).
    pub const GDP_BETAS: usize = 72;
    /// A projection row: the conv channels, the gate, alpha and beta.
    pub const GDP_ROWS: usize = 18528;
    pub const GDP_GATE_OFF: usize = GDP_CHANNELS;
    pub const GDP_ALPHA_OFF: usize = 18432;
    pub const GDP_BETA_OFF: usize = 18456;

    /// A GDP block's log of a verification's rows (`gdp_settle`): 16 rows of
    /// projections, then of conv outputs, deltas and decays, from these
    /// values on; and the counters of `gdp_decode_fused`.
    pub const GDP_LOG_ROWS: usize = 16;
    pub const GDP_DELTA: usize = 4608;
    pub const GDP_LOG_CONV: usize = GDP_LOG_ROWS * GDP_ROWS;
    pub const GDP_LOG_DELTA: usize = GDP_LOG_CONV + GDP_LOG_ROWS * GDP_CHANNELS;
    pub const GDP_LOG_G: usize = GDP_LOG_DELTA + GDP_LOG_ROWS * GDP_DELTA;
    pub const GDP_LOG_FLOATS: usize = GDP_LOG_G + GDP_LOG_ROWS * GDP_HEADS;
    pub const GDP_SYNC_WORDS: usize = 26;
    /// The counters of `gdp_batch`.
    pub const GDP_BATCH_SYNC_WORDS: usize = 59;

    /// Attention: query heads, their width, and the one K/V head.
    pub const Q_HEADS: usize = 16;
    pub const HEAD_DIM: usize = 256;
    pub const Q: usize = Q_HEADS * HEAD_DIM;
    /// Indexer: query heads, key width, and the keys a row attends to.
    pub const INDEXER_HEADS: usize = 4;
    pub const INDEXER_DIM: usize = 128;
    pub const INDEXER_Q: usize = INDEXER_HEADS * INDEXER_DIM;
    pub const TOP_KEYS: usize = 2048;
    /// Exclusive bound of a key count (`topk`'s `count`).
    pub const COUNT_BOUND: u32 = 2049;
    /// Scratch floats a row of `topk` and of `attention_dense` and
    /// `attention_sparse` takes, and the rows and position the split kernels
    /// of `topk` start at.
    pub const TOPK_SCRATCH_ROW: usize = 143_368;
    pub const TOPK_SPLIT_ROWS: usize = 8;
    pub const TOPK_SPLIT_POS: usize = 16_384;
    pub const ATTENTION_SCRATCH_ROW: usize = 32 * 16 * 258;
    /// Word of a filtered top-k's scratch that is nonzero after an overflow.
    pub const FILTER_OVERFLOW_WORD: usize = 16_383;

    /// Whether `indexer_topk_decode_filtered`'s candidate lists hold every
    /// key of a split, so that its overflow word needs no check: 64 splits
    /// take the 512-key blocks of `n_kv` keys in turn.
    pub const fn decode_filter_cannot_overflow(
        n_kv: usize,
        rows: usize,
        scratch_floats: usize,
    ) -> bool {
        const HEADER: usize = 16_384;
        const SPLITS: usize = 64;
        const BLOCK: usize = 512;
        if rows == 0 || scratch_floats <= HEADER {
            return false;
        }
        let per_split = (scratch_floats - HEADER) / 2 / (rows * SPLITS);
        per_split >= n_kv.div_ceil(BLOCK).div_ceil(SPLITS) * BLOCK
    }

    /// Experts, the slots a token routes to, their latent and hidden widths.
    pub const EXPERTS: usize = 512;
    pub const SLOTS: usize = 10;
    pub const LATENT: usize = 768;
    pub const EXPERT_HIDDEN: usize = 4096;
    /// Values of `h` and of the expert outputs of one row.
    pub const H_ROW: usize = SLOTS * EXPERT_HIDDEN;
    pub const YSLOT_ROW: usize = SLOTS * LATENT;
    /// Rows, scratch words and the scratch's value bound of a `moe_up_gemm`
    /// and `moe_down_gemm` pass.
    pub const MOE_PASS_ROWS: usize = 32_768;
    pub const MOE_SCRATCH_WORDS: usize = 411_712;
    pub const fn moe_scratch_bound(rows: usize) -> usize {
        rows * SLOTS + EXPERTS + 1
    }

    /// `gemv_q8` and GEMM epilogues: store, add to y, relu(16 tanh(v/16))^2.
    pub const EPILOGUE_STORE: u32 = 0;
    pub const EPILOGUE_ADD: u32 = 1;
    pub const EPILOGUE_RELU2: u32 = 2;

    /// Rows `screen_head` and `col_gemv_q8` take, and the copies a launch of
    /// `copy_regions` holds.
    pub const SCREEN_ROWS: usize = 8;
    pub const COL_GEMV_ROWS: usize = 4;
    pub const COPY_REGIONS: usize = 128;
    /// Captures a prompt pass takes (`gdp_conv_capture`).
    pub const CAPTURES: usize = 8;
    /// Rows of `argmax_rows` and ids of `top_row`.
    pub const ARGMAX_ROWS: usize = 16;
    pub const TOP_ROW: usize = 64;
    /// Head rows a shortlist chunk of `sign_scores_chunk_top` covers.
    pub const SHORTLIST_CHUNK: usize = 2048;

    /// Columns of the head a draft's sign copy keeps, and words a row of
    /// `build_screen`'s sketch takes.
    pub const SIGN_DIMS: usize = 1536;
    pub const SCREEN_WORDS: usize = 194;

    /// Bytes of `screen_head`'s scratch for `rows` rows of an n-row head.
    pub const fn screen_scratch_bytes(n: usize, rows: usize) -> usize {
        15_584 + n * 32 + n / 256 * rows * 8
    }

    /// Floats of `col_gemv_q8`'s scratch.
    pub const fn col_gemv_scratch(n: usize, rows: usize) -> usize {
        rows * 32 * n
    }

    /// Row stride in bytes of a repacked Q8 matrix (`Q8RowStride`): 256 more
    /// than k when k is a multiple of 1024, so that consecutive rows do not
    /// start on the same DRAM channel.
    pub const fn q8_stride(k: usize) -> usize {
        if k.is_multiple_of(1024) { k + 256 } else { k }
    }

    /// Row stride of a prompt pass's activations (`ActStride`): 64 values
    /// more than k when k is a multiple of 256.
    pub const fn act_stride(k: usize) -> usize {
        if k.is_multiple_of(256) { k + 64 } else { k }
    }

    /// Blocks of `repack_mxfp4`'s and `repack_mxfp4_pairs`' output: 16 weight
    /// bytes and one exponent byte each.
    pub const fn mxfp4_blocks(experts: usize, n: usize, k: usize) -> usize {
        experts * (k / 128) * (n * 4 + 16)
    }
    pub const fn mxfp4_pair_blocks(experts: usize, n: usize, k: usize) -> usize {
        experts * n * (k / 32)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn layouts_match_the_launch_contracts() {
            assert_eq!(q8_stride(3072), 3328);
            assert_eq!(q8_stride(1536), 1536);
            assert_eq!(act_stride(3072), 3136);
            assert_eq!(act_stride(18528), 18528);
            assert_eq!(mxfp4_blocks(1, EXPERT_HIDDEN, LATENT), 98_400);
            assert_eq!(mxfp4_pair_blocks(1, LATENT, EXPERT_HIDDEN), 98_304);
            assert_eq!(ATTENTION_SCRATCH_ROW, 132_096);
            assert_eq!(GDP_BETA_OFF + GDP_BETAS, GDP_ROWS);
        }

        #[test]
        fn decode_filter_holds_every_key_or_needs_the_check() {
            // 131072 keys: 256 blocks, 4 per split, 2048 candidates.
            let floats = |per_split: usize, rows: usize| 16_384 + per_split * 2 * rows * 64;
            assert!(decode_filter_cannot_overflow(131_072, 2, floats(2048, 2)));
            assert!(!decode_filter_cannot_overflow(131_073, 2, floats(2048, 2)));
            assert!(!decode_filter_cannot_overflow(131_072, 2, floats(2047, 2)));
            assert!(!decode_filter_cannot_overflow(131_072, 1, 16_384));
        }
    }
}
