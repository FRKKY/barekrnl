use barekrnl_core::cpu_oracle::{gdn_step_f32, kl_divergence, mamba2_step_f32};
use barekrnl_core::formats::gguf::{GgmlType, dequantize_row_to_f32};
use barekrnl_core::formats::load_model;
use barekrnl_core::formats::safetensors::fp8_to_f32;
use barekrnl_core::mem::kv_pool::{KvSlotDType, PagedKvPool};
use barekrnl_core::mem::radix::{RecurrentCheckpoint, SparseRadixCache};
use barekrnl_core::mem::uma::ScratchArena;
use barekrnl_core::recipe::RecipeBook;
use barekrnl_core::synthetic::SyntheticModel;
use barekrnl_core::traits::{ExecCtx, KvDTypePolicy, QuantMatrix};
use half::f16;

#[test]
fn test_recipes_and_ir_compilation() {
    let book = RecipeBook::load_embedded();
    assert!(book.match_architecture("LlamaForCausalLM").is_some());
    assert!(book.match_architecture("Qwen3NextForCausalLM").is_some());
    assert!(book.match_architecture("DeepseekV3ForCausalLM").is_some());
    assert!(book.match_architecture("Gemma3ForCausalLM").is_some());
    assert!(book.drafters.contains_key("dflash2"));
    assert!(book.drafters.contains_key("eagle3"));
}

#[test]
fn test_gguf_q8_and_mxfp4_and_fp8_dialects() {
    // Q8_0: scale 0.5, quants [2, -4, 0...]
    let mut blk = vec![0u8; 34];
    let d_bits = f16::from_f32(0.5).to_le_bytes();
    blk[0] = d_bits[0];
    blk[1] = d_bits[1];
    blk[2] = 2u8;
    blk[3] = (-4i8) as u8;
    let mut out = vec![0.0f32; 32];
    dequantize_row_to_f32(GgmlType::Q8_0, &blk, &mut out).unwrap();
    assert!((out[0] - 1.0).abs() < 1e-4);
    assert!((out[1] - (-2.0)).abs() < 1e-4);

    // MXFP4: E8M0=127 (scale=1.0), nibble0=0x03 (1.5), nibble1=0x0B (-1.5)
    let mut mblk = vec![0u8; 17];
    mblk[0] = 127;
    mblk[1] = 0xB3; // low nibble 3 -> 1.5 at idx 0, high nibble 11 -> -1.5 at idx 16
    dequantize_row_to_f32(GgmlType::MXFP4, &mblk, &mut out).unwrap();
    assert!((out[0] - 1.5).abs() < 1e-5);
    assert!((out[16] - (-1.5)).abs() < 1e-5);

    // FP8 E4M3FN vs E4M3FNUZ
    let fn_max = fp8_to_f32(0x7E, false); // 448.0
    let uz_one = fp8_to_f32(0x40, true); // 1.0 in bias-8
    assert!((fn_max - 448.0).abs() < 1e-3);
    assert!((uz_one - 1.0).abs() < 1e-5);
}

#[test]
fn test_synthetic_gguf_and_safetensors_roundtrip_and_zero_double_ram() {
    let dir = std::env::temp_dir().join("barekrnl_core_test_rt");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let model = SyntheticModel::build("Qwen3ForCausalLM", 64, 32, 2, None);
    let gguf_path = dir.join("tiny.gguf");
    model.export_tiny_gguf(&gguf_path).unwrap();

    let st_dir = dir.join("st");
    model.export_tiny_safetensors_dir(&st_dir).unwrap();

    let book = RecipeBook::load_embedded();
    let loaded_gguf = load_model(&gguf_path, &book, false).unwrap();
    assert!(loaded_gguf.matrices.contains_key("token_embd.weight"));
    assert!(loaded_gguf.ram_to_file_ratio() <= 1.25);

    let w_q = loaded_gguf.matrices.get("blk.0.attn_q.weight").unwrap();
    w_q.validate_no_nans().unwrap();
    let x = vec![0.1f32; w_q.shape().1];
    let mut out = vec![0.0f32; w_q.shape().0];
    w_q.gemv_m1(
        &ExecCtx {
            stream_handle: 0,
            strict_determinism: true,
            batch_tokens: 1,
            seq_len_hint: 1,
        },
        &x,
        &mut out,
    )
    .unwrap();
    assert!(out.iter().any(|v| v.abs() > 0.0));

    let loaded_st = load_model(&st_dir, &book, false).unwrap();
    assert!(loaded_st.matrices.contains_key("lm_head.weight"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_kv_pool_cow_auto_q8_and_radix_checkpoint() {
    let mut pool = PagedKvPool::new(8, 2, 8, KvDTypePolicy::AutoQ8Above16K);
    assert_eq!(pool.effective_dtype_for_seq(1024), KvSlotDType::BF16);
    assert_eq!(pool.effective_dtype_for_seq(20000), KvSlotDType::Q8_0);

    let p0 = pool.alloc_page(20000).unwrap();
    let k = vec![0.25f32; 16];
    let v = vec![-0.5f32; 16];
    pool.pages[p0].write_token(0, 2, 8, &k, &v);
    let mut kr = vec![0.0f32; 16];
    let mut vr = vec![0.0f32; 16];
    pool.pages[p0].read_token(0, 2, 8, &mut kr, &mut vr);
    assert!((kr[0] - 0.25).abs() < 0.01);
    assert!((vr[0] + 0.5).abs() < 0.01);

    let mut radix = SparseRadixCache::new();
    let ckpt = RecurrentCheckpoint {
        token_pos: 3,
        gdn_state: vec![1.0, 2.0],
        mamba_state: vec![],
        conv_state: vec![],
    };
    radix.insert_prefix(&[10, 20, 30], vec![p0], Some(ckpt), &mut pool);
    let (matched_len, pages, hit_ckpt) = radix.match_longest(&[10, 20, 30, 40]);
    assert_eq!(matched_len, 3);
    assert_eq!(pages, vec![p0]);
    assert_eq!(hit_ckpt.unwrap().gdn_state, vec![1.0, 2.0]);

    // CoW fork check
    let p_cow = pool.make_writable(p0, 20000).unwrap();
    assert_ne!(p_cow, p0);
    pool.release_page(p_cow);

    let mut scratch = ScratchArena::new(64 * 1024).unwrap();
    let s1 = scratch.alloc_f32(128).unwrap();
    assert_eq!(s1.len(), 128);
    scratch.reset();
}

#[test]
fn test_hybrid_gdn_mamba_and_moe_rollback_and_kld() {
    let model_gdn = SyntheticModel::build("Qwen3NextForCausalLM", 64, 32, 4, Some(4));
    let mut st = model_gdn.new_state();
    let (_l0, _) = model_gdn.forward_token(1, 0, &mut st);
    let ckpt = st.snapshot();
    let (l_ref, _) = model_gdn.forward_token(2, 1, &mut st);
    // Speculatively advance wrong token 9, then rollback
    let mut st_bad = ckpt.clone();
    let _ = model_gdn.forward_token(9, 1, &mut st_bad);
    st_bad.rollback_to(&ckpt, 1);
    let (l_after_rb, _) = model_gdn.forward_token(2, 1, &mut st_bad);
    let kld = kl_divergence(&l_ref, &l_after_rb);
    assert!(kld < 1e-6, "GDN+MoE rollback KLD too high: {kld}");

    // Direct GDN & Mamba2 FP32 math sanity
    let mut g_state = [0.0f32; 4];
    let mut g_out = [0.0f32; 2];
    gdn_step_f32(&mut g_state, &[1.0, 0.5], &[1.0, 0.0], &[2.0, 4.0], 0.9, 0.5, &mut g_out);
    assert!(g_out[0] > 0.0);

    let mut m_state = [0.0f32; 4];
    let y = mamba2_step_f32(&mut m_state, 1.5, 0.9, &[0.5; 4], &[0.25; 4], 0.1);
    assert!(y.is_finite() && y > 0.0);
}

#[test]
fn test_exl3_hadamard_involution_and_matvec_oracle() {
    use barekrnl_core::formats::exl3::{
        EXL3_MUL1_MARKER, Exl3Codebook, exl3_matvec_cpu, hadamard_128_f32,
    };

    let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin()).collect();
    let mut v = orig.clone();
    hadamard_128_f32(&mut v);
    hadamard_128_f32(&mut v);
    let max_err = orig
        .iter()
        .zip(&v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "Hadamard involution error {max_err}");

    let cb = Exl3Codebook::from_markers(Some(&EXL3_MUL1_MARKER.to_le_bytes()), None).unwrap();
    assert_eq!(cb, Exl3Codebook::Mul1);

    let (in_dim, out_dim, k2) = (128, 128, 8);
    let tiles = (in_dim / 16) * (out_dim / 16);
    let trellis = vec![0x3Au8; tiles * 16 * k2];
    let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
    let mut out = vec![0.0f32; out_dim];
    exl3_matvec_cpu(&trellis, None, None, in_dim, out_dim, k2, cb, &x, &mut out).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn test_ple_ngram_row_codec_and_gather() {
    use barekrnl_core::formats::ple::PleNgramTable;
    use barekrnl_core::formats::safetensors::write_safetensors;
    use half::f16;

    let tmp = std::env::temp_dir().join("barekrnl_test_ple.safetensors");
    let bias: Vec<u8> = (0..16 * 160)
        .flat_map(|i| f16::from_f32(((i % 7) as f32) * 0.01).to_le_bytes())
        .collect();
    let offsets: Vec<u8> = (0i64..16).flat_map(|i| (i * 4).to_le_bytes()).collect();
    let vocabs: Vec<u8> = [4i64; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mults: Vec<u8> = [111i64, 222, 333]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    // 64 rows x 61 I16 (K=6: 1 scale + 60 payload words)
    let mut trellis = Vec::with_capacity(64 * 61 * 2);
    for r in 0..64u16 {
        trellis.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for w in 0..60u16 {
            trellis.extend_from_slice(&(r.wrapping_mul(31).wrapping_add(w)).to_le_bytes());
        }
    }
    write_safetensors(
        &tmp,
        &[
            ("ple.head_bias", "F16", &[16, 160], &bias),
            ("ple.head_offsets", "I64", &[16], &offsets),
            ("ple.head_vocab_sizes", "I64", &[16], &vocabs),
            ("ple.layer_multipliers", "I64", &[3], &mults),
            ("ple.trellis", "I16", &[64, 61], &trellis),
        ],
    )
    .unwrap();

    let tbl = PleNgramTable::open(&tmp).unwrap();
    assert_eq!(tbl.embed_dim(), 2560);
    let mut o1 = vec![0.0f32; 2560];
    let mut o2 = vec![0.0f32; 2560];
    tbl.gather_token(42, 7, 9, &mut o1).unwrap();
    tbl.gather_token(42, 7, 10, &mut o2).unwrap();
    // First 8 heads (order 2) depend only on (u0, u1) so must match identically
    assert_eq!(&o1[..1280], &o2[..1280]);
    assert!(o1.iter().all(|v| v.is_finite()));
    let _ = std::fs::remove_file(&tmp);
}
